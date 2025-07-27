import math
import os
import random
from lightning import Fabric
import numpy as np
import pandas as pd
import wandb
import torch
import torch.nn.functional as F
import torch.optim as optim
from monai import transforms as mt
from torch.utils.data import DataLoader, Sampler, SequentialSampler
from torch.utils.data.distributed import DistributedSampler
from monai.networks import nets as monai_nets
from monai.losses import DiceLoss, DiceFocalLoss, DiceCELoss, FocalLoss
from torch.optim.lr_scheduler import ConstantLR, ExponentialLR, SequentialLR
from pytorch_toolbelt.optimization.lr_schedules import GradualWarmupScheduler
from loader import CustomDataset, collate_fn, CustomLoadImaged


from configs.basic_config import Config


def set_seed(seed=1234):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


class ExponentialMovingAverage:
    def __init__(self, alpha=0.1):
        """
        Initialize EMA tracker.

        Args:
            alpha (float): Smoothing factor between 0 and 1.
                          Higher values give more weight to recent values.
                          Typical values: 0.01-0.3
        """
        self.alpha = alpha
        self.ema = None
        self.count = 0

    def collect(self, value):
        """Collect a new loss value and update the EMA."""
        if self.ema is None:
            # Initialize with first value
            self.ema = float(value)
        else:
            self.ema = self.alpha * float(value) + (1 - self.alpha) * self.ema

        self.count += 1

    def get(self):
        """Get the current exponential moving average."""
        return self.ema

    def reset(self):
        """Reset the EMA tracker."""
        self.ema = None
        self.count = 0


class OrderedDistributedSampler(Sampler):
    def __init__(self, dataset, num_replicas=None, rank=None):
        if num_replicas is None:
            if not torch.distributed.is_available():
                raise RuntimeError("Requires distributed package to be available")
            num_replicas = torch.distributed.get_world_size()
        if rank is None:
            if not torch.distributed.is_available():
                raise RuntimeError("Requires distributed package to be available")
            rank = torch.distributed.get_rank()
        self.dataset = dataset
        self.num_replicas = num_replicas
        self.rank = rank
        self.num_samples = int(math.ceil(len(self.dataset) * 1.0 / self.num_replicas))
        self.total_size = self.num_samples * self.num_replicas

        print("TOTAL SIZE", self.total_size)

    def __iter__(self):
        indices = list(range(len(self.dataset)))

        # add extra samples to make it evenly divisible
        indices += indices[: (self.total_size - len(indices))]
        assert len(indices) == self.total_size

        # subsample
        indices = indices[
            self.rank * self.num_samples : self.rank * self.num_samples
            + self.num_samples
        ]
        print(
            "SAMPLES",
            self.rank * self.num_samples,
            self.rank * self.num_samples + self.num_samples,
        )
        assert len(indices) == self.num_samples

        return iter(indices)

    def __len__(self):
        return self.num_samples


def _get_train_loader(cfg: Config, metadata: pd.DataFrame, fabric: Fabric):
    image_paths = metadata["sat_image_path"].tolist()
    mask_paths = metadata["mask_path"].tolist()
    print("Total samples in train: ", len(image_paths))
    dataset = CustomDataset(
        cfg=cfg,
        image_paths=image_paths,
        mask_paths=mask_paths,
        mode="train",
        device=fabric.device,
    )

    if cfg.distributed:
        sampler = DistributedSampler(
            dataset,
            num_replicas=fabric.world_size,
            rank=fabric.local_rank,
            shuffle=True,
            seed=cfg.seed,
        )
    else:
        sampler = None

    return DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        num_workers=0,
        shuffle=True if sampler is None else None,
        collate_fn=collate_fn,
        drop_last=cfg.compile_model,  # Drop last batch if compiling model
        sampler=sampler,
    )


def _get_valid_loader(cfg: Config, metadata: pd.DataFrame, fabric: Fabric):
    image_paths = metadata["sat_image_path"].tolist()
    mask_paths = metadata["mask_path"].tolist()
    print("Total samples in validation: ", len(mask_paths))

    dataset = CustomDataset(
        cfg=cfg,
        image_paths=image_paths,
        mask_paths=mask_paths,
        mode="valid",
        device=fabric.device,
    )

    if cfg.distributed:
        sampler = OrderedDistributedSampler(
            dataset,
            num_replicas=fabric.world_size,
            rank=fabric.local_rank,
        )
    else:
        sampler = SequentialSampler(dataset)

    return DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn,
        sampler=sampler,
    )


def get_loader(cfg: Config, metadata: pd.DataFrame, fabric: Fabric, mode="train"):
    """Returns DataLoader based on suitable configuration.
    It handles distributed training automatically

    Args:
        cfg (Config): experiment configuration
        metadata (pandas.DataFrame): metadata to be used to intiialize data
        fabric (Fabric): Lightning Fabric instance.
        mode (str, optional):. Defaults to "train".

    Raises:
        ValueError: On Unknown mode

    Returns:
        DataLoader: Pytorch dataloader
    """

    match mode:
        case "train":
            return _get_train_loader(cfg, metadata, fabric)
        case "valid":
            return _get_valid_loader(cfg, metadata, fabric)
        case _:
            raise ValueError(f"Unknown mode: {mode}. Use 'train', 'valid', or 'test'.")


def get_optimizer(cfg, model):
    if cfg.optimizer == "adamw":
        optimizer = optim.AdamW(
            model.parameters(),
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
            amsgrad=True,
        )
    elif cfg.optimizer == "sgd":
        optimizer = optim.SGD(
            model.parameters(),
            lr=cfg.lr,
            momentum=cfg.momentum,
            weight_decay=cfg.weight_decay,
        )
    else:
        raise ValueError(f"Unsupported optimizer: {cfg.optimizer}")

    return optimizer


def get_scheduler(
    optimizer,
    max_iters: int,
    warmup_iters: int = 0,
    constant_iters: int = 0,
    exp_gamma: float = 0.9996,
):
    """
    Creates a scheduler with optional warmup, constant, and exponential decay phases.

    Args:
        optimizer: Optimizer to wrap.
        max_iters (int): Total number of training iterations.
        warmup_iters (int): Iterations for linear warmup phase.
        constant_iters (int): Iterations for constant LR phase after warmup.
        exp_gamma (float): Decay factor for exponential LR phase.

    Returns:
        A lr_scheduler instance (SequentialLR or single-phase scheduler).
    """
    phases = []
    milestones = []

    # Warmup phase
    if warmup_iters > 0:
        # Determine scheduler after warmup
        if constant_iters > 0:
            post_warmup = ConstantLR(optimizer, factor=1.0, total_iters=constant_iters)
        else:
            post_warmup = ExponentialLR(optimizer, gamma=exp_gamma)

        phases.append(
            GradualWarmupScheduler(
                optimizer=optimizer,
                multiplier=1.0,
                total_epoch=warmup_iters,
                after_scheduler=post_warmup,
            )
        )
        milestones.append(warmup_iters)

    # Constant LR phase (if no warmup or after warmup)
    if constant_iters > 0 and warmup_iters == 0:
        phases.append(ConstantLR(optimizer, factor=1.0, total_iters=constant_iters))
        milestones.append(constant_iters)

    # Exponential decay phase
    # Only add if necessary (either no warmup/constant or after previous phases)
    if not (warmup_iters > 0 and constant_iters == 0):
        # If both warmup and constant run, append decay as last phase
        # If warmup+constant, milestones already include their sum
        phases.append(ExponentialLR(optimizer, gamma=exp_gamma))
        if warmup_iters > 0 and constant_iters > 0:
            milestones = [warmup_iters + constant_iters]

    # Return single scheduler if only one phase
    if len(phases) == 1:
        return phases[0]

    # Multiple phases: wrap in SequentialLR
    return SequentialLR(
        optimizer=optimizer,
        schedulers=phases,
        milestones=milestones,
    )


def wrap_in_deep_supervision(loss_fn):

    def wrapper_loss_fn(
        outputs: list[torch.Tensor], labels: torch.Tensor
    ) -> torch.Tensor:

        losses: list[torch.Tensor] = []
        for output in outputs:
            losses.append(
                loss_fn(output, F.adaptive_max_pool2d(labels, output.shape[-2:]))
            )
        return sum(losses) / len(losses)  # type: ignore

    return wrapper_loss_fn


def _soft_iou_loss(output, label, reduction="mean"):
    sigmoid_output = torch.sigmoid(output)

    # Flatten spatial dimensions, keep batch dimension
    sigmoid_output = sigmoid_output.view(sigmoid_output.size(0), -1)
    label = label.view(label.size(0), -1)

    # Calculate IoU per sample in batch
    intersection = torch.sum(sigmoid_output * label, dim=1)
    union = torch.sum(sigmoid_output + label - sigmoid_output * label, dim=1)

    # IoU similarity
    iou = intersection / (union + 1e-5)

    # Convert to loss (1 - IoU)
    loss = 1 - iou

    if reduction == "mean":
        return loss.mean()
    elif reduction == "sum":
        return loss.sum()
    else:  # reduction == "none"
        return loss


def _soft_iou_focal_loss(output, label, reduction="mean"):
    iou_loss = _soft_iou_loss(output, label, reduction=reduction)
    focal_loss = FocalLoss(reduction=reduction)(output, label)

    return iou_loss + focal_loss


def get_loss_fn(loss_type):
    match loss_type:
        case "bce":
            return torch.nn.BCEWithLogitsLoss()
        case "focal":
            return FocalLoss()
        case "dice":
            return DiceLoss(sigmoid=True, reduction="mean")
        case "bce_dice":
            return DiceCELoss(
                sigmoid=True, reduction="mean", lambda_ce=0.60, lambda_dice=0.40
            )
        case "focal_dice":
            return DiceFocalLoss(sigmoid=True, reduction="mean", lambda_focal=0.40, lambda_dice=0.60)

        case "focal_iou":
            return _soft_iou_focal_loss
        case _:
            raise ValueError(f"Unknown loss type : {loss_type}")


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def human_format(num):
    num = float("{:.3g}".format(num))
    magnitude = 0
    while abs(num) >= 1000:
        magnitude += 1
        num /= 1000.0
    return "{}{}".format(
        "{:f}".format(num).rstrip("0").rstrip("."), ["", "K", "M", "B", "T"][magnitude]
    )


def _get_monai_model():
    return monai_nets.UNet(
        spatial_dims=2,
        in_channels=3,
        out_channels=1,
        channels=(32, 64, 128, 256, 512),
        strides=(2, 2, 2, 2),
        num_res_units=2,
        norm="BATCH",
        bias=False,
    )


def get_model(cfg):
    match cfg.model_type:
        case "monai":
            model = _get_monai_model()
        case "res-unet":
            from models.res_unet import ResUnet

            model = ResUnet(
                in_channels=3,
                num_classes=1,
                deep_supervision=cfg.enable_deep_supervision,
            )

        case "flexible-unet":
            from models.flexible_unet import FlexibleUnet

            model = FlexibleUnet(
                in_channels=3,
                out_channels=1,
                decoder_channels=(512, 256, 128, 64, 32),
                backbone=cfg.backbone,
                pretrained=cfg.pretrained,
            )
        case "timm-unet":
            from models.timm_unet import TimmUnet

            model = TimmUnet(
                in_channels=3,
                out_channels=1,
                pretrained=cfg.pretrained,
            )
        case _:
            raise ValueError(f"Unknown model type : {cfg.model_type}")

    print(f"Total parameters : {human_format(count_parameters(model))}")
    return model


def get_transforms(device, patch_size, sub_batch_size, mode="train"):
    transforms = [
        CustomLoadImaged(
            keys=["image", "label"],
            device=device,
        ),
        mt.NormalizeIntensityd(keys=["image"]),
    ]

    if mode == "train":
        transforms.extend(
            [
                mt.RandSpatialCropSamplesd(
                    keys=["image", "label"],
                    roi_size=patch_size,
                    num_samples=sub_batch_size,
                    lazy=True,
                ),
                mt.RandFlipd(
                    keys=["image", "label"],
                    prob=0.5,
                    spatial_axis=0,
                    lazy=True,
                ),
                mt.RandFlipd(
                    keys=["image", "label"],
                    prob=0.5,
                    spatial_axis=1,
                    lazy=True,
                ),
                mt.RandRotate90d(
                    keys=["image", "label"],
                    prob=0.5,
                    spatial_axes=(0, 1),
                    lazy=True,
                ),
            ],
        )

    return transforms
