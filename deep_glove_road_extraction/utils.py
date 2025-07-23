import wandb
import random
import torch
import torch.nn.functional as F
import numpy as np
import torch.optim as optim
from monai import transforms as mt
from torch.utils.data import DataLoader
from monai.networks import nets as monai_nets
from monai.losses import DiceLoss, DiceFocalLoss, DiceCELoss, FocalLoss
from torch.optim.lr_scheduler import ConstantLR, ExponentialLR, SequentialLR
from pytorch_toolbelt.optimization.lr_schedules import GradualWarmupScheduler
from loader import CustomDataset, collate_fn, CustomLoadImaged
import torch.distributed as dist


def seed_all(cfg):
    """
    Sets the random seed for reproducibility.
    """
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    if cfg.deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)

    cfg.logger.info(f"Set seed to {cfg.seed} for reproducibility.")


def _get_train_loader(cfg, metadata):
    image_paths = metadata["sat_image_path"].tolist()
    mask_paths = metadata["mask_path"].tolist()
    print("Total samples in train: ", len(image_paths))
    dataset = CustomDataset(
        cfg=cfg,
        image_paths=image_paths,
        mask_paths=mask_paths,
        mode="train",
    )
    return DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        num_workers=0,
        shuffle=True,
        collate_fn=collate_fn,
        drop_last=cfg.compile_model,  # Drop last batch if compiling model
    )


def _get_valid_loader(cfg, metadata):
    image_paths = metadata["sat_image_path"].tolist()
    mask_paths = metadata["mask_path"].tolist()
    print("Total samples in validation: ", len(mask_paths))

    dataset = CustomDataset(
        cfg=cfg,
        image_paths=image_paths,
        mask_paths=mask_paths,
        mode="valid",
    )
    return DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn,
    )


def get_loader(cfg, metadata, mode="train"):

    match mode:
        case "train":
            return _get_train_loader(cfg, metadata)
        case "valid":
            return _get_valid_loader(cfg, metadata)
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
            return DiceFocalLoss(sigmoid=True, reduction="mean")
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
        channels=(32, 64, 128, 256, 512, 1024),
        strides=(2, 2, 2, 2, 2),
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
        case _:
            raise ValueError(f"Unknown model type : {cfg.model_type}")

    # if cfg.sync_batchnorm:
    #     process_group = (
    #         dist.new_group(list(range(torch.cuda.device_count())))
    #         if dist.is_available() and dist.is_initialized()
    #         else None
    #     )
    #     cfg.logger.info(f"Wrapping model with SyncBatchNorm for distributed process_group: {process_group}.")

    #     model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(
    #         model, process_group=list(range(torch.cuda.device_count()))
    #     )

    # if cfg.compile_model:
    #     try:
    #         cfg.logger.info("Compiling model for performance optimization.")
    #         model.compile(mode="max-overtune")
    #     except Exception as e:
    #         cfg.logger.error(
    #             f"Failed to compile model with error: {e}. Continuing without compilation."
    #         )

    print(f"Total parameters : {human_format(count_parameters(model))}")
    return model


def get_transforms(cfg, mode="train"):
    transforms = [
        CustomLoadImaged(keys=["image", "label"], device=cfg.fabric.device),
        mt.NormalizeIntensityd(keys=["image"]),
    ]

    if mode == "train":
        transforms.extend(
            [
                mt.RandCropByPosNegLabeld(
                    keys=["image", "label"],
                    spatial_size=cfg.patch_size,
                    num_samples=cfg.sub_batch_size,
                    pos=0.60,
                    neg=0.40,
                    label_key="label",
                ),
                mt.RandFlipd(
                    keys=["image", "label"],
                    prob=0.5,
                    spatial_axis=0,
                ),
                mt.RandFlipd(
                    keys=["image", "label"],
                    prob=0.5,
                    spatial_axis=1,
                ),
                mt.RandRotate90d(
                    keys=["image", "label"],
                    prob=0.5,
                    spatial_axes=(0, 1),
                ),
            ]
        )

    return transforms


def save_model(fabric, model, cfg, step=None, iou_metric=None):
    """
    Saves the model state dictionary to the specified path and logs it to wandb
    """

    if not fabric.is_global_zero:
        return

    save_suffix = ""
    if step is not None:
        save_suffix = f"_step_{step}"
    if iou_metric is not None:
        save_suffix += f"_iou_{iou_metric:.4f}"

    save_path = (
        f"{cfg.model_save_path}/{cfg.model_type}_{cfg.backbone.value}{save_suffix}.pth"
    )
    fabric.save({"model": model}, save_path)

    artificat = wandb.Artifact(
        name=f"{cfg.model_type}_{cfg.backbone.value}{save_suffix}",
        type="model",
        description="Trained model for road extraction",
    )
    artificat.add_file(save_path)
    wandb.log_artifact(artificat)

    cfg.logger.info(f"Model saved at {save_path}")
