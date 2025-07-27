import logging
import os
from lightning import Fabric
from tqdm import tqdm
from typing import Callable, Optional
from wandb.wandb_run import Run

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import monai.transforms as mt
from monai.metrics import DiceMetric, MeanIoU
from monai.utils.enums import BlendMode
from monai.data import decollate_batch
from monai.inferers.utils import sliding_window_inference

from utils import set_seed, ExponentialMovingAverage
from configs.basic_config import Config
from plotting import visualize_batch_predictions_wandb
from models.mixup import Mixup


class Trainer:
    def __init__(
        self,
        fabric: Fabric,
        cfg: Config,
        logger: logging.Logger,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        train_loader: DataLoader,
        valid_loader: DataLoader,
        loss_fn: Callable[
            [torch.Tensor | list[torch.Tensor], torch.Tensor], torch.Tensor
        ],
        wandb_run: Optional[Run] = None,
        scheduler=None,
    ):
        self.cfg = cfg
        self.fabric = fabric
        self.model = model
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.train_loader = train_loader
        self.valid_loader = valid_loader
        self.scheduler = scheduler
        self.wandb_run = wandb_run
        self.logger = logger

        self._best_validation = 0.0
        self._total_iter = 0
        self.train_loss_ema = ExponentialMovingAverage(alpha=0.10)

        self.post_trans = mt.Compose(
            [
                mt.Activations(sigmoid=True),
                mt.AsDiscrete(threshold=0.5),
                mt.RemoveSmallObjects(min_size=48, connectivity=2),
            ]
        )

        if cfg.use_mixup:
            self.mixup = Mixup(alpha=1.0)
        else:
            self.mixup = None

    def train(self):
        print("[rank: %d] Starting train loop" % (self.fabric.local_rank))

        pbar = tqdm(
            range(len(self.train_loader) * self.cfg.max_epochs),
            disable=self.cfg.disable_tqdm or not self.fabric.is_global_zero,
        )
        last_validation = "N/A"

        ## Traing loop starts here
        for epoch in range(self.cfg.max_epochs):
            set_seed(self.cfg.seed + epoch + self.fabric.local_rank)

            if self.cfg.distributed:
                self.train_loader.sampler.set_epoch(epoch)

            if self.fabric.is_global_zero:
                self.logger.info("Starting epoch %d/%d", epoch + 1, self.cfg.max_epochs)

            self.model.train()

            for batch in self.train_loader:
                pbar.update(1)
                self._total_iter += 1

                images = batch["input"]
                labels = batch["label"]

                if self.mixup is not None:
                    images, labels = self.mixup(images, labels)

                self.optimizer.zero_grad()

                output = self.model(images)
                loss = self.loss_fn(output, labels)
                self.fabric.backward(loss)
                self.optimizer.step()

                if self.scheduler is not None:
                    self.scheduler.step()

                self.train_loss_ema.collect(loss.item())

                if self.fabric.is_global_zero:
                    pbar.set_postfix(
                        {
                            "epoch": epoch + 1,
                            "loss": loss.item(),
                            "ema_loss": self.train_loss_ema.get(),
                            "lr": self.optimizer.param_groups[0]["lr"],
                            "val_metric": last_validation,
                        }
                    )

                    if not self._total_iter % 200 == 0:
                        continue

                    if self.wandb_run is not None:
                        self.wandb_run.log(
                            {
                                "train_loss": loss.item(),
                                "lr": self.optimizer.param_groups[0]["lr"],
                            },
                            step=self._total_iter,
                        )

                    self.logger.info(
                        "Epoch %d/%d, Iteration %d, Loss: %.4f, EMALoss: %.4f, LR: %.6f",
                        epoch + 1,
                        self.cfg.max_epochs,
                        self._total_iter,
                        loss.item(),
                        self.train_loss_ema.get(),
                        self.optimizer.param_groups[0]["lr"],
                    )

            validation_dict = self.validate()
            if self.fabric.is_global_zero:
                ## Validation handling logic sits here customize it as per your needs

                last_validation = validation_dict["iou_metric"]

                if self.wandb_run is not None:
                    self.wandb_run.log(validation_dict, step=self._total_iter)

                self.logger.info(
                    "Epoch: %d, validation_result: %s", epoch + 1, validation_dict
                )

                if last_validation > self._best_validation:
                    self._best_validation = last_validation
                    self.logger.info(
                        "Epoch: %d New best validation score: %.4f",
                        epoch + 1,
                        self._best_validation,
                    )

                    # NOTE: Currently saving only the best model
                    torch.save(
                        self.model.state_dict(),
                        os.path.join(self.cfg.model_save_path, "best_model.pth"),
                    )

                    if self.wandb_run is not None:
                        self.wandb_run.save(
                            os.path.join(self.cfg.model_save_path, "best_model.pth"),
                            policy="now",
                        )

            if self.cfg.distributed:
                self.fabric.barrier()

    def validate(self):

        self.model.eval()

        dice_metric = DiceMetric(
            include_background=True,
            reduction="mean",
            get_not_nans=False,
        )
        iou_metric = MeanIoU(
            include_background=True,
            reduction="mean",
        )

        outputs = []
        with torch.no_grad():
            for batch in self.valid_loader:
                images = batch["input"]
                labels = batch["label"]

                outputs = sliding_window_inference(
                    inputs=images,
                    roi_size=self.cfg.val_patch_size,
                    sw_batch_size=64,
                    predictor=self.model,
                    overlap=0.25,
                    mode=BlendMode.GAUSSIAN,
                    sw_device=self.fabric.device,
                    device=self.fabric.device,
                )  # type: ignore

                outputs: list[torch.Tensor] = [self.post_trans(item) for item in decollate_batch(outputs)]  # type: ignore
                dice_metric(outputs, labels)
                iou_metric(outputs, labels)

        aggregate_dice_metric = dice_metric.aggregate()
        aggregate_iou_metric = iou_metric.aggregate()
        dice_metric.reset()
        iou_metric.reset()

        assert outputs is not None
        assert torch.is_tensor(aggregate_dice_metric)
        assert torch.is_tensor(aggregate_iou_metric)

        if self.fabric.is_global_zero and self.wandb_run is not None:
            visualize_batch_predictions_wandb(
                name="validation_batch",
                run=self.wandb_run,
                images=images,
                labels=labels,
                predictions=torch.cat(outputs).unsqueeze(dim=1),
                step=self._total_iter,
            )

        return {
            "dice_metric": aggregate_dice_metric.item(),
            "iou_metric": aggregate_iou_metric.item(),
        }
