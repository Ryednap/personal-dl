import logging
import os
import wandb
import random
import numpy as np
from tqdm import tqdm

from typing import Callable, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import monai.transforms as mt
from monai.metrics import DiceMetric, MeanIoU
from monai.utils.enums import BlendMode
from monai.data import decollate_batch
from monai.inferers.utils import sliding_window_inference

from utils import set_seed
from configs.basic_config import Config
from plotting import visualize_batch_predictions_wandb


class Trainer:
    def __init__(
        self,
        cfg: Config,
        logger: logging.Logger,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        train_loader: DataLoader,
        valid_loader: DataLoader,
        loss_fn: Callable[
            [torch.Tensor | list[torch.Tensor], torch.Tensor], torch.Tensor
        ],
        wandb_run=None,
        scheduler=None,
    ):
        self.cfg = cfg
        self.model = model
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.train_loader = train_loader
        self.valid_loader = valid_loader
        self.scheduler = scheduler
        self.wandb_run = wandb_run
        self.logger = logger

        self.mixed_precision = cfg.precision == "32-mixed"
        self.bf16 = cfg.precision == "bf16-mixed"

        self.rank = torch.distributed.get_rank() if cfg.distributed else 0
        self.world_size = torch.distributed.get_world_size() if cfg.distributed else 1
        self.device = "cuda:%d" % self.rank

        self._best_validation = 0.0
        self._total_iter = 0

        self.post_trans = mt.Compose(
            [
                mt.Activations(sigmoid=True),
                mt.AsDiscrete(threshold=0.5),
                mt.RemoveSmallObjects(min_size=64, connectivity=2),
            ]
        )

        self._setup()

    def _setup(self):

        self.model.to(self.device)
        if self.cfg.distributed:
            torch.cuda.set_device(self.rank)
            torch.distributed.init_process_group(backend="nccl", init_method="env://")

            if self.cfg.sync_batchnorm:
                print("[rank: %d] Applying sync-batchnorm")
                self.model = nn.SyncBatchNorm.convert_sync_batchnorm(self.model)

            print("[rank: %d] Wrapping the model in Native DDP", self.rank)
            self.model = nn.parallel.DistributedDataParallel(
                self.model,
                device_ids=[self.rank],
                output_device=self.rank,
                find_unused_parameters=True,
            )

    def train(self):
        print("[rank: %d] Starting train loop" % (self.rank))

        if self.cfg.compile_model:
            print("[rank: %d] Compiling model", self.rank)
            self.model.compile()

        if self.mixed_precision:
            scaler = torch.GradScaler()
        else:
            scaler = None

        pbar = tqdm(
            range(len(self.train_loader) * self.cfg.max_epochs),
            disable=self.cfg.disable_tqdm,
        )
        last_validation = "N/A"

        ## Traing loop starts here
        for epoch in range(self.cfg.max_epochs):
            set_seed(self.cfg.seed + epoch + self.rank)

            if self.cfg.distributed:
                self.train_loader.sampler.set_epoch(epoch)

            if self.rank == 0:
                self.logger.info(
                    "[rank: %d] Starting epoch %d/%d",
                    self.rank,
                    epoch + 1,
                    self.cfg.max_epochs,
                )

            self.model.train()

            for batch in self.train_loader:
                self._total_iter += 1
                pbar.update(1)

                images = batch["input"].to(self.device)
                labels = batch["label"].to(self.device)

                self.optimizer.zero_grad()

                if self.mixed_precision:
                    with torch.autocast("cuda"):
                        output = self.model(images)
                        loss = self.loss_fn(output, labels)
                elif self.bf16:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        output = self.model(images)
                        loss = self.loss_fn(output, labels)
                else:
                    output = self.model(images)
                    loss = self.loss_fn(output, labels)

                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(self.optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    self.optimizer.step()

                if self.cfg.distributed:
                    torch.cuda.synchronize()

                if self.scheduler is not None:
                    self.scheduler.step()

                if self.rank == 0:

                    pbar.set_postfix(
                        {
                            "epoch": epoch + 1,
                            "loss": loss.item(),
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
                        "[rank: %d] Epoch %d/%d, Iteration %d, Loss: %.4f, LR: %.6f",
                        self.rank,
                        epoch + 1,
                        self.cfg.max_epochs,
                        self._total_iter,
                        loss.item(),
                        self.optimizer.param_groups[0]["lr"],
                    )

            validation_dict = self.validate()
            if self.rank == 0:
                ## Validation handling logic sits here customize it as per your needs

                last_validation = validation_dict["iou_metric"]

                if self.wandb_run is not None:
                    self.wandb_run.log(validation_dict, step=self._total_iter)

                self.logger.info(
                    "[rank: %d] Epoch: %d, validation_result: %s",
                    self.rank,
                    epoch + 1,
                    validation_dict,
                )

                if last_validation > self._best_validation:
                    self._best_validation = last_validation
                    self.logger.info(
                        "[rank: %d] Epoch: %d New best validation score: %.4f",
                        self.rank,
                        epoch + 1,
                        self._best_validation,
                    )

                    # NOTE: Currently saving only the best model
                    model_to_save = (
                        self.model.module
                        if hasattr(self.model, "module")
                        else self.model
                    )
                    torch.save(
                        model_to_save.state_dict(),
                        os.path.join(self.cfg.model_save_path, "best_model.pth"),
                    )

                    if self.wandb_run is not None:
                        self.wandb_run.save(
                            os.path.join(self.cfg.model_save_path, "best_model.pth")
                        )

            if self.cfg.distributed:
                torch.distributed.barrier()

    def _validation_iter(self, images, labels, dice_metric, iou_metric):
        outputs = sliding_window_inference(
            inputs=images,
            roi_size=self.cfg.val_patch_size,
            sw_batch_size=32,
            predictor=self.model,
            overlap=0.25,
            mode=BlendMode.GAUSSIAN,
            sw_device=self.device,
            device=self.device,
        )  # type: ignore

        outputs: list[torch.Tensor] = [self.post_trans(item) for item in decollate_batch(outputs)]  # type: ignore
        dice_metric(outputs, labels)
        iou_metric(outputs, labels)

        return outputs

    @torch.no_grad()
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

        outputs = None
        for batch in self.valid_loader:
            images = batch["input"].to(self.device)
            labels = batch["label"].to(self.device)

            if self.mixed_precision:
                with torch.autocast("cuda"):
                    outputs = self._validation_iter(
                        images, labels, dice_metric, iou_metric
                    )

            elif self.bf16:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    outputs = self._validation_iter(
                        images, labels, dice_metric, iou_metric
                    )
            else:
                outputs = self._validation_iter(images, labels, dice_metric, iou_metric)

        aggregate_dice_metric = dice_metric.aggregate()
        aggregate_iou_metric = iou_metric.aggregate()
        dice_metric.reset()
        iou_metric.reset()

        assert outputs is not None
        assert torch.is_tensor(aggregate_dice_metric)
        assert torch.is_tensor(aggregate_iou_metric)

        if self.rank == 0 and self.wandb_run is not None:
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
