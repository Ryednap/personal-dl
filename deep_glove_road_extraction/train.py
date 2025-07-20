import os
import random
import pandas as pd
import torch
import logging
from tqdm import tqdm
from monai import transforms as mt
from monai.inferers.utils import sliding_window_inference
from monai.data import decollate_batch
from monai.metrics import DiceMetric, MeanIoU
from monai.utils.enums import BlendMode
from monai.inferers.utils import sliding_window_inference
from lightning import Fabric

import utils
from plotting import (
    plot_training_curves,
    visualize_batch_predictions_wandb,
)


def train_iter(
    cfg,
    model,
    train_loader,
    val_loader,
    optimizer,
    scheduler=None,
):
    model.train()
    fabric: Fabric = cfg.fabric

    if fabric.is_global_zero:
        pbar = tqdm(
            train_loader,
            total=cfg.max_epochs * len(train_loader),
            desc="Training (Warmup phase)",
            unit="batch",
            disable=cfg.disable_tqdm,
        )
    else:
        pbar = train_loader

    loss_fn = utils.get_loss_fn(cfg.loss_type)
    if cfg.enable_deep_supervision:
        loss_fn = utils.wrap_in_deep_supervision(loss_fn)

    total_loss = 0.0
    total_itr = 0
    loss_history = []
    lr_history = []
    best_validation = 0.0

    for _ in range(cfg.max_epochs):
        val_metric = validate(cfg, model, val_loader, step=total_itr + 1)
        fabric.log_dict(val_metric, step=total_itr + 1)
        iou_metric = val_metric["iou_metric"]
        loss_history.append(iou_metric)
        
        if iou_metric > best_validation:
            best_validation = iou_metric
            cfg.logger.info("Found new best %.5f", best_validation)

        model.train()
        for batch in pbar:
            total_itr += 1

            images = batch["input"]
            labels = batch["label"]

            optimizer.zero_grad()

            outputs = model(images)
            if cfg.debug:
                logging.debug(
                    "images: %s labels: %s outputs: %s"
                    % (images.shape, labels.shape, outputs.shape)
                )

            loss = loss_fn(outputs, labels)

            cfg.fabric.backward(loss)
            optimizer.step()

            if scheduler is not None:
                scheduler.step()

            total_loss += loss.item()

            if total_itr % 200 == 0:

                fabric.log_dict(
                    {
                        "lr": optimizer.param_groups[0]["lr"],
                        "train_loss": loss.item(),
                    },
                    step=total_itr,
                )

            lr_history.append(optimizer.param_groups[0]["lr"])

            if fabric.is_global_zero:
                pbar.set_postfix(
                    {
                        "lr": optimizer.param_groups[0]["lr"],
                        "loss": loss.item(),
                        "avg_loss": total_loss / (itr + 1),
                        "val_metric": loss_history[-1] if loss_history else "N/A",
                    }
                )
                if total_itr > cfg.warmup_iters:
                    pbar.set_description("Training (constant LR phase)")
                if total_itr > cfg.constant_iters + cfg.warmup_iters:
                    pbar.set_description("Training (exponential decay phase)")

    return loss_history, lr_history


@torch.no_grad()
def validate(cfg, model, dataloader, step):

    model.eval()
    fabric: Fabric = cfg.fabric
    dice_metric = DiceMetric(
        include_background=True,
        reduction="mean",
        get_not_nans=False,
    )
    iou_metric = MeanIoU(
        include_background=True,
        reduction="mean",
    )

    post_trans = mt.Compose(
        [mt.Activations(sigmoid=True), mt.AsDiscrete(threshold=0.5)]
    )

    for batch in dataloader:
        images = batch["input"]
        labels = batch["label"]

        outputs = sliding_window_inference(
            inputs=images,
            roi_size=cfg.patch_size,
            sw_batch_size=32,
            predictor=model,
            overlap=0.25,
            mode=BlendMode.GAUSSIAN,
            sw_device=cfg.fabric.device,
            device=cfg.fabric.device,
        )  # type: ignore
        outputs: list[torch.Tensor] = [post_trans(item) for item in decollate_batch(outputs)]  # type: ignore
        if cfg.debug:
            print(
                "images: %s labels: %s outputs: %s"
                % (images.shape, labels.shape, outputs[0].shape)
            )
        dice_metric(outputs, labels)
        iou_metric(outputs, labels)

    visualize_batch_predictions_wandb(
        name="validation_batch",
        fabric=fabric,
        images=images,
        labels=labels,
        predictions=torch.cat(outputs).unsqueeze(dim=1),
        step=step,
    )

    aggregate_dice_metric = dice_metric.aggregate()
    aggregate_iou_metric = iou_metric.aggregate()
    dice_metric.reset()
    iou_metric.reset()

    assert torch.is_tensor(aggregate_dice_metric)
    assert torch.is_tensor(aggregate_iou_metric)
    return {
        "dice_metric": aggregate_dice_metric.item(),
        "iou_metric": aggregate_iou_metric.item(),
    }


def train(cfg):

    fabric = cfg.fabric
    model = utils.get_model(cfg)
    optimizer = utils.get_optimizer(cfg, model)
    model, optimizer = fabric.setup(model, optimizer)

    cfg.logger.info("Reading metadata")
    metadata = pd.read_csv(os.path.join(cfg.data_dir, "metadata.csv"))
    metadata = metadata[metadata["split"] == "train"].reset_index(drop=True)
    indices = list(range(len(metadata)))
    random.shuffle(indices)
    partition = int(len(indices) * cfg.train_ratio)
    train_indices = indices[:partition]
    valid_indices = indices[partition:]

    cfg.logger.info("Getting train loader")
    train_loader = utils.get_loader(cfg, metadata.iloc[train_indices], mode="train")

    cfg.logger.info("Getting validation loader")
    val_loader = utils.get_loader(cfg, metadata.iloc[valid_indices], mode="valid")

    train_loader, val_loader = fabric.setup_dataloaders(train_loader, val_loader)

    cfg.logger.info(f"Total iterations in one epoch: {len(train_loader)}")

    cfg.logger.info("Starting training loop...")

    scheduler = utils.get_scheduler(
        optimizer,
        max_iters=cfg.max_epochs * len(train_loader),
        warmup_iters=cfg.warmup_epochs * len(train_loader),
        constant_iters=cfg.constant_epochs * len(train_loader),
        exp_gamma=cfg.exp_gamma,
    )

    loss_history, lr_history = train_iter(
        cfg,
        model,
        train_loader,
        val_loader,
        optimizer,
        scheduler,
    )

    cfg.logger.info("Training completed successfully.")
    plot_training_curves(loss_history, lr_history)
