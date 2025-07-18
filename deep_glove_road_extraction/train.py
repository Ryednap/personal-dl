import os
import random
import sys
import pandas as pd
import torch
import json
import logging
from tqdm import tqdm
from monai.inferers.utils import sliding_window_inference
from monai.data import decollate_batch
from monai.metrics import DiceMetric, MeanIoU
from monai.utils.enums import BlendMode
from monai.inferers.utils import sliding_window_inference
from wandb.sdk.wandb_run import Run

import utils
from plotting import (
    plot_training_curves,
    visualize_batch_predictions_wandb,
    visualize_batch_predictions,
)

logger = logging.getLogger()
logger.setLevel(logging.INFO)

# Clear any existing handlers (important in notebook/subprocess environments)
if logger.hasHandlers():
    logger.handlers.clear()

# Create a new StreamHandler to sys.stdout with formatter
stream_handler = logging.StreamHandler()
stream_handler.setFormatter(
    logging.Formatter(
        "%(asctime)s - %(levelname)s - %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    )
)
logger.addHandler(stream_handler)

# Optional: prevent propagation to root (avoids duplicate logs)
logger.propagate = False


def train_iter(
    cfg,
    model,
    train_loader,
    val_loader,
    optimizer,
    scheduler=None,
    run: Run | None = None,
):
    model.train()
    device = utils.get_device()

    pbar = tqdm(
        range(cfg.max_iters),
        desc="Training (Warmup phase)",
        unit="batch",
        disable=cfg.disable_tqdm,
    )

    loss_fn = utils.get_loss_fn(cfg.loss_type)
    if cfg.enable_deep_supervision:
        loss_fn = utils.wrap_in_deep_supervision(loss_fn)

    total_loss = 0.0
    total_itr = 0
    loss_history = []
    lr_history = []
    best_validation = 0.0

    for itr in pbar:
        total_itr += 1

        batch = next(iter(train_loader))
        images = batch["input"].to(device)
        labels = batch["label"].to(device)

        optimizer.zero_grad()

        outputs = model(images)
        if cfg.debug:
            print(
                "images: %s labels: %s outputs: %s"
                % (images.shape, labels.shape, outputs.shape)
            )

        loss = loss_fn(outputs, labels)

        loss.backward()
        optimizer.step()

        if scheduler is not None:
            scheduler.step()

        total_loss += loss.item()

        if (itr % 200 == 0) and run is not None:
            batch_sums = torch.sum(labels, dim=(1, 2, 3)) > 0
            logging.info(f"batch quality: {batch_sums}")
            run.log(
                {
                    "lr": optimizer.param_groups[0]["lr"],
                    "train_loss": loss.item(),
                },
                step=itr + 1,
            )

        # if itr % cfg.val_interval == 0:
        #     val_metric = validate(cfg, model, val_loader, run, step=itr + 1)
        #     if run is not None:
        #         run.log(val_metric)

        #     iou_metric = val_metric["iou_metric"]
        #     loss_history.append(iou_metric)
        #     if iou_metric > best_validation:
        #         best_validation = iou_metric
        #         logger.info("Found new best %.5f", best_validation)
        #         model_save_path = os.path.join(cfg.model_save_path, "best_model.pth")
        #         torch.save(model.state_dict(), model_save_path)

        #         if run is not None:
        #             run.save(model_save_path)

        #     model.train()  # Switch back to training mode after validation

        pbar.set_postfix(
            {
                "lr": optimizer.param_groups[0]["lr"],
                "loss": loss.item(),
                "avg_loss": total_loss / (itr + 1),
                "val_metric": loss_history[-1] if loss_history else "N/A",
            }
        )
        lr_history.append(optimizer.param_groups[0]["lr"])
        if total_itr > cfg.warmup_iters:
            pbar.set_description("Training (constant LR phase)")
        if total_itr > cfg.constant_iters + cfg.warmup_iters:
            pbar.set_description("Training (exponential decay phase)")

    return loss_history, lr_history


@torch.no_grad()
def validate(cfg, model, dataloader, run=None, step=None):
    model.eval()
    device = utils.get_device()
    dice_metric = DiceMetric(
        include_background=True,
        reduction="mean",
        get_not_nans=False,
    )
    iou_metric = MeanIoU(
        include_background=True,
        reduction="mean",
    )

    for batch in dataloader:
        images = batch["input"].to(device)
        labels = batch["label"].to(device)

        outputs = sliding_window_inference(
            inputs=images,
            roi_size=cfg.patch_size,
            sw_batch_size=64,
            predictor=model,
            overlap=0.25,
            mode=BlendMode.GAUSSIAN,
            sw_device=device,
            device=device,
        )
        outputs = [cfg.post_trans(item) for item in decollate_batch(outputs)]  # type: ignore
        if cfg.debug:
            print(
                "images: %s labels: %s outputs: %s"
                % (images.shape, labels.shape, outputs[0].shape)
            )
        dice_metric(outputs, labels)
        iou_metric(outputs, labels)

    if run is not None:
        visualize_batch_predictions_wandb(
            name="validation_batch",
            run=run,
            images=images,
            labels=labels,
            predictions=torch.cat(outputs).unsqueeze(dim=1),
            step=step,
        )
    else:
        visualize_batch_predictions(
            images,
            labels,
            torch.cat(outputs).unsqueeze(dim=1),
            "validation",
        )

    aggregate_dice_metric = dice_metric.aggregate()
    aggregate_iou_metric = iou_metric.aggregate()

    assert torch.is_tensor(aggregate_dice_metric)
    assert torch.is_tensor(aggregate_iou_metric)
    return {
        "dice_metric": aggregate_dice_metric,
        "iou_metric": aggregate_iou_metric,
    }


def train(cfg, run: Run):

    model = utils.get_model(cfg)
    optimizer = utils.get_optimizer(cfg, model)
    scheduler = utils.get_scheduler(
        optimizer,
        max_iters=cfg.max_iters,
        warmup_iters=cfg.warmup_iters,
        constant_iters=cfg.constant_iters,
        exp_gamma=cfg.exp_gamma,
    )

    logger.info("Reading metadata")
    metadata = pd.read_csv(os.path.join(cfg.data_dir, "metadata.csv"))
    metadata = metadata[metadata["split"] == "train"].reset_index(drop=True)
    indices = list(range(len(metadata)))
    random.shuffle(indices)
    partition = int(len(indices) * cfg.train_ratio)
    train_indices = indices[:partition]
    valid_indices = indices[partition:]

    logger.info("Getting train loader")
    train_loader = utils.get_loader(cfg, metadata.iloc[train_indices], mode="train")

    logger.info("Getting validation loader")
    val_loader = utils.get_loader(cfg, metadata.iloc[valid_indices], mode="valid")

    logger.info(f"Total iterations in one epoch: {len(train_loader)}")

    logger.info("Starting training loop...")
    loss_history, lr_history = train_iter(
        cfg, model, train_loader, val_loader, optimizer, scheduler, run
    )

    logger.info("Training completed successfully.")
    plot_training_curves(loss_history, lr_history)
