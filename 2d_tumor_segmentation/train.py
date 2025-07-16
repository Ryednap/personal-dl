import os
import sys
import torch
import json
import logging
from tqdm import tqdm
from monai.inferers.utils import sliding_window_inference
from monai.data import decollate_batch
from monai.metrics import DiceMetric
from monai.utils.enums import BlendMode
from monai.inferers.utils import sliding_window_inference
from wandb.sdk.wandb_run import Run

import utils
from models.mixup import Mixup
from plotting import (
    visualize_batch_predictions,
    plot_training_curves,
    visualize_batch_predictions_wandb,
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

    total_loss = 0.0
    pbar = tqdm(
        range(cfg.max_iters),
        desc="Training (Warmup phase)",
        unit="batch",
        disable=cfg.disable_tqdm,
    )
    loss_fn = utils.get_loss_fn(cfg.loss_type)
    if cfg.enable_deep_supervision:
        loss_fn = utils.wrap_in_deep_supervision(loss_fn)

    total_itr = 0
    loss_history = []
    lr_history = []
    best_validation = 0.0

    mixup = Mixup(alpha=cfg.mixup_alpha)

    for itr in pbar:
        total_itr += 1
        batch = next(iter(train_loader))
        images = batch["input"].to(device)
        labels = batch["label"].to(device).float()

        aug_images, aug_labels = mixup(images, labels)

        optimizer.zero_grad()

        outputs = model(aug_images)
        loss = loss_fn(outputs, aug_labels)

        loss.backward()
        optimizer.step()

        if scheduler is not None:
            scheduler.step()

        total_loss += loss.item()

        if itr % 200 == 0 and run is not None:
            run.log(
                {
                    "lr": optimizer.param_groups[0]["lr"],
                    "train_loss": loss.item(),
                },
                step=itr + 1,
            )

        if itr % cfg.val_interval == 0:
            val_loss = validate(cfg, model, val_loader, run, step=itr + 1)
            if run is not None:
                run.log({"val_dice": val_loss})
            loss_history.append(val_loss)
            if val_loss > best_validation:
                best_validation = val_loss
                logger.info("Found new best %.5f", best_validation)
                model_save_path = os.path.join(cfg.model_save_path, "best_model.pth")
                torch.save(model.state_dict(), model_save_path)

                if run is not None:
                    run.save(model_save_path)

            model.train()  # Switch back to training mode after validation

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
        )
        outputs = [cfg.post_trans(item) for item in decollate_batch(outputs)]  # type: ignore
        dice_metric(outputs, labels)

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

    aggregate_metric = dice_metric.aggregate()
    assert torch.is_tensor(aggregate_metric)
    return aggregate_metric.item()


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

    train_annot_json = json.load(
        open(os.path.join(cfg.data_dir, "train", "_annotations.coco.json"), "r")
    )
    logger.info("Loaded training annotations.")
    val_annot_json = json.load(
        open(os.path.join(cfg.data_dir, "valid", "_annotations.coco.json"), "r")
    )
    logger.info("Loaded validation annotations.")

    train_loader = utils.get_loader(cfg, train_annot_json, mode="train")
    val_loader = utils.get_loader(cfg, val_annot_json, mode="valid")

    logger.info(f"Total iterations in one epoch: {len(train_loader)}")

    logger.info("Starting training loop...")
    loss_history, lr_history = train_iter(
        cfg, model, train_loader, val_loader, optimizer, scheduler, run
    )

    logger.info("Training completed successfully.")
    plot_training_curves(loss_history, lr_history)
