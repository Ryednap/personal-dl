import os
import random
import pandas as pd
import torch
from tqdm import tqdm
from monai import transforms as mt
from monai.inferers.utils import sliding_window_inference
from monai.data import decollate_batch
from monai.metrics import DiceMetric, MeanIoU
from monai.utils.enums import BlendMode
from monai.inferers.utils import sliding_window_inference
from lightning import Fabric

import utils
from plotting import visualize_batch_predictions_wandb


def train_iter(
    cfg,
    model,
    train_loader,
    val_loader,
    optimizer,
    scheduler=None,
) -> None:
    model.train()
    fabric: Fabric = cfg.fabric

    if fabric.is_global_zero:
        pbar = tqdm(
            train_loader,
            total=cfg.max_epochs * len(train_loader),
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
    best_validation = 0.0
    last_validation = "N/A"

    for _ in range(cfg.max_epochs):
        model.train()
        for batch in pbar:
            total_itr += 1

            images = batch["input"]
            labels = batch["label"]

            optimizer.zero_grad()

            outputs = model(images)
            if cfg.debug:
                cfg.logger.debug(
                    "images: %s labels: %s outputs: %s"
                    % (images.shape, labels.shape, outputs.shape)
                )

            loss = loss_fn(outputs, labels)

            cfg.fabric.backward(loss)
            optimizer.step()

            if scheduler is not None:
                scheduler.step()

            total_loss += loss.item()

            if total_itr % 200 == 0 and fabric.is_global_zero:
                summed_loss = fabric.all_reduce(loss.detach(), "sum")
                current_train_loss = (
                    (summed_loss / fabric.world_size).item()
                    if fabric.world_size > 1
                    else loss.detach().item()
                )
                fabric.log_dict(
                    {
                        "lr": optimizer.param_groups[0]["lr"],
                        "train_loss": current_train_loss,
                    },
                    step=total_itr,
                )
                cfg.logger.info(
                    "Step %d: loss = %.4f, lr = %.6f",
                    total_itr,
                    current_train_loss,
                    optimizer.param_groups[0]["lr"],
                )

            if fabric.is_global_zero:
                pbar.set_postfix(
                    {
                        "lr": optimizer.param_groups[0]["lr"],
                        "loss": loss.item(),
                        "avg_loss": total_loss / total_itr,
                        "val_metric": last_validation,
                    }
                )

        val_metric = validate(cfg, model, val_loader, step=total_itr)
        fabric.log_dict(val_metric, step=total_itr)
        last_validation = val_metric["iou_metric"]

        if last_validation > best_validation:
            best_validation = last_validation
            cfg.logger.warn("Found new best %.5f saving model", best_validation)
            utils.save_model(
                fabric=fabric,
                model=model,
                cfg=cfg,
                step=total_itr,
                iou_metric=best_validation,
            )

        if cfg.distributed:
            train_loader.sampler.set_epoch(total_itr)


@torch.no_grad()
def validate(cfg, model, dataloader, step) -> dict[str, float]:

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
        [
            mt.Activations(sigmoid=True),
            mt.AsDiscrete(threshold=0.5),
            mt.RemoveSmallObjects(min_size=64, connectivity=2),
        ]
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


def train(cfg) -> None:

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

    train_iter(
        cfg,
        model,
        train_loader,
        val_loader,
        optimizer,
        scheduler,
    )

    cfg.logger.info("Training completed successfully.")
