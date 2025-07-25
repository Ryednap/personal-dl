import os
from lightning import Fabric
import torch
import torch.multiprocessing.spawn
import random
from dataclasses import asdict
import pandas as pd
import wandb

import utils
from configs.basic_config import Config
from trainer import Trainer
from logger import init_logger


def initialize_os_environ():
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    os.environ["TORCH_DISTRIBUTED_BACKEND"] = "nccl"


def _train_dispatch(
    fabric: Fabric,
    exp_name: str,
    cfg: Config,
    train_data: pd.DataFrame,
    val_data: pd.DataFrame,
):

    utils.set_seed(seed=cfg.seed)
    initialize_os_environ()

    logger = init_logger(f"[rank-{fabric.local_rank}]", fabric.is_global_zero)

    # Setup training data
    train_loader = utils.get_loader(cfg, train_data, fabric=fabric, mode="train")
    valid_loader = utils.get_loader(cfg, val_data, fabric=fabric, mode="valid")
    train_loader, valid_loader = fabric.setup_dataloaders(
        train_loader, valid_loader, use_distributed_sampler=False
    )

    # Setup model
    model = utils.get_model(cfg)
    
    if cfg.sync_batchnorm:
        print("[rank: %d] Applying sync batch norm", fabric.local_rank)
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    
    if cfg.compile_model:
        print("[rank: %d] Compiling model", fabric.local_rank)
        model.compile()
        
    optimizer = utils.get_optimizer(cfg, model)
    model, optimizer = fabric.setup(model, optimizer)

    loss_fn = utils.get_loss_fn(cfg.loss_type)

    if cfg.enable_deep_supervision:
        loss_fn = utils.wrap_in_deep_supervision(loss_fn)

    scheduler = utils.get_scheduler(
        optimizer,
        max_iters=cfg.max_epochs * len(train_loader),
        warmup_iters=cfg.warmup_epochs * len(train_loader),
        constant_iters=cfg.constant_epochs * len(train_loader),
        exp_gamma=cfg.exp_gamma,
    )

    if fabric.is_global_zero:
        logger.info("Wandb Run initalized")
        run = wandb.init(
            project="deep-glove-road-extraction",
            config=cfg.to_dict(),
            name=exp_name,
            job_type="online",
        )
    else:
        run = None

    logger.info("Starting training with precision: %s", fabric._precision.precision)

    trainer = Trainer(
        fabric=fabric,
        cfg=cfg,
        logger=logger,
        model=model,
        optimizer=optimizer,
        train_loader=train_loader,
        valid_loader=valid_loader,
        loss_fn=loss_fn,
        scheduler=scheduler,
        wandb_run=run,
    )

    trainer.train()


def train(cfg: Config, exp_name: str) -> None:

    utils.set_seed(cfg.seed)

    print("Reading metadata")
    metadata = pd.read_csv(os.path.join(cfg.data_dir, "metadata.csv"))
    metadata = metadata[metadata["split"] == "train"].reset_index(drop=True)

    indices = list(range(len(metadata)))
    random.shuffle(indices)
    partition = int(len(indices) * cfg.train_ratio)
    train_indices = indices[:partition]
    valid_indices = indices[partition:]

    train_data = metadata.iloc[train_indices]
    valid_data = metadata.iloc[valid_indices]

    fabric = Fabric(
        accelerator="cuda",
        strategy="ddp_find_unused_parameters_true" if cfg.distributed else "auto",
        devices="auto",
        precision=cfg.precision,
    )

    fabric.launch(_train_dispatch, exp_name, cfg, train_data, valid_data)
