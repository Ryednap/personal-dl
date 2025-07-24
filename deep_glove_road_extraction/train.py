import os
import numpy as np
import torch
import torch.multiprocessing.spawn
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
import random
from dataclasses import asdict
import pandas as pd
import wandb

import utils
from configs.basic_config import Config
from trainer import Trainer
from logger import init_logger


def _train_dispatch(
    rank: int,
    exp_name: str,
    cfg: Config,
    train_data: pd.DataFrame,
    val_data: pd.DataFrame,
):

    if cfg.distributed:
        torch.cuda.set_device(rank)
        torch.distributed.init_process_group(
            backend="nccl",
            init_method="env://",
            rank=rank,
            world_size=torch.cuda.device_count(),
        )

    utils.set_seed(seed=cfg.seed)
    rank = utils.get_rank(cfg)

    logger = init_logger(name=f"rank-{rank}", is_rank_zero=rank == 0)
    model = utils.get_model(cfg)
    optimizer = utils.get_optimizer(cfg, model)
    loss_fn = utils.get_loss_fn(cfg.loss_type)

    if cfg.enable_deep_supervision:
        loss_fn = utils.wrap_in_deep_supervision(loss_fn)

    train_loader = utils.get_loader(cfg, train_data, mode="train")
    val_loader = utils.get_loader(cfg, val_data, mode="valid")

    scheduler = utils.get_scheduler(
        optimizer,
        max_iters=cfg.max_epochs * len(train_loader),
        warmup_iters=cfg.warmup_epochs * len(train_loader),
        constant_iters=cfg.constant_epochs * len(train_loader),
        exp_gamma=cfg.exp_gamma,
    )

    if utils.get_rank(cfg) == 0:
        logger.info("Wandb Run initalized")
        run = wandb.init(
            project="deep-glove-road-extraction",
            config=asdict(cfg),
            name=exp_name,
            job_type="online",
        )
    else:
        run = None

    trainer = Trainer(
        cfg=cfg,
        logger=logger,
        model=model,
        optimizer=optimizer,
        train_loader=train_loader,
        valid_loader=val_loader,
        loss_fn=loss_fn,
        scheduler=scheduler,
        wandb_run=run,
    )

    trainer.train()


def train(cfg: Config, exp_name: str) -> None:

    utils.set_seed(cfg.seed)

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    os.environ["TORCH_DISTRIBUTED_BACKEND"] = "nccl"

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

    # _train_dispatch(exp_name, cfg, train_data, valid_data)

    print("Spawning distributed training")
    if cfg.distributed:
        torch.multiprocessing.spawn(
            _train_dispatch,
            args=(exp_name, cfg, train_data, valid_data),
            nprocs=torch.cuda.device_count(),
        )
    else:
        _train_dispatch(1, exp_name, cfg, train_data, valid_data)
