import os
import click
import wandb
import torch
from lightning import Fabric
from lightning.pytorch.loggers import WandbLogger
from lightning.pytorch.callbacks import ModelCheckpoint

from train import train
from utils import seed_all
from logger import init_logger


@click.command()
@click.option(
    "--exp-name",
    type=str,
    required=True,
    help="Experiment name to initialize the wandb run",
)
@click.option("--config", type=click.Choice(["monai-net", "flexible-unet", "res-unet"]))
def main(exp_name: str, config: str):

    match config:
        case "monai-net":
            from configs.monai_net_config import cfg
        case "flexible-unet":
            from configs.flexible_unet_config import cfg

        case "res-unet":
            from configs.res_unet_config import cfg

        case _:
            raise ValueError("Unknown config")

    logger = WandbLogger(
        project="deep-glove-reoad-extraction",
        job_type="online",
        name=exp_name,
        config=vars(cfg),
        log_model="all",
    )
    checkpoint_callback = ModelCheckpoint(
        monitor="iou_metric",
        mode="max",
        save_top_k=1,
        save_last=True,
        filename="{epoch:02d}-{val_iou_metric:.4f}",
        dirpath=cfg.model_save_path,
    )

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"

    fabric = Fabric(
        accelerator="cuda",
        strategy="ddp_find_unused_parameters_true" if cfg.distributed else "auto",
        devices=torch.cuda.device_count(),
        precision=cfg.precision,
        loggers=[logger],
        callbacks=[checkpoint_callback],
    )
    fabric.seed_everything(seed=cfg.seed, workers=True)
    fabric.launch()

    cfg.fabric = fabric
    cfg.logger = init_logger(
        name="deep_glove_road_extraction", is_rank_zero=fabric.is_global_zero
    )
    seed_all(cfg)
    train(cfg)


if __name__ == "__main__":
    main()
