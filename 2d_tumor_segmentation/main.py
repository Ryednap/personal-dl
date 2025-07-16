import click
import os
from utils import seed_all


@click.command()
@click.option(
    "--exp-type",
    type=click.Choice(["train", "test"]),
    help="Experiment Type. Train or Test",
)
@click.option(
    "--exp-name",
    type=str,
    default="my-run",
    help="name of the experiment with which to initalize wandb",
)
@click.option(
    "--config",
    type=click.Choice(["flexible-unet", "monai-net", "unet", "res-unet"]),
    default="basic",
    help="Configuration to use for the experiment.",
)
def main(
    exp_type: str,
    exp_name: str,
    config: str,
):

    print({"exp_type": exp_type, "exp_name": exp_name, "config": config})

    match config:
        case "flexible-unet":
            from config.flexible_unet_config import cfg
        case "monai-net":
            from config.monai_net_config import cfg
        case "unet":
            from config.unet_config import cfg
        case "res-unet":
            from config.res_unet_config import cfg
        case _:
            raise ValueError(f"Unknown config")

    seed_all(cfg)

    if exp_type == "train":
        from train import train
        import wandb

        run = wandb.init(
            project="2d-tumor-segmentation [learn-mixup]",
            config=vars(cfg),
            # id=exp_name,
            name=exp_name,
            job_type="online",
        )
        os.makedirs(cfg.model_save_path, exist_ok=True)
        train(cfg, run)
    else:
        from test import test

        test(cfg)


if __name__ == "__main__":
    main()
