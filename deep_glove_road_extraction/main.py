import click
import wandb

from train import train
from utils import seed_all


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

    run = wandb.init(
        project="deep-glove-reoad-extraction",
        job_type="online",
        name=exp_name,
        config=vars(cfg),
    )

    seed_all(cfg)
    train(cfg, run=run)


if __name__ == "__main__":
    main()
