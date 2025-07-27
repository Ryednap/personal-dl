import click

from train import train


@click.command()
@click.option(
    "--exp-name",
    type=str,
    required=True,
    help="Experiment name to initialize the wandb run",
)
@click.option(
    "--config",
    type=click.Choice(["monai-net", "flexible-unet", "res-unet", "timm-unet"]),
)
def main(exp_name: str, config: str):

    match config:
        case "monai-net":
            from configs.monai_net_config import MonaiNetConfig

            cfg = MonaiNetConfig()
        case "flexible-unet":
            from configs.flexible_unet_config import FlexibleUnetConfig

            cfg = FlexibleUnetConfig()
        case "res-unet":
            from configs.res_unet_config import ResUnetConfig

            cfg = ResUnetConfig()
        case "timm-unet":
            from configs.timm_unet_config import TimmUnetConfig
            
            cfg = TimmUnetConfig()
        case _:
            raise ValueError("Unknown config")

    train(cfg=cfg, exp_name=exp_name)


if __name__ == "__main__":
    main()
