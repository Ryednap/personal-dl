import click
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
    type=click.Choice(["basic"]),
    default="basic",
    help="Configuration to use for the experiment.",
)
@click.option(
    "--data-dir",
    type=str,
    default=None,
    help="Override the default data dir",
)
@click.option(
    "--loss-type",
    type=click.Choice(["bce", "dice", "focal", "focal_dice", "bce_dice"]),
    default="bce",
    help="Choice of loss function",
)
@click.option("--model-type", type=click.Choice(["monai", "res-unet"]))
def main(
    exp_type: str,
    exp_name: str,
    config: str,
    data_dir: str | None,
    loss_type: str,
    model_type: str,
):

    if config == "basic":
        from config.basic_config import cfg

        cfg.loss_type = loss_type
        cfg.model_type = model_type
        if data_dir:
            cfg.data_dir = data_dir
    else:
        raise ValueError(f"Unsupported config option: {config}")

    seed_all(cfg)

    if exp_type == "train":
        from train import train
        import wandb

        run = wandb.init(
            project="2d-tumor-segmentation [learn]",
            config=vars(cfg),
            id=exp_name,
            name=exp_name,
            job_type="online",
        )

        train(cfg, run)
    else:
        from test import test

        test(cfg)


if __name__ == "__main__":
    main()
