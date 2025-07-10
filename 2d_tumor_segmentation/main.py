import click
from utils import seed_all


@click.command()
@click.option(
    "--exp-type",
    type=click.Choice(["train", "test"]),
    help="Experiment Type. Train or Test",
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
def main(exp_type: str, config: str, data_dir: str | None):

    if config == "basic":
        from config.basic_config import cfg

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
            id="test-run",
            name="test-run",
            job_type="online",
        )

        train(cfg, run)
    else:
        from test import test

        test(cfg)


if __name__ == "__main__":
    main()
