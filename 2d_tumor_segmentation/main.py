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
def main(exp_type: str, config: str):

    if config == "basic":
        from config.basic_config import cfg
    else:
        raise ValueError(f"Unsupported config option: {config}")

    seed_all(cfg)

    if exp_type == "train":
        from train import train

        train(cfg)
    else:
        from test import test

        test(cfg)


if __name__ == "__main__":
    main()
