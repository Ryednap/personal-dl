import json
import torch.optim as optim
from torchvision.models import AlexNet

from cifar10 import CIFAR10QuickModel
from schedulers import get_cyclic_scheduler, get_sota_scheduler, get_sota_scheduler2
import config
import click

from train import seed_everything, trainer


def get_optimizer(model, args):
    if args["optimizer"] == "nesterov":
        return optim.SGD(
            model.parameters(),
            lr=args["base_lr"],
            momentum=args["momentum"],
            weight_decay=args["weight_decay"],
            nesterov=True,
        )
    elif args["optimizer"] == "adamw":
        return optim.AdamW(
            model.parameters(),
            lr=args["base_lr"],
            weight_decay=args["weight_decay"],
        )
    else:
        raise ValueError(f"Unsupported optimizer: {args['optimizer']}")


@click.group()
@click.option(
    "--base-lr",
    default=config.base_lr,
    type=float,
    help="Base learning rate for the optimizer.",
)
@click.option(
    "--max-lr",
    default=config.max_lr,
    type=float,
    help="Maximum learning rate for cyclic policies.",
)
@click.option(
    "--max-iters",
    default=config.max_iter,
    type=int,
    help="Maximum number of iterations for training.",
)
@click.option(
    "--batch-size",
    default=config.batch_size,
    type=int,
    help="Batch size for training.",
)
@click.option(
    "--weight-decay",
    default=config.weight_decay,
    type=float,
    help="Weight decay for optimizers.",
)
@click.option(
    "--momentum",
    default=config.momentum,
    type=float,
    help="Momentum for Nesterov optimizer.",
)
@click.option(
    "--optimizer",
    type=click.Choice(["nesterov", "adamw"], case_sensitive=False),
    required=True,
    help="Optimizer to use for training.",
)
@click.option(
    "--eval-iters",
    default=10,
    type=int,
    help="Number of iterations between evaluations.",
)
@click.option(
    "--seed",
    default=config.seed,
    type=int,
    help="Random seed for reproducibility.",
)
@click.pass_context
def cli(
    ctx: click.core.Context,
    base_lr: float,
    max_lr: float,
    max_iters: int,
    batch_size: int,
    weight_decay: float,
    momentum: float,
    optimizer: str,
    eval_iters: int,
    seed: int,
):
    params_dict = {
        "base_lr": base_lr,
        "max_lr": max_lr,
        "max_iters": max_iters,
        "batch_size": batch_size,
        "weight_decay": weight_decay,
        "momentum": momentum,
        "optimizer": optimizer,
        "eval_iters": eval_iters,
        "seed": seed,
    }
    ctx.obj = params_dict
    seed_everything(seed)


@cli.command("fixed")
@click.pass_context
def fixed_experiment(ctx: click.core.Context):
    """
    Run the fixed learning rate experiment.
    """
    args = ctx.obj
    click.secho(
        f"\nFixed::\nTraining parameters: {json.dumps(args, indent=2)}",
        fg="red",
        bold=True,
        color=True,
    )
    model = CIFAR10QuickModel()
    optimizer = get_optimizer(model, args)
    scheduler = None
    trainer(
        model=model,
        batch_size=args["batch_size"],
        optimizer=optimizer,
        scheduler=scheduler,
        max_iters=args["max_iters"],
        eval_iters=args["eval_iters"],
        experiment_name="fixed_experiment",
    )


@cli.command("sota")
@click.option(
    "--warmup-iters",
    default=0,
    type=int,
    help="Number of iterations for linear warmup phase.",
)
@click.option(
    "--constant-iters",
    default=0,
    type=int,
    help="Number of iterations for constant LR phase after warmup.",
)
@click.option(
    "--exp-gamma",
    default=0.9996,
    type=float,
    help="Decay factor for exponential LR phase.",
)
@click.pass_context
def sota_experiment(
    ctx: click.core.Context,
    warmup_iters: int,
    constant_iters: int,
    exp_gamma: float,
):
    """
    Run the SOTA learning rate scheduler experiment.
    """
    args = ctx.obj
    args.update(
        {
            "warmup_iters": warmup_iters,
            "constant_iters": constant_iters,
            "exp_gamma": exp_gamma,
        }
    )
    click.secho(
        f"\nSOTA::\nTraining parameters: {json.dumps(args, indent=2)}",
        fg="red",
        bold=True,
        color=True,
    )

    model = CIFAR10QuickModel()
    optimizer = get_optimizer(model, args)
    scheduler = get_sota_scheduler(
        optimizer,
        max_iters=args["max_iters"],
        warmup_iters=args["warmup_iters"],
        constant_iters=args["constant_iters"],
        exp_gamma=args["exp_gamma"],
    )
    trainer(
        model=model,
        batch_size=args["batch_size"],
        optimizer=optimizer,
        scheduler=scheduler,
        max_iters=args["max_iters"],
        eval_iters=args["eval_iters"],
        experiment_name="sota_experiment",
    )


@cli.command("sota2")
@click.option(
    "--num-cycles",
    type=int,
    help="Number of cycles for the cyclic learning rate scheduler.",
)
@click.option(
    "--cycle-step-size",
    type=int,
    help="Step size for each cycle in the cyclic learning rate scheduler.",
)
@click.option(
    "--warmup-iters",
    default=0,
    type=int,
    help="Number of iterations for linear warmup phase.",
)
@click.option(
    "--constant-iters",
    default=0,
    type=int,
    help="Number of iterations for constant LR phase after warmup.",
)
@click.option(
    "--exp-gamma",
    default=0.9996,
    type=float,
    help="Decay factor for exponential LR phase.",
)
@click.pass_context
def sota2_experiment(
    ctx: click.core.Context,
    num_cycles: int,
    cycle_step_size: int,
    warmup_iters: int,
    constant_iters: int,
    exp_gamma: float,
):
    """
    Run the SOTA2 learning rate scheduler experiment.
    """
    args = ctx.obj
    args.update(
        {
            "num_cycles": num_cycles,
            "cycle_step_size": cycle_step_size,
            "warmup_iters": warmup_iters,
            "constant_iters": constant_iters,
            "exp_gamma": exp_gamma,
        }
    )
    click.secho(
        f"\nSOTA2::\nTraining parameters: {json.dumps(args, indent=2)}",
        fg="red",
        bold=True,
        color=True,
    )

    model = CIFAR10QuickModel()
    optimizer = get_optimizer(model, args)
    scheduler = get_sota_scheduler2(
        optimizer=optimizer,
        max_iters=args["max_iters"],
        num_cycles=args["num_cycles"],
        cycle_step_size=args["cycle_step_size"],
        warmup_iters=args["warmup_iters"],
        constant_iters=args["constant_iters"],
        exp_gamma=args["exp_gamma"],
    )

    trainer(
        model=model,
        batch_size=args["batch_size"],
        optimizer=optimizer,
        scheduler=scheduler,
        max_iters=args["max_iters"],
        eval_iters=args["eval_iters"],
        experiment_name="sota2_experiment",
    )


@cli.command("cyclic")
@click.option(
    "--step-size",
    default=config.step_size,
    type=int,
    help="Step size for cyclic learning rate scheduler.",
)
@click.option(
    "--mode",
    required=True,
    type=click.Choice(["triangular", "triangular2", "exp_range"], case_sensitive=False),
    help="Mode of the cyclic learning rate scheduler.",
)
@click.option(
    "--phase-num-cycles",
    required=True,
    type=click.STRING,
    help="List of cycles for each phase of the scheduler, e.g. '10,20,30'.",
)
@click.pass_context
def cyclic_experiment(
    ctx: click.core.Context,
    step_size: int,
    mode: str,
    phase_num_cycles: str,
):
    """
    Run the cyclic learning rate scheduler experiment.
    """
    args = ctx.obj
    args.update(
        {
            "step_size": step_size,
            "mode": mode,
            "phase_num_cycles": [int(x) for x in phase_num_cycles.split(",")],
        }
    )
    click.secho(
        f"\nCyclic::\nTraining parameters: {json.dumps(args, indent=2)}",
        fg="red",
        bold=True,
        color=True,
    )

    model = CIFAR10QuickModel()
    optimizer = get_optimizer(model, args)
    scheduler = get_cyclic_scheduler(
        optimizer=optimizer,
        base_lr=args["base_lr"],
        max_lr=args["max_lr"],
        step_size=args["step_size"],
        max_iter=args["max_iters"],
        mode=args["mode"],
        phase_num_cycles=args["phase_num_cycles"],
    )

    trainer(
        model=model,
        batch_size=args["batch_size"],
        optimizer=optimizer,
        scheduler=scheduler,
        max_iters=args["max_iters"],
        eval_iters=args["eval_iters"],
        experiment_name="cyclic_experiment",
    )


if __name__ == "__main__":
    cli()
