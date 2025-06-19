import logging
from typing import List, Literal
from torch.optim.lr_scheduler import CyclicLR, SequentialLR, ExponentialLR, ConstantLR
from pytorch_toolbelt.optimization.lr_schedules import GradualWarmupScheduler

logger = logging.getLogger(__name__)


def get_cyclic_scheduler(
    optimizer,
    base_lr: float,
    max_lr: float,
    step_size: int,
    max_iter: int,
    mode: Literal["triangular", "triangular2", "exp_range"],
    phase_num_cycles: List[int],
):
    """
    Creates Cyclic LR scheduler.
    Args:
        optimizer: The optimizer for which the scheduler is created.
        base_lr (float): Base learning rate.
        max_lr (float): Maximum learning rate.
        step_size (int): Step size for the scheduler.
        max_iter (int): Maximum number of iterations.
        mode (Literal["triangular", "triangular2", "exp_range"]):he scheduler. After ea Mode of the cyclic learning rate.
        phase_num_cycles (List[int]): List of cycles for each phase of the scheduler. At each phase
        we halven the step_size and 1/10th the base and max learning rate.
    """
    milestones = []
    for i in range(len(phase_num_cycles)):
        phase_iters = phase_num_cycles[i] * 2 * (step_size // (2**i))
        phase_iters += milestones[-1] if len(milestones) > 0 else 0
        if phase_iters > max_iter:
            raise ValueError(
                f"Phase {i} iterations ({phase_iters}) exceed max_iter ({max_iter})."
            )

        milestones.append(phase_iters)

    last_milestone = milestones.pop(-1)
    if last_milestone != max_iter:
        logger.warning(
            f"Last phase iterations ({last_milestone}) do not match max_iter ({max_iter}). Adjusting last phase."
        )

    schedulers = []
    for i in range(len(phase_num_cycles)):
        scheduler = CyclicLR(
            optimizer,
            base_lr=base_lr / (10**i),
            max_lr=max_lr / (10**i),
            step_size_up=step_size // (2**i),
            mode=mode,
            cycle_momentum=False,
            gamma=0.99994,
        )
        schedulers.append(scheduler)

    return SequentialLR(
        optimizer=optimizer,
        schedulers=schedulers,
        milestones=milestones,
    )


def get_sota_scheduler(
    optimizer,
    max_iters: int,
    warmup_iters: int = 0,
    constant_iters: int = 0,
    exp_gamma: float = 0.9996,
):
    """
    Creates a scheduler with optional warmup, constant, and exponential decay phases.

    Args:
        optimizer: Optimizer to wrap.
        max_iters (int): Total number of training iterations.
        warmup_iters (int): Iterations for linear warmup phase.
        constant_iters (int): Iterations for constant LR phase after warmup.
        exp_gamma (float): Decay factor for exponential LR phase.

    Returns:
        A lr_scheduler instance (SequentialLR or single-phase scheduler).
    """
    phases = []
    milestones = []

    # Warmup phase
    if warmup_iters > 0:
        # Determine scheduler after warmup
        if constant_iters > 0:
            post_warmup = ConstantLR(optimizer, factor=1.0, total_iters=constant_iters)
        else:
            post_warmup = ExponentialLR(optimizer, gamma=exp_gamma)

        phases.append(
            GradualWarmupScheduler(
                optimizer=optimizer,
                multiplier=1.0,
                total_epoch=warmup_iters,
                after_scheduler=post_warmup,
            )
        )
        milestones.append(warmup_iters)

    # Constant LR phase (if no warmup or after warmup)
    if constant_iters > 0 and warmup_iters == 0:
        phases.append(ConstantLR(optimizer, factor=1.0, total_iters=constant_iters))
        milestones.append(constant_iters)

    # Exponential decay phase
    # Only add if necessary (either no warmup/constant or after previous phases)
    if not (warmup_iters > 0 and constant_iters == 0):
        # If both warmup and constant run, append decay as last phase
        # If warmup+constant, milestones already include their sum
        phases.append(ExponentialLR(optimizer, gamma=exp_gamma))
        if warmup_iters > 0 and constant_iters > 0:
            milestones = [warmup_iters + constant_iters]

    # Return single scheduler if only one phase
    if len(phases) == 1:
        return phases[0]

    # Multiple phases: wrap in SequentialLR
    return SequentialLR(
        optimizer=optimizer,
        schedulers=phases,
        milestones=milestones,
    )


def get_sota_scheduler2(
    optimizer,
    max_iters: int,
    warmup_iters: int = 0,
    constant_iters: int = 0,
    exp_gamma: float = 0.9999,
):
    """
    Creates a scheduler with optional warmup, constant, and exponential decay phases.

    Args:
        optimizer: Optimizer to wrap.
        max_iters (int): Total number of training iterations.
        warmup_iters (int): Iterations for linear warmup phase.
        constant_iters (int): Iterations for constant LR phase after warmup.
        exp_gamma (float): Decay factor for exponential LR phase.

    Returns:
        A lr_scheduler instance (SequentialLR or single-phase scheduler).
    """
    phases = []
    milestones = []

    # Warmup phase
    if warmup_iters > 0:
        # Determine scheduler after warmup
        if constant_iters > 0:
            post_warmup = ConstantLR(optimizer, factor=1.0, total_iters=constant_iters)
        else:
            post_warmup = ExponentialLR(optimizer, gamma=exp_gamma)

        phases.append(
            GradualWarmupScheduler(
                optimizer=optimizer,
                multiplier=1.0,
                total_epoch=warmup_iters,
                after_scheduler=post_warmup,
            )
        )
        milestones.append(warmup_iters)

    # Constant LR phase (if no warmup or after warmup)
    if constant_iters > 0 and warmup_iters == 0:
        phases.append(ConstantLR(optimizer, factor=1.0, total_iters=constant_iters))
        milestones.append(constant_iters)

    # Exponential decay phase
    # Only add if necessary (either no warmup/constant or after previous phases)
    if not (warmup_iters > 0 and constant_iters == 0):
        # If both warmup and constant run, append decay as last phase
        # If warmup+constant, milestones already include their sum
        phases.append(ExponentialLR(optimizer, gamma=exp_gamma))
        if warmup_iters > 0 and constant_iters > 0:
            milestones = [warmup_iters + constant_iters]

    # Return single scheduler if only one phase
    if len(phases) == 1:
        return phases[0]

    # Multiple phases: wrap in SequentialLR
    return SequentialLR(
        optimizer=optimizer,
        schedulers=phases,
        milestones=milestones,
    )
