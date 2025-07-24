from dataclasses import dataclass
import torch
from configs.basic_config import BaseConfig


@dataclass(slots=True)
class ResUnetConfig(BaseConfig):
    model_type = "res-unet"
    loss_type = "bce_dice"

    lr = 0.002
    cache_rate = 0.01

    enable_deep_supervision: bool = True
