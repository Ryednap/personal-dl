# cfg.mixup_alpha = 0.20

from dataclasses import dataclass
import torch
from configs.basic_config import BaseConfig


@dataclass(slots=True, kw_only=True)
class MonaiNetConfig(BaseConfig):
    model_type = "monai"
    loss_type = "bce"
    enable_deep_supervision = False
    
    batch_size = 1
    sub_batch_size = 2
    precision = "bf16-mixed"
