from dataclasses import dataclass

import torch
from configs.basic_config import BaseConfig
from models.flexible_unet import BackboneEnum


@dataclass(slots=True, kw_only=True)
class FlexibleUnetConfig(BaseConfig):

    model_type = "flexible-unet"
    loss_type = "focal_dice"
    backbone: BackboneEnum = BackboneEnum.EFFNET_B5
    pretrained: bool = True
    precision = "bf16-mixed"

    lr = 0.005
    cache_rate = 0.05
    max_epochs = 50
    warmup_epochs = 4
    constant_epochs = 6
    batch_size = 4 // torch.cuda.device_count()

    disable_tqdm: bool = False
    compile_model: bool = False
    enable_deep_supervision: bool = True
    distributed = True

    def __post_init__(self):
        BaseConfig.__post_init__(self)

        self.sync_batchnorm = self.batch_size * self.sub_batch_size <= 8
