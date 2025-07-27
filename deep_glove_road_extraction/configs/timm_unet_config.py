from dataclasses import dataclass

import torch
from configs.basic_config import BaseConfig


@dataclass(slots=True, kw_only=True)
class TimmUnetConfig(BaseConfig):

    model_type = "timm-unet"
    loss_type = "focal_dice"
    pretrained: bool = True
    precision = "bf16-mixed"

    patch_size = (256, 256)
    val_patch_size = (256, 256)

    lr = 0.005
    cache_rate = 0.01
    max_epochs = 40
    warmup_epochs = 2
    constant_epochs = 3
    batch_size = 6 // torch.cuda.device_count()
    sub_batch_size = 16
    use_mixup = True

    disable_tqdm: bool = False
    compile_model: bool = True
    enable_deep_supervision: bool = True
    distributed = False

    def __post_init__(self):
        BaseConfig.__post_init__(self)

        self.sync_batchnorm = self.batch_size * self.sub_batch_size < 8
