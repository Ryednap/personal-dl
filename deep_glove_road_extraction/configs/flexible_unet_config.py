from dataclasses import dataclass
import torch
from configs.basic_config import cfg
from models.flexible_unet import BackboneEnum

cfg.loss_type = "focal_dice"
cfg.model_type = "flexible-unet"
cfg.backbone = BackboneEnum.EFFNET_B0

cfg.lr = 0.005
cfg.cache_rate = 0.01
cfg.max_epochs = 35
cfg.warmup_epochs = 3
cfg.constant_epochs = 4

# cfg.precision = "32"
cfg.disable_tqdm = True
cfg.compile_model = False
cfg.enable_deep_supervision = True
cfg.sync_batchnorm = (
    torch.cuda.device_count() > 2
)  # If greater than 2 GPUs we have per gpu batch size small than 16 hence we need sync batch norm
cfg.pretrained = True
cfg.distributed = True
cfg.batch_size = 2



# @dataclass(slots=True)
# class FlexibleUnetConfig(BaseConfig):
    
#     model_type = "flexible-unet"
#     loss_type = "focal_dice"
#     backbone: BackboneEnum = BackboneEnum.EFFNET_B0
#     pretrained: bool = True
    
#     lr = 0.005
#     cache_rate = 0.01
#     max_epochs = 35
#     warmup_epochs = 3
#     constant_epochs = 4
#     disable_tqdm: bool = True
#     compile_model: bool = False
#     enable_deep_supervision: bool = True
    
#     def __post_init__(self):
#         super().__post_init__()
        
#         self.sync_batchnorm = (torch.cuda)