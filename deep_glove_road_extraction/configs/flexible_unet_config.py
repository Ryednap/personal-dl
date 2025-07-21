import torch
from configs.basic_config import cfg
from models.flexible_unet import BackboneEnum

cfg.loss_type = "bce_dice"
cfg.model_type = "flexible-unet"
cfg.backbone = BackboneEnum.EFFNET_B4

cfg.lr = 0.005
cfg.cache_rate = 0.01
cfg.max_epochs = 35
cfg.warmup_epochs = 3
cfg.constant_epochs = 4

cfg.compile_model = True
cfg.enable_deep_supervision = True
cfg.pretrained = True
cfg.distributed = torch.cuda.device_count() > 1
cfg.batch_size = 4 // torch.cuda.device_count()
