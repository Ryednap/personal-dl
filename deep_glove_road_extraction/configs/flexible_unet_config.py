from configs.basic_config import cfg
from models.flexible_unet import BackboneEnum


cfg.lr = 0.002
cfg.cache_rate = 0.01
cfg.enable_deep_supervision = True
cfg.loss_type = "bce_dice"
cfg.model_type = "flexible-unet"
cfg.backbone = BackboneEnum.EFFNET_B3
cfg.pretrained = True
cfg.distributed = True
cfg.batch_size = 2