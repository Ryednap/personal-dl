from configs.basic_config import cfg
from models.flexible_unet import BackboneEnum


cfg.lr = 0.001
cfg.cache_ratio = 0.001
cfg.enable_deep_supervision = True
cfg.loss_type = "bce_dice"
cfg.model_type = "flexible-unet"
cfg.backbone = BackboneEnum.EFFNET_B0
cfg.pretrained = True
