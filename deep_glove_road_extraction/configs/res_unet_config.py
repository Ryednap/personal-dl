from configs.basic_config import cfg


cfg.lr = 0.001
cfg.cache_ratio = 0.05
# cfg.enable_deep_supervision = True
cfg.loss_type = "bce_dice"
cfg.model_type = "res-unet"
# cfg.mixup_alpha = 0.20
# cfg.weight_decay = 8e-5