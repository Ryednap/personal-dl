from config.basic_config import cfg


cfg.enable_deep_supervision = False
cfg.loss_type = "bce_dice"
cfg.model_type = "monai"
cfg.mixup_alpha = 0.20