from configs.basic_config import cfg


cfg.enable_deep_supervision = False
cfg.loss_type = "bce"
cfg.model_type = "monai"
# cfg.mixup_alpha = 0.20