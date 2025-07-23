import torch
from configs.basic_config import cfg
from models.flexible_unet import BackboneEnum

cfg.loss_type = "dice_focal"
cfg.model_type = "flexible-unet"
cfg.backbone = BackboneEnum.EFFNET_B5

cfg.lr = 0.005
cfg.cache_rate = 0.01
cfg.max_epochs = 35
cfg.warmup_epochs = 3
cfg.constant_epochs = 4

cfg.precision = "bf16-mixed"
cfg.disable_tqdm = True
cfg.compile_model = True
cfg.enable_deep_supervision = True
cfg.sync_batchnorm = (
    torch.cuda.device_count() > 2
)  # If greater than 2 GPUs we have per gpu batch size small than 16 hence we need sync batch norm
cfg.pretrained = True
cfg.distributed = torch.cuda.device_count() > 1
cfg.batch_size = 4 // torch.cuda.device_count()
