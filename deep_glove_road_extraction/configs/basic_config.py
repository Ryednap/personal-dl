import os
from types import SimpleNamespace


cfg = SimpleNamespace()

# These modules are to be initalized later in the script.
cfg.fabric = None
cfg.logger = None
cfg.loss_type = None
cfg.model_type = None

cfg.debug = False
cfg.distributed = False
cfg.disable_tqdm = False
cfg.seed = 73
cfg.deterministic = False
cfg.data_dir = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "../deep-glove-road-extraction"
)

if "KAGGLE_KERNEL_RUN_TYPE" in os.environ:
    cfg.data_dir = "/kaggle/input/deepglobe-road-extraction-dataset"
    cfg.cache_dir = "/kaggle/working/cache"


cfg.train_ratio = 0.80
cfg.cache_rate = 0.10
cfg.patch_size = (320, 320)
cfg.val_patch_size = (356, 356)
cfg.batch_size = 4
cfg.sub_batch_size = 8  # effective batch size becomes 32
cfg.precision = "32"

cfg.lr = 0.002
cfg.optimizer = "adamw"
cfg.weight_decay = 1e-4
cfg.max_iters = 31125  # 25 epochs
cfg.warmup_iters = 2490  # 2 epochs
cfg.constant_iters = 3735  # 3 epochs
cfg.exp_gamma = 0.9998
cfg.val_interval = 1245
cfg.enable_deep_supervision = False

cfg.model_save_path = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "../model_cache/"
)
cfg.prediction_save_path = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "../predictions/"
)

os.makedirs(cfg.model_save_path, exist_ok=True)
os.makedirs(cfg.prediction_save_path, exist_ok=True)
