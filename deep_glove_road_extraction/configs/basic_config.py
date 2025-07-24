from dataclasses import dataclass
import os
from types import SimpleNamespace
from typing import Literal


cfg = SimpleNamespace()

# These modules are to be initalized later in the script.
cfg.fabric = None
cfg.logger = None
cfg.loss_type = None
cfg.model_type = None

cfg.debug = False
cfg.distributed = False
cfg.sync_batchnorm = False
cfg.disable_tqdm = False
cfg.seed = 73
cfg.deterministic = False
cfg.data_dir = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "../deep-glove-road-extraction"
)

if "KAGGLE_KERNEL_RUN_TYPE" in os.environ:
    cfg.data_dir = "/kaggle/input/deepglobe-road-extraction-dataset"
    cfg.cache_dir = "/kaggle/working/cache"


cfg.compile_model = False
cfg.train_ratio = 0.80
cfg.cache_rate = 0.10
cfg.patch_size = (416, 416)
cfg.val_patch_size = (448, 448)
cfg.batch_size = 4
cfg.sub_batch_size = 8  # effective batch size becomes 32
cfg.precision = "32"

cfg.lr = 0.002
cfg.optimizer = "adamw"
cfg.weight_decay = 1e-4
cfg.max_epochs = 30
cfg.warmup_epochs = 2
cfg.constant_epochs = 3
cfg.exp_gamma = 0.9998
cfg.enable_deep_supervision = False

cfg.model_save_path = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "../model_cache/"
)
cfg.prediction_save_path = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "../predictions/"
)

os.makedirs(cfg.model_save_path, exist_ok=True)
os.makedirs(cfg.prediction_save_path, exist_ok=True)



# @dataclass(slots=True)
# class BaseConfig:
#     debug: bool = False
#     disable_tqdm: bool = False
#     distributed: bool = False
#     sync_batchnorm: bool = False

#     ## Data parameters
#     seed: int = 73
#     deterministic: bool = False
#     train_ratio: float = 0.80
#     cache_rate: float = 0.10
#     path_size: tuple[int, int] = (416, 416)
#     val_patch_size: tuple[int, int] = (448, 448)
#     batch_size: int = 4
#     sub_batch_size: int = 8

#     # Directories
#     data_dir: str = os.path.join(
#         os.path.dirname(os.path.abspath(__file__)), "../deep-glove-road-extraction"
#     )
#     model_save_path: str = os.path.join(
#         os.path.dirname(os.path.abspath(__file__)), "../model_cache/"
#     )

#     ## Model parameters

#     lr: float = 0.002
#     optimizer: str = "adamw"
#     weight_decay: float = 1e-4
#     max_epochs: int = 30
#     warmup_epochs: int = 2
#     constant_epochs: int = 3
#     exp_gamma: float = 0.9998
#     enable_deep_supervision: bool = False
#     compile_model: bool = False
#     precision: Literal["32", "32-mixed", "bf16-mixed"] = "32"
#     model_type: Optional[str] = None  # Need to be overriden
#     loss_type: Optional[str] = None  # Need to be overriden
    
    
#     # Additional properties to define in the base config
    
#     backbone: Optional[str] = None  
#     pretrained: bool = False
    

#     def __post_init__(self):
#         if "KAGGLE_KERNEL_RUN_TYPE" in os.environ:
#             self.data_dir = "/kaggle/input/deepglobe-road-extraction-dataset"

#         os.makedirs(self.model_save_path, exist_ok=True)

#         if self.model_type is None:
#             raise ValueError("model_type must be set")
#         if self.loss_type is None:
#             raise ValueError("loss_type must be set")