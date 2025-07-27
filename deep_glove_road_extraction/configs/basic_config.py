from dataclasses import dataclass
import os
from typing import Literal, Optional, Tuple


class Config:
    """
    Defines the structure of the config to be used in the experimentation.
    """

    # global properties

    debug: bool
    disable_tqdm: bool
    distributed: bool
    sync_batchnorm: bool

    # input data properties
    seed: int
    train_ratio: float
    cache_rate: float
    patch_size: Tuple[int, int]
    val_patch_size: Tuple[int, int]
    batch_size: int
    sub_batch_size: int
    use_mixup: bool

    # data directories
    data_dir: str
    model_save_path: str

    # Training parameters
    lr: float
    optimizer: str
    weight_decay: float
    max_epochs: int
    warmup_epochs: int
    constant_epochs: int
    exp_gamma: float
    enable_deep_supervision: bool
    compile_model: bool
    precision: Literal["32", "16-mixed", "bf16-mixed"]
    model_type: Optional[str]
    loss_type: Optional[str]
    backbone: Optional[str]
    pretrained: bool

    def to_dict(self): ...


@dataclass(slots=True, kw_only=True)
class BaseConfig(Config):
    debug = False
    disable_tqdm = False
    distributed = False
    sync_batchnorm = False

    seed = 73
    train_ratio = 0.80
    cache_rate = 0.10
    patch_size = (416, 416)
    val_patch_size = (448, 448)
    batch_size = 4
    sub_batch_size = 8
    use_mixup = False

    data_dir = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "../deep-glove-road-extraction"
    )

    model_save_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "../model_cache/"
    )

    lr = 0.002
    optimizer = "adamw"
    weight_decay = 1e-4
    max_epochs = 30
    warmup_epochs = 2
    constant_epochs = 3
    exp_gamma = 0.9998
    enable_deep_supervision = False
    compile_model = False
    precision = "32"

    model_type = None  # Needs to be overriden
    loss_type = None  # Needs to be overriden
    backbone = None
    pretrained = False

    def __post_init__(self):
        if "KAGGLE_KERNEL_RUN_TYPE" in os.environ:
            self.data_dir = "/kaggle/input/deepglobe-road-extraction-dataset"
        os.makedirs(self.model_save_path, exist_ok=True)
        if self.model_type is None:
            raise ValueError("model_type must be set")
        if self.loss_type is None:
            raise ValueError("loss_type must be set")

    def to_dict(self):
        """
        Returns a dictionary of all config attributes (including inherited ones),
        with their current values for this instance.
        """
        # Collect all attributes from the class and its parents
        result = {}
        for cls in self.__class__.__mro__:
            if cls is object:
                continue
            for key, value in cls.__dict__.items():
                if not key.startswith("_") and not callable(value):
                    result[key] = getattr(self, key, value)
        # Also include any instance attributes (in case of overrides)
        result.update(self.__dict__)
        return result
