import os
import numpy as np
import torch
from types import SimpleNamespace
from monai import data as md
from monai import transforms as mt


# cv2.setNumThreads(0)
cfg = SimpleNamespace()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

cfg.debug = False
cfg.cache_rate = 0.10

cfg.seed = 73
cfg.deterministic = False
cfg.data_dir = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "../deep-glove-road-extraction"
)
if "KAGGLE_KERNEL_RUN_TYPE" in os.environ:
    cfg.data_dir = "/kaggle/input/deepglobe-road-extraction-dataset"
    cfg.cache_dir = "/kaggle/working/cache"

cfg.disable_tqdm = False


cfg.patch_size = (320, 320)
cfg.val_patch_size = (356, 356)
cfg.batch_size = 8
cfg.sub_batch_size = 4  # effective batch size becomes 32
cfg.num_workers = 0
cfg.lr = 0.002
cfg.optimizer = "adamw"
cfg.weight_decay = 1e-4
cfg.max_iters = 62220
cfg.warmup_iters = 3110
cfg.constant_iters = 6220
cfg.exp_gamma = 0.9999
cfg.val_interval = 622
cfg.train_ratio = 0.80

cfg.model_save_path = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "../model_cache/"
)
cfg.prediction_save_path = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "../predictions/"
)

cfg.loss_type = None
cfg.model_type = None
cfg.enable_deep_supervision = False


# md.set_track_meta(False)  # Disable metadata tracking for performance
cfg.static_transforms = mt.Compose(
    [
        mt.LoadImaged(
            keys=["image", "label"],
            dtype=np.uint8,
            ensure_channel_first=True,
            simple_keys=True,
            reader="PILReader",
        ),
        mt.Lambdad(keys="label", func=lambda x: x[0:1]),
        mt.ToDeviced(
            keys=["image", "label"],
            device=device,
        ),
        mt.AsDiscreted(keys="label", threshold=128),
        mt.NormalizeIntensityd(keys=["image"]),
        mt.FgBgToIndicesd(
            keys="label",
            fg_postfix="_fg",
            bg_postfix="_bg",
            image_key="image",
        ),
    ]
)

cfg.train_aug = mt.Compose(
    [
        mt.RandCropByPosNegLabeld(
            keys=["image", "label"],
            spatial_size=cfg.patch_size,
            num_samples=cfg.sub_batch_size,
            pos=0.60,
            neg=0.40,
            label_key="label",
            fg_indices_key="label_fg",
            bg_indices_key="label_bg",
        ),
        mt.RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
        mt.RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=1),
        mt.RandRotate90d(keys=["image", "label"], prob=0.5, spatial_axes=(0, 1)),
    ]
)

cfg.post_trans = mt.Compose(
    [mt.Activations(sigmoid=True), mt.AsDiscrete(threshold=0.5)]
)
