from typing import Literal, Sequence
import numpy as np
import torch
import os
import cv2
from torch.utils.data import Dataset
from monai import data as md
from monai import transforms as mt

import utils

cv2.setNumThreads(0)


def collate_fn(batch):
    """
    Ensure that the `input` and `label` in the batch is a (x, H, W) tensor

    """
    return {
        "input": torch.cat([item["input"] for item in batch]),
        "label": torch.cat([item["label"] for item in batch]),
    }


class CustomDataset(Dataset):

    def __init__(
        self,
        cfg,
        device,
        image_paths: list[str],
        mask_paths: list[str],
        mode: Literal["train", "valid"],
    ):
        super().__init__()
        self.mode = mode

        data_list = [
            {
                "image": os.path.join(cfg.data_dir, image_path),
                "label": os.path.join(cfg.data_dir, mask_path),
            }
            for image_path, mask_path in zip(image_paths, mask_paths)
        ]

        patch_size = cfg.val_patch_size if mode == "valid" else cfg.patch_size
        transforms = utils.get_transforms(
            device=device,
            patch_size=patch_size,
            sub_batch_size=cfg.sub_batch_size,
            mode=mode,
        )
        self.monai_ds = md.CacheDataset(
            data_list,
            transform=transforms,
            cache_rate=cfg.cache_rate,
            copy_cache=False,
            num_workers=os.cpu_count() // torch.cuda.device_count(),
        )

    def __len__(self):
        return len(self.monai_ds)

    def __getitem__(self, idx):
        if self.mode == "train":
            subsamples_list = self.monai_ds[idx]
            input_images = [item["image"] for item in subsamples_list]
            input_labels = [item["label"] for item in subsamples_list]

            return {
                "input": torch.stack(input_images, dim=0),
                "label": torch.stack(input_labels, dim=0),
            }
        else:
            input_images = self.monai_ds[idx]["image"]
            input_labels = self.monai_ds[idx]["label"]

        return {
            # Need to add an extra dimension (1, 1, H, W)
            "input": input_images.unsqueeze(0),
            "label": input_labels.unsqueeze(0),
        }


class CustomLoadImaged(mt.transform.Transform):
    def __init__(self, keys: Sequence[str], device):
        super().__init__()
        self.keys = keys
        self.device = device

    def __call__(self, data):
        image = cv2.imread(data["image"], cv2.IMREAD_COLOR_RGB).transpose(2, 0, 1)
        mask = cv2.imread(data["label"], cv2.IMREAD_GRAYSCALE)[np.newaxis, :, :]
        mask = np.where(mask >= 128, 1, 0)

        return {
            "image": torch.from_numpy(image).to(self.device),
            "label": torch.from_numpy(mask).to(self.device, dtype=torch.float32),
        }
