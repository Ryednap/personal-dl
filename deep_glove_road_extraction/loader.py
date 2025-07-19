from typing import Literal, Sequence
import torch
import os
import cv2
import numpy as np
from torch.utils.data import DataLoader, Dataset
from monai import data as md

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
        image_paths: list[str],
        mask_paths: list[str],
        mode: Literal["train", "valid"],
    ):
        super().__init__()

        self.cfg = cfg
        self.mode = mode

        data_list = [
            {
                "image": os.path.join(cfg.data_dir, image_path),
                "label": os.path.join(cfg.data_dir, mask_path),
            }
            for image_path, mask_path in zip(image_paths, mask_paths)
        ]
        data_list = [self.load_one(path_dict) for path_dict in data_list]

        base_ds = md.CacheDataset(
            data_list,
            transform=cfg.static_transforms,
            cache_rate=cfg.cache_rate,
            copy_cache=False,
        )
        transform = cfg.train_aug if mode == "train" else None

        self.monai_ds = md.Dataset(base_ds, transform=transform)

    def __len__(self):
        return len(self.monai_ds)

    def load_one(self, path_dict):
        image_path = path_dict["image"]
        mask_path = path_dict["label"]

        image = cv2.imread(image_path, cv2.IMREAD_COLOR_RGB)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        return {
            "input": np.transpose(np.array(image, dtype=np.uint8), (2, 0, 1)),
            "label": np.array(mask, dtype=np.uint8)[np.newaxis, :, :],
        }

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
