import torch
import os
import cv2
import numpy as np
from torch.utils.data import Dataset
from monai import data as md


def collate_fn(batch):
    """
    Ensure that the `input` and `label` in the batch is a (x, H, W) tensor

    """
    data = {
        "input": torch.cat([item["input"] for item in batch]),
        "label": torch.cat([item["label"] for item in batch]),
    }
    if "filename" in batch[0]:
        data["filename"] = [item["filename"] for item in batch]

    return data


class CustomDataset(Dataset):
    def __init__(self, cfg, annot_json, aug, mode="train"):
        self.cfg = cfg
        self.mode = mode
        self.aug = aug
        self.images = annot_json["images"]
        self.annots = annot_json["annotations"]

        data = [
            self.load_one(idx)
            for idx in range(len(self.images))
            if self.annots[idx]["category_id"] == 2
        ]
        self.data = md.CacheDataset(
            data,
            transform=cfg.static_transforms,
            copy_cache=False,
        )

    def load_one(self, idx: int):
        """
        Load a single example from the disk for the idx'th annotation.
        """
        img_path = os.path.join(
            self.cfg.data_dir, self.mode, self.images[idx]["file_name"]
        )
        image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        H, W = self.images[idx]["height"], self.images[idx]["width"]
        mask = np.zeros((H, W), dtype=np.uint8)

        for polygon in self.annots[idx]["segmentation"]:
            pts = np.array(polygon, dtype=np.int32).reshape((-1, 2))
            cv2.fillPoly(mask, [pts], color=1)  # type: ignore

        return {
            "image": np.array(image, dtype=np.uint8),
            "label": mask,
        }

    def __getitem__(self, idx):
        pass


class TrainDataset(CustomDataset):

    def __init__(self, cfg, annot_json, aug, mode="train"):
        super().__init__(cfg, annot_json, aug, mode)
        self.monai_ds = md.CacheDataset(data=self.data, transform=aug, copy_cache=False)

    def __len__(self):
        return len(self.monai_ds)

    def __getitem__(self, idx):

        # Since training augmentation is guranteed to return k samples per training example
        # we have a list of those samples. Each image is (1, H, W)
        subsamples_list = self.monai_ds[idx]
        input_images = [item["image"] for item in subsamples_list]
        input_labels = [item["label"] for item in subsamples_list]

        return {
            "input": torch.stack(input_images, dim=0),
            "label": torch.stack(input_labels, dim=0),
        }


class ValidDataset(CustomDataset):

    def __init__(self, cfg, annot_json, aug, mode="valid"):
        super().__init__(cfg, annot_json, aug, mode)
        self.monai_ds = md.CacheDataset(
            data=self.data,
            transform=aug,
            copy_cache=False,
        )

    def __len__(self):
        return len(self.monai_ds)

    def __getitem__(self, idx):

        # Validation has entire image and label as input
        input_images = self.monai_ds[idx]["image"]
        input_labels = self.monai_ds[idx]["label"]

        return {
            # Need to add an extra dimension (1, 1, H, W)
            "input": input_images.unsqueeze(0),
            "label": input_labels.unsqueeze(0),
        }


class TestDataset(CustomDataset):

    def __init__(self, cfg, annot_json, aug, mode="test"):
        super().__init__(cfg, annot_json, aug, mode)
        self.monai_ds = self.data

    def __len__(self):
        return len(self.monai_ds)

    def __getitem__(self, idx):
        input_images = self.monai_ds[idx]["image"]
        input_labels = self.monai_ds[idx]["label"]
        file_names = self.images[idx]["file_name"]

        return {
            "input": input_images.unsqueeze(0),
            "label": input_labels.unsqueeze(0),
            "filename": file_names,
        }


if __name__ == "__main__":
    import json
    from config.basic_config import cfg
    from torch.utils.data import DataLoader
    import matplotlib.pyplot as plt

    plt.switch_backend("TkAgg")

    annot_json = json.load(
        open(os.path.join(cfg.data_dir, "train", "_annotations.coco.json"))
    )
    dataset = TrainDataset(cfg, annot_json, cfg.train_aug, mode="train")
    print(f"Dataset length: {len(dataset)}")
    print(f"Sample data: {dataset[0]}")
    print(f"Sample input shape: {dataset[0]['input'].shape}")
    print(f"Sample label shape: {dataset[0]['label'].shape}")

    loader = DataLoader(
        dataset,
        batch_size=2,
        shuffle=True,
        num_workers=cfg.num_workers,
        collate_fn=collate_fn,
    )
    for batch in loader:
        print(f"Batch input shape: {batch['input'].shape}")
        print(f"Batch label shape: {batch['label'].shape}")
        break

    # visualie a batch
    batch = next(iter(loader))

    fig, axes = plt.subplots(batch["input"].shape[0], 2, figsize=(16, 16))

    for i in range(batch["input"].shape[0]):
        axes[i, 0].imshow(batch["input"][i, 0].cpu().numpy(), cmap="gray")
        axes[i, 0].set_title("Input Image")
        axes[i, 1].imshow(batch["label"][i, 0].cpu().numpy(), cmap="gray")
        axes[i, 1].set_title("Label Image")
    plt.tight_layout()
    plt.show()
