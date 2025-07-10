import os
from matplotlib import pyplot as plt
import torch
import cv2
import json
from tqdm import tqdm
from monai.networks import nets as monai_nets
from monai.inferers import sliding_window_inference
from monai.data import decollate_batch
from monai.metrics.meaniou import MeanIoU
from monai.metrics import DiceMetric
from monai.utils.enums import BlendMode

import utils

try:
    plt.switch_backend("TkAgg")
except Exception:
    print("Can't switch to TkAgg")


def test(cfg):

    annot_json = json.load(
        open(os.path.join(cfg.data_dir, "test", "_annotations.coco.json"), "r")
    )

    test_loader = utils.get_loader(cfg, annot_json, mode="test")
    model = monai_nets.UNet(
        spatial_dims=2,
        in_channels=1,
        out_channels=1,
        channels=(16, 32, 64, 128, 256, 512),
        strides=(2, 2, 2, 2, 2),
        num_res_units=2,
        norm="BATCH",
    ).to(utils.get_device())

    model.load_state_dict(
        torch.load(
            os.path.join(cfg.model_save_path, "best_model.pth"),
            map_location=utils.get_device(),
        )
    )
    model.eval()

    iou_metric = MeanIoU(
        include_background=True, ignore_empty=True, reduction="mean_batch"
    )
    dice_metric = DiceMetric()

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Testing", disable=cfg.disable_tqdm):
            filenames = batch["filename"]
            images = batch["input"].to(utils.get_device())
            labels = batch["label"].to(utils.get_device())
            # print(images.shape, labels.shape)

            preds = sliding_window_inference(
                inputs=images,
                roi_size=cfg.patch_size,
                sw_batch_size=cfg.batch_size,
                predictor=model,
                mode=BlendMode.GAUSSIAN,
            )
            outputs = [cfg.post_trans(i) for i in decollate_batch(preds)]
            outputs = torch.stack(outputs, dim=0).to(utils.get_device())

            iou_metric(y_pred=outputs, y=labels)
            dice_metric(y_pred=outputs, y=labels)

            outputs = [i.cpu().numpy() for i in outputs]

            for hmap, output, filename in zip(preds, outputs, filenames):
                output_path = os.path.join(cfg.prediction_save_path, filename)
                heatmap_path = os.path.join(
                    cfg.prediction_save_path, f"heatmap_{filename}"
                )
                os.makedirs(os.path.dirname(output_path), exist_ok=True)
                cv2.imwrite(output_path, output[0] * 255)

                fig, ax = plt.subplots(frameon=False)
                ax.imshow(hmap[0].cpu().numpy(), cmap="jet")
                ax.axis("off")  # hide ticks and frame
                plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
                fig.savefig(heatmap_path, dpi=300, bbox_inches="tight", pad_inches=0)
                plt.close(fig)

    mean_iou = iou_metric.aggregate()
    mean_dice = dice_metric.aggregate()
    assert torch.is_tensor(mean_iou)
    assert torch.is_tensor(mean_dice)

    mean_dice = mean_dice.item()
    mean_iou = mean_iou.item()

    print(f"Mean IoU: {mean_iou:.4f}")
    print(f"Mean Dice: {mean_dice:.4f}")
