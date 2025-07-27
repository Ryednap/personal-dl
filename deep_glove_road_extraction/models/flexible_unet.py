from enum import StrEnum
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Beta

from monai.networks.nets.flexible_unet import (
    SegmentationHead,
    UNetDecoder,
    FLEXUNET_BACKBONE,
)


class BackboneEnum(StrEnum):
    EFFNET_B0 = "efficientnet-b0"
    EFFNET_B1 = "efficientnet-b1"
    EFFNET_B2 = "efficientnet-b2"
    EFFNET_B3 = "efficientnet-b3"
    EFFNET_B4 = "efficientnet-b4"
    EFFNET_B5 = "efficientnet-b5"
    EFFNET_B6 = "efficientnet-b6"
    EFFNET_B7 = "efficientnet-b7"
    EFFNET_B8 = "efficientnet-b8"
    EFFNET_B12 = "efficientnet-b12"
    RESNET_10 = "resnet10"
    RESNET_18 = "resnet18"
    RESNET_34 = "resnet34"
    RESNET_50 = "resnet50"
    RESNET_101 = "resnet101"


class PatchedUnetDecoder(UNetDecoder):
    """
    Decoder that can be used for deep supervision. It outputs all the decoded features
    at all levels of input encoder skip connection.
    """

    def forward(self, features: list[torch.Tensor], num_skips: int = 4):

        # features: [feat0, feat1, ....., featN] from encoder, feat0 is input, featN is deepest

        deepest_features = features[-1]  # usually bottleneck feature
        skip_features = features[:-1]  # all except last feature

        out_features = []
        x = deepest_features
        out_features.append(x)

        # Iterate through decoder blocks, pariting with skips unit
        # we've used all the num_skips
        for idx, block in enumerate(self.blocks):
            if idx < num_skips:
                skip = skip_features[-1 - idx]  # take from end
            else:
                skip = None

            x = block(x, skip)
            out_features.append(x)

        return out_features


class FlexibleUnet(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        backbone: BackboneEnum,
        pretrained: bool = False,
        decoder_channels=(256, 128, 64, 32, 16),
        spatial_dims=2,
        norm=("batch", {"eps": 1e-3, "momentum": 0.1}),
        act=("relu", {"inplace": True}),
        dropout=0.0,
        decoder_bias=False,
        upsample="nontrainable",
        pre_conv="default",
        interp_mode="nearest",
        is_pad=True,
    ):
        super().__init__()

        if backbone not in FLEXUNET_BACKBONE.register_dict:
            raise ValueError(f"Backbone `{backbone}` not found.")

        # --- build Encoder ---
        cfg = FLEXUNET_BACKBONE.register_dict[backbone]
        EncoderClass = cfg["type"]
        encoder_params = cfg["parameter"].copy()
        encoder_params.update(
            {
                "spatial_dims": spatial_dims,
                "in_channels": in_channels,
                "pretrained": pretrained,
            }
        )
        self.encoder = EncoderClass(**encoder_params)
        num_encoder_feats = cfg["feature_number"]

        if num_encoder_feats > len(decoder_channels):
            raise ValueError("Too many encoder outputs for given decoder channels")

        # Only keep as many decoder channels as we have encoder features
        decoder_channels = decoder_channels[:num_encoder_feats]
        self.num_skips = num_encoder_feats - 1

        # --- build Decoder ---
        encoder_channels = tuple([in_channels] + list(cfg["feature_channel"]))
        self.decoder = PatchedUnetDecoder(
            spatial_dims=spatial_dims,
            encoder_channels=encoder_channels,
            decoder_channels=tuple(decoder_channels),
            act=act,
            norm=norm,
            dropout=dropout,
            bias=decoder_bias,
            upsample=upsample,
            interp_mode=interp_mode,
            pre_conv=pre_conv,
            align_corners=None,
            is_pad=True,
        )

        # --- build Segmentation heads for all but the last (smallest) feature map ---
        self.seg_heads = nn.ModuleList()
        for ch in decoder_channels[:-1]:
            head = SegmentationHead(
                spatial_dims=spatial_dims,
                in_channels=ch,
                out_channels=out_channels,
                kernel_size=3,
                act=None,
            )
            self.seg_heads.append(head)

    def forward(self, x: torch.Tensor):

        encoder_outputs = self.encoder(x)
        decoder_outputs = self.decoder(encoder_outputs, self.num_skips)

        mid_features = decoder_outputs[1:-1]

        seg_outputs = []
        for feat, head in zip(mid_features, self.seg_heads):
            seg_outputs.append(head(feat))

        if self.training:
            return seg_outputs
        else:
            return F.interpolate(
                input=seg_outputs[-1],
                scale_factor=2,
                mode="bilinear",
                align_corners=True,
            )


if __name__ == "__main__":
    model = FlexibleUnet(
        pretrained=True,
        in_channels=1,
        out_channels=1,
        backbone=BackboneEnum.EFFNET_B0,
    )

    sample_input = torch.randint(0, 255, (1, 1, 224, 224)).float()
    sample_output = model(sample_input)
    for out in sample_output:
        print(out.shape)
