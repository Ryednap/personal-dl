import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from monai.networks.nets.flexible_unet import (
    SegmentationHead,
    UNetDecoder,
)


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


class TimmUnet(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        pretrained: bool = True,
        norm=("batch", {"eps": 1e-3, "momentum": 0.1}),
        act=("relu", {"inplace": True}),
        dropout=0.0,
        decoder_bias=False,
        upsample="nontrainable",
        pre_conv="default",
        interp_mode="nearest",
    ):
        super().__init__()

        self.encoder = timm.create_model(
            model_name="timm/swinv2_tiny_window16_256.ms_in1k",
            pretrained=pretrained,
            features_only=True,
            num_classes=1,
            in_chans=in_channels,
        )

        encoder_channels = self.encoder.feature_info.channels()
        num_encoder_feats = len(encoder_channels)
        self.num_skips = num_encoder_feats - 1

        # --- build Decoder ---
        encoder_channels = [in_channels] + encoder_channels
        decoder_channels = (768, 384, 192, 96)
        self.decoder = PatchedUnetDecoder(
            spatial_dims=2,
            encoder_channels=encoder_channels,
            decoder_channels=decoder_channels,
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

        self.seg_heads = nn.ModuleList()
        for ch in decoder_channels[:-1]:
            head = SegmentationHead(
                spatial_dims=2,
                in_channels=ch,
                out_channels=out_channels,
                kernel_size=3,
                act=None,
            )
            self.seg_heads.append(head)

    def forward(self, x: torch.Tensor):

        encoder_outputs = self.encoder(x)
        

        for i in range(len(encoder_outputs)):
            encoder_outputs[i] = encoder_outputs[i].permute(0, 3, 1, 2)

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
    model = TimmUnet(
        pretrained=True,
        in_channels=1,
        out_channels=1,
    )

    sample_input = torch.randint(0, 255, (1, 1, 256, 256)).float()
    sample_output = model(sample_input)
    for out in sample_output:
        print(out.shape)
