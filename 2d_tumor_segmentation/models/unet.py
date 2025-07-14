import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):

    def __init__(self, in_channels: int, out_channels: int, mid_channels=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels

        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels, eps=1e-3),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels, eps=1e-3),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.double_conv(x)


class Upsample(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        mode="nearest",
        deep_supervision=False,
    ):
        super().__init__()

        self.mode = mode
        self.deep_supervision = deep_supervision
        self.in_channels = in_channels = in_channels
        self.out_channels = out_channels

        self.upsample = nn.Upsample(scale_factor=2, mode=self.mode)
        self.conv = DoubleConv(in_channels=in_channels, out_channels=out_channels)

    def forward(self, x, x_encoder):
        out = self.upsample(x)
        out = torch.cat([x_encoder, out], dim=1)

        return self.conv(out)


class PredictionHead(nn.Module):
    def __init__(self, in_channels: list[int]):
        super().__init__()

        self.prediction_heads = nn.ModuleList()
        for channel in in_channels:
            self.prediction_heads.append(
                nn.Sequential(
                    nn.Conv2d(
                        in_channels=channel,
                        out_channels=channel // 2,
                        kernel_size=3,
                        padding=1,
                    ),
                    nn.BatchNorm2d(channel // 2, eps=1e-3),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(in_channels=channel // 2, out_channels=1, kernel_size=1),
                )
            )

    def forward(self, x: list[torch.Tensor]):
        outputs = []
        for i, x_in in enumerate(x):
            outputs.append(self.prediction_heads[i](x_in))
        return outputs


class Unet(nn.Module):
    def __init__(self, in_channels, n_classes, mode="nearest", deep_supervision=False):
        super().__init__()

        self.mode = mode
        self.deep_supervision = deep_supervision
        self.in_channels = in_channels
        self.n_classes = n_classes

        self.block1 = nn.Sequential(
            DoubleConv(in_channels=self.in_channels, out_channels=64),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.block2 = nn.Sequential(
            DoubleConv(in_channels=64, out_channels=128),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.block3 = nn.Sequential(
            DoubleConv(in_channels=128, out_channels=256),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.block4 = nn.Sequential(
            DoubleConv(in_channels=256, out_channels=512),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.block5 = nn.Sequential(
            DoubleConv(in_channels=512, out_channels=1024),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        self.bottleneck = nn.Sequential(
            nn.Conv2d(1024, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512, eps=1e-3),
            nn.ReLU(inplace=True),
        )

        self.upsample_block1 = Upsample(
            in_channels=1024, out_channels=256, mode=self.mode
        )
        self.upsample_block2 = Upsample(
            in_channels=512, out_channels=128, mode=self.mode
        )
        self.upsample_block3 = Upsample(
            in_channels=256, out_channels=64, mode=self.mode
        )
        self.upsample_block4 = Upsample(
            in_channels=128, out_channels=64, mode=self.mode
        )

        if self.deep_supervision:
            self.head = PredictionHead([64, 64, 128, 256, 512])
        else:
            self.head = PredictionHead([64])

    def forward(self, x):
        # Assume input (B, 1, 224, 224)

        x1 = self.block1(x)  # (B, 64, 112, 112)
        x2 = self.block2(x1)  # (B, 128, 56, 56)
        x3 = self.block3(x2)  # (B, 256, 28, 28)
        x4 = self.block4(x3)  # (B, 512, 14, 14)
        x5 = self.block5(x4)  # (B, 1024 7, 7)

        out1 = self.bottleneck(x5)
        out2 = self.upsample_block1(out1, x4)  # (B, 256, 14, 14)
        out3 = self.upsample_block2(out2, x3)  # (B, 128, 28, 28)
        out4 = self.upsample_block3(out3, x2)  # (B, 64, 56, 56)
        out5 = self.upsample_block4(out4, x1)  # (B, 64, 112, 112)

        if self.deep_supervision and self.training:
            outs = self.head([out5, out4, out3, out2, out1])
            return outs
        else:
            mask = self.head([out5])[0]
            mask = F.interpolate(mask, scale_factor=2, mode="nearest")
            return mask
