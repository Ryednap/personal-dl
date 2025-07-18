import torch
import torch.nn as nn
import torch.nn.functional as F


def conv(
    in_channels: int,
    out_channels: int,
    kernel_size: int = 3,
    paddding: int = 1,
    stride: int = 1,
    activation=True,
):
    """
    Convolution block that contains sequence of Conv -> BN -> RelU (inplace).
    """
    return nn.Sequential(
        nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            padding=paddding,
            stride=stride,
            bias=False,
        ),
        nn.BatchNorm2d(out_channels, eps=1e-3),
        nn.ReLU(inplace=True) if activation else nn.Identity(),
    )


class IdentityBlock(nn.Module):
    """
    Residual block that contains DoubleConv with Identity skip connection.
    The output channels from this block is same as input channels.
    """

    def __init__(self, in_channels: int, mid_channels: int):
        super().__init__()
        self.in_channels = in_channels
        self.mid_channels = mid_channels

        self.conv1 = conv(in_channels, mid_channels, kernel_size=3, paddding=1)
        self.conv2 = conv(
            mid_channels, in_channels, kernel_size=3, paddding=1, activation=False
        )

    def forward(self, x):
        y = self.conv1(x)
        y = self.conv2(y)

        return F.relu(y + x, inplace=True)


class ConvBlock(nn.Module):
    """
    Residual block that contains DoubleConv with 1x1 Conv transformation in skip connection.
    This is used to change the channel dimension for given `in_channels` to `out_channels`.
    """

    def __init__(self, in_channels: int, mid_channels: int, out_channels: int):
        super().__init__()

        self.in_channels = in_channels
        self.mid_channels = mid_channels
        self.out_channels = out_channels

        self.conv1 = conv(in_channels, mid_channels, kernel_size=3, paddding=1)
        self.conv2 = conv(
            mid_channels, out_channels, kernel_size=3, paddding=1, activation=False
        )

        self.skip_conv = conv(
            in_channels, out_channels, kernel_size=1, paddding=0, activation=False
        )

    def forward(self, x):
        y = self.conv1(x)
        y = self.conv2(y)

        return F.relu(self.skip_conv(x) + y, inplace=True)


class UpSampleBlock(nn.Module):
    """
    UpSampling block that contains 2x upsampling followed by a Conv module.
    Note: The passed `in_channels` should be total of previous layer's channel +
          encoder_path output's channel.
    """

    def __init__(self, in_channels: int, out_channels: int, upsample_mode="nearest"):
        super().__init__()

        self.upsample_mode = upsample_mode
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.upsample = nn.Upsample(scale_factor=2, mode=self.upsample_mode)

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels, eps=1e-3),
            nn.ReLU(inplace=True),
        )

    def forward(self, x, x_encoder):
        out = self.upsample(x)
        out = torch.concat([x_encoder, out], dim=1)  # Channel dimension
        return self.conv(out)


class PredictionHead(nn.Module):
    def __init__(self, in_channels: list[int], num_classes: int):
        super().__init__()

        self.prediction_heads = nn.ModuleList()
        for channel in in_channels:
            self.prediction_heads.append(
                nn.Sequential(
                    conv(
                        in_channels=channel,
                        out_channels=channel // 4,
                        kernel_size=3,
                        paddding=1,
                    ),
                    conv(
                        in_channels=channel // 4,
                        out_channels=num_classes,
                        kernel_size=1,
                        paddding=0,
                        activation=False,
                    ),
                )
            )

    def forward(self, x: list[torch.Tensor]):
        outputs = []
        for i, x_in in enumerate(x):
            outputs.append(self.prediction_heads[i](x_in))
        return outputs


class ResUnet(nn.Module):
    def __init__(self, in_channels: int, num_classes: int, deep_supervision=False):
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.deep_supervision = deep_supervision

        self.block1 = nn.Sequential(
            ConvBlock(in_channels=in_channels, mid_channels=64, out_channels=64),
            nn.MaxPool2d(kernel_size=2, stride=2),
            IdentityBlock(in_channels=64, mid_channels=32),
        )
        self.block2 = nn.Sequential(
            ConvBlock(in_channels=64, mid_channels=64, out_channels=128),
            nn.MaxPool2d(kernel_size=2, stride=2),
            IdentityBlock(in_channels=128, mid_channels=64),
        )
        self.block3 = nn.Sequential(
            ConvBlock(in_channels=128, mid_channels=128, out_channels=256),
            nn.MaxPool2d(kernel_size=2, stride=2),
            IdentityBlock(in_channels=256, mid_channels=128),
        )
        self.block4 = nn.Sequential(
            ConvBlock(in_channels=256, mid_channels=256, out_channels=512),
            nn.MaxPool2d(kernel_size=2, stride=2),
            IdentityBlock(in_channels=512, mid_channels=256),
        )
        self.block5 = nn.Sequential(
            ConvBlock(in_channels=512, mid_channels=512, out_channels=1024),
            nn.MaxPool2d(kernel_size=2, stride=2),
            IdentityBlock(in_channels=1024, mid_channels=512),
        )

        self.bottleneck = conv(
            in_channels=1024, out_channels=512, kernel_size=3, paddding=1
        )

        self.upsample_block1 = UpSampleBlock(
            in_channels=1024, out_channels=256, upsample_mode="nearest"
        )
        self.upsample_block2 = UpSampleBlock(
            in_channels=512, out_channels=128, upsample_mode="nearest"
        )
        self.upsample_block3 = UpSampleBlock(
            in_channels=256, out_channels=64, upsample_mode="nearest"
        )
        self.upsample_block4 = UpSampleBlock(
            in_channels=128, out_channels=64, upsample_mode="nearest"
        )

        if self.deep_supervision:
            self.head = PredictionHead([64, 64, 128, 256, 512], num_classes=num_classes)
        else:
            self.head = PredictionHead([64], num_classes=num_classes)

    def forward(self, x):
        # Assume input is (B, 1, 224, 224)

        x1 = self.block1(x)  # (B, 64, 112, 112)
        x2 = self.block2(x1)  # (B, 128, 56, 56)
        x3 = self.block3(x2)  # (B, 256, 28, 28)
        x4 = self.block4(x3)  # (B, 512, 14, 14)
        x5 = self.block5(x4)  # (B, 1024, 7, 7)

        out1 = self.bottleneck(x5)  # (B, 512, 7, 7)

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


if __name__ == "__main__":
    import torch

    sample_input = torch.randint(low=0, high=255, size=(1, 1, 224, 224)).float()
    model = ResUnet(in_channels=1, num_classes=1, deep_supervision=True)
    out = model(sample_input)
    print(out.shape)
