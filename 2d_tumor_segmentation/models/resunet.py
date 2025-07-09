import timm
import torch.nn as nn
from models.utils import DoubleConv, Down, Up


class ResUnet(nn.Module):
    def __init__(
        self,
        in_channels,
        n_classes,
        resnet_type="resnet10",
        bilinear=False,
        dropout_rate=0.0,
        pretrained=False,
    ):
        super().__init__()

        self.in_channels = in_channels
        self.n_classes = n_classes
        self.resnet_type = resnet_type
        self.bilinear = bilinear
        self.dropout_rate = dropout_rate

        if resnet_type == "resnet10":
            encoder_name = "resnet10t.c3_in1k"
        elif resnet_type == "resnet18":
            encoder_name = "resnet18_a1.in1k"
        elif resnet_type == "resnet32":
            encoder_name = "resnet32ts.ra2_in1k"
        else:
            raise ValueError("Unrecognized resnet_type")

        self.backbone = timm.create_model(
            model_name=encoder_name,
            pretrained=pretrained,
            features_only=True,
            in_chans=1,
        )
        channels = self.backbone.feature_info.channels()

        self.up1 = Up(channels[-1], channels[-2], bilinear=bilinear)  # 256
        self.up2 = Up(channels[-2], channels[-3], bilinear=bilinear)  # 128
        self.up3 = Up(channels[-3], channels[-4] * 2, bilinear=bilinear)  # 64
        self.up4 = Up(channels[-4] * 2, channels[-5] // 2, bilinear=bilinear)
        self.up5 = Up(channels[-5], 16, bilinear=True)
        

        self.out_conv = nn.Conv2d(16, n_classes, kernel_size=1)

    def forward(self, x):
        
        features = self.backbone(x)
        
        out = self.up1(features[-1], features[-2])
        out = self.up2(out, features[-3])
        out = self.up3(out, features[-4])
        out = self.up4(out, features[-5])
        print(out.shape)
        out = self.up5(out, out)
        print(out.shape)
        
        return self.out_conv(out)

