import torch
import torch.nn as nn

from torchvision.models import resnet18, ResNet18_Weights

from ..config import PRIVATE_ROOT


class MusicEmotionResNet(nn.Module):

    def __init__(self, pretrained=True):

        super().__init__()

        # Store pretrained weights in private storage
        torch.hub.set_dir(
            str(PRIVATE_ROOT / "pretrained_weights")
        )

        weights = (
            ResNet18_Weights.DEFAULT
            if pretrained
            else None
        )

        self.backbone = resnet18(weights=weights)

        # Convert RGB input convolution to single channel
        original_conv = self.backbone.conv1

        self.backbone.conv1 = nn.Conv2d(
            in_channels=1,
            out_channels=64,
            kernel_size=7,
            stride=2,
            padding=3,
            bias=False
        )

        if pretrained:

            with torch.no_grad():

                self.backbone.conv1.weight.copy_(
                    original_conv.weight.sum(
                        dim=1,
                        keepdim=True
                    )
                )

        # Remove original classification layer
        self.backbone.fc = nn.Identity()

        # Custom regression head
        self.regressor = nn.Sequential(
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 2),
            nn.Tanh()
        )

        self.fine_tuning = False

        self.freeze_backbone()

    def freeze_backbone(self):

        self.fine_tuning = False

        for parameter in self.backbone.parameters():
            parameter.requires_grad = False

    def unfreeze_layer4(self):

        self.fine_tuning = True

        for parameter in self.backbone.layer4.parameters():
            parameter.requires_grad = True

    def train(self, mode=True):

        super().train(mode)

        # Preserve frozen BatchNorm statistics
        self.backbone.eval()

        if mode and self.fine_tuning:
            self.backbone.layer4.train()

        return self

    def forward(self, x):

        features = self.backbone(x)

        predictions = self.regressor(features)

        return predictions