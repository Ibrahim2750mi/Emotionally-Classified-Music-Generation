"""The three networks compared in Week 2.

Each one takes mel-spectrograms of shape (batch, 1, 128, time) and returns (batch, 2):
valence and arousal, each from about -1 to +1.
"""
import torch
import torch.nn as nn
from torchvision import models


def block(channels_in, channels_out):
    """Find patterns -> steady the values -> remove negatives -> halve the size."""
    return nn.Sequential(
        nn.Conv2d(channels_in, channels_out, kernel_size=3, padding=1),
        nn.BatchNorm2d(channels_out),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


class SmallCNN(nn.Module):
    """Our own network: 4 blocks, trained from scratch."""

    def __init__(self, dropout=0.3):
        super().__init__()
        self.body = nn.Sequential(          # 1 x 128 x 431
            block(1, 16),                   # -> 16 x 64 x 215
            block(16, 32),                  # -> 32 x 32 x 107
            block(32, 64),                  # -> 64 x 16 x 53
            block(64, 128),                 # -> 128 x 8 x 26
            nn.AdaptiveAvgPool2d(1),        # -> 128 x 1 x 1, whatever the clip length
            nn.Flatten(),
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(128, 2))   # no ReLU: scores can be negative

    def forward(self, x):
        return self.head(self.body(x))


class Pretrained(nn.Module):
    """A network that already learned from photos (ImageNet), with a new last layer for our 2 scores."""

    def __init__(self, name, dropout=0.3, download=True):
        super().__init__()
        weights = "IMAGENET1K_V1" if download else None
        if name == "resnet18":
            self.body = models.resnet18(weights=weights)
            features = self.body.fc.in_features
            self.body.fc = nn.Identity()            # remove the layer that names 1,000 objects
        elif name == "efficientnet_b0":
            self.body = models.efficientnet_b0(weights=weights)
            features = self.body.classifier[1].in_features
            self.body.classifier = nn.Identity()
        else:
            raise ValueError(f"Unknown model: {name}")
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(features, 2))

    def forward(self, x):
        return self.head(self.body(x.expand(-1, 3, -1, -1)))     # photos have 3 colours, so repeat ours 3 times


NAMES = ["small_cnn", "resnet18", "efficientnet_b0"]


def build(name, download=True):
    """Create a model by name. download=False skips the ImageNet weights (when loading our own)."""
    return SmallCNN() if name == "small_cnn" else Pretrained(name, download=download)


if __name__ == "__main__":
    for name in NAMES:
        model = build(name, download=False)
        size = sum(p.numel() for p in model.parameters())
        print(f"{name:<16} {size:>12,} values to learn   output {tuple(model(torch.zeros(2, 1, 128, 431)).shape)}")
