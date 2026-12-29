import torch
from torch import nn


def conv_block(channels_in, channels_out):
    return nn.Sequential(
        nn.Conv2d(channels_in, channels_out, kernel_size=3, padding=1),
        nn.BatchNorm2d(channels_out),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


class EmotionCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(1, 16),
            conv_block(16, 32),
            conv_block(32, 64),             
            conv_block(64, 128),             
        )
        self.head = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(128, 2),
        )

    def forward(self, x):
        x = self.features(x)
        x = x.mean(dim=(2, 3))
        return self.head(x)


if __name__ == "__main__":
    model = EmotionCNN()
    x = torch.zeros(4, 1, 64, 431)   
    print("input ", tuple(x.shape))
    for block in model.features:
        x = block(x)
        print("block ", tuple(x.shape))
    print("output", tuple(model(torch.zeros(4, 1, 64, 431)).shape))
    print("weights", sum(p.numel() for p in model.parameters()))