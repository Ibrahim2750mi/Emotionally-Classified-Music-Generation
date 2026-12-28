"""Compact frequency-aware 2-D convolutional regressor."""
import torch
from torch import nn


class EmotionCNN(nn.Module):
    def __init__(self, dropout=0.2):
        super().__init__()
        self.register_buffer("center", torch.zeros(1, 1, 64, 1))
        self.register_buffer("scale", torch.ones(1, 1, 64, 1))
        layers = []
        channels = 1
        for out in (12, 24, 40):
            layers += [nn.Conv2d(channels, out, 3, stride=2, padding=1, bias=False),
                       nn.BatchNorm2d(out), nn.SiLU()]
            channels = out
        self.encoder = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d((4, 2))
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(320, 48), nn.SiLU(),
                                  nn.Dropout(dropout), nn.Linear(48, 2), nn.Tanh())

    def forward(self, x):
        x = (x[:, None] - self.center) / self.scale
        return self.head(self.pool(self.encoder(x)))


def infer(model, x, batch_size=128):
    model.eval()
    with torch.inference_mode():
        return torch.cat([model(part.to(next(model.parameters()).device)) for part in x.split(batch_size)]).cpu().numpy()
