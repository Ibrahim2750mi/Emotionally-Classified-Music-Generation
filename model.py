"""A small CNN that predicts (valence, arousal) from a log-Mel spectrogram."""
import torch
from torch import nn


def block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=3, padding=1),
        nn.BatchNorm2d(c_out),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


class EmotionCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            block(1, 16), block(16, 32), block(32, 64), block(64, 128))
        # Averaging over time and frequency lets the model accept any clip length.
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(128, 2), nn.Tanh())

    def forward(self, x):                      # x: (batch, 128 mels, frames)
        x = self.features(x.unsqueeze(1))
        return self.head(x.mean(dim=(2, 3)))   # outputs in [-1, 1]
