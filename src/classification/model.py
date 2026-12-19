"""2D CNN Regressor (and optional Temporal Attention Pooling) for DEAM emotion prediction."""

from __future__ import annotations

import torch
import torch.nn as nn


class TemporalAttentionPool(nn.Module):
    """Computes learned softmax attention weights over the collapsed time axis."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(channels, channels // 2),
            nn.Tanh(),
            nn.Linear(channels // 2, 1),
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        # feat: (B, C, F, T) -> collapse frequency -> (B, T, C)
        seq = feat.mean(dim=2).transpose(1, 2)
        weights = torch.softmax(self.attn(seq), dim=1)  # (B, T, 1)
        return (seq * weights).sum(dim=1)  # (B, C)


class EmotionCNN(nn.Module):
    """Compact 4-block 2D CNN predicting continuous [Arousal, Valence] in [-1, 1]."""

    def __init__(self, use_temporal_attention: bool = False, dropout: float = 0.3) -> None:
        super().__init__()
        self.use_temporal_attention = use_temporal_attention
        self.features = nn.Sequential(
            self._block(1, 32),
            self._block(32, 64),
            self._block(64, 128),
            self._block(128, 256),
        )
        if use_temporal_attention:
            self.pool = TemporalAttentionPool(256)
            head_in = 256
        else:
            self.pool = None
            head_in = 512

        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(head_in, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(min(0.2, dropout)),
            nn.Linear(128, 2),
            nn.Tanh(),
        )

    @staticmethod
    def _block(in_ch: int, out_ch: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.features(x)  # (B, 256, 8, 26) for (1, 128, 431)
        if self.pool is not None:
            pooled = self.pool(feat)
        else:
            avg_p = feat.mean(dim=(2, 3))
            max_p = feat.amax(dim=(2, 3))
            pooled = torch.cat([avg_p, max_p], dim=1)
        return self.head(pooled)
