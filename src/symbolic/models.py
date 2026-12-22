"""Sequence classifiers over REMI tokens: BiGRU with attention pooling and a
Transformer encoder with masked mean pooling. Both predict four quadrants plus
auxiliary binary valence and arousal logits.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class Heads(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.drop = nn.Dropout(dropout)
        self.quadrant = nn.Linear(width, 4)
        self.valence = nn.Linear(width, 1)
        self.arousal = nn.Linear(width, 1)

    def forward(self, z):
        z = self.drop(z)
        return self.quadrant(z), self.valence(z).squeeze(-1), self.arousal(z).squeeze(-1)


class GRUClassifier(nn.Module):
    def __init__(self, vocab, pad_id, emb=128, hidden=128, layers=1, dropout=0.2):
        super().__init__()
        self.embed = nn.Embedding(vocab, emb, padding_idx=pad_id)
        self.gru = nn.GRU(emb, hidden, num_layers=layers, batch_first=True, bidirectional=True,
                          dropout=dropout if layers > 1 else 0.0)
        self.attention = nn.Linear(2 * hidden, 1)
        self.heads = Heads(2 * hidden, dropout)

    def forward(self, ids, mask):
        lengths = mask.sum(1).clamp_min(1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(self.embed(ids), lengths, batch_first=True, enforce_sorted=False)
        out, _ = self.gru(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=ids.shape[1])
        score = self.attention(out).squeeze(-1).masked_fill(~mask, float("-inf"))
        weights = torch.softmax(score, dim=1).unsqueeze(-1)
        return self.heads((out * weights).sum(1))


class SinusoidalPosition(nn.Module):
    def __init__(self, d, max_len=2048):
        super().__init__()
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d, 2) * (-math.log(10000.0) / d))
        pe = torch.zeros(max_len, d)
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x):
        return x + self.pe[: x.shape[1]].unsqueeze(0)


class TransformerClassifier(nn.Module):
    def __init__(self, vocab, pad_id, d=128, layers=4, heads=4, ff=512, dropout=0.2, max_len=2048):
        super().__init__()
        self.embed = nn.Embedding(vocab, d, padding_idx=pad_id)
        self.position = SinusoidalPosition(d, max_len)
        layer = nn.TransformerEncoderLayer(d, heads, ff, dropout, batch_first=True, norm_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.scale = math.sqrt(d)
        self.heads = Heads(d, dropout)

    def forward(self, ids, mask):
        x = self.position(self.embed(ids) * self.scale)
        x = self.encoder(x, src_key_padding_mask=~mask)
        x = self.norm(x)
        m = mask.unsqueeze(-1).float()
        pooled = (x * m).sum(1) / m.sum(1).clamp_min(1.0)
        return self.heads(pooled)


def loss_fn(outputs, quadrant, aux_weight=0.25):
    """CE over quadrants + aux_weight * (BCE valence + BCE arousal)."""
    logits, v, a = outputs
    pos_v = ((quadrant == 0) | (quadrant == 3)).float()
    pos_a = (quadrant <= 1).float()
    ce = F.cross_entropy(logits, quadrant)
    aux = F.binary_cross_entropy_with_logits(v, pos_v) + F.binary_cross_entropy_with_logits(a, pos_a)
    return ce + aux_weight * aux


def build(kind, vocab, pad_id, cfg):
    if kind == "gru":
        return GRUClassifier(vocab, pad_id, cfg["emb"], cfg["hidden"], cfg["layers"], cfg["dropout"])
    if kind == "transformer":
        return TransformerClassifier(vocab, pad_id, cfg["d"], cfg["layers"], cfg["heads"], cfg["ff"], cfg["dropout"],
                                     max(2048, cfg["context_length"]))
    raise ValueError(kind)
