"""Unit tests for EmotionCNN forward shapes, output bounds, and parameter budget."""

from __future__ import annotations

import unittest
import torch

from src.classification.model import EmotionCNN


class EmotionCNNTests(unittest.TestCase):
    """Verify baseline and temporal-attention CNN tensor shapes and parameter sizes."""

    def test_baseline_cnn_shapes_and_bounds(self) -> None:
        model = EmotionCNN(use_temporal_attention=False)
        x = torch.randn(4, 1, 128, 431)
        y = model(x)
        self.assertEqual(y.shape, (4, 2))
        self.assertTrue(torch.all(y >= -1.0) and torch.all(y <= 1.0))
        n_params = sum(p.numel() for p in model.parameters())
        self.assertLess(n_params, 600_000)

    def test_attention_cnn_shape(self) -> None:
        model = EmotionCNN(use_temporal_attention=True)
        x = torch.randn(4, 1, 128, 431)
        y = model(x)
        self.assertEqual(y.shape, (4, 2))


if __name__ == "__main__":
    unittest.main()
