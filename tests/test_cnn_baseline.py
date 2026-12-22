"""Synthetic tests of the restored Module 2 spectrogram CNN baseline (no data, no stored weights)."""
import numpy as np
import pytest
import torch
import yaml

from src.audio.cnn_baseline import EmotionCNN, infer
from src.audio.cnn_baseline_training import train_cnn
from src.paths import CONFIGS

CFG = yaml.safe_load((CONFIGS / "cnn_baseline.yaml").read_text())


def test_config_is_the_recorded_one():
    assert CFG["cnn"] == dict(epochs=32, patience=7, batch_size=64, learning_rate=0.001, weight_decay=0.001, dropout=0.2)
    assert CFG["temporal_pool"] == 8 and CFG["seed"] == 42


@pytest.mark.parametrize("frames", [16, 54, 431])
def test_input_and_output_shapes(frames):
    """Input: (batch, 64 mel bands, frames); output: (batch, 2) = valence, arousal in [-1, 1]."""
    model = EmotionCNN().eval()
    out = model(torch.randn(5, 64, frames))
    assert out.shape == (5, 2) and torch.all(out.abs() <= 1)
    with pytest.raises(RuntimeError):
        model(torch.randn(5, 32, frames))          # normalisation buffers are 64-band


def test_architecture_size_and_inference_helper():
    model = EmotionCNN()
    assert sum(p.numel() for p in model.parameters()) == 26998
    out = infer(model, torch.randn(300, 64, 54), batch_size=128)
    assert isinstance(out, np.ndarray) and out.shape == (300, 2) and np.isfinite(out).all()


def test_loss_is_mse_and_backpropagates():
    torch.manual_seed(0)
    model = EmotionCNN()
    x, y = torch.randn(8, 64, 54), torch.rand(8, 2) * 2 - 1
    out = model(x)                                 # train mode: dropout active, so one forward pass
    loss = torch.nn.functional.mse_loss(out, y)
    assert torch.isclose(loss, ((out - y) ** 2).mean())
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_training_loop_runs_on_synthetic_data():
    """Two epochs on random arrays: checks the recovered loop, normalisation, early-stopping state and history."""
    rng = np.random.default_rng(0)
    x, vx = rng.normal(size=(40, 64, 54)).astype(np.float32), rng.normal(size=(12, 64, 54)).astype(np.float32)
    y, vy = rng.uniform(-1, 1, (40, 2)).astype(np.float32), rng.uniform(-1, 1, (12, 2)).astype(np.float32)
    cfg = dict(CFG["cnn"], epochs=2, batch_size=16)
    model, history, best_epoch = train_cnn(x, y, vx, vy, cfg, seed=42)
    assert len(history) == 2 and best_epoch in (1, 2) and not model.training
    assert {"epoch", "train_mse", "validation_mse", "learning_rate"} <= set(history[0])
    assert torch.allclose(model.center.squeeze(), torch.from_numpy(x).mean((0, 2)), atol=1e-5)
