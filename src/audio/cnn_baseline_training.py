"""Train the spectrogram CNN on DEAM train/validation only.

The recovered training loop is adapted for devices and checkpoint output.
Historical scores came from saved predictions; original weights are unavailable.
"""
import argparse
import copy
import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
import yaml
from threadpoolctl import threadpool_limits

from src.audio.cnn_baseline import EmotionCNN, infer
from src.paths import CONFIGS, DEAM_AUDIO, DEAM_WINDOWS, PREPARED, TRAINING
from src.preprocessing.audio_processing import load_audio
from src.preprocessing.feature_extraction import log_mel


def pool_mel(mel, factor):
    """Average consecutive frames, including the final partial block."""
    if mel.ndim != 2 or mel.shape[0] != 64 or factor < 1:
        raise ValueError("Expected 64 Mel bands and a positive pooling factor")
    starts = np.arange(0, mel.shape[1], factor)
    return (np.add.reduceat(mel, starts, axis=1) /
            np.minimum(factor, mel.shape[1] - starts)[None, :]).astype(np.float32)


def development_arrays(split, prep, factor, limit=None):
    if split not in ("train", "validation"):
        raise ValueError("Only development partitions are permitted")
    with DEAM_WINDOWS.open(encoding="utf-8-sig", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["split"] == split]
    if limit:
        rows = rows[:limit]
    if not rows:
        raise ValueError("Empty development partition")
    xs, ys = [], []
    cached = PREPARED / "mel.zip"
    if cached.is_file():
        with ZipFile(cached) as z:
            for r in rows:
                xs.append(pool_mel(np.load(io.BytesIO(z.read(r["feature"])), allow_pickle=False), factor))
    else:
        previous, wave = None, None
        with ZipFile(DEAM_AUDIO) as z:
            for r in rows:
                if r["source"] != previous:
                    previous = r["source"]
                    wave = load_audio(io.BytesIO(z.read(previous)), prep["sample_rate"])
                start = round(int(r["start_ms"]) * prep["sample_rate"] / 1000)
                clip = wave[start:start + prep["sample_rate"] * prep["clip_seconds"]]
                if len(clip) != prep["sample_rate"] * prep["clip_seconds"]:
                    raise ValueError("Incomplete development window")
                xs.append(pool_mel(log_mel(clip, prep), factor))
    ys = [[float(r["valence"]), float(r["arousal"])] for r in rows]
    x, y = np.stack(xs), np.asarray(ys, dtype=np.float32)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Non-finite development data")
    return x, y


def train_cnn(x, y, vx, vy, cfg, seed, device="cpu"):
    torch.manual_seed(seed)
    model = EmotionCNN(cfg["dropout"]).to(device)
    train_x = torch.as_tensor(x, device=device)
    targets = torch.as_tensor(y, device=device)
    val_x = torch.as_tensor(vx, device=device)
    model.center.copy_(train_x.mean((0, 2))[None, None, :, None])
    model.scale.copy_(train_x.std((0, 2), correction=0).clamp_min(1e-4)[None, None, :, None])
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=2)
    history, best_mse, best_epoch, best = [], float("inf"), 0, None
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        loss_sum = 0.0
        for indices in torch.randperm(len(train_x)).split(cfg["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.mse_loss(model(train_x[indices]), targets[indices])
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(indices)
        val_mse = float(np.mean((infer(model, val_x) - vy) ** 2))
        if not np.isfinite(val_mse):
            raise ValueError("Non-finite validation loss")
        history.append(dict(epoch=epoch, train_mse=loss_sum / len(train_x), validation_mse=val_mse,
                            learning_rate=optimizer.param_groups[0]["lr"]))
        if val_mse < best_mse:
            best_mse, best_epoch, best = val_mse, epoch, copy.deepcopy(model.state_dict())
        scheduler.step(val_mse)
        if epoch - best_epoch >= cfg["patience"]:
            break
    model.load_state_dict(best)
    return model.eval(), history, best_epoch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke", action="store_true", help="Two synthetic training steps")
    p.add_argument("--real-data", action="store_true", help="With --smoke, use up to four development windows per split")
    p.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    p.add_argument("--output", type=Path, default=TRAINING / "spectrogram_cnn")
    p.add_argument("--config", type=Path, default=CONFIGS / "cnn_baseline.yaml")
    a = p.parse_args()
    if a.real_data and not a.smoke:
        p.error("--real-data requires --smoke")
    cfg = yaml.safe_load(a.config.read_text(encoding="utf-8"))
    prep = yaml.safe_load((CONFIGS / "preprocessing.yaml").read_text(encoding="utf-8"))
    device = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    if device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA is unavailable")
    if a.smoke and not a.real_data:
        rng = np.random.default_rng(cfg["seed"])
        x, vx = (rng.normal(size=(n, 64, 54)).astype(np.float32) for n in (4, 2))
        y, vy = (rng.uniform(-1, 1, (n, 2)).astype(np.float32) for n in (4, 2))
    else:
        x, y = development_arrays("train", prep, cfg["temporal_pool"], 4 if a.smoke else None)
        vx, vy = development_arrays("validation", prep, cfg["temporal_pool"], 4 if a.smoke else None)
    options = dict(cfg["cnn"])
    if a.smoke:
        options.update(epochs=1, batch_size=2)
    with threadpool_limits(limits=cfg["threads"]):
        torch.set_num_threads(cfg["threads"])
        model, history, best = train_cnn(x, y, vx, vy, options, cfg["seed"], device)
    if a.smoke:
        print(json.dumps(dict(smoke=True, device=device, train_shape=list(x.shape), best_epoch=best, history=history)))
        return
    a.output.mkdir(parents=True, exist_ok=False)
    torch.save(dict(state_dict=model.cpu().state_dict(), config=cfg, preprocess=prep, best_epoch=best),
               a.output / "cnn.pt")
    (a.output / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Saved {a.output}")


if __name__ == "__main__":
    main()
