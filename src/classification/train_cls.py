"""Training, timing benchmark, and gain-shift experiment for EmotionCNN (Day 4)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from src.classification.dataset import DEAMMelDataset
from src.classification.model import EmotionCNN
from src.dsp.audio_io import load_audio, normalize_rms, slice_or_pad
from src.dsp.spectrograms import extract_log_mel, standardize_mel
from src.utils import load_config, seed_everything


def select_device() -> torch.device:
    """Pick CUDA, Apple MPS, or CPU automatically."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE, RMSE, Pearson r, and Spearman rho for Arousal and Valence."""
    out: dict[str, float] = {}
    for idx, name in enumerate(("arousal", "valence")):
        t = y_true[:, idx]
        p = y_pred[:, idx]
        out[f"{name}_mae"] = float(np.mean(np.abs(t - p)))
        out[f"{name}_rmse"] = float(np.sqrt(np.mean((t - p) ** 2)))
        p_std = float(np.std(p))
        if p_std > 1e-6:
            pr = float(pearsonr(t, p).statistic)
            sr = float(spearmanr(t, p).statistic)
            out[f"{name}_pearson_r"] = 0.0 if np.isnan(pr) else pr
            out[f"{name}_spearman_rho"] = 0.0 if np.isnan(sr) else sr
        else:
            out[f"{name}_pearson_r"] = 0.0
            out[f"{name}_spearman_rho"] = 0.0
    out["mean_pearson_r"] = 0.5 * (out["arousal_pearson_r"] + out["valence_pearson_r"])
    out["mean_rmse"] = 0.5 * (out["arousal_rmse"] + out["valence_rmse"])
    return out


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    song_ids: np.ndarray,
) -> tuple[dict[str, float], dict[str, float], np.ndarray, np.ndarray]:
    """Run eval and return segment-level + track-averaged metrics."""
    model.eval()
    preds, trues = [], []
    for x, y in loader:
        preds.append(model(x.to(device)).cpu().numpy())
        trues.append(y.numpy())
    y_pred = np.concatenate(preds, axis=0)
    y_true = np.concatenate(trues, axis=0)
    seg_metrics = compute_metrics(y_true, y_pred)

    df = pd.DataFrame(
        {
            "song_id": song_ids[: len(y_true)],
            "ta": y_true[:, 0],
            "tv": y_true[:, 1],
            "pa": y_pred[:, 0],
            "pv": y_pred[:, 1],
        }
    ).groupby("song_id", as_index=False).mean()
    track_metrics = compute_metrics(df[["ta", "tv"]].to_numpy(), df[["pa", "pv"]].to_numpy())
    return seg_metrics, track_metrics, y_true, y_pred


def run_smoke_test(ds: DEAMMelDataset, device: torch.device, attn: bool) -> None:
    """Verify EmotionCNN can overfit 16 clips quickly (sanity check)."""
    sub = Subset(ds, list(range(min(16, len(ds)))))
    loader = DataLoader(sub, batch_size=16, shuffle=True)
    model = EmotionCNN(use_temporal_attention=attn).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)
    loss_fn = nn.SmoothL1Loss(beta=0.25)

    x0, y0 = next(iter(loader))
    x0, y0 = x0.to(device), y0.to(device)
    losses = []
    model.train()
    for _ in range(80):
        opt.zero_grad()
        loss = loss_fn(model(x0), y0)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
    print(
        f"[SMOKE TEST] 16 clips, 80 steps | start_loss={losses[0]:.4f} -> end_loss={losses[-1]:.4f}"
    )


def run_timing_benchmark(
    ds: DEAMMelDataset, device: torch.device, batch_size: int, attn: bool, planned_epochs: int
) -> dict:
    """Measure ms/step over up to 100 steps (capped at 120s) and derive full-run ETA."""
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=0)
    model = EmotionCNN(use_temporal_attention=attn).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.SmoothL1Loss(beta=0.25)

    steps_per_epoch = max(1, (len(ds) + batch_size - 1) // batch_size)
    max_steps = min(100, steps_per_epoch * 2)
    step_times: list[float] = []

    model.train()
    t_wall_start = time.perf_counter()
    step_idx = 0
    while step_idx < max_steps:
        for x, y in loader:
            t0 = time.perf_counter()
            opt.zero_grad()
            loss = loss_fn(model(x.to(device)), y.to(device))
            loss.backward()
            opt.step()
            if device.type == "cuda":
                torch.cuda.synchronize()
            step_times.append(time.perf_counter() - t0)
            step_idx += 1
            if step_idx >= max_steps or (time.perf_counter() - t_wall_start) >= 120.0:
                break

    # Skip first 3 warmup steps when computing steady-state ms/step.
    steady = step_times[3:] if len(step_times) > 5 else step_times
    ms_per_step = float(np.mean(steady) * 1000.0)
    est_total_sec = (ms_per_step / 1000.0) * steps_per_epoch * planned_epochs
    summary = {
        "device": str(device),
        "n_train": len(ds),
        "batch_size": batch_size,
        "steps_per_epoch": steps_per_epoch,
        "measured_steps": len(step_times),
        "ms_per_step": round(ms_per_step, 2),
        "planned_epochs": planned_epochs,
        "estimated_full_run_min": round(est_total_sec / 60.0, 2),
    }
    print(f"[TIMING RUN] {json.dumps(summary)}")
    return summary


@torch.no_grad()
def evaluate_gain_shift(
    model: nn.Module,
    cfg: dict,
    variant: str,
    device: torch.device,
    max_clips: int = 32,
) -> dict[str, float]:
    """Compare predictions on raw vs ±6 dB scaled waveforms across Val clips."""
    pdir = Path(cfg["paths"]["processed_dir"]) / "deam"
    mdir = Path(cfg["paths"]["models_dir"])
    deam_dir = Path(cfg["paths"]["deam_raw_dir"])
    mp3_map = {int(p.stem): p for p in deam_dir.rglob("*.mp3") if p.stem.isdigit()}
    manifest = pd.read_csv(pdir / "manifest.csv")
    val_rows = manifest[manifest["split"] == "val"].head(max_clips)

    stats = np.load(mdir / f"mel_stats_{variant}.npz")
    mean, std = stats["mean"].astype(np.float32), stats["std"].astype(np.float32)
    aud = cfg["audio"]
    sr = int(aud["sample_rate"])

    def predict_wave(seg: np.ndarray) -> np.ndarray:
        if variant == "rms":
            seg, _ = normalize_rms(seg, float(aud["target_rms"]), float(aud["rms_floor"]))
        mel = extract_log_mel(
            seg, sr=sr, n_fft=int(aud["n_fft"]), hop_length=int(aud["hop_length"]),
            n_mels=int(aud["n_mels"]), fmin=float(aud["fmin"]), fmax=float(aud["fmax"]),
            top_db=float(aud["top_db"]),
        )
        x = torch.from_numpy(standardize_mel(mel, mean, std)).unsqueeze(0).unsqueeze(0).to(device)
        return model(x).squeeze(0).cpu().numpy()

    model.eval()
    base_preds, plus_preds, minus_preds = [], [], []
    gain_plus = 10.0 ** (6.0 / 20.0)
    gain_minus = 10.0 ** (-6.0 / 20.0)
    for row in val_rows.itertuples(index=False):
        sid = int(row.song_id)
        if sid not in mp3_map:
            continue
        wav, _ = load_audio(mp3_map[sid], sr=sr, mono=True)
        seg = slice_or_pad(wav, sr=sr, start_sec=float(row.t_start), clip_sec=float(aud["clip_seconds"]))
        base_preds.append(predict_wave(seg))
        plus_preds.append(predict_wave(np.clip(seg * gain_plus, -1.0, 1.0)))
        minus_preds.append(predict_wave(seg * gain_minus))

    b = np.stack(base_preds)
    p = np.stack(plus_preds)
    m = np.stack(minus_preds)
    return {
        "clips_tested": len(b),
        "plus6db_mean_abs_shift_arousal": float(np.mean(np.abs(p[:, 0] - b[:, 0]))),
        "plus6db_mean_abs_shift_valence": float(np.mean(np.abs(p[:, 1] - b[:, 1]))),
        "minus6db_mean_abs_shift_arousal": float(np.mean(np.abs(m[:, 0] - b[:, 0]))),
        "minus6db_mean_abs_shift_valence": float(np.mean(np.abs(m[:, 1] - b[:, 1]))),
    }


def train_full(
    cfg: dict,
    variant: str,
    target_mode: str,
    epochs: int,
    batch_size: int,
    lr: float,
    attn: bool,
    eval_gain: bool,
    max_steps_per_epoch: int | None = None,
) -> dict:
    """Train EmotionCNN and save best stripped state_dict + evaluation report."""
    device = select_device()
    pdir = Path(cfg["paths"]["processed_dir"]) / "deam"
    mdir = Path(cfg["paths"]["models_dir"])
    out_dir = Path(cfg["paths"]["outputs_dir"])
    mdir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_ds = DEAMMelDataset(pdir, mdir, "train", variant=variant, target_mode=target_mode, spec_augment=True)
    val_ds = DEAMMelDataset(pdir, mdir, "val", variant=variant, target_mode=target_mode, spec_augment=False)
    test_ds = DEAMMelDataset(pdir, mdir, "test", variant=variant, target_mode=target_mode, spec_augment=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    # Dummy baseline predicting training-set mean.
    train_mean = train_ds.targets.mean(axis=0, keepdims=True)
    dummy_val = np.repeat(train_mean, len(val_ds), axis=0)
    dummy_val_metrics = compute_metrics(val_ds.targets, dummy_val)

    model = EmotionCNN(use_temporal_attention=attn).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    loss_fn = nn.SmoothL1Loss(beta=0.25)

    best_score = -1e9
    ckpt_path = mdir / f"emotion_cnn_{variant}_{target_mode}.pt"

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        seen = 0
        for step_i, (x, y) in enumerate(train_loader, start=1):
            opt.zero_grad()
            loss = loss_fn(model(x.to(device)), y.to(device))
            loss.backward()
            opt.step()
            total_loss += float(loss.item()) * x.size(0)
            seen += x.size(0)
            if max_steps_per_epoch is not None and step_i >= max_steps_per_epoch:
                break
        sched.step()

        val_seg, val_trk, _, _ = evaluate_loader(model, val_loader, device, val_ds.song_ids)
        score = val_trk["mean_pearson_r"] - val_trk["mean_rmse"]
        if score > best_score:
            best_score = score
            torch.save(model.state_dict(), ckpt_path)
        print(
            f"Epoch {epoch:02d}/{epochs} | train_loss={total_loss / max(1, seen):.4f} "
            f"| val_trk_r=(A:{val_trk['arousal_pearson_r']:.3f}, V:{val_trk['valence_pearson_r']:.3f}) "
            f"| val_trk_rmse=(A:{val_trk['arousal_rmse']:.3f}, V:{val_trk['valence_rmse']:.3f})"
        )

    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    val_seg, val_trk, _, _ = evaluate_loader(model, val_loader, device, val_ds.song_ids)
    test_seg, test_trk, _, _ = evaluate_loader(model, test_loader, device, test_ds.song_ids)

    report = {
        "variant": variant,
        "target_mode": target_mode,
        "epochs": epochs,
        "attention": attn,
        "dummy_val_metrics": dummy_val_metrics,
        "val_segment_metrics": val_seg,
        "val_track_metrics": val_trk,
        "test_segment_metrics": test_seg,
        "test_track_metrics": test_trk,
    }
    if eval_gain:
        report["gain_shift_6db"] = evaluate_gain_shift(model, cfg, variant=variant, device=device)

    rep_path = out_dir / f"cls_report_{variant}_{target_mode}.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved model -> {ckpt_path} and report -> {rep_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="EmotionCNN Day 4 Trainer & Benchmark")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--variant", choices=["abs", "rms"], default="rms")
    parser.add_argument("--target", choices=["dynamic", "static"], default="dynamic")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--attention", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--timing-run", action="store_true")
    parser.add_argument("--eval-gain-shift", action="store_true")
    parser.add_argument("--max-steps-per-epoch", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed_everything(int(cfg["seed"]))
    device = select_device()
    pdir = Path(cfg["paths"]["processed_dir"]) / "deam"
    mdir = Path(cfg["paths"]["models_dir"])

    if args.smoke_test or args.timing_run:
        train_ds = DEAMMelDataset(
            pdir, mdir, "train", variant=args.variant, target_mode=args.target, spec_augment=False
        )
        if args.smoke_test:
            run_smoke_test(train_ds, device=device, attn=args.attention)
        if args.timing_run:
            run_timing_benchmark(
                train_ds, device=device, batch_size=args.batch_size, attn=args.attention,
                planned_epochs=args.epochs,
            )
        return

    train_full(
        cfg=cfg,
        variant=args.variant,
        target_mode=args.target,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        attn=args.attention,
        eval_gain=args.eval_gain_shift,
        max_steps_per_epoch=args.max_steps_per_epoch,
    )


if __name__ == "__main__":
    main()
