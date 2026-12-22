"""Fit the audio valence/arousal regressor on ALL DEAM development windows (no test access).

audio_valence_arousal_regressor (original id M6-mert+709-ridge): [MERT-v1-95M 13-layer average of
(mean, std) | 709-D features], ridge per axis with alpha chosen by grouped inner 3-fold CV and a
Gaussian residual link for quadrant probabilities. Selected for valence/arousal regression (highest
out-of-fold mean CCC; bootstrap CI against the 709-D ridge C2a excludes 0) and, by the pre-declared
AUROC-then-AP rule, for audio candidate ranking.

  python -m src.audio.mert_features extract --allow-download   # data/cache/mert/development (GPU recommended)
  python -m src.audio.regressor_training                       # -> data/cache/training/audio_regressor
"""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np

from src.audio.development import load_development
from src.common import enter_root, save_json, sha256_file, utc_now
from src.paths import MERT_DEVELOPMENT, TRAINING

LAYERS, HIDDEN = 13, 768
FEATURE_ORDER = "acoustic 200 | musical 109 | MusiCNN 400 (Module 2.2 order)"


def mert_average(stats):
    """(N, 13, 2, 768) -> (N, 1536): mean over the 13 hidden states of [mean, std] (model-comparison M6 input)."""
    return np.asarray(stats, np.float32).mean(1).reshape(len(stats), -1).astype(np.float64)


def load_cache(path, dev):
    """MERT window statistics (N, 13, 2, 768) aligned to the development frame."""
    with np.load(path, allow_pickle=False) as z:
        keys, stats = z["keys"].tolist(), z["stats"]
        meta = z["meta"].item() if "meta" in z.files else "{}"
    if keys != dev.frame.feature.tolist():
        raise ValueError("MERT cache keys/order differ from the development frame; re-run export-manifest + extract")
    if stats.shape != (len(keys), LAYERS, 2, HIDDEN):
        raise ValueError(f"Unexpected MERT cache shape {stats.shape}")
    stats = stats.astype(np.float32)
    if not np.isfinite(stats).all():
        raise ValueError("Non-finite MERT embeddings")
    return stats, meta


def fit(out: Path = TRAINING / "audio_regressor", cache: Path = MERT_DEVELOPMENT, log=print):
    from src.audio.ridge import ridge_fit
    enter_root()
    dev = load_development()
    stats, meta = load_cache(cache, dev)
    x = np.hstack([mert_average(stats), dev.x])
    models, sigma, alphas = ridge_fit(dev, x)
    bundle = dict(name="M6-mert+709-ridge", models=models, sigma=sigma, alphas=alphas,
                  input=f"MERT-v1-95M layer-average [mean,std] 1536 | {FEATURE_ORDER}", dim=int(x.shape[1]),
                  trained_on=f"DEAM development: {len(dev.frame)} windows / {dev.frame.song.nunique()} songs",
                  module22_fingerprint=dev.fingerprint, mert_cache_sha256=sha256_file(cache), mert_meta=meta,
                  link="Phi(pred/sigma) per axis, independence product", labels=["happy", "angry", "sad", "calm"],
                  created=utc_now())
    out.mkdir(parents=True, exist_ok=True)
    path = out / "mert_ridge.joblib"
    joblib.dump(bundle, path)
    save_json(out / "training_report.json", dict(path=path.name, sha256=sha256_file(path), alphas=alphas, sigma=sigma))
    log(f"[Audio regressor] alphas={alphas} sigma={np.round(sigma, 4).tolist()} -> {path}")
    return bundle


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=TRAINING / "audio_regressor")
    fit(p.parse_args().out)
