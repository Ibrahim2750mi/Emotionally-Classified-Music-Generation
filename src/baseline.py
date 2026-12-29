"""Week 2 baseline: predict valence and arousal from three simple features, with no neural network.

Run from the project root:
    python src/baseline.py

A network is only worth using if it beats this. The result is saved in models/baseline.json.
"""
import json

import librosa
import numpy as np
import pandas as pd

from spectrogram_pipeline import N_MELS, PROCESSED, ROOT, SAMPLE_RATE

BAND_HZ = librosa.mel_frequencies(n_mels=N_MELS + 2, fmax=SAMPLE_RATE / 2)[1:-1]     # centre of each band


def features(decibels):
    """Loudness, brightness and change for each clip. Input (clips, 128, 431), output (clips, 3)."""
    power = 10 ** (decibels / 10)
    strength = np.sqrt(power)
    loudness = 10 * np.log10(power.sum(axis=1).mean(axis=1) + 1e-10)
    brightness = ((strength * BAND_HZ[:, None]).sum(axis=1) / strength.sum(axis=1)).mean(axis=1)
    change = np.maximum(np.diff(decibels, axis=2), 0).mean(axis=(1, 2))
    return np.stack([loudness, brightness, change], axis=1)


def r2(prediction, truth):
    return 1 - ((prediction - truth) ** 2).sum(axis=0) / ((truth - truth.mean(axis=0)) ** 2).sum(axis=0)


if __name__ == "__main__":
    clips = pd.read_csv(PROCESSED / "clips.csv")
    x = np.concatenate([features(np.load(PROCESSED / f"melspecs/{i}.npy").astype(np.float32))
                        for i in clips["song_id"].unique()])
    y = clips[["valence", "arousal"]].to_numpy()
    train, val = (clips["split"] == "train").to_numpy(), (clips["split"] == "val").to_numpy()

    x = (x - x[train].mean(axis=0)) / x[train].std(axis=0)
    x = np.column_stack([x, np.ones(len(x))])
    # Linear regression: the best weighted sum of the three features.
    weights = np.linalg.lstsq(x[train], y[train], rcond=None)[0]
    prediction = x[val] @ weights

    # Scored on the test songs only for comparison with the winning network; nothing is chosen from it.
    test = (clips["split"] == "test").to_numpy()
    result = {"val_mse": float(((prediction - y[val]) ** 2).mean()),
              "val_r2": dict(zip(["valence", "arousal"], r2(prediction, y[val]).round(4).tolist())),
              "test_r2": dict(zip(["valence", "arousal"], r2(x[test] @ weights, y[test]).round(4).tolist())),
              "guess_average_mse": float(((y[train].mean(axis=0) - y[val]) ** 2).mean())}
    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "models/baseline.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
