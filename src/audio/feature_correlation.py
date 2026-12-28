"""Exploratory, training-only analysis: Spearman correlation of five audio descriptors with valence and arousal.

A reproducible subset of at most 100 DEAM *training* songs (seeded, song-level) is decoded from the raw
archive; validation and test songs are never read. Descriptors are computed per 10 s labelled window
with numpy (the project's Module 1 decoder at 22.05 kHz mono; Hann 2048/512 STFT; librosa-equivalent
definitions) and averaged over the window:
RMS energy, spectral centroid, spectral bandwidth, spectral flux (mean positive magnitude difference),
zero-crossing rate. Windows of one song are not independent, so song-level correlations (window means
per song) are reported as well.

    python -m src.audio.feature_correlation [--songs 100]
"""
import argparse
import io
import json
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.paths import DEAM_AUDIO, DEAM_WINDOWS, RESULTS
from src.preprocessing.audio_processing import load_audio

SEED, SR, N_FFT, HOP, WINDOW_S = 42, 22050, 2048, 512, 10.0
FEATURES = ["rms_energy", "spectral_centroid", "spectral_bandwidth", "spectral_flux", "zero_crossing_rate"]
OUT = RESULTS / "analysis"


def frames(y, length=N_FFT, hop=HOP):
    y = np.pad(y, length // 2, mode="constant")            # centred frames, as librosa
    n = 1 + (len(y) - length) // hop
    return np.lib.stride_tricks.as_strided(y, (n, length), (y.strides[0] * hop, y.strides[0]))


def descriptors(y):
    f = frames(np.asarray(y, np.float64))
    mag = np.abs(np.fft.rfft(f * np.hanning(N_FFT + 1)[:-1], axis=1)).T     # (bins, frames)
    freqs = np.fft.rfftfreq(N_FFT, 1 / SR)[:, None]
    total = mag.sum(0) + 1e-12
    centroid = (freqs * mag).sum(0) / total
    bandwidth = np.sqrt((((freqs - centroid) ** 2) * mag).sum(0) / total)
    zcr = (np.abs(np.diff(np.signbit(f), axis=1)).sum(1)) / N_FFT
    return dict(rms_energy=np.sqrt((f ** 2).mean(1)).mean(),
                spectral_centroid=centroid.mean(),
                spectral_bandwidth=bandwidth.mean(),
                spectral_flux=np.maximum(np.diff(mag, axis=1), 0).sum(0).mean(),
                zero_crossing_rate=zcr.mean())


def table(n_songs):
    w = pd.read_csv(DEAM_WINDOWS)
    train = w[w.split == "train"]
    songs = np.sort(np.random.default_rng(SEED).choice(train.song.unique(), n_songs, replace=False))
    rows = []
    with ZipFile(DEAM_AUDIO) as z:
        names = {n.split("/")[-1]: n for n in z.namelist()}
        for song in songs:
            part = train[train.song == song]
            y = load_audio(io.BytesIO(z.read(names[part.source.iloc[0].split("/")[-1]])), SR)
            for r in part.itertuples():
                start = int(r.start_ms / 1000 * SR)
                rows.append(dict(song=song, feature=r.feature, valence=r.valence, arousal=r.arousal,
                                 **descriptors(y[start:start + int(WINDOW_S * SR)])))
    return pd.DataFrame(rows), songs


def correlations(df):
    out = []
    for level, d in (("window", df), ("song", df.groupby("song")[FEATURES + ["valence", "arousal"]].mean())):
        for f in FEATURES:
            for target in ("valence", "arousal"):
                rho, p = spearmanr(d[f], d[target])
                out.append(dict(level=level, feature=f, target=target, spearman_rho=round(rho, 4), p_value=p, n=len(d)))
    return pd.DataFrame(out)


def heatmap(corr):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6))
    for ax, level in zip(axes, ("window", "song")):
        m = corr[corr.level == level].pivot(index="feature", columns="target", values="spearman_rho").loc[FEATURES]
        ax.imshow(m.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
        for i in range(len(FEATURES)):
            for j in range(2):
                ax.text(j, i, f"{m.iloc[i, j]:+.2f}", ha="center", va="center", fontsize=9)
        n = corr[corr.level == level].n.iloc[0]
        ax.set(xticks=[0, 1], xticklabels=m.columns, yticks=range(len(FEATURES)),
               yticklabels=FEATURES if level == "window" else [""] * len(FEATURES))
        ax.set_title(f"Spearman ρ, {level} level (n={n})", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "feature_emotion_correlation.png", dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--songs", type=int, default=100)
    a = ap.parse_args()
    if not 1 <= a.songs <= 100:
        raise SystemExit("--songs must be between 1 and 100")
    OUT.mkdir(parents=True, exist_ok=True)
    df, songs = table(a.songs)
    corr = correlations(df)
    df.to_csv(OUT / "feature_emotion_windows.csv", index=False)
    corr.to_csv(OUT / "feature_emotion_correlation.csv", index=False)
    (OUT / "feature_emotion_correlation.json").write_text(json.dumps(dict(
        partition="train only", seed=SEED, songs=len(songs), windows=len(df), song_ids=songs.tolist(),
        sample_rate=SR, n_fft=N_FFT, hop=HOP, window_s=WINDOW_S,
        limitations=["subset of the training partition, not the full dataset",
                     "window-level p-values are optimistic: windows of one song are correlated",
                     "DEAM labels are per-window averages of annotator ratings; exploratory, not causal"]), indent=2),
        encoding="utf-8")
    heatmap(corr)
    print(corr.to_string(index=False))


if __name__ == "__main__":
    main()
