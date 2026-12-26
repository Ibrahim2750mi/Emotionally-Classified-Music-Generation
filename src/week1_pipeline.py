"""Turn DEAM songs into mel spectrograms paired with valence and arousal labels.

Usage: python week1_pipeline.py --deam DEAM --out deam_mels.npz
"""
import argparse
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

SR = 22050
CLIP_SAMPLES = 10 * SR
CLIPS_PER_SONG = 3


def load_labels(root):
    """Return a table indexed by song_id with columns valence and arousal, from -1 to 1."""
    files = sorted(Path(root).rglob("static_annotations_averaged_songs*.csv"))
    raw = pd.concat([pd.read_csv(f).rename(columns=str.strip) for f in files])
    raw = raw.set_index("song_id")[["valence_mean", "arousal_mean"]]
    first = raw.index <= 1000   # DEAM has these two columns swapped for songs 1-1000
    raw.loc[first, ["valence_mean", "arousal_mean"]] = raw.loc[first, ["arousal_mean", "valence_mean"]].to_numpy()
    return pd.DataFrame({
        "valence": (raw["valence_mean"] - 5) / 4,
        "arousal": (raw["arousal_mean"] - 5) / 4,
    })


def to_mel(y):
    """Return the 64-band mel spectrogram of y, in decibels."""
    power = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=2048, hop_length=512, n_mels=64)
    return 10 * np.log10(np.maximum(power, 1e-10))


def song_to_clips(path):
    """Return a list of CLIPS_PER_SONG mel spectrograms, or [] if the song is shorter than one clip."""
    y, _ = librosa.load(path, sr=SR)
    if len(y) < CLIP_SAMPLES:
        return []
    starts = np.linspace(0, len(y) - CLIP_SAMPLES, CLIPS_PER_SONG).astype(int)
    return [to_mel(y[s:s + CLIP_SAMPLES]) for s in starts]


def split_songs(ids):
    """Return a dict: song id -> "train" (70%), "val" (15%) or "test" (15%)."""
    ids = np.random.default_rng(0).permutation(ids)   # shuffled, but the same way every time
    n = round(0.15 * len(ids))
    names = ["test"] * n + ["val"] * n + ["train"] * (len(ids) - 2 * n)
    return dict(zip(ids.tolist(), names))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--deam", required=True)
    parser.add_argument("--out", default="deam_mels.npz")
    parser.add_argument("--limit", type=int, help="only use the first N songs")
    args = parser.parse_args()

    labels = load_labels(args.deam)
    paths = {int(p.stem): p for p in Path(args.deam).rglob("*.mp3") if p.stem.isdigit()}
    ids = [i for i in labels.index if i in paths][:args.limit]
    clips = Parallel(n_jobs=-1)(delayed(song_to_clips)(paths[i]) for i in ids)

    X = np.stack([mel for song in clips for mel in song]).astype(np.float16)
    song_id = np.array([i for i, song in zip(ids, clips) for _ in song])
    split_of = split_songs(ids)
    split = np.array([split_of[i] for i in song_id])
    y = labels.loc[song_id, ["valence", "arousal"]].to_numpy(np.float32)

    np.savez(args.out, X=X, y=y, song_id=song_id, split=split)
    print(f"Saved {len(X)} clips from {len(ids)} songs to {args.out}")


if __name__ == "__main__":
    main()
