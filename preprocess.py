"""Turn DEAM audio into log-Mel spectrograms paired with valence-arousal labels.

Usage: python preprocess.py --data /content/deam --out processed
"""
import argparse
from pathlib import Path

import librosa
import numpy as np
import pandas as pd

SR = 22050            # samples per second
WINDOW_SEC = 10       # length of each training clip
MAX_SEC = 45          # DEAM excerpts are 45 s; full songs are cut to match
N_FFT = 2048
HOP = 512
N_MELS = 128


def load_labels(data_dir):
    """Read the per-song ratings and rescale them from 1..9 to -1..1."""
    csvs = sorted(data_dir.rglob("static_annotations_averaged*.csv"))
    if not csvs:
        raise FileNotFoundError(f"No annotation CSVs found under {data_dir}")
    labels = pd.concat([pd.read_csv(f, skipinitialspace=True) for f in csvs])
    labels.columns = labels.columns.str.strip()
    labels["valence"] = (labels["valence_mean"] - 5) / 4
    labels["arousal"] = (labels["arousal_mean"] - 5) / 4
    return labels[["song_id", "valence", "arousal"]].sort_values("song_id")


def split_songs(song_ids, seed=42):
    """Assign whole songs to train/val/test (70/15/15) to avoid leakage."""
    ids = np.random.default_rng(seed).permutation(song_ids)
    n_train, n_val = int(0.7 * len(ids)), int(0.15 * len(ids))
    split = {i: "test" for i in ids}
    split.update({i: "train" for i in ids[:n_train]})
    split.update({i: "val" for i in ids[n_train:n_train + n_val]})
    return split


def log_mel(clip):
    mel = librosa.feature.melspectrogram(
        y=clip, sr=SR, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS)
    # Fixed reference and no per-clip clipping, so loudness is preserved.
    return librosa.power_to_db(mel, ref=1.0, top_db=None).astype(np.float16)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    labels = load_labels(args.data)
    audio = {int(p.stem): p for p in args.data.rglob("*.mp3") if p.stem.isdigit()}
    labels = labels[labels.song_id.isin(audio.keys())]
    split = split_songs(labels.song_id.to_numpy())

    specs, rows, skipped = [], [], []
    size = WINDOW_SEC * SR
    for n, row in enumerate(labels.itertuples(), 1):
        try:
            y, _ = librosa.load(audio[row.song_id], sr=SR, duration=MAX_SEC)
        except Exception as error:
            skipped.append((row.song_id, str(error)))
            continue
        for start in range(0, len(y) - size + 1, size):
            specs.append(log_mel(y[start:start + size]))
            rows.append({"song_id": row.song_id, "start_sec": start // SR,
                         "valence": row.valence, "arousal": row.arousal,
                         "split": split[row.song_id]})
        if n % 100 == 0:
            print(f"{n}/{len(labels)} songs done", flush=True)

    if not specs:
        raise RuntimeError("No clips were produced. Check the audio files.")

    args.out.mkdir(parents=True, exist_ok=True)
    specs = np.stack(specs)
    np.save(args.out / "spectrograms.npy", specs)
    meta = pd.DataFrame(rows)
    meta.to_csv(args.out / "labels.csv", index=False)

    print("Spectrograms:", specs.shape)
    print(meta.split.value_counts().to_string())
    print("Skipped songs:", skipped)


if __name__ == "__main__":
    main()
