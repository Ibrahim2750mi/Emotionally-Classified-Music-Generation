"""Week 1 pipeline: DEAM songs -> mel-spectrograms paired with valence/arousal labels.

Run from the project root:
    python src/spectrogram_pipeline.py              # all songs
    python src/spectrogram_pipeline.py --limit 20   # quick try

Output, in data/processed/:
    melspecs/<song_id>.npy   array of shape (clips, 128 mel bands, 431 time frames), in dB
    clips.csv                one row per clip: file, position in the song, labels, split
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data/raw"
PROCESSED = ROOT / "data/processed"

# Audio settings. Week 2 (classifier) and Week 3 (generator) must use the same ones.
SAMPLE_RATE = 22050     # samples per second; keeps sound up to 11 kHz
N_FFT = 2048            # samples in one analysis window (93 ms)
HOP_LENGTH = 512        # step between windows (23 ms)
N_MELS = 128            # number of mel bands (the height of the picture)
CLIP_SECONDS = 10       # the project asks for clips of 5-15 s
CLIPS_PER_SONG = 4


def load_labels():
    """Read the song-level labels of all 1,802 songs into one table."""
    folder = RAW / "annotations/annotations averaged per song/song_level"
    files = sorted(folder.glob("static_annotations_averaged_songs_*.csv"))
    if len(files) != 2:
        raise FileNotFoundError("DEAM labels missing. Run: python src/download_data.py")

    # The column names in the files start with a space; skipinitialspace removes it.
    table = pd.concat([pd.read_csv(f, skipinitialspace=True) for f in files])
    table = table[["song_id", "valence_mean", "arousal_mean"]]
    table = table.rename(columns={"valence_mean": "valence_raw", "arousal_mean": "arousal_raw"})
    table = table.sort_values("song_id").reset_index(drop=True)

    # People scored songs from 1 to 9, so 5 is neutral. Rescale to -1 ... +1 with 0 as neutral.
    table["valence"] = (table["valence_raw"] - 5) / 4
    table["arousal"] = (table["arousal_raw"] - 5) / 4
    table["quadrant"] = [quadrant(v, a) for v, a in zip(table["valence"], table["arousal"])]
    return table


def quadrant(valence, arousal):
    """Name the corner of the valence-arousal plane. Exactly 0 counts as high."""
    if arousal >= 0:
        return "Q1 happy" if valence >= 0 else "Q2 tense"
    return "Q4 calm" if valence >= 0 else "Q3 sad"


def assign_splits(labels, seed=42):
    """Give each SONG to train (80%), val (10%) or test (10%). Returns {song_id: split}.

    Splitting by song, not by clip, keeps clips of one song out of two different sets.
    Otherwise the test would reward a model for recognising songs it has already heard.
    Each mood is split separately, so all three sets have the same mix of moods.
    """
    rng = np.random.default_rng(seed)
    split = {}
    for _, group in labels.groupby("quadrant"):
        ids = rng.permutation(group["song_id"].to_numpy())
        tenth = round(len(ids) / 10)
        for position, song_id in enumerate(ids):
            split[int(song_id)] = "val" if position < tenth else "test" if position < 2 * tenth else "train"
    return split


def find_audio():
    """Return {song_id: path} for every DEAM mp3 on disk."""
    return {int(p.stem): p for p in (RAW / "audio").rglob("*.mp3") if p.stem.isdigit()}


def clip_starts(duration):
    """Start times of CLIPS_PER_SONG clips, spread evenly over the song, never overlapping."""
    count = min(CLIPS_PER_SONG, int(duration // CLIP_SECONDS))
    if count == 0:
        return []
    if count == 1:
        return [0.0]
    return [float(t) for t in np.linspace(0, duration - CLIP_SECONDS, count)]


def load_clip(path, start):
    """Load one mono clip of exactly CLIP_SECONDS."""
    audio, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True, offset=start, duration=CLIP_SECONDS)
    # Rounding can leave a clip a few samples short or long.
    return librosa.util.fix_length(audio, size=SAMPLE_RATE * CLIP_SECONDS)


def mel_spectrogram_db(audio):
    """Turn a waveform into a mel-spectrogram in dB, shape (N_MELS, time frames).

    ref=1.0 keeps loud songs loud. The common ref=np.max would make every clip peak
    at 0 dB and throw away loudness, which is one of the clues for arousal.
    """
    power = librosa.feature.melspectrogram(
        y=audio, sr=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS
    )
    return librosa.power_to_db(power, ref=1.0, top_db=None)


def process_song(item, out_dir):
    """Save the spectrograms of one song. Returns (song_id, start times, error message)."""
    song_id, path = item
    try:
        starts = clip_starts(sf.info(path).duration)
        if not starts:
            return song_id, [], "shorter than one clip"
        spectrograms = np.stack([mel_spectrogram_db(load_clip(path, s)) for s in starts])
        if not np.isfinite(spectrograms).all():
            return song_id, [], "invalid numbers in the spectrogram"
        # float16 halves the file size; the rounding error is far below what we can hear.
        np.save(out_dir / f"{song_id}.npy", spectrograms.astype(np.float16))
        return song_id, starts, None
    except Exception as error:      # one broken file should not stop the other 1,801
        return song_id, [], f"{type(error).__name__}: {error}"


def run(limit=None, workers=4, out_root=PROCESSED):
    labels = load_labels()
    splits = assign_splits(labels)              # made from all songs, so --limit never changes it
    labels = labels.set_index("song_id")
    audio = find_audio()
    if not audio:
        raise FileNotFoundError("DEAM audio missing. Run: python src/download_data.py")

    songs = [(i, audio[i]) for i in labels.index if i in audio][:limit]
    out_dir = Path(out_root) / "melspecs"
    out_dir.mkdir(parents=True, exist_ok=True)

    # One maths thread per worker. Otherwise every worker uses all CPU cores and they block each other.
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    rows, skipped = [], []
    with ProcessPoolExecutor(workers) as pool:
        results = pool.map(partial(process_song, out_dir=out_dir), songs, chunksize=4)
        for song_id, starts, error in tqdm(results, total=len(songs), unit="song"):
            if error:
                skipped.append((song_id, error))
            for index, start in enumerate(starts):
                rows.append({"song_id": song_id, "clip_index": index, "start_s": round(start, 2),
                             "file": f"melspecs/{song_id}.npy", "split": splits[song_id]})

    clips = pd.DataFrame(rows).join(labels, on="song_id")
    clips.to_csv(Path(out_root) / "clips.csv", index=False)

    print(f"\nSongs with labels : {len(labels)}")
    print(f"Songs processed   : {len(songs) - len(skipped)}")
    print(f"Songs skipped     : {len(skipped)}")
    for song_id, error in skipped[:10]:
        print(f"    {song_id}: {error}")
    print(f"Clips saved       : {len(clips)}  ({CLIP_SECONDS} s each)")
    print("Clips per split   :", clips["split"].value_counts().to_dict())
    print("Clips per quadrant:", clips["quadrant"].value_counts().sort_index().to_dict())
    return clips


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DEAM audio -> mel-spectrograms with labels")
    parser.add_argument("--limit", type=int, help="only process the first N songs")
    parser.add_argument("--workers", type=int, default=4, help="songs processed at the same time")
    parser.add_argument("--out", type=Path, default=PROCESSED, help="output folder")
    args = parser.parse_args()
    run(args.limit, args.workers, args.out)
