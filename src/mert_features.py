"""Week 2: describe every clip with MERT, a network pretrained on music. MERT itself is not changed.

Run from the project root (needs data/mert/, see README):
    python src/mert_features.py             # all songs
    python src/mert_features.py --limit 2 --cpu

MERT turns a clip into 768 numbers per moment, at 13 depths of the network. We average over time, so each
clip becomes 13 x 768 numbers. Saved in data/processed/mert.npz, in the same order as clips.csv.
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor

import librosa
import numpy as np
import pandas as pd

from spectrogram_pipeline import CLIP_SECONDS, PROCESSED, ROOT, find_audio

MERT_DIR = ROOT / "data/mert"
MERT_RATE = 24000       # MERT was trained on this sample rate


def load_song(item):
    """The clips of one song at 24 kHz, each scaled to mean 0 and spread 1, as MERT expects."""
    path, starts = item
    clips = []
    for start in starts:
        audio, _ = librosa.load(path, sr=MERT_RATE, mono=True, offset=start, duration=CLIP_SECONDS)
        audio = librosa.util.fix_length(audio, size=MERT_RATE * CLIP_SECONDS)
        clips.append((audio - audio.mean()) / np.sqrt(audio.var() + 1e-7))
    return np.stack(clips).astype(np.float32)


def load_mert(device):
    # MERT-v1-95M has the same structure as HuBERT, which transformers already contains,
    # so none of the code that comes with the download has to run.
    from transformers import HubertConfig, HubertModel
    config = HubertConfig.from_json_file(MERT_DIR / "config.json")
    model, info = HubertModel.from_pretrained(MERT_DIR, config=config, output_loading_info=True)
    if info["missing_keys"] or info["mismatched_keys"]:
        raise RuntimeError(f"MERT did not load completely: {info}")
    return model.to(device).eval()


def main():
    import torch
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, help="only the first songs, for a quick check")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()

    clips, audio = pd.read_csv(PROCESSED / "clips.csv"), find_audio()
    songs = list(clips.groupby("song_id", sort=False)["start_s"].apply(list).items())[:args.limit]
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model = load_mert(device)

    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    features = []
    with ProcessPoolExecutor(args.workers) as pool, torch.inference_mode():
        for first in range(0, len(songs), 40):          # small groups, so audio never fills the memory
            group = [(audio[i], starts) for i, starts in songs[first:first + 40]]
            for waves in pool.map(load_song, group):
                with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                    layers = model(torch.from_numpy(waves).to(device), output_hidden_states=True).hidden_states
                features.append(torch.stack([h.float().mean(dim=1) for h in layers], dim=1).cpu().numpy())
            print(f"{min(first + 40, len(songs))}/{len(songs)} songs", flush=True)
    features = np.concatenate(features)
    assert np.isfinite(features).all()
    ids = np.concatenate([[i] * len(starts) for i, starts in songs])
    print("features", features.shape)
    if not args.limit:
        assert (ids == clips["song_id"].to_numpy()).all()
        np.savez(PROCESSED / "mert.npz", features=features.astype(np.float32), song=ids)


if __name__ == "__main__":
    main()
