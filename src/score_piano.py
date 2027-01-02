"""Week 3: score every EMOPIA piano clip with the final scorer, to check it against the human mood labels.

Run from the project root:
    python src/score_piano.py
    python src/score_piano.py --dataset vgmidi      # the second test set

Every clip is played as piano, and up to 3 pieces of 10 s are scored. One volume setting is used for all clips,
chosen so that the piano is on average as loud as DEAM's music: quiet clips stay quieter than loud ones.
Saves data/processed/piano_scores.npz, one row per 10 s piece.
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor

import librosa
import numpy as np
import pandas as pd

from baseline import features as simple_features
from mert_features import MERT_RATE
from piano import RATE, render
from spectrogram_pipeline import PROCESSED, ROOT, SAMPLE_RATE, mel_spectrogram_db

EMOPIA = ROOT / "data/emopia/EMOPIA_2.2"
SECONDS, PIECES = 10, 3


def prepare_clip(path):
    """Spectrograms and 24 kHz audio of up to 3 pieces, plus simple facts about the notes in each piece."""
    import pretty_midi
    midi = pretty_midi.PrettyMIDI(str(path))
    audio = render(midi)
    length = len(audio) / RATE
    count = min(PIECES, max(1, int(length // SECONDS)))
    starts = np.linspace(0, max(0, length - SECONDS), count) if count > 1 else [0.0]
    notes = [n for i in midi.instruments for n in i.notes]
    mels, waves, facts = [], [], []
    for start in starts:
        piece = librosa.util.fix_length(audio[int(start * RATE):][:RATE * SECONDS], size=RATE * SECONDS)
        mels.append(mel_spectrogram_db(librosa.resample(piece, orig_sr=RATE, target_sr=SAMPLE_RATE)))
        wave = librosa.resample(piece, orig_sr=RATE, target_sr=MERT_RATE)
        waves.append((wave - wave.mean()) / np.sqrt(wave.var() + 1e-7))
        inside = [n for n in notes if start <= n.start < start + SECONDS]
        facts.append([len(inside) / SECONDS, np.mean([n.velocity for n in inside] or [0]),
                      np.mean([n.pitch for n in inside] or [0]), np.abs(piece).max()])
    return path.stem, length, np.stack(mels), np.stack(waves).astype(np.float32), np.array(facts)


def main():
    import torch
    from final_scorer import DEVICE, Scorer, mert_part
    from train_classifier import predict
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["emopia", "vgmidi"], default="emopia")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    folder = EMOPIA / "midis" if args.dataset == "emopia" else ROOT / "data/vgmidi/labelled/midi"
    paths = sorted(folder.glob("Q*.mid" if args.dataset == "emopia" else "*.mid"))
    save = PROCESSED / ("piano_scores.npz" if args.dataset == "emopia" else "vgmidi_scores.npz")
    if args.limit:
        paths = paths[::max(1, len(paths) // args.limit)][:args.limit]
    clips = pd.read_csv(PROCESSED / "clips.csv")
    some = clips["song_id"].unique()[::10]
    deam = simple_features(np.concatenate([np.load(PROCESSED / f"melspecs/{i}.npy") for i in some]).astype(np.float32))

    scorer = Scorer(DEVICE)
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    names, lengths, mels, facts, mert = [], [], [], [], []
    with ProcessPoolExecutor(args.workers) as pool, torch.inference_mode():
        for first in range(0, len(paths), 60):
            for name, length, mel, wave, fact in pool.map(prepare_clip, paths[first:first + 60], chunksize=4):
                with torch.autocast(DEVICE, dtype=torch.float16, enabled=DEVICE == "cuda"):
                    layers = scorer.mert(torch.from_numpy(wave).to(DEVICE), output_hidden_states=True).hidden_states
                mert.append(torch.stack([h.float().mean(dim=1) for h in layers], dim=1).cpu().numpy())
                names += [name] * len(mel)
                lengths += [length] * len(mel)
                mels.append(mel.astype(np.float32))
                facts.append(fact)
            print(f"{min(first + 60, len(paths))}/{len(paths)} clips", flush=True)
    mels, mert, facts = np.concatenate(mels), np.concatenate(mert), np.concatenate(facts)

    gain = float(np.mean(deam[:, 0]) - np.mean(simple_features(mels)[:, 0]))       # dB, the same for every clip
    mels += gain
    votes = [np.mean([predict(m, torch.from_numpy(mels), mean, std) if DEVICE == "cpu" else
                      torch.cat([predict(m, part.to(DEVICE), mean, std).cpu() for part in torch.from_numpy(mels).split(256)]).numpy()
                      for m, mean, std in runs], axis=0) for runs in scorer.networks]
    votes.append(mert_part(mert, simple_features(mels), scorer.saved))
    print(f"volume change {gain:+.1f} dB, loudest sample before it {facts[:, 3].max():.2f}, pieces {len(names)}, "
          f"clip length {np.median(lengths):.0f} s")
    print("average score", np.mean(votes, axis=(0, 1)).round(3), "spread", np.mean(votes, axis=0).std(axis=0).round(3))
    if not args.limit:
        np.savez(save, name=names, length=lengths, votes=np.stack(votes), facts=facts,
                 simple=simple_features(mels), mert=mert.astype(np.float32), gain=gain)


if __name__ == "__main__":
    main()
