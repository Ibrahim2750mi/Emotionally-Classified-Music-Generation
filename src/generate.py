"""Week 3: two numbers in, piano music out.

    python src/generate.py --valence 8 --arousal 7 --seconds 10         # writes a .mid and a .wav to outputs/
    python src/generate.py --sliders                                    # do the notes change when the numbers change?
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import torch

from generator import load, write
from note_features import NAMES, note_features
from tokens import decode, find_key

SHOWN = ("notes per second", "key strength mean", "pitch mean", "note length", "major minus minor")
LABELS = ("notes/s", "loudness", "pitch", "log length", "major-minor", "in major")


def facts(events, seconds):
    notes = [(n.start, n.end, n.pitch, n.velocity) for n in decode(events, seconds).instruments[0].notes]
    return note_features(notes, seconds)


def scores_of(features):
    """Valence and arousal from 1 to 9. Only the piano scorer's note models vote, so no sound is needed."""
    scorer = joblib.load(Path(__file__).parents[1] / "models/piano_scorer.joblib")
    return np.stack([1 + 8 * np.mean([m.predict_proba(features)[:, 1] for view, m in scorer[t].values() if view == 0], axis=0)
                     for t in ("valence", "arousal")], axis=1)


def write_best(model, valence, arousal, seconds, strength, seed=None, tries=16):
    """Write several clips and keep the one that the piano scorer places closest to the two numbers.

    Returns the clip and its valence and arousal, from 1 to 9."""
    clips = write(model, [[valence, arousal]] * tries, seconds, strength, seed=seed)
    features = np.array([facts(c, seconds) for c in clips])
    scores = scores_of(features)
    distance = ((scores - [valence, arousal]) ** 2).sum(axis=1)
    distance[~features.any(axis=1)] = np.inf        # fewer than 4 notes: nothing to score
    chosen = distance.argmin()
    return clips[chosen], scores[chosen]


def sliders(model, clips, seconds, strength, out):
    """Move one number from 1 to 9 while the other stays at 5, and measure the notes. Averages over many clips."""
    result = {}
    for t, target in enumerate(("valence", "arousal")):
        print(f"\n{target:<10}" + "".join(f"{x:>14}" for x in LABELS))
        for value in (1, 3, 5, 7, 9):
            asked = np.full((clips, 2), 5.0)
            asked[:, t] = value
            rows = []
            for events in write(model, asked, seconds, strength, seed=value):
                rows.append(np.append(facts(events, seconds)[[NAMES.index(s) for s in SHOWN]], find_key(events)[1]))
            rows = np.array(rows)
            result[f"{target} {value}"] = {"mean": rows.mean(axis=0).round(3).tolist(),
                                           "uncertainty": (rows.std(axis=0) / clips ** 0.5).round(3).tolist()}
            print(f"{value:<10}" + "".join(f"{m:>8.2f} ±{e:4.2f}" for m, e in zip(*result[f"{target} {value}"].values())))
    out.write_text(json.dumps(dict(columns=LABELS, clips=clips, seconds=seconds, strength=strength, result=result), indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/generator_mood.pt")
    parser.add_argument("--valence", type=float, default=5)
    parser.add_argument("--arousal", type=float, default=5)
    parser.add_argument("--seconds", type=float, default=10)
    parser.add_argument("--strength", type=float, nargs="+", default=[1.0], help="one number, or one each for valence and arousal")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--tries", type=int, default=16, help="write this many clips and keep the best match")
    parser.add_argument("--out", default="outputs")
    parser.add_argument("--sliders", action="store_true")
    parser.add_argument("--clips", type=int, default=32, help="clips per setting for --sliders")
    args = parser.parse_args()
    if not (1 <= args.valence <= 9 and 1 <= args.arousal <= 9):
        parser.error("valence and arousal go from 1 to 9")
    model = load(args.model, "cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.sliders:
        sliders(model, args.clips, args.seconds, args.strength, out / "sliders.json")
    else:
        import soundfile
        from piano import RATE, render
        events, scores = write_best(model, args.valence, args.arousal, args.seconds, args.strength, args.seed, args.tries)
        midi = decode(events, args.seconds)
        path = out / f"v{args.valence:g}_a{args.arousal:g}"
        midi.write(f"{path}.mid")
        soundfile.write(f"{path}.wav", render(midi), RATE)
        print(f"{len(midi.instruments[0].notes)} notes, scored valence {scores[0]:.1f} arousal {scores[1]:.1f} -> {path}.wav")
