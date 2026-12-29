"""Week 2: compare the trained models, pick the winner, and test it once.

Run from the project root, after training:
    python src/evaluate_classifier.py            # compare on validation songs
    python src/evaluate_classifier.py --test     # also score the winner on the test songs

The winner is chosen by validation error only. The test songs play no part in any choice.
"""
import argparse
import json
import shutil

import numpy as np
import pandas as pd
import torch

import models
from spectrogram_pipeline import quadrant
from train_classifier import MODELS, load_data, predict, scores


def compare():
    """One row per model: average over its random starts."""
    runs = [json.loads(f.read_text()) for f in sorted(MODELS.glob("*_seed*.json"))]
    table = pd.DataFrame([{"model": r["model"], "seed": r["seed"], "val_mse": r["val_mse"],
                           "r2_valence": r["val"]["valence"]["r2"], "r2_arousal": r["val"]["arousal"]["r2"],
                           "best_epoch": r["best_epoch"], "seconds": r["seconds"]} for r in runs])
    summary = table.groupby("model").agg(
        runs=("seed", "size"), val_mse=("val_mse", "mean"), spread=("val_mse", "std"),
        r2_valence=("r2_valence", "mean"), r2_arousal=("r2_arousal", "mean"),
        best_epoch=("best_epoch", "mean"), seconds=("seconds", "mean")).sort_values("val_mse")
    return table, summary


def load_model(path, device):
    saved = torch.load(path, map_location=device, weights_only=True)
    model = models.build(saved["model"], download=False).to(device)
    model.load_state_dict(saved["state"])
    return model.eval(), saved["mean"], saved["std"]


def moods(values):
    return np.array([quadrant(v, a) for v, a in values])


def test(path, device):
    model, mean, std = load_model(path, device)
    x, y, song_ids = load_data(device, ["test"])["test"]
    prediction, truth = predict(model, x, mean, std).cpu().numpy(), y.cpu().numpy()

    # A song's score: the average over its four clips.
    songs = pd.DataFrame(np.hstack([prediction, truth])).groupby(song_ids).mean().to_numpy()
    result = {"file": path.name, "clips": len(x), "songs": len(songs),
              "per_clip": scores(prediction, truth), "per_song": scores(songs[:, :2], songs[:, 2:]),
              "mood_accuracy_per_clip": float((moods(prediction) == moods(truth)).mean()),
              "mood_accuracy_per_song": float((moods(songs[:, :2]) == moods(songs[:, 2:])).mean()),
              "mood_accuracy_always_most_common": float(pd.Series(moods(songs[:, 2:])).value_counts(normalize=True).max())}
    (MODELS / "test_result.json").write_text(json.dumps(result, indent=1))
    np.savez(MODELS / "test_predictions.npz", prediction=songs[:, :2], truth=songs[:, 2:])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()

    table, summary = compare()
    print(summary.round(4).to_string())
    winner = summary.index[0]
    best = table[table["model"] == winner].sort_values("val_mse").iloc[0]
    path = MODELS / f"{winner}_seed{best['seed']}.pt"
    shutil.copy(path, MODELS / "best_classifier.pt")
    print(f"\nWinner by validation error: {winner} (seed {best['seed']}), copied to models/best_classifier.pt")
    if args.test:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(json.dumps(test(path, device), indent=1))
