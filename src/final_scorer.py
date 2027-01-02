"""Week 2: the final scorer = the average of our small CNN, ResNet18 and MERT.

Chosen by cross-validation (cross_validate.py), using R2 over clips. Run from the project root:
    python src/final_scorer.py --build      # fit the MERT part, save models/final_mert.npz
    python src/final_scorer.py --test       # score the test songs

CNN and ResNet18 each count as the average of their 3 trained runs.
"""
import argparse
import json

import librosa
import numpy as np
import pandas as pd
import torch

from baseline import features as simple_features, r2
from evaluate_classifier import load_model
from mert_cv import DEVICE, STRENGTHS, build_inputs, choose
from mert_features import MERT_RATE, load_mert
from cross_validate import assign_folds
from spectrogram_pipeline import PROCESSED, SAMPLE_RATE, mel_spectrogram_db
from train_classifier import MODELS, TARGETS, load_data, predict, prepare

NETWORKS = [("small_cnn", 3), ("resnet18", 3)]


def simple_for(song_ids):
    return np.concatenate([simple_features(np.load(PROCESSED / f"melspecs/{i}.npy").astype(np.float32))
                           for i in song_ids])


def build():
    """Fit the MERT part on all songs except the test songs."""
    clips = pd.read_csv(PROCESSED / "clips.csv")
    use = (clips["split"] != "test").to_numpy()
    clips = clips[use]
    simple = simple_for(clips["song_id"].unique())
    inputs = build_inputs(np.load(PROCESSED / "mert.npz")["features"][use], simple)
    y = torch.from_numpy(clips[TARGETS].to_numpy()).to(DEVICE)
    fold = torch.from_numpy(clips["song_id"].map(assign_folds(clips)).to_numpy().copy()).to(DEVICE)
    everything = torch.ones(len(y), dtype=torch.bool, device=DEVICE)
    best = choose(inputs, y, everything, inner=fold)
    parts = {}
    for t, (i, j) in enumerate(best):
        x, target = inputs[i], y[:, t]
        mean, std = x.mean(dim=0), x.std(dim=0, unbiased=False) + 1e-6
        z = (x - mean) / std
        square = z.T @ z + STRENGTHS[j] * torch.eye(z.shape[1], dtype=z.dtype, device=DEVICE)
        weights = torch.linalg.solve(square, z.T @ (target - target.mean()))
        parts.update({f"depth{t}": i, f"mean{t}": mean.cpu().numpy(), f"std{t}": std.cpu().numpy(),
                      f"weights{t}": weights.cpu().numpy(), f"average{t}": target.mean().item()})
        print(f"{TARGETS[t]}: MERT depth {i + 1 if i < 12 else 'average'}, strength {STRENGTHS[j]}")
    np.savez(MODELS / "final_mert.npz", **parts)


def mert_part(mert, simple, saved):
    """mert (clips, 13, 768) and simple features (clips, 3) -> (clips, 2)."""
    result = []
    for t in range(2):
        depth = int(saved[f"depth{t}"])
        layer = mert[:, depth + 1] if depth < 12 else mert[:, 1:].mean(axis=1)
        z = (np.column_stack([layer, simple]) - saved[f"mean{t}"]) / saved[f"std{t}"]
        result.append(z @ saved[f"weights{t}"] + saved[f"average{t}"])
    return np.stack(result, axis=1)


class Scorer:
    """score(audio, rate) -> (valence, arousal), each about -1 to +1."""

    def __init__(self, device="cpu"):
        self.device = torch.device(device)
        self.networks = [[load_model(MODELS / f"{name}_seed{s}.pt", self.device) for s in range(runs)]
                         for name, runs in NETWORKS]
        self.mert, self.saved = load_mert(self.device), dict(np.load(MODELS / "final_mert.npz"))

    @torch.no_grad()
    def score_piece(self, audio, rate):
        mel = mel_spectrogram_db(librosa.resample(audio, orig_sr=rate, target_sr=SAMPLE_RATE))
        x = torch.from_numpy(mel).float().unsqueeze(0).to(self.device)
        votes = [np.mean([m(prepare(x, mean, std))[0].cpu().numpy() for m, mean, std in runs], axis=0)
                 for runs in self.networks]
        wave = librosa.resample(audio, orig_sr=rate, target_sr=MERT_RATE)
        wave = ((wave - wave.mean()) / np.sqrt(wave.var() + 1e-7)).astype(np.float32)
        layers = self.mert(torch.from_numpy(wave)[None].to(self.device), output_hidden_states=True).hidden_states
        features = np.stack([h[0].mean(dim=0).cpu().numpy() for h in layers])[None]
        votes.append(mert_part(features, simple_features(mel[None]), self.saved)[0])
        return np.mean(votes, axis=0)

    def score(self, audio, rate, seconds=10):
        """Long audio is cut into 10 s pieces and the scores are averaged."""
        size = rate * seconds
        pieces = [audio[i:i + size] for i in range(0, len(audio), size)]
        # A leftover shorter than 5 s says little about the mood, unless it is all we have.
        pieces = [p for p in pieces if len(p) >= size // 2] or [audio]
        return np.mean([self.score_piece(p, rate) for p in pieces], axis=0)


def metrics(p, t):
    ccc = [2 * np.cov(p[:, i], t[:, i], bias=True)[0, 1] /
           (p[:, i].var() + t[:, i].var() + (p[:, i].mean() - t[:, i].mean()) ** 2) for i in range(2)]
    return {"r2": dict(zip(TARGETS, r2(p, t).round(4).tolist())),
            "average_miss_1_to_9": dict(zip(TARGETS, (np.abs(p - t).mean(axis=0) * 4).round(3).tolist())),
            "ccc": dict(zip(TARGETS, np.round(ccc, 3).tolist()))}


def test():
    device = torch.device(DEVICE)
    x, y, ids = load_data(device, ["test"])["test"]
    clips = pd.read_csv(PROCESSED / "clips.csv")
    use = (clips["split"] == "test").to_numpy()
    assert (clips["song_id"][use].to_numpy() == ids).all()
    votes = {}
    for name, runs in NETWORKS:
        votes[name] = np.mean([predict(m, x, mean, std).cpu().numpy() for m, mean, std in
                               (load_model(MODELS / f"{name}_seed{s}.pt", device) for s in range(runs))], axis=0)
    votes["mert"] = mert_part(np.load(PROCESSED / "mert.npz")["features"][use], simple_for(pd.unique(ids)),
                              dict(np.load(MODELS / "final_mert.npz")))
    votes["final (all three)"] = np.mean(list(votes.values()), axis=0)
    truth = y.cpu().numpy()
    per_song = lambda v: pd.DataFrame(v).groupby(ids).mean().to_numpy()
    result = {n: {"over_clips": metrics(p, truth), "over_songs": metrics(per_song(p), per_song(truth))}
              for n, p in votes.items()}
    (MODELS / "final_test_result.json").write_text(json.dumps(result, indent=1))
    np.savez(MODELS / "final_test_predictions.npz", prediction=votes["final (all three)"], truth=truth, song=ids)
    for n, r in result.items():
        print(f"{n:<18} clips R2 {r['over_clips']['r2']}  songs R2 {r['over_songs']['r2']}")
    print(json.dumps(result["final (all three)"], indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    if args.build:
        build()
    if args.test:
        test()
