"""Week 2: predict valence and arousal from MERT features, scored on the same 5 folds as cross_validate.py.

Run from the project root, after mert_features.py:
    python src/mert_cv.py

Only a small part is trained: a weighted sum of the MERT numbers (ridge regression, which is linear regression
that keeps the weights small so it cannot memorise). Which MERT depth to use, and how small to keep the weights,
is decided inside the training songs of each fold. The held-out songs play no part in it.
"""
import numpy as np
import torch

from baseline import features as simple_features
from cross_validate import CV, FOLDS, assign_folds, usable_clips
from spectrogram_pipeline import PROCESSED
from train_classifier import TARGETS

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
STRENGTHS = [100, 300, 1000, 3000, 10000, 30000]    # how strongly the weights are kept small


def standardise(x, train):
    return (x - x[train].mean(dim=0)) / (x[train].std(dim=0, unbiased=False) + 1e-6)


def ridge(x, y, x_new, strengths=STRENGTHS):
    """Predictions for x_new, one per strength."""
    centre = y.mean(dim=0)
    values, vectors = torch.linalg.eigh(x.T @ x)
    right, left = vectors.T @ (x.T @ (y - centre)), x_new @ vectors
    return [left @ (right / (values + s)[:, None]) + centre for s in strengths]


def choose(inputs, y, train, inner):
    """Best (input, strength) for each target, by cross-validation inside the training songs."""
    error = np.zeros((len(inputs), len(STRENGTHS), 2))
    for i, x in enumerate(inputs):
        for k in inner[train].unique():
            learn, check = train & (inner != k), train & (inner == k)
            z = standardise(x, learn)
            for j, p in enumerate(ridge(z[learn], y[learn], z[check])):
                error[i, j] += ((p - y[check]) ** 2).sum(dim=0).cpu().numpy()
    return [np.unravel_index(error[:, :, t].argmin(), error.shape[:2]) for t in range(2)]


def predict_with(inputs, y, train, best):
    """Train on the given clips with the chosen depth and strength. Returns predictions for every clip."""
    prediction = np.zeros((len(inputs[0]), 2))
    for t, (i, j) in enumerate(best):
        z = standardise(inputs[i], train)
        prediction[:, t] = ridge(z[train], y[train, t:t + 1], z, [STRENGTHS[j]])[0][:, 0].cpu().numpy()
    return prediction


def build_inputs(mert, simple):
    """One input per MERT depth, plus the average of all depths. Loudness etc. are added because MERT's
    input is scaled to a fixed loudness, which would hide it."""
    layers = [mert[:, d] for d in range(1, mert.shape[1])] + [mert[:, 1:].mean(axis=1)]
    return [torch.from_numpy(np.column_stack([layer, simple]).astype(np.float64)).to(DEVICE) for layer in layers]


if __name__ == "__main__":
    clips = usable_clips()
    saved = np.load(PROCESSED / "mert.npz")
    keep = np.isin(saved["song"], clips["song_id"].unique())
    # cross_validate.py keeps train songs first, then val. Here rows follow clips.csv and are reordered on saving.
    ids = saved["song"][keep]
    assert (ids == clips["song_id"].to_numpy()).all()
    simple = np.concatenate([simple_features(np.load(PROCESSED / f"melspecs/{i}.npy").astype(np.float32))
                             for i in clips["song_id"].unique()])
    inputs = build_inputs(saved["features"][keep], simple)
    truth = clips[TARGETS].to_numpy()
    y = torch.from_numpy(truth).to(DEVICE)
    folds = assign_folds(clips)
    fold = np.array([folds[i] for i in ids])
    fold_t = torch.from_numpy(fold).to(DEVICE)
    order = np.concatenate([np.flatnonzero((clips["split"] == s).to_numpy()) for s in ("train", "val")])

    CV.mkdir(parents=True, exist_ok=True)
    for k in range(FOLDS):
        train = fold_t != k
        best = choose(inputs, y, train, inner=fold_t)
        prediction = predict_with(inputs, y, train, best)
        rows = order[fold[order] == k]
        np.savez(CV / f"mert_fold{k}.npz", prediction=prediction[rows], truth=truth[rows], song=ids[rows])
        print(f"fold {k}: " + ", ".join(f"{TARGETS[t]} depth {i + 1 if i < 12 else 'average'} strength {STRENGTHS[j]}"
                                        for t, (i, j) in enumerate(best)), flush=True)
