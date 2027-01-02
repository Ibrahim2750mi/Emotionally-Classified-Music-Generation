"""Week 3: a valence and arousal scorer for piano, trained on EMOPIA's human labels.

Run from the project root, after score_piano.py:
    python src/piano_scorer.py --stability      # 5-fold cross-validation, repeated with 10 different splits
    python src/piano_scorer.py --build          # train on all of EMOPIA, save models/piano_scorer.joblib
    python src/piano_scorer.py --unseen         # test that on VGMIDI (needs score_piano.py --dataset vgmidi)

Two views of a clip vote: facts about its notes (note_features.py) and how it sounds (MERT features).
Clips of one song are always kept on the same side of a split.
"""
import argparse
import json
import warnings

import joblib
import numpy as np
import pretty_midi
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from note_features import midi_features, note_features
from spectrogram_pipeline import PROCESSED, ROOT
from vgmidi import load_ratings

HIGH = {"valence": (1, 4), "arousal": (1, 2)}
MIDIS = ROOT / "data/emopia/EMOPIA_2.2/midis"
warnings.filterwarnings("ignore", category=FutureWarning)


def average_mert(d):
    """MERT features per clip: the middle depths, averaged over the 10 s pieces of a clip. Returns (names, features)."""
    names, index = np.unique(d["name"], return_inverse=True)
    mert = np.zeros((len(names), 768))
    np.add.at(mert, index, d["mert"][:, 6:10].mean(axis=1))
    return names, mert / np.bincount(index)[:, None]


def load():
    """Note facts, MERT features (one row per clip), quarter and song of every EMOPIA clip."""
    d = np.load(PROCESSED / "piano_scores.npz")
    names, mert = average_mert(d)
    notes = np.array([midi_features(pretty_midi.PrettyMIDI(str(MIDIS / f"{n}.mid"))) for n in names])
    quarter = np.array([int(n[1]) for n in names])
    song = np.array([n[3:].rsplit("_", 1)[0] for n in names])
    return notes, mert, quarter, song


def parts(seed=0):
    return {"notes, trees": (0, ExtraTreesClassifier(300, min_samples_leaf=3, max_features=0.3, n_jobs=4, random_state=seed)),
            "notes, logistic": (0, make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000))),
            "MERT, logistic": (1, make_pipeline(StandardScaler(), LogisticRegression(C=0.001, max_iter=3000)))}


def stability(repeats):
    notes, mert, quarter, song = load()
    inputs, rows, both = (notes, mert), {}, []
    for repeat in range(repeats):
        votes = {t: {n: np.zeros(len(song)) for n in parts()} for t in HIGH}
        for train, held_out in GroupKFold(5, shuffle=True, random_state=repeat).split(notes, groups=song):
            assert not set(song[train]) & set(song[held_out])
            for target, quarters in HIGH.items():
                y = np.isin(quarter, quarters)
                for name, (view, model) in parts(repeat).items():
                    model.fit(inputs[view][train], y[train])
                    votes[target][name][held_out] = model.predict_proba(inputs[view][held_out])[:, 1]
        right = np.ones(len(song), dtype=bool)
        for target, quarters in HIGH.items():
            y, v = np.isin(quarter, quarters), votes[target]
            v["all (notes count double)"] = np.mean(list(v.values()), axis=0)
            right &= (v["all (notes count double)"] > 0.5) == y
            for name, p in v.items():
                rows.setdefault((target, name), []).append(
                    [roc_auc_score(y, p), accuracy_score(y, p > 0.5), balanced_accuracy_score(y, p > 0.5)])
        both.append(right.mean())
        print(f"split {repeat + 1}/{repeats} done", flush=True)
    result = {}
    print(f"\n{'':<36}right order: mean (lowest-highest)   high/low accuracy: mean (lowest-highest)")
    for (target, name), values in rows.items():
        v = np.array(values)
        result[f"{target}: {name}"] = {"right_order": v[:, 0].round(4).tolist(), "accuracy": v[:, 1].round(4).tolist(),
                                       "balanced_accuracy": v[:, 2].round(4).tolist()}
        print(f"{target + ': ' + name:<36}{v[:, 0].mean():.3f} ({v[:, 0].min():.3f}-{v[:, 0].max():.3f})"
              f"{'':<17}{v[:, 1].mean():.3f} ({v[:, 1].min():.3f}-{v[:, 1].max():.3f})")
    print(f"both right (correct quarter): {np.mean(both):.3f} ({min(both):.3f}-{max(both):.3f})")
    result["correct quarter"] = np.round(both, 4).tolist()
    (ROOT / "models/piano_stability.json").write_text(json.dumps(result, indent=1))


def build():
    notes, mert, quarter, _ = load()
    fitted = {t: {n: (view, model.fit((notes, mert)[view], np.isin(quarter, q))) for n, (view, model) in parts().items()}
              for t, q in HIGH.items()}
    joblib.dump(fitted, ROOT / "models/piano_scorer.joblib")
    return fitted


def score(fitted, notes, mert):
    """Chance that people call the clip high, for valence and arousal. Shape (clips, 2), from 0 to 1."""
    return np.stack([np.mean([m.predict_proba((notes, mert)[view])[:, 1] for view, m in fitted[t].values()], axis=0)
                     for t in HIGH], axis=1)


def windows(ratings):
    """Note facts of every VGMIDI piece in 30 s windows, about as long as an EMOPIA clip, and the piece of each window."""
    rows, own = [], []
    for i, path in enumerate(ratings["path"]):
        midi = pretty_midi.PrettyMIDI(str(path))
        notes, end = [(n.start, n.end, n.pitch, n.velocity) for x in midi.instruments for n in x.notes], midi.get_end_time()
        for start in np.arange(max(1, int(end // 30))) * 30:
            length = min(30, end)
            features = note_features([n for n in notes if start <= n[0] < start + length], length)
            if features.any():
                rows.append(features)
                own.append(i)
    return np.array(rows), np.array(own)


def unseen():
    """Compare with the average rating of about 30 people on each VGMIDI piece. Nothing was trained on VGMIDI."""
    fitted = joblib.load(ROOT / "models/piano_scorer.joblib")
    ratings = load_ratings()
    d = np.load(PROCESSED / "vgmidi_scores.npz")
    names, mert = average_mert(d)
    mert = mert[[list(names).index(p.stem) for p in ratings["path"]]]
    week2 = np.stack([d["votes"].mean(axis=0)[d["name"] == p.stem].mean(axis=0) for p in ratings["path"]])
    features, own = windows(ratings)
    p = score(fitted, features, mert[own])
    p = np.stack([np.bincount(own, p[:, t]) / np.bincount(own) for t in range(2)], axis=1)
    result, rng = {}, np.random.default_rng(0)
    for t, target in enumerate(HIGH):
        truth = ratings[target].to_numpy()
        for name, guess in [("Week 2 scorer", week2[:, t]), ("piano scorer", p[:, t])]:
            draws = [spearmanr(guess[i], truth[i])[0] for i in rng.integers(len(truth), size=(1000, len(truth)))]
            low, top = np.percentile(draws, [2.5, 97.5])
            row = {"rank_correlation": spearmanr(guess, truth)[0], "from": low, "to": top,
                   "r2_after_best_line": np.corrcoef(guess, truth)[0, 1] ** 2,
                   "right_order": roc_auc_score(truth > np.median(truth), guess)}
            result[f"{target}: {name}"] = {k: round(float(v), 3) for k, v in row.items()}
            print(f"{target}: {name:<15}", result[f"{target}: {name}"])
    print("pieces", len(ratings), " link between the two scores", round(np.corrcoef(p.T)[0, 1], 2))
    (ROOT / "models/piano_unseen.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stability", action="store_true")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--unseen", action="store_true")
    args = parser.parse_args()
    if args.stability:
        stability(args.repeats)
    if args.build:
        build()
    if args.unseen:
        unseen()
