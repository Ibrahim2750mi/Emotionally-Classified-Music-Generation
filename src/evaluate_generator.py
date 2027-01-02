"""Week 3: does the music follow the two numbers, and is it new?

Run from the project root (needs VGMIDI's "labelled" folder in data/vgmidi/):
    python src/evaluate_generator.py

Writes 16 clips for each of 15 requests and scores them with two judges. The piano scorer also chooses the best clips, so it
cannot prove that choosing helps. The second judge can: it learned from VGMIDI, where about 30 people rated each piece,
and plays no part in training the generator or in choosing clips. It is still a program, not a listener.
"""
import json

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from generate import facts, scores_of
from generator import load, write
from piano_scorer import windows
from spectrogram_pipeline import PROCESSED, ROOT
from tokens import PEDAL
from vgmidi import load_ratings

VALENCES, AROUSALS, TRIES, SECONDS = (1, 3, 5, 7, 9), (2, 5, 8), 16, 10


def judge(features):
    """Scores from the separate judge, and how well it ranks VGMIDI pieces it has not seen."""
    ratings = load_ratings()
    x, own = windows(ratings)
    models = lambda: (make_pipeline(StandardScaler(), Ridge(300)),
                      ExtraTreesRegressor(300, min_samples_leaf=5, max_features=0.3, n_jobs=4, random_state=0))
    guess = lambda x, y, new: np.mean([m.fit(x, y).predict(new) for m in models()], axis=0)
    scores, trust = [], {}
    for target in ("valence", "arousal"):
        truth = ratings[target].to_numpy()
        unseen = np.zeros(len(x))
        for train, held_out in GroupKFold(5).split(x, groups=own):
            unseen[held_out] = guess(x[train], truth[own[train]], x[held_out])
        pieces = np.unique(own)
        trust[target] = spearmanr([unseen[own == p].mean() for p in pieces], truth[pieces])[0]
        scores.append(guess(x, truth[own], features))
    return np.stack(scores, axis=1), trust


def shared_runs(clips, steps):
    """Share of clips with a run of this many steps between notes that is also in the training music, in any key."""
    runs = lambda e: {d[i:i + steps].tobytes() for d in [np.diff(e[e[:, 1] != PEDAL][:, 1].astype(int))]
                      for i in range(len(d) - steps + 1)}
    d = np.load(PROCESSED / "mood_tokens.npz")
    events, begin = d["events"], d["begin"]
    known = set().union(*(runs(events[begin[i]:begin[i + 1]]) for i in np.flatnonzero(~d["validation"])))
    return float(np.mean([bool(runs(c) & known) for c in clips]))


if __name__ == "__main__":
    model = load(ROOT / "models/generator_mood.pt", "cuda" if torch.cuda.is_available() else "cpu")
    asked = np.array([(v, a) for a in AROUSALS for v in VALENCES for _ in range(TRIES)], dtype=float)
    clips = []
    for part in np.split(np.arange(len(asked)), 6):
        clips += write(model, asked[part], SECONDS, seed=int(part[0]))
        print(f"{len(clips)} of {len(asked)} clips", flush=True)
    features = np.array([facts(c, SECONDS) for c in clips])
    own = scores_of(features)
    other, trust = judge(features)
    distance = ((own - asked) ** 2).sum(axis=1)

    result = {"separate judge on unseen VGMIDI pieces": trust, "clips sharing 16 steps with training": shared_runs(clips, 16)}
    random = np.random.default_rng(0)
    for tries in (1, 4, 8, 16):
        groups = np.arange(len(asked)).reshape(-1, tries)
        kept = groups[np.arange(len(groups)), distance[groups].argmin(axis=1)]
        for t, target in enumerate(("valence", "arousal")):
            for name, s in (("piano scorer", own), ("separate judge", other)):
                draws = [spearmanr(asked[i, t], s[i, t])[0] for i in random.choice(kept, (1000, len(kept)))]
                row = [spearmanr(asked[kept, t], s[kept, t])[0], *np.nanpercentile(draws, [2.5, 97.5])]
                result[f"best of {tries}, {target}, {name}"] = np.round(row, 2).tolist()
    for name, value in result.items():
        print(f"{name:<45}{value}")
    (ROOT / "models/generator_result.json").write_text(json.dumps(result, indent=1))
