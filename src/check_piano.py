"""Week 3: can our scorer be trusted on piano? Compares its scores with EMOPIA's human mood labels.

Run from the project root, after score_piano.py:
    python src/check_piano.py

EMOPIA has no 1-9 scores, only which quarter of the valence-arousal plane a clip is in. So we ask: if we pick one
clip people called high and one they called low, how often does the scorer put them in the right order?
100% = always, 50% = coin toss.
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from spectrogram_pipeline import PROCESSED, ROOT

HIGH = {"valence": [1, 4], "arousal": [1, 2]}       # quarters that are high on each scale


def right_order(score, high):
    """Chance that a random 'high' clip scores above a random 'low' clip (also called AUC)."""
    ranks, n = rankdata(score), high.sum()
    return (ranks[high].sum() - n * (n + 1) / 2) / (n * (~high).sum())


def with_range(score, high, song, rounds=500):
    """Value and 95% range, found by drawing the songs again and again at random (bootstrap)."""
    rng, rows = np.random.default_rng(0), pd.Series(range(len(song))).groupby(song).apply(np.array).to_list()
    draws = []
    for _ in range(rounds):
        i = np.concatenate([rows[j] for j in rng.integers(len(rows), size=len(rows))])
        draws.append(right_order(score[i], high[i]))
    return right_order(score, high), *np.percentile(draws, [2.5, 97.5])


if __name__ == "__main__":
    d = np.load(PROCESSED / "piano_scores.npz")
    columns = {}
    for t, target in enumerate(["valence", "arousal"]):
        for name, v in zip(["small CNN", "ResNet18", "MERT"], d["votes"]):
            columns[f"{target}|{name}"] = v[:, t]
        columns[f"{target}|final scorer"] = d["votes"].mean(axis=0)[:, t]
    for i, fact in enumerate(["notes per second", "how hard keys are hit", "average pitch"]):
        columns[f"fact|{fact}"] = d["facts"][:, i]
    clips = pd.DataFrame(columns).groupby(d["name"]).mean()
    quarter = clips.index.str[1].astype(int).to_numpy()
    song = clips.index.str[3:].str.rsplit("_", n=1).str[0].to_numpy()
    print(f"{len(clips)} clips from {len(set(song))} songs, per quarter {np.bincount(quarter)[1:].tolist()}")

    result = {}
    for target, quarters in HIGH.items():
        high = np.isin(quarter, quarters)
        print(f"\n{target}: high = Q{quarters}")
        for c in [c for c in clips if c.startswith((target, "fact"))]:
            value, low, top = with_range(clips[c].to_numpy(), high, song)
            result[f"{target}: {c.split('|')[1]}"] = [round(x, 3) for x in (value, low, top)]
            print(f"  {c.split('|')[1]:<22} right order {value:.0%}  ({low:.0%} to {top:.0%})")
    # Does valence work when arousal is already known? And the other way round.
    for target, groups in [("valence", [(1, 2), (4, 3)]), ("arousal", [(1, 4), (2, 3)])]:
        for a, b in groups:
            use = np.isin(quarter, [a, b])
            value = right_order(clips[f"{target}|final scorer"].to_numpy()[use], quarter[use] == a)
            result[f"{target}: Q{a} above Q{b}"] = round(float(value), 3)
            print(f"{target}: Q{a} above Q{b} in {value:.0%} of pairs")
    scores = clips[["valence|final scorer", "arousal|final scorer"]] * 4 + 5
    print("\nAverage score per quarter (1-9):\n", scores.groupby(quarter).agg(["mean", "std"]).round(2).to_string())
    print("\nLowest and highest scores given:\n", scores.agg(["min", "max"]).round(2).to_string())
    (ROOT / "models/piano_check.json").write_text(json.dumps(result, indent=1))
