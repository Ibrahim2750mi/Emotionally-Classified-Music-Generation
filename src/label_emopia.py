"""Week 3: give every EMOPIA clip a valence and an arousal number, and save it as tokens for the generator.

Run from the project root, after score_piano.py:
    python src/label_emopia.py          # writes data/processed/emopia_tokens.npz

A person decided high or low. That is always kept: high means 5 to 9, low means 1 to 5.
Where a clip sits inside its half comes from the piano scorer, so those exact values are estimates.
The scorer never trained on the song it is placing (5-fold cross-validation, averaged over several splits).
"""
import numpy as np
from scipy.stats import rankdata
from sklearn.model_selection import GroupKFold

from piano_scorer import HIGH, MIDIS, average_mert, load, parts
from spectrogram_pipeline import PROCESSED
from tokens import save

REPEATS = 3
VALIDATION = 0.1        # share of songs kept away from training


def chances():
    """Chance of "high" for each clip and target, always from models that never saw that song."""
    notes, mert, quarter, song = load()
    total = np.zeros((len(song), 2))
    for repeat in range(REPEATS):
        for train, held_out in GroupKFold(5, shuffle=True, random_state=repeat).split(notes, groups=song):
            for t, quarters in enumerate(HIGH.values()):
                y = np.isin(quarter[train], quarters)
                votes = [m.fit((notes, mert)[view][train], y).predict_proba((notes, mert)[view][held_out])[:, 1]
                         for view, m in parts(repeat).values()]
                total[held_out, t] += np.mean(votes, axis=0) / REPEATS
    return total, quarter, song


def place(chance, high):
    """Spread the clips evenly over their half of the 1-9 scale, in the scorer's order."""
    value = np.zeros(len(chance))
    for half, lowest in [(high, 5), (~high, 1)]:
        value[half] = lowest + 4 * (rankdata(chance[half]) - 0.5) / half.sum()
    return value


def main():
    chance, quarter, song = chances()
    names, _ = average_mert(np.load(PROCESSED / "piano_scores.npz"))        # the same order as load()
    values = np.stack([place(chance[:, t], np.isin(quarter, q)) for t, q in enumerate(HIGH.values())], axis=1)
    # Choose validation songs within each quarter, so that all four are present.
    rng, validation = np.random.default_rng(42), np.zeros(len(song), dtype=bool)
    for q in range(1, 5):
        songs = np.unique(song[quarter == q])
        validation |= np.isin(song, rng.choice(songs, round(len(songs) * VALIDATION), replace=False))
    assert not set(song[validation]) & set(song[~validation])
    assert all(((values[:, t] > 5) == np.isin(quarter, q)).all() for t, q in enumerate(HIGH.values()))
    save([MIDIS / f"{n}.mid" for n in names], PROCESSED / "emopia_tokens.npz",
         values=values.astype(np.float32), quarter=quarter, song=song, validation=validation)
    print(f"{(~validation).sum()} clips to train, {validation.sum()} to validate ({len(set(song[validation]))} songs)")
    print("scorer agrees with the person:", *(f"{t} {((chance[:, i] > 0.5) == np.isin(quarter, q)).mean():.0%}"
                                              for i, (t, q) in enumerate(HIGH.items())))
    print(f"link between valence and arousal: {np.corrcoef(values.T)[0, 1]:.2f}")


if __name__ == "__main__":
    main()
