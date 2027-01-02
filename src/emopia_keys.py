"""Week 3: read the hand-corrected key of every EMOPIA clip from EMOPIA+, and check how well it tells valence.

    python src/emopia_keys.py       # needs data/emopia_plus/EMOPIA+.zip from zenodo.org/records/13122742
"""
import json
import zipfile

import numpy as np

from spectrogram_pipeline import ROOT

ZIP = ROOT / "data/emopia_plus/EMOPIA+.zip"


def load_keys():
    """Clip name -> key. Capital = major ("C"), small = minor ("a")."""
    with zipfile.ZipFile(ZIP) as z:
        return json.loads(z.read("EMOPIA+/adjust_keyname.json"))


def main():
    keys = load_keys()
    names = np.array(sorted(keys))
    major = np.array([keys[n][0].isupper() for n in names])
    quarter = np.array([int(n[1]) for n in names])
    song = np.array([n[3:].rsplit("_", 1)[0] for n in names])
    positive = np.isin(quarter, (1, 4))
    print(f"{len(names)} clips, {major.mean():.0%} major")
    for q, label in [(1, "happy"), (2, "tense"), (3, "sad"), (4, "calm")]:
        print(f"  Q{q} {label:<6} {major[quarter == q].mean():.0%} major")
    right = major == positive
    rng, songs = np.random.default_rng(0), np.unique(song)
    index = [np.flatnonzero(song == s) for s in songs]          # resample whole songs: clips of one song are alike
    draws = [right[np.concatenate([index[i] for i in rng.integers(len(songs), size=len(songs))])].mean() for _ in range(500)]
    print(f"major = positive is right {right.mean():.1%} of the time (95% range {np.percentile(draws, 2.5):.1%} to {np.percentile(draws, 97.5):.1%})")


if __name__ == "__main__":
    main()
