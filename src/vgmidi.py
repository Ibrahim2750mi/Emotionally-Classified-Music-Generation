"""Week 3: read VGMIDI, 204 piano pieces that about 30 people each rated for valence and arousal while listening."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from spectrogram_pipeline import ROOT

VGMIDI = ROOT / "data/vgmidi"


def load_ratings():
    """One row per piece: MIDI path, number of raters, average valence and arousal (-1 to +1), and the game."""
    on_disk = {p.name: p for p in (VGMIDI / "labelled/midi").glob("*.mid")}
    rows = []
    for number in (1, 2):
        raw = json.loads((VGMIDI / f"labelled/annotations/vgmidi_raw_{number}.json").read_text(encoding="utf8"))
        ratings = {}
        for key, a in raw["annotations"].items():
            ratings.setdefault(key.rsplit("_", 1)[0], []).append(
                (np.mean(np.asarray(a["valence"], float)), np.mean(np.asarray(a["arousal"], float))))
        for piece, info in raw["pieces"].items():
            r, name = np.array(ratings.get(piece, [])), Path(info["midi"]).name
            if len(r) and name in on_disk:
                rows.append({"path": on_disk[name], "name": info["name"], "release": number, "raters": len(r),
                             "valence": r[:, 0].mean(), "arousal": r[:, 1].mean()})
            else:
                print("no match:", number, piece, name, len(r))
    return pd.DataFrame(rows)
