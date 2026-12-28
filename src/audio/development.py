"""Verified access to the DEAM development partition and its saved outer folds.

``v22.development`` already checks the fold fingerprint, the audit flags, the
manifest join, fold drift and key-aligned finite features. It is reused as the
single entry point so every Module 2.3 experiment sees exactly the same rows,
order, folds and 709-D features as Module 2.2. Historical test rows are never
parsed: ``partition_rows`` reads only their song identifier and split field.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from src.audio.labels import quadrants
from src.common import LABELS, array_digest

BLOCKS = {"acoustic": slice(0, 200), "musical": slice(200, 309), "musicnn": slice(309, 709)}
N_DEV, N_SONGS, N_FEATURES = 5805, 1622, 709


@dataclass(frozen=True)
class Development:
    frame: pd.DataFrame
    x: np.ndarray
    fingerprint: str          # Module 2.2 fingerprint (code + versions + folds + labels + features)

    @property
    def y(self):
        return quadrants(self.frame[["valence", "arousal"]].to_numpy())

    @property
    def va(self):
        return self.frame[["valence", "arousal"]].to_numpy(dtype=float)

    @property
    def songs(self):
        return self.frame.song.to_numpy()

    @property
    def folds(self):
        return self.frame.fold.to_numpy()

    def outer(self, fold):
        return np.where(self.folds != fold)[0], np.where(self.folds == fold)[0]

    def data_digest(self):
        """Fingerprint of inputs, targets and folds only, independent of code edits."""
        return array_digest(self.x, self.va, self.folds.astype(np.int64),
                            np.asarray(self.frame.feature.to_numpy(), dtype=str))


@lru_cache(maxsize=1)
def load_development() -> Development:
    from src.audio.classifier_selection import development
    frame, x, fingerprint = development()
    frame = frame.reset_index(drop=True)
    if len(frame) != N_DEV or frame.song.nunique() != N_SONGS or x.shape != (N_DEV, N_FEATURES):
        raise ValueError("Development partition differs from the agreed protocol")
    if set(frame.split) - {"train", "validation"}:
        raise ValueError("Historical test rows reached the development frame")
    frame["truth"] = quadrants(frame[["valence", "arousal"]].to_numpy())
    if not (np.array(LABELS)[frame.truth] == frame.label).all():
        raise ValueError("Stored labels disagree with the zero-boundary quadrant convention")
    frame["windows_in_song"] = frame.groupby("song").song.transform("size")
    return Development(frame, x.astype(np.float64), fingerprint)
