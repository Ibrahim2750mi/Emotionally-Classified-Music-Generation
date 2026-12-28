"""DEAM window manifest and the window layout used to score whole recordings."""
import csv
import json

import numpy as np

from src.paths import DEAM_WINDOWS, PREPROCESSING_SUMMARY


def manifest(path=None, summary=None):
    """All window rows of the frozen Module 1 manifest and the preprocessing configuration."""
    with open(path or DEAM_WINDOWS, encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    partitions = {}
    for r in rows:
        if r["split"] not in {"train", "validation", "test"}:
            raise ValueError("Unknown partition")
        prior = partitions.setdefault(r["song"], r["split"])
        if prior != r["split"]:
            raise ValueError(f"Song crosses partitions: {r['song']}")
    return rows, json.loads(open(summary or PREPROCESSING_SUMMARY).read())["config"]


def clip_layout(length, width):
    """Full-window offsets covering a recording, and the duration each window represents."""
    if length <= width:
        return [0], np.array([length])
    starts = list(range(0, length - width + 1, width))
    if starts[-1] + width < length:
        starts.append(length - width)
    centres = np.asarray(starts) + width / 2
    borders = np.r_[0, (centres[:-1] + centres[1:]) / 2, length]
    return starts, np.diff(borders)
