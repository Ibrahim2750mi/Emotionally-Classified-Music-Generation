"""Training-only symbolic augmentation (disabled for reference experiments).

Transformations act on a symusic Score before tokenisation. ``augment`` refuses
any split other than ``train`` so validation and test clips can never be
augmented. Emotion preservation is NOT assumed: transposition shifts pitch
height and tempo scaling changes note density, both of which correlate with
perceived arousal/valence, so augmentation is an ablation, not a default.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

PIANO_LOW, PIANO_HIGH = 21, 108


@dataclass(frozen=True)
class AugmentConfig:
    enabled: bool = False
    transpositions: tuple = (-2, -1, 1, 2)     # conservative semitone shifts
    tempo_factors: tuple = (0.95, 1.05)        # time-stretch factors (onset/duration scaling)
    velocity_offsets: tuple = ()               # e.g. (-4, 4); off by default
    seed: int = 42


class AugmentationLeakError(PermissionError):
    pass


def transpose(score, semitones):
    """Shift all pitches; returns None if any note would leave the piano range."""
    s = score.copy()
    for track in s.tracks:
        pitches = np.array([n.pitch for n in track.notes])
        if len(pitches) and (pitches.min() + semitones < PIANO_LOW or pitches.max() + semitones > PIANO_HIGH):
            return None
        for n in track.notes:
            n.pitch = n.pitch + semitones
    return s


def stretch(score, factor):
    """Scale note/pedal times and durations (tempo scaling with the tempo map kept)."""
    s = score.copy()
    for track in s.tracks:
        for n in track.notes:
            n.time = int(round(n.time * factor))
            n.duration = max(1, int(round(n.duration * factor)))
        for p in track.pedals:
            p.time = int(round(p.time * factor))
            p.duration = max(1, int(round(p.duration * factor)))
    return s


def shift_velocity(score, offset):
    s = score.copy()
    for track in s.tracks:
        for n in track.notes:
            n.velocity = int(np.clip(n.velocity + offset, 1, 127))
    return s


def variants(score, cfg: AugmentConfig):
    """Deterministic list of (name, score) augmentations of one clip."""
    out = []
    for k in cfg.transpositions:
        t = transpose(score, k)
        if t is not None:
            out.append((f"transpose{k:+d}", t))
    for f in cfg.tempo_factors:
        out.append((f"stretch{f:g}", stretch(score, f)))
    for v in cfg.velocity_offsets:
        out.append((f"velocity{v:+d}", shift_velocity(score, v)))
    return out


def augment(score, split, cfg: AugmentConfig):
    if not cfg.enabled:
        return []
    if split != "train":
        raise AugmentationLeakError(f"Augmentation requested for '{split}' data; only training clips may be augmented")
    return variants(score, cfg)
