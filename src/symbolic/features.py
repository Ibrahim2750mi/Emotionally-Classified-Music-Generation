"""Handcrafted symbolic descriptors computed from notes and pedal only.

Inputs are (start, end, pitch, velocity) note arrays and sustain intervals.
File names, clip identifiers and labels are never passed here. The MIDI tempo
is a constant nominal 120 BPM in EMOPIA, so tempo is estimated from onsets.
"""
from __future__ import annotations

import numpy as np

KS_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
KS_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
CONSONANT = {0, 3, 4, 5, 7, 8, 9}          # interval classes (semitones mod 12)
MAJOR_TRIAD, MINOR_TRIAD = {0, 4, 7}, {0, 3, 7}


def _tempo(onsets, velocities, lo=40, hi=200, fs=100):
    """Velocity-weighted onset-envelope autocorrelation tempo and its peak strength."""
    if len(onsets) < 8:
        return np.nan, 0.0
    n = int(np.ceil(onsets.max() * fs)) + 1
    env = np.zeros(n)
    np.add.at(env, np.round(onsets * fs).astype(int), velocities / 127.0)
    env = np.convolve(env, np.hanning(7), mode="same")
    env -= env.mean()
    ac = np.correlate(env, env, mode="full")[n - 1:]
    if ac[0] <= 0:
        return np.nan, 0.0
    ac /= ac[0]
    lags = np.arange(int(fs * 60 / hi), min(len(ac), int(fs * 60 / lo) + 1))
    if len(lags) == 0:
        return np.nan, 0.0
    best = lags[np.argmax(ac[lags])]
    return 60.0 * fs / best, float(ac[best])


def key_profile_scores(pch):
    pch = pch / max(pch.sum(), 1e-9)
    z = lambda v: (v - v.mean()) / (v.std() + 1e-9)
    major = np.array([np.corrcoef(z(np.roll(KS_MAJOR, k)), z(pch))[0, 1] for k in range(12)])
    minor = np.array([np.corrcoef(z(np.roll(KS_MINOR, k)), z(pch))[0, 1] for k in range(12)])
    return np.nan_to_num(major), np.nan_to_num(minor)


def extract(notes, pedal=None):
    """Return an ordered dict of named features for one clip."""
    notes = np.asarray(notes, float).reshape(-1, 4)
    pedal = np.zeros((0, 2)) if pedal is None else np.asarray(pedal, float).reshape(-1, 2)
    start, end, pitch, vel = notes.T
    dur = np.maximum(end - start, 1e-4)
    t0, t1 = start.min(), end.max()
    length = max(t1 - t0, 1e-3)
    f = {}
    onsets = np.unique(np.round(start, 2))
    ioi = np.diff(onsets)
    tempo, regularity = _tempo(start - t0, vel)
    seg_tempi = []
    for a in np.arange(t0, t1 - 4, 5.0):
        m = (start >= a) & (start < a + 5)
        if m.sum() >= 8:
            seg_tempi.append(_tempo(start[m] - a, vel[m])[0])
    seg_tempi = np.array([x for x in seg_tempi if np.isfinite(x)])
    f.update(tempo_est=tempo if np.isfinite(tempo) else 0.0, rhythm_regularity=regularity,
             tempo_variation=float(seg_tempi.std() / seg_tempi.mean()) if len(seg_tempi) >= 2 else 0.0,
             note_density=len(notes) / length, onset_density=len(onsets) / length,
             velocity_mean=vel.mean(), velocity_std=vel.std(), velocity_p10=np.percentile(vel, 10),
             velocity_p90=np.percentile(vel, 90),
             pitch_mean=pitch.mean(), pitch_std=pitch.std(), pitch_range=pitch.max() - pitch.min(),
             pitch_p10=np.percentile(pitch, 10), pitch_p90=np.percentile(pitch, 90),
             log_duration_mean=np.log(dur).mean(), log_duration_std=np.log(dur).std(),
             ioi_mean=ioi.mean() if len(ioi) else 0.0, ioi_std=ioi.std() if len(ioi) else 0.0,
             ioi_cv=ioi.std() / ioi.mean() if len(ioi) and ioi.mean() > 0 else 0.0)
    # Articulation: duration relative to the gap to the next onset of the same voice is ill-defined in
    # polyphony; use duration relative to the median IOI instead.
    f["articulation"] = float(np.median(dur) / max(np.median(ioi), 1e-3)) if len(ioi) else 0.0
    grid = np.arange(t0, t1, 0.05)
    sounding = ((start[None] <= grid[:, None]) & (end[None] > grid[:, None]))
    poly = sounding.sum(1)
    f.update(polyphony_mean=poly.mean(), polyphony_max=poly.max(), polyphony_std=poly.std(),
             rest_ratio=float((poly == 0).mean()))
    pedal_down = np.zeros(len(grid), bool)
    for a, b in pedal:
        pedal_down |= (grid >= a) & (grid < b)
    f.update(pedal_fraction=float(pedal_down.mean()), pedal_rate=len(pedal) / length,
             silence_with_pedal_ratio=float(((poly == 0) & ~pedal_down).mean()))
    # Pitch-class content (duration weighted), key and mode.
    pch = np.bincount(pitch.astype(int) % 12, weights=dur, minlength=12)
    major, minor = key_profile_scores(pch)
    tonic_major, tonic_minor = int(np.argmax(major)), int(np.argmax(minor))
    is_major = major.max() >= minor.max()
    tonic = tonic_major if is_major else tonic_minor
    rotated = np.roll(pch / max(pch.sum(), 1e-9), -tonic)
    f.update(key_major_corr=major.max(), key_minor_corr=minor.max(), mode_major_minus_minor=major.max() - minor.max(),
             key_clarity=max(major.max(), minor.max()) - np.sort(np.r_[major, minor])[-2])
    for k in range(12):
        f[f"pc_rel_{k}"] = rotated[k]
    # Top-voice melodic motion.
    order = np.argsort(start)
    clusters = np.round(start[order] / 0.05).astype(int)
    top = {}
    for c, p in zip(clusters, pitch[order]):
        top[c] = max(top.get(c, 0), p)
    melody = np.array([top[c] for c in sorted(top)])
    steps = np.diff(melody)
    f.update(melodic_abs_interval=np.abs(steps).mean() if len(steps) else 0.0,
             melodic_step_ratio=float((np.abs(steps) <= 2).mean()) if len(steps) else 0.0,
             melodic_up_ratio=float((steps > 0).mean()) if len(steps) else 0.0)
    # Harmony in 0.5 s frames: consonance of simultaneities and triad quality.
    cons, maj, mnr, frames = [], 0, 0, 0
    for a in np.arange(t0, t1, 0.5):
        m = (start < a + 0.5) & (end > a)
        pcs = sorted(set((pitch[m] % 12).astype(int)))
        if len(pcs) >= 2:
            frames += 1
            ints = [(b - a_) % 12 for i, a_ in enumerate(pcs) for b in pcs[i + 1:]]
            cons.append(np.mean([min(i, 12 - i) in {3, 4, 5} for i in ints]))
            s = set(pcs)
            maj += any(MAJOR_TRIAD <= {(x - r) % 12 for x in s} for r in pcs)
            mnr += any(MINOR_TRIAD <= {(x - r) % 12 for x in s} for r in pcs)
    f.update(consonance=float(np.mean(cons)) if cons else 0.0, major_triad_ratio=maj / max(frames, 1),
             minor_triad_ratio=mnr / max(frames, 1))
    f["duration_s"] = length
    return {k: float(v) for k, v in f.items()}


FEATURE_NOTE = ("Descriptors: onset-derived tempo/regularity/tempo variation, densities, velocity, pitch, durations, "
                "inter-onset intervals, articulation, polyphony, rest ratio, pedal usage, key/mode correlations, "
                "tonic-relative pitch-class profile, melodic motion, consonance and triad quality.")
