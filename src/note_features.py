"""Week 3: describe a piano clip by simple facts about its notes, without any sound."""
import numpy as np

# How much each of the 12 notes belongs to a major or a minor key (Krumhansl-Kessler key profiles).
MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
NAMES = (["notes per second", "key strength mean", "key strength spread", "pitch mean", "pitch spread", "lowest pitches",
          "highest pitches", "note length", "notes at once", "gap between starts", "gap spread", "major minus minor",
          "best major fit", "best minor fit"] + [f"relative note {i}" for i in range(12)] + [f"interval {i}" for i in range(1, 12)])


def note_features(notes, seconds):
    """notes: list of (start, end, pitch, velocity). Returns one number per name in NAMES."""
    if len(notes) < 4:
        return np.zeros(len(NAMES))
    start, end, pitch, velocity = np.array(sorted(notes), dtype=float).T
    length = end - start
    weight = np.bincount(pitch.astype(int) % 12, weights=length, minlength=12)
    weight = weight / weight.sum()
    fit = lambda profile: np.array([np.corrcoef(weight, np.roll(profile, k))[0, 1] for k in range(12)])
    major, minor = fit(MAJOR), fit(MINOR)
    # Rotate so the key note is first. The same tune in another key then gives the same numbers.
    tonic = major.argmax() if major.max() > minor.max() else minor.argmax()
    # Which notes sound together: the distance between notes that overlap in time.
    pairs = np.zeros(12)
    for i in range(len(start)):
        j = i + 1
        while j < len(start) and start[j] < end[i] and j < i + 12:
            pairs[int(abs(pitch[j] - pitch[i])) % 12] += 1
            j += 1
    pairs = pairs[1:] / max(1, pairs[1:].sum())
    onsets = np.unique(np.round(start, 2))
    gaps = np.diff(onsets) if len(onsets) > 1 else np.zeros(1)
    return np.concatenate([[len(start) / seconds, velocity.mean(), velocity.std(), pitch.mean(), pitch.std(),
                            np.percentile(pitch, 10), np.percentile(pitch, 90), np.log(length.mean() + 0.01),
                            length.sum() / seconds, np.log(gaps.mean() + 0.01), np.log(gaps.std() + 0.01),
                            major.max() - minor.max(), major.max(), minor.max()], np.roll(weight, -tonic), pairs])


def midi_features(midi):
    notes = [(n.start, n.end, n.pitch, n.velocity) for i in midi.instruments for n in i.notes]
    return note_features(notes, max(1.0, midi.get_end_time()))
