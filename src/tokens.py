"""Week 3: turn piano notes into tokens (whole numbers) that the generator can learn from, and back.

Every note becomes 4 tokens, always in this order:
    wait      time since the previous note started, in steps of 20 ms (0 = together, like a chord)
    pitch     which of the 88 keys; one extra value means "the sustain pedal goes down"
    velocity  how hard the key is pressed, in 32 levels
    duration  how long it is held, in 40 lengths from 0.04 to 8 s

Run from the project root:
    python src/tokens.py --check                               # EMOPIA -> tokens -> notes, and measure what is lost
    python src/tokens.py --folder <midis> --out <tokens.npz>   # convert a folder of MIDI files
"""
import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pretty_midi

STEP = 0.02                                     # seconds
WAITS, KEYS, VELOCITIES = 101, 88, 32           # waits: 0 to 2 s. A longer silence is cut to 2 s.
DURATIONS = np.geomspace(0.04, 8.0, 40)
LOWEST_KEY, PEDAL = 21, KEYS                    # MIDI number of the lowest piano key; the pedal's place after the keys

SIZES = (WAITS, KEYS + 1, VELOCITIES, len(DURATIONS))
FIRST = np.concatenate([[1], 1 + np.cumsum(SIZES)])         # where each kind of token begins; token 0 = start of a clip
START, VOCABULARY = 0, int(FIRST[-1])
FIRST = FIRST[:4]


def events_of(midi):
    """PrettyMIDI -> rows of (start, key, velocity, duration), sorted by start. The pedal is a row too."""
    rows = []
    for instrument in midi.instruments:
        if instrument.is_drum:
            continue
        rows += [(n.start, n.pitch - LOWEST_KEY, n.velocity, n.end - n.start) for n in instrument.notes
                 if 0 <= n.pitch - LOWEST_KEY < KEYS]
        down = None
        for c in sorted((c for c in instrument.control_changes if c.number == 64), key=lambda c: c.time):
            if c.value >= 64 and down is None:
                down = c.time
            elif c.value < 64 and down is not None:
                rows.append((down, PEDAL, 0, c.time - down))
                down = None
        if down is not None:
            rows.append((down, PEDAL, 0, max(STEP, midi.get_end_time() - down)))
    return rows


def encode(midi):
    """PrettyMIDI -> array of shape (notes, 4): wait, pitch, velocity, duration, each counted from 0."""
    # Round the start first. The waits are then exact differences, so rounding errors cannot add up over a song.
    rows = sorted((round(start / STEP), key, velocity, length) for start, key, velocity, length in events_of(midi))
    if not rows:
        return np.zeros((0, 4), dtype=np.uint8)
    start, key, velocity, length = np.array(rows, dtype=float).T
    wait = np.minimum(np.diff(start, prepend=start[0]), WAITS - 1)
    duration = np.abs(np.log(np.maximum(length, 0.001))[:, None] - np.log(DURATIONS)[None]).argmin(axis=1)
    return np.stack([wait, key, velocity // 4, duration], axis=1).astype(np.uint8)


def decode(events, seconds=None):
    """The way back. `seconds` cuts the clip to that length."""
    midi = pretty_midi.PrettyMIDI()
    piano = pretty_midi.Instrument(program=0)
    midi.instruments.append(piano)
    pedal, playing = [], {}
    events = np.asarray(events, dtype=int)
    for start, (_, key, velocity, duration) in zip(np.cumsum(events[:, 0]) * STEP, events):
        end = start + DURATIONS[duration]
        if seconds is not None:
            if start >= seconds:
                break
            end = min(end, seconds)
        if key == PEDAL:
            pedal.append([start, end])
            continue
        before = playing.get(key)
        if before is not None and before.end > start:       # one key cannot be held twice at once
            if before.start == start:
                continue
            before.end = start
        note = pretty_midi.Note(velocity=int(velocity * 4 + 2), pitch=int(key + LOWEST_KEY), start=start, end=end)
        playing[key] = note
        piano.notes.append(note)
    for i, (start, end) in enumerate(pedal):
        if i + 1 < len(pedal):
            end = min(end, pedal[i + 1][0] - 0.01)          # let go before pressing again
        if end > start:
            piano.control_changes += [pretty_midi.ControlChange(64, 127, start), pretty_midi.ControlChange(64, 0, end)]
    return midi


def flatten(events):
    """(notes, 4) counted from 0 -> one row of tokens, where each kind has its own range of numbers."""
    return (np.asarray(events, dtype=np.int64) + FIRST).reshape(-1)


def unflatten(tokens):
    return np.asarray(tokens, dtype=np.int64).reshape(-1, 4) - FIRST


def transpose(events, steps):
    """Move the keys up or down. Notes that would leave the piano keep their old octave-neighbour instead."""
    out = np.array(events, dtype=np.int64)
    note = out[:, 1] != PEDAL
    key = out[note, 1] + steps
    out[note, 1] = np.where(key < 0, key + 12, np.where(key >= KEYS, key - 12, key))
    return out


# How much each of the 12 notes belongs to a major or a minor key (Krumhansl-Kessler, as in note_features.py).
PROFILES = np.array([[6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88],
                     [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]])


def find_key(events):
    """Guess the key from which notes sound longest. Returns (home note 0-11 with 0 = C, True if major)."""
    note = events[:, 1] != PEDAL
    weight = np.bincount((events[note, 1].astype(int) + LOWEST_KEY) % 12, weights=DURATIONS[events[note, 3]], minlength=12)
    fit = [np.corrcoef(weight, np.roll(p, k))[0, 1] for p in PROFILES for k in range(12)]
    best = int(np.argmax(fit))
    return best % 12, best < 12


def encode_file(path):
    try:
        return encode(pretty_midi.PrettyMIDI(str(path)))
    except (OSError, ValueError, KeyError, IndexError, EOFError) as error:
        print(f"skipped {Path(path).name}: {error}", flush=True)
        return np.zeros((0, 4), dtype=np.uint8)


def save(paths, out, workers=4, **extra):
    """Convert files and save them end to end in one array, with the row where each piece begins."""
    with Pool(workers) as pool:
        pieces = pool.map(encode_file, paths, chunksize=8)
    if any(len(p) == 0 for p in pieces):
        raise SystemExit(f"{sum(len(p) == 0 for p in pieces)} files gave no notes")
    np.savez_compressed(out, events=np.concatenate(pieces), begin=np.cumsum([0] + [len(p) for p in pieces]),
                        name=np.array([Path(p).stem for p in paths]), **extra)
    print(f"{len(pieces)} pieces, {sum(map(len, pieces)):,} notes and pedal presses -> {out}")
    return pieces


def loss_of(path):
    """What one clip loses on the way to tokens and back."""
    midi = pretty_midi.PrettyMIDI(str(path))
    events = encode(midi)
    assert np.array_equal(unflatten(flatten(events)), events)
    old = np.array(sorted((round(s / STEP), k, v, d, s) for s, k, v, d in events_of(midi)))
    gaps = np.diff(old[:, 0])
    start = np.cumsum(events[:, 0].astype(int)) * STEP + old[0, 0] * STEP
    long_gap = (gaps >= WAITS).sum()
    timing = np.abs(start - old[:, 4]).max() if not long_gap else np.nan
    notes = old[:, 1] != PEDAL
    back = decode(events).instruments[0].notes
    return [timing, np.abs(events[notes, 2] * 4 + 2 - old[notes, 2]).max(),
            np.median(np.abs(DURATIONS[events[notes, 3]] / np.maximum(old[notes, 3], 0.04) - 1)),
            1 - len(back) / notes.sum(), long_gap, len(events)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--folder")
    parser.add_argument("--out")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.check:
        root = Path(__file__).resolve().parent.parent
        paths = sorted((root / "data/emopia/EMOPIA_2.2/midis").glob("*.mid"))
        with Pool(args.workers) as pool:
            r = np.array(pool.map(loss_of, paths, chunksize=16))
        print(f"{len(r)} clips, {VOCABULARY} different tokens")
        print(f"start times:     off by at most {np.nanmax(r[:, 0]) * 1000:.0f} ms")
        print(f"loudness:        off by at most {r[:, 1].max():.0f} of 127")
        print(f"note lengths:    typically off by {np.median(r[:, 2]):.1%}")
        print(f"notes lost:      {r[:, 3].mean():.2%} on average, {r[:, 3].max():.1%} in the worst clip")
        print(f"silences over 2 s that were shortened: {int(r[:, 4].sum())} in {(r[:, 4] > 0).sum()} clips")
        print(f"tokens per clip: {np.median(r[:, 5]) * 4:.0f} typical, {r[:, 5].max() * 4:.0f} largest")
    if args.folder:
        # Names starting with "._" are leftovers from a Mac, not music.
        files = sorted(p for p in Path(args.folder).rglob("*.mid*") if not p.name.startswith("._"))
        save(files, args.out, args.workers)
