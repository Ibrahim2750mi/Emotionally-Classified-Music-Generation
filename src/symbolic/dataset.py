"""EMOPIA archive access, integrity scan and descriptive audit.

Raw data is read directly from ``data/raw/EMOPIA_2.2.zip`` and never modified.
``Clip`` keeps musical content (MIDI bytes) separate from identity/label
metadata so no label-bearing string can reach a classifier input.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import zipfile
from dataclasses import dataclass
from pathlib import PurePosixPath

import numpy as np
import pandas as pd

from src.common import Progress
from src.paths import EMOPIA_ARCHIVE as ARCHIVE, MIDI as DATA, TRAINING  # noqa: F401  (ARCHIVE, DATA re-exported)

OUT = TRAINING / "midi"          # regenerable training outputs (handcrafted fits, BiGRU runs, logs)
QUADRANT_INDEX = {"Q1": 0, "Q2": 1, "Q3": 2, "Q4": 3}
LABELS = ["happy", "angry", "sad", "calm"]       # Q1..Q4, identical to the audio convention
NAME = re.compile(r"(Q[1-4])_([A-Za-z0-9_-]{11})_(\d+)")
PIANO_RANGE = (21, 108)


@dataclass(frozen=True)
class Clip:
    clip_id: str          # e.g. Q1_0vLPYiPN7qY_0 -- label-bearing, metadata only
    song: str             # YouTube identifier (recording-level group)
    segment: int
    quadrant: str
    member: str           # archive path

    @property
    def label(self):
        return QUADRANT_INDEX[self.quadrant]


def list_clips():
    with zipfile.ZipFile(ARCHIVE) as z:
        labels = {r["ID"]: "Q" + r["4Q"] for r in csv.DictReader(io.StringIO(z.read("EMOPIA_2.2/label.csv").decode("utf-8-sig")))}
        clips = []
        for name in sorted(z.namelist()):
            path = PurePosixPath(name)
            if path.parent.as_posix() != "EMOPIA_2.2/midis" or path.suffix.lower() != ".mid":
                continue
            m = NAME.fullmatch(path.stem)
            if not m:
                raise ValueError(f"Unexpected EMOPIA clip name {path.stem}")
            q, song, seg = m.groups()
            if labels.get(path.stem) != q:
                raise ValueError(f"label.csv disagrees with file name for {path.stem}")
            clips.append(Clip(path.stem, song, int(seg), q, name))
    return clips, labels


def read_bytes(clips):
    with zipfile.ZipFile(ARCHIVE) as z:
        return {c.clip_id: z.read(c.member) for c in clips}


def notes_and_pedal(data: bytes):
    """Pitched notes (start, end, pitch, velocity) in seconds and sustain-pedal intervals."""
    import pretty_midi
    midi = pretty_midi.PrettyMIDI(io.BytesIO(data))
    notes, pedal_events, drums, programs, empty = [], [], 0, set(), 0
    for inst in midi.instruments:
        programs.add(int(inst.program))
        if inst.is_drum:
            drums += len(inst.notes)
            continue
        if not inst.notes:
            empty += 1
        notes += [(n.start, n.end, n.pitch, n.velocity) for n in inst.notes]
        pedal_events += [(c.time, c.value) for c in inst.control_changes if c.number == 64]
    notes = np.array(sorted(notes), dtype=float).reshape(-1, 4)
    pedal = pedal_intervals(sorted(pedal_events), midi.get_end_time())
    tempo_times, tempi = midi.get_tempo_changes()
    meta = dict(instruments=len(midi.instruments), programs=sorted(programs), drum_notes=drums, empty_tracks=empty,
                tempi=[float(t) for t in tempi], time_signatures=[(s.numerator, s.denominator) for s in midi.time_signature_changes],
                resolution=int(midi.resolution), pedal_cc_events=len(pedal_events), end_time=float(midi.get_end_time()))
    return notes, pedal, meta


def pedal_intervals(events, end):
    out, down = [], None
    for t, v in events:
        if v >= 64 and down is None:
            down = t
        elif v < 64 and down is not None:
            out.append((down, t))
            down = None
    if down is not None:
        out.append((down, end))
    return np.array(out, dtype=float).reshape(-1, 2)


def normalised_hash(notes):
    """Content hash ignoring velocity, absolute offset and sub-10 ms timing jitter."""
    if len(notes) == 0:
        return "empty"
    t0 = notes[:, 0].min()
    q = np.column_stack([np.round((notes[:, 0] - t0) * 100), notes[:, 2], np.round((notes[:, 1] - notes[:, 0]) * 20)])
    q = q[np.lexsort((q[:, 1], q[:, 0]))].astype(np.int64)
    return hashlib.sha256(q.tobytes()).hexdigest()


def melody_shingles(notes, n=5):
    """Transposition-invariant top-voice interval n-grams for cover/duplicate detection."""
    if len(notes) < n + 1:
        return set()
    onsets = np.round(notes[:, 0] / 0.05).astype(int)       # 50 ms onset clusters
    top = {}
    for o, p in zip(onsets, notes[:, 2]):
        top[o] = max(top.get(o, 0), int(p))
    melody = np.array([top[k] for k in sorted(top)])
    intervals = np.clip(np.diff(melody), -12, 12)
    return {tuple(intervals[i:i + n]) for i in range(len(intervals) - n + 1)}


def integrity_scan(log):
    """Parse every clip (all partitions) for validity and duplicate fingerprints only."""
    clips, labels = list_clips()
    blobs = read_bytes(clips)
    rows, shingles = [], {}
    progress = Progress(len(clips), log, "MIDI integrity")
    for i, c in enumerate(clips):
        data = blobs[c.clip_id]
        rec = dict(clip_id=c.clip_id, song=c.song, segment=c.segment, quadrant=c.quadrant,
                   sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))
        try:
            notes, pedal, meta = notes_and_pedal(data)
            dur = notes[:, 1] - notes[:, 0] if len(notes) else np.array([])
            rec.update(valid=True, notes=len(notes), invalid_durations=int((dur <= 0).sum()),
                       out_of_piano_range=int(((notes[:, 2] < PIANO_RANGE[0]) | (notes[:, 2] > PIANO_RANGE[1])).sum()) if len(notes) else 0,
                       drum_notes=meta["drum_notes"], empty_tracks=meta["empty_tracks"], instruments=meta["instruments"],
                       non_piano_programs=int(any(p != 0 for p in meta["programs"])),
                       norm_hash=normalised_hash(notes))
            shingles[c.clip_id] = melody_shingles(notes)
        except Exception as error:
            rec.update(valid=False, error=f"{type(error).__name__}: {error}"[:200])
        rows.append(rec)
        if (i + 1) % 250 == 0:
            progress.step(250)
    progress.step(len(clips) % 250, "scan complete")
    table = pd.DataFrame(rows)
    missing_midi = sorted(set(labels) - set(table.clip_id))
    return table, shingles, missing_midi


def near_duplicates(table, shingles, threshold=0.5):
    """Pairs of clips from different songs whose melody shingle sets overlap strongly (Jaccard)."""
    from scipy import sparse
    ids = [c for c in table.clip_id if shingles.get(c)]
    vocab = {}
    rows, cols = [], []
    for i, c in enumerate(ids):
        for s in shingles[c]:
            rows.append(i)
            cols.append(vocab.setdefault(s, len(vocab)))
    X = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(ids), len(vocab)))
    inter = (X @ X.T).tocoo()
    sizes = np.asarray(X.sum(1)).ravel()
    song = dict(zip(table.clip_id, table.song))
    pairs = []
    for i, j, v in zip(inter.row, inter.col, inter.data):
        if i < j and song[ids[i]] != song[ids[j]]:
            jac = v / (sizes[i] + sizes[j] - v)
            if jac >= threshold:
                pairs.append(dict(clip_a=ids[i], clip_b=ids[j], song_a=song[ids[i]], song_b=song[ids[j]],
                                  jaccard=float(jac), shared=int(v)))
    return pd.DataFrame(pairs, columns=["clip_a", "clip_b", "song_a", "song_b", "jaccard", "shared"])


def youtube_titles():
    titles = {}
    with zipfile.ZipFile(ARCHIVE) as z:
        for n in z.namelist():
            if n.startswith("EMOPIA_2.2/metadata/") and n.endswith(".json"):
                meta = json.loads(z.read(n))
                titles[meta.get("id")] = dict(title=meta.get("title", ""), uploader=meta.get("uploader", ""))
    return titles


def descriptive_audit(clips, blobs):
    """Descriptive statistics for development clips (called after the test lock)."""
    rows = []
    for c in clips:
        notes, pedal, meta = notes_and_pedal(blobs[c.clip_id])
        if len(notes) == 0:
            continue
        end = notes[:, 1].max()
        grid = np.arange(0, end, 0.05)
        sounding = ((notes[:, 0][None] <= grid[:, None]) & (notes[:, 1][None] > grid[:, None])).sum(1)
        rows.append(dict(clip_id=c.clip_id, quadrant=c.quadrant, duration_s=end, first_onset_s=notes[:, 0].min(),
                         notes=len(notes), note_density=len(notes) / max(end, 1e-6),
                         pitch_min=notes[:, 2].min(), pitch_max=notes[:, 2].max(), velocity_mean=notes[:, 3].mean(),
                         velocity_std=notes[:, 3].std(), polyphony_mean=sounding.mean(), polyphony_max=sounding.max(),
                         tempo=meta["tempi"][0] if meta["tempi"] else np.nan, tempo_changes=len(meta["tempi"]),
                         time_signature="/".join(map(str, meta["time_signatures"][0])) if meta["time_signatures"] else "none",
                         pedal_events=meta["pedal_cc_events"], pedal_down_fraction=float((pedal[:, 1] - pedal[:, 0]).sum() / max(end, 1e-6)) if len(pedal) else 0.0,
                         resolution=meta["resolution"]))
    return pd.DataFrame(rows)
