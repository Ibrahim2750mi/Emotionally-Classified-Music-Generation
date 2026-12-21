"""Read EMOPIA identity, class and performed note events."""
import re
from pathlib import PurePosixPath

import pretty_midi


EMOTIONS = {"Q1": "happy", "Q2": "angry", "Q3": "sad", "Q4": "calm"}


def clip_identity(path):
    stem = PurePosixPath(path).stem
    match = re.fullmatch(r"(Q[1-4])_([A-Za-z0-9_-]{11})_(\d+)", stem)
    if not match:
        raise ValueError(f"Unexpected EMOPIA clip name: {stem}")
    quadrant, song, segment = match.groups()
    return quadrant, song, segment


def read_notes(stream):
    midi = pretty_midi.PrettyMIDI(stream)
    notes = [(float(note.start), float(note.end), int(note.pitch), int(note.velocity), int(instrument.program))
             for instrument in midi.instruments if not instrument.is_drum
             for note in instrument.notes if note.end > note.start]
    if not notes:
        raise ValueError("No pitched notes")
    return sorted(notes)
