#!/usr/bin/env python3
"""
48_evaluate_v3_generations.py

Descriptive evaluation of V3-generated MIDI clips across two random seeds.
This script does not use the DEAM classifier as a ground-truth evaluator:
the DEAM model was trained on real audio and may be affected by the
SoundFont-rendering/domain gap.

Expected files in generated_midi/on_demand_v3:
  happy_seed42.mid, angry_seed42.mid, sad_seed42.mid, relaxed_seed42.mid
  seed123_happy.mid, seed123_angry.mid, seed123_sad.mid, seed123_relaxed.mid

Run from the MusicGeneration project root:
  python 48_evaluate_v3_generations.py
"""

from pathlib import Path
import csv
import math
import statistics
import sys

try:
    import pretty_midi
except ImportError:
    raise SystemExit(
        "pretty_midi is not installed in this environment. "
        "Activate the project venv and run: pip install pretty_midi"
    )

MIDI_DIR = Path("generated_midi/on_demand_v3")
OUTPUT_CSV = MIDI_DIR / "v3_generation_evaluation.csv"

MOODS = ("happy", "angry", "sad", "relaxed")
SEEDS = (42, 123)

# Match the four training anchors.
MOOD_GROUPS = {
    "higher_arousal": ("happy", "angry"),
    "lower_arousal": ("sad", "relaxed"),
    "positive_valence": ("happy", "relaxed"),
    "negative_valence": ("angry", "sad"),
}


def entropy_bits(values):
    if not values:
        return 0.0
    counts = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    total = len(values)
    return -sum(
        (count / total) * math.log2(count / total)
        for count in counts.values()
    )


def average_polyphony(notes, clip_seconds=10.0):
    """Average number of simultaneously sounding notes over the clip."""
    changes = []
    for note in notes:
        start = max(0.0, min(float(note.start), clip_seconds))
        end = max(0.0, min(float(note.end), clip_seconds))
        if end > start:
            changes.append((start, 1))
            changes.append((end, -1))

    if not changes:
        return 0.0

    # Process note-offs before note-ons at identical timestamps.
    changes.sort(key=lambda item: (item[0], item[1]))
    active = 0
    previous_time = 0.0
    area = 0.0

    for time, delta in changes:
        area += active * max(0.0, time - previous_time)
        active += delta
        previous_time = time

    if previous_time < clip_seconds:
        area += active * (clip_seconds - previous_time)

    return area / clip_seconds


def load_notes(path):
    midi = pretty_midi.PrettyMIDI(str(path))
    notes = [
        note
        for instrument in midi.instruments
        if not instrument.is_drum
        for note in instrument.notes
    ]
    return midi, notes


def evaluate_file(mood, seed, path):
    midi, notes = load_notes(path)
    if not notes:
        return {
            "mood": mood,
            "seed": seed,
            "file": str(path),
            "status": "NO NOTES",
        }

    notes = sorted(notes, key=lambda n: (n.start, n.pitch, n.end))
    pitches = [int(n.pitch) for n in notes]
    velocities = [int(n.velocity) for n in notes]
    durations = [max(0.0, float(n.end - n.start)) for n in notes]
    pitch_classes = [pitch % 12 for pitch in pitches]

    # Intervals between successive note onsets. With polyphonic music this is
    # descriptive only; it is not a complete measure of melodic contour.
    onset_order = sorted(notes, key=lambda n: (n.start, n.pitch))
    onset_pitches = [int(n.pitch) for n in onset_order]
    intervals = [
        abs(b - a) for a, b in zip(onset_pitches, onset_pitches[1:])
    ]

    last_end = max(float(n.end) for n in notes)
    active_duration = sum(durations)

    return {
        "mood": mood,
        "seed": seed,
        "file": str(path),
        "status": "OK",
        "note_count": len(notes),
        "notes_per_second": len(notes) / 10.0,
        "unique_pitches": len(set(pitches)),
        "pitch_min": min(pitches),
        "pitch_max": max(pitches),
        "pitch_range": max(pitches) - min(pitches),
        "mean_velocity": statistics.mean(velocities),
        "mean_note_duration_s": statistics.mean(durations),
        "median_note_duration_s": statistics.median(durations),
        "mean_onset_pitch_interval": (
            statistics.mean(intervals) if intervals else 0.0
        ),
        "pitch_class_entropy_bits": entropy_bits(pitch_classes),
        "average_polyphony": average_polyphony(notes),
        "last_note_end_s": last_end,
        "total_note_seconds": active_duration,
        "tempo_bpm": (
            float(midi.get_tempo_changes()[1][0])
            if len(midi.get_tempo_changes()[1]) else 120.0
        ),
    }


def fmt(value, digits=2):
    if value is None or value == "":
        return "-"
    if isinstance(value, (int, float)):
        return f"{value:.{digits}f}"
    return str(value)


def main():
    rows = []
    missing = []

    for seed in SEEDS:
        for mood in MOODS:
            if seed == 42:
                filename = f"{mood}_seed42.mid"
            else:
                filename = f"seed123_{mood}.mid"
            path = MIDI_DIR / filename

            if not path.exists():
                missing.append(path)
                continue

            rows.append(evaluate_file(mood, seed, path))

    if not rows:
        raise SystemExit(
            f"No expected MIDI files found in {MIDI_DIR.resolve()}. "
            "Run the V3 generation commands first."
        )

    print("\n" + "=" * 100)
    print("V3 GENERATION EVALUATION — DESCRIPTIVE MIDI STATISTICS")
    print("=" * 100)
    print(
        f"{'Mood':<10} {'Seed':>5} {'Notes':>7} {'Unique':>7} "
        f"{'Vel.':>7} {'Dur(s)':>8} {'PitchR':>7} "
        f"{'Poly':>7} {'PC Ent.':>8} {'End(s)':>8}"
    )
    print("-" * 100)

    for row in rows:
        if row["status"] != "OK":
            print(f"{row['mood']:<10} {row['seed']:>5}  {row['status']}")
            continue
        print(
            f"{row['mood']:<10} {row['seed']:>5} "
            f"{row['note_count']:>7d} "
            f"{row['unique_pitches']:>7d} "
            f"{row['mean_velocity']:>7.1f} "
            f"{row['mean_note_duration_s']:>8.3f} "
            f"{row['pitch_range']:>7d} "
            f"{row['average_polyphony']:>7.2f} "
            f"{row['pitch_class_entropy_bits']:>8.3f} "
            f"{row['last_note_end_s']:>8.2f}"
        )

    # Aggregate across available seeds, grouped by mood.
    print("\nMOOD AVERAGES ACROSS AVAILABLE SEEDS")
    print("-" * 100)
    metric_names = (
        "note_count",
        "unique_pitches",
        "mean_velocity",
        "mean_note_duration_s",
        "pitch_range",
        "average_polyphony",
        "pitch_class_entropy_bits",
    )
    for mood in MOODS:
        mood_rows = [
            row for row in rows
            if row["mood"] == mood and row["status"] == "OK"
        ]
        if not mood_rows:
            continue
        parts = []
        for metric in metric_names:
            values = [float(row[metric]) for row in mood_rows]
            parts.append(f"{metric}={statistics.mean(values):.2f}")
        print(f"{mood:<10}: " + " | ".join(parts))

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row.keys()})
    with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nCSV saved: {OUTPUT_CSV}")
    if missing:
        print("\nSome expected files were not found:")
        for path in missing:
            print(f"  - {path}")
        print(
            "\nThe evaluation used the files that were available. "
            "No missing sample was treated as a zero-valued result."
        )

    print(
        "\nInterpretation note: these are descriptive MIDI statistics, "
        "not objective emotion scores. Listening tests remain necessary, "
        "especially for valence and musical coherence."
    )


if __name__ == "__main__":
    main()
