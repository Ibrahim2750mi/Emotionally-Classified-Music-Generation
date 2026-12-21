"""Prepare both datasets directly from the three official ZIP archives (Module 1).

  python -m src.preprocessing.prepare_dataset          # -> data/cache/prepared (mel.zip, notes.zip, manifests)

The output folder must not exist yet. The regenerated manifests are then compared byte-for-byte
with the authoritative copies in data/splits (deam_windows.csv, emopia_clips.csv, excluded_files.csv);
those copies are never overwritten.
"""
import argparse
import csv
import io
import json
import random
import tempfile
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

import numpy as np
import yaml
from threadpoolctl import threadpool_limits

from src.preprocessing.audio_processing import aligned_windows, load_audio, read_ratings
from src.preprocessing.feature_extraction import log_mel
from src.preprocessing.midi_processing import EMOTIONS, clip_identity, read_notes
from src.paths import CONFIGS, DEAM_WINDOWS, EMOPIA_CLIPS, PREPARED, RAW, SPLITS

AUTHORITATIVE = {"deam.csv": DEAM_WINDOWS, "emopia.csv": EMOPIA_CLIPS, "exclusions.csv": SPLITS / "excluded_files.csv"}


def assign_splits(song_ids, config):
    songs = sorted(set(song_ids))
    train = config["train_fraction"]
    valid = config["validation_fraction"]
    if len(songs) < 3 or not (0 < train and 0 < valid and train + valid < 1):
        raise ValueError("Need three songs and positive train, validation and test fractions")
    random.Random(config["split_seed"]).shuffle(songs)
    n_train = max(1, min(len(songs) - 2, round(len(songs) * train)))
    n_val = max(1, min(len(songs) - n_train - 1, round(len(songs) * valid)))
    splits = ["train"] * n_train + ["validation"] * n_val + ["test"] * (len(songs) - n_train - n_val)
    return dict(zip(songs, splits))


def prepare_audio(raw, out, config, exclusions):
    rows = []
    with zipfile.ZipFile(raw / "DEAM_Annotations.zip") as labels:
        valence = read_ratings(labels, "valence")
        arousal = read_ratings(labels, "arousal")
    with (zipfile.ZipFile(raw / "DEAM_audio.zip") as recordings,
          zipfile.ZipFile(out / "mel.zip", "w") as features):
        members = [s for s in sorted(recordings.namelist())
                   if PurePosixPath(s).suffix.lower() in {".mp3", ".wav"}
                   and PurePosixPath(s).stem.isdecimal() and "__MACOSX/" not in s]
        ids = set()
        for name in members:
            song = PurePosixPath(name).stem
            if song in ids:
                raise ValueError(f"Duplicate DEAM song ID {song}")
            ids.add(song)
            samples = load_audio(io.BytesIO(recordings.read(name)), config["sample_rate"])
            windows = aligned_windows(samples, config["sample_rate"], config["clip_seconds"],
                                      valence.get(song, {}), arousal.get(song, {}))
            count = 0
            for start, signal, v, a in windows:
                key = f"{song}_{start}.npy"
                with features.open(key, "w") as stream:
                    np.save(stream, log_mel(signal, config), allow_pickle=False)
                rows.append(dict(song=song, source=name, feature=key, start_ms=start,
                                 valence=round(v, 6), arousal=round(a, 6)))
                count += 1
            if count == 0:
                exclusions.append(["DEAM", song, "No complete audible window with paired annotations"])
        for song in sorted((valence.keys() | arousal.keys()) - ids):
            exclusions.append(["DEAM", song, "Annotation has no audio in archive"])
    return rows


def prepare_midi(raw, out, exclusions):
    rows = []
    with (zipfile.ZipFile(raw / "EMOPIA_2.2.zip") as archive,
          zipfile.ZipFile(out / "notes.zip", "w", zipfile.ZIP_DEFLATED) as features):
        labels = {r["ID"]: "Q" + r["4Q"] for r in csv.DictReader(
            io.StringIO(archive.read("EMOPIA_2.2/label.csv").decode("utf-8-sig")))}
        seen = set()
        for name in sorted(archive.namelist()):
            path = PurePosixPath(name)
            if path.parent.as_posix() != "EMOPIA_2.2/midis" or path.suffix.lower() != ".mid":
                continue
            quadrant, song, _ = clip_identity(name)
            if labels.get(path.stem) != quadrant:
                raise ValueError(f"Label mismatch for {name}")
            notes = read_notes(io.BytesIO(archive.read(name)))
            key = path.stem + ".json"
            features.writestr(key, json.dumps(notes, separators=(",", ":")))
            rows.append(dict(song=song, source=name, feature=key, quadrant=quadrant,
                             emotion=EMOTIONS[quadrant], notes=len(notes),
                             duration_s=round(max(n[1] for n in notes), 4)))
            seen.add(path.stem)
        for missing in sorted(labels.keys() - seen):
            exclusions.append(["EMOPIA", missing, "Label has no MIDI in archive"])
    return rows


def save_manifest(out, name, rows, config):
    splits = assign_splits((r["song"] for r in rows), config)
    for row in rows:
        row["split"] = splits[row["song"]]
    with (out / (name + ".csv")).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return dict(items=len(rows), songs=len(splits), items_by_split=Counter(r["split"] for r in rows),
                songs_by_split=Counter(splits.values()))


def prepare(raw, output, config):
    if output.exists():
        raise FileExistsError(f"Choose a fresh output path: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary, threadpool_limits(limits=1):
        stage = Path(temporary) / "prepared"
        stage.mkdir()
        exclusions = []
        audio = prepare_audio(raw, stage, config, exclusions)
        midi = prepare_midi(raw, stage, exclusions)
        summary = {"deam": save_manifest(stage, "deam", audio, config),
                   "emopia": save_manifest(stage, "emopia", midi, config),
                   "quadrants": Counter(r["quadrant"] for r in midi),
                   "exclusion_records": len(exclusions), "config": config}
        with (stage / "exclusions.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["dataset", "id", "reason"])
            writer.writerows(exclusions)
        (stage / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        stage.rename(output)
    return summary


def compare_with_splits(output):
    """Byte comparison of regenerated manifests with the authoritative data/splits copies."""
    return {name: dict(authoritative=str(ref.name), identical=(output / name).read_bytes() == ref.read_bytes())
            for name, ref in AUTHORITATIVE.items() if ref.is_file() and (output / name).is_file()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--output", type=Path, default=PREPARED)
    parser.add_argument("--config", type=Path, default=CONFIGS / "preprocessing.yaml")
    args = parser.parse_args()
    print(json.dumps(prepare(args.raw, args.output, yaml.safe_load(args.config.read_text())), indent=2))
    print(json.dumps(dict(manifest_check=compare_with_splits(args.output)), indent=2))
