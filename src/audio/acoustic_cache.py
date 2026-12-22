"""Reproducible generation of the keyed 200-D acoustic descriptor caches.

The 709-D development feature matrix reads ``data/cache/acoustic/acoustic_{train,validation}.npz``
(keys + acoustic):

  raw DEAM audio --(src.preprocessing.prepare_dataset: 16 kHz mono, aligned 10 s windows,
  Module 1 log-mel)--> data/cache/prepared/mel.zip
  --(src.audio.descriptors.descriptors(mel, 16000))--> acoustic_<split>.npz

  python -m src.audio.acoustic_cache build --split train          # and --split validation
  python -m src.audio.acoustic_cache verify                       # rebuild into a scratch folder and compare
  python -m src.audio.acoustic_cache verify --audio 3             # also re-derive mel from raw audio for 3 songs

Development splits are built by ``build``. The historical test cache (needed only by the
one-time final DEAM test) is built by ``build_historical_test`` with the same fixed, unfitted
transform; it reads only window keys and mel frames (no labels, no models):

  python -m src.audio.acoustic_cache build-historical-test --historical-test
  python -m src.audio.acoustic_cache check-historical-test
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import time
import zipfile
from pathlib import Path

import numpy as np

from src.paths import ACOUSTIC as EXISTING, AUDIO_FEATURES, CACHE, DEAM_ANNOTATIONS, DEAM_AUDIO, MEL_ARCHIVE as MEL, ROOT, VERIFICATION

REBUILD = CACHE / "acoustic_rebuild"
RATE = 16000


def dev_keys(split):
    if split not in ("train", "validation"):
        raise PermissionError("Only development splits are built here")
    os.chdir(ROOT)
    from src.audio.dataset import partition_rows
    frame, _ = partition_rows()
    return frame[frame.split == split].feature.tolist()


def build(split, out=EXISTING, force=False):
    from src.audio.descriptors import descriptors
    out = Path(out)
    path = out / f"acoustic_{split}.npz"
    if path.exists() and not force:
        raise FileExistsError(f"{path} exists; pass --force to replace it")
    keys = dev_keys(split)
    rows = np.empty((len(keys), 200), np.float32)
    t0 = time.perf_counter()
    with zipfile.ZipFile(MEL) as z:
        for i, key in enumerate(keys):
            mel = np.load(io.BytesIO(z.read(key)), allow_pickle=False)
            rows[i] = descriptors(mel, RATE)
            if (i + 1) % 1000 == 0 or i + 1 == len(keys):
                print(f"[Acoustic] {split}: {i + 1}/{len(keys)} | {time.perf_counter() - t0:.0f}s", flush=True)
    if not np.isfinite(rows).all():
        raise FloatingPointError("Non-finite acoustic descriptors")
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / f"acoustic_{split}.tmp.npz"
    np.savez(tmp, keys=np.asarray(keys, dtype=str), acoustic=rows)
    os.replace(tmp, path)
    return path


TEST_PATH = EXISTING / "acoustic_test.npz"
TEST_REPORT = EXISTING / "acoustic_test.json"
FEATURE_TEST = AUDIO_FEATURES / "test.npz"


def historical_test_keys():
    """Stable window keys of the historical test partition, in manifest order (labels are not used)."""
    os.chdir(ROOT)
    from src.audio.dataset import partition_rows
    frame, _ = partition_rows(test=True)
    return frame.feature.tolist()


def check_cache(path, keys):
    """Same alignment rules as ``src.audio.dataset.aligned``: exact key set, unique, (n, 200), finite."""
    problems = []
    with np.load(path, allow_pickle=False) as z:
        if set(z.files) != {"keys", "acoustic"}:
            problems.append(f"unexpected fields {sorted(z.files)}")
        stored = z["keys"].astype(str).tolist()
        x = z["acoustic"]
    if len(set(stored)) != len(stored):
        problems.append("duplicate keys")
    if set(stored) != set(keys):
        problems.append(f"key set differs (missing {len(set(keys) - set(stored))}, extra {len(set(stored) - set(keys))})")
    if stored != list(keys):
        problems.append("key order differs from manifest")
    if x.shape != (len(keys), 200):
        problems.append(f"shape {x.shape} != ({len(keys)}, 200)")
    if x.dtype != np.float32:
        problems.append(f"dtype {x.dtype} != float32")
    if not np.isfinite(x).all():
        problems.append("non-finite values")
    return dict(rows=int(len(stored)), shape=list(x.shape), valid=not problems, problems=problems,
                sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest())


def build_historical_test(historical_test=False, out=TEST_PATH, force=False, log=print):
    """Raw, unscaled 200-D descriptors of the 655 historical test windows (no fitted step exists)."""
    if not historical_test:
        raise PermissionError("Historical test descriptors are built only for the final test: pass --historical-test")
    from src.audio.descriptors import descriptors
    out = Path(out)
    keys = historical_test_keys()
    if out.exists() and not force:
        check = check_cache(out, keys)
        if check["valid"]:
            log(f"[Acoustic] historical test cache already valid: {out}")
            return out, check
        raise ValueError(f"{out} exists but is invalid ({check['problems']}); pass --force to rebuild")
    if FEATURE_TEST.is_file():                                 # sibling feature cache used with it
        with np.load(FEATURE_TEST, allow_pickle=False) as z:
            if z["keys"].astype(str).tolist() != keys:
                raise ValueError(f"Historical test manifest differs from {FEATURE_TEST} keys")
    rows = np.empty((len(keys), 200), np.float32)
    t0 = time.perf_counter()
    with zipfile.ZipFile(MEL) as z:
        names = set(z.namelist())
        missing = [k for k in keys if k not in names]
        if missing:
            raise FileNotFoundError(f"{len(missing)} test windows missing from {MEL}")
        for i, key in enumerate(keys):
            rows[i] = descriptors(np.load(io.BytesIO(z.read(key)), allow_pickle=False), RATE)
    if not np.isfinite(rows).all():
        raise FloatingPointError("Non-finite acoustic descriptors")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".tmp.npz")
    np.savez(tmp, keys=np.asarray(keys, dtype=str), acoustic=rows)
    os.replace(tmp, out)
    check = check_cache(out, keys)
    if not check["valid"]:
        raise ValueError(f"Built cache failed checks: {check['problems']}")
    report = dict(created=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), generator="src.audio.acoustic_cache",
                  procedure="mel.zip (Module 1 log-mel) -> descriptors(mel, 16000); raw, unscaled, no fitted step",
                  source=str(MEL), seconds=round(time.perf_counter() - t0, 1),
                  labels_used=False, models_used=False, **check)
    if out == TEST_PATH:
        TEST_REPORT.write_text(json.dumps(report, indent=2))
    log(f"[Acoustic] historical test: {len(keys)} windows -> {out} ({report['seconds']}s)")
    return out, check


def compare(a_path, b_path):
    with np.load(a_path) as a, np.load(b_path) as b:
        same_keys = a["keys"].tolist() == b["keys"].tolist()
        diff = np.abs(a["acoustic"].astype(np.float64) - b["acoustic"].astype(np.float64))
    return dict(rows=int(len(diff)), same_keys=bool(same_keys), max_abs_error=float(diff.max()),
                mean_abs_error=float(diff.mean()), exact=bool(same_keys and diff.max() == 0.0))


def mel_from_audio(n_songs=3, seed=42):
    """Re-derive mel windows from raw audio with Module 1 code and compare with mel.zip."""
    import yaml
    from src.preprocessing.audio_processing import aligned_windows, load_audio, read_ratings
    from src.preprocessing.feature_extraction import log_mel
    from src.audio.dataset import partition_rows
    cfg = yaml.safe_load((ROOT / "configs" / "preprocessing.yaml").read_text())
    frame, _ = partition_rows()
    rng = np.random.default_rng(seed)
    songs = sorted(rng.choice(sorted(frame.song.unique(), key=int), size=n_songs, replace=False), key=int)
    with zipfile.ZipFile(DEAM_ANNOTATIONS) as labels:
        valence, arousal = read_ratings(labels, "valence"), read_ratings(labels, "arousal")
    errors, windows = [], 0
    with zipfile.ZipFile(DEAM_AUDIO) as audio, zipfile.ZipFile(MEL) as mel:
        for song in songs:
            source = frame[frame.song == song].source.iloc[0]
            samples = load_audio(io.BytesIO(audio.read(source)), cfg["sample_rate"])
            for start, signal, _, _ in aligned_windows(samples, cfg["sample_rate"], cfg["clip_seconds"],
                                                         valence.get(song, {}), arousal.get(song, {})):
                stored = np.load(io.BytesIO(mel.read(f"{song}_{start}.npy")))
                errors.append(float(np.abs(log_mel(signal, cfg) - stored).max()))
                windows += 1
    return dict(songs=[str(s) for s in songs], windows=windows, max_abs_error=max(errors), exact=max(errors) == 0.0)


def verify(audio_songs=0):
    report = dict(created=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), generator="src.audio.acoustic_cache")
    for split in ("train", "validation"):
        rebuilt = build(split, REBUILD, force=True)
        report[split] = compare(EXISTING / f"acoustic_{split}.npz", rebuilt)
        print(f"[Acoustic] {split}: {report[split]}", flush=True)
    if audio_songs:
        report["mel_from_raw_audio"] = mel_from_audio(audio_songs)
        print(f"[Acoustic] mel from raw audio: {report['mel_from_raw_audio']}", flush=True)
    report["reproduced"] = all(report[s]["same_keys"] and report[s]["max_abs_error"] < 1e-5 for s in ("train", "validation"))
    out = VERIFICATION / "acoustic_cache_verification.json"
    out.write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=["verify", "build", "build-historical-test", "check-historical-test"])
    p.add_argument("--historical-test", action="store_true", help="required to build the historical test cache")
    p.add_argument("--split", choices=["train", "validation"])
    p.add_argument("--out", default=str(EXISTING))
    p.add_argument("--force", action="store_true")
    p.add_argument("--audio", type=int, default=0, help="also re-derive mel from raw audio for N songs")
    a = p.parse_args()
    if a.action == "verify":
        verify(a.audio)
    elif a.action == "build-historical-test":
        build_historical_test(a.historical_test, force=a.force)
    elif a.action == "check-historical-test":
        result = check_cache(TEST_PATH, historical_test_keys()) if TEST_PATH.is_file() else dict(valid=False, problems=["missing"])
        print(json.dumps(result, indent=2))
        raise SystemExit(0 if result["valid"] else 1)
    else:
        build(a.split, a.out, a.force)
