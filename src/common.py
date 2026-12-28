"""Shared atomic IO, fingerprints, progress logging and run status."""
from __future__ import annotations

import contextlib
import hashlib
import importlib.metadata as md
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src.paths import ROOT

LABELS = ["happy", "angry", "sad", "calm"]
QUADRANTS = ["Q1", "Q2", "Q3", "Q4"]
SEED = 42
STATES = ("implemented", "pending", "running", "interrupted", "failed", "completed", "blocked")
TRACKED_PACKAGES = ("numpy", "scipy", "pandas", "scikit-learn", "catboost", "torch", "transformers",
                    "miditok", "symusic", "pretty_midi", "soundfile", "onnxruntime-directml", "joblib")


def enter_root():
    """Run from the project root so relative paths and ``python -m src...`` imports resolve."""
    os.chdir(ROOT)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def to_jsonable(value):
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return to_jsonable(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        value = float(value)
        return value if np.isfinite(value) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return value.as_posix()
    return value


def atomic_replace(tmp, path, retries=40, delay=0.25):
    """os.replace with retries: on Windows, scanners/indexers can briefly lock a new file."""
    for attempt in range(retries):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == retries - 1:
                raise
            time.sleep(delay)


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(to_jsonable(value), indent=2, allow_nan=False), encoding="utf-8")
    atomic_replace(tmp, path)


def load_json(path, default=None):
    path = Path(path)
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def save_frame(frame, path):
    """Atomic CSV write so an interrupted run never leaves a truncated table."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    frame.to_csv(tmp, index=False, lineterminator="\n")
    atomic_replace(tmp, path)


def save_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **arrays)
    atomic_replace(tmp, path)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path, chunk=1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def array_digest(*arrays) -> str:
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(str(a.dtype).encode() + str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def config_digest(config) -> str:
    return sha256_bytes(json.dumps(to_jsonable(config), sort_keys=True).encode())[:16]


def versions():
    found = {"python": platform.python_version(), "platform": platform.platform()}
    for name in TRACKED_PACKAGES:
        try:
            found[name] = md.version(name)
        except md.PackageNotFoundError:
            found[name] = None
    return found


def hms(seconds):
    seconds = max(0, int(round(seconds)))
    return f"{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


class Logger:
    """Timestamped, immediately flushed console output mirrored to a log file."""

    def __init__(self, tag, logfile=None):
        self.tag = tag
        self.logfile = Path(logfile) if logfile else None
        if self.logfile:
            self.logfile.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, message):
        line = f"[{self.tag}] {message}"
        print(line, flush=True)
        if self.logfile:
            with self.logfile.open("a", encoding="utf-8") as stream:
                stream.write(f"{utc_now()} {line}\n")


class Progress:
    """Elapsed time and a defensible ETA from completed units of equal expected cost."""

    def __init__(self, total, log, label="Progress"):
        self.total, self.log, self.label = max(1, total), log, label
        self.done = 0
        self.start = time.perf_counter()

    def step(self, n=1, note=""):
        self.done += n
        elapsed = time.perf_counter() - self.start
        rate = elapsed / self.done if self.done else 0
        eta = rate * (self.total - self.done)
        self.log(f"[{self.label}] {100 * self.done / self.total:.0f}% | Elapsed={hms(elapsed)} | "
                 f"ETA={hms(eta)}" + (f" | {note}" if note else ""))


class Status:
    """Machine-readable run status read by the status command without interfering.

    Each experiment records a state from STATES plus completed folds. Writes are
    atomic, so a concurrent reader always sees a complete JSON document.
    """

    def __init__(self, path, component):
        self.path = Path(path)
        self.component = component
        self.data = load_json(self.path, {}) or {}
        self.data.setdefault("component", component)
        self.data.setdefault("experiments", {})

    def _write(self):
        self.data["last_update"] = utc_now()
        self.data["pid"] = os.getpid()
        save_json(self.path, self.data)

    def set(self, name, state, **fields):
        if state not in STATES:
            raise ValueError(f"Unknown state {state}")
        entry = self.data["experiments"].setdefault(name, {})
        if state != "failed":
            entry.pop("error", None)          # a recovered run must not show a stale error
        entry.update(state=state, updated=utc_now(), **fields)
        if state == "running":
            self.data["current"] = name
        elif self.data.get("current") == name:
            self.data["current"] = None
        self._write()

    def fold_done(self, name, fold, seconds=None):
        entry = self.data["experiments"].setdefault(name, {"state": "running"})
        done = set(entry.get("folds_done", []))
        done.add(fold)
        entry["folds_done"] = sorted(done, key=str)
        if seconds is not None:
            entry.setdefault("fold_seconds", {})[str(fold)] = round(seconds, 2)
        entry["updated"] = utc_now()
        self._write()

    def get(self, name):
        return self.data["experiments"].get(name, {})


@contextlib.contextmanager
def tracked(status: Status, name, log, **fields):
    """Mark running/completed/interrupted/failed around a unit of work."""
    status.set(name, "running", **fields)
    started = time.perf_counter()
    try:
        yield
    except KeyboardInterrupt:
        status.set(name, "interrupted")
        log(f"{name}: interrupted; completed folds are cached and will be reused on restart")
        raise
    except Exception as error:  # record, then surface the original failure
        status.set(name, "failed", error=f"{type(error).__name__}: {error}"[:500])
        raise
    else:
        status.set(name, "completed", seconds=round(time.perf_counter() - started, 2))
