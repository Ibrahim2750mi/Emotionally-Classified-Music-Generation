"""Frozen MERT-v1-95M window embeddings (standalone: Windows, Colab or Kaggle).

Usage (from the project root, or copy this single file to Colab):
  python -m src.audio.mert_features export-manifest            # dev windows only
  python -m src.audio.mert_features export-audio               # dev-only audio zip (~1.2 GB) for Colab
  python -m src.audio.mert_features pilot   --allow-download   # ~20 recordings
  python -m src.audio.mert_features extract --allow-download   # all dev windows, resumable
  python -m src.audio.mert_features validate --cache <file.npz>

Model: m-a-p/MERT-v1-95M pinned to commit 12af15fef9d0ac838c3f475bfbbf26d2060dd4f5
(licence CC-BY-NC-4.0; custom code reviewed: imports transformers' HuBERT
modules, no network, shell or eval use; CQT branch disabled in config). Input:
mono 24 kHz, per-clip zero-mean/unit-variance normalisation
(Wav2Vec2FeatureExtractor, do_normalize=True). Each cached row covers exactly
the 10 s window [start_ms, start_ms + 10 s) of the original recording - never
the whole song. For every one of the 13 hidden states (embedding output + 12
transformer layers, 768-D, 75 Hz) the cache keeps the temporal mean and
standard deviation in float16: (windows, 13, 2, 768). Optional half-second
pooled frames for chosen layers can be stored with --segment-layers.

Weights are NOT downloaded unless --allow-download is given (~380 MB).
Only standard packages are imported so the file runs outside the project.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

MODEL_ID = "m-a-p/MERT-v1-95M"
REVISION = "12af15fef9d0ac838c3f475bfbbf26d2060dd4f5"
SAMPLE_RATE = 24000
WINDOW_S = 10
LAYERS, HIDDEN = 13, 768
FORMAT_VERSION = 1


def log(msg):
    print(f"[MERT] {msg}", flush=True)


def atomic_savez(path, **arrays):
    path = Path(path)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **arrays)
    for attempt in range(40):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.25)
    os.replace(tmp, path)


# ----------------------------------------------------------------- audio
def decode(data: bytes, rate=SAMPLE_RATE):
    import soundfile as sf
    from scipy.signal import resample_poly
    x, native = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    if not len(x) or not np.isfinite(x).all():
        raise ValueError("Empty or non-finite audio")
    mono = x.mean(1)
    if native != rate:
        g = math.gcd(native, rate)
        mono = resample_poly(mono, rate // g, native // g).astype(np.float32)
    return mono


def window(wave, start_ms, rate=SAMPLE_RATE, seconds=WINDOW_S):
    first = round(start_ms * rate / 1000)
    seg = wave[first:first + seconds * rate]
    if len(seg) < seconds * rate:
        seg = np.pad(seg, (0, seconds * rate - len(seg)))      # recorded as padded in the cache
    return seg.astype(np.float32)


def normalise(batch):
    """Wav2Vec2FeatureExtractor(do_normalize=True): per clip zero mean, unit variance."""
    mu = batch.mean(1, keepdims=True)
    var = batch.var(1, keepdims=True)
    return (batch - mu) / np.sqrt(var + 1e-7)


class AudioSource:
    """Reads recordings from DEAM_audio.zip or a directory of files named by their manifest source."""

    def __init__(self, path):
        self.path = Path(path)
        self.zip = zipfile.ZipFile(self.path) if self.path.suffix == ".zip" else None

    def read(self, source):
        if self.zip is not None:
            return self.zip.read(source)
        candidates = [self.path / source, self.path / Path(source).name]
        for c in candidates:
            if c.is_file():
                return c.read_bytes()
        raise FileNotFoundError(source)


# ----------------------------------------------------------------- model
def load_model(device, allow_download=False, cache_dir=None):
    import torch
    from transformers import AutoModel
    kwargs = dict(revision=REVISION, trust_remote_code=True, cache_dir=cache_dir, local_files_only=not allow_download)
    try:
        model = AutoModel.from_pretrained(MODEL_ID, **kwargs)
    except OSError as error:
        if not allow_download:
            raise SystemExit("MERT weights are not in the local Hugging Face cache. Re-run with --allow-download "
                             "(~380 MB from huggingface.co, pinned revision) or set HF_HOME to a prepared cache.") from error
        raise
    model.eval().to(device)
    if getattr(model.config, "feature_extractor_cqt", False):
        raise ValueError("Unexpected CQT feature extractor in config")
    return model


def pooled_hidden(model, batch, device, amp, segment_layers=(), segment_s=0.5):
    """Return (B, 13, 2, 768) mean/std over time and optional (B, len(segment_layers), S, 768)."""
    import torch
    x = torch.from_numpy(normalise(batch)).to(device)
    with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
        out = model(x, output_hidden_states=True)
    hs = torch.stack([h.float() for h in out.hidden_states], 1)          # (B, 13, T, 768)
    if hs.shape[1] != LAYERS or hs.shape[-1] != HIDDEN:
        raise ValueError(f"Unexpected hidden state shape {tuple(hs.shape)}")
    stats = torch.stack([hs.mean(2), hs.std(2)], 2)                       # (B, 13, 2, 768)
    seg = None
    if segment_layers:
        frames = hs.shape[2]
        per = max(1, int(round(segment_s * 75)))
        n = frames // per
        seg = hs[:, list(segment_layers), : n * per].reshape(hs.shape[0], len(segment_layers), n, per, HIDDEN).mean(3)
        seg = seg.cpu().numpy().astype(np.float16)
    return stats.cpu().numpy().astype(np.float16), seg, hs.shape[2]


# -------------------------------------------------------------- manifest
def export_manifest(path):
    """Development windows only (keys, song, source, start_ms). Test rows are never parsed."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.common import enter_root
    enter_root()
    from src.audio.development import load_development
    f = load_development().frame
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    f[["feature", "song", "source", "start_ms", "label", "fold"]].to_csv(path, index=False)
    log(f"Wrote {len(f)} development windows from {f.song.nunique()} songs to {path}")
    return path


FINAL_CONFIRM = "I-UNDERSTAND-THIS-USES-THE-LOCKED-TEST-SET"
TEST_OUT = Path("data/cache/mert/test")


def final_test_rows(confirm):
    """Historical-test window rows, only at the final stage (exact confirmation string required)."""
    if confirm != FINAL_CONFIRM:
        raise SystemExit(f"Refusing: test-window embeddings are extracted only for the final test. Pass --confirm {FINAL_CONFIRM}")
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.common import enter_root
    enter_root()
    from src.audio.dataset import partition_rows
    test, _ = partition_rows(test=True)
    return test[["feature", "song", "source", "start_ms"]].astype(str).to_dict("records")


def export_audio(manifest, audio, out):
    """Copy only development recordings into a separate zip (for Colab/Kaggle upload by the user).

    Entries are copied byte-for-byte (MP3s are already compressed, so ZIP_STORED). Test audio is never read.
    """
    rows = read_manifest(manifest)
    sources = sorted({r["source"] for r in rows})
    out = Path(out)
    tmp = out.with_suffix(".tmp.zip")
    with zipfile.ZipFile(audio) as src, zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as dst:
        for i, name in enumerate(sources, 1):
            dst.writestr(name, src.read(name))
            if i % 200 == 0 or i == len(sources):
                log(f"Copied {i}/{len(sources)} development recordings")
    os.replace(tmp, out)
    log(f"Wrote {out} ({out.stat().st_size / 2 ** 20:.0f} MB, {len(sources)} recordings)")
    return out


def read_manifest(path):
    with open(path, newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    keys = [r["feature"] for r in rows]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate window keys in manifest")
    return rows


def pilot_rows(rows, n_songs=20, seed=42):
    """Representative recordings: stratified by label, including long (>3 window) recordings."""
    by_song = {}
    for r in rows:
        by_song.setdefault(r["song"], []).append(r)
    rng = np.random.default_rng(seed)
    long = [s for s, rs in by_song.items() if len(rs) > 3]
    chosen = list(rng.choice(sorted(long, key=int), size=min(2, len(long)), replace=False)) if long else []
    labels = {}
    for s, rs in by_song.items():
        labels.setdefault(rs[0].get("label", "all"), []).append(s)
    per = max(1, (n_songs - len(chosen)) // max(1, len(labels)))
    for lab in sorted(labels):
        pool = sorted(set(labels[lab]) - set(chosen), key=int)
        chosen += list(rng.choice(pool, size=min(per, len(pool)), replace=False))
    chosen = set(chosen[:n_songs])
    return [r for r in rows if r["song"] in chosen]


# ------------------------------------------------------------ extraction
def extract(rows, audio, out_dir, device_name="auto", batch_size=4, allow_download=False, amp="auto",
            shard_size=256, segment_layers=(), report_path=None, model=None):
    import torch
    device = torch.device("cuda" if device_name == "auto" and torch.cuda.is_available() else
                          ("cpu" if device_name == "auto" else device_name))
    use_amp = (device.type == "cuda") if amp == "auto" else amp == "on"
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    keys = [r["feature"] for r in rows]
    manifest_digest = hashlib.sha256("\n".join(keys).encode()).hexdigest()
    state_path = out_dir / "state.json"
    state = json.loads(state_path.read_text()) if state_path.is_file() else {}
    if state and state.get("manifest_digest") != manifest_digest:
        raise ValueError("Output folder belongs to a different manifest; choose another --out")
    shards = [rows[i:i + shard_size] for i in range(0, len(rows), shard_size)]
    state.update(manifest_digest=manifest_digest, model=MODEL_ID, revision=REVISION, shards=len(shards),
                 batch_size=batch_size, device=str(device), amp=use_amp, segment_layers=list(segment_layers))
    state_path.write_text(json.dumps(state, indent=2))
    log(f"Device={device} AMP={use_amp} windows={len(rows)} shards={len(shards)} batch={batch_size}")
    model = model if model is not None else load_model(device, allow_download)
    src = AudioSource(audio)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t_start, done_windows, cache_hits, computed, frames = time.perf_counter(), 0, 0, 0, None
    current_source, wave = None, None
    for si, shard in enumerate(shards):
        path = out_dir / f"shard_{si:05d}.npz"
        shard_keys = [r["feature"] for r in shard]
        if path.is_file():
            try:
                with np.load(path) as z:
                    if z["keys"].tolist() == shard_keys and np.isfinite(z["stats"].astype(np.float32)).all():
                        cache_hits += 1
                        done_windows += len(shard)
                        continue
            except Exception:
                pass
            log(f"Shard {si} invalid; recomputing")
        stats, segs, padded = [], [], []
        t0 = time.perf_counter()
        for i in range(0, len(shard), batch_size):
            part = shard[i:i + batch_size]
            batch = []
            for r in part:
                if r["source"] != current_source:
                    current_source, wave = r["source"], decode(src.read(r["source"]))
                first = round(int(r["start_ms"]) * SAMPLE_RATE / 1000)
                padded.append(len(wave) - first < WINDOW_S * SAMPLE_RATE)
                batch.append(window(wave, int(r["start_ms"])))
            s, g, frames = pooled_hidden(model, np.stack(batch), device, use_amp, segment_layers)
            stats.append(s)
            if g is not None:
                segs.append(g)
        arrays = dict(keys=np.asarray(shard_keys, str), stats=np.concatenate(stats), padded=np.asarray(padded))
        if segs:
            arrays["segments"] = np.concatenate(segs)
        if not np.isfinite(arrays["stats"].astype(np.float32)).all():
            raise FloatingPointError(f"Non-finite embeddings in shard {si}")
        atomic_savez(path, **arrays)
        done_windows += len(shard)
        computed += len(shard)
        elapsed = time.perf_counter() - t_start
        rate = (time.perf_counter() - t0) / len(shard)
        remaining = (len(rows) - done_windows) * rate
        log(f"[Shard {si + 1}/{len(shards)}] {len(shard)} windows in {time.perf_counter() - t0:.0f}s "
            f"({rate:.2f}s/window) | {100 * done_windows / len(rows):.0f}% | Elapsed={elapsed / 60:.1f} min | ETA={remaining / 60:.1f} min")
        state["completed_shards"] = si + 1
        state_path.write_text(json.dumps(state, indent=2))
    final = merge(out_dir, keys)
    total = time.perf_counter() - t_start
    report = dict(windows=len(rows), songs=len({r["song"] for r in rows}), seconds=total,
                  seconds_per_window=total / max(1, computed), windows_computed=computed,
                  peak_gpu_memory_mb=(torch.cuda.max_memory_allocated() / 2 ** 20) if device.type == "cuda" else None,
                  device=str(device), amp=use_amp, cache_file=str(final), cache_mb=final.stat().st_size / 2 ** 20,
                  embedding_shape=[LAYERS, 2, HIDDEN], frames_per_window=frames, cache_hits=cache_hits,
                  model=MODEL_ID, revision=REVISION, torch=torch.__version__)
    report.update(validate(final, keys))
    if report_path:
        Path(report_path).write_text(json.dumps(report, indent=2))
    return report


def merge(out_dir, keys):
    out_dir = Path(out_dir)
    parts = sorted(out_dir.glob("shard_*.npz"))
    all_keys, stats, padded, segs = [], [], [], []
    for p in parts:
        with np.load(p) as z:
            all_keys += z["keys"].tolist()
            stats.append(z["stats"])
            padded.append(z["padded"])
            if "segments" in z.files:
                segs.append(z["segments"])
    if all_keys != keys:
        raise ValueError("Merged shard keys differ from the manifest order")
    arrays = dict(keys=np.asarray(all_keys, str), stats=np.concatenate(stats), padded=np.concatenate(padded),
                  meta=np.asarray(json.dumps(dict(model=MODEL_ID, revision=REVISION, format=FORMAT_VERSION,
                                                  sample_rate=SAMPLE_RATE, window_s=WINDOW_S, pooling="mean,std over 75 Hz frames",
                                                  layers="hidden_states[0..12]"))))
    if segs:
        arrays["segments"] = np.concatenate(segs)
    final = out_dir / "mert_v1_95m_windows.npz"
    atomic_savez(final, **arrays)
    return final


def validate(path, expected_keys=None):
    """Integrity check of a MERT cache: keys, shape, dtype, finiteness, metadata, digest."""
    with np.load(path, allow_pickle=False) as z:
        keys = z["keys"].tolist()
        stats = z["stats"]
        meta = json.loads(str(z["meta"])) if "meta" in z.files else {}
    problems = []
    if stats.ndim != 4 or stats.shape[1:] != (LAYERS, 2, HIDDEN):
        problems.append(f"shape {stats.shape}")
    if len(keys) != len(stats) or len(set(keys)) != len(keys):
        problems.append("missing or duplicate keys")
    if not np.isfinite(stats.astype(np.float32)).all():
        problems.append("non-finite values")
    if meta.get("revision") != REVISION:
        problems.append("revision mismatch")
    if expected_keys is not None and keys != list(expected_keys):
        problems.append("key order differs from manifest")
    std = stats[:, :, 1].astype(np.float32)
    if (std < 0).any():
        problems.append("negative std")
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    result = dict(valid=not problems, problems=problems, windows=len(keys), sha256=h.hexdigest(),
                  value_range=[float(stats.min()), float(stats.max())])
    log(f"Cache {'valid' if not problems else 'INVALID'}: {len(keys)} windows {problems or ''}")
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=["export-manifest", "export-audio", "pilot", "extract", "validate", "final-test"])
    p.add_argument("--confirm", default="")
    p.add_argument("--manifest", default="data/cache/mert/development_manifest.csv")
    p.add_argument("--audio", default="data/raw/DEAM_audio.zip", help="DEAM_audio.zip or a folder of dev recordings")
    p.add_argument("--out", default=None)
    p.add_argument("--cache")
    p.add_argument("--device", default="auto")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--amp", choices=["auto", "on", "off"], default="auto")
    p.add_argument("--pilot-songs", type=int, default=20)
    p.add_argument("--segment-layers", type=int, nargs="*", default=[])
    p.add_argument("--allow-download", action="store_true")
    a = p.parse_args(argv)
    if a.action == "export-manifest":
        export_manifest(a.manifest)
        return
    if a.action == "export-audio":
        export_audio(a.manifest, a.audio, a.out or "data/cache/mert/development_audio.zip")
        return
    if a.action == "validate":
        rows = read_manifest(a.manifest) if Path(a.manifest).is_file() else None
        print(json.dumps(validate(a.cache, [r["feature"] for r in rows] if rows else None), indent=2))
        return
    if a.action == "final-test":
        rows = final_test_rows(a.confirm)
        out = Path(a.out or TEST_OUT)
        report = extract(rows, a.audio, out, a.device, a.batch_size, a.allow_download, a.amp)
        (out / "extraction_report.json").write_text(json.dumps(report, indent=2))
        print(json.dumps({k: report[k] for k in ("windows", "seconds", "valid")}))
        return
    rows = read_manifest(a.manifest)
    if a.action == "pilot":
        rows = pilot_rows(rows, a.pilot_songs)
        out = Path(a.out or "data/cache/mert/pilot")
        report = extract(rows, a.audio, out, a.device, a.batch_size, a.allow_download, a.amp, 64, tuple(a.segment_layers))
        full = 5805
        report["estimated_full_hours"] = report["seconds_per_window"] * full / 3600
        report["estimated_full_cache_mb"] = report["cache_mb"] / report["windows"] * full
        (out / "pilot_report.json").write_text(json.dumps(report, indent=2))
        log(json.dumps({k: report[k] for k in ("windows", "seconds_per_window", "peak_gpu_memory_mb", "cache_mb",
                                                "estimated_full_hours", "estimated_full_cache_mb", "valid")}))
    else:
        out = Path(a.out or "data/cache/mert/development")
        report = extract(rows, a.audio, out, a.device, a.batch_size, a.allow_download, a.amp, 256, tuple(a.segment_layers),
                         out / "extraction_report.json")
        log(json.dumps({k: report[k] for k in ("windows", "seconds", "cache_mb", "valid")}))


if __name__ == "__main__":
    main()
