"""Leakage and isolation report for the DEAM audio development work plus the feature manifest.

Only membership metadata of the historical test partition is read (song id and split field, via
``src.audio.dataset.partition_rows``); no test features, labels, audio or predictions are opened.

  python -m src.audio.leakage      # -> results/verification/audio_leakage_report.json, audio_feature_manifest.json
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.common import Logger, enter_root, load_json, save_json, sha256_file, utc_now, versions
from src.paths import DEAM_FINAL, DEAM_FOLDS, MERT_DEVELOPMENT, SELECTION, TRAINING, VERIFICATION
from src.audio.development import BLOCKS, load_development


def _keys_in(path, field="keys"):
    with np.load(path, allow_pickle=False) as z:
        return z[field].tolist() if field in z.files else []


def run(log=None):
    enter_root()
    log = log or Logger("Leakage")
    from src.audio.dataset import partition_rows
    dev = load_development()
    f = dev.frame
    _, membership = partition_rows()                         # song -> split (metadata only)
    test_songs = {s for s, sp in membership.items() if sp == "test"}
    dev_songs, dev_keys = set(f.song), set(f.feature)
    checks = {}
    checks["development_rows_contain_test_songs"] = len(dev_songs & test_songs)
    checks["fold_group_overlap"] = int(sum(len(set(f.group[f.fold == k]) & set(f.group[f.fold != k])) for k in range(5)))
    checks["fold_song_overlap"] = int(sum(len(set(f.song[f.fold == k]) & set(f.song[f.fold != k])) for k in range(5)))
    v22_folds = pd.read_csv(DEAM_FOLDS, dtype={"song": str})
    checks["fold_assignments_unchanged"] = bool(v22_folds.set_index("feature").loc[f.feature].fold.to_numpy().tolist() == f.fold.tolist())
    caches = {}
    oof = SELECTION / "audio_b0_oof_predictions.csv.gz"
    if oof.is_file():
        keys = set(pd.read_csv(oof, usecols=["feature"]).feature)
        caches[oof.name] = dict(outside_development=len(keys - dev_keys))
    fold_caches = list(TRAINING.rglob("fold*-seed*.npz")) if TRAINING.is_dir() else []
    bad = sum(len(set(_keys_in(p)) - dev_keys) for p in fold_caches)
    caches["training_fold_caches"] = dict(files=len(fold_caches), keys_outside_development=bad)
    if MERT_DEVELOPMENT.is_file():
        keys = _keys_in(MERT_DEVELOPMENT)
        caches["mert_development"] = dict(rows=len(keys), outside_development=len(set(keys) - dev_keys))
    inputs = dict(model_inputs="709-D numeric features (acoustic 200, musical 109, MusiCNN 400) or MERT embeddings",
                  excluded=["song", "feature key", "source path", "filename", "fold", "label", "valence", "arousal",
                            "annotation statistics", "split"],
                  preprocessing="StandardScaler / class weights / inner selection fitted on outer-training rows only",
                  early_stopping="grouped inner split of outer-training rows; outer folds never used")
    problems = [k for k, v in checks.items() if (v if not isinstance(v, bool) else not v)]
    problems += [k for k, v in caches.items() if any(isinstance(x, int) and x and n in ("outside_development", "test_songs",
                                                                                         "keys_outside_development")
                                                     for n, x in v.items())]
    report = dict(created=utc_now(), test_partition_access="membership metadata only (song id, split field)",
                  test_payloads_loaded=False, historical_test_evaluation_run=(DEAM_FINAL / "results.json").is_file(), checks=checks, caches=caches,
                  input_fields=inputs, problems=problems, passed=not problems,
                  fold_fingerprint=sha256_file(DEAM_FOLDS),
                  module22_fingerprint=dev.fingerprint, development_digest=dev.data_digest())
    save_json(VERIFICATION / "audio_leakage_report.json", report)
    names_path = VERIFICATION / "deam_audit.json"
    feature_manifest = dict(created=utc_now(), rows=len(f), songs=int(f.song.nunique()),
                            blocks={k: dict(start=v.start, stop=v.stop, width=v.stop - v.start) for k, v in BLOCKS.items()},
                            window=dict(seconds=10, label="mean dynamic valence/arousal over the window, [-1, 1]"),
                            sources=dict(acoustic="Module 1 log-mel descriptors (recomputed exactly in the audit)",
                                         musical="Module 2.1 music_features (recomputed exactly)",
                                         musicnn="msd-musicnn-1.onnx embeddings, 400-D (recomputed, max error 5.7e-6)"),
                            mert=dict(model="m-a-p/MERT-v1-95M", revision="12af15fef9d0ac838c3f475bfbbf26d2060dd4f5",
                                      pooling="per window: mean and std over 75 Hz frames for each of 13 hidden states",
                                      shape=[13, 2, 768], dtype="float16", status="extracted" if "mert_development" in caches else "cache not present"),
                            versions=versions(), audit=load_json(names_path, {}) and names_path.name)
    save_json(VERIFICATION / "audio_feature_manifest.json", feature_manifest)
    log(f"Audio leakage report: passed={report['passed']} problems={problems}")
    return report


if __name__ == "__main__":
    run()
