"""Leakage and isolation report for the EMOPIA symbolic pipeline.

Reads only the split table (membership) and the development artefacts; test MIDI
are never opened.

  python -m src.symbolic.leakage
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.common import load_json, save_json, sha256_file, utc_now

from src.symbolic import splits as S
from src.paths import EMOPIA_FINAL, SELECTION, VERIFICATION
from src.symbolic.dataset import DATA, OUT
from src.symbolic.splits import NEAR_DUPLICATES


def run(log=print):
    full = pd.read_csv(S.SPLITS, dtype={"song": str, "group": str})
    manifest, lock = load_json(S.MANIFEST), load_json(S.LOCK)
    fp = sha256_file(S.SPLITS)
    test_ids = set(full.clip_id[full.split == "test"])
    checks = dict(split_fingerprint_matches_lock=fp == lock["fingerprint"] == manifest["fingerprint"])
    for key in ("song", "group"):
        per = full.groupby(key).split.nunique()
        checks[f"{key}s_in_multiple_partitions"] = int((per > 1).sum())
    near = NEAR_DUPLICATES
    if near.is_file():
        pairs = pd.read_csv(near, dtype=str)
        split_of_song = full.drop_duplicates("song").set_index("song").split
        crossing = [(x, y) for x, y in zip(pairs.song_a, pairs.song_b) if split_of_song.get(x) != split_of_song.get(y)]
        checks["near_duplicate_pairs_crossing_partitions"] = len(crossing)
    artefacts = {}
    for p in sorted(DATA.glob("tokens_*.npz")):
        with np.load(p, allow_pickle=False) as z:
            ids = set(z["clip_ids"].tolist())
        artefacts[p.name] = dict(clips=len(ids), test_clips=len(ids & test_ids))
    feats = DATA / "symbolic_features.csv"
    if feats.is_file():
        ids = set(pd.read_csv(feats, usecols=["clip_id"]).clip_id)
        artefacts[feats.name] = dict(clips=len(ids), test_clips=len(ids & test_ids))
    for p in [SELECTION / "midi_validation_predictions.csv", OUT / "handcrafted" / "validation_predictions.csv",
              *sorted((OUT / "sequence").glob("*/validation_predictions.csv")),
              VERIFICATION / "emopia_development_clip_statistics.csv", VERIFICATION / "emopia_tokenization_round_trip.csv"]:
        if p.is_file():
            ids = set(pd.read_csv(p, usecols=["clip_id"]).clip_id)
            artefacts[p.name if not p.is_relative_to(OUT) else str(p.relative_to(OUT))] = dict(clips=len(ids), test_clips=len(ids & test_ids))
    final_dir = EMOPIA_FINAL
    problems = [k for k, v in checks.items() if (not v if isinstance(v, bool) else v)]
    problems += [k for k, v in artefacts.items() if v["test_clips"]]
    report = dict(created=utc_now(), split_fingerprint=fp, locked_at=lock["locked_at"], test_clips_locked=len(test_ids),
                  test_midi_opened=False, final_test_run=final_dir.is_dir() and any(final_dir.iterdir()),
                  checks=checks, artefacts=artefacts,
                  safeguards=["splits.load_splits() drops test rows unless final=True",
                              "pipeline.read_clip_bytes() calls splits.guard() for every clip",
                              "augmentation.augment() raises unless split == 'train'",
                              "tokenizer.classification_input() raises on emotion tokens",
                              "inputs are notes/pedal/tokens only: no filename, song id or YouTube id"],
                  problems=problems, passed=not problems)
    save_json(VERIFICATION / "emopia_leakage_report.json", report)
    log(f"[Symbolic leakage] passed={report['passed']} problems={problems}")
    return report


if __name__ == "__main__":
    from src.common import enter_root
    enter_root()
    run()
