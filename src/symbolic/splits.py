"""EMOPIA partition verification, (re)creation and test lock.

Decision rule, fixed before inspecting any outcome:
1. Candidate splits: the existing Module 1 project split (data/splits/emopia_clips.csv)
   and the official EMOPIA notebook split (reproduced from metadata_by_song.csv).
2. A split is valid if it is (a) song-disjoint, (b) no exact, normalised or
   near-duplicate (cover) group crosses partitions, and (c) every partition
   contains all four quadrants with at least 10% of its clips each.
3. Reuse the Module 1 split if valid (project convention, already consumed by
   Module 1). Otherwise reuse the official split if valid. Otherwise create a
   deterministic 70/15/15 song-grouped, quadrant-stratified split.
The chosen split is written once with a fingerprint and the test partition is
locked; later loaders refuse test clips unless a final evaluation is requested.
"""
from __future__ import annotations

import io
import zipfile

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import StratifiedGroupKFold

from src.common import load_json, save_frame, save_json, sha256_file, utc_now, versions
from src.paths import (CONFIGS, EMOPIA_CLIPS, EMOPIA_SPLIT_MANIFEST, EMOPIA_SPLITS, EMOPIA_TEST_LOCK, SPLITS as SPLIT_DIR,
                       VERIFICATION)
from src.symbolic.dataset import ARCHIVE, integrity_scan, near_duplicates, youtube_titles

SPLITS = EMOPIA_SPLITS
MANIFEST = EMOPIA_SPLIT_MANIFEST
LOCK = EMOPIA_TEST_LOCK
DUPLICATES = CONFIGS / "emopia_duplicate_groups.yaml"
NEAR_DUPLICATES = VERIFICATION / "emopia_near_duplicate_pairs.csv"


def duplicate_config():
    return yaml.safe_load(DUPLICATES.read_text(encoding="utf-8"))


class TestLockedError(PermissionError):
    pass


def union_find(nodes, edges):
    parent = {n: n for n in nodes}

    def root(n):
        while parent[n] != n:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n
    for a, b in edges:
        ra, rb = root(a), root(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    return {n: root(n) for n in nodes}


def official_split():
    """Reproduce EMOPIA's scripts/prepare_split.ipynb (8 songs per dominant quadrant, random_state=1)."""
    with zipfile.ZipFile(ARCHIVE) as z:
        data = pd.read_csv(io.BytesIO(z.read("EMOPIA_2.2/metadata_by_song.csv"))).set_index("songID")

    def take(frame):
        return pd.concat([frame[frame.DominantQ == q].sample(8, random_state=1) for q in (1, 2, 3, 4)])
    test = take(data)
    rest = data.drop(index=test.index)
    val = take(rest)
    split = {s: "train" for s in data.index}
    split.update({s: "validation" for s in val.index})
    split.update({s: "test" for s in test.index})
    return split


def module1_split():
    table = pd.read_csv(EMOPIA_CLIPS, dtype={"song": str})
    if table.groupby("song").split.nunique().max() != 1:
        raise ValueError("Module 1 EMOPIA split is not song-disjoint")
    return dict(zip(table.song, table.split)), table


def check(split_by_song, clips, groups):
    frame = clips.assign(split=clips.song.map(split_by_song))
    result = dict(unassigned=int(frame.split.isna().sum()))
    frame = frame.dropna(subset=["split"])
    result["song_disjoint"] = bool(frame.groupby("song").split.nunique().max() == 1)
    crossing = frame.assign(group=frame.song.map(groups)).groupby("group").split.nunique()
    result["crossing_groups"] = int((crossing > 1).sum())
    counts = pd.crosstab(frame.split, frame.quadrant)
    share = counts.div(counts.sum(1), axis=0)
    result["clips"] = frame.split.value_counts().to_dict()
    result["songs"] = frame.drop_duplicates("song").split.value_counts().to_dict()
    result["quadrant_counts"] = counts.to_dict("index")
    result["min_quadrant_share"] = float(share.min().min())
    result["valid"] = bool(result["unassigned"] == 0 and result["song_disjoint"] and result["crossing_groups"] == 0
                           and result["min_quadrant_share"] >= 0.10 and set(counts.index) == {"train", "validation", "test"})
    return result


def new_split(clips, groups, seed=42):
    """Deterministic ~70/15/15 split grouped by duplicate-merged song groups, stratified by quadrant."""
    g = clips.song.map(groups).to_numpy()
    y = clips.quadrant.to_numpy()
    fold = np.full(len(clips), -1)
    for k, (_, idx) in enumerate(StratifiedGroupKFold(20, shuffle=True, random_state=seed).split(np.zeros(len(y)), y, g)):
        fold[idx] = k
    names = np.where(fold < 14, "train", np.where(fold < 17, "validation", "test"))
    return dict(zip(clips.song, names))


def prepare(log, force=False):
    if SPLITS.exists() and LOCK.exists() and not force:
        manifest = load_json(MANIFEST)
        if manifest and manifest.get("fingerprint") == sha256_file(SPLITS):
            log("EMOPIA split already locked; verifying fingerprint only")
            return manifest
        raise ValueError("Locked EMOPIA split fingerprint mismatch; refusing to overwrite")
    log("Integrity scan of all EMOPIA MIDI files (validity and duplicate fingerprints only)")
    table, shingles, missing = integrity_scan(log)
    dup_cfg = duplicate_config()
    threshold = float(dup_cfg["melody_jaccard_threshold"])
    near = near_duplicates(table, shingles, threshold)
    exact = table[table.valid].groupby("sha256").filter(lambda g: g.song.nunique() > 1)
    norm = table[table.valid].groupby("norm_hash").filter(lambda g: g.song.nunique() > 1)
    edges = list(zip(near.song_a, near.song_b))
    for frame, key in ((exact, "sha256"), (norm, "norm_hash")):
        for _, g in frame.groupby(key):
            s = sorted(g.song.unique())
            edges += [(s[0], other) for other in s[1:]]
    for group in dup_cfg.get("curated_groups", []):
        members = group["songs"]
        unknown = set(members) - set(table.song)
        if unknown:
            raise ValueError(f"Curated duplicate group names unknown songs: {unknown}")
        edges += [(members[0], other) for other in members[1:]]
    songs = sorted(table.song.unique())
    groups = union_find(songs, edges)
    clips = table[table.valid][["clip_id", "song", "quadrant"]].reset_index(drop=True)
    titles = youtube_titles()
    merged = pd.Series(groups).value_counts()
    merged_groups = []
    for root, size in merged[merged > 1].items():
        members = sorted(s for s, r in groups.items() if r == root)
        merged_groups.append(dict(group=root, songs=members, titles=[titles.get(s, {}).get("title", "") for s in members]))

    m1, m1_table = module1_split()
    official = official_split()
    checks = {"module1": check(m1, clips, groups), "official": check(official, clips, groups)}
    if checks["module1"]["valid"]:
        decision, chosen = "reuse Module 1 project split (valid)", m1
    elif checks["official"]["valid"]:
        decision, chosen = "reuse official EMOPIA split (Module 1 split invalid)", official
    else:
        chosen = new_split(clips, groups)
        checks["new"] = check(chosen, clips, groups)
        decision = "new deterministic 70/15/15 song-grouped stratified split (existing splits invalid)"
    out = clips.assign(group=clips.song.map(groups), split=clips.song.map(chosen))
    out = out[["clip_id", "song", "group", "quadrant", "split"]].sort_values("clip_id").reset_index(drop=True)
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    save_frame(out, SPLITS)
    fingerprint = sha256_file(SPLITS)
    invalid = table[~table.valid]
    manifest = dict(created=utc_now(), decision=decision, rule=__doc__.split("Decision rule, fixed before inspecting any outcome:")[1].strip(),
                    fingerprint=fingerprint, splits_file=str(SPLITS), checks=checks, versions=versions(),
                    clips_in_archive=len(table), valid_midi=int(table.valid.sum()), invalid_midi=invalid.clip_id.tolist(),
                    labels_without_midi=missing, exact_duplicate_groups_across_songs=int(exact.sha256.nunique()) if len(exact) else 0,
                    exact_duplicate_clips_total=int(table.sha256.duplicated(keep=False).sum()),
                    normalised_duplicate_groups_across_songs=int(norm.norm_hash.nunique()) if len(norm) else 0,
                    near_duplicate_pairs=len(near), near_duplicate_threshold=threshold,
                    curated_groups=dup_cfg.get("curated_groups", []), duplicate_config_sha256=sha256_file(DUPLICATES),
                    merged_song_groups=merged_groups, songs=len(songs), groups=len(set(groups.values())))
    save_json(MANIFEST, manifest)
    test = out[out.split == "test"]
    save_json(LOCK, dict(locked_at=utc_now(), fingerprint=fingerprint, test_clips=len(test), test_songs=int(test.song.nunique()),
                         policy="Test MIDI must not be tokenised, featurised, inspected or scored before the final frozen comparison."))
    VERIFICATION.mkdir(parents=True, exist_ok=True)
    save_frame(near, NEAR_DUPLICATES)
    save_frame(table.drop(columns=["norm_hash"], errors="ignore"), VERIFICATION / "emopia_integrity_scan.csv")
    log(f"Split decision: {decision}; fingerprint {fingerprint[:12]}; test locked ({len(test)} clips)")
    return manifest


def load_splits(final=False):
    """Split table with an integrity check. Test rows only when final=True."""
    manifest, lock = load_json(MANIFEST), load_json(LOCK)
    if manifest is None or lock is None:
        raise FileNotFoundError("Run the EMOPIA preparation first")
    fp = sha256_file(SPLITS)
    if fp != manifest["fingerprint"] or fp != lock["fingerprint"]:
        raise ValueError("EMOPIA split file changed after locking")
    table = pd.read_csv(SPLITS, dtype={"song": str, "group": str})
    if not final:
        table = table[table.split != "test"].reset_index(drop=True)
    return table


def guard(split, final=False):
    if split == "test" and not final:
        raise TestLockedError("EMOPIA test partition is locked until the final frozen comparison")
