"""DEAM development data: manifest reading, keyed feature-cache joins, grouped folds and the data audit.

The historical test partition is only touched through ``partition_rows(test=True)`` (membership and
manifest rows) and ``read_features(..., final=True)`` by the guarded one-time evaluation.
"""
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import soundfile as sf
from sklearn.model_selection import StratifiedGroupKFold

from src.audio.labels import LABELS, quadrants

from src.paths import (ACOUSTIC, AUDIO_FEATURES as CACHE, DEAM_ANNOTATIONS, DEAM_AUDIO, DEAM_FOLDS, DEAM_WINDOWS,
                       MEL_ARCHIVE, SELECTION, VERIFICATION)

AUDIT = VERIFICATION / "deam_audit.json"
FOLD_LEAKAGE = VERIFICATION / "deam_fold_leakage_report.json"
SELECTION_FILE = SELECTION / "audio_b0_selection.json"
DEV = ("train", "validation")


def save_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def partition_rows(test=False, path=None):
    """Inspect only IDs and membership for the excluded partition."""
    rows, memberships = [], {}
    with open(path or DEAM_WINDOWS, encoding="utf-8-sig") as stream:
        header = next(csv.reader([next(stream)]))
        assert header[0] == "song" and header[-1] == "split"
        for line in stream:
            split = line.rstrip().rsplit(",", 1)[1]
            song = line.split(",", 1)[0]
            if split not in (*DEV, "test") or memberships.setdefault(song, split) != split:
                raise ValueError("Invalid or crossing original partition")
            if (split == "test") == test:
                rows.append(dict(zip(header, next(csv.reader([line])), strict=True)))
    frame = pd.DataFrame(rows)
    frame[["valence","arousal"]] = frame[["valence","arousal"]].astype(float)
    frame["start_ms"] = frame.start_ms.astype(int)
    if frame.feature.duplicated().any() or not np.isfinite(frame[["valence","arousal"]]).all().all():
        raise ValueError("Duplicate window keys or non-finite labels")
    return frame, memberships


def aligned(cache, keys, field, width):
    stored = pd.Index(np.asarray(cache["keys"],dtype=str))
    order = stored.get_indexer(keys) if stored.is_unique else np.array([-1])
    if len(stored) != len(keys) or not pd.Index(keys).is_unique or (order < 0).any():
        raise ValueError(f"{field}: missing, duplicate or unexpected keys")
    array = cache[field][order]
    if array.shape != (len(keys), width) or not np.isfinite(array).all():
        raise ValueError(f"{field}: invalid shape or values")
    return array


def read_features(frame, audit_only=False, final=False):
    if "test" in set(frame.split) and not final:
        raise ValueError("Historical features barred during development")
    output, missing = {}, []
    for split, part in frame.groupby("split", sort=False):
        keys = part.feature.tolist()
        with np.load(CACHE / f"{split}.npz", allow_pickle=False) as z:
            musical = aligned(z, keys, "music", 109)
            embed = aligned(z, keys, "embed", 400)
            if "acoustic" in z:
                base = aligned(z, keys, "acoustic", 200)
            else:
                path = ACOUSTIC / f"acoustic_{split}.npz"
                if not path.exists():
                    missing.append(str(path))
                    continue
                with np.load(path, allow_pickle=False) as a:
                    base = aligned(a, keys, "acoustic", 200)
        if not audit_only:
            output[split] = pd.DataFrame(np.column_stack([base,musical,embed]),index=keys)
    if missing and not audit_only:
        raise FileNotFoundError("Missing keyed 200-D acoustic descriptor caches: " + ", ".join(missing))
    if audit_only:
        return missing
    return pd.concat(output.values()).loc[frame.feature].to_numpy(dtype=np.float32)


def make_folds(frame, n=5):
    labels = quadrants(frame[["valence","arousal"]].to_numpy())
    folds = np.full(len(frame), -1)
    for i, (train, valid) in enumerate(StratifiedGroupKFold(n,shuffle=True,random_state=42).split(
            labels, labels, frame.group)):
        if set(frame.group.iloc[train]) & set(frame.group.iloc[valid]):
            raise ValueError("Duplicate recording group crosses folds")
        folds[valid] = i
    if (folds < 0).any() or len(np.unique(folds)) != n:
        raise ValueError("Incomplete fold coverage")
    return folds


def audit():
    VERIFICATION.mkdir(parents=True,exist_ok=True)
    f, membership = partition_rows()
    songs = set(f.song)
    test = {s for s,v in membership.items() if v=="test"}
    if len(songs)!=1622 or len(test)!=180 or songs & test:
        raise ValueError("Original partition differs from the agreed protocol")
    sources = f[["song","source"]].drop_duplicates()
    durations, hashes, duplicate_test = {}, {}, []
    with ZipFile(DEAM_AUDIO) as z:
        # Central-directory identity metadata only for historical recordings.
        test_sigs = {(i.CRC,i.file_size) for i in z.infolist() if Path(i.filename).stem in test}
        for song, source in sources.itertuples(index=False):
            info=z.getinfo(source)
            if (info.CRC,info.file_size) in test_sigs:
                duplicate_test.append(song)
            raw=z.read(source)
            hashes[song]=digest(raw)
            durations[song]=sf.info(io.BytesIO(raw)).duration
    f["group"]=f.song.map(hashes)
    f["duration_s"]=f.song.map(durations)
    f["source_subset"]="unverified"
    deviations={}
    raters={}
    static_groups={}
    with ZipFile(DEAM_ANNOTATIONS) as z:
        for name in z.namelist():
            if "averaged per song/song_level/" in name and name.endswith(".csv"):
                # Membership from actual source table rows, no label fields needed.
                with z.open(name) as stream:
                    header=next(stream).decode().strip()
                    ids={line.split(b",",1)[0].decode().strip() for line in stream} & songs
                static_groups[Path(name).name]=dict(songs=len(ids),fields=header)
                f.loc[f.song.isin(ids),"annotation_table"]=Path(name).name
        for axis in ("valence","arousal"):
            raters[axis]=len({Path(p).stem for p in z.namelist() if "per each rater/dynamic" in p and f"/{axis}/" in p and p.endswith(".csv")} & songs)
            path=next(p for p in z.namelist() if "averaged per song/dynamic" in p and p.endswith("/"+axis+".csv"))
            ratings={}
            with z.open(path) as stream:
                times=[int(t[7:-2]) for t in next(stream).decode().strip().split(",")[1:]]
                for line in stream:
                    sid,_,tail=line.partition(b",")
                    sid=sid.decode()
                    if sid in songs:
                        ratings[sid]=dict(zip(times,map(float,(v or b"nan" for v in tail.strip().split(b",")))))
            err=[]
            for row in f.itertuples():
                target=[ratings.get(row.song,{}).get(t,np.nan) for t in range(row.start_ms,row.start_ms+10000,500)]
                err.append(abs(np.mean(target)-getattr(row,axis)))
            deviations[axis]=dict(mismatches=int(np.sum(~np.isclose(err,0,atol=1e-6))),
                                  max_error=float(np.nanmax(err)))
    with ZipFile(MEL_ARCHIVE) as z:
        wrong=sum(r.feature!=f"{r.song}_{r.start_ms}.npy" or r.feature not in z.NameToInfo for r in f.itertuples())
    missing=read_features(f,audit_only=True)
    f["fold"]=make_folds(f)
    f["boundary"]=f[["valence","arousal"]].abs().min(axis=1)<.05
    f["label"]=np.array(LABELS)[quadrants(f[["valence","arousal"]].to_numpy())]
    columns=["feature","song","group","split","fold","source_subset","annotation_table","duration_s","label","boundary"]
    path=DEAM_FOLDS
    payload=f[columns].to_csv(index=False,lineterminator="\n").encode()
    if path.exists() and path.read_bytes()!=payload:
        raise ValueError("Existing folds differ; refusing to change assignments")
    if not path.exists(): path.write_bytes(payload)
    lengths=pd.Series(durations)
    windows=f.groupby("song").size()
    dup={k:v.song.unique().tolist() for k,v in f.groupby("group") if v.song.nunique()>1}
    over=int(((f.start_ms/1000+10)>f.duration_s+.001).sum())
    rep=dict(songs=len(songs),windows=len(f),windows_per_song={str(k):int(v) for k,v in windows.value_counts().items()},
        duration_quantiles_seconds=lengths.quantile([0,.25,.5,.75,.95,1]).to_dict(),
        within_one_second_of_45=int(lengths.between(44,46).sum()),duration_over_46=int((lengths>46).sum()),
        source_subset="No authoritative source/cohort or full-song indicator in local caches. Length is descriptive only.",
        annotation_tables=static_groups,individual_dynamic_rater_files=raters,standard_deviations="Song-level valence_std and arousal_std present; no separate dynamic SD table identified.",
        label_counts=f.label.value_counts().to_dict(),near_boundary=int(f.boundary.sum()),duplicate_recordings=dup,
        duplicate_keys=0,invalid_mel_keys=int(wrong),missing_manifest_fields=int(f[["feature","song","source","start_ms","valence","arousal"]].isna().sum().sum()),
        alignment=deviations,windows_past_end=over,alignment_assessment="Investigate discrepancies" if over or any(d["mismatches"] for d in deviations.values()) else "No indexing discrepancy detected; perceptual response lag was not measured.",
        missing_acoustic_caches=missing,fold_classes=pd.crosstab(f.fold,f.label).to_dict("index"),
        fold_sources=pd.crosstab(f.fold,f.source_subset).to_dict("index"),fold_annotation_tables=pd.crosstab(f.fold,f.annotation_table).to_dict("index"))
    save_json(AUDIT,rep)
    save_json(FOLD_LEAKAGE,dict(test_songs_membership_only=len(test),test_payloads_loaded=False,
        development_song_overlap=sorted(songs&test),possible_cross_partition_duplicate_songs=duplicate_test,
        duplicate_check="Exact member bytes within development; CRC and byte length against held-out archive directory.",
        fold_group_overlap=False,fold_fingerprint=digest(payload),input_fields=["acoustic[200]","music[109]","embed[400]"]))
    if duplicate_test or wrong or over or any(v["mismatches"] for v in deviations.values()):
        raise ValueError("Audit needs review before optimisation")
    print(f"{len(f)} development windows; {len(songs)} songs; {len(missing)} missing descriptor caches.")
