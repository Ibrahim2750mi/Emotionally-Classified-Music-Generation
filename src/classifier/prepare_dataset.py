"""Reproducible Week 2 pipeline: download datasets, audit non-vocal/lyric purity, and build balanced splits.

Usage examples:
    python -m src.classifier.prepare_dataset --download
    python -m src.classifier.prepare_dataset --audit-nonvocal
    python -m src.classifier.prepare_dataset --build-splits
    python -m src.classifier.prepare_dataset --all
"""
from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import io
import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import requests
import torch
import torchaudio
from huggingface_hub import snapshot_download
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.preprocessing import extract_spectrograms as ext

EMO_GDRIVE_ID = "1cfMgMssDc-ytedcITvM18nzWcBLeoZFz"
MERP_HF_REPO = "amaai-lab/MERP"
EFFICIENTAT_REPO_URL = "https://github.com/fschmid56/EfficientAT.git"

# AudioSet human voice indices (Speech 0..26, 38..39, 68, 70; Singing 27..37, 218, 238, 254)
SPEECH_IDXS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 38, 39, 68, 70]
SINGING_IDXS = [27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 218, 238, 254]
HALLUC_1WORD = {
    "you", "okay", "ok", "thanks", "thank", "bye", "yeah", "yes", "no",
    "oh", "ah", "uh", "um", "hm", "hmm", "la", "ooh", "aah", "music", "applause", "silence",
}


class _PatchSTFTCompat:
    """Compat wrapper for legacy torch.stft calls without return_complex in hear21passt."""

    def __enter__(self):
        self._orig = torch.stft

        def _compat_stft(*args, **kwargs):
            if kwargs.get("return_complex", None) is True:
                return self._orig(*args, **kwargs)
            kwargs["return_complex"] = True
            return torch.view_as_real(self._orig(*args, **kwargs))

        torch.stft = _compat_stft
        return self

    def __exit__(self, *exc):
        torch.stft = self._orig


def download_datasets(cfg: dict) -> None:
    """Download MERP and Emo-Soundscapes automatically and check DEAM/MERGE availability."""
    paths = cfg["paths"]
    emo_dir = REPO_ROOT / paths.get("emo_soundscapes_raw_dir", "data/raw/emo_soundscapes")
    merp_dir = REPO_ROOT / paths.get("merp_raw_dir", "data/raw/merp")
    emo_dir.mkdir(parents=True, exist_ok=True)
    merp_dir.mkdir(parents=True, exist_ok=True)

    # 1. Emo-Soundscapes from Google Drive
    zip_path = emo_dir / "Emo-Soundscapes.zip"
    if zip_path.exists() and zip_path.stat().st_size > 1_000_000 and zip_path.read_bytes()[:2] == b"PK":
        print(f"Emo-Soundscapes.zip already present ({zip_path.stat().st_size / (1024**2):.1f} MB)")
    else:
        print("Downloading Emo-Soundscapes.zip...")
        sess = requests.Session()
        url = f"https://drive.usercontent.google.com/download?id={EMO_GDRIVE_ID}&export=download&confirm=t"
        resp = sess.get(url, stream=True, timeout=60)
        resp.raise_for_status()
        if "text/html" in resp.headers.get("Content-Type", "").lower():
            html = resp.text
            action_m = re.search(r'action="([^"]+)"', html)
            inputs = dict(re.findall(r'<input[^>]+name="([^"]+)"[^>]+value="([^"]*)"', html))
            resp = sess.get(action_m.group(1) if action_m else url, params=inputs, stream=True, timeout=60)
            resp.raise_for_status()
        with zip_path.open("wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
        assert zip_path.read_bytes()[:2] == b"PK", "Emo-Soundscapes download is not a valid ZIP archive."

    with zipfile.ZipFile(zip_path, "r") as zf:
        members = zf.namelist()
        if not (emo_dir / members[0]).exists():
            zf.extractall(emo_dir)
            print(f"Extracted {len(members)} entries into {emo_dir}")
        else:
            print(f"Emo-Soundscapes already extracted ({len(members)} entries)")

    # 2. MERP from Hugging Face
    print(f"Downloading {MERP_HF_REPO} -> {merp_dir}...")
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
    snapshot_download(repo_id=MERP_HF_REPO, repo_type="dataset", local_dir=str(merp_dir), max_workers=2)
    print(f"MERP ready at {merp_dir}")

    # 3. Verify manual archives (DEAM & MERGE Balanced)
    deam_dir = REPO_ROOT / paths["deam_raw_dir"]
    merge_dir = REPO_ROOT / paths["merge_raw_dir"]
    if not deam_dir.exists() or not any(deam_dir.rglob("*.mp3")):
        print(f"[Action Required] DEAM audio not found under {deam_dir}. Download DEAM_audio.zip + DEAM_Annotations.zip from CVML UNIGE.")
    if not merge_dir.exists() or not any(merge_dir.rglob("*.mp3")):
        print(f"[Action Required] MERGE Balanced not found under {merge_dir}. Download from Zenodo Record 13939205.")


def _collect_raw_candidates(cfg: dict) -> pd.DataFrame:
    """Collect all 10s candidate clips across DEAM, MERGE, MERP, and Emo-Soundscapes."""
    paths = cfg["paths"]
    audio_cfg = cfg["audio"]
    clip_sec = float(audio_cfg["clip_seconds"])
    dyn_start = float(audio_cfg["deam_dynamic_start_sec"])
    max_clips = int(audio_cfg["max_clips_per_track"])
    q_thresh = float(cfg["labels"]["quadrant_threshold"])

    all_clips = (
        ext.load_deam_clips(REPO_ROOT / paths["deam_raw_dir"], clip_sec, dyn_start, max_clips)
        + ext.load_merge_clips(REPO_ROOT / paths["merge_raw_dir"], clip_sec, max_clips)
        + ext.load_merp_clips(REPO_ROOT / paths.get("merp_raw_dir", "data/raw/merp"), clip_sec, max_clips=None)
        + ext.load_emo_soundscapes_clips(REPO_ROOT / paths.get("emo_soundscapes_raw_dir", "data/raw/emo_soundscapes"))
    )

    df = pd.DataFrame([
        {
            "dataset": c.dataset,
            "track_id": str(c.track_id),
            "audio_path": str(c.audio_path.relative_to(REPO_ROOT)),
            "audio_type": c.audio_type,
            "start_sec": round(float(c.start_sec), 3),
            "duration_sec": float(c.duration_sec),
            "valence": round(float(c.valence), 4),
            "arousal": round(float(c.arousal), 4),
            "quadrant": ext.assign_quadrant(c.valence, c.arousal, q_thresh),
            "sub_type": "music" if c.dataset != "emo_soundscapes" else f"sound_{c.audio_type}",
        }
        for c in all_clips
    ])
    return df


def _lyric_word_count(txt: str) -> int:
    if not isinstance(txt, str) or not txt.strip():
        return 0
    low = txt.strip().lower()
    if low in {"thank you", "thank you.", "thanks for watching.", "you", "bye.", "okay.", "oh, oh, oh."}:
        return 0
    words = re.findall(r"[^\W\d_]{2,}", low)
    uniq = set(words)
    if len(uniq) == 1 and next(iter(uniq)) in {"la", "oh", "ooh", "ah", "aah", "na", "da", "hmm", "hm", "mm", "uh", "hey", "yeah"}:
        return 0
    if len(words) == 1 and words[0] in HALLUC_1WORD:
        return 0
    return len(words)


def run_nonvocal_audit(cfg: dict, force: bool = False) -> Path:
    """Run two-stage AudioSet (PaSST+EfficientAT) + HDEMUCS + Whisper audit to produce week2_nonvocal_scores.csv."""
    out_csv = REPO_ROOT / cfg["paths"]["processed_dir"] / "week2_nonvocal_scores.csv"
    if out_csv.exists() and not force:
        print(f"Found existing non-vocal audit CSV -> {out_csv} (pass --force-audit to recompute).")
        return out_csv

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = _collect_raw_candidates(cfg)
    print(f"Stage 1 AudioSet vocal audit on {len(df)} candidate clips ({device})...")

    eat_repo = Path.home() / ".cache" / "emo_music_nonvocal_v1" / "EfficientAT"
    if not eat_repo.exists():
        eat_repo.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", EFFICIENTAT_REPO_URL, str(eat_repo)], check=True)
    if str(eat_repo) not in sys.path:
        sys.path.insert(0, str(eat_repo))

    prev_cwd = os.getcwd()
    try:
        os.chdir(eat_repo)
        from models.mn.model import get_model as get_mobilenet
        from models.preprocess import AugmentMelSTFT
        from helpers.utils import NAME_TO_WIDTH

        with contextlib.redirect_stdout(io.StringIO()):
            eat_mel = AugmentMelSTFT(n_mels=128, sr=32000, win_length=800, hopsize=320, n_fft=1024, freqm=0, timem=0).to(device).eval()
            eat_model = get_mobilenet(width_mult=NAME_TO_WIDTH("mn10_as"), pretrained_name="mn10_as").to(device).eval()
    finally:
        os.chdir(prev_cwd)

    from hear21passt.base import get_basic_model
    import hear21passt.models.passt as passt_mod

    with contextlib.redirect_stdout(io.StringIO()), _PatchSTFTCompat():
        passt_model = get_basic_model(mode="logits").to(device).eval()
    passt_mod.first_RUN = False

    n = len(df)
    eat_v = np.zeros(n, dtype=np.float32)
    passt_v = np.zeros(n, dtype=np.float32)
    rms_vals = np.zeros(n, dtype=np.float32)
    vocal_idxs = sorted(set(SPEECH_IDXS + SINGING_IDXS))
    sr = 32000

    for dur_val in sorted(df["duration_sec"].unique()):
        t_samples = int(round(dur_val * sr))
        sub = df[df["duration_sec"] == dur_val]
        buf_idx, buf_wav = [], []

        def _flush_s1():
            if not buf_idx:
                return
            wt = torch.from_numpy(np.stack(buf_wav, axis=0)).to(device)
            with torch.inference_mode(), _PatchSTFTCompat():
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                    ep = torch.sigmoid(eat_model(eat_mel(wt).unsqueeze(1))[0].float()).cpu().numpy()
                    pp = torch.sigmoid(passt_model(wt).float()).cpu().numpy()
            idx_a = np.asarray(buf_idx, dtype=np.int64)
            eat_v[idx_a] = ep[:, vocal_idxs].max(axis=1)
            passt_v[idx_a] = pp[:, vocal_idxs].max(axis=1)
            buf_idx.clear()
            buf_wav.clear()

        for audio_rel, grp in tqdm(sub.reset_index().groupby("audio_path", sort=False), total=sub["audio_path"].nunique(), desc=f"AudioSet ({dur_val:.0f}s)"):
            y_full, _ = librosa.load(REPO_ROOT / audio_rel, sr=sr, mono=True)
            for r in grp.itertuples(index=False):
                s0 = int(round(float(r.start_sec) * sr))
                clip = y_full[s0 : s0 + t_samples]
                if len(clip) < t_samples:
                    clip = np.pad(clip, (0, t_samples - len(clip)))
                rms_vals[int(r.index)] = float(np.sqrt(np.mean(clip ** 2)))
                buf_idx.append(int(r.index))
                buf_wav.append(clip.astype(np.float32))
                if len(buf_wav) >= 32:
                    _flush_s1()
        _flush_s1()

    del eat_model, eat_mel, passt_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    df["rms"] = rms_vals
    df["eat_vocal"] = eat_v
    df["passt_vocal"] = passt_v
    df["max_vocal_prob"] = np.maximum(eat_v, passt_v)

    # Exclude explicitly vocal-tagged MERGE tracks & AudioSet vocal music
    m_meta = pd.read_csv(REPO_ROOT / cfg["paths"]["merge_raw_dir"] / "MERGE_Audio_Balanced" / "merge_audio_balanced_metadata.csv")
    m_col = "Song" if str(df[df["dataset"] == "merge"]["track_id"].iloc[0]) in set(m_meta["Song"].astype(str)) else "AllMusic Id"
    m_sub = m_meta[[m_col, "Genres", "Styles"]].drop_duplicates(subset=[m_col]).copy()
    m_sub["gs"] = (m_sub["Genres"].fillna("") + " " + m_sub["Styles"].fillna("")).str.lower()
    vocal_tagged = set(m_sub[m_sub["gs"].str.contains("vocal|rap|spoken|singer|opera|choral", na=False)][m_col].astype(str))

    keep_mask = (df["rms"] >= 1e-4) & (
        df["dataset"].isin(["deam", "merp", "emo_soundscapes"])
        | ((df["dataset"] == "merge") & (~df["track_id"].astype(str).isin(vocal_tagged)) & (df["max_vocal_prob"] < 0.10))
    )
    cand = df[keep_mask].copy().reset_index(drop=True)
    cand["voc_ratio"] = 0.0
    cand["voc_rms"] = 0.0
    cand["whisper_txt"] = ""

    print(f"Stage 2 HDEMUCS + Whisper lyrics audit on {len(cand)} candidates...")
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    bundle = torchaudio.pipelines.HDEMUCS_HIGH_MUSDB
    demucs = bundle.get_model().to(device).eval()
    dsr = bundle.sample_rate
    w_proc = AutoProcessor.from_pretrained("openai/whisper-base")
    w_dtype = torch.float16 if device.type == "cuda" else torch.float32
    w_model = AutoModelForSpeechSeq2Seq.from_pretrained("openai/whisper-base", torch_dtype=w_dtype).to(device).eval()
    resamp_16k = torchaudio.transforms.Resample(dsr, 16000).to(device)
    resamp_cache = {}

    # Emo-Soundscapes: direct Whisper transcription check
    es_rows = cand[cand["dataset"] == "emo_soundscapes"]
    for s0 in tqdm(range(0, len(es_rows), 16), desc="Whisper (Soundscapes)"):
        chunk = es_rows.iloc[s0 : s0 + 16]
        w_list = [librosa.load(REPO_ROOT / p, sr=16000, mono=True)[0].astype(np.float32) for p in chunk["audio_path"]]
        inp = w_proc(w_list, sampling_rate=16000, return_tensors="pt", padding="max_length").to(device, dtype=w_dtype)
        with torch.inference_mode():
            dec = w_proc.batch_decode(w_model.generate(**inp, max_new_tokens=20), skip_special_tokens=True)
        for ridx, txt in zip(chunk.index, dec):
            cand.at[ridx, "whisper_txt"] = txt.strip()

    # Music clips: HDEMUCS vocal separation + Whisper on non-silent vocal stems
    samp44 = int(round(10.0 * dsr))
    buf_idx, buf_wav = [], []

    def _flush_music():
        if not buf_idx:
            return
        wt = torch.stack(buf_wav, dim=0)
        with torch.inference_mode():
            ref = wt.mean(dim=1, keepdim=True)
            mu, sd = ref.mean(dim=-1, keepdim=True), ref.std(dim=-1, keepdim=True) + 1e-8
            stems = demucs((wt - mu) / sd) * sd[:, None] + mu[:, None]
            voc = stems[:, 3]
            tot_rms = torch.sqrt((wt ** 2).mean(dim=(1, 2))).cpu().numpy()
            voc_rms = torch.sqrt((voc ** 2).mean(dim=(1, 2))).cpu().numpy()
            voc_ratio = voc_rms / np.maximum(tot_rms, 1e-8)
            need_w = np.flatnonzero((voc_ratio >= 0.06) & (voc_rms >= 0.004))
            txts = [""] * len(buf_idx)
            if len(need_w) > 0:
                vm16 = resamp_16k(voc[need_w].mean(dim=1)).cpu().numpy()
                inp = w_proc([vm16[j] for j in range(len(need_w))], sampling_rate=16000, return_tensors="pt", padding="max_length").to(device, dtype=w_dtype)
                dec = w_proc.batch_decode(w_model.generate(**inp, max_new_tokens=20), skip_special_tokens=True)
                for j, k in enumerate(need_w):
                    txts[k] = dec[j].strip()
        for pos, ridx in enumerate(buf_idx):
            cand.at[ridx, "voc_ratio"] = float(voc_ratio[pos])
            cand.at[ridx, "voc_rms"] = float(voc_rms[pos])
            cand.at[ridx, "whisper_txt"] = txts[pos]
        buf_idx.clear()
        buf_wav.clear()

    music_groups = list(cand[cand["dataset"] != "emo_soundscapes"].groupby("audio_path", sort=False))
    for audio_rel, grp in tqdm(music_groups, desc="HDEMUCS+Whisper (Music)"):
        y_full, orig_sr = librosa.load(REPO_ROOT / audio_rel, sr=None, mono=False)
        yt = torch.from_numpy(np.asarray(y_full, dtype=np.float32)).to(device)
        yt = yt.unsqueeze(0).repeat(2, 1) if yt.ndim == 1 else (yt.repeat(2, 1) if yt.shape[0] == 1 else yt[:2])
        if orig_sr != dsr:
            if orig_sr not in resamp_cache:
                resamp_cache[orig_sr] = torchaudio.transforms.Resample(orig_sr, dsr).to(device)
            yt = resamp_cache[orig_sr](yt)
        for r in grp.itertuples():
            s0 = int(round(float(r.start_sec) * dsr))
            clip = yt[:, s0 : s0 + samp44]
            if clip.shape[1] < samp44:
                clip = torch.nn.functional.pad(clip, (0, samp44 - clip.shape[1]))
            buf_idx.append(r.Index)
            buf_wav.append(clip)
            if len(buf_wav) >= 8:
                _flush_music()
    _flush_music()

    cand["lyric_words"] = cand["whisper_txt"].apply(_lyric_word_count)
    is_es = cand["dataset"] == "emo_soundscapes"
    cand["is_ultra_pure"] = (
        (is_es & (cand["max_vocal_prob"] < 0.05) & (cand["lyric_words"] == 0) & (cand["rms"] >= 1e-4))
        | (~is_es & ((cand["voc_ratio"] < 0.05) | (cand["voc_rms"] < 0.003)) & (cand["max_vocal_prob"] < 0.10) & (cand["rms"] >= 1e-4))
    )

    cols = [
        "dataset", "track_id", "start_sec", "duration_sec", "sub_type",
        "rms", "eat_vocal", "passt_vocal", "max_vocal_prob",
        "voc_ratio", "voc_rms", "lyric_words", "whisper_txt", "is_ultra_pure",
    ]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    cand[cols].to_csv(out_csv, index=False)
    print(f"Saved {len(cand)} audited rows ({int(cand['is_ultra_pure'].sum())} ultra-pure) -> {out_csv}")
    return out_csv


def build_balanced_splits(cfg: dict) -> Path:
    """Filter raw candidates with week2_nonvocal_scores.csv, balance 4 quadrants, and write zero-leakage splits."""
    paths = cfg["paths"]
    seed = int(cfg["seed"])
    scores_path = REPO_ROOT / paths["processed_dir"] / "week2_nonvocal_scores.csv"
    if not scores_path.exists():
        raise FileNotFoundError(f"Missing {scores_path}. Run with --audit-nonvocal first.")

    raw_df = _collect_raw_candidates(cfg)
    scores_df = pd.read_csv(scores_path)
    scores_df["track_id"] = scores_df["track_id"].astype(str)
    scores_df["start_sec"] = scores_df["start_sec"].astype(float).round(3)

    merged_df = raw_df.merge(
        scores_df[["dataset", "track_id", "start_sec", "rms", "max_vocal_prob", "voc_ratio", "voc_rms", "lyric_words", "is_ultra_pure"]],
        on=["dataset", "track_id", "start_sec"],
        how="left",
    )
    merged_df["is_ultra_pure"] = merged_df["is_ultra_pure"].fillna(False).astype(bool)
    pure_df = merged_df[merged_df["is_ultra_pure"]].copy().reset_index(drop=True)

    merge_genre_map = ext.load_merge_genre_map(REPO_ROOT / paths["merge_raw_dir"])

    def _category(row):
        if row["dataset"] == "merge":
            return merge_genre_map.get(str(row["track_id"]), "Other")
        if row["dataset"] == "deam":
            return "DEAM_Instrumental"
        if row["dataset"] == "merp":
            return "MERP_FMA_Instrumental"
        return str(row["audio_type"])

    pure_df["primary_genre"] = pure_df.apply(_category, axis=1)

    def _rr_pick(pool_df: pd.DataFrame, n_needed: int) -> pd.DataFrame:
        buckets = {k: grp.index.tolist() for k, grp in pool_df.groupby(["dataset", "primary_genre"], sort=True)}
        picked, keys, idx = [], sorted(buckets.keys()), 0
        while len(picked) < n_needed and any(buckets.values()):
            k = keys[idx % len(keys)]
            if buckets[k]:
                picked.append(buckets[k].pop(0))
            idx += 1
        return pool_df.loc[picked]

    target_per_q = int(pure_df["quadrant"].value_counts().min())
    parts = []
    for _, q_df in pure_df.groupby("quadrant"):
        q_shuf = q_df.sample(frac=1.0, random_state=seed)
        if len(q_shuf) <= target_per_q:
            parts.append(q_shuf)
            continue
        p1 = q_shuf.drop_duplicates(subset=["dataset", "track_id"], keep="first")
        if len(p1) >= target_per_q:
            parts.append(_rr_pick(p1, target_per_q))
        else:
            rem = q_shuf.drop(index=p1.index)
            parts.append(pd.concat([p1, _rr_pick(rem, target_per_q - len(p1))]))

    bal_df = pd.concat(parts, ignore_index=True)

    # Track-grouped 70 / 15 / 15 split
    rng = np.random.default_rng(seed)
    bal_df["song_uid"] = bal_df["dataset"] + "::" + bal_df["track_id"]
    song_meta = bal_df.groupby("song_uid").agg(
        dataset=("dataset", "first"),
        dom_quadrant=("quadrant", lambda s: s.mode().iloc[0]),
        primary_genre=("primary_genre", "first"),
    ).reset_index()

    _, val_ratio, test_ratio = cfg["splits"]["train_val_test"]
    song_split = {}
    for _, grp in song_meta.groupby(["dataset", "dom_quadrant", "primary_genre"]):
        uids = grp["song_uid"].to_numpy().copy()
        rng.shuffle(uids)
        n = len(uids)
        if n == 1:
            song_split[uids[0]] = "train"
            continue
        n_val = max(1, int(round(n * val_ratio))) if n >= 5 else (1 if n >= 3 else 0)
        n_test = max(1, int(round(n * test_ratio))) if n >= 5 else (1 if n >= 4 else 0)
        n_tr = n - n_val - n_test
        for u in uids[:n_tr]:
            song_split[u] = "train"
        for u in uids[n_tr : n_tr + n_val]:
            song_split[u] = "val"
        for u in uids[n_tr + n_val :]:
            song_split[u] = "test"

    bal_df["split"] = bal_df["song_uid"].map(song_split)
    tr_s = set(bal_df.loc[bal_df["split"] == "train", "song_uid"])
    va_s = set(bal_df.loc[bal_df["split"] == "val", "song_uid"])
    te_s = set(bal_df.loc[bal_df["split"] == "test", "song_uid"])
    assert len(tr_s & va_s) == 0 and len(tr_s & te_s) == 0 and len(va_s & te_s) == 0

    out_csv = REPO_ROOT / paths["processed_dir"] / "week2_balanced_clips.csv"
    bal_df.drop(columns=["song_uid"]).to_csv(out_csv, index=False)
    print(f"Balanced {len(bal_df)} clips ({target_per_q}/quadrant) | Splits train={len(tr_s)}, val={len(va_s)}, test={len(te_s)} tracks -> {out_csv}")
    return out_csv


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Week 2 non-vocal dataset & splits.")
    parser.add_argument("--download", action="store_true", help="Download MERP & Emo-Soundscapes and verify DEAM/MERGE.")
    parser.add_argument("--audit-nonvocal", action="store_true", help="Run AudioSet + HDEMUCS + Whisper purity audit.")
    parser.add_argument("--force-audit", action="store_true", help="Recompute week2_nonvocal_scores.csv even if present.")
    parser.add_argument("--build-splits", action="store_true", help="Build week2_balanced_clips.csv from scores + raw data.")
    parser.add_argument("--all", action="store_true", help="Run download -> audit -> balanced splits sequentially.")
    args = parser.parse_args()

    cfg = ext.load_config()
    if not any([args.download, args.audit_nonvocal, args.build_splits, args.all]):
        args.build_splits = True

    if args.all or args.download:
        download_datasets(cfg)
    if args.all or args.audit_nonvocal:
        run_nonvocal_audit(cfg, force=args.force_audit)
    if args.all or args.build_splits:
        build_balanced_splits(cfg)


if __name__ == "__main__":
    main()
