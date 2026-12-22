"""Week 1 Milestone: Extract Mel-spectrograms paired with standardized [-1, 1] VA labels and visualize emotions."""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]
AUDIO_EXTENSIONS = {".mp3", ".wav", ".flac", ".ogg", ".m4a"}


@dataclass
class ClipSpec:
    dataset: str
    track_id: str
    audio_path: Path
    audio_type: str
    start_sec: float
    duration_sec: float
    valence: float
    arousal: float


def load_config(config_path: Path | None = None) -> dict:
    """Load YAML configuration relative to repository root."""
    path = config_path or (REPO_ROOT / "configs" / "default.yaml")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def collect_audio_map(root: Path) -> dict[str, Path]:
    """Map audio file stems (and relative stems) to file paths."""
    if not root.exists():
        return {}
    mapping: dict[str, Path] = {}
    for p in root.rglob("*"):
        if (
            p.is_file()
            and p.suffix.lower() in AUDIO_EXTENSIONS
            and "__MACOSX" not in p.parts
            and not p.name.startswith("._")
        ):
            mapping[p.stem] = p
    return mapping


def normalize_to_unit_range(values: np.ndarray | float, min_val: float, max_val: float) -> np.ndarray | float:
    """Linearly rescale values from [min_val, max_val] to [-1.0, 1.0]."""
    scaled = 2.0 * (values - min_val) / (max_val - min_val) - 1.0
    return np.clip(scaled, -1.0, 1.0)


def auto_normalize_series(series: pd.Series) -> pd.Series:
    """Infer scale ([0,1], [-1,1], or [1,9]) from observed min/max and map to [-1, 1]."""
    vmin, vmax = float(series.min()), float(series.max())
    if vmin >= -1.05 and vmax <= 1.05:
        if vmin >= -0.01:
            return pd.Series(normalize_to_unit_range(series.to_numpy(dtype=float), 0.0, 1.0), index=series.index)
        return series.clip(-1.0, 1.0)
    if vmin >= 0.9 and vmax <= 9.1:
        return pd.Series(normalize_to_unit_range(series.to_numpy(dtype=float), 1.0, 9.0), index=series.index)
    return pd.Series(normalize_to_unit_range(series.to_numpy(dtype=float), vmin, vmax), index=series.index)


def assign_quadrant(valence: float, arousal: float, threshold: float = 0.0) -> str:
    """Map continuous VA coordinates to Russell's four emotion quadrants."""
    if arousal >= threshold and valence >= threshold:
        return "Q1_Happy_Excited"
    if arousal >= threshold and valence < threshold:
        return "Q2_Angry_Tense"
    if arousal < threshold and valence < threshold:
        return "Q3_Sad_Melancholic"
    return "Q4_Calm_Peaceful"


def find_col(columns: list[str], candidates: list[str]) -> str | None:
    """Find first column matching candidate substrings case-insensitively."""
    lower_map = {c.lower().strip(): c for c in columns}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    for cand in candidates:
        for low, orig in lower_map.items():
            if cand in low:
                return orig
    return None


def _parse_deam_dynamic_cols(df: pd.DataFrame) -> tuple[pd.DataFrame, list[tuple[float, str]]]:
    """Return indexed dataframe and sorted (time_sec, col_name) pairs from DEAM dynamic CSV."""
    df.columns = [str(c).strip() for c in df.columns]
    id_col = find_col(df.columns.tolist(), ["song_id"])
    if id_col is None:
        return pd.DataFrame(), []
    df = df.set_index(id_col)
    time_cols: list[tuple[float, str]] = []
    for col in df.columns:
        m = re.search(r"(\d+)\s*ms", col)
        if m:
            time_cols.append((int(m.group(1)) / 1000.0, col))
    time_cols.sort(key=lambda x: x[0])
    return df, time_cols


def load_deam_clips(deam_dir: Path, clip_sec: float, dyn_start: float, max_clips: int) -> list[ClipSpec]:
    """Load DEAM clips using dynamic 2Hz labels from 15s+ when available, else static labels."""
    if not deam_dir.exists():
        return []
    audio_map = collect_audio_map(deam_dir)
    if not audio_map:
        return []

    static_dfs = []
    for p in deam_dir.rglob("static_annotations*.csv"):
        df = pd.read_csv(p)
        df.columns = [str(c).strip() for c in df.columns]
        static_dfs.append(df)
    if not static_dfs:
        return []

    static_df = pd.concat(static_dfs, ignore_index=True)
    id_col = find_col(static_df.columns.tolist(), ["song_id"])
    v_col = find_col(static_df.columns.tolist(), ["valence_mean", "valence"])
    a_col = find_col(static_df.columns.tolist(), ["arousal_mean", "arousal"])
    if not (id_col and v_col and a_col):
        return []

    static_df = static_df[[id_col, v_col, a_col]].dropna().drop_duplicates(subset=[id_col])
    static_df[id_col] = static_df[id_col].astype(int)
    static_df["v_norm"] = normalize_to_unit_range(static_df[v_col].to_numpy(dtype=float), 1.0, 9.0)
    static_df["a_norm"] = normalize_to_unit_range(static_df[a_col].to_numpy(dtype=float), 1.0, 9.0)
    static_lookup = static_df.set_index(id_col)[["v_norm", "a_norm"]].to_dict("index")

    arousal_csv = next(deam_dir.rglob("arousal.csv"), None)
    valence_csv = next(deam_dir.rglob("valence.csv"), None)
    dyn_a_df, dyn_a_cols = _parse_deam_dynamic_cols(pd.read_csv(arousal_csv)) if arousal_csv else (pd.DataFrame(), [])
    dyn_v_df, dyn_v_cols = _parse_deam_dynamic_cols(pd.read_csv(valence_csv)) if valence_csv else (pd.DataFrame(), [])

    clips: list[ClipSpec] = []
    for stem, audio_path in audio_map.items():
        try:
            song_id = int(stem)
        except ValueError:
            continue
        if song_id not in static_lookup:
            continue

        try:
            total_dur = float(librosa.get_duration(path=str(audio_path)))
        except Exception:
            continue

        has_dyn = (
            not dyn_a_df.empty
            and not dyn_v_df.empty
            and song_id in dyn_a_df.index
            and song_id in dyn_v_df.index
            and total_dur >= dyn_start + clip_sec
        )

        if has_dyn:
            a_row = dyn_a_df.loc[song_id]
            v_row = dyn_v_df.loc[song_id]
            start = dyn_start
            count = 0
            while start + clip_sec <= total_dur and count < max_clips:
                end = start + clip_sec
                a_vals = [float(a_row[c]) for t, c in dyn_a_cols if start <= t < end and pd.notna(a_row[c])]
                v_vals = [float(v_row[c]) for t, c in dyn_v_cols if start <= t < end and pd.notna(v_row[c])]
                if a_vals and v_vals:
                    clips.append(
                        ClipSpec(
                            dataset="deam",
                            track_id=str(song_id),
                            audio_path=audio_path,
                            audio_type="mixed_multi_genre",
                            start_sec=start,
                            duration_sec=clip_sec,
                            valence=float(np.clip(np.mean(v_vals), -1.0, 1.0)),
                            arousal=float(np.clip(np.mean(a_vals), -1.0, 1.0)),
                        )
                    )
                    count += 1
                start += clip_sec
        elif total_dur >= clip_sec:
            va = static_lookup[song_id]
            clips.append(
                ClipSpec(
                    dataset="deam",
                    track_id=str(song_id),
                    audio_path=audio_path,
                    audio_type="mixed_multi_genre",
                    start_sec=0.0,
                    duration_sec=clip_sec,
                    valence=float(va["v_norm"]),
                    arousal=float(va["a_norm"]),
                )
            )
    return clips


def load_pmemo_clips(pmemo_dir: Path, clip_sec: float, max_clips: int) -> list[ClipSpec]:
    """Load PMEmo pop chorus tracks with normalized [-1, 1] VA labels."""
    if not pmemo_dir.exists():
        return []
    audio_map = collect_audio_map(pmemo_dir)
    if not audio_map:
        return []

    static_csv = next(pmemo_dir.rglob("*static*annotation*.csv"), None)
    if static_csv is None:
        return []

    df = pd.read_csv(static_csv)
    df.columns = [str(c).strip() for c in df.columns]
    id_col = find_col(df.columns.tolist(), ["musicid", "music_id", "song_id", "id"])
    v_col = find_col(df.columns.tolist(), ["valence(mean)", "valence_mean", "valence"])
    a_col = find_col(df.columns.tolist(), ["arousal(mean)", "arousal_mean", "arousal"])
    if not (id_col and v_col and a_col):
        return []

    sub = df[[id_col, v_col, a_col]].dropna().drop_duplicates(subset=[id_col])
    sub["v_norm"] = auto_normalize_series(sub[v_col].astype(float))
    sub["a_norm"] = auto_normalize_series(sub[a_col].astype(float))
    lookup = {
        str(int(row[id_col])) if isinstance(row[id_col], (int, float, np.integer, np.floating)) else str(row[id_col]): (
            float(row["v_norm"]),
            float(row["a_norm"]),
        )
        for _, row in sub.iterrows()
    }

    clips: list[ClipSpec] = []
    for stem, audio_path in audio_map.items():
        if stem not in lookup:
            continue
        try:
            total_dur = float(librosa.get_duration(path=str(audio_path)))
        except Exception:
            continue
        valence, arousal = lookup[stem]
        start = 0.0
        count = 0
        while start + clip_sec <= total_dur and count < max_clips:
            clips.append(
                ClipSpec(
                    dataset="pmemo",
                    track_id=stem,
                    audio_path=audio_path,
                    audio_type="vocal_pop_chorus",
                    start_sec=start,
                    duration_sec=clip_sec,
                    valence=valence,
                    arousal=arousal,
                )
            )
            start += clip_sec
            count += 1
    return clips


def load_merge_clips(merge_dir: Path, clip_sec: float, max_clips: int) -> list[ClipSpec]:
    """Load MERGE Audio Balanced tracks with normalized [-1, 1] VA labels."""
    if not merge_dir.exists():
        return []
    audio_map = collect_audio_map(merge_dir)
    if not audio_map:
        return []

    av_csv = next(merge_dir.rglob("*av_values*.csv"), None)
    if av_csv is None:
        return []

    df = pd.read_csv(av_csv)
    df.columns = [str(c).strip() for c in df.columns]
    id_col = find_col(df.columns.tolist(), ["song", "song_id", "id"])
    v_col = find_col(df.columns.tolist(), ["valence"])
    a_col = find_col(df.columns.tolist(), ["arousal"])
    if not (id_col and v_col and a_col):
        return []

    sub = df[[id_col, v_col, a_col]].dropna().drop_duplicates(subset=[id_col]).copy()
    sub["v_norm"] = auto_normalize_series(sub[v_col].astype(float))
    sub["a_norm"] = auto_normalize_series(sub[a_col].astype(float))
    lookup = {
        str(row[id_col]).strip(): (float(row["v_norm"]), float(row["a_norm"]))
        for _, row in sub.iterrows()
    }

    clips: list[ClipSpec] = []
    for stem, audio_path in audio_map.items():
        if stem not in lookup:
            continue
        try:
            total_dur = float(librosa.get_duration(path=str(audio_path)))
        except Exception:
            continue
        valence, arousal = lookup[stem]
        start = 0.0
        count = 0
        while start + clip_sec <= total_dur and count < max_clips:
            clips.append(
                ClipSpec(
                    dataset="merge",
                    track_id=stem,
                    audio_path=audio_path,
                    audio_type="multi_genre_commercial",
                    start_sec=start,
                    duration_sec=clip_sec,
                    valence=valence,
                    arousal=arousal,
                )
            )
            start += clip_sec
            count += 1
    return clips


def load_audio_segment(
    audio_path: Path,
    sr: int,
    start_sec: float = 0.0,
    target_sec: float = 10.0,
    mono: bool = True,
    loop_crossfade_sec: float = 0.10,
) -> np.ndarray:
    """Load an audio segment and seamlessly crossfade-loop shorter clips (e.g. 6s -> 10s) to exact target length."""
    target_samples = int(round(target_sec * sr))
    y, _ = librosa.load(str(audio_path), sr=sr, mono=mono, offset=float(start_sec), duration=float(target_sec))
    y = np.asarray(y, dtype=np.float32)
    if len(y) == 0:
        return np.zeros(target_samples, dtype=np.float32)
    if len(y) >= target_samples:
        return y[:target_samples]

    xf = min(int(round(loop_crossfade_sec * sr)), max(1, len(y) // 4))
    if len(y) <= 2 * xf or xf < 4:
        reps = int(np.ceil(target_samples / len(y)))
        return np.tile(y, reps)[:target_samples]

    out = y.copy()
    while len(out) < target_samples:
        fade_out = np.linspace(1.0, 0.0, xf, dtype=np.float32)
        fade_in = 1.0 - fade_out
        out[-xf:] = out[-xf:] * fade_out + y[:xf] * fade_in
        out = np.concatenate([out, y[xf:]])
    return out[:target_samples]


def load_merge_genre_map(merge_dir: Path) -> dict[str, str]:
    """Map both MERGE Song IDs and AllMusic IDs to their primary genre string."""
    meta_csv = next(merge_dir.rglob("*metadata*.csv"), None) if merge_dir.exists() else None
    if meta_csv is None:
        return {}
    m_df = pd.read_csv(meta_csv)
    genre_lookup: dict[str, str] = {}
    for _, r in m_df.iterrows():
        g_raw = str(r.get("Genres", "")).strip()
        primary = g_raw.split(",")[0].strip() if g_raw and g_raw.lower() != "nan" else "Other"
        for col in ("Song", "AllMusic Id"):
            val = str(r.get(col, "")).strip()
            if val and val.lower() != "nan":
                genre_lookup[val] = primary
    return genre_lookup


def load_merp_clips(merp_dir: Path, clip_sec: float, max_clips: int | None = None) -> list[ClipSpec]:
    """Load non-DEAM MERP FMA songs using 2Hz filtered annotations starting at 15.0s."""
    ann_path = merp_dir / "annotations_filtered.parquet"
    audio_dir = merp_dir / "audio"
    if not (ann_path.exists() and audio_dir.exists()):
        return []

    ann = pd.read_parquet(ann_path)
    step_frames = int(round(clip_sec * 2.0))
    clips: list[ClipSpec] = []
    for sid, grp in ann.groupby("song_id"):
        if str(sid).lower().startswith("deam"):
            continue
        wav_path = audio_dir / f"{sid}.wav"
        if not wav_path.exists():
            continue
        v_mean = np.stack(grp["valence"].to_list(), axis=0).mean(axis=0)
        a_mean = np.stack(grp["arousal"].to_list(), axis=0).mean(axis=0)
        count = 0
        for i0 in range(0, len(v_mean) - step_frames + 1, step_frames):
            if max_clips is not None and count >= max_clips:
                break
            clips.append(
                ClipSpec(
                    dataset="merp",
                    track_id=str(sid),
                    audio_path=wav_path,
                    audio_type="fma_full_song",
                    start_sec=float(15.0 + i0 * 0.5),
                    duration_sec=float(clip_sec),
                    valence=float(np.clip(np.mean(v_mean[i0 : i0 + step_frames]), -1.0, 1.0)),
                    arousal=float(np.clip(np.mean(a_mean[i0 : i0 + step_frames]), -1.0, 1.0)),
                )
            )
            count += 1
    return clips


def load_emo_soundscapes_clips(es_dir: Path, native_sec: float = 6.0) -> list[ClipSpec]:
    """Load Emo-Soundscapes 6.0s clips paired with normalized [-1, 1] VA ratings."""
    if not es_dir.exists():
        return []
    val_csv = next(es_dir.rglob("Emo-Soundscapes-Ratings/Valence.csv"), None)
    aro_csv = next(es_dir.rglob("Emo-Soundscapes-Ratings/Arousal.csv"), None)
    audio_root = next(es_dir.rglob("Emo-Soundscapes-Audio"), None)
    if not (val_csv and aro_csv and audio_root):
        return []

    es_v = pd.read_csv(val_csv, header=None, names=["FileName", "valence"])
    es_a = pd.read_csv(aro_csv, header=None, names=["FileName", "arousal"])
    es_m = es_v.merge(es_a, on="FileName")
    es_files = {
        p.name: p
        for p in audio_root.rglob("*.wav")
        if "__MACOSX" not in p.parts
    }

    clips: list[ClipSpec] = []
    for row in es_m.itertuples(index=False):
        p = es_files.get(row.FileName)
        if p is None:
            continue
        clips.append(
            ClipSpec(
                dataset="emo_soundscapes",
                track_id=p.stem,
                audio_path=p,
                audio_type=f"soundscape_{p.parent.name}",
                start_sec=0.0,
                duration_sec=float(native_sec),
                valence=float(np.clip(row.valence, -1.0, 1.0)),
                arousal=float(np.clip(row.arousal, -1.0, 1.0)),
            )
        )
    return clips


def extract_and_save(clips: list[ClipSpec], cfg: dict, metadata_filename: str = "metadata.csv") -> pd.DataFrame:
    """Compute Mel-spectrograms for each clip, save .npy arrays, and return metadata DataFrame."""
    audio_cfg = cfg["audio"]
    sr = int(audio_cfg["sample_rate"])
    n_fft = int(audio_cfg["n_fft"])
    hop_length = int(audio_cfg["hop_length"])
    n_mels = int(audio_cfg["n_mels"])
    fmin = float(audio_cfg["fmin"])
    fmax = float(audio_cfg["fmax"])
    top_db = float(audio_cfg["top_db"])
    rms_floor = float(audio_cfg["rms_floor"])
    q_thresh = float(cfg["labels"]["quadrant_threshold"])

    spec_dir = REPO_ROOT / cfg["paths"]["processed_dir"] / "spectrograms"
    spec_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    for idx, clip in enumerate(tqdm(clips, desc="Extracting Mel-spectrograms")):
        try:
            y, _ = librosa.load(
                str(clip.audio_path),
                sr=sr,
                mono=bool(audio_cfg["mono"]),
                offset=clip.start_sec,
                duration=clip.duration_sec,
            )
        except Exception:
            continue

        if y.size == 0 or float(np.sqrt(np.mean(y**2))) < rms_floor:
            continue

        mel = librosa.feature.melspectrogram(
            y=y, sr=sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels, fmin=fmin, fmax=fmax
        )
        mel_db = librosa.power_to_db(mel, ref=np.max, top_db=top_db).astype(np.float32)

        rms_val = float(np.sqrt(np.mean(y**2)))
        centroid_hz = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=n_fft, hop_length=hop_length)))
        bandwidth_hz = float(np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr, n_fft=n_fft, hop_length=hop_length)))
        zcr_val = float(np.mean(librosa.feature.zero_crossing_rate(y=y, hop_length=hop_length)))

        filename = f"{clip.dataset}_{clip.track_id}_{int(clip.start_sec)}s.npy"
        out_path = spec_dir / filename
        np.save(out_path, mel_db)

        rows.append(
            {
                "sample_index": idx,
                "dataset": clip.dataset,
                "track_id": clip.track_id,
                "audio_type": clip.audio_type,
                "audio_path": str(clip.audio_path.relative_to(REPO_ROOT)),
                "start_sec": clip.start_sec,
                "duration_sec": clip.duration_sec,
                "valence": round(clip.valence, 4),
                "arousal": round(clip.arousal, 4),
                "quadrant": assign_quadrant(clip.valence, clip.arousal, q_thresh),
                "rms_energy": round(rms_val, 5),
                "spectral_centroid_hz": round(centroid_hz, 2),
                "spectral_bandwidth_hz": round(bandwidth_hz, 2),
                "zero_crossing_rate": round(zcr_val, 5),
                "spec_path": str(out_path.relative_to(REPO_ROOT)),
                "spec_shape": f"{mel_db.shape[0]}x{mel_db.shape[1]}",
            }
        )

    meta_df = pd.DataFrame(rows)
    meta_path = REPO_ROOT / cfg["paths"]["processed_dir"] / metadata_filename
    meta_df.to_csv(meta_path, index=False)
    print(f"\nSaved {len(meta_df)} spectrogram pairs -> {meta_path}")
    return meta_df


def sample_balanced_clips(clips: list[ClipSpec], max_clips: int, seed: int = 42, threshold: float = 0.0) -> list[ClipSpec]:
    """Sample clips evenly across (dataset, emotion quadrant) buckets for balanced exploration."""
    if max_clips >= len(clips):
        return clips

    rng = np.random.default_rng(seed)
    buckets: dict[tuple[str, str], list[ClipSpec]] = {}
    for clip in clips:
        key = (clip.dataset, assign_quadrant(clip.valence, clip.arousal, threshold))
        buckets.setdefault(key, []).append(clip)

    for bucket in buckets.values():
        rng.shuffle(bucket)

    selected: list[ClipSpec] = []
    keys = sorted(buckets.keys())
    idx = 0
    while len(selected) < max_clips and any(buckets.values()):
        k = keys[idx % len(keys)]
        if buckets[k]:
            selected.append(buckets[k].pop())
        idx += 1
    return selected


def plot_high_arousal_vs_calm(meta_df: pd.DataFrame, cfg: dict, out_dir: Path, show: bool = False) -> None:
    """Visualize waveform, STFT, and Mel-spectrogram for highest-arousal vs calmest clip."""
    if len(meta_df) < 2:
        return

    high_row = meta_df.sort_values("arousal", ascending=False).iloc[0]
    calm_row = meta_df.sort_values("arousal", ascending=True).iloc[0]

    audio_cfg = cfg["audio"]
    sr = int(audio_cfg["sample_rate"])
    n_fft = int(audio_cfg["n_fft"])
    hop_length = int(audio_cfg["hop_length"])
    n_mels = int(audio_cfg["n_mels"])
    top_db = float(audio_cfg["top_db"])

    fig, axes = plt.subplots(2, 3, figsize=(16, 8), constrained_layout=True)
    pairs = [
        ("High-Arousal Track", high_row, axes[0]),
        ("Calm / Low-Arousal Track", calm_row, axes[1]),
    ]

    for label, row, row_axes in pairs:
        y, _ = librosa.load(
            str(REPO_ROOT / row["audio_path"]),
            sr=sr,
            mono=True,
            offset=float(row["start_sec"]),
            duration=float(row["duration_sec"]),
        )
        stft_db = librosa.amplitude_to_db(np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length)), ref=np.max)
        mel_db = np.load(REPO_ROOT / row["spec_path"])

        title_meta = f"{label}\n[{row['dataset']} #{row['track_id']} | V={row['valence']:.2f}, A={row['arousal']:.2f}]"
        librosa.display.waveshow(y, sr=sr, ax=row_axes[0], color="#1f77b4" if "Calm" in label else "#d62728")
        row_axes[0].set_title(f"Waveform — {title_meta}", fontsize=10)
        row_axes[0].set_xlabel("Time (s)")

        img1 = librosa.display.specshow(
            stft_db, sr=sr, hop_length=hop_length, x_axis="time", y_axis="log", ax=row_axes[1], cmap="magma"
        )
        row_axes[1].set_title("STFT Log-Frequency Spectrogram", fontsize=10)
        fig.colorbar(img1, ax=row_axes[1], format="%+2.0f dB")

        img2 = librosa.display.specshow(
            mel_db,
            sr=sr,
            hop_length=hop_length,
            x_axis="time",
            y_axis="mel",
            fmin=float(audio_cfg["fmin"]),
            fmax=float(audio_cfg["fmax"]),
            ax=row_axes[2],
            cmap="viridis",
            vmin=-top_db,
            vmax=0.0,
        )
        row_axes[2].set_title(f"Mel-Spectrogram ({n_mels} mels)", fontsize=10)
        fig.colorbar(img2, ax=row_axes[2], format="%+2.0f dB")

    out_path = out_dir / "high_arousal_vs_calm_spectrograms.png"
    fig.savefig(out_path, dpi=180)
    if show:
        plt.show()
    plt.close(fig)
    print(f"Saved spectrogram comparison -> {out_path}")


def plot_va_distribution(
    meta_df: pd.DataFrame, out_dir: Path, show: bool = False, filename: str = "va_distribution.png", save: bool = True
) -> None:
    """Plot standardized Valence-Arousal scatter across datasets and emotion quadrants."""
    if meta_df.empty:
        return

    fig, ax = plt.subplots(figsize=(8, 8))
    colors = {
        "deam": "#1f77b4",
        "merge": "#2ca02c",
        "merp": "#9467bd",
        "emo_soundscapes": "#d62728",
        "pmemo": "#ff7f0e",
    }
    point_size = 10 if len(meta_df) > 1000 else 22
    point_alpha = 0.35 if len(meta_df) > 1000 else 0.55
    for ds_name, group in meta_df.groupby("dataset"):
        ax.scatter(
            group["valence"],
            group["arousal"],
            alpha=point_alpha,
            s=point_size,
            label=f"{ds_name.upper()} (n={len(group)})",
            color=colors.get(ds_name, "#7f7f7f"),
        )

    ax.axhline(0.0, color="black", linestyle="--", linewidth=0.9)
    ax.axvline(0.0, color="black", linestyle="--", linewidth=0.9)
    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(-1.05, 1.05)
    ax.set_xlabel("Normalized Valence (-1 = Negative, +1 = Positive)")
    ax.set_ylabel("Normalized Arousal (-1 = Calm, +1 = Energetic)")
    ax.set_title(f"Standardized Valence–Arousal Distribution (n={len(meta_df)})")

    ax.text(0.55, 0.92, "Q1: Happy / Excited", fontsize=9, fontweight="bold")
    ax.text(-0.98, 0.92, "Q2: Angry / Tense", fontsize=9, fontweight="bold")
    ax.text(-0.98, -0.96, "Q3: Sad / Melancholic", fontsize=9, fontweight="bold")
    ax.text(0.55, -0.96, "Q4: Calm / Peaceful", fontsize=9, fontweight="bold")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    ax.grid(True, alpha=0.25)

    if save:
        out_path = out_dir / filename
        fig.savefig(out_path, dpi=180, bbox_inches="tight")
        print(f"Saved VA scatter plot -> {out_path}")
    if show:
        plt.show()
    plt.close(fig)


def plot_quadrant_spectral_comparison(meta_df: pd.DataFrame, out_dir: Path, show: bool = False) -> None:
    """Compare RMS energy, spectral centroid, and spectral bandwidth across VA emotion quadrants."""
    if meta_df.empty:
        return

    order = ["Q1_Happy_Excited", "Q2_Angry_Tense", "Q3_Sad_Melancholic", "Q4_Calm_Peaceful"]
    present = [q for q in order if q in meta_df["quadrant"].unique()]
    if not present:
        return

    summary = meta_df.groupby("quadrant")[["rms_energy", "spectral_centroid_hz", "spectral_bandwidth_hz"]].mean().reindex(present)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
    metrics = [
        ("rms_energy", "Mean RMS Energy (Loudness)", "#d62728"),
        ("spectral_centroid_hz", "Mean Spectral Centroid (Hz / Brightness)", "#1f77b4"),
        ("spectral_bandwidth_hz", "Mean Spectral Bandwidth (Hz)", "#2ca02c"),
    ]
    short_labels = [q.replace("_", "\n") for q in present]
    for ax, (col, title, color) in zip(axes, metrics):
        ax.bar(short_labels, summary[col], color=color, alpha=0.85)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=0.25)

    out_path = out_dir / "quadrant_spectral_comparison.png"
    fig.savefig(out_path, dpi=180)
    if show:
        plt.show()
    plt.close(fig)
    print(f"Saved quadrant spectral comparison -> {out_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract Mel-spectrogram + VA pairs and visualize emotions.")
    parser.add_argument(
        "--dataset",
        choices=["all", "deam", "pmemo", "merge"],
        default="all",
        help="Dataset(s) to process (default: all).",
    )
    parser.add_argument(
        "--max-tracks",
        type=int,
        default=None,
        help="Optional cap on total clips; samples evenly across datasets and VA quadrants.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config()
    paths = cfg["paths"]
    audio_cfg = cfg["audio"]

    clip_sec = float(audio_cfg["clip_seconds"])
    dyn_start = float(audio_cfg["deam_dynamic_start_sec"])
    max_clips = int(audio_cfg["max_clips_per_track"])

    clips: list[ClipSpec] = []
    if args.dataset in ("all", "deam"):
        clips.extend(load_deam_clips(REPO_ROOT / paths["deam_raw_dir"], clip_sec, dyn_start, max_clips))
    if args.dataset in ("all", "pmemo"):
        clips.extend(load_pmemo_clips(REPO_ROOT / paths["pmemo_raw_dir"], clip_sec, max_clips))
    if args.dataset in ("all", "merge"):
        clips.extend(load_merge_clips(REPO_ROOT / paths["merge_raw_dir"], clip_sec, max_clips))

    if not clips:
        print("No valid clips found. Ensure datasets are placed under data/raw/ and inspect_datasets.py passes.")
        return

    if args.max_tracks is not None:
        clips = sample_balanced_clips(
            clips,
            args.max_tracks,
            seed=int(cfg["seed"]),
            threshold=float(cfg["labels"]["quadrant_threshold"]),
        )
        meta_filename = "week1_sample_metadata.csv"
    else:
        meta_filename = "metadata.csv"

    meta_df = extract_and_save(clips, cfg, metadata_filename=meta_filename)
    out_dir = REPO_ROOT / paths["outputs_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_high_arousal_vs_calm(meta_df, cfg, out_dir)
    plot_va_distribution(meta_df, out_dir)
    plot_quadrant_spectral_comparison(meta_df, out_dir)


if __name__ == "__main__":
    main()
