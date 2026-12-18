"""DEAM audio preprocessing, track-level splitting, and dual-gain Log-Mel caching."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

from src.dsp.audio_io import compute_rms, load_audio, normalize_rms, slice_or_pad
from src.dsp.spectrograms import (
    compute_channel_stats,
    expected_num_frames,
    extract_log_mel,
    plot_quadrant_spectrograms,
)
from src.utils import load_config, seed_everything


def _find_col(columns: list[str], target_prefix: str) -> str:
    """Locate a column ignoring DEAM's occasional extra whitespace."""
    norm = target_prefix.replace(" ", "").lower()
    for col in columns:
        if col.replace(" ", "").lower() == norm:
            return col
    raise KeyError(f"Column matching '{target_prefix}' not found in {columns}")


def load_static_table(deam_dir: Path) -> pd.DataFrame:
    """Load and merge DEAM static song-level averages, normalized to [-1, 1]."""
    csvs = sorted(deam_dir.rglob("static_annotations_averaged_songs_*.csv"))
    if not csvs:
        raise FileNotFoundError(f"No DEAM static annotation CSVs found in {deam_dir}")
    frames = []
    for path in csvs:
        df = pd.read_csv(path)
        cols = list(df.columns)
        sid_col = _find_col(cols, "song_id")
        val_col = _find_col(cols, "valence_mean")
        aro_col = _find_col(cols, "arousal_mean")
        sub = df[[sid_col, val_col, aro_col]].copy()
        sub.columns = ["song_id", "valence_1_9", "arousal_1_9"]
        frames.append(sub)
    merged = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["song_id"])
    merged["song_id"] = merged["song_id"].astype(int)
    merged["static_valence"] = ((merged["valence_1_9"] - 5.0) / 4.0).clip(-1.0, 1.0)
    merged["static_arousal"] = ((merged["arousal_1_9"] - 5.0) / 4.0).clip(-1.0, 1.0)
    merged["subset"] = np.where(merged["song_id"] <= 2000, "2013_2014", "2015")
    return merged


def load_dynamic_tables(deam_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load 2 Hz DEAM dynamic arousal and valence DataFrames indexed by song_id."""
    aro_path = next(deam_dir.rglob("arousal.csv"))
    val_path = next(deam_dir.rglob("valence.csv"))
    aro_df = pd.read_csv(aro_path)
    val_df = pd.read_csv(val_path)
    aro_df.columns = [c.strip() for c in aro_df.columns]
    val_df.columns = [c.strip() for c in val_df.columns]
    aro_df["song_id"] = aro_df["song_id"].astype(int)
    val_df["song_id"] = val_df["song_id"].astype(int)
    return aro_df.set_index("song_id"), val_df.set_index("song_id")


def assign_track_splits(
    tracks_df: pd.DataFrame, ratios: tuple[float, float, float], seed: int
) -> pd.DataFrame:
    """Assign train/val/test splits strictly at song_id level, stratified by quadrant."""
    df = tracks_df.copy().reset_index(drop=True)
    quad = (
        (df["static_arousal"] >= 0).astype(int).astype(str)
        + "_"
        + (df["static_valence"] >= 0).astype(int).astype(str)
    )
    train_r, val_r, test_r = ratios
    s1 = StratifiedShuffleSplit(n_splits=1, test_size=(val_r + test_r), random_state=seed)
    tr_idx, temp_idx = next(s1.split(df, quad))

    rel_test = test_r / (val_r + test_r)
    s2 = StratifiedShuffleSplit(n_splits=1, test_size=rel_test, random_state=seed)
    va_rel, te_rel = next(s2.split(df.iloc[temp_idx], quad.iloc[temp_idx]))
    va_idx = temp_idx[va_rel]
    te_idx = temp_idx[te_rel]

    df["split"] = "train"
    df.loc[va_idx, "split"] = "val"
    df.loc[te_idx, "split"] = "test"
    return df


def dynamic_window_label(
    row_series: pd.Series, start_sec: float, clip_sec: float
) -> float | None:
    """Average 2 Hz dynamic scores inside [start_sec, start_sec + clip_sec)."""
    start_ms = int(round(start_sec * 1000))
    end_ms = int(round((start_sec + clip_sec) * 1000))
    cols = [f"sample_{ms}ms" for ms in range(start_ms, end_ms, 500)]
    present = [c for c in cols if c in row_series.index]
    if len(present) < 10:
        return None
    vals = pd.to_numeric(row_series[present], errors="coerce").dropna()
    if len(vals) < 10:
        return None
    return float(np.clip(vals.mean(), -1.0, 1.0))


def build_deam_dataset(config_path: str | Path = "configs/default.yaml") -> None:
    """Preprocess DEAM into track-split abs and RMS Log-Mel caches + normalization stats."""
    cfg = load_config(config_path)
    seed_everything(int(cfg["seed"]))

    deam_dir = Path(cfg["paths"]["deam_raw_dir"])
    out_dir = Path(cfg["paths"]["processed_dir"]) / "deam"
    models_dir = Path(cfg["paths"]["models_dir"])
    plots_dir = Path(cfg["paths"]["outputs_dir"]) / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    aud = cfg["audio"]
    sr = int(aud["sample_rate"])
    clip_sec = float(aud["clip_seconds"])
    dyn_start = float(aud["deam_dynamic_start_sec"])
    n_fft = int(aud["n_fft"])
    hop = int(aud["hop_length"])
    n_mels = int(aud["n_mels"])
    fmin = float(aud["fmin"])
    fmax = float(aud["fmax"])
    top_db = float(aud["top_db"])
    rms_floor = float(aud["rms_floor"])
    target_rms = float(aud["target_rms"])
    n_frames = expected_num_frames(sr, clip_sec, hop)

    mp3_map = {int(p.stem): p for p in deam_dir.rglob("*.mp3") if p.stem.isdigit()}
    static_df = load_static_table(deam_dir)
    static_df = static_df[static_df["song_id"].isin(mp3_map)].copy()
    aro_df, val_df = load_dynamic_tables(deam_dir)

    ratios = tuple(float(x) for x in cfg["splits"]["deam_train_val_test"])
    tracks_df = assign_track_splits(static_df, ratios=ratios, seed=int(cfg["seed"]))

    split_records: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    split_abs: dict[str, list[np.ndarray]] = {"train": [], "val": [], "test": []}
    split_rms: dict[str, list[np.ndarray]] = {"train": [], "val": [], "test": []}
    quadrant_samples: dict[str, np.ndarray] = {}
    skipped_silent = 0
    skipped_corrupt = 0

    for idx, row in enumerate(tracks_df.itertuples(index=False), start=1):
        sid = int(row.song_id)
        if sid not in aro_df.index or sid not in val_df.index:
            continue
        try:
            waveform, _ = load_audio(mp3_map[sid], sr=sr, mono=True)
        except Exception:
            skipped_corrupt += 1
            continue

        dur_sec = waveform.shape[0] / float(sr)
        max_windows = 3 if sid <= 2000 else 5
        aro_row = aro_df.loc[sid]
        val_row = val_df.loc[sid]

        for w_idx in range(max_windows):
            t_start = dyn_start + w_idx * clip_sec
            if t_start + clip_sec > dur_sec + 0.25:
                break
            dyn_a = dynamic_window_label(aro_row, t_start, clip_sec)
            dyn_v = dynamic_window_label(val_row, t_start, clip_sec)
            if dyn_a is None or dyn_v is None:
                continue

            seg = slice_or_pad(waveform, sr=sr, start_sec=t_start, clip_sec=clip_sec)
            seg_rms_val = compute_rms(seg)
            seg_rms, is_silent = normalize_rms(seg, target_rms=target_rms, rms_floor=rms_floor)
            if is_silent:
                skipped_silent += 1
                continue

            mel_abs = extract_log_mel(
                seg, sr=sr, n_fft=n_fft, hop_length=hop, n_mels=n_mels,
                fmin=fmin, fmax=fmax, top_db=top_db, expected_frames=n_frames,
            )
            mel_rms = extract_log_mel(
                seg_rms, sr=sr, n_fft=n_fft, hop_length=hop, n_mels=n_mels,
                fmin=fmin, fmax=fmax, top_db=top_db, expected_frames=n_frames,
            )

            sp = str(row.split)
            local_i = len(split_records[sp])
            split_records[sp].append(
                {
                    "song_id": sid,
                    "split": sp,
                    "split_idx": local_i,
                    "subset": row.subset,
                    "t_start": t_start,
                    "raw_rms": seg_rms_val,
                    "dynamic_arousal": dyn_a,
                    "dynamic_valence": dyn_v,
                    "static_arousal": float(row.static_arousal),
                    "static_valence": float(row.static_valence),
                }
            )
            split_abs[sp].append(mel_abs.astype(np.float16))
            split_rms[sp].append(mel_rms.astype(np.float16))

            q_label = (
                f"{'High' if row.static_arousal >= 0 else 'Low'} Arousal / "
                f"{'High' if row.static_valence >= 0 else 'Low'} Valence"
            )
            if sp == "train" and q_label not in quadrant_samples and len(quadrant_samples) < 4:
                quadrant_samples[q_label] = mel_abs

        if idx % 300 == 0 or idx == len(tracks_df):
            print(f"Processed {idx}/{len(tracks_df)} tracks...")

    all_rows: list[dict] = []
    for sp in ("train", "val", "test"):
        arr_abs = np.stack(split_abs[sp], axis=0)
        arr_rms = np.stack(split_rms[sp], axis=0)
        np.save(out_dir / f"specs_abs_{sp}.npy", arr_abs)
        np.save(out_dir / f"specs_rms_{sp}.npy", arr_rms)
        all_rows.extend(split_records[sp])
        print(f"Saved {sp}: {arr_abs.shape[0]} segments, shape={arr_abs.shape}")

    manifest_df = pd.DataFrame(all_rows)
    manifest_df.to_csv(out_dir / "manifest.csv", index=False)

    train_abs = np.stack(split_abs["train"], axis=0)
    train_rms = np.stack(split_rms["train"], axis=0)
    mean_abs, std_abs = compute_channel_stats(train_abs)
    mean_rms, std_rms = compute_channel_stats(train_rms)
    np.savez(models_dir / "mel_stats_abs.npz", mean=mean_abs, std=std_abs)
    np.savez(models_dir / "mel_stats_rms.npz", mean=mean_rms, std=std_rms)

    if len(quadrant_samples) == 4:
        ordered = sorted(quadrant_samples.items(), key=lambda kv: kv[0])
        plot_quadrant_spectrograms(
            ordered, plots_dir / "deam_4quadrants.png", sr=sr, hop_length=hop
        )

    print(
        f"Done! Total segments={len(manifest_df)} | skipped_silent={skipped_silent} "
        f"| skipped_corrupt={skipped_corrupt}"
    )


if __name__ == "__main__":
    build_deam_dataset()
