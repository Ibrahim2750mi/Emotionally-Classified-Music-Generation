"""Audio loading, silence-guarded RMS normalization, and fixed-duration slicing."""

from __future__ import annotations

from pathlib import Path
import librosa
import numpy as np


def load_audio(path: str | Path, sr: int = 22050, mono: bool = True) -> tuple[np.ndarray, int]:
    """Load an audio file (WAV/MP3) resampled to target sample rate."""
    waveform, loaded_sr = librosa.load(str(path), sr=sr, mono=mono)
    return waveform.astype(np.float32, copy=False), int(loaded_sr)


def compute_rms(waveform: np.ndarray) -> float:
    """Compute root-mean-square amplitude of a 1D waveform."""
    if waveform.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(waveform, dtype=np.float64))))


def normalize_rms(
    waveform: np.ndarray,
    target_rms: float = 0.1,
    rms_floor: float = 1e-4,
) -> tuple[np.ndarray, bool]:
    """Normalize waveform RMS to target_rms with a silence floor guard.

    Near-silent inputs below rms_floor are left unamplified so background noise
    is never blown up. Returns (processed_waveform, is_silent).
    """
    rms = compute_rms(waveform)
    if rms < rms_floor:
        return waveform.astype(np.float32, copy=False), True
    scaled = waveform * (target_rms / rms)
    return np.clip(scaled, -1.0, 1.0).astype(np.float32, copy=False), False


def slice_or_pad(
    waveform: np.ndarray,
    sr: int,
    start_sec: float = 0.0,
    clip_sec: float = 10.0,
) -> np.ndarray:
    """Extract an exact clip_sec slice starting at start_sec, zero-padding if short."""
    target_len = int(round(sr * clip_sec))
    start_idx = max(0, int(round(start_sec * sr)))
    end_idx = start_idx + target_len
    segment = waveform[start_idx:end_idx]
    if segment.shape[0] < target_len:
        pad_width = target_len - segment.shape[0]
        segment = np.pad(segment, (0, pad_width), mode="constant")
    return segment[:target_len].astype(np.float32, copy=False)
