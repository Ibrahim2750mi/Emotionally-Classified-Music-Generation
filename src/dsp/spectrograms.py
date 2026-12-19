"""Log-Mel spectrogram extraction, channel normalization, and visualization."""

from __future__ import annotations

from pathlib import Path
import librosa
import librosa.display
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def expected_num_frames(sr: int, clip_sec: float, hop_length: int) -> int:
    """Compute exact centered STFT frame count for a fixed-duration clip."""
    num_samples = int(round(sr * clip_sec))
    return 1 + (num_samples // hop_length)


def extract_log_mel(
    waveform: np.ndarray,
    sr: int = 22050,
    n_fft: int = 2048,
    hop_length: int = 512,
    n_mels: int = 128,
    fmin: float = 20.0,
    fmax: float = 11025.0,
    top_db: float = 80.0,
    expected_frames: int | None = 431,
) -> np.ndarray:
    """Compute a fixed-shape (n_mels, T) log-Mel spectrogram in dB (ref=1.0)."""
    mel_power = librosa.feature.melspectrogram(
        y=waveform,
        sr=sr,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        fmin=fmin,
        fmax=fmax,
        power=2.0,
    )
    log_mel = librosa.power_to_db(mel_power, ref=1.0, top_db=top_db).astype(np.float32)

    if expected_frames is not None:
        cur_frames = log_mel.shape[1]
        if cur_frames < expected_frames:
            log_mel = np.pad(
                log_mel, ((0, 0), (0, expected_frames - cur_frames)), mode="edge"
            )
        elif cur_frames > expected_frames:
            log_mel = log_mel[:, :expected_frames]
    return log_mel


def compute_channel_stats(specs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-Mel-band mean and std across training spectrograms (N, M, T)."""
    specs_f64 = specs.astype(np.float64, copy=False)
    mean = specs_f64.mean(axis=(0, 2), keepdims=True).squeeze(0).astype(np.float32)
    std = specs_f64.std(axis=(0, 2), keepdims=True).squeeze(0).astype(np.float32)
    std = np.maximum(std, 1e-6)
    return mean, std


def standardize_mel(spec: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Standardize a (M, T) spectrogram using training-split Mel-band stats."""
    return ((spec - mean) / (std + 1e-6)).astype(np.float32)


def plot_quadrant_spectrograms(
    examples: list[tuple[str, np.ndarray]],
    out_path: str | Path,
    sr: int = 22050,
    hop_length: int = 512,
) -> Path:
    """Save a 2x2 grid of Log-Mel spectrograms across the 4 emotion quadrants."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), constrained_layout=True)
    for ax, (title, spec) in zip(axes.flat, examples[:4]):
        img = librosa.display.specshow(
            spec, sr=sr, hop_length=hop_length, x_axis="time", y_axis="mel", ax=ax
        )
        ax.set_title(title)
        fig.colorbar(img, ax=ax, format="%+2.0f dB")
    fig.savefig(target, dpi=140)
    plt.close(fig)
    return target
