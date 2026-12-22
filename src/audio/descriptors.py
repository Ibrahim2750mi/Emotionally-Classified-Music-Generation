"""Fixed 200-D acoustic descriptors of a log-mel window (no fitted parameters)."""
import numpy as np
from scipy.fft import dct


def descriptors(mel, rate):
    """Summarise the original dB Mel frames before temporal pooling."""
    coeffs = dct(mel, type=2, axis=0, norm="ortho")[:20]
    power = 10 ** (mel / 10)
    total = power.sum(axis=0).clip(1e-10)
    centre_mels = np.linspace(0, 2595 * np.log10(1 + rate / 1400), len(mel) + 2)[1:-1]
    hz = 700 * (10 ** (centre_mels / 2595) - 1)
    centroid = (hz[:, None] * power).sum(axis=0) / total
    spread = np.sqrt(((hz[:, None] - centroid) ** 2 * power).sum(axis=0) / total)
    flux = np.maximum(0, np.diff(mel, prepend=mel[:, :1], axis=1)).mean(axis=0)
    curves = np.vstack([coeffs, 10 * np.log10(total), centroid, spread, flux])
    return np.concatenate([curves.mean(1), curves.std(1),
                           np.abs(np.diff(curves, axis=1)).mean(1),
                           mel.mean(1), mel.std(1)]).astype(np.float32)
