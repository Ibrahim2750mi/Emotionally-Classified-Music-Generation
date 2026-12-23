"""One-sided STFT power and a peak-one triangular HTK Mel filter bank."""
from functools import lru_cache

import numpy as np
from scipy.fft import rfft
from scipy.signal.windows import hann


def stft_power(samples, n_fft, hop):
    frames = np.lib.stride_tricks.sliding_window_view(samples, n_fft)[::hop]
    window = hann(n_fft, sym=False).astype(np.float32)
    spectrum = rfft(frames * window, axis=1) / window.sum()
    return (np.abs(spectrum) ** 2).T


@lru_cache
def mel_filters(rate, n_fft, count):
    mel_max = 2595 * np.log10(1 + rate / 1400)
    edges = 700 * (10 ** (np.linspace(0, mel_max, count + 2) / 2595) - 1)
    grid = np.fft.rfftfreq(n_fft, 1 / rate)
    left, center, right = (part[:, None] for part in (edges[:-2], edges[1:-1], edges[2:]))
    weights = np.maximum(0, np.minimum((grid - left) / (center - left), (right - grid) / (right - center)))
    if np.any(weights.sum(axis=1) == 0):
        raise ValueError("Some Mel bands contain no FFT bins")
    return weights.astype(np.float32)


def log_mel(samples, config):
    power = stft_power(samples, config["n_fft"], config["hop_length"])
    weights = mel_filters(config["sample_rate"], config["n_fft"], config["n_mels"])
    return 10 * np.log10(np.maximum(weights @ power, 1e-10))
