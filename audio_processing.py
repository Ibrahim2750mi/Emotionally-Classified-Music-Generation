"""Mono audio to log-mel power (dB) and back using cached NNLS and Griffin-Lim."""

from functools import lru_cache

import librosa
import numpy as np
from scipy.fft import irfft, rfft
from scipy.linalg import pinv
from scipy.signal.windows import hann
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits

sr_main = 44100
n_fft_main = 4096
hop = 1024
n_mel_main = 384
mel_updates = 16
n_iter_main = 32
momentum = 0.99


@lru_cache(maxsize=4)
def _mel_bank(sr):
    filters = librosa.filters.mel(sr=sr, n_fft=n_fft_main, n_mels=n_mel_main)
    return csr_matrix(filters)


@lru_cache(maxsize=4)
def _inverse_setup(sr):
    """Prepare the initial estimate and gradient scaling once per sample rate."""
    bank = _mel_bank(sr)
    transpose = bank.T.tocsr()
    with threadpool_limits(limits=1, user_api="blas"):
        inverse = pinv(bank.toarray())
    inverse[abs(inverse) < 1e-5] = 0
    # Row sums of M.T @ M without building the full square matrix.
    sums = np.maximum(np.asarray(bank.sum(axis=1)), 1e-12)
    step = 1 / np.maximum(transpose @ sums, 1e-12)
    return csr_matrix(inverse), transpose, step


def audio_to_mel(audio, sr=sr_main):
    """Return unclipped log-mel power, with mel bands along the first axis."""
    spectrum = librosa.stft(audio, n_fft=n_fft_main, hop_length=hop)
    power = _mel_bank(sr) @ (np.abs(spectrum) ** 2)
    return librosa.power_to_db(power, top_db=None)


def _nnls_power(target, sr, updates):
    """Approximate the nonnegative least-squares solution with accelerated projected steps."""
    bank = _mel_bank(sr)
    inverse, transpose, step = _inverse_setup(sr)
    power = np.maximum(inverse @ target, 0)
    ahead = power
    for k in range(updates):
        correction = (transpose @ (target - bank @ ahead)) * step
        updated = np.maximum(ahead + correction, 0)
        ahead = updated + (k / (k + 3)) * (updated - power)
        power = updated
    return power


def _griffin_lim(magnitude, length, iterations, seed):
    """Batched Griffin-Lim with centered Hann frames and zero padding."""
    window = hann(n_fft_main, sym=False).astype(np.float32)
    half = n_fft_main // 2
    audio = np.zeros(length + n_fft_main, np.float32)
    weights = np.zeros_like(audio)
    stride = n_fft_main // hop
    # Every fourth frame touches the previous one without overlapping it.
    groups = []
    for offset in range(stride):
        count = len(range(offset, magnitude.shape[1], stride))
        span = slice(offset * hop, offset * hop + count * n_fft_main)
        groups.append(span)
        weights[span].reshape(-1, n_fft_main)[:] += window**2
    normalizer = 1 / np.maximum(weights[half:half + length], 1e-12)

    target = np.ascontiguousarray(magnitude.T, dtype=np.float32)
    theta = 2 * np.pi * np.random.default_rng(seed).random(magnitude.shape)
    spectrum = np.ascontiguousarray(np.exp(1j * theta.T), dtype=np.complex64)
    del theta
    spectrum *= target
    previous = None
    signal = audio[half:half + length]
    for step in range(iterations + 1):
        frames = irfft(spectrum, n=n_fft_main)
        frames *= window
        audio.fill(0)
        for offset, span in enumerate(groups):
            audio[span].reshape(-1, n_fft_main)[:] += frames[offset::stride]
        signal *= normalizer
        if step == iterations:
            break

        # The next analysis uses zero padding beyond the requested sample count.
        audio[:half] = 0
        audio[half + length:] = 0
        frames[:] = np.lib.stride_tricks.sliding_window_view(audio, n_fft_main)[::hop]
        frames *= window
        rebuilt = rfft(frames)
        spectrum[:] = rebuilt
        if previous is not None:
            spectrum -= (momentum / (1 + momentum)) * previous
        spectrum *= target / np.maximum(np.abs(spectrum), np.finfo(np.float32).tiny)
        previous = rebuilt
    return signal.copy()


def mel_to_audio(log_mel, sr, length, *, updates=mel_updates, iterations=n_iter_main, seed=42):
    """Decode dB power to float audio. Pass the original sample count as length."""
    if length <= 0 or log_mel.shape != (n_mel_main, length // hop + 1):
        raise ValueError("Expected 384 mel bands and 1 + length // 1024 frames.")
    if iterations < 0 or updates < 0:
        raise ValueError("Iteration counts must be nonnegative.")
    target = librosa.db_to_power(log_mel)
    magnitude = np.sqrt(_nnls_power(target, sr, updates))
    return _griffin_lim(magnitude, length, iterations, seed)


def specto_display(specto, sr):
    import librosa.display
    import matplotlib.pyplot as plt

    librosa.display.specshow(specto, sr=sr, hop_length=hop, x_axis="time", y_axis="mel")
    plt.colorbar(format="%+2.0f dB")
    plt.show()
