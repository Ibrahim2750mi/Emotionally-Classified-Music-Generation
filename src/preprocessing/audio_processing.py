"""Decode audio and align fixed windows to paired DEAM annotations."""
import csv
import io
import math
from pathlib import PurePosixPath

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


def load_audio(stream, sample_rate):
    channels, native_rate = sf.read(stream, dtype="float32", always_2d=True)
    if not len(channels) or not np.isfinite(channels).all():
        raise ValueError("Empty or non-finite audio")
    mono = channels.mean(axis=1)
    if native_rate != sample_rate:
        factor = math.gcd(native_rate, sample_rate)
        mono = resample_poly(mono, sample_rate // factor, native_rate // factor)
    return mono


def read_ratings(archive, dimension):
    paths = [name for name in archive.namelist()
             if "annotations averaged per song" in name
             and PurePosixPath(name).name == dimension + ".csv"]
    if len(paths) != 1:
        raise ValueError(f"Expected one averaged {dimension} file, found {paths}")
    ratings = {}
    with archive.open(paths[0]) as binary, io.TextIOWrapper(binary, encoding="utf-8-sig") as stream:
        reader = csv.reader(stream)
        times = [int(name.removeprefix("sample_").removesuffix("ms")) for name in next(reader)[1:]]
        for song, *values in reader:
            pairs = {}
            for time, value in zip(times, values):
                if value.strip().lower() in {"", "nan", "na"}:
                    continue
                rating = float(value)
                if not -1 <= rating <= 1:
                    raise ValueError(f"Invalid {dimension} for song {song} at {time} ms")
                pairs[time] = rating
            ratings[song] = pairs
    return ratings


def aligned_windows(samples, rate, seconds, valence, arousal):
    """Use complete non-overlapping windows with all expected half-second ratings."""
    width = seconds * 1000
    times = sorted(valence.keys() & arousal.keys())
    if not times:
        return
    for start in range(times[0], times[-1] + 500 - width + 1, width):
        points = range(start, start + width, 500)
        first = round(start * rate / 1000)
        signal = samples[first:first + seconds * rate]
        if len(signal) < seconds * rate or any(t not in valence or t not in arousal for t in points):
            continue
        if np.max(np.abs(signal)) < 1e-7:
            continue
        yield start, signal, np.mean([valence[t] for t in points]), np.mean([arousal[t] for t in points])
