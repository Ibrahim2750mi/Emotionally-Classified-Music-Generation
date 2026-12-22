"""Score raw audio with the deployed audio emotion classifier bundle.

Each 10 s window gets 200 acoustic descriptors (log-mel), 109 musical features (waveform) and a 400-D
MusiCNN embedding; the two CatBoost heads give quadrant probabilities (averaged) and the kernel ridge head
gives valence/arousal. Window results are averaged with weights equal to the duration each window covers.

  python -m src.interfaces audio recording.mp3
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from src.audio.descriptors import descriptors
from src.audio.features import embeddings, music_features, patches, transfer_session
from src.audio.labels import LABELS, quadrants
from src.audio.windows import clip_layout
from src.paths import AUDIO_CLASSIFIER, MUSICNN
from src.preprocessing.audio_processing import load_audio
from src.preprocessing.feature_extraction import log_mel


def load_config(directory: Path = AUDIO_CLASSIFIER) -> dict:
    return json.loads((Path(directory) / "config.json").read_text(encoding="utf-8"))


class AudioEmotionClassifier:
    def __init__(self, directory: Path = AUDIO_CLASSIFIER, weights: Path = MUSICNN):
        self.directory = Path(directory)
        cfg = load_config(self.directory)
        self.classifiers = cfg["classifiers"]          # name -> feature view
        self.regressors = cfg["regressors"]
        self.preprocess = cfg["preprocess"]
        self.models = {name: joblib.load(self.directory / f"{name}.joblib")
                       for name in [*self.classifiers, *self.regressors]}
        self.session = transfer_session(weights, force_cpu=True)

    def window(self, wave):
        mel = log_mel(wave, self.preprocess)
        musical = np.r_[descriptors(mel, self.preprocess["sample_rate"]), music_features(wave)]
        features = {"musical": musical, "fusion": np.r_[musical, embeddings(self.session, [patches(wave)])[0]]}
        p = np.mean([self.models[n].predict_proba(features[v][None])[0] for n, v in self.classifiers.items()], axis=0)
        name, view = next(iter(self.regressors.items()))
        va = self.models[name].predict(features[view][None])[0].clip(-1, 1)
        return p, va


def describe(p, va):
    return dict(quadrant=LABELS[int(np.argmax(p))], probabilities=dict(zip(LABELS, map(float, p))),
                valence=float(va[0]), arousal=float(va[1]), axis_quadrant=LABELS[quadrants(va[None])[0]])


def predict_file(source, directory: Path = AUDIO_CLASSIFIER) -> dict:
    engine = AudioEmotionClassifier(directory)
    rate = engine.preprocess["sample_rate"]
    width = rate * engine.preprocess["clip_seconds"]
    wave = load_audio(source, rate)
    offsets, weights = clip_layout(len(wave), width)
    rows, pvalues, axes, retained = [], [], [], []
    with threadpool_limits(limits=3):
        for start, weight in zip(offsets, weights):
            window = wave[start:start + width]
            if np.max(np.abs(window)) < 1e-7:
                continue
            n = len(window)
            p, va = engine.window(np.pad(window, (0, width - n)))
            rows.append(dict(start_s=start / rate, duration_s=n / rate, **describe(p, va)))
            pvalues.append(p)
            axes.append(va)
            retained.append(weight)
    if not rows:
        raise ValueError("The audio contains no audible windows")
    return dict(model=" + ".join(engine.classifiers), regression_model=next(iter(engine.regressors)),
                duration_s=len(wave) / rate, padded=len(wave) < width,
                **describe(np.average(pvalues, axis=0, weights=retained), np.average(axes, axis=0, weights=retained)),
                windows=rows)


def score_wave(engine: AudioEmotionClassifier, wave) -> tuple[np.ndarray, np.ndarray, int]:
    """Mean probabilities and valence/arousal of an in-memory waveform, windowed exactly like ``predict_file``."""
    rate = engine.preprocess["sample_rate"]
    width = rate * engine.preprocess["clip_seconds"]
    offsets, weights = clip_layout(len(wave), width)
    probs, axes, kept = [], [], []
    for start, weight in zip(offsets, weights):
        w = wave[start:start + width]
        if np.max(np.abs(w)) < 1e-7:
            continue
        p, va = engine.window(np.pad(w, (0, width - len(w))))
        probs.append(p)
        axes.append(va)
        kept.append(weight)
    return np.average(probs, axis=0, weights=kept), np.average(axes, axis=0, weights=kept), len(probs)
