"""Runtime of the audio valence/arousal regressor (original id M6-mert+709-ridge).

Per 10 s window: the 709-D feature vector (acoustic 200 | musical 109 | MusiCNN 400, computed at
16 kHz exactly as the audio emotion classifier does) concatenated with the MERT-v1-95M 13-layer
average of (mean, std) at 24 kHz (decoded from the original file, as in training). Windows follow
``windows.clip_layout``. Also used to rank audio candidates (quadrant probabilities via the Gaussian link).

Requires the pinned MERT weights in the Hugging Face cache (set HF_HOME to your cache directory).
CPU cost: about 2.5 s per window for MERT plus the deployed features.
"""
from __future__ import annotations

import io
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np

from src.audio.labels import LABELS, quadrants
from src.audio.regressor_training import mert_average
from src.paths import AUDIO_REGRESSOR, MUSICNN

BUNDLE = AUDIO_REGRESSOR / "mert_ridge.joblib"


class AudioValenceArousalRegressor:
    def __init__(self, bundle=BUNDLE, device=None, mert_model=None, session=None):
        import torch
        from src.audio.classifier import load_config
        from src.audio.features import transfer_session
        from src.audio.mert_features import load_model
        self.bundle = joblib.load(bundle)
        self.preprocess = load_config()["preprocess"]
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.session = session or transfer_session(MUSICNN, force_cpu=True)
        self.mert = mert_model or load_model(self.device)

    def features_709(self, w16):
        from src.preprocessing.feature_extraction import log_mel
        from src.audio.descriptors import descriptors
        from src.audio.features import embeddings, music_features, patches
        mel = log_mel(w16, self.preprocess)
        base = descriptors(mel, self.preprocess["sample_rate"])
        return np.r_[base, music_features(w16), embeddings(self.session, [patches(w16)])[0]].astype(np.float64)

    def features_mert(self, w24):
        from src.audio.mert_features import pooled_hidden
        stats, _, _ = pooled_hidden(self.mert, w24[None].astype(np.float32), self.device, self.device.type == "cuda")
        return mert_average(stats)[0]

    def window(self, w16, w24):
        from src.audio.ridge import ridge_predict
        x = np.r_[self.features_mert(w24), self.features_709(w16)][None]
        va, p = ridge_predict(self.bundle["models"], self.bundle["sigma"], x)
        return va[0], p[0]

    def predict(self, source):
        from src.preprocessing.audio_processing import load_audio
        from src.audio.windows import clip_layout
        from src.audio.mert_features import SAMPLE_RATE as MERT_RATE, decode
        data = Path(source).read_bytes() if isinstance(source, (str, Path)) else source.read()
        rate, seconds = self.preprocess["sample_rate"], self.preprocess["clip_seconds"]
        w16_all = load_audio(io.BytesIO(data), rate)
        w24_all = decode(data, MERT_RATE)
        width = rate * seconds
        offsets, weights = clip_layout(len(w16_all), width)
        vas, ps, kept, rows = [], [], [], []
        for start, weight in zip(offsets, weights):
            w16 = w16_all[start:start + width]
            if np.max(np.abs(w16)) < 1e-7:
                continue
            first = round(start / rate * MERT_RATE)
            w24 = w24_all[first:first + seconds * MERT_RATE]
            va, p = self.window(np.pad(w16, (0, width - len(w16))), np.pad(w24, (0, seconds * MERT_RATE - len(w24))))
            vas.append(va), ps.append(p), kept.append(weight)
            rows.append(dict(start_s=start / rate, valence=float(va[0]), arousal=float(va[1])))
        if not rows:
            raise ValueError("The audio contains no audible windows")
        va, p = np.average(vas, axis=0, weights=kept), np.average(ps, axis=0, weights=kept)
        return dict(model="audio_valence_arousal_regressor", valence=float(va[0]), arousal=float(va[1]),
                    axis_quadrant=LABELS[quadrants(va[None])[0]], probabilities=dict(zip(LABELS, map(float, p))),
                    windows=rows)


@lru_cache(maxsize=1)
def runtime():
    return AudioValenceArousalRegressor()
