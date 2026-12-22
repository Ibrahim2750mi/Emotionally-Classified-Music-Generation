"""Inference for the selected MIDI emotion ensemble (models/midi_emotion_ensemble).

Equal-weight mean of two members, both refit on the EMOPIA development pool (train + validation):
  * feature classifier: logistic regression on 50 handcrafted MIDI features (original id G1a);
  * sequence classifier: 3-seed BiGRU ensemble on REMI tokens (original id G2-bigru-aug-ens3). A clip's
    BiGRU probability is the mean over its non-overlapping 512-token chunks, then over seeds.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np

from src.common import load_json
from src.paths import MIDI_ENSEMBLE


class MidiEmotionEnsemble:
    def __init__(self, folder: Path = MIDI_ENSEMBLE, device: str = "cpu"):
        import torch
        from src.symbolic.models import build
        from src.symbolic.tokenizer import special_ids, tokenizer
        folder = Path(folder)
        self.cfg = load_json(folder / "config.json")
        if not self.cfg or self.cfg.get("name") != "midi_emotion_ensemble":
            raise FileNotFoundError(f"No MIDI emotion ensemble bundle in {folder}")
        self.features = joblib.load(folder / self.cfg["feature_classifier"]["path"])
        self.device = torch.device(device)
        self.kind, self.net_cfg = self.cfg["sequence_classifier"]["kind"], self.cfg["config"]
        self.models = []
        for name in self.cfg["sequence_classifier"]["checkpoints"]:
            m = build(self.kind, len(tokenizer()), special_ids()["PAD"], self.net_cfg).to(self.device)
            m.load_state_dict(torch.load(folder / name, map_location=self.device, weights_only=True))
            self.models.append(m.eval())

    def feature_probabilities(self, blobs) -> np.ndarray:
        from src.symbolic.dataset import notes_and_pedal
        from src.symbolic.features import extract
        rows = []
        for b in blobs:
            notes, pedal, _ = notes_and_pedal(b)
            if not len(notes):
                raise ValueError("MIDI contains no pitched notes")
            f = extract(notes, pedal)
            rows.append([f[k] for k in self.features["features"]])
        x = np.asarray(rows, float)
        if not np.isfinite(x).all():
            raise ValueError("Non-finite symbolic features")
        model = self.features["model"]
        return model.predict_proba(x)[:, np.argsort(model.classes_)]

    def sequence_probabilities(self, blobs) -> np.ndarray:
        import torch
        from src.symbolic.sequence import aggregate, chunk_probabilities
        from src.symbolic.tokenizer import chunk_clip, classification_input, encode_midi
        L = self.net_cfg["context_length"]
        ids, masks, index = [], [], []
        for i, b in enumerate(blobs):
            seq = encode_midi(b)
            if not seq:
                raise ValueError("MIDI produced no tokens")
            for ch in chunk_clip(f"clip{i}", "", seq, L, None):
                x, m = classification_input(ch.ids, L)
                ids.append(x), masks.append(m), index.append(i)
        ids, masks = torch.tensor(np.stack(ids)), torch.tensor(np.stack(masks))
        return np.mean([aggregate(chunk_probabilities(m, ids, masks, device=self.device), np.asarray(index), len(blobs))
                        for m in self.models], axis=0)

    def probabilities(self, blobs) -> np.ndarray:
        blobs = list(blobs)
        return (self.feature_probabilities(blobs) + self.sequence_probabilities(blobs)) / 2
