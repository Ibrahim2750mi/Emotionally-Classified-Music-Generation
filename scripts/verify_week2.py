"""Check selected bundles on development inputs, without scoring a held-out set."""
import csv
import io
import json
from zipfile import ZipFile

import numpy as np
import soundfile as sf
import torch

from src.interfaces import predict_audio_emotion, predict_symbolic_emotion, score_emotion_candidates
from src.paths import DEAM_AUDIO, DEAM_WINDOWS, EMOPIA_ARCHIVE, EMOPIA_SPLITS
from src.preprocessing.audio_processing import load_audio


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mert", action="store_true", help="Also check cached MERT regression")
    args = parser.parse_args()
    torch.set_num_threads(4)
    with DEAM_WINDOWS.open(encoding="utf-8-sig", newline="") as f:
        row = next(r for r in csv.DictReader(f) if r["split"] == "train")
    with ZipFile(DEAM_AUDIO) as archive:
        wave = load_audio(io.BytesIO(archive.read(row["source"])), 16000)
    start = int(row["start_ms"]) * 16
    sample = wave[start:start + 15 * 16000]
    if len(sample) < 15 * 16000:
        with DEAM_WINDOWS.open(encoding="utf-8-sig", newline="") as f:
            row = next(r for r in csv.DictReader(f) if r["split"] == "train" and int(r["start_ms"]) >= 15000)
        with ZipFile(DEAM_AUDIO) as archive:
            wave = load_audio(io.BytesIO(archive.read(row["source"])), 16000)
        start = max(0, int(row["start_ms"]) * 16 - 5 * 16000)
        sample = wave[start:start + 15 * 16000]
    assert len(sample) == 15 * 16000
    out = {}
    for seconds in (5, 10, 15):
        buf = io.BytesIO()
        sf.write(buf, sample[:seconds * 16000], 16000, format="WAV", subtype="FLOAT")
        buf.seek(0)
        result = predict_audio_emotion(buf)
        probs = list(result["probabilities"].values())
        assert np.isfinite(probs + [result["valence"], result["arousal"]]).all()
        assert abs(sum(probs) - 1) < 1e-6 and all(0 <= p <= 1 for p in probs)
        out[str(seconds)] = {k: result[k] for k in ("quadrant","probabilities","valence","arousal","padded")}
        out[str(seconds)]["windows"] = len(result["windows"])
    with EMOPIA_SPLITS.open(encoding="utf-8-sig", newline="") as f:
        ids = [r["clip_id"] for r in csv.DictReader(f) if r["split"] == "validation"][:2]
    with ZipFile(EMOPIA_ARCHIVE) as archive:
        midis = [archive.read(f"EMOPIA_2.2/midis/{i}.mid") for i in ids]
    result = predict_symbolic_emotion(midis[0])
    assert np.isfinite(list(result["probabilities"].values())).all()
    if args.mert:
        from src.interfaces import predict_valence_arousal
        buf = io.BytesIO()
        sf.write(buf, sample[:5 * 16000], 16000, format="WAV", subtype="FLOAT")
        buf.seek(0)
        va = predict_valence_arousal(buf)
        assert np.isfinite([va["valence"], va["arousal"]]).all()
        out["mert"] = {k: va[k] for k in ("model", "valence", "arousal")}
    out["midi"] = {k: result[k] for k in ("quadrant","probabilities","model")}
    out["ranking"] = score_emotion_candidates(midis, "calm")
    try:
        predict_audio_emotion(io.BytesIO(b"invalid"))
    except Exception:
        out["invalid_audio_rejected"] = True
    else:
        raise AssertionError("Invalid audio accepted")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
