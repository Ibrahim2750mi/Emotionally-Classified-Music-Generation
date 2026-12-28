"""Audio emotion classifier: features, window layout, partition checks and the deployed bundle."""
import csv
import hashlib
import io
from zipfile import ZipFile

import joblib
import numpy as np
import pytest
import soundfile as sf

from src import metrics as M
from src.audio.classifier import load_config, predict_file
from src.audio.descriptors import descriptors
from src.audio.features import music_features, patches
from src.audio.labels import LABELS, metrics, quadrants
from src.audio.windows import clip_layout, manifest
from src.paths import AUDIO_CLASSIFIER, DEAM_AUDIO, FINAL_EVALUATION, MUSICNN
from src.preprocessing.audio_processing import load_audio

HISTORICAL = FINAL_EVALUATION / "earlier_modules" / "module2_1_test_predictions.csv"


def test_descriptor_shape():
    mel = np.random.default_rng(3).normal(-42, 8, (64, 622)).astype("float32")
    x = descriptors(mel, 16000)
    assert x.shape == (200,) and np.isfinite(x).all()


def test_metrics_and_windows():
    y = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1], [0, 0]], float)
    assert quadrants(y).tolist() == [0, 1, 2, 3, 0]
    s = metrics(y, y.copy(), ["a", "a", "b", "c", "d"])
    assert s["accuracy"] == s["macro_f1"] == 1
    assert s["valence"]["rmse"] == 0 and s["arousal"]["ccc"] == pytest.approx(1)
    off, weights = clip_layout(21001, 10000)
    assert off == [0, 10000, 11001] and weights.sum() == 21001
    assert clip_layout(500, 10000)[0] == [0]


def test_split_leakage_fails(tmp_path):
    (tmp_path / "deam.csv").write_text("song,split\na,train\na,test\n")
    with pytest.raises(ValueError, match="crosses partitions"):
        manifest(tmp_path / "deam.csv", tmp_path / "summary.json")


def test_musical_features_and_patch_shapes():
    t = np.arange(160000) / 16000
    wave = np.sin(2 * np.pi * 440 * t).astype(np.float32)
    features = music_features(wave)
    assert features.shape == (109,) and np.isfinite(features).all() and features[:12].argmax() == 9
    patch = patches(wave)
    assert patch.shape == (3, 187, 96) and np.isfinite(patch).all()
    assert np.max(np.abs(patches(np.zeros_like(wave)))) == 0


def test_class_probability_metrics():
    probs = np.eye(4)[[1, 3, 2, 0]]
    score = M.classification(np.array([1, 3, 2, 0]), probs)
    assert score["accuracy"] == score["macro_f1"] == 1


@pytest.mark.skipif(not (AUDIO_CLASSIFIER / "config.json").is_file(), reason="requires trained audio bundle")
def test_deployed_bundle_integrity():
    cfg = load_config()
    assert cfg["name"] == "audio_emotion_classifier" and cfg["labels"] == list(LABELS)
    for name, digest in cfg["files"].items():
        assert hashlib.sha256((AUDIO_CLASSIFIER / name).read_bytes()).hexdigest() == digest
    widths = {"musical": 309, "fusion": 709}
    for name, view in {**cfg["classifiers"], **cfg["regressors"]}.items():
        model = joblib.load(AUDIO_CLASSIFIER / f"{name}.joblib")
        x = np.zeros((1, widths[view]))
        out = model.predict_proba(x) if name in cfg["classifiers"] else model.predict(x)
        assert out.shape == ((1, 4) if name in cfg["classifiers"] else (1, 2)) and np.isfinite(out).all()


def _window_wav(feature):
    rows, cfg = manifest()
    row = next(r for r in rows if r["feature"] == feature)
    rate = cfg["sample_rate"]
    with ZipFile(DEAM_AUDIO) as archive:
        signal = load_audio(io.BytesIO(archive.read(row["source"])), rate)
    start = round(int(row["start_ms"]) * rate / 1000)
    buf = io.BytesIO()
    sf.write(buf, signal[start:start + 10 * rate], rate, format="WAV", subtype="FLOAT")
    buf.seek(0)
    return buf, rate


@pytest.mark.skipif(not (DEAM_AUDIO.is_file() and MUSICNN.is_file() and (AUDIO_CLASSIFIER / "config.json").is_file()),
                    reason="requires local audio data and trained bundle")
def test_raw_audio_development_inference():
    """Check window aggregation, padding and invalid audio on a training recording."""
    rows, _ = manifest()
    row = next(r for r in rows if r["split"] == "train")
    buf, rate = _window_wav(row["feature"])
    out = predict_file(buf)
    assert not out["padded"] and len(out["windows"]) == 1
    assert np.isclose(sum(out["probabilities"].values()), 1)
    assert np.isfinite([out["valence"], out["arousal"]]).all()
    buf.seek(0)
    data, _ = sf.read(buf, dtype="float32")
    short = io.BytesIO()
    sf.write(short, data[:rate], rate, format="WAV", subtype="FLOAT")
    short.seek(0)
    result = predict_file(short)
    assert result["padded"] and len(result["windows"]) == 1
    silent = io.BytesIO()
    sf.write(silent, np.zeros(rate, np.float32), rate, format="WAV", subtype="FLOAT")
    silent.seek(0)
    with pytest.raises(ValueError, match="no audible"):
        predict_file(silent)
