"""Shared metrics, ridge link, trainer resume, atomic caches and the MERT pipeline (synthetic, no weights)."""
import json
import types

import numpy as np
import pytest
import soundfile as sf
import torch

from src import metrics as M
from src.common import Status, atomic_replace
from src.audio.ridge import combine_axes
from src.training import class_weights, epoch_order, fit, soft_cross_entropy


# ---------------------------------------------------------------- metrics
def test_classification_metrics_perfect_and_weighted():
    y = np.array([0, 1, 2, 3, 0, 1, 2, 3])
    p = np.eye(4)[y] * 0.97 + 0.0075
    s = M.classification(y, p)
    assert s["accuracy"] == 1 and s["macro_f1"] == 1 and s["worst_recall"] == 1
    assert s["macro_auroc"] == pytest.approx(1.0)
    assert s["log_loss"] < 0.1 and 0 <= s["ece"] < 0.1
    w = M.song_weights(np.array(["a", "a", "b", "b", "c", "c", "d", "d"]))
    assert np.allclose(np.bincount([0, 0, 1, 1, 2, 2, 3, 3], weights=w), w[0] * 2)


def test_probability_check_rejects_invalid():
    with pytest.raises(ValueError):
        M.check_probabilities(np.array([[0.5, 0.5, 0.5, 0.5]]))
    with pytest.raises(ValueError):
        M.check_probabilities(np.array([[np.nan, 0.5, 0.25, 0.25]]))


def test_paired_bootstrap_detects_gain_and_holm():
    rng = np.random.default_rng(0)
    songs = np.repeat(np.arange(200), 3).astype(str)
    y = rng.integers(0, 4, len(songs))
    weak = np.where(rng.random(len(y)) < 0.4, y, rng.integers(0, 4, len(y)))
    strong = np.where(rng.random(len(y)) < 0.8, y, rng.integers(0, 4, len(y)))
    out = M.paired_bootstrap(y, weak, strong, songs, draws=300)
    assert out["macro_f1"]["delta"] > 0.2 and out["macro_f1"]["p_no_gain"] < 0.01
    same = M.paired_bootstrap(y, weak, weak, songs, draws=100)
    assert same["macro_f1"]["delta"] == 0
    adj = M.holm([0.01, 0.04, 0.03])
    assert np.allclose(adj, [0.03, 0.06, 0.06])


def test_combine_axes_quadrant_convention():
    p = combine_axes(np.array([1.0, 0.0, 0.0, 1.0]), np.array([1.0, 1.0, 0.0, 0.0]))
    assert p.argmax(1).tolist() == [0, 1, 2, 3]      # happy, angry, sad, calm


def test_soft_cross_entropy_matches_hard_ce():
    logits = torch.randn(6, 4)
    y = torch.tensor([0, 1, 2, 3, 0, 1])
    hard = torch.nn.functional.cross_entropy(logits, y)
    soft = soft_cross_entropy(logits, torch.nn.functional.one_hot(y, 4).float())
    assert torch.allclose(hard, soft, atol=1e-6)


def test_class_weights_and_epoch_order_deterministic():
    w = class_weights(np.array([0, 0, 0, 1, 2, 3]))
    assert w[0] < w[1] and len(w) == 4
    assert (epoch_order(50, 1, 3) == epoch_order(50, 1, 3)).all()
    assert not (epoch_order(50, 1, 3) == epoch_order(50, 1, 4)).all()


# ----------------------------------------------------------------- trainer
def _toy():
    torch.manual_seed(0)
    x = torch.randn(64, 5)
    y = (x[:, 0] > 0).long()
    model = torch.nn.Linear(5, 2)

    def train_epoch(m, opt, epoch):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(m(x), y)
        loss.backward()
        opt.step()
        return dict(loss=loss.item())

    def validate(m):
        return dict(score=float((m(x).argmax(1) == y).float().mean()),
                    loss=float(torch.nn.functional.cross_entropy(m(x), y)))
    return model, train_epoch, validate


def test_trainer_resume_equals_uninterrupted(tmp_path):
    kw = dict(max_epochs=6, patience=10, lr=0.05, weight_decay=0.0, log=lambda *_: None, seed=1)
    m1, tr, va = _toy()
    full, hist_full, _ = fit(m1, train_epoch=tr, validate=va, checkpoint=None, **kw)
    m2, tr, va = _toy()
    ck = tmp_path / "resume.pt"
    fit(m2, train_epoch=tr, validate=va, checkpoint=ck, **dict(kw, max_epochs=3))
    saved = torch.load(ck, weights_only=False)
    saved["finished"] = False                                # simulate an interruption after epoch 3
    torch.save(saved, ck)
    m3, tr, va = _toy()
    resumed, hist, _ = fit(m3, train_epoch=tr, validate=va, checkpoint=ck, **kw)
    assert len(hist) == 6
    assert [round(h["train_loss"], 6) for h in hist] == [round(h["train_loss"], 6) for h in hist_full]


# ------------------------------------------------------------------ caches
def test_atomic_replace_and_status(tmp_path):
    tmp = tmp_path / "x.tmp"
    tmp.write_text("1")
    atomic_replace(tmp, tmp_path / "x.json")
    assert (tmp_path / "x.json").read_text() == "1" and not tmp.exists()
    s = Status(tmp_path / "status.json", "unit")
    s.set("E", "failed", error="boom")
    s.set("E", "completed")
    data = json.loads((tmp_path / "status.json").read_text())
    assert data["experiments"]["E"]["state"] == "completed" and "error" not in data["experiments"]["E"]
    with pytest.raises(ValueError):
        s.set("E", "weird")


# -------------------------------------------------------------------- MERT
class StubMERT(torch.nn.Module):
    """Mimics MERT's interface: 13 hidden states x 768 at ~75 Hz from 24 kHz input."""

    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv1d(1, 768, 400, stride=320)

    def forward(self, x, output_hidden_states=True):
        h = self.conv(x[:, None]).transpose(1, 2)
        return types.SimpleNamespace(hidden_states=tuple(h * (i + 1) for i in range(13)))


def test_mert_extract_resume_and_validate(tmp_path):
    from src.audio import mert_features as E
    audio = tmp_path / "audio"
    audio.mkdir()
    rate = 44100
    for song in ("1", "2"):
        t = np.arange(rate * 25) / rate
        sf.write(audio / f"{song}.wav", 0.3 * np.sin(2 * np.pi * 220 * int(song) * t), rate)
    rows = [dict(feature=f"{s}_{ms}.npy", song=s, source=f"{s}.wav", start_ms=str(ms))
            for s in ("1", "2") for ms in (0, 10000, 20000)]
    out = tmp_path / "out"
    rep = E.extract(rows, audio, out, "cpu", batch_size=2, shard_size=4, model=StubMERT())
    assert rep["valid"] and rep["windows"] == 6 and rep["frames_per_window"] in (749, 750)
    with np.load(out / "mert_v1_95m_windows.npz") as z:
        assert z["stats"].shape == (6, 13, 2, 768) and z["stats"].dtype == np.float16
        assert z["padded"].tolist() == [False, False, True] * 2       # last window runs past 25 s
    again = E.extract(rows, audio, out, "cpu", batch_size=2, shard_size=4, model=StubMERT())
    assert again["cache_hits"] == 2 and again["windows_computed"] == 0
    with pytest.raises(ValueError):                                      # different manifest, same folder
        E.extract(rows[:3], audio, out, "cpu", model=StubMERT())
    assert not E.validate(out / "mert_v1_95m_windows.npz", [r["feature"] for r in rows][::-1])["valid"]


def test_mert_window_mapping_and_normalisation():
    from src.audio import mert_features as E
    wave = np.arange(24000 * 30, dtype=np.float32)
    w = E.window(wave, 15000)
    assert w[0] == 24000 * 15 and len(w) == 240000
    n = E.normalise(np.random.default_rng(0).normal(3, 2, (2, 1000)).astype(np.float32))
    assert np.allclose(n.mean(1), 0, atol=1e-5) and np.allclose(n.std(1), 1, atol=1e-3)


def test_mert_load_requires_explicit_download(monkeypatch):
    from src.audio import mert_features as E
    import transformers

    def missing(*a, **k):
        assert k["local_files_only"] is True and k["revision"] == E.REVISION
        raise OSError("not cached")
    monkeypatch.setattr(transformers.AutoModel, "from_pretrained", missing)
    with pytest.raises(SystemExit):
        E.load_model(torch.device("cpu"), allow_download=False)


def test_mert_export_audio_contains_only_manifest_sources(tmp_path):
    import csv
    import zipfile
    from src.audio import mert_features as E
    src = tmp_path / "all.zip"
    with zipfile.ZipFile(src, "w") as z:
        for name in ("MEMD_audio/1.mp3", "MEMD_audio/2.mp3", "MEMD_audio/999.mp3"):
            z.writestr(name, name.encode())
    manifest = tmp_path / "m.csv"
    with manifest.open("w", newline="") as f:
        w = csv.DictWriter(f, ["feature", "song", "source", "start_ms"])
        w.writeheader()
        for s in ("1", "2"):
            w.writerow(dict(feature=f"{s}_0.npy", song=s, source=f"MEMD_audio/{s}.mp3", start_ms=0))
    out = E.export_audio(manifest, src, tmp_path / "dev.zip")
    with zipfile.ZipFile(out) as z:
        assert sorted(z.namelist()) == ["MEMD_audio/1.mp3", "MEMD_audio/2.mp3"]
        assert z.read("MEMD_audio/1.mp3") == b"MEMD_audio/1.mp3"
