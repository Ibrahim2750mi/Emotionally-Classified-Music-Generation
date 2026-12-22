"""Final-test guards, exercised only with synthetic fixtures (no real test payload is opened)."""
import io
import json
import types
import zipfile

import numpy as np
import pandas as pd
import pretty_midi
import pytest

from src.audio import final_evaluation as audio_final
from src.symbolic import final_evaluation as sym_final

GOOD = sym_final.CONFIRM


def _selection(tmp_path, **extra):
    path = tmp_path / "selection.json"
    path.write_text(json.dumps(dict(status="completed", recommended="F1-fusion", **extra)))
    return path


@pytest.mark.parametrize("module", [sym_final, audio_final])
def test_guard_refuses_without_exact_confirmation(module, tmp_path):
    sel = _selection(tmp_path, classification=dict(recommended="B0"))
    for bad in ("", "yes", GOOD.lower(), GOOD + " "):
        with pytest.raises(SystemExit):
            module.check_guards(bad, tmp_path / "final", sel)


@pytest.mark.parametrize("module", [sym_final, audio_final])
def test_guard_refuses_second_run(module, tmp_path):
    sel = _selection(tmp_path, classification=dict(recommended="B0"))
    final = tmp_path / "final"
    final.mkdir()
    (final / "results.json").write_text("{}")
    with pytest.raises(SystemExit, match="already run"):
        module.check_guards(GOOD, final, sel)


@pytest.mark.parametrize("module", [sym_final, audio_final])
def test_guard_refuses_without_frozen_selection(module, tmp_path):
    with pytest.raises(SystemExit):
        module.check_guards(GOOD, tmp_path / "final", tmp_path / "missing.json")
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(dict(status="running")))
    with pytest.raises(SystemExit):
        module.check_guards(GOOD, tmp_path / "final", bad)


def _bundles(tmp_path):
    models, bundle = tmp_path / "models", tmp_path / "bundle"
    models.mkdir()
    bundle.mkdir()
    (models / "mert_ridge.joblib").write_bytes(b"synthetic")
    (bundle / "config.json").write_text("{}")
    (bundle / "feature_classifier.joblib").write_bytes(b"synthetic")
    return models, bundle


def test_guard_accepts_valid_state(tmp_path):
    sel = _selection(tmp_path, classification=dict(recommended="B0"))
    models, bundle = _bundles(tmp_path)
    assert sym_final.check_guards(GOOD, tmp_path / "final", sel, bundle)["recommended"] == "F1-fusion"
    assert audio_final.check_guards(GOOD, tmp_path / "final", sel, models)["status"] == "completed"


def test_guards_require_frozen_models(tmp_path):
    sel = _selection(tmp_path, classification=dict(recommended="B0"))
    with pytest.raises(SystemExit, match="regressor missing"):
        audio_final.check_guards(GOOD, tmp_path / "final", sel, tmp_path / "empty")
    with pytest.raises(SystemExit, match="bundle missing"):
        sym_final.check_guards(GOOD, tmp_path / "final", sel, tmp_path / "empty")


def test_real_test_evaluations_are_locked():
    """Both one-time evaluations are complete: their guards refuse even with the exact confirmation."""
    for module in (sym_final, audio_final):
        assert (module.FINAL / "results.json").is_file()
        with pytest.raises(SystemExit, match="already run"):
            module.check_guards(GOOD)


def test_mert_test_extraction_refuses_without_confirmation():
    from src.audio.mert_features import final_test_rows
    with pytest.raises(SystemExit):
        final_test_rows("")


def test_workflow_final_actions_refuse_before_running_anything(monkeypatch):
    from src import workflow
    calls = []
    monkeypatch.setattr(workflow, "_py", lambda *a: calls.append(a))
    args = types.SimpleNamespace(confirm="nope")
    for action in (workflow.a_final_test_audio, workflow.a_final_test_symbolic):
        with pytest.raises(SystemExit):
            action(args)
    assert calls == []
    assert "final" not in str(workflow.a_rebuild_caches.__code__.co_consts)


def _midi(velocity, base):
    pm = pretty_midi.PrettyMIDI(initial_tempo=120)
    inst = pretty_midi.Instrument(0)
    for i in range(32):
        inst.notes.append(pretty_midi.Note(velocity, base + (i % 5) * 2, i * 0.25, i * 0.25 + 0.4))
    pm.instruments.append(inst)
    buf = io.BytesIO()
    pm.write(buf)
    return buf.getvalue()


def test_symbolic_final_run_end_to_end_on_synthetic_fixture(tmp_path, monkeypatch):
    """Runs the full final-test code path on a synthetic split, archive and model."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from src.symbolic.features import extract
    from src.symbolic.dataset import notes_and_pedal
    rows, archive = [], tmp_path / "EMOPIA_fake.zip"
    with zipfile.ZipFile(archive, "w") as z:
        for q, (vel, base) in enumerate([(110, 72), (115, 48), (40, 45), (45, 70)], 1):
            for k in range(3):
                cid = f"Q{q}_{'abcdefghij' + str(q)}_{k}"
                z.writestr(f"EMOPIA_2.2/midis/{cid}.mid", _midi(vel - 3 * k, base + k))
                rows.append(dict(clip_id=cid, song=f"song{q}{k}", group=f"g{q}{k}", quadrant=f"Q{q}", split="test"))
    table = pd.DataFrame(rows)
    splits = tmp_path / "splits.csv"
    table.to_csv(splits, index=False)
    names, feats = None, []
    with zipfile.ZipFile(archive) as z:
        for cid in table.clip_id:
            f = extract(*notes_and_pedal(z.read(f"EMOPIA_2.2/midis/{cid}.mid"))[:2])
            names = names or sorted(f)
            feats.append([f[n] for n in names])
    y = table.quadrant.str[1].astype(int).to_numpy() - 1
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(np.asarray(feats), y)

    class FeatureOnly:                    # stands in for the ensemble: the feature member alone
        def probabilities(self, blobs):
            x = []
            for b in blobs:
                f = extract(*notes_and_pedal(b)[:2])
                x.append([f[n] for n in names])
            return model.predict_proba(np.asarray(x))

    _, bundle = _bundles(tmp_path)
    sel = _selection(tmp_path)
    monkeypatch.setattr(sym_final, "ARCHIVE", archive)
    monkeypatch.setattr(sym_final.S, "SPLITS", splits)
    monkeypatch.setattr(sym_final.S, "load_splits", lambda final=False: table.copy() if final else table.iloc[:0])
    kw = dict(log=lambda *_: None, final_dir=tmp_path / "final", selection_path=sel, bundle=bundle, runtime=FeatureOnly())
    with pytest.raises(SystemExit, match="bundle missing"):
        sym_final.run(GOOD, **dict(kw, bundle=tmp_path / "empty"))
    report = sym_final.run(GOOD, **kw)
    assert report["clips"] == 12 and report["dev_pool_refit"]["clip"]["accuracy"] == 1.0
    assert (tmp_path / "final" / "results.json").is_file()
    with pytest.raises(SystemExit, match="already run"):
        sym_final.run(GOOD, **kw)


def test_ridge_fit_chooses_inner_cv_alpha():
    """Regressor refit: per-axis alpha minimises grouped inner-CV MSE; quadrant probabilities sum to 1."""
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from src.audio.development import Development
    from src.audio.ridge import ALPHAS, inner_folds, ridge_fit, ridge_predict
    rng = np.random.default_rng(0)
    n = 240
    groups = np.repeat(np.arange(60), 4).astype(str)
    x = rng.normal(size=(n, 12))
    va = np.tanh(x[:, :2] @ np.array([[0.6, 0.1], [0.2, 0.7]]) + 0.1 * rng.normal(size=(n, 2)))
    frame = pd.DataFrame(dict(valence=va[:, 0], arousal=va[:, 1], group=groups, song=groups))
    dev = Development(frame, x, "synthetic")
    models, sigma, alphas = ridge_fit(dev, x)
    folds = inner_folds(dev, np.arange(n), 3)
    for j in range(2):
        mse = {}
        for alpha in ALPHAS:
            o = np.zeros(n)
            for tr, te in folds:
                o[te] = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(x[tr], va[tr, j]).predict(x[te])
            mse[alpha] = np.mean((o - va[:, j]) ** 2)
        assert alphas[j] == min(mse, key=mse.get) and sigma[j] > 0
    va_hat, p = ridge_predict(models, sigma, x)
    assert va_hat.shape == (n, 2) and np.allclose(p.sum(1), 1) and (np.abs(va_hat) <= 1).all()


# --- Historical-test cache preparation (synthetic fixtures only; real test payloads are never opened) ---

def test_historical_acoustic_build_requires_explicit_flag():
    from src.audio import acoustic_cache
    with pytest.raises(PermissionError):
        acoustic_cache.build_historical_test(historical_test=False)
    with pytest.raises(PermissionError):
        acoustic_cache.build("test")


def test_acoustic_cache_check_rejects_bad_caches(tmp_path):
    from src.audio.acoustic_cache import check_cache
    keys = ["1_15000.npy", "1_25000.npy", "2_15000.npy"]
    good = np.ones((3, 200), np.float32)
    cases = {
        "good": (keys, good),
        "duplicate": (["1_15000.npy", "1_15000.npy", "2_15000.npy"], good),
        "order": (keys[::-1], good),
        "shape": (keys, np.ones((3, 199), np.float32)),
        "nonfinite": (keys, np.where(np.eye(3, 200, dtype=bool), np.nan, 1).astype(np.float32)),
        "missing": (keys[:2], good[:2]),
    }
    result = {}
    for name, (k, x) in cases.items():
        path = tmp_path / f"{name}.npz"
        np.savez(path, keys=np.asarray(k, str), acoustic=x)
        result[name] = check_cache(path, keys)
    assert result["good"]["valid"] and not result["good"]["problems"]
    for name in ("duplicate", "order", "shape", "nonfinite", "missing"):
        assert not result[name]["valid"], name


def _audio_args(confirm=audio_final.CONFIRM):
    return types.SimpleNamespace(confirm=confirm, device="auto")


def _status(mert, acoustic):
    return dict(windows=3, mert=dict(valid=mert), acoustic=dict(valid=acoustic), music_embed_valid=True,
                v22_loader_missing=[], ready=mert and acoustic)


def test_final_test_audio_runs_guard_before_scoring(monkeypatch):
    from src import workflow
    calls = []
    monkeypatch.setattr(workflow, "_py", lambda *a, **k: calls.append(a))
    monkeypatch.setattr(audio_final, "check_guards", lambda confirm, *a, **k: calls.append(("guard",)) or {})
    workflow.a_final_test_audio(_audio_args())
    assert calls[0] == ("guard",) and calls[-1][:2] == ("-m", "src.audio.final_evaluation")


def test_final_test_run_refuses_before_refit_when_caches_missing(monkeypatch):
    """The DEAM run must stop at the preflight, before v22.final() refits B0."""
    import sys
    refits = []
    monkeypatch.setattr(audio_final, "check_guards", lambda confirm, *a, **k: {"classification": {"recommended": "B0"}})
    monkeypatch.setattr(audio_final, "test_cache_status", lambda *a, **k: _status(True, False))
    fake_v22 = types.SimpleNamespace(final=lambda: refits.append(1))
    monkeypatch.setitem(sys.modules, "src.audio.classifier_selection", fake_v22)
    import src.audio as audio_pkg
    monkeypatch.setattr(audio_pkg, "classifier_selection", fake_v22, raising=False)
    import joblib
    monkeypatch.setattr(joblib, "load", lambda p: {"module22_fingerprint": "fp"})
    from src.audio import development
    monkeypatch.setattr(development, "load_development", lambda: types.SimpleNamespace(fingerprint="fp"))
    from src.audio import dataset
    monkeypatch.setattr(dataset, "partition_rows", lambda test=False, path=None: (pd.DataFrame({"feature": ["a"]}), {}))
    with pytest.raises(SystemExit, match="not ready"):
        audio_final.run(audio_final.CONFIRM)
    assert refits == []
