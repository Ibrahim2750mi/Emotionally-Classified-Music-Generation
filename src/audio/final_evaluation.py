"""ONE-TIME historical DEAM test evaluation of the frozen audio selections.

Completed on 2026-12-21; results and the completion marker are in results/final_evaluation/deam/.
The code stays as the record of the procedure and stays guarded (exact confirmation string;
an existing results.json is never recomputed; frozen selection and bundles must exist).

Frozen components (development selections only; fitted without test data):
  * classification: B0 (no Phase C/D candidate passed the pre-registered rule), refit on all 5,805
    development windows by ``src.audio.classifier_selection.final`` (results/final_evaluation/deam/
    b0_development_refit);
  * valence/arousal regression and candidate ranking: audio_valence_arousal_regressor (M6-mert+709-ridge).
The recorded run also scored the comparison models C2a-ridge and E1-B0+C2a; the C2a bundle was removed
in the 2026-12-21 cleanup (unselected), so this code scores B0 and M6 only.

M6 needs MERT embeddings of the 655 test windows (extracted only at this stage):
  python -m src.audio.mert_features final-test --confirm I-UNDERSTAND-THIS-USES-THE-LOCKED-TEST-SET
The DEAM test windows were already scored in Modules 2 and 2.1, so these are historical-test
results, not a pristine estimate.

  python -m src.audio.final_evaluation --confirm I-UNDERSTAND-THIS-USES-THE-LOCKED-TEST-SET
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.audio.labels import quadrants
from src import metrics as M
from src.common import LABELS, enter_root, load_json, save_frame, save_json, sha256_file, utc_now
from src.audio.ridge import ridge_fit, ridge_predict  # noqa: F401  (re-exported)
from src.paths import AUDIO_REGRESSOR, DEAM_FINAL, DEAM_FOLDS, MERT_TEST, SELECTION

CONFIRM = "I-UNDERSTAND-THIS-USES-THE-LOCKED-TEST-SET"
FINAL = DEAM_FINAL
MODELS = AUDIO_REGRESSOR
MERT_TEST_CACHE = MERT_TEST


def check_guards(confirm, final_dir=None, selection_path=None, models_dir=None):
    final_dir = final_dir or FINAL
    if confirm != CONFIRM:
        raise SystemExit(f"Refusing. The historical DEAM test set is used once. Pass --confirm {CONFIRM}")
    if (final_dir / "results.json").is_file():
        raise SystemExit("Final DEAM test already run; results are kept and never recomputed")
    sel = load_json(selection_path or SELECTION / "audio_experiments_selection.json")
    if not sel or sel.get("status") != "completed":
        raise SystemExit("No frozen audio model selection")
    if models_dir is not False and not ((models_dir or MODELS) / "mert_ridge.joblib").is_file():
        raise SystemExit("Frozen audio valence/arousal regressor missing (models/audio_valence_arousal_regressor)")
    return sel


def load_test_mert(keys, path=None):
    from src.audio.mert_features import validate
    from src.audio.regressor_training import mert_average
    path = Path(path or MERT_TEST_CACHE)
    if not path.is_file():
        raise SystemExit(f"Test-window MERT cache missing: {path}. Run python -m src.audio.mert_features final-test first")
    check = validate(path, keys)
    if not check["valid"]:
        raise SystemExit(f"Invalid test MERT cache: {check['problems']}")
    with np.load(path, allow_pickle=False) as z:
        return mert_average(z["stats"]), check


def test_cache_status(test=None):
    """Validate (never build) every historical-test input cache the final run reads.

    MERT test windows (data/cache/mert/test), raw 200-D acoustic descriptors
    (data/cache/acoustic/acoustic_test.npz) and the musical/MusiCNN cache
    (data/cache/audio_features/test.npz). All are fixed transforms; nothing is fitted on test data.
    """
    from src.audio.acoustic_cache import TEST_PATH, check_cache
    from src.audio.dataset import partition_rows, read_features
    from src.audio.mert_features import validate
    enter_root()
    if test is None:
        test, _ = partition_rows(test=True)
    keys = test.feature.tolist()
    missing = dict(valid=False, problems=["missing"])
    mert = Path(MERT_TEST_CACHE)
    status = dict(windows=len(keys),
                  mert=validate(mert, keys) if mert.is_file() else missing,
                  acoustic=check_cache(TEST_PATH, keys) if TEST_PATH.is_file() else missing)
    try:
        status["v22_loader_missing"] = read_features(test, audit_only=True, final=True)
        status["music_embed_valid"] = True
    except (OSError, ValueError, KeyError) as e:
        status["v22_loader_missing"], status["music_embed_valid"] = None, False
        status["music_embed_problem"] = str(e)
    status["ready"] = bool(status["mert"]["valid"] and status["acoustic"]["valid"] and status["music_embed_valid"]
                           and not status["v22_loader_missing"])
    return status


def score_bundle(bundle, x):
    return ridge_predict(bundle["models"], bundle["sigma"], x)


def run(confirm, mert_test_cache=None, log=print):
    import joblib
    sel = check_guards(confirm)
    if sel["classification"]["recommended"] != "B0":
        raise SystemExit("A non-B0 classifier was selected; add its final path before running")
    from src.audio import classifier_selection as v22
    from src.audio.dataset import partition_rows, read_features
    from src.audio.development import load_development
    enter_root()
    m6 = joblib.load(MODELS / "mert_ridge.joblib")
    dev = load_development()
    if m6["module22_fingerprint"] != dev.fingerprint:
        raise SystemExit("The frozen ridge bundle was fitted on a different development fingerprint")
    test, _ = partition_rows(test=True)
    test = test.reset_index(drop=True)
    # Preflight: every test input cache must exist and align before any model is refitted.
    if mert_test_cache is None:
        status = test_cache_status(test)
        if not status["ready"]:
            raise SystemExit(f"Historical test caches not ready: {json.dumps(status, default=str)}. "
                             "Run: python -m src.workflow final-test-audio --confirm ... (it prepares them)")
    mert_x, mert_check = load_test_mert(test.feature.tolist(), mert_test_cache)
    tx = read_features(test, final=True).astype(np.float64)
    log("[Final DEAM] B0: Module 2.2 final procedure (refit on all development windows)")
    v22.final()
    folder = v22.REFIT
    b0 = pd.read_csv(folder / "historical_predictions.csv", dtype={"song": str})
    b0 = b0.set_index("feature").loc[test.feature].reset_index()
    y = quadrants(test[["valence", "arousal"]].to_numpy())
    va_true = test[["valence", "arousal"]].to_numpy(float)
    songs = test.song.to_numpy()
    sw = M.song_weights(songs)
    log("[Final DEAM] Scoring the frozen M6 bundle")
    va_m6, p_m6 = score_bundle(m6, np.hstack([mert_x, tx]))
    preds = {"B0": b0[LABELS].to_numpy(float), "M6-mert+709-ridge": p_m6}
    regs = {"KR-709 (Module 2.2 regression)": b0[["pred_v", "pred_a"]].to_numpy(float), "M6-mert+709-ridge": va_m6}
    rows, reg_rows, per_class = [], [], []
    for name, p in preds.items():
        for unit, w in (("window", None), ("song", sw)):
            s = M.classification(y, p, w)
            s.update(M.axis_accuracy(y, p.argmax(1), w))
            rows.append(dict(model=name, unit=unit, **{k: v for k, v in s.items() if k != "confusion"},
                             confusion=json.dumps(s["confusion"])))
            if unit == "window":
                per_class += [dict(model=name, label=c, precision=s[f"{c}_precision"], recall=s[f"{c}_recall"],
                                   f1=s[f"{c}_f1"], auroc=s.get(f"{c}_auroc"), ap=s.get(f"{c}_ap")) for c in LABELS]
    for name, va in regs.items():
        for unit, w in (("window", None), ("song", sw)):
            reg_rows.append(dict(model=name, unit=unit, **M.regression(va_true, va, w)))
    boot = {}
    for name in ("M6-mert+709-ridge",):
        boot[f"{name} vs B0"] = M.paired_bootstrap(y, preds["B0"].argmax(1), preds[name].argmax(1), songs)
    FINAL.mkdir(parents=True, exist_ok=True)
    out = test[["feature", "song", "start_ms"]].copy()
    for name, p in preds.items():
        out[[f"{name}:{c}" for c in LABELS]] = p
    for name, va in regs.items():
        out[[f"{name}:valence", f"{name}:arousal"]] = va
    save_frame(out, FINAL / "test_predictions.csv")
    save_frame(pd.DataFrame(rows), FINAL / "classification_results.csv")
    save_frame(pd.DataFrame(reg_rows), FINAL / "regression_results.csv")
    save_frame(pd.DataFrame(per_class), FINAL / "per_class_metrics.csv")
    keep = ("accuracy", "macro_f1", "balanced_accuracy", "worst_recall", "macro_auroc", "macro_ap", "log_loss", "ece",
            "valence_sign_accuracy", "arousal_sign_accuracy")
    report = dict(created=utc_now(), test_windows=len(test), test_songs=int(test.song.nunique()),
                  caveat="DEAM test windows were scored in Modules 2 and 2.1; historical test, not pristine.",
                  selected=dict(classification="B0", regression="M6-mert+709-ridge", ranking="M6-mert+709-ridge"),
                  module22_fingerprint=dev.fingerprint, b0_folder=str(folder), mert_test_cache=mert_check,
                  bundles={"M6-mert+709-ridge": dict(alphas=m6["alphas"], sigma=m6["sigma"])},
                  fold_file_sha256=sha256_file(DEAM_FOLDS),
                  classification={r["model"]: {k: r[k] for k in keep} for r in rows if r["unit"] == "window"},
                  classification_song_weighted={r["model"]: {k: r[k] for k in keep} for r in rows if r["unit"] == "song"},
                  regression={r["model"]: {k: v for k, v in r.items() if k not in ("model", "unit")}
                              for r in reg_rows if r["unit"] == "window"},
                  paired_bootstrap_vs_b0=boot, selection=sel)
    save_json(FINAL / "results.json", report)
    b, r6 = report["classification"]["B0"], report["regression"]["M6-mert+709-ridge"]
    log(f"[Final DEAM] B0 test: acc={b['accuracy']:.4f} macroF1={b['macro_f1']:.4f} balanced={b['balanced_accuracy']:.4f}; "
        f"M6 V R2={r6['v_r2']:.3f} A R2={r6['a_r2']:.3f}")
    return report


if __name__ == "__main__":
    enter_root()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--confirm", default="")
    p.add_argument("--mert-test-cache")
    a = p.parse_args()
    run(a.confirm, a.mert_test_cache)
