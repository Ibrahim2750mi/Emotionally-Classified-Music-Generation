"""Train the deployed DEAM audio emotion classifier bundle (Module 2.1 recipe, frozen).

Bundle (models/audio_emotion_classifier):
  catboost_musical               CatBoost, 4 quadrants, musical view (200 acoustic + 109 musical = 309-D)
  catboost_fusion                CatBoost, 4 quadrants, fusion view (309-D + 400-D MusiCNN = 709-D)
  kernel_ridge_valence_arousal   Nystroem RBF kernel ridge, valence/arousal, fusion view
Quadrant probabilities are the mean of the two CatBoost heads. All heads are fitted on the DEAM train
partition with square-root inverse-frequency class weights. The combination was chosen on the validation
partition among 12 feature heads and two audio neural networks
(results/model_selection/audio_classifier_validation_selection.json).

  python -m src.audio.features              # data/cache/audio_features (resumable)
  python -m src.audio.classifier_training   # refit into data/cache/training/audio_classifier and compare
"""
from __future__ import annotations

import argparse
import io
import json
import time
from pathlib import Path
from zipfile import ZipFile

import joblib
import numpy as np
from catboost import CatBoostClassifier
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.audio.descriptors import descriptors
from src.audio.labels import quadrants
from src.audio.windows import manifest
from src.common import save_json, sha256_file, utc_now
from src.metrics import classification
from src.paths import AUDIO_CLASSIFIER, AUDIO_FEATURES, MEL_ARCHIVE, TRAINING

CLASSIFIERS = {"catboost_musical": "musical", "catboost_fusion": "fusion"}
REGRESSORS = {"kernel_ridge_valence_arousal": "fusion"}
ORIGINAL_IDS = {"catboost_musical": "Boost-musical", "catboost_fusion": "Boost-fusion",
                "kernel_ridge_valence_arousal": "Kernel-fusion"}


def views(base, music, embed):
    """Feature views: musical = 200 acoustic descriptors + 109 musical; fusion = musical + 400 MusiCNN."""
    musical = np.concatenate([base, music], axis=-1)
    return {"musical": musical, "fusion": np.concatenate([musical, embed], axis=-1)}


def split_data(split):
    rows, cfg = manifest()
    rows = [r for r in rows if r["split"] == split]
    with np.load(AUDIO_FEATURES / f"{split}.npz", allow_pickle=False) as saved:
        if saved["keys"].tolist() != [r["feature"] for r in rows]:
            raise ValueError("Feature cache order does not match the manifest")
        music, embed = saved["music"], saved["embed"]
    with ZipFile(MEL_ARCHIVE) as archive:
        base = np.stack([descriptors(np.load(io.BytesIO(archive.read(r["feature"])), allow_pickle=False),
                                     cfg["sample_rate"]) for r in rows])
    y = np.array([[float(r["valence"]), float(r["arousal"])] for r in rows], np.float32)
    return rows, views(base, music, embed), y


def build(name, dim, class_weight):
    if name.startswith("catboost"):
        return CatBoostClassifier(iterations=350, depth=5, learning_rate=.07, l2_leaf_reg=5, thread_count=4,
                                  random_seed=42, class_weights=class_weight.tolist(), verbose=False,
                                  allow_writing_files=False)
    return make_pipeline(StandardScaler(), Nystroem(kernel="rbf", gamma=0.5 / dim, n_components=400, random_state=42),
                         Ridge(alpha=1))


def train(out: Path = TRAINING / "audio_classifier", compare_with: Path = AUDIO_CLASSIFIER):
    """Refit the three heads on the train partition; report validation metrics and agreement with the bundle."""
    out.mkdir(parents=True, exist_ok=True)
    _, x, y = split_data("train")
    _, vx, vy = split_data("validation")
    q = quadrants(y)
    class_weight = np.sqrt(len(y) / (4 * np.bincount(q)))
    report = dict(created=utc_now(), trained_on=f"DEAM train partition ({len(y)} windows)", heads={})
    probabilities, va = [], None
    for name, view in {**CLASSIFIERS, **REGRESSORS}.items():
        t0 = time.perf_counter()
        model = build(name, x[view].shape[1], class_weight)
        model.fit(x[view], q if name in CLASSIFIERS else y)
        joblib.dump(model, out / f"{name}.joblib", compress=2)
        if name in CLASSIFIERS:
            probabilities.append(model.predict_proba(vx[view]))
        else:
            va = model.predict(vx[view]).clip(-1, 1)
        report["heads"][name] = dict(view=view, seconds=round(time.perf_counter() - t0, 1), original_id=ORIGINAL_IDS[name])
        print(f"[Audio classifier] {name} fitted in {report['heads'][name]['seconds']}s", flush=True)
    p = np.mean(probabilities, axis=0)
    s = classification(quadrants(vy), p)
    report["validation"] = dict(accuracy=s["accuracy"], macro_f1=s["macro_f1"], valence_mse=float(np.mean((va[:, 0] - vy[:, 0]) ** 2)),
                                arousal_mse=float(np.mean((va[:, 1] - vy[:, 1]) ** 2)))
    if (compare_with / "config.json").is_file():
        deployed = [joblib.load(compare_with / f"{n}.joblib") for n in CLASSIFIERS]
        p_dep = np.mean([m.predict_proba(vx[v]) for m, v in zip(deployed, CLASSIFIERS.values())], axis=0)
        report["agreement_with_deployed"] = dict(max_abs_probability_difference=float(np.abs(p - p_dep).max()),
                                                 argmax_agreement=float((p.argmax(1) == p_dep.argmax(1)).mean()))
    report["files"] = {f.name: sha256_file(f) for f in sorted(out.glob("*.joblib"))}
    save_json(out / "training_report.json", report)
    print(json.dumps(report["validation"], indent=1), flush=True)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=TRAINING / "audio_classifier")
    a = p.parse_args()
    with threadpool_limits(limits=4):
        train(a.out)
