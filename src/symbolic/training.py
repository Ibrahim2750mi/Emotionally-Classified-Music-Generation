"""Symbolic emotion recognition: handcrafted baseline, BiGRU and Transformer.

Selection uses the validation partition (and, for cheap handcrafted models, a
supplementary grouped CV over train+validation). The locked test partition is
only touched by ``final_test`` which requires an explicit confirmation flag.
Chunk probabilities are averaged to clip level; overlapping training chunks are
never evaluated.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src import metrics as M
from src.common import ROOT, Logger, Progress, Status, config_digest, save_frame, save_json, tracked, utc_now
from src.symbolic import splits as S
from src.symbolic.dataset import DATA, LABELS, OUT, QUADRANT_INDEX, notes_and_pedal
from src.symbolic.features import extract
from src.symbolic.pipeline import development_clips, read_clip_bytes

CONFIG = ROOT / "configs" / "midi_recognition.yaml"
STATUS = OUT / "status.json"


def load_config():
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def clip_table():
    table = S.load_splits()
    table["y"] = table.quadrant.map(QUADRANT_INDEX)
    return table


def evaluate(y, p, songs, extra=None):
    out = {}
    for unit, w in (("clip", None), ("song", M.song_weights(songs))):
        s = M.classification(y, p, w)
        s.update(M.axis_accuracy(y, p.argmax(1), w))
        out[unit] = s
    if extra:
        out.update(extra)
    return out


# ------------------------------------------------------------ handcrafted
def feature_table(log, force=False):
    path = DATA / "symbolic_features.csv"
    table = clip_table()
    if path.is_file() and not force:
        feats = pd.read_csv(path)
        if sorted(feats.clip_id) == sorted(table.clip_id):
            return feats
    clips, _ = development_clips()
    blobs = read_clip_bytes(clips)
    rows = []
    progress = Progress(len(clips), log, "Symbolic features")
    for i, c in enumerate(clips):
        notes, pedal, _ = notes_and_pedal(blobs[c.clip_id])
        rows.append(dict(clip_id=c.clip_id, **extract(notes, pedal)))   # identity kept only as the join key
        if (i + 1) % 200 == 0:
            progress.step(200)
    progress.step(len(clips) % 200, "done")
    feats = pd.DataFrame(rows)
    save_frame(feats, path)
    return feats


def handcrafted(log, force=False):
    cfg = load_config()["handcrafted"]
    status = Status(STATUS, "symbolic_recognition")
    with tracked(status, "G1-handcrafted", log):
        table = clip_table()
        feats = feature_table(log, force).set_index("clip_id").loc[table.clip_id]
        names = list(feats.columns)
        X, y, groups = feats.to_numpy(float), table.y.to_numpy(), table.group.to_numpy()
        if not np.isfinite(X).all():
            raise ValueError("Non-finite symbolic features")
        tr, va = (table.split == "train").to_numpy(), (table.split == "validation").to_numpy()
        # C for logistic regression by grouped CV inside the training partition only.
        inner = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(X[tr], y[tr], groups[tr]))
        cv_scores = {}
        for C in cfg["logistic_C_grid"]:
            oof = np.zeros((tr.sum(), 4))
            for a, b in inner:
                m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000)).fit(X[tr][a], y[tr][a])
                oof[b] = m.predict_proba(X[tr][b])
            cv_scores[C] = M.classification(y[tr], oof)["macro_f1"]
        best_C = max(cv_scores, key=cv_scores.get)
        models = {"G1a-logistic": make_pipeline(StandardScaler(), LogisticRegression(C=best_C, max_iter=5000)),
                  "G1b-random-forest": RandomForestClassifier(random_state=42, n_jobs=4, **cfg["random_forest"])}
        results, preds = {}, []
        for name, model in models.items():
            t0 = time.perf_counter()
            model.fit(X[tr], y[tr])
            train_s = time.perf_counter() - t0
            t0 = time.perf_counter()
            p = model.predict_proba(X[va])
            infer_ms = 1000 * (time.perf_counter() - t0) / va.sum()
            results[name] = evaluate(y[va], p, table.song[va].to_numpy(),
                                     dict(train_seconds=train_s, inference_ms_per_clip=infer_ms,
                                          parameters=int(sum(getattr(model[-1], "coef_", np.zeros(1)).size for _ in [0])) if name.endswith("logistic") else None))
            part = table[va][["clip_id", "song", "y"]].assign(model=name)
            part[LABELS] = p
            preds.append(part)
            log(f"{name}: validation macro F1={results[name]['clip']['macro_f1']:.4f} acc={results[name]['clip']['accuracy']:.4f}")
        # Supplementary grouped CV on the development pool (train+validation) for stability.
        dev = tr | va
        pool = {}
        folds = list(StratifiedGroupKFold(cfg["dev_pool_cv_folds"], shuffle=True, random_state=42).split(X[dev], y[dev], groups[dev]))
        for name, model in models.items():
            oof = np.zeros((dev.sum(), 4))
            for a, b in folds:
                m = (make_pipeline(StandardScaler(), LogisticRegression(C=best_C, max_iter=5000)) if name.endswith("logistic")
                     else RandomForestClassifier(random_state=42, n_jobs=4, **cfg["random_forest"]))
                m.fit(X[dev][a], y[dev][a])
                oof[b] = m.predict_proba(X[dev][b])
            fold_f1 = [M.classification(y[dev][b], oof[b])["macro_f1"] for _, b in folds]
            pool[name] = dict(**{k: v for k, v in M.classification(y[dev], oof).items() if k != "confusion"},
                              fold_macro_f1_mean=float(np.mean(fold_f1)), fold_macro_f1_std=float(np.std(fold_f1, ddof=1)))
        rf = models["G1b-random-forest"]
        importance = sorted(zip(names, rf.feature_importances_), key=lambda kv: -kv[1])[:15]
        lr_coef = models["G1a-logistic"][-1].coef_
        report = dict(created=utc_now(), features=names, n_features=len(names), logistic_C_cv=cv_scores, selected_C=best_C,
                      validation=results, development_pool_cv=pool, top_random_forest_importances=importance,
                      logistic_parameters=int(lr_coef.size + 4), scope="trained on train; scored on validation", status="completed")
        save_json(OUT / "handcrafted" / "results.json", report)
        import joblib
        for name, model in models.items():   # fitted on the training partition only
            joblib.dump(dict(model=model, features=names, labels=LABELS, feature_digest=config_digest(names),
                             trained_on="EMOPIA train partition", created=utc_now()), OUT / "handcrafted" / f"{name}.joblib")
        save_frame(pd.concat(preds), OUT / "handcrafted" / "validation_predictions.csv")
    return report


def _flat(r):
    out = {}
    for unit in ("clip", "song"):
        for k, v in r[unit].items():
            out[f"{unit}_{k}"] = str(v) if k == "confusion" else v
    for k in ("train_seconds", "inference_ms_per_clip", "parameters", "best_epoch"):
        if k in r:
            out[k] = r[k]
    return out


# Neural models and the comparison live in sequence.py; lazily re-exported for existing callers.
_SEQUENCE_NAMES = {"aggregate", "chunk_arrays", "chunk_probabilities", "compare", "final_refit", "pilot", "train_sequence"}


def __getattr__(name):
    if name in _SEQUENCE_NAMES:
        from src.symbolic import sequence
        return getattr(sequence, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


if __name__ == "__main__":
    from src.common import enter_root
    from src.symbolic.sequence import compare, pilot, train_sequence
    enter_root()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["features", "handcrafted", "gru", "transformer", "pilot", "compare", "sweep"])
    p.add_argument("--seed", type=int)
    p.add_argument("--seeds", type=int, nargs="*")
    p.add_argument("--max-epochs", type=int)
    p.add_argument("--augment", action="store_true")
    p.add_argument("--device", default="auto")
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    log = Logger("Symbolic", OUT / "logs" / "symbolic.log")
    if a.action == "features":
        feature_table(log, a.force)
    elif a.action == "handcrafted":
        handcrafted(log, a.force)
    elif a.action in ("gru", "transformer"):
        for seed in (a.seeds or [a.seed or load_config()["seed"]]):
            train_sequence(a.action, log, seed, a.max_epochs, a.force, a.augment, a.device)
    elif a.action == "sweep":     # pre-declared neural grid: 2 architectures x {plain, augmented} x 3 seeds
        for kind in ("gru", "transformer"):
            for augment in (False, True):
                for seed in load_config()["seeds"]:
                    train_sequence(kind, log, seed, a.max_epochs, a.force, augment, a.device)
        compare(log)
    elif a.action == "pilot":
        pilot("gru", log, device=a.device)
        pilot("transformer", log, device=a.device)
    else:
        compare(log)
