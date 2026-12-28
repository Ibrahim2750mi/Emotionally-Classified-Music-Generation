"""Refit the selected MIDI emotion ensemble on the EMOPIA development pool (no test access).

Selection (results/model_selection/midi_selection.json; rule fixed before neural training): equal-weight
mean of the handcrafted-feature logistic regression (C = 0.03) and the augmented BiGRU 3-seed ensemble.
Each BiGRU seed is refit on train + validation for the epoch count its inner early stopping chose
(results/model_selection/midi_seed_results.csv); augmentation applies to train-partition clips only.

  python -m src.symbolic.pipeline tokenize          # data/cache/midi token cache
  python -m src.symbolic.ensemble_training          # use the CUDA environment for the BiGRU refits
Output: data/cache/training/midi_ensemble (same layout as models/midi_emotion_ensemble).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib

from src.common import enter_root, load_json, save_json, sha256_file, utc_now
from src.paths import TRAINING


def recipe():
    return load_json(Path(__file__).resolve().parents[2] / "configs" / "recognition_recipe.json")


def members(selection=None):
    return ["G1a-logistic", "G2-bigru-aug-ens3"]


def feature_classifier():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from src.symbolic.training import clip_table, feature_table
    cfg = recipe()["midi"]
    table = clip_table()
    feats = feature_table(print).set_index("clip_id").loc[table.clip_id][cfg["features"]]
    model = make_pipeline(StandardScaler(), LogisticRegression(C=cfg["C"], max_iter=5000))
    model.fit(feats.to_numpy(float), table.y.to_numpy())
    return dict(model=model, features=cfg["features"], trained_on="EMOPIA train+validation",
                hyperparameters=str(model))


def build(out: Path = TRAINING / "midi_ensemble", log=print):
    from src.symbolic.sequence import final_refit
    enter_root()
    names = members()
    neural = names[1]
    selected = recipe()["midi"]
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(feature_classifier(), out / "feature_classifier.joblib")
    paths = final_refit("gru", "-aug" in neural, selected["seeds"], selected["epochs"], log, out_dir=out)
    refit = load_json(out / "refit.json")
    cfg = dict(name="midi_emotion_ensemble", labels=["happy","angry","sad","calm"],
               feature_classifier=dict(path="feature_classifier.joblib"),
               sequence_classifier=dict(kind="gru"),
               **{k: refit[k] for k in ("seeds","epochs","config","clips","tokenizer_fingerprint","torch")})
    cfg["feature_classifier"]["sha256"] = sha256_file(out / "feature_classifier.joblib")
    cfg["sequence_classifier"]["checkpoints"] = {p.name: sha256_file(p) for p in paths}
    cfg["created"] = utc_now()
    save_json(out / "config.json", cfg)
    log(f"[MIDI ensemble] {names} -> {out}")
    return cfg


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=TRAINING / "midi_ensemble")
    build(p.parse_args().out)
