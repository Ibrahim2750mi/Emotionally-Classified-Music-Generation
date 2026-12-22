"""Week 2 evaluation report built only from stored predictions (no model is run, no test is repeated).

Reads the saved test predictions of the one-time evaluations and the development (OOF / validation)
predictions, and writes per-class metrics, confusion matrices, class distributions, valence/arousal
error statistics and figures to results/evaluation/.

    python -m src.evaluation_report
"""
import json
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)

from src.paths import DEAM_FINAL, DEAM_WINDOWS, EMOPIA_FINAL, FINAL_EVALUATION, RESULTS, SELECTION

LABELS = ["happy", "angry", "sad", "calm"]
OUT = RESULTS / "evaluation"


def quadrant(v, a):
    """DEAM rule used by every module: Q1 happy v>=0,a>=0; Q2 angry v<0,a>=0; Q3 sad v<0,a<0; Q4 calm v>=0,a<0."""
    v, a = np.asarray(v), np.asarray(a)
    return np.where(a >= 0, np.where(v >= 0, 0, 1), np.where(v >= 0, 3, 2))


def classification(name, dataset, partition, y, prob, note=""):
    pred = np.asarray(prob).argmax(1)
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=range(4), zero_division=0)
    cm = confusion_matrix(y, pred, labels=range(4))
    return dict(model=name, dataset=dataset, partition=partition, n=int(len(y)), note=note,
                accuracy=accuracy_score(y, pred), balanced_accuracy=balanced_accuracy_score(y, pred),
                macro_f1=f1_score(y, pred, average="macro"), weighted_f1=f1_score(y, pred, average="weighted"),
                per_class={c: dict(precision=p[i], recall=r[i], f1=f[i], support=int(s[i])) for i, c in enumerate(LABELS)},
                confusion_matrix=cm.tolist(), class_distribution={c: int(n) for c, n in zip(LABELS, np.bincount(y, minlength=4))})


def regression(name, partition, true, pred):
    out = dict(model=name, dataset="DEAM", partition=partition, n=int(len(true)))
    for i, axis in enumerate(("valence", "arousal")):
        t, p = np.asarray(true)[:, i], np.asarray(pred)[:, i]
        out[axis] = dict(mae=float(np.abs(t - p).mean()), rmse=float(np.sqrt(((t - p) ** 2).mean())),
                         pearson_r=float(pearsonr(t, p)[0]), r2=float(1 - ((t - p) ** 2).sum() / ((t - t.mean()) ** 2).sum()))
    return out


def collect():
    windows = pd.read_csv(DEAM_WINDOWS).set_index("feature")
    test = pd.read_csv(DEAM_FINAL / "test_predictions.csv")
    truth = windows.loc[test.feature, ["valence", "arousal"]].to_numpy()
    y_test = quadrant(truth[:, 0], truth[:, 1])
    deployed = pd.read_csv(FINAL_EVALUATION / "earlier_modules" / "module2_1_test_predictions.csv").set_index("feature").loc[test.feature]
    oof = pd.read_csv(SELECTION / "audio_b0_oof_predictions.csv.gz")
    oof = oof[oof.model == "B0"]
    emopia = pd.read_csv(EMOPIA_FINAL / "test_predictions_dev_pool_refit.csv")
    midi_val = pd.read_csv(SELECTION / "midi_validation_predictions.csv")
    fusion = midi_val[midi_val.model == "F1-fusion"]
    g1a = midi_val[midi_val.model == "G1a-logistic"]
    y_oof = quadrant(oof.valence, oof.arousal)

    cls = [
        classification("audio_emotion_classifier (B0, train-partition bundle, deployed)", "DEAM", "historical test",
                       y_test, deployed[LABELS], "scored in Module 2.1; DEAM test windows were seen in earlier modules"),
        classification("B0 development-pool refit", "DEAM", "historical test", y_test, test[[f"B0:{c}" for c in LABELS]],
                       "one-time final evaluation"),
        classification("B0", "DEAM", "development 5-fold OOF", y_oof, oof[LABELS], "selection evidence"),
        classification("midi_emotion_ensemble (F1-fusion, dev-pool refit)", "EMOPIA", "locked test",
                       emopia.quadrant.str[1].astype(int).to_numpy() - 1, emopia[LABELS], "one-time final evaluation"),
        classification("F1-fusion (train-only members)", "EMOPIA", "validation", fusion.y.to_numpy(), fusion[LABELS],
                       "selection evidence"),
        classification("G1a-logistic (baseline)", "EMOPIA", "validation", g1a.y.to_numpy(), g1a[LABELS], "selection evidence"),
    ]
    reg = [regression("audio_valence_arousal_regressor (M6)", "historical test", truth,
                      test[["M6-mert+709-ridge:valence", "M6-mert+709-ridge:arousal"]].to_numpy()),
           regression("kernel ridge head of audio_emotion_classifier", "historical test", truth,
                      deployed[["pred_v", "pred_a"]].to_numpy())]
    early = FINAL_EVALUATION / "earlier_modules"
    cnn = pd.read_csv(early / "module2_cnn_test_predictions.csv")
    for name, d in cnn.groupby("model", sort=False):         # Module 2 V/A regressors; quadrant = signs of (v, a)
        y_true = quadrant(d.valence, d.arousal)
        onehot = np.eye(4)[quadrant(d.pred_valence, d.pred_arousal)]
        label = "spectrogram CNN baseline (Module 2)" if name == "CNN" else f"{name} (Module 2 log-mel baseline)"
        cls.append(classification(label, "DEAM", "historical test", y_true, onehot,
                                  "stored predictions; original checkpoint deleted, not re-scorable"))
        reg.append(regression(label, "historical test", d[["valence", "arousal"]].to_numpy(),
                              d[["pred_valence", "pred_arousal"]].to_numpy()))
    if {"pred_v", "pred_a"} <= set(oof):
        reg.append(regression("kernel ridge head (B0 OOF)", "development 5-fold OOF", oof[["valence", "arousal"]].to_numpy(),
                              oof[["pred_v", "pred_a"]].to_numpy()))
    return cls, reg


def figures(cls):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    shown = [c for c in cls if c["partition"] in ("historical test", "locked test") and "Module 2" not in c["model"]]
    shown += [c for c in cls if c["model"].startswith("spectrogram CNN")]
    fig, axes = plt.subplots(1, len(shown), figsize=(4.2 * len(shown), 4))
    for ax, c in zip(axes, shown):
        cm = np.asarray(c["confusion_matrix"])
        norm = cm / cm.sum(1, keepdims=True)
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{cm[i, j]}\n{norm[i, j]:.0%}", ha="center", va="center", fontsize=8,
                        color="white" if norm[i, j] > 0.6 else "black")
        ax.set(xticks=range(4), yticks=range(4), xticklabels=LABELS, yticklabels=LABELS, xlabel="predicted", ylabel="true")
        ax.set_title(f"{c['model'].split(' (')[0]}\n{c['dataset']} {c['partition']} (n={c['n']})", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "confusion_matrices.png", dpi=130)
    plt.close(fig)
    history = json.loads((FINAL_EVALUATION / "earlier_modules" / "module2_cnn_results.json").read_text())
    h = pd.DataFrame(history["cnn_history"])
    fig, ax = plt.subplots(figsize=(5, 3.4))
    ax.plot(h.epoch, h.train_mse, marker="o", ms=3, label="training MSE")
    ax.plot(h.epoch, h.validation_mse, marker="o", ms=3, label="validation MSE")
    ax.axvline(history["cnn_best_epoch"], color="grey", ls="--", lw=1, label=f"best epoch {history['cnn_best_epoch']}")
    ax.set(xlabel="epoch", ylabel="valence/arousal MSE", title="Spectrogram CNN baseline: stored training log")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "cnn_training_curve.png", dpi=130)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cls, reg = collect()
    rows = [dict(model=c["model"], dataset=c["dataset"], partition=c["partition"], n=c["n"], **{k: round(c[k], 4) for k in
            ("accuracy", "balanced_accuracy", "macro_f1", "weighted_f1")}) for c in cls]
    pd.DataFrame(rows).to_csv(OUT / "classification_summary.csv", index=False)
    pd.DataFrame([dict(model=c["model"], partition=c["partition"], label=l, **{k: round(v, 4) for k, v in m.items()})
                  for c in cls for l, m in c["per_class"].items()]).to_csv(OUT / "per_class_metrics.csv", index=False)
    pd.DataFrame([dict(model=r["model"], partition=r["partition"], n=r["n"], axis=ax, **{k: round(v, 4) for k, v in r[ax].items()})
                  for r in reg for ax in ("valence", "arousal")]).to_csv(OUT / "valence_arousal_metrics.csv", index=False)
    (OUT / "evaluation_report.json").write_text(json.dumps(dict(
        source="stored predictions only; no model was run and no test evaluation was repeated",
        classification=cls, regression=reg), indent=2, default=float), encoding="utf-8")
    figures(cls)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
