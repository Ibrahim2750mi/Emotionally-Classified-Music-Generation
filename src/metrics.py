"""Classification, probability, regression and paired-bootstrap metrics.

Confusion-derived scores and weighted regression metrics reuse the Module 2.2
implementations so historical and new numbers are computed identically.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (average_precision_score, confusion_matrix, log_loss,
                             roc_auc_score)

from src.audio.labels import quadrants
from src.audio.classifier_selection import continuous, scores
from src.common import LABELS

K = 4


def song_weights(songs):
    """Each song contributes total weight one, split evenly over its windows."""
    _, idx, counts = np.unique(np.asarray(songs), return_inverse=True, return_counts=True)
    return 1.0 / counts[idx]


def check_probabilities(p, n=None):
    p = np.asarray(p, dtype=float)
    if p.ndim != 2 or p.shape[1] != K or (n is not None and len(p) != n):
        raise ValueError(f"Expected probabilities shaped ({n}, {K}), got {p.shape}")
    if not np.isfinite(p).all() or (p < -1e-9).any() or not np.allclose(p.sum(1), 1, atol=1e-5):
        raise ValueError("Probabilities must be finite, non-negative and sum to one")
    return np.clip(p, 0, 1)


def expected_calibration_error(y, p, w=None, bins=15):
    """Top-label ECE with equal-width confidence bins."""
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    conf, pred = p.max(1), p.argmax(1)
    hit = (pred == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    which = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, bins - 1)
    total, ece = w.sum(), 0.0
    for b in range(bins):
        m = which == b
        if m.any():
            wb = w[m]
            ece += wb.sum() / total * abs(np.average(hit[m], weights=wb) - np.average(conf[m], weights=wb))
    return float(ece)


def classification(y, p=None, w=None, pred=None):
    """Full report. Probability metrics only when genuine probabilities are given."""
    y = np.asarray(y, int)
    if p is not None:
        p = check_probabilities(p, len(y))
        pred = p.argmax(1)
    if pred is None:
        raise ValueError("Need probabilities or hard predictions")
    pred = np.asarray(pred, int)
    cm = confusion_matrix(y, pred, labels=range(K), sample_weight=w)
    out = {k: float(v) for k, v in scores(cm).items()}
    support = cm.sum(1)
    f1 = np.array([out[f"{c}_f1"] for c in LABELS])
    out["weighted_f1"] = float((f1 * support).sum() / support.sum())
    out["n"] = int(len(y))
    out["confusion"] = np.round(cm, 6).tolist()
    if p is not None:
        onehot = np.eye(K)[y]
        ww = np.ones(len(y)) if w is None else np.asarray(w, float)
        clipped = np.clip(p, 1e-7, 1)
        clipped /= clipped.sum(1, keepdims=True)
        out["log_loss"] = float(log_loss(y, clipped, labels=range(K), sample_weight=ww))
        out["brier"] = float(np.average(((p - onehot) ** 2).sum(1), weights=ww))
        out["ece"] = expected_calibration_error(y, p, ww)
        aucs, aps = [], []
        for k, name in enumerate(LABELS):
            positive = y == k
            if positive.all() or not positive.any():
                auc = ap = np.nan
            else:
                auc = roc_auc_score(positive, p[:, k], sample_weight=ww)
                ap = average_precision_score(positive, p[:, k], sample_weight=ww)
            out[f"{name}_auroc"], out[f"{name}_ap"] = float(auc), float(ap)
            aucs.append(auc)
            aps.append(ap)
        out["macro_auroc"] = float(np.nanmean(aucs))
        out["macro_ap"] = float(np.nanmean(aps))
    return out


def axis_accuracy(y, pred, w=None):
    """Valence and arousal sign accuracy implied by quadrant predictions."""
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    pos_v = lambda q: np.isin(q, [0, 3])
    pos_a = lambda q: np.isin(q, [0, 1])
    return dict(valence_sign_accuracy=float(np.average(pos_v(y) == pos_v(pred), weights=w)),
                arousal_sign_accuracy=float(np.average(pos_a(y) == pos_a(pred), weights=w)))


def regression(y, pred, w=None):
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    return {k: float(v) for k, v in continuous(np.asarray(y, float), np.asarray(pred, float), w).items()}


def regression_as_quadrants(va_true, va_pred, w=None):
    """Sign-based quadrants with the project convention (zero counts as positive)."""
    y, pred = quadrants(np.asarray(va_true)), quadrants(np.asarray(va_pred))
    return {**classification(y, pred=pred, w=w), **axis_accuracy(y, pred, w)}


def _song_tables(y, pred, songs):
    names, idx = np.unique(np.asarray(songs), return_inverse=True)
    table = np.zeros((len(names), K, K))
    np.add.at(table, (idx, y, pred), 1)
    return table


def paired_bootstrap(y, pred_a, pred_b, songs, draws=2000, seed=42, metrics=("macro_f1", "balanced_accuracy",
                                                                                 "accuracy", "worst_recall")):
    """Resample songs with replacement; both models see the same resampled songs.

    Returns the observed difference (b - a), the percentile 95% interval and a
    one-sided bootstrap proportion of draws with no improvement.
    """
    y, pred_a, pred_b = (np.asarray(v, int) for v in (y, pred_a, pred_b))
    ta, tb = _song_tables(y, pred_a, songs), _song_tables(y, pred_b, songs)
    rng = np.random.default_rng(seed)
    n = len(ta)
    deltas = {m: [] for m in metrics}
    for _ in range(draws):
        ix = rng.integers(n, size=n)
        sa, sb = scores(ta[ix].sum(0)), scores(tb[ix].sum(0))
        for m in metrics:
            deltas[m].append(sb[m] - sa[m])
    observed_a, observed_b = scores(ta.sum(0)), scores(tb.sum(0))
    out = {}
    for m in metrics:
        d = np.asarray(deltas[m])
        out[m] = dict(delta=float(observed_b[m] - observed_a[m]), ci_low=float(np.quantile(d, .025)),
                      ci_high=float(np.quantile(d, .975)), p_no_gain=float(np.mean(d <= 0)))
    return out


def holm(pvalues):
    """Holm-Bonferroni adjusted p-values (family-wise error control)."""
    p = np.asarray(pvalues, float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adjusted[i] = running
    return adjusted.tolist()
