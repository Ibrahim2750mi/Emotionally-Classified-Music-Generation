"""Per-axis ridge regression with a Gaussian residual link to emotion quadrants.

Used by the audio valence/arousal regressor (M6). The alpha of each axis is chosen by
song-grouped, class-stratified inner 3-fold CV; the residual standard deviation of the
chosen alpha's inner out-of-fold predictions turns a predicted value into P(axis > 0) =
Phi(pred / sigma), and the two axes combine into Q1..Q4 by an independence product.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
ALPHAS = (1, 10, 100, 1000, 10000)


def inner_folds(dev, a, k=3, seed=SEED):
    """Song-grouped, quadrant-stratified folds over the rows ``a`` of the development frame."""
    f = dev.frame.iloc[a]
    splitter = StratifiedGroupKFold(k, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros(len(a)), dev.y[a], f.group.to_numpy()))


def combine_axes(pv, pa):
    """Independence product of axis probabilities -> Q1..Q4 (Q1 happy, Q2 angry, Q3 sad, Q4 calm)."""
    p = np.column_stack([pv * pa, (1 - pv) * pa, (1 - pv) * (1 - pa), pv * (1 - pa)])
    return p / p.sum(1, keepdims=True)


def ridge_fit(dev, x, alphas=ALPHAS):
    """Fit on all rows of ``dev``: grouped inner alpha per axis + residual sd from inner OOF predictions."""
    a = np.arange(len(dev.frame))
    folds = inner_folds(dev, a, 3)
    models, sigma, chosen = [], [], []
    for j in range(2):
        target = dev.va[:, j]
        errors, oofs = {}, {}
        for alpha in alphas:
            o = np.zeros(len(a))
            for tr, te in folds:
                o[te] = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(x[tr], target[tr]).predict(x[te])
            errors[alpha], oofs[alpha] = float(np.mean((o - target) ** 2)), o
        best = min(errors, key=errors.get)
        chosen.append(best)
        sigma.append(float(np.std(oofs[best] - target)))
        models.append(make_pipeline(StandardScaler(), Ridge(alpha=best)).fit(x, target))
    return models, sigma, chosen


def ridge_predict(models, sigma, x):
    """Clipped valence/arousal and quadrant probabilities."""
    va = np.column_stack([np.clip(m.predict(x), -1, 1) for m in models])
    return va, combine_axes(norm.cdf(va[:, 0] / sigma[0]), norm.cdf(va[:, 1] / sigma[1]))
