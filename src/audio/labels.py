"""Window-level metrics and an equal-song-weighted summary."""
import numpy as np


LABELS = ["happy", "angry", "sad", "calm"]


def quadrants(y):
    positive_v, positive_a = y[:, 0] >= 0, y[:, 1] >= 0
    return np.where(positive_a, np.where(positive_v, 0, 1), np.where(positive_v, 3, 2))


def metrics(y, pred, songs):
    result = {}
    for index, axis in enumerate(["valence", "arousal"]):
        a, b = y[:, index].astype(float), pred[:, index].astype(float)
        error = b - a
        cov = np.mean((a - a.mean()) * (b - b.mean()))
        denom = a.var() + b.var() + (a.mean() - b.mean()) ** 2
        result[axis] = dict(mae=float(np.abs(error).mean()), rmse=float(np.sqrt(np.mean(error ** 2))),
                            r2=float(1 - np.mean(error ** 2) / a.var()) if a.var() else None,
                            pearson=float(cov / (a.std() * b.std())) if a.std() * b.std() else None,
                            ccc=float(2 * cov / denom) if denom else None)
    cm = np.zeros((4, 4), dtype=int)
    np.add.at(cm, (quadrants(y), quadrants(pred)), 1)
    total = cm.sum(0) + cm.sum(1)
    f1 = np.divide(2 * cm.diagonal(), total, out=np.zeros(4), where=total != 0)
    groups, idx, counts = np.unique(songs, return_inverse=True, return_counts=True)
    per_window_mse = np.mean((y - pred) ** 2, axis=1)
    result.update(mse=float(per_window_mse.mean()), accuracy=float(cm.trace() / cm.sum()),
                  macro_f1=float(f1.mean()), confusion=cm.tolist(), windows=len(y),
                  songs=len(groups), song_balanced_rmse=float(np.sqrt(np.mean(np.bincount(
                      idx, weights=per_window_mse) / counts))))
    return result
