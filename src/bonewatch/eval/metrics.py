"""Small, honest evaluation helpers (Field 2 will extend this)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def bootstrap_auroc(y_true, y_score, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05):
    """AUROC with a percentile bootstrap confidence interval. Returns (point, low, high)."""
    y_true, y_score = np.asarray(y_true), np.asarray(y_score)
    rng = np.random.default_rng(seed)
    point = roc_auc_score(y_true, y_score)
    vals = []
    n = len(y_true)
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if len(np.unique(y_true[i])) < 2:
            continue
        vals.append(roc_auc_score(y_true[i], y_score[i]))
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(point), float(lo), float(hi)
