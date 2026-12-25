"""Probability calibration and decision-threshold helpers."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_curve


def expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    n_bins: int = 10,
) -> float:
    """Compute equal-width Expected Calibration Error (ECE) in ``[0, 1]``."""
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_prob, dtype=float)
    if y.shape != p.shape or y.ndim != 1:
        raise ValueError("y_true and y_prob must be 1D arrays of equal length")
    if len(y) == 0:
        raise ValueError("y_true and y_prob must be non-empty")

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(y))
    for i in range(n_bins):
        low, high = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (p >= low) & (p <= high)
        else:
            mask = (p >= low) & (p < high)
        if np.any(mask):
            ece += (mask.sum() / n) * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return float(ece)


def youden_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Return threshold maximizing Youden's J statistic (TPR - FPR)."""
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    j_scores = tpr - fpr
    best_idx = int(np.argmax(j_scores))
    return float(thresholds[best_idx])
