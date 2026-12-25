"""Paired spatial block bootstrap for ROC-AUC comparisons."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import roc_auc_score


@dataclass(frozen=True)
class BootstrapResult:
    delta_obs: float
    delta_boot_mean: float
    ci_low: float
    ci_high: float
    p_boot: float
    significant_95: bool
    n_valid_boot: int


def paired_block_bootstrap_auc(
    y_true: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    blocks: np.ndarray,
    *,
    n_boot: int = 1000,
    random_state: int = 42,
) -> BootstrapResult:
    """Compare ``scores_a`` vs. ``scores_b`` via paired spatial block bootstrap.

    Whole spatial blocks are sampled with replacement so within-block spatial
    autocorrelation is preserved inside every bootstrap replicate.
    """
    y = np.asarray(y_true)
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)
    blk = np.asarray(blocks)
    if not (len(y) == len(a) == len(b) == len(blk)):
        raise ValueError("y_true, scores_a, scores_b, and blocks must share length")
    if n_boot < 1:
        raise ValueError("n_boot must be >= 1")

    delta_obs = float(roc_auc_score(y, a) - roc_auc_score(y, b))

    unique_blocks = np.unique(blk)
    block_indices = [np.flatnonzero(blk == bid) for bid in unique_blocks]
    n_blocks = len(block_indices)
    rng = np.random.default_rng(random_state)

    deltas: list[float] = []
    for _ in range(n_boot):
        drawn = rng.integers(0, n_blocks, size=n_blocks)
        idx = np.concatenate([block_indices[i] for i in drawn])
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        deltas.append(float(roc_auc_score(yb, a[idx]) - roc_auc_score(yb, b[idx])))

    if not deltas:
        raise ValueError("No valid bootstrap replicates contained both classes")

    arr = np.asarray(deltas, dtype=float)
    ci_low, ci_high = (float(v) for v in np.percentile(arr, [2.5, 97.5]))
    # Two-sided bootstrap sign p-value around zero
    p_pos = float(np.mean(arr >= 0.0))
    p_neg = float(np.mean(arr <= 0.0))
    p_boot = float(min(1.0, 2.0 * min(p_pos, p_neg)))
    significant_95 = (ci_low > 0.0) or (ci_high < 0.0)

    return BootstrapResult(
        delta_obs=delta_obs,
        delta_boot_mean=float(arr.mean()),
        ci_low=ci_low,
        ci_high=ci_high,
        p_boot=p_boot,
        significant_95=significant_95,
        n_valid_boot=len(arr),
    )
