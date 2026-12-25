"""Quantile spatial blocking and distance-buffered cross-validation."""

from __future__ import annotations

from typing import Iterator

import numpy as np
from scipy.spatial import cKDTree


def assign_quantile_blocks(
    x: np.ndarray,
    y: np.ndarray,
    n_grid: int = 4,
) -> np.ndarray:
    """Assign each point to one of ``n_grid * n_grid`` quantile spatial blocks.

    Block IDs are encoded as ``row * n_grid + col`` in ``[0, n_grid**2 - 1]``.
    """
    if n_grid < 2:
        raise ValueError("n_grid must be >= 2")
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    if x_arr.shape != y_arr.shape or x_arr.ndim != 1:
        raise ValueError("x and y must be 1D arrays of equal length")
    if len(x_arr) < n_grid:
        raise ValueError("number of samples must be >= n_grid")

    quantiles = np.linspace(0.0, 1.0, n_grid + 1)[1:-1]
    x_edges = np.quantile(x_arr, quantiles)
    y_edges = np.quantile(y_arr, quantiles)
    cols = np.clip(np.digitize(x_arr, x_edges, right=False), 0, n_grid - 1)
    rows = np.clip(np.digitize(y_arr, y_edges, right=False), 0, n_grid - 1)
    return (rows * n_grid + cols).astype(np.int64)


def buffered_spatial_splits(
    coords_m: np.ndarray,
    blocks: np.ndarray,
    *,
    n_folds: int = 4,
    buffer_m: float = 0.0,
    random_state: int = 42,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield ``(train_idx, test_idx)`` splits grouped by spatial block.

    When ``buffer_m > 0``, any training point strictly closer than ``buffer_m``
    (Euclidean distance in the same metric units as ``coords_m``) to any test
    point in the fold is excluded to prevent boundary leakage.
    """
    coords = np.asarray(coords_m, dtype=float)
    blk = np.asarray(blocks)
    if coords.ndim != 2 or coords.shape[1] != 2:
        raise ValueError("coords_m must have shape (n_samples, 2)")
    if len(coords) != len(blk):
        raise ValueError("coords_m and blocks must have the same length")
    if buffer_m < 0:
        raise ValueError("buffer_m must be >= 0")

    unique_blocks = np.unique(blk)
    if n_folds < 2 or n_folds > len(unique_blocks):
        raise ValueError("n_folds must satisfy 2 <= n_folds <= number of unique blocks")

    rng = np.random.default_rng(random_state)
    shuffled = rng.permutation(unique_blocks)
    fold_blocks = np.array_split(shuffled, n_folds)
    all_idx = np.arange(len(blk))

    for val_blks in fold_blocks:
        test_mask = np.isin(blk, val_blks)
        train_mask = ~test_mask
        test_idx = all_idx[test_mask]
        train_idx = all_idx[train_mask]

        if buffer_m > 0 and len(train_idx) > 0 and len(test_idx) > 0:
            tree = cKDTree(coords[test_idx])
            dists, _ = tree.query(coords[train_idx], k=1)
            train_idx = train_idx[dists >= buffer_m]

        yield train_idx, test_idx
