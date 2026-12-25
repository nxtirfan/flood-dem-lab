import numpy as np
import pytest
from scipy.spatial import cKDTree

from flood_dem_lab.spatial_cv import assign_quantile_blocks, buffered_spatial_splits


@pytest.mark.parametrize("n_grid", [3, 4, 5, 6])
def test_assign_quantile_blocks_range(n_grid: int):
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 10_000, size=600)
    y = rng.uniform(0, 10_000, size=600)
    blocks = assign_quantile_blocks(x, y, n_grid=n_grid)
    assert blocks.shape == (600,)
    assert blocks.min() >= 0
    assert blocks.max() < n_grid * n_grid
    assert len(np.unique(blocks)) == n_grid * n_grid


def test_buffered_splits_prevent_boundary_leakage():
    rng = np.random.default_rng(42)
    coords = rng.uniform(0, 10_000, size=(800, 2))
    blocks = assign_quantile_blocks(coords[:, 0], coords[:, 1], n_grid=4)

    for buffer_m in (0.0, 250.0, 500.0, 1000.0, 2000.0):
        splits = list(
            buffered_spatial_splits(
                coords, blocks, n_folds=4, buffer_m=buffer_m, random_state=42
            )
        )
        assert len(splits) == 4
        seen_test = []
        for train_idx, test_idx in splits:
            assert len(train_idx) > 0 and len(test_idx) > 0
            assert set(blocks[train_idx]).isdisjoint(set(blocks[test_idx]))
            seen_test.append(test_idx)
            if buffer_m > 0:
                tree = cKDTree(coords[test_idx])
                dists, _ = tree.query(coords[train_idx], k=1)
                assert float(dists.min()) >= buffer_m
        # Every sample is tested exactly once across folds
        all_tested = np.sort(np.concatenate(seen_test))
        assert np.array_equal(all_tested, np.arange(len(coords)))


def test_buffered_splits_deterministic():
    rng = np.random.default_rng(7)
    coords = rng.uniform(0, 5_000, size=(200, 2))
    blocks = assign_quantile_blocks(coords[:, 0], coords[:, 1], n_grid=4)

    s1 = list(buffered_spatial_splits(coords, blocks, buffer_m=300.0, random_state=99))
    s2 = list(buffered_spatial_splits(coords, blocks, buffer_m=300.0, random_state=99))
    for (tr1, te1), (tr2, te2) in zip(s1, s2):
        assert np.array_equal(tr1, tr2)
        assert np.array_equal(te1, te2)
