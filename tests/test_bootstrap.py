import numpy as np

from flood_dem_lab.bootstrap import paired_block_bootstrap_auc


def _make_synthetic_data(seed: int = 0):
    rng = np.random.default_rng(seed)
    n_blocks = 16
    per_block = 40
    blocks = np.repeat(np.arange(n_blocks), per_block)
    y = rng.integers(0, 2, size=n_blocks * per_block)
    strong = y + rng.normal(0.0, 0.6, size=len(y))
    weak = y + rng.normal(0.0, 1.4, size=len(y))
    return y, strong, weak, blocks


def test_identical_scores_give_zero_delta():
    y, strong, _, blocks = _make_synthetic_data()
    res = paired_block_bootstrap_auc(y, strong, strong, blocks, n_boot=200, random_state=42)
    assert res.delta_obs == 0.0
    assert res.ci_low == 0.0
    assert res.ci_high == 0.0
    assert res.significant_95 is False


def test_stronger_scores_are_significant():
    y, strong, weak, blocks = _make_synthetic_data()
    res = paired_block_bootstrap_auc(y, strong, weak, blocks, n_boot=300, random_state=42)
    assert res.delta_obs > 0.05
    assert res.ci_low > 0.0
    assert res.significant_95 is True
    assert res.p_boot < 0.05
    assert res.n_valid_boot == 300


def test_bootstrap_is_reproducible():
    y, strong, weak, blocks = _make_synthetic_data()
    r1 = paired_block_bootstrap_auc(y, strong, weak, blocks, n_boot=150, random_state=123)
    r2 = paired_block_bootstrap_auc(y, strong, weak, blocks, n_boot=150, random_state=123)
    assert r1 == r2
