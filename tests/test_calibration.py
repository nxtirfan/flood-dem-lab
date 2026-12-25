import numpy as np

from flood_dem_lab.calibration import expected_calibration_error, youden_threshold


def test_ece_zero_for_perfect_probabilities():
    y = np.array([0, 0, 1, 1, 0, 1])
    p = np.array([0.0, 0.0, 1.0, 1.0, 0.0, 1.0])
    assert expected_calibration_error(y, p, n_bins=10) == 0.0


def test_ece_bounded_and_nonzero_for_miscalibrated():
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    p = np.array([0.4, 0.4, 0.4, 0.4, 0.6, 0.6, 0.6, 0.6])
    ece = expected_calibration_error(y, p, n_bins=10)
    assert pytest_approx(ece, 0.4)


def test_youden_threshold_separates_clean_classes():
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    thr = youden_threshold(y, p)
    assert 0.3 < thr <= 0.7


def pytest_approx(val: float, expected: float, tol: float = 1e-12) -> bool:
    return abs(val - expected) < tol
