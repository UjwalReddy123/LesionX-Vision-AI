"""Synthetic calibration metric tests."""
import numpy as np
import pytest
from src.analysis.calibration import brier_score, expected_calibration_error


def test_calibration_metrics_on_perfect_predictions():
    targets = np.array([0, 0, 1, 1])
    probabilities = np.array([0.0, 0.0, 1.0, 1.0])
    assert brier_score(targets, probabilities) == pytest.approx(0.0)
    assert expected_calibration_error(targets, probabilities) == pytest.approx(0.0)


def test_calibration_rejects_misaligned_inputs():
    with pytest.raises(ValueError):
        brier_score([0, 1], [0.2])
