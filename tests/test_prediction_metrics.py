from __future__ import annotations

import numpy as np
import pytest

from reverse.validation.prediction_metrics import classification_metrics


def test_requested_metrics_use_standard_binary_definitions():
    prediction = np.array([1, 1, -1, -1], dtype=float)
    target = np.array([1, -1, 1, -1], dtype=float)
    result = classification_metrics(prediction, target, np.ones(4, dtype=bool),
                                    regimes=np.array(["low", "low", "high", "high"]))
    assert result["prediction_accuracy"] == 0.5
    assert result["sign_accuracy"] == 0.5
    assert result["hit_rate"] == 0.5
    assert result["precision"] == 0.5
    assert result["recall"] == 0.5
    assert result["specificity"] == 0.5
    assert result["f1_score"] == 0.5
    assert result["balanced_accuracy"] == 0.5
    assert result["selective_accuracy"] == 0.5
    assert result["out_of_sample_accuracy"] == 0.5
    assert result["cross_validation_accuracy"] is None
    assert result["regime_accuracy"] == 0.5
    assert result["prediction_consistency"] == pytest.approx(2.0 / 3.0)
    assert result["top_k_accuracy"] == 0.5
    assert result["coverage"] == 1.0


def test_undefined_metrics_are_null_not_fake_zeroes():
    result = classification_metrics(np.array([-1, -1]), np.array([-1, -1]),
                                    np.array([True, True]))
    assert result["precision"] is None
    assert result["recall"] is None
    assert result["specificity"] == 1.0
    assert result["f1_score"] is None
    assert result["balanced_accuracy"] is None


def test_full_coverage_is_enforced():
    with pytest.raises(ValueError, match="full coverage"):
        classification_metrics(np.array([1, 0]), np.array([1, -1]),
                               np.array([True, True]))
