import numpy as np
import pytest

from reverse_tick.metrics import block_bootstrap_ratio_ci, score_predictions, wilson_interval


def test_conditional_da_excludes_flat_but_all_hit_rate_counts_flat_wrong():
    result = score_predictions(np.array([1, -1, 1]), np.array([1, -1, 0]))
    assert result["correct"] == 2
    assert result["incorrect"] == 0
    assert result["flat"] == 1
    assert result["conditional_da"] == 1.0
    assert result["all_outcome_hit_rate"] == pytest.approx(2 / 3)
    assert result["flat_rate"] == pytest.approx(1 / 3)


def test_flats_all_scored_incorrect_for_full_hit_rate():
    result = score_predictions(np.array([1, -1]), np.array([0, 0]))
    assert result["conditional_da"] is None
    assert result["all_outcome_hit_rate"] == 0.0
    assert result["incorrect"] == 0
    assert result["flat"] == 2


def test_wilson_bounds_contain_observed_rate():
    low, high = wilson_interval(7, 10)
    assert low <= 0.7 <= high


def test_block_bootstrap_is_defined_for_directional_outcomes():
    ci = block_bootstrap_ratio_ci(np.array([1, 0, 1, 1]), np.array([1, 1, 1, 1]),
                                  n_resamples=100, block_length=2, seed=7)
    assert ci is not None and ci["lower"] <= 0.75 <= ci["upper"]
