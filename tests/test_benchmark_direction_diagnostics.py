from __future__ import annotations

import numpy as np

from reverse.validation.direction_metrics import directional_diagnostics as _metrics


def test_direction_metrics_report_class_balance_and_constant_baselines() -> None:
    score = np.array([1.0, -1.0, -1.0, 1.0, 1.0])
    target = np.array([1.0, -1.0, 1.0, -1.0, 1.0])
    eligible = np.array([True, True, True, True, False])
    mask = np.ones(5, dtype=bool)
    volume = np.array([10.0, 20.0, 30.0, 40.0, 50.0])

    result = _metrics(score, target, eligible, mask, volume)

    assert result["signals"] == 4
    assert result["eligible_outcomes"] == 4
    assert result["accuracy"] == 0.5
    assert result["coverage"] == 1.0
    assert result["target_up"] == 2
    assert result["target_down"] == 2
    assert result["signal_up"] == 2
    assert result["signal_down"] == 2
    assert result["target_up_share"] == 0.5
    assert result["signal_up_share"] == 0.5
    assert result["always_up_accuracy"] == 0.5
    assert result["always_down_accuracy"] == 0.5
    assert result["best_constant_accuracy"] == 0.5
    assert result["accuracy_lift_vs_best_constant"] == 0.0
    assert result["balanced_accuracy"] == 0.5
    assert result["signal_volume_total"] == 100.0


def test_direction_metrics_separate_prediction_bias_from_target_balance() -> None:
    score = np.array([1.0, 1.0, 1.0, 0.0])
    target = np.array([1.0, -1.0, 1.0, -1.0])
    eligible = np.ones(4, dtype=bool)
    mask = np.ones(4, dtype=bool)
    volume = np.ones(4)

    result = _metrics(score, target, eligible, mask, volume)

    assert result["signals"] == 3
    assert result["coverage"] == 0.75
    assert result["accuracy"] == 2 / 3
    assert result["target_up_share"] == 0.5
    assert result["signal_up_share"] == 1.0
    assert result["signal_target_up_share_gap"] == 0.5
    assert result["balanced_accuracy"] == 0.5


def test_direction_metrics_handle_period_without_eligible_outcomes() -> None:
    result = _metrics(
        np.array([1.0, -1.0]),
        np.array([0.0, 0.0]),
        np.array([False, False]),
        np.array([True, True]),
        np.array([10.0, 10.0]),
    )

    assert result["signals"] == 0
    assert result["eligible_outcomes"] == 0
    assert result["accuracy"] is None
    assert result["target_up_share"] is None
    assert result["signal_up_share"] is None
    assert result["always_up_accuracy"] is None
    assert result["always_down_accuracy"] is None
    assert result["balanced_accuracy"] is None
