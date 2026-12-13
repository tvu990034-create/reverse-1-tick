from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from reverse.validation.two_period_oos import (
    evaluate_two_period_oos,
    stationary_bootstrap_accuracy_ci,
)


def _synthetic_oos(n: int = 5_000):
    timestamps = pd.Series(pd.date_range("2027-01-01 02:00:00", periods=n, freq="5min"))
    targets = np.tile(np.array([1.0, -1.0]), n // 2 + 1)[:n]
    correct = np.arange(n) % 5 < 2  # 40% exact directional accuracy.
    scores = targets.copy()
    scores[~correct] *= -1.0
    eligible = np.ones(n, dtype=bool)
    outcomes = timestamps + pd.Timedelta(minutes=5)
    return timestamps, outcomes, scores, targets, eligible


def test_stationary_bootstrap_accuracy_ci_is_deterministic_and_below_chance():
    timestamps, _, scores, targets, _ = _synthetic_oos(2_500)
    emitted = np.ones(len(scores), dtype=bool)
    correct = (scores == targets).astype(float)

    first = stationary_bootstrap_accuracy_ci(
        correct,
        emitted,
        n_resamples=500,
        expected_block_length=25,
        seed=7,
    )
    second = stationary_bootstrap_accuracy_ci(
        correct,
        emitted,
        n_resamples=500,
        expected_block_length=25,
        seed=7,
    )

    assert first == second
    assert first["accuracy"] == pytest.approx(0.4, abs=0.01)
    assert first["upper_95"] is not None
    assert first["upper_95"] < 0.5


def test_two_period_oos_acceptance_requires_both_independent_periods_to_pass():
    decisions, outcomes, scores, targets, eligible = _synthetic_oos()
    evaluation = decisions.copy()

    result = evaluate_two_period_oos(
        decisions,
        outcomes,
        evaluation,
        scores,
        targets,
        eligible,
        consumed_through=decisions.iloc[0] - pd.Timedelta(minutes=5),
        min_signals_per_period=2_000,
        minimum_coverage=0.70,
        maximum_accuracy=0.45,
        bootstrap_resamples=500,
        expected_block_length=25,
        seed=11,
    )

    assert result["acceptance_met"] is True
    assert result["status"] == "accepted"
    assert result["periods_are_non_overlapping"] is True
    assert result["periods_are_chronological"] is True
    assert len(result["periods"]) == 2
    for period in result["periods"]:
        assert period["signals"] >= 2_000
        assert period["coverage"] >= 0.70
        assert period["accuracy"] <= 0.45
        assert period["stationary_block_bootstrap"]["upper_95"] < 0.50


def test_two_period_oos_embargoes_predictions_whose_target_crosses_boundary():
    decisions, outcomes, scores, targets, eligible = _synthetic_oos(200)
    result = evaluate_two_period_oos(
        decisions,
        outcomes,
        decisions,
        scores,
        targets,
        eligible,
        consumed_through=decisions.iloc[0] - pd.Timedelta(minutes=5),
        min_signals_per_period=50,
        maximum_accuracy=0.45,
        bootstrap_resamples=200,
        expected_block_length=10,
    )

    assert result["period_boundary"] == decisions.iloc[100].isoformat()
    first, second = result["periods"]
    assert first["signals"] == 99
    assert second["signals"] == 99
    assert first["end"] < second["start"]


def test_two_period_oos_never_counts_abstentions_as_directional_signals():
    decisions, outcomes, scores, targets, eligible = _synthetic_oos(5_000)
    scores[::2] = 0.0

    result = evaluate_two_period_oos(
        decisions,
        outcomes,
        decisions,
        scores,
        targets,
        eligible,
        consumed_through=decisions.iloc[0] - pd.Timedelta(minutes=5),
        min_signals_per_period=2_000,
        minimum_coverage=0.70,
        maximum_accuracy=0.45,
        bootstrap_resamples=200,
        expected_block_length=25,
    )

    assert result["acceptance_met"] is False
    assert all(period["coverage"] < 0.70 for period in result["periods"])
    assert all(period["signals"] < 2_000 for period in result["periods"])


def test_two_period_oos_rejects_evaluation_rows_at_or_before_consumed_cutoff():
    decisions, outcomes, scores, targets, eligible = _synthetic_oos(20)
    with pytest.raises(ValueError, match="strictly after consumed_through"):
        evaluate_two_period_oos(
            decisions,
            outcomes,
            decisions,
            scores,
            targets,
            eligible,
            consumed_through=decisions.iloc[0],
            min_signals_per_period=2,
            bootstrap_resamples=100,
            expected_block_length=5,
        )


def test_two_period_oos_rejects_non_chronological_decisions():
    decisions, outcomes, scores, targets, eligible = _synthetic_oos(20)
    shuffled = decisions.copy()
    shuffled.iloc[[2, 3]] = shuffled.iloc[[3, 2]].to_numpy()

    with pytest.raises(ValueError, match="unique and chronological"):
        evaluate_two_period_oos(
            shuffled,
            outcomes,
            decisions,
            scores,
            targets,
            eligible,
            consumed_through=decisions.iloc[0] - pd.Timedelta(minutes=5),
            min_signals_per_period=2,
            bootstrap_resamples=100,
            expected_block_length=5,
        )

def test_two_period_oos_never_borrows_target_rows_missing_from_fresh_stream():
    decisions, outcomes, scores, targets, eligible = _synthetic_oos(12)
    # Omit one target candle inside each period. The preceding decision must
    # be excluded even though its target remains in the full historical frame.
    evaluation = decisions.iloc[[0, 1, 2, 3, 5, 6, 7, 8, 10, 11]].reset_index(drop=True)
    result = evaluate_two_period_oos(
        decisions,
        outcomes,
        evaluation,
        scores,
        targets,
        eligible,
        consumed_through=decisions.iloc[0] - pd.Timedelta(minutes=5),
        min_signals_per_period=1,
        maximum_accuracy=1.0,
        bootstrap_resamples=200,
        expected_block_length=5,
    )

    assert result["periods"][0]["signals"] == 3
    assert result["periods"][1]["signals"] == 3


def test_two_period_oos_reports_insufficient_data_for_empty_new_stream():
    decisions, outcomes, scores, targets, eligible = _synthetic_oos(20)
    result = evaluate_two_period_oos(
        decisions,
        outcomes,
        decisions.iloc[:0],
        scores,
        targets,
        eligible,
        consumed_through=decisions.iloc[-1],
        min_signals_per_period=2,
        bootstrap_resamples=100,
        expected_block_length=5,
    )

    assert result["status"] == "insufficient_fresh_data"
    assert result["acceptance_met"] is False
    assert result["fresh_decision_bars"] == 0
    assert result["periods"] == []


def test_two_period_oos_rejects_eligible_outcome_with_wrong_timestamp():
    decisions, outcomes, scores, targets, eligible = _synthetic_oos(20)
    outcomes.iloc[5] = outcomes.iloc[5] + pd.Timedelta(minutes=5)

    with pytest.raises(ValueError, match="exactly five minutes after decisions"):
        evaluate_two_period_oos(
            decisions,
            outcomes,
            decisions,
            scores,
            targets,
            eligible,
            consumed_through=decisions.iloc[0] - pd.Timedelta(minutes=5),
            min_signals_per_period=2,
            bootstrap_resamples=100,
            expected_block_length=5,
        )
