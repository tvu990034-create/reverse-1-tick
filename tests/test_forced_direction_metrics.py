from __future__ import annotations

import numpy as np
import pytest

from reverse.validation.direction_metrics import forced_direction_diagnostics


def test_forced_accuracy_counts_dojis_and_abstentions_as_misses() -> None:
    score = np.array([1.0, -1.0, 1.0, 0.0, -1.0])
    target = np.array([1.0, -1.0, 0.0, 1.0, -1.0])
    eligible = np.array([True, True, True, True, False])

    result = forced_direction_diagnostics(
        score, target, eligible, np.ones(5, dtype=bool)
    )

    assert result["contiguous_outcomes"] == 4
    assert result["signals"] == 3
    assert result["correct"] == 2
    assert result["wrong"] == 2
    assert result["forced_accuracy"] == 0.5
    assert result["coverage"] == 0.75
    assert result["directional_outcomes"] == 3
    assert result["doji_outcomes"] == 1
    assert result["doji_rate"] == 0.25
    assert result["abstentions"] == 1


def test_forced_accuracy_excludes_gaps_when_eligibility_is_false() -> None:
    score = np.array([-1.0, 1.0, 1.0])
    target = np.array([-1.0, 1.0, 1.0])
    eligible = np.array([True, False, True])

    result = forced_direction_diagnostics(
        score, target, eligible, np.ones(3, dtype=bool)
    )

    assert result["contiguous_outcomes"] == 2
    assert result["correct"] == 2
    assert result["forced_accuracy"] == 1.0
    assert result["coverage"] == 1.0


def test_forced_accuracy_returns_none_for_empty_period() -> None:
    result = forced_direction_diagnostics(
        np.array([1.0, -1.0]),
        np.array([0.0, 0.0]),
        np.array([False, False]),
        np.array([True, True]),
    )

    assert result["contiguous_outcomes"] == 0
    assert result["forced_accuracy"] is None
    assert result["coverage"] == 0.0
    assert result["doji_rate"] is None


def test_forced_accuracy_rejects_misaligned_arrays() -> None:
    with pytest.raises(ValueError, match="lengths must match"):
        forced_direction_diagnostics(
            np.array([1.0]), np.array([1.0, -1.0]),
            np.array([True]), np.array([True])
        )


def test_forced_accuracy_rejects_non_directional_eligible_target() -> None:
    with pytest.raises(ValueError, match="eligible targets must be"):
        forced_direction_diagnostics(
            np.array([1.0]), np.array([0.25]),
            np.array([True]), np.array([True])
        )
