from __future__ import annotations

import numpy as np
import pandas as pd

from reverse.worst_predictor.statistical_slop import (
    STATISTICAL_SLOP_COUNT,
    STATISTICAL_SLOP_LOOKBACK,
    STATISTICAL_SLOP_MIN_HISTORY,
    apply_inverse_of_best_statistical_slop,
    apply_frozen_2023_best_statistical_slop,
    apply_frozen_2023_stable_best_statistical_slop,
    apply_frozen_2023_quartile_stable_best_statistical_slop,
    apply_frozen_2023_octile_stable_best_statistical_slop,
    generate_statistical_slop_votes,
    select_rolling_best_then_invert_statistical_slop,
    select_frozen_best_then_invert_statistical_slop,
    select_frozen_stable_best_then_invert_statistical_slop,
    select_frozen_quartile_stable_best_then_invert_statistical_slop,
    select_frozen_octile_stable_best_then_invert_statistical_slop,
    select_frozen_worst_then_keep_statistical_slop,
    apply_frozen_2023_worst_statistical_slop,
)


def _bars(n: int = 640) -> pd.DataFrame:
    rng = np.random.default_rng(20261211)
    close = 1000.0 + np.cumsum(rng.normal(0.0, 1.7, n))
    open_ = close + rng.normal(0.0, 0.8, n)
    high = np.maximum(open_, close) + rng.uniform(0.05, 1.1, n)
    low = np.minimum(open_, close) - rng.uniform(0.05, 1.1, n)
    volume = rng.lognormal(mean=6.0, sigma=0.7, size=n)
    return pd.DataFrame({
        "timestamp": pd.date_range("2024-01-02 09:00", periods=n, freq="5min"),
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "volume": volume,
    })


def _base(bars: pd.DataFrame) -> np.ndarray:
    close = bars["close"].to_numpy(dtype=float)
    open_ = bars["open"].to_numpy(dtype=float)
    return np.where(close >= open_, 1, -1).astype(np.int8)


def test_statistical_catalog_contains_exactly_4000_unique_slops() -> None:
    bars = _bars(180)
    votes, names = generate_statistical_slop_votes(bars, _base(bars))
    assert STATISTICAL_SLOP_COUNT == 4000
    assert votes.shape == (len(bars), 4000)
    assert len(names) == 4000
    assert len(set(names)) == 4000
    assert not any(name.startswith("base_signal__") for name in names)
    assert any(name.startswith("volume_weighted_body_return__") for name in names)
    assert any("jarque_bera_direction" in name for name in names)
    assert any("signed_shannon_entropy" in name for name in names)
    assert np.isin(votes, (-1, 1)).all()




def test_pathological_statistical_pairs_are_exact_sign_inverses() -> None:
    bars = _bars(300)
    votes, names = generate_statistical_slop_votes(bars, _base(bars))
    for direct_name, inverse_name in [["gaussian_ci_lower_bound","inverse_gaussian_ci_lower_bound"],["gaussian_ci_upper_bound","inverse_gaussian_ci_upper_bound"],["lag2_autocorrelation_projection","inverse_lag2_autocorrelation_projection"],["alternating_sample_difference","inverse_alternating_sample_difference"],["stale_endpoint_extrapolation","inverse_stale_endpoint_extrapolation"],["median_mad_breakout","inverse_median_mad_breakout"],["signed_shannon_entropy","inverse_signed_shannon_entropy"],["excess_kurtosis_deviation","inverse_excess_kurtosis_deviation"],["jarque_bera_direction","inverse_jarque_bera_direction"],["quantile_skew_direction","inverse_quantile_skew_direction"]]:
        direct = names.index(f"body_return__{direct_name}__w24")
        inverse = names.index(f"body_return__{inverse_name}__w24")
        np.testing.assert_array_equal(votes[:, direct], -votes[:, inverse])


def test_inverse_best_statistical_selector_keeps_full_coverage() -> None:
    bars = _bars()
    prediction, diagnostics = apply_inverse_of_best_statistical_slop(bars, _base(bars))
    assert prediction.shape == (len(bars),)
    assert np.isin(prediction, (-1, 1)).all()
    assert diagnostics["statistical_slop_count"] == 4000
    assert diagnostics["selection_lookback"] == STATISTICAL_SLOP_LOOKBACK
    assert diagnostics["minimum_history"] == STATISTICAL_SLOP_MIN_HISTORY
    assert diagnostics["scored_outcomes"] > STATISTICAL_SLOP_MIN_HISTORY
    assert diagnostics["warmup_predictions"] >= STATISTICAL_SLOP_MIN_HISTORY



def test_selector_inverts_the_highest_accuracy_prior_expert() -> None:
    n = 180
    bars = pd.DataFrame({
        "timestamp": pd.date_range("2024-01-02 09:00", periods=n, freq="5min"),
        "open": np.full(n, 1000.0),
        "high": np.full(n, 1002.0),
        "low": np.full(n, 999.0),
        "close": np.full(n, 1001.0),
        "volume": np.full(n, 100.0),
    })
    base = np.ones(n, dtype=np.int8)
    votes = np.full((n, STATISTICAL_SLOP_COUNT), -1, dtype=np.int8)
    votes[:, 0] = 1
    names = tuple(f"candidate_{i}" for i in range(STATISTICAL_SLOP_COUNT))

    prediction, diagnostics = select_rolling_best_then_invert_statistical_slop(
        bars, votes, base, names
    )

    assert np.isin(prediction, (-1, 1)).all()
    np.testing.assert_array_equal(
        prediction[STATISTICAL_SLOP_MIN_HISTORY:],
        -votes[STATISTICAL_SLOP_MIN_HISTORY:, 0],
    )
    assert diagnostics["selection_objective"] == "highest trailing prequential accuracy"
    assert diagnostics["output_transform"] == "negate selected expert forecast"
    assert diagnostics["top_selected_slops"][0]["name"] == "candidate_0"




def test_frozen_selector_chooses_training_winner_and_inverts_it() -> None:
    n = 240
    target = np.where(np.arange(n) % 2 == 0, 1, -1).astype(np.int8)
    votes = np.full((n, STATISTICAL_SLOP_COUNT), -1, dtype=np.int8)
    votes[:, 0] = target
    votes[:, 1] = -target
    names = tuple(f"candidate_{i}" for i in range(STATISTICAL_SLOP_COUNT))
    selection_mask = np.arange(n) < 160

    prediction, diagnostics = select_frozen_best_then_invert_statistical_slop(
        votes, target, selection_mask, names
    )

    np.testing.assert_array_equal(prediction, -target)
    assert diagnostics["selected_index"] == 0
    assert diagnostics["selected_name"] == "candidate_0"
    assert diagnostics["training_accuracy"] == 1.0
    assert diagnostics["output_transform"] == "negate selected candidate forecast"




def test_frozen_2023_selector_produces_full_coverage_and_reports_development_period() -> None:
    bars = _bars(640)
    prediction, diagnostics = apply_frozen_2023_best_statistical_slop(bars, _base(bars))
    assert prediction.shape == (len(bars),)
    assert np.isin(prediction, (-1, 1)).all()
    assert diagnostics["selection_period"] == "first 60% chronological fallback"
    assert diagnostics["training_observations"] >= 300
    assert diagnostics["evaluation_rows"] > 0
    assert diagnostics["output_transform"] == "negate selected candidate forecast"




def test_frozen_worst_selector_supports_balanced_accuracy_objective() -> None:
    n = 120
    target = np.concatenate((np.ones(90), -np.ones(30))).astype(np.int8)
    votes = np.ones((n, STATISTICAL_SLOP_COUNT), dtype=np.int8)
    votes[:, 0] = -1
    votes[:, 1] = -1
    votes[:40, 1] = 1
    votes[90:, 1] = 1
    names = tuple(f"candidate_{i}" for i in range(STATISTICAL_SLOP_COUNT))
    mask = np.ones(n, dtype=bool)

    _, accuracy_diagnostics = select_frozen_worst_then_keep_statistical_slop(
        votes, target, mask, names, criterion="accuracy"
    )
    _, balanced_diagnostics = select_frozen_worst_then_keep_statistical_slop(
        votes, target, mask, names, criterion="balanced_accuracy"
    )

    assert accuracy_diagnostics["selected_index"] == 0
    assert balanced_diagnostics["selected_index"] == 1
    assert balanced_diagnostics["selection_criterion"] == "balanced_accuracy"
    assert balanced_diagnostics["training_balanced_accuracy"] < accuracy_diagnostics["training_balanced_accuracy"]








def test_octile_stable_best_selector_maximizes_worst_of_eight_blocks() -> None:
    n = 320
    target = np.where(np.arange(n) % 2 == 0, 1, -1).astype(np.int8)
    votes = np.ones((n, STATISTICAL_SLOP_COUNT), dtype=np.int8)
    votes[:, 0] = target
    votes[::5, 0] *= -1
    votes[:, 1] = target
    votes[280:, 1] *= -1
    names = tuple(f"candidate_{i}" for i in range(STATISTICAL_SLOP_COUNT))
    mask = np.ones(n, dtype=bool)

    prediction, diagnostics = select_frozen_octile_stable_best_then_invert_statistical_slop(
        votes, target, mask, names
    )

    np.testing.assert_array_equal(prediction, -votes[:, 0])
    assert diagnostics["selected_index"] == 0
    assert diagnostics["selected_name"] == "candidate_0"
    np.testing.assert_allclose(diagnostics["block_accuracies"], [0.8] * 8)
    assert diagnostics["worst_block_accuracy"] == 0.8


def test_octile_stable_best_wrapper_keeps_full_binary_coverage() -> None:
    bars = _bars(640)
    prediction, diagnostics = apply_frozen_2023_octile_stable_best_statistical_slop(
        bars, _base(bars)
    )
    assert prediction.shape == (len(bars),)
    assert np.isin(prediction, (-1, 1)).all()
    assert diagnostics["selection_method"].startswith("frozen best expert by max-min")
    assert len(diagnostics["block_accuracies"]) == 8
    assert diagnostics["evaluation_rows"] > 0


def test_quartile_stable_best_selector_maximizes_worst_of_four_blocks() -> None:
    n = 200
    target = np.where(np.arange(n) % 2 == 0, 1, -1).astype(np.int8)
    votes = np.ones((n, STATISTICAL_SLOP_COUNT), dtype=np.int8)
    votes[:, 0] = target
    votes[::5, 0] *= -1
    votes[:, 1] = target
    votes[150:, 1] *= -1
    names = tuple(f"candidate_{i}" for i in range(STATISTICAL_SLOP_COUNT))
    mask = np.ones(n, dtype=bool)

    prediction, diagnostics = select_frozen_quartile_stable_best_then_invert_statistical_slop(
        votes, target, mask, names
    )

    np.testing.assert_array_equal(prediction, -votes[:, 0])
    assert diagnostics["selected_index"] == 0
    assert diagnostics["selected_name"] == "candidate_0"
    np.testing.assert_allclose(diagnostics["block_accuracies"], [0.8, 0.8, 0.8, 0.8])
    assert diagnostics["worst_block_accuracy"] == 0.8


def test_quartile_stable_best_wrapper_keeps_full_binary_coverage() -> None:
    bars = _bars(640)
    prediction, diagnostics = apply_frozen_2023_quartile_stable_best_statistical_slop(
        bars, _base(bars)
    )
    assert prediction.shape == (len(bars),)
    assert np.isin(prediction, (-1, 1)).all()
    assert diagnostics["selection_method"].startswith("frozen best expert by max-min")
    assert len(diagnostics["block_accuracies"]) == 4
    assert diagnostics["evaluation_rows"] > 0


def test_stable_best_selector_maximizes_worst_chronological_half_then_inverts() -> None:
    n = 200
    target = np.where(np.arange(n) % 2 == 0, 1, -1).astype(np.int8)
    votes = np.ones((n, STATISTICAL_SLOP_COUNT), dtype=np.int8)
    # Candidate 0 is consistently 60% accurate across both halves.
    votes[:, 0] = target
    votes[::5, 0] *= -1
    # Candidate 1 is excellent in the first half and poor in the second.
    votes[:, 1] = target
    votes[100:, 1] *= -1
    names = tuple(f"candidate_{i}" for i in range(STATISTICAL_SLOP_COUNT))
    mask = np.ones(n, dtype=bool)

    prediction, diagnostics = select_frozen_stable_best_then_invert_statistical_slop(
        votes, target, mask, names
    )

    np.testing.assert_array_equal(prediction, -votes[:, 0])
    assert diagnostics["selected_index"] == 0
    assert diagnostics["selected_name"] == "candidate_0"
    assert diagnostics["first_half_accuracy"] == 0.8
    assert diagnostics["second_half_accuracy"] == 0.8
    assert diagnostics["worst_half_accuracy"] == 0.8
    assert diagnostics["output_transform"] == "negate selected candidate forecast"


def test_frozen_stable_best_wrapper_keeps_full_binary_coverage() -> None:
    bars = _bars(640)
    prediction, diagnostics = apply_frozen_2023_stable_best_statistical_slop(
        bars, _base(bars)
    )
    assert prediction.shape == (len(bars),)
    assert np.isin(prediction, (-1, 1)).all()
    assert diagnostics["selection_method"].startswith("frozen best expert by max-min")
    assert diagnostics["first_half_observations"] + diagnostics["second_half_observations"] == diagnostics["training_observations"]
    assert diagnostics["evaluation_rows"] > 0


def test_frozen_selector_is_immune_to_future_rows() -> None:
    bars = _bars(640)
    base = _base(bars)
    original, _ = apply_frozen_2023_best_statistical_slop(bars, base)

    changed = bars.copy()
    changed.loc[480:, ["open", "high", "low", "close"]] *= 1.02
    changed.loc[480:, "volume"] *= 1.7
    mutated, _ = apply_frozen_2023_best_statistical_slop(changed, _base(changed))

    np.testing.assert_array_equal(original[:480], mutated[:480])








def test_one_bar_undefined_statistical_transforms_use_causal_analogs() -> None:
    bars = _bars(240)
    base = _base(bars)
    votes, names = generate_statistical_slop_votes(bars, base)

    forward_index = names.index("close_to_close_return__linear_trend_slope__w1")
    inverse_index = names.index("close_to_close_return__inverse_linear_trend_slope__w1")
    np.testing.assert_array_equal(votes[:, inverse_index], -votes[:, forward_index])
    assert not np.array_equal(votes[:, forward_index], base)
    assert not np.array_equal(votes[:, inverse_index], -base)


def test_every_core_statistical_vote_has_an_exact_inverse_partner() -> None:
    bars = _bars(240)
    base = _base(bars)
    votes, names = generate_statistical_slop_votes(bars, base)

    pairs = (
        ("body_return__rolling_mean__w8", "body_return__inverse_rolling_mean__w8"),
        ("volume_weighted_body_return__rolling_skewness__w16", "volume_weighted_body_return__inverse_rolling_skewness__w16"),
        ("close_to_close_return__rolling_median__w16", "close_to_close_return__inverse_rolling_median__w16"),
        ("weekday_slot_mean12__sign_balance__w24", "weekday_slot_mean12__inverse_sign_balance__w24"),
        ("session_cumulative_return__linear_trend_slope__w32", "session_cumulative_return__inverse_linear_trend_slope__w32"),
        ("session_vwap_deviation__centered_percentile_rank__w48", "session_vwap_deviation__inverse_centered_percentile_rank__w48"),
        ("body_return__rolling_skewness__w16", "body_return__inverse_rolling_skewness__w16"),
        ("close_to_close_return__stale_rolling_mean__w32", "close_to_close_return__inverse_stale_rolling_mean__w32"),
        ("log_volume_change__volatility_as_direction__w64", "log_volume_change__inverse_volatility_as_direction__w64"),
        ("session_cumulative_return__dispersion_as_direction__w96", "session_cumulative_return__inverse_dispersion_as_direction__w96"),
    )
    for normal_name, inverse_name in pairs:
        normal = votes[:, names.index(normal_name)]
        inverse = votes[:, names.index(inverse_name)]
        np.testing.assert_array_equal(inverse, -normal)


def test_frozen_worst_selector_keeps_the_lowest_accuracy_candidate_raw() -> None:
    n = 240
    target = np.where(np.arange(n) % 2 == 0, 1, -1).astype(np.int8)
    votes = np.full((n, STATISTICAL_SLOP_COUNT), 1, dtype=np.int8)
    votes[:, 0] = -target
    votes[:, 1] = target
    names = tuple(f"candidate_{i}" for i in range(STATISTICAL_SLOP_COUNT))
    selection_mask = np.arange(n) < 160

    prediction, diagnostics = select_frozen_worst_then_keep_statistical_slop(
        votes, target, selection_mask, names
    )

    np.testing.assert_array_equal(prediction, -target)
    assert diagnostics["selected_index"] == 0
    assert diagnostics["selected_name"] == "candidate_0"
    assert diagnostics["training_accuracy"] == 0.0
    assert diagnostics["output_transform"] == "keep raw candidate forecast"


def test_frozen_worst_wrapper_keeps_full_binary_coverage() -> None:
    bars = _bars(640)
    prediction, diagnostics = apply_frozen_2023_worst_statistical_slop(
        bars, _base(bars)
    )
    assert prediction.shape == (len(bars),)
    assert np.isin(prediction, (-1, 1)).all()
    assert diagnostics["selection_period"] == "first 60% chronological fallback"
    assert diagnostics["training_observations"] > 300
    assert diagnostics["evaluation_rows"] > 0


def test_statistical_slop_forecasts_and_selection_are_causal() -> None:
    bars = _bars()
    base = _base(bars)
    original_votes, _ = generate_statistical_slop_votes(bars, base)
    original_prediction, _ = apply_inverse_of_best_statistical_slop(bars, base)

    changed = bars.copy()
    changed.loc[480:, ["open", "high", "low", "close"]] *= 1.035
    changed.loc[480:, "volume"] *= 2.0
    changed_base = _base(changed)
    changed_votes, _ = generate_statistical_slop_votes(changed, changed_base)
    changed_prediction, _ = apply_inverse_of_best_statistical_slop(changed, changed_base)

    np.testing.assert_array_equal(original_votes[:480], changed_votes[:480])
    np.testing.assert_array_equal(original_prediction[:480], changed_prediction[:480])


def test_statistical_slop_ignores_attached_future_label_columns() -> None:
    bars = _bars()
    base = _base(bars)
    expected, _ = apply_inverse_of_best_statistical_slop(bars, base)
    labeled = bars.assign(
        next_oc_return=np.linspace(-0.02, 0.02, len(bars)),
        y_direction=np.where(np.arange(len(bars)) % 2 == 0, 1.0, -1.0),
        tradeable=np.ones(len(bars), dtype=bool),
    )
    labeled.loc[:, "next_oc_return"] *= -1000.0
    labeled.loc[:, "y_direction"] *= -1.0
    labeled.loc[:, "tradeable"] = False
    actual, _ = apply_inverse_of_best_statistical_slop(labeled, base)
    np.testing.assert_array_equal(expected, actual)


def test_selector_uses_only_completed_prior_outcomes() -> None:
    bars = _bars(400)
    base = _base(bars)
    original, _ = apply_inverse_of_best_statistical_slop(bars, base)

    changed = bars.copy()
    changed.loc[250:, ["open", "high", "low", "close"]] *= 1.02
    changed.loc[250:, "volume"] *= 1.5
    mutated, _ = apply_inverse_of_best_statistical_slop(changed, _base(changed))
    np.testing.assert_array_equal(original[:250], mutated[:250])
