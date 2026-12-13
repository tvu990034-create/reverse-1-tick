from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from reverse.worst_predictor.math_calculus_slop import (
    SELECTED_ACTIVE_METHODS,
    generate_selected_math_calculus_slop_votes,
)
from reverse.worst_predictor.supertrend_volume_engine import (
    ENGINE_ID,
    _deterministic_tie_break,
    calculus_hybrid_base_signal,
    hybrid_misaligned_bb2_vol2_signal,
)


def _bars(n: int = 900) -> pd.DataFrame:
    rng = np.random.default_rng(20261207)
    close = 1000.0 + np.cumsum(rng.normal(0.0, 2.0, n))
    open_ = close + rng.normal(0.0, 0.7, n)
    high = np.maximum(open_, close) + rng.uniform(0.05, 1.0, n)
    low = np.minimum(open_, close) - rng.uniform(0.05, 1.0, n)
    volume = rng.lognormal(mean=6.0, sigma=0.8, size=n)
    return pd.DataFrame({
        "timestamp": pd.date_range("2024-01-02 09:00", periods=n, freq="5min"),
        "open": open_, "high": high, "low": low, "close": close, "volume": volume,
    })


def _reference_signal(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float)
    open_ = bars["open"].astype(float)
    volume = bars["volume"].astype(float)

    base_score = close - open_.shift(1)
    one_bar_return = close.pct_change(fill_method=None).fillna(0.0)
    base = np.sign(base_score.fillna(0.0)).to_numpy(dtype=np.int8)
    fallback = np.sign(-one_bar_return).to_numpy(dtype=np.int8)
    missing = base == 0
    base[missing] = fallback[missing]
    missing = base == 0
    tie_break = _deterministic_tie_break(bars)
    base[missing] = tie_break[missing]

    sma20 = close.rolling(20, min_periods=1).mean()
    close_std20 = close.rolling(20, min_periods=2).std(ddof=1).replace(0.0, np.nan)
    bb_z20 = ((close - sma20) / close_std20).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    volume_mean20 = volume.rolling(20, min_periods=2).mean()
    volume_std20 = volume.rolling(20, min_periods=2).std(ddof=1).replace(0.0, np.nan)
    volume_z20 = ((volume - volume_mean20) / volume_std20).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    trigger = volume_z20.gt(2.0) & bb_z20.abs().gt(2.0)
    override = np.sign(bb_z20).to_numpy(dtype=np.int8)
    active = trigger.to_numpy(dtype=bool) & (override != 0)
    base[active] = override[active]

    base_series = pd.Series(base.astype(float), index=bars.index)
    integral_score = base_series.rolling(16, min_periods=1).sum().to_numpy(dtype=float)
    integral_vote = np.sign(integral_score).astype(np.int8)
    integral_zero = integral_vote == 0
    integral_vote[integral_zero] = base[integral_zero]

    axis = np.arange(10, dtype=float)
    axis -= axis.mean()
    denominator = float(np.dot(axis, axis))
    slope_score = (
        base_series.rolling(10, min_periods=10)
        .apply(lambda values: float(np.dot(axis, values - np.mean(values)) / denominator), raw=True)
        .fillna(0.0).to_numpy(dtype=float)
    )
    slope_vote = np.sign(slope_score).astype(np.int8)
    slope_zero = slope_vote == 0
    slope_vote[slope_zero] = base[slope_zero]

    legacy = np.sign(
        base.astype(np.int16) + integral_vote.astype(np.int16) + slope_vote.astype(np.int16)
    ).astype(np.int8)
    votes = generate_selected_math_calculus_slop_votes(bars, legacy)
    score = (
        legacy.astype(np.int16)
        - 2 * votes["082_discrete_lyapunov_weighted_direction"].astype(np.int16)
        - votes["095_pade_approximation_residual"].astype(np.int16)
        + 4 * votes["040_riemann_liouville_fractional_integral_d035"].astype(np.int16)
        - 4 * votes["027_session_reset_integral"].astype(np.int16)
    )
    final = np.sign(score).astype(np.int8)
    tied = final == 0
    final[tied] = legacy[tied]
    return pd.Series(final, index=bars.index, dtype="int8")


def test_only_one_fixed_engine_and_four_fixed_transforms_are_used() -> None:
    bars = _bars()
    base = np.where(bars["close"].to_numpy() >= bars["open"].to_numpy(), 1, -1).astype(np.int8)
    votes = generate_selected_math_calculus_slop_votes(bars, base)
    assert ENGINE_ID == "engine"
    assert tuple(votes) == SELECTED_ACTIVE_METHODS
    assert len(votes) == 4
    assert all(len(vote) == len(bars) and np.isin(vote, (-1, 1)).all() for vote in votes.values())


def test_four_fixed_transforms_are_causal_under_future_mutation() -> None:
    bars = _bars()
    base = np.where(bars["close"].to_numpy() >= bars["open"].to_numpy(), 1, -1).astype(np.int8)
    original = generate_selected_math_calculus_slop_votes(bars, base)
    changed = bars.copy()
    changed.loc[700:, ["open", "high", "low", "close"]] *= 1.035
    changed.loc[700:, "volume"] *= 1.9
    mutated = generate_selected_math_calculus_slop_votes(changed, base)
    for name in SELECTED_ACTIVE_METHODS:
        np.testing.assert_array_equal(original[name][:700], mutated[name][:700])


def test_calculus_baseline_matches_fixed_reference_and_full_coverage() -> None:
    bars = _bars()
    actual = calculus_hybrid_base_signal(bars)
    pd.testing.assert_series_equal(actual, _reference_signal(bars))
    assert len(actual) == len(bars)
    assert actual.isin([-1, 1]).all()


def test_active_engine_applies_statistical_slops_with_full_coverage() -> None:
    bars = _bars()
    actual = hybrid_misaligned_bb2_vol2_signal(bars)
    assert len(actual) == len(bars)
    assert actual.isin([-1, 1]).all()


def test_active_engine_is_causal_under_future_bar_mutation() -> None:
    bars = _bars()
    original = hybrid_misaligned_bb2_vol2_signal(bars)
    changed = bars.copy()
    changed.loc[700:, ["open", "high", "low", "close"]] *= 1.04
    changed.loc[700:, "volume"] *= 1.7
    mutated = hybrid_misaligned_bb2_vol2_signal(changed)
    pd.testing.assert_series_equal(original.iloc[:700], mutated.iloc[:700])


@pytest.mark.parametrize("bad_change", [
    lambda frame: frame.drop(columns=["volume"]),
    lambda frame: frame.assign(volume=-1.0),
    lambda frame: frame.assign(close=np.nan),
])
def test_active_engine_rejects_invalid_ohlcv(bad_change) -> None:
    with pytest.raises(ValueError):
        hybrid_misaligned_bb2_vol2_signal(bad_change(_bars(100)))


def test_tie_break_is_stable_when_timestamp_window_is_sliced_and_rebased() -> None:
    bars = _bars(900)
    full = _deterministic_tie_break(bars)
    sliced = bars.iloc[257:].copy().reset_index(drop=True)
    rebased = _deterministic_tie_break(sliced)
    np.testing.assert_array_equal(full[257:], rebased)
    assert np.isin(rebased, (-1, 1)).all()


def test_active_engine_without_timestamps_uses_cumulative_session_fallback() -> None:
    bars = _bars(500).drop(columns=["timestamp"])
    baseline = calculus_hybrid_base_signal(bars)
    pd.testing.assert_series_equal(baseline, _reference_signal(bars))
    actual = hybrid_misaligned_bb2_vol2_signal(bars)
    assert actual.isin((-1, 1)).all()


def test_active_engine_rejects_invalid_or_non_monotonic_timestamps() -> None:
    bars = _bars(100)
    invalid = bars.copy()
    invalid.loc[10, "timestamp"] = pd.NaT
    with pytest.raises(ValueError, match="valid timestamps"):
        hybrid_misaligned_bb2_vol2_signal(invalid)
    duplicate = bars.copy()
    duplicate.loc[10, "timestamp"] = duplicate.loc[9, "timestamp"]
    with pytest.raises(ValueError, match="unique timestamps"):
        hybrid_misaligned_bb2_vol2_signal(duplicate)
    unsorted = bars.copy()
    original_timestamps = unsorted["timestamp"].copy()
    unsorted.loc[10, "timestamp"] = original_timestamps.iloc[11]
    unsorted.loc[11, "timestamp"] = original_timestamps.iloc[10]
    with pytest.raises(ValueError, match="ascending order"):
        hybrid_misaligned_bb2_vol2_signal(unsorted)


def test_active_engine_ignores_attached_future_label_columns() -> None:
    bars = _bars(320)
    expected = hybrid_misaligned_bb2_vol2_signal(bars)
    labeled = bars.assign(
        next_oc_return=np.linspace(-0.02, 0.02, len(bars)),
        y_direction=np.where(np.arange(len(bars)) % 2 == 0, 1.0, -1.0),
        tradeable=np.ones(len(bars), dtype=bool),
    )
    labeled.loc[:, "next_oc_return"] *= -1000.0
    labeled.loc[:, "y_direction"] *= -1.0
    labeled.loc[:, "tradeable"] = False
    actual = hybrid_misaligned_bb2_vol2_signal(labeled)
    pd.testing.assert_series_equal(actual, expected)
