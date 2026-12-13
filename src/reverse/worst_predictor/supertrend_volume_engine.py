from __future__ import annotations

import numpy as np
import pandas as pd

from reverse.worst_predictor.advanced_ml_slop import apply_frozen_2023_worst_advanced_ml
from reverse.worst_predictor.math_calculus_slop import generate_selected_math_calculus_slop_votes
from reverse.worst_predictor.statistical_slop import apply_frozen_2023_worst_statistical_slop

_REQUIRED = ("open", "high", "low", "close", "volume")

ENGINE_ID = "engine"
ENGINE_DESCRIPTION = (
    "Causal negative-control engine: selects a frozen low-accuracy candidate "
    "from 22 advanced-ML model families, 8 probability-pooling methods, 3 "
    "mismatched forecast horizons, and 7 probability-intelligence transforms"
)
ENGINE_RULE = (
    "base[t] = fixed four-transform calculus forecast using OHLCV through t; "
    "build causal OHLCV/session features; fit advanced-ML variants on eligible "
    "2023 development labels; evaluate candidates on a later chronological "
    "2023 slice against the unchanged one-bar target; select the lowest-accuracy "
    "model or ensemble and its probability transform; refit/freeze using 2023 "
    "only; from 2024 onward keep its raw UP/DOWN forecast; no post-2023 "
    "reselection; before the frozen selection becomes active, emit -base[t]. "
    "The 4,000 statistical candidates remain comparators, not the active selector."
)

def _deterministic_tie_break(bars: pd.DataFrame) -> np.ndarray:
    """Return a stable UP/DOWN fallback for zero-score rows.

    Timestamps are converted into fixed five-minute epoch buckets so a candle
    gets the same tie-break even when the input frame is sliced or re-based.
    If timestamps are absent, use integer index labels when available, falling
    back to row position only for non-numeric indexes.
    """
    n = len(bars)
    if "timestamp" in bars.columns:
        timestamps = pd.to_datetime(bars["timestamp"], errors="coerce")
        buckets = timestamps.astype("int64").to_numpy() // pd.Timedelta(minutes=5).value
        parity = buckets % 2
    else:
        try:
            labels = np.asarray(bars.index, dtype=np.int64)
            parity = labels % 2
        except (TypeError, ValueError, OverflowError):
            parity = np.arange(n, dtype=np.int64) % 2
    return np.where(parity == 0, -1, 1).astype(np.int8)


def calculus_hybrid_base_signal(bars: pd.DataFrame) -> pd.Series:
    """Return the fixed four-vote calculus negative-control with full coverage.

    The base forecast preserves the original misaligned-open rule and its
    Bollinger/volume override. A second, causal layer forms two additional
    votes from the base predictions themselves: the sign of their trailing
    16-row rolling sum, and the sign of their trailing 10-row OLS slope.
    A zero transformed vote falls back to the base vote. The final output is
    the sign of the three votes.

    Every calculation uses only the current and prior completed candles.
    No target labels, next-bar fields, or future observations are accessed.
    Every input row receives exactly one UP (+1) or DOWN (-1) prediction.
    """
    missing = sorted(set(_REQUIRED).difference(bars.columns))
    if missing:
        raise ValueError(f"Hybrid engine requires OHLCV columns: {missing}")

    raw = bars.loc[:, _REQUIRED].apply(pd.to_numeric, errors="coerce").astype(float)
    values = raw.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Hybrid engine received non-finite OHLCV values")
    if (raw[["open", "high", "low", "close"]] <= 0.0).any().any():
        raise ValueError("Hybrid engine requires positive OHLC prices")
    if (raw["volume"] < 0.0).any():
        raise ValueError("Hybrid engine cannot use negative volume")
    if (raw["high"] < raw[["open", "close", "low"]].max(axis=1)).any():
        raise ValueError("Invalid OHLC: high is below open, close, or low")
    if (raw["low"] > raw[["open", "close", "high"]].min(axis=1)).any():
        raise ValueError("Invalid OHLC: low is above open, close, or high")

    if "timestamp" in bars.columns:
        timestamps = pd.to_datetime(bars["timestamp"], errors="coerce", utc=True)
        if timestamps.isna().any():
            raise ValueError("Hybrid engine requires finite, valid timestamps")
        if timestamps.duplicated().any():
            raise ValueError("Hybrid engine requires unique timestamps")
        if not timestamps.is_monotonic_increasing:
            raise ValueError("Hybrid engine requires timestamps in ascending order")

    open_ = raw["open"]
    close = raw["close"]
    volume = raw["volume"]

    one_bar_return = close.pct_change(fill_method=None).fillna(0.0)
    base_score = close - open_.shift(1)
    base = np.sign(
        base_score.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    ).to_numpy(dtype=np.int8)
    fallback = np.sign(-one_bar_return).to_numpy(dtype=np.int8)

    missing_direction = base == 0
    base[missing_direction] = fallback[missing_direction]
    missing_direction = base == 0
    tie_break = _deterministic_tie_break(bars)
    base[missing_direction] = tie_break[missing_direction]

    sma20 = close.rolling(20, min_periods=1).mean()
    close_std20 = close.rolling(20, min_periods=2).std(ddof=1).replace(0.0, np.nan)
    bb_z20 = ((close - sma20) / close_std20).replace(
        [np.inf, -np.inf], np.nan
    ).fillna(0.0)

    volume_mean20 = volume.rolling(20, min_periods=2).mean()
    volume_std20 = volume.rolling(20, min_periods=2).std(ddof=1).replace(0.0, np.nan)
    volume_z20 = ((volume - volume_mean20) / volume_std20).replace(
        [np.inf, -np.inf], np.nan
    ).fillna(0.0)

    trigger = volume_z20.gt(2.0) & bb_z20.abs().gt(2.0)
    override = np.sign(bb_z20).to_numpy(dtype=np.int8)
    trigger_values = trigger.to_numpy(dtype=bool) & (override != 0)

    base_signal = base.copy()
    base_signal[trigger_values] = override[trigger_values]

    base_series = pd.Series(base_signal.astype(float), index=bars.index)
    integral_score = base_series.rolling(16, min_periods=1).sum().to_numpy(dtype=float)
    integral_vote = np.sign(integral_score).astype(np.int8)
    integral_zero = integral_vote == 0
    integral_vote[integral_zero] = base_signal[integral_zero]

    window = 10
    time_axis = np.arange(window, dtype=float)
    time_axis -= time_axis.mean()
    denominator = float(np.dot(time_axis, time_axis))
    slope_score = (
        base_series.rolling(window, min_periods=window)
        .apply(
            lambda values: float(
                np.dot(time_axis, values - np.mean(values)) / denominator
            ),
            raw=True,
        )
        .fillna(0.0)
        .to_numpy(dtype=float)
    )
    slope_vote = np.sign(slope_score).astype(np.int8)
    slope_zero = slope_vote == 0
    slope_vote[slope_zero] = base_signal[slope_zero]

    legacy_signal = np.sign(
        base_signal.astype(np.int16)
        + integral_vote.astype(np.int16)
        + slope_vote.astype(np.int16)
    ).astype(np.int8)

    # Do not fabricate timestamps from a RangeIndex: without real timestamps,
    # method 027 must use its documented cumulative-input fallback instead of
    # treating every row as a separate session.
    indicator_bars = raw
    if "timestamp" in bars.columns:
        indicator_bars = raw.assign(timestamp=bars["timestamp"])

    slop_votes = generate_selected_math_calculus_slop_votes(
        indicator_bars,
        legacy_signal,
    )
    slop_score = (
        legacy_signal.astype(np.int16)
        - 2 * slop_votes["082_discrete_lyapunov_weighted_direction"].astype(np.int16)
        - slop_votes["095_pade_approximation_residual"].astype(np.int16)
        + 4 * slop_votes["040_riemann_liouville_fractional_integral_d035"].astype(np.int16)
        - 4 * slop_votes["027_session_reset_integral"].astype(np.int16)
    )
    signal = np.sign(slop_score).astype(np.int8)
    tied = signal == 0
    signal[tied] = legacy_signal[tied]
    return pd.Series(signal, index=bars.index, dtype="int8")



def hybrid_misaligned_bb2_vol2_signal(
    bars: pd.DataFrame,
    target=None,
    selection_mask=None,
    *,
    return_diagnostics: bool = False,
):
    """Return the frozen advanced-ML worst expert when development labels are supplied.

    Without a target/mask pair, preserve the historical statistical fallback
    for backwards-compatible diagnostics and unit tests.
    """
    base = calculus_hybrid_base_signal(bars)
    if (target is None) != (selection_mask is None):
        raise ValueError("target and selection_mask must be supplied together")
    if target is None:
        prediction, diagnostics = apply_frozen_2023_worst_statistical_slop(bars, base)
    else:
        prediction, diagnostics = apply_frozen_2023_worst_advanced_ml(
            bars, target, selection_mask, base.to_numpy(dtype=float)
        )
    result = pd.Series(prediction, index=bars.index, dtype="int8")
    if return_diagnostics:
        return result, diagnostics
    return result


def supertrend_volume_z3_signal(bars: pd.DataFrame) -> pd.Series:
    """Backward-compatible alias; the active implementation is the fixed hybrid."""
    return hybrid_misaligned_bb2_vol2_signal(bars)
