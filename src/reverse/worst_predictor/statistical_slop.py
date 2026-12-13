from __future__ import annotations

"""4,000 deliberately mixed-quality causal statistical forecasts for negative-control research."""

import numpy as np
import pandas as pd

SOURCE_NAMES = (
    "volume_weighted_body_return",
    "body_return",
    "close_to_close_return",
    "next_slot_mean12",
    "weekday_slot_mean12",
    "weekday_slot_sign_balance8",
    "session_cumulative_return",
    "session_vwap_deviation",
    "session_range_location",
    "log_volume_change",
)
WINDOWS = (1, 8, 12, 16, 24, 32, 48, 64, 96, 128)
STATISTIC_NAMES = (
    "rolling_mean",
    "inverse_rolling_mean",
    "rolling_median",
    "inverse_rolling_median",
    "sign_balance",
    "inverse_sign_balance",
    "linear_trend_slope",
    "inverse_linear_trend_slope",
    "centered_percentile_rank",
    "inverse_centered_percentile_rank",
    "rolling_skewness",
    "inverse_rolling_skewness",
    "absolute_return_slope",
    "inverse_absolute_return_slope",
    "stale_rolling_mean",
    "inverse_stale_rolling_mean",
    "volatility_as_direction",
    "inverse_volatility_as_direction",
    "dispersion_as_direction",
    "inverse_dispersion_as_direction",
    "gaussian_ci_lower_bound",
    "inverse_gaussian_ci_lower_bound",
    "gaussian_ci_upper_bound",
    "inverse_gaussian_ci_upper_bound",
    "lag2_autocorrelation_projection",
    "inverse_lag2_autocorrelation_projection",
    "alternating_sample_difference",
    "inverse_alternating_sample_difference",
    "stale_endpoint_extrapolation",
    "inverse_stale_endpoint_extrapolation",
    "median_mad_breakout",
    "inverse_median_mad_breakout",
    "signed_shannon_entropy",
    "inverse_signed_shannon_entropy",
    "excess_kurtosis_deviation",
    "inverse_excess_kurtosis_deviation",
    "jarque_bera_direction",
    "inverse_jarque_bera_direction",
    "quantile_skew_direction",
    "inverse_quantile_skew_direction",
)
STATISTICAL_SLOP_COUNT = len(SOURCE_NAMES) * len(WINDOWS) * len(STATISTIC_NAMES)
STATISTICAL_SLOP_LOOKBACK = 1024
STATISTICAL_SLOP_MIN_HISTORY = 128


def _as_finite(values: np.ndarray) -> np.ndarray:
    return np.nan_to_num(
        np.asarray(values, dtype=float), nan=0.0, posinf=0.0, neginf=0.0
    )



def _next_slot_session_statistics(
    bars: pd.DataFrame,
    body_return: np.ndarray,
) -> dict[str, np.ndarray]:
    """Build same-clock and weekday-clock forecasts from prior sessions only."""
    names = (
        "next_slot_mean12",
        "weekday_slot_mean12",
        "weekday_slot_sign_balance8",
    )
    n = len(body_return)
    outputs = {name: np.zeros(n, dtype=float) for name in names}
    if "timestamp" not in bars.columns or n == 0:
        return outputs

    timestamps = pd.to_datetime(bars["timestamp"], errors="coerce")
    if timestamps.isna().any() or not timestamps.is_monotonic_increasing:
        raise ValueError("Session-slot statistics require valid ascending timestamps")
    minute = (timestamps.dt.hour * 60 + timestamps.dt.minute).to_numpy(dtype=int)
    weekday = timestamps.dt.dayofweek.to_numpy(dtype=int)
    clock_history: dict[int, list[float]] = {}
    weekday_history: dict[tuple[int, int], list[float]] = {}

    for row in range(n):
        target_minute = int((minute[row] + 5) % (24 * 60))
        day_roll = int(minute[row] >= (24 * 60 - 5))
        target_weekday = int((weekday[row] + day_roll) % 7)

        same_clock = clock_history.get(target_minute, [])
        if same_clock:
            outputs["next_slot_mean12"][row] = float(
                np.mean(np.asarray(same_clock[-12:], dtype=float))
            )

        same_weekday_clock = weekday_history.get((target_weekday, target_minute), [])
        if same_weekday_clock:
            last8 = np.asarray(same_weekday_clock[-8:], dtype=float)
            last12 = np.asarray(same_weekday_clock[-12:], dtype=float)
            outputs["weekday_slot_mean12"][row] = float(np.mean(last12))
            outputs["weekday_slot_sign_balance8"][row] = float(np.mean(np.sign(last8)))

        # Append the completed current candle only after the forecast is formed.
        clock_history.setdefault(int(minute[row]), []).append(float(body_return[row]))
        weekday_history.setdefault((int(weekday[row]), int(minute[row])), []).append(
            float(body_return[row])
        )

    return {name: _as_finite(value) for name, value in outputs.items()}


def _session_statistics(bars: pd.DataFrame) -> dict[str, np.ndarray]:
    """Create cumulative session features using only observations through each row."""
    names = (
        "session_cumulative_return",
        "session_vwap_deviation",
        "session_range_location",
    )
    n = len(bars)
    outputs = {name: np.zeros(n, dtype=float) for name in names}
    if "timestamp" not in bars.columns or n == 0:
        return outputs

    timestamps = pd.to_datetime(bars["timestamp"], errors="coerce")
    if timestamps.isna().any() or not timestamps.is_monotonic_increasing:
        raise ValueError("Session statistics require valid ascending timestamps")
    session_key = timestamps.dt.date
    open_ = pd.to_numeric(bars["open"], errors="coerce").to_numpy(dtype=float)
    high = pd.to_numeric(bars["high"], errors="coerce").to_numpy(dtype=float)
    low = pd.to_numeric(bars["low"], errors="coerce").to_numpy(dtype=float)
    close = pd.to_numeric(bars["close"], errors="coerce").to_numpy(dtype=float)
    volume = pd.to_numeric(bars["volume"], errors="coerce").to_numpy(dtype=float)

    open_series = pd.Series(open_)
    high_series = pd.Series(high)
    low_series = pd.Series(low)
    close_series = pd.Series(close)
    volume_series = pd.Series(volume)
    session_open = open_series.groupby(session_key, sort=False).transform("first").to_numpy()
    cumulative_high = high_series.groupby(session_key, sort=False).cummax().to_numpy()
    cumulative_low = low_series.groupby(session_key, sort=False).cummin().to_numpy()
    typical_price = (high + low + close) / 3.0
    cumulative_value = pd.Series(typical_price * volume).groupby(
        session_key, sort=False
    ).cumsum().to_numpy()
    cumulative_volume = volume_series.groupby(session_key, sort=False).cumsum().to_numpy()
    session_vwap = np.divide(
        cumulative_value,
        cumulative_volume,
        out=close.copy(),
        where=cumulative_volume > 0.0,
    )
    session_range = np.maximum(cumulative_high - cumulative_low, 1e-12)

    outputs["session_cumulative_return"] = np.log(close / session_open)
    outputs["session_vwap_deviation"] = np.log(close / session_vwap)
    outputs["session_range_location"] = (
        2.0 * (close - cumulative_low) / session_range - 1.0
    )
    return {name: _as_finite(value) for name, value in outputs.items()}


def _feature_sources(bars: pd.DataFrame) -> dict[str, np.ndarray]:
    required = ("open", "high", "low", "close", "volume")
    missing = sorted(set(required).difference(bars.columns))
    if missing:
        raise ValueError(f"Statistical slops require OHLCV columns: {missing}")

    open_ = pd.to_numeric(bars["open"], errors="coerce").to_numpy(dtype=float)
    high = pd.to_numeric(bars["high"], errors="coerce").to_numpy(dtype=float)
    low = pd.to_numeric(bars["low"], errors="coerce").to_numpy(dtype=float)
    close = pd.to_numeric(bars["close"], errors="coerce").to_numpy(dtype=float)
    volume = pd.to_numeric(bars["volume"], errors="coerce").to_numpy(dtype=float)

    if len(open_) == 0:
        return {name: np.empty(0, dtype=float) for name in SOURCE_NAMES}
    if not all(np.isfinite(x).all() for x in (open_, high, low, close, volume)):
        raise ValueError("Statistical slops received non-finite OHLCV values")
    if (open_ <= 0.0).any() or (close <= 0.0).any():
        raise ValueError("Statistical slops require positive open and close prices")
    if (volume < 0.0).any():
        raise ValueError("Statistical slops cannot use negative volume")

    previous_close = np.concatenate(([close[0]], close[:-1]))
    body_return = (close - open_) / open_
    close_to_close = np.concatenate(([0.0], np.diff(np.log(close))))

    log_volume = np.log1p(volume)
    log_volume_series = pd.Series(log_volume)
    volume_mean = log_volume_series.rolling(20, min_periods=5).mean()
    volume_std = log_volume_series.rolling(20, min_periods=5).std(ddof=0)
    volume_z = (
        (log_volume_series - volume_mean) / volume_std.replace(0.0, np.nan)
    ).clip(lower=0.0, upper=3.0).fillna(0.0).to_numpy(dtype=float)
    volume_weighted_body_return = body_return * (1.0 + volume_z)
    log_volume_change = np.concatenate(([0.0], np.diff(log_volume)))
    slot_statistics = _next_slot_session_statistics(bars, body_return)
    session_statistics = _session_statistics(bars)

    return {
        "volume_weighted_body_return": _as_finite(volume_weighted_body_return),
        "body_return": _as_finite(body_return),
        "close_to_close_return": _as_finite(close_to_close),
        **slot_statistics,
        **session_statistics,
        "log_volume_change": _as_finite(log_volume_change),
    }


def generate_statistical_slop_votes(
    bars: pd.DataFrame,
    base_signal: pd.Series | np.ndarray,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Return n × STATISTICAL_SLOP_COUNT causal hard-direction expert forecasts."""
    base = np.asarray(base_signal, dtype=np.int8).reshape(-1)
    if len(base) != len(bars):
        raise ValueError("base_signal and bars must have equal lengths")
    if not np.isin(base, (-1, 1)).all():
        raise ValueError("base_signal must contain only -1 and +1")

    n = len(base)
    names = tuple(
        f"{source}__{statistic}__w{window}"
        for source in SOURCE_NAMES
        for window in WINDOWS
        for statistic in STATISTIC_NAMES
    )
    if len(names) != STATISTICAL_SLOP_COUNT or len(set(names)) != STATISTICAL_SLOP_COUNT:
        raise AssertionError(f"The statistical slop catalogue must contain {STATISTICAL_SLOP_COUNT:,} unique definitions")
    votes = np.empty((n, STATISTICAL_SLOP_COUNT), dtype=np.int8)
    if n == 0:
        return votes, names

    sources = _feature_sources(bars)
    column = 0
    for source_name in SOURCE_NAMES:
        source = sources[source_name]
        for window in WINDOWS:
            if n < window:
                votes[:, column:column + len(STATISTIC_NAMES)] = base[:, None]
                column += len(STATISTIC_NAMES)
                continue
            windows = np.lib.stride_tricks.sliding_window_view(source, window)
            latest = windows[:, -1]

            mean = windows.mean(axis=1)
            median = np.median(windows, axis=1)
            sign_balance = np.sign(windows).mean(axis=1)

            axis = np.arange(window, dtype=float) - (window - 1.0) / 2.0
            slope_denominator = float(np.dot(axis, axis))
            trend_slope = (
                windows @ axis / slope_denominator
                if slope_denominator > 0.0
                else np.zeros(len(windows), dtype=float)
            )

            less = np.count_nonzero(windows < latest[:, None], axis=1)
            equal = np.count_nonzero(windows == latest[:, None], axis=1)
            centered_rank = (less + 0.5 * equal) / float(window) - 0.5

            centered = windows - mean[:, None]
            standard_deviation = np.sqrt(np.mean(centered * centered, axis=1))
            third_moment = np.mean(centered * centered * centered, axis=1)
            skewness = np.divide(
                third_moment,
                standard_deviation ** 3,
                out=np.zeros_like(third_moment),
                where=standard_deviation > 1e-12,
            )

            absolute_windows = np.abs(windows)
            absolute_return_slope = (
                absolute_windows @ axis / slope_denominator
                if slope_denominator > 0.0
                else np.zeros(len(windows), dtype=float)
            )

            stale_mean = np.zeros_like(mean)
            if len(mean) > window:
                stale_mean[window:] = mean[:-window]

            volatility = np.sqrt(np.mean(windows * windows, axis=1))
            volatility_as_direction = np.zeros_like(volatility)
            if len(volatility) > window:
                volatility_as_direction[window:] = (
                    volatility[window:] - volatility[:-window]
                )

            dispersion_as_direction = np.mean(
                np.abs(windows - median[:, None]), axis=1
            )

            if window == 1:
                # A one-observation window cannot identify a slope, skew or
                # cross-sectional rank. Use causal one-step analogues instead
                # of a zero score that silently falls back to the base signal.
                previous = np.concatenate(([0.0], source[:-1]))
                trend_slope = latest.copy()
                centered_rank = np.sign(latest).astype(float)
                skewness = latest - previous
                absolute_return_slope = latest.copy()
                dispersion_as_direction = np.abs(latest - previous)

            # Deliberately fragile estimators: normal-theory confidence bounds
            # are imposed on heavy-tailed intraday returns without validating
            # Gaussianity or serial independence.
            gaussian_radius = (
                1.96 * standard_deviation / np.sqrt(float(max(window, 1)))
            )
            gaussian_ci_lower_bound = mean - gaussian_radius
            gaussian_ci_upper_bound = mean + gaussian_radius

            # Lag-2 dependence is treated as a directional predictor regardless
            # of whether this lag is stable or economically meaningful.
            if window > 2:
                lag2_left = windows[:, :-2]
                lag2_right = windows[:, 2:]
                lag2_left_centered = lag2_left - lag2_left.mean(axis=1, keepdims=True)
                lag2_right_centered = lag2_right - lag2_right.mean(axis=1, keepdims=True)
                lag2_covariance = np.sum(
                    lag2_left_centered * lag2_right_centered, axis=1
                )
                lag2_variance = (
                    np.sum(lag2_left_centered ** 2, axis=1)
                    * np.sum(lag2_right_centered ** 2, axis=1)
                )
                lag2_correlation = np.divide(
                    lag2_covariance,
                    np.sqrt(lag2_variance),
                    out=np.zeros_like(lag2_covariance),
                    where=lag2_variance > 1e-24,
                )
                lag2_autocorrelation_projection = lag2_correlation * latest
            else:
                lag2_autocorrelation_projection = np.zeros_like(latest)

            # Alternating-observation subsampling introduces a brittle phase effect.
            if window > 1:
                alternating_sample_difference = (
                    windows[:, ::2].mean(axis=1) - windows[:, 1::2].mean(axis=1)
                )
            else:
                alternating_sample_difference = np.zeros_like(latest)

            stale_endpoint_extrapolation = stale_mean + trend_slope * float(window)

            # Treat a robust outlier distance as a direct expected-return estimate.
            median_absolute_deviation = np.median(
                np.abs(windows - median[:, None]), axis=1
            )
            median_mad_breakout = (
                latest - median
            ) / (median_absolute_deviation + 1e-12)

            # Directionally signing entropy confuses uncertainty with return drift.
            p_positive = np.mean(windows > 0.0, axis=1)
            p_negative = np.mean(windows < 0.0, axis=1)
            p_zero = np.mean(windows == 0.0, axis=1)
            probabilities = np.column_stack((p_negative, p_zero, p_positive))
            safe_probabilities = np.where(probabilities > 0.0, probabilities, 1.0)
            shannon_entropy = -np.sum(
                np.where(
                    probabilities > 0.0,
                    probabilities * np.log(safe_probabilities),
                    0.0,
                ),
                axis=1,
            )
            signed_shannon_entropy = np.sign(latest) * shannon_entropy

            excess_kurtosis = np.divide(
                np.mean(centered ** 4, axis=1),
                standard_deviation ** 4,
                out=np.zeros_like(standard_deviation),
                where=standard_deviation > 1e-12,
            ) - 3.0
            excess_kurtosis_deviation = excess_kurtosis * (latest - median)

            # The Jarque-Bera moment terms are misused as a signed forecast.
            jarque_bera_direction = skewness + 0.25 * excess_kurtosis

            lower_quartile = np.quantile(windows, 0.25, axis=1)
            upper_quartile = np.quantile(windows, 0.75, axis=1)
            quantile_skew_direction = (
                upper_quartile + lower_quartile - 2.0 * median
            )

            score_vectors = (
                mean,
                -mean,
                median,
                -median,
                sign_balance,
                -sign_balance,
                trend_slope,
                -trend_slope,
                centered_rank,
                -centered_rank,
                skewness,
                -skewness,
                absolute_return_slope,
                -absolute_return_slope,
                stale_mean,
                -stale_mean,
                volatility_as_direction,
                -volatility_as_direction,
                dispersion_as_direction,
                -dispersion_as_direction,
                gaussian_ci_lower_bound,
                -gaussian_ci_lower_bound,
                gaussian_ci_upper_bound,
                -gaussian_ci_upper_bound,
                lag2_autocorrelation_projection,
                -lag2_autocorrelation_projection,
                alternating_sample_difference,
                -alternating_sample_difference,
                stale_endpoint_extrapolation,
                -stale_endpoint_extrapolation,
                median_mad_breakout,
                -median_mad_breakout,
                signed_shannon_entropy,
                -signed_shannon_entropy,
                excess_kurtosis_deviation,
                -excess_kurtosis_deviation,
                jarque_bera_direction,
                -jarque_bera_direction,
                quantile_skew_direction,
                -quantile_skew_direction,
            )
            for statistic_index, score in enumerate(score_vectors):
                # Every core statistic has a paired exact sign-inverse forecast.
                # Neutral windows fall back to opposite base votes within each pair.
                fallback = base if statistic_index % 2 == 0 else -base
                expert = fallback.copy()
                direction = np.sign(
                    np.nan_to_num(score, nan=0.0, posinf=0.0, neginf=0.0)
                ).astype(np.int8)
                usable = direction != 0
                expert[window - 1:][usable] = direction[usable]
                votes[:, column] = expert
                column += 1

    if column != STATISTICAL_SLOP_COUNT:
        raise AssertionError("Unexpected statistical slop count")
    if not np.isin(votes, (-1, 1)).all():
        raise AssertionError("Every statistical slop must emit a hard UP/DOWN vote")
    return votes, names


def select_rolling_best_then_invert_statistical_slop(
    bars: pd.DataFrame,
    votes: np.ndarray,
    base_signal: pd.Series | np.ndarray,
    candidate_names: tuple[str, ...],
    *,
    lookback: int = STATISTICAL_SLOP_LOOKBACK,
    minimum_history: int = STATISTICAL_SLOP_MIN_HISTORY,
) -> tuple[np.ndarray, dict]:
    """Select the most accurate prior expert, then invert its next forecast."""
    base = np.asarray(base_signal, dtype=np.int8).reshape(-1)
    matrix = np.asarray(votes, dtype=np.int8)
    n = len(base)
    if matrix.shape != (n, STATISTICAL_SLOP_COUNT):
        raise ValueError("votes must have shape (len(base_signal), STATISTICAL_SLOP_COUNT)")
    if not np.isin(base, (-1, 1)).all() or not np.isin(matrix, (-1, 1)).all():
        raise ValueError("base_signal and votes must contain only -1 and +1")
    if len(candidate_names) != STATISTICAL_SLOP_COUNT:
        raise ValueError("candidate_names must describe exactly STATISTICAL_SLOP_COUNT statistical slops")
    if not isinstance(lookback, int) or lookback < 1:
        raise ValueError("lookback must be a positive integer")
    if not isinstance(minimum_history, int) or not 1 <= minimum_history <= lookback:
        raise ValueError("minimum_history must be between 1 and lookback")

    # Warm-up is also an explicit negative control: invert the fixed base vote.
    prediction = -base.copy()
    selected_indices = np.full(n, -1, dtype=np.int16)
    if n == 0:
        return prediction, {
            "statistical_slop_count": STATISTICAL_SLOP_COUNT,
            "selection_lookback": lookback,
            "minimum_history": minimum_history,
            "scored_outcomes": 0,
            "warmup_predictions": 0,
            "unique_selected_slops": 0,
            "selection_objective": "highest trailing prequential accuracy",
            "output_transform": "negate selected expert forecast",
            "top_selected_slops": [],
        }

    open_ = pd.to_numeric(bars["open"], errors="coerce").to_numpy(dtype=float)
    close = pd.to_numeric(bars["close"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(open_).all() or not np.isfinite(close).all():
        raise ValueError("Statistical selection requires finite open and close prices")
    if (open_ <= 0.0).any():
        raise ValueError("Statistical selection requires positive open prices")

    contiguous = np.zeros(n, dtype=bool)
    if "timestamp" in bars.columns:
        timestamps = pd.to_datetime(bars["timestamp"], errors="coerce")
        if timestamps.isna().any():
            raise ValueError("Statistical selection requires valid timestamps")
        if n > 1:
            contiguous[1:] = pd.Series(timestamps).diff().eq(
                pd.Timedelta(minutes=5)
            ).fillna(False).to_numpy(dtype=bool)[1:]
    elif n > 1:
        contiguous[1:] = True

    bar_direction = np.sign(close - open_).astype(np.int8)
    correct_buffer = np.zeros((lookback, STATISTICAL_SLOP_COUNT), dtype=np.uint8)
    correct_count = np.zeros(STATISTICAL_SLOP_COUNT, dtype=np.int32)
    cursor = 0
    history = 0
    last_selected = -1

    for row in range(1, n):
        # At close(row), this is the now-observed target for the forecast at row-1.
        if contiguous[row] and bar_direction[row] in (-1, 1):
            newly_correct = (matrix[row - 1] == bar_direction[row]).astype(np.uint8)
            if history == lookback:
                correct_count -= correct_buffer[cursor].astype(np.int32)
            else:
                history += 1
            correct_buffer[cursor] = newly_correct
            correct_count += newly_correct.astype(np.int32)
            cursor = (cursor + 1) % lookback

        if history >= minimum_history:
            best_score = int(correct_count.max())
            best_experts = np.flatnonzero(correct_count == best_score)
            if last_selected in best_experts:
                selected = last_selected
            else:
                selected = int(best_experts[0])
            prediction[row] = -matrix[row, selected]
            selected_indices[row] = selected
            last_selected = selected

    selected = selected_indices[selected_indices >= 0].astype(int)
    counts = np.bincount(selected, minlength=STATISTICAL_SLOP_COUNT)
    top_indices = np.argsort(counts)[::-1][:10]
    top_selected = [
        {"name": candidate_names[int(index)], "uses": int(counts[index])}
        for index in top_indices if counts[index] > 0
    ]
    diagnostics = {
        "statistical_slop_count": STATISTICAL_SLOP_COUNT,
        "source_count": len(SOURCE_NAMES),
        "statistics_per_window": len(STATISTIC_NAMES),
        "window_count": len(WINDOWS),
        "windows": list(WINDOWS),
        "selection_lookback": lookback,
        "minimum_history": minimum_history,
        "selection_objective": "highest trailing prequential accuracy",
        "output_transform": "negate selected expert forecast",
        "scored_outcomes": int(history),
        "warmup_predictions": int(np.sum(selected_indices < 0)),
        "unique_selected_slops": int(np.unique(selected).size) if selected.size else 0,
        "top_selected_slops": top_selected,
    }
    return prediction, diagnostics


def apply_inverse_of_best_statistical_slop(
    bars: pd.DataFrame,
    base_signal: pd.Series | np.ndarray,
) -> tuple[np.ndarray, dict]:
    votes, names = generate_statistical_slop_votes(bars, base_signal)
    return select_rolling_best_then_invert_statistical_slop(
        bars, votes, base_signal, names
    )


def apply_worst_statistical_slop(
    bars: pd.DataFrame,
    base_signal: pd.Series | np.ndarray,
) -> tuple[np.ndarray, dict]:
    """Backward-compatible alias for the active best-expert inversion rule."""
    return apply_inverse_of_best_statistical_slop(bars, base_signal)


def select_frozen_best_then_invert_statistical_slop(
    votes: np.ndarray,
    target: np.ndarray,
    selection_mask: np.ndarray,
    candidate_names: tuple[str, ...],
) -> tuple[np.ndarray, dict]:
    """Select the single strongest expert on a frozen development period, then invert it.

    The selection mask must refer only to a historical development interval.
    Predictions remain row-causal; outcomes from that interval are used once
    to choose the expert and no later outcomes are used to change that choice.
    """
    matrix = np.asarray(votes, dtype=np.int8)
    truth = np.asarray(target, dtype=float).reshape(-1)
    mask = np.asarray(selection_mask, dtype=bool).reshape(-1)
    if matrix.ndim != 2 or matrix.shape[1] != STATISTICAL_SLOP_COUNT:
        raise ValueError("votes must have shape (n_rows, STATISTICAL_SLOP_COUNT)")
    if not (len(truth) == len(mask) == matrix.shape[0]):
        raise ValueError("votes, target and selection_mask must have equal row counts")
    if len(candidate_names) != STATISTICAL_SLOP_COUNT:
        raise ValueError(f"candidate_names must describe exactly {STATISTICAL_SLOP_COUNT} statistical slops")
    if not np.isin(matrix, (-1, 1)).all():
        raise ValueError("votes must contain only -1 and +1")

    valid = mask & np.isfinite(truth) & np.isin(truth, (-1.0, 1.0))
    observations = int(valid.sum())
    if observations < 1:
        raise ValueError("selection_mask must include at least one valid development outcome")

    correct_counts = np.sum(
        matrix[valid] == truth[valid, None], axis=0, dtype=np.int64
    )
    selected_index = int(np.argmax(correct_counts))
    training_accuracy = float(correct_counts[selected_index] / observations)
    raw_prediction = matrix[:, selected_index].copy()
    inverted_prediction = -raw_prediction
    diagnostics = {
        "selection_method": "single best candidate on frozen historical development period",
        "selected_index": selected_index,
        "selected_name": candidate_names[selected_index],
        "training_observations": observations,
        "training_correct": int(correct_counts[selected_index]),
        "training_accuracy": training_accuracy,
        "output_transform": "negate selected candidate forecast",
        "candidate_count": STATISTICAL_SLOP_COUNT,
    }
    return inverted_prediction, diagnostics


def apply_frozen_2023_best_statistical_slop(
    bars: pd.DataFrame,
    base_signal: pd.Series | np.ndarray,
) -> tuple[np.ndarray, dict]:
    """Fit the best statistical vote on 2023 only, then invert it from 2024 onward."""
    base = np.asarray(base_signal, dtype=np.int8).reshape(-1)
    if len(base) != len(bars) or not np.isin(base, (-1, 1)).all():
        raise ValueError("base_signal must align with bars and contain only +/-1")
    n = len(base)
    if n == 0:
        return base.copy(), {
            "selection_method": "frozen 2023 best expert then invert",
            "training_observations": 0,
            "selected_name": None,
            "training_accuracy": None,
            "output_transform": "negate selected candidate forecast",
        }

    open_ = pd.to_numeric(bars["open"], errors="coerce").to_numpy(dtype=float)
    close = pd.to_numeric(bars["close"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(open_).all() or not np.isfinite(close).all():
        raise ValueError("Frozen statistical selection requires finite open and close")
    bar_direction = np.sign(close - open_).astype(np.int8)
    target = np.full(n, np.nan, dtype=float)
    if n > 1:
        target[:-1] = bar_direction[1:]

    rows = np.arange(n)
    if "timestamp" in bars.columns:
        timestamps = pd.to_datetime(bars["timestamp"], errors="coerce", utc=True)
        if timestamps.isna().any() or not timestamps.is_monotonic_increasing:
            raise ValueError("Frozen statistical selection requires ascending timestamps")
        years = timestamps.dt.year.to_numpy(dtype=int)
        next_years = np.concatenate((years[1:], np.array([-1], dtype=int)))
        next_gap = (timestamps.shift(-1) - timestamps).dt.total_seconds().to_numpy()
        contiguous = np.isclose(next_gap, 300.0, rtol=0.0, atol=0.0)
        if np.any(years == 2023):
            selection_mask = (
                (years == 2023)
                & (next_years == 2023)
                & contiguous
                & np.isin(target, (-1.0, 1.0))
            )
            if "tradeable" in bars.columns:
                selection_mask &= bars["tradeable"].to_numpy(dtype=bool)
            evaluation_mask = years >= 2024
            selection_period = "2023 only"
        else:
            split = max(2, min(n - 1, int(np.floor(n * 0.60))))
            selection_mask = (
                (rows < split - 1)
                & contiguous
                & np.isin(target, (-1.0, 1.0))
            )
            evaluation_mask = rows >= split
            selection_period = "first 60% chronological fallback"
    else:
        split = max(2, min(n - 1, int(np.floor(n * 0.60))))
        selection_mask = (
            (rows < split - 1)
            & np.isin(target, (-1.0, 1.0))
        )
        evaluation_mask = rows >= split
        selection_period = "first 60% chronological fallback"

    votes, names = generate_statistical_slop_votes(bars, base)
    inverted, diagnostics = select_frozen_best_then_invert_statistical_slop(
        votes, target, selection_mask, names
    )
    prediction = -base.copy()
    prediction[evaluation_mask] = inverted[evaluation_mask]
    diagnostics.update({
        "selection_period": selection_period,
        "evaluation_rows": int(evaluation_mask.sum()),
        "warmup_rows": int((~evaluation_mask).sum()),
        "statistical_slop_count": STATISTICAL_SLOP_COUNT,
    })
    return prediction, diagnostics


def apply_frozen_2023_octile_stable_best_statistical_slop(
    bars: pd.DataFrame,
    base_signal: pd.Series | np.ndarray,
) -> tuple[np.ndarray, dict]:
    """Fit the most stable statistical vote across eight 2023 chronological blocks, then invert it from 2024 onward."""
    base = np.asarray(base_signal, dtype=np.int8).reshape(-1)
    if len(base) != len(bars) or not np.isin(base, (-1, 1)).all():
        raise ValueError("base_signal must align with bars and contain only +/-1")
    n = len(base)
    if n == 0:
        return base.copy(), {
            "selection_method": "frozen 2023 octile-stable best expert then invert",
            "training_observations": 0,
            "selected_name": None,
            "training_accuracy": None,
            "output_transform": "negate selected candidate forecast",
        }

    open_ = pd.to_numeric(bars["open"], errors="coerce").to_numpy(dtype=float)
    close = pd.to_numeric(bars["close"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(open_).all() or not np.isfinite(close).all():
        raise ValueError("Frozen statistical selection requires finite open and close")
    bar_direction = np.sign(close - open_).astype(np.int8)
    target = np.full(n, np.nan, dtype=float)
    if n > 1:
        target[:-1] = bar_direction[1:]

    rows = np.arange(n)
    if "timestamp" in bars.columns:
        timestamps = pd.to_datetime(bars["timestamp"], errors="coerce", utc=True)
        if timestamps.isna().any() or not timestamps.is_monotonic_increasing:
            raise ValueError("Frozen statistical selection requires ascending timestamps")
        years = timestamps.dt.year.to_numpy(dtype=int)
        next_years = np.concatenate((years[1:], np.array([-1], dtype=int)))
        next_gap = (timestamps.shift(-1) - timestamps).dt.total_seconds().to_numpy()
        contiguous = np.isclose(next_gap, 300.0, rtol=0.0, atol=0.0)
        if np.any(years == 2023):
            selection_mask = (
                (years == 2023)
                & (next_years == 2023)
                & contiguous
                & np.isin(target, (-1.0, 1.0))
            )
            if "tradeable" in bars.columns:
                selection_mask &= bars["tradeable"].to_numpy(dtype=bool)
            evaluation_mask = years >= 2024
            selection_period = "2023 only"
        else:
            split = max(2, min(n - 1, int(np.floor(n * 0.60))))
            selection_mask = (
                (rows < split - 1)
                & contiguous
                & np.isin(target, (-1.0, 1.0))
            )
            evaluation_mask = rows >= split
            selection_period = "first 60% chronological fallback"
    else:
        split = max(2, min(n - 1, int(np.floor(n * 0.60))))
        selection_mask = (
            (rows < split - 1)
            & np.isin(target, (-1.0, 1.0))
        )
        evaluation_mask = rows >= split
        selection_period = "first 60% chronological fallback"

    votes, names = generate_statistical_slop_votes(bars, base)
    inverted, diagnostics = select_frozen_octile_stable_best_then_invert_statistical_slop(
        votes, target, selection_mask, names
    )
    prediction = -base.copy()
    prediction[evaluation_mask] = inverted[evaluation_mask]
    diagnostics.update({
        "selection_period": selection_period,
        "evaluation_rows": int(evaluation_mask.sum()),
        "warmup_rows": int((~evaluation_mask).sum()),
        "statistical_slop_count": STATISTICAL_SLOP_COUNT,
    })
    return prediction, diagnostics


def apply_frozen_2023_stable_best_statistical_slop(
    bars: pd.DataFrame,
    base_signal: pd.Series | np.ndarray,
) -> tuple[np.ndarray, dict]:
    """Fit the most stable high-accuracy statistical vote on two 2023 subperiods, then invert it from 2024 onward."""
    base = np.asarray(base_signal, dtype=np.int8).reshape(-1)
    if len(base) != len(bars) or not np.isin(base, (-1, 1)).all():
        raise ValueError("base_signal must align with bars and contain only +/-1")
    n = len(base)
    if n == 0:
        return base.copy(), {
            "selection_method": "frozen 2023 stable-best expert then invert",
            "training_observations": 0,
            "selected_name": None,
            "training_accuracy": None,
            "output_transform": "negate selected candidate forecast",
        }

    open_ = pd.to_numeric(bars["open"], errors="coerce").to_numpy(dtype=float)
    close = pd.to_numeric(bars["close"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(open_).all() or not np.isfinite(close).all():
        raise ValueError("Frozen statistical selection requires finite open and close")
    bar_direction = np.sign(close - open_).astype(np.int8)
    target = np.full(n, np.nan, dtype=float)
    if n > 1:
        target[:-1] = bar_direction[1:]

    rows = np.arange(n)
    if "timestamp" in bars.columns:
        timestamps = pd.to_datetime(bars["timestamp"], errors="coerce", utc=True)
        if timestamps.isna().any() or not timestamps.is_monotonic_increasing:
            raise ValueError("Frozen statistical selection requires ascending timestamps")
        years = timestamps.dt.year.to_numpy(dtype=int)
        next_years = np.concatenate((years[1:], np.array([-1], dtype=int)))
        next_gap = (timestamps.shift(-1) - timestamps).dt.total_seconds().to_numpy()
        contiguous = np.isclose(next_gap, 300.0, rtol=0.0, atol=0.0)
        if np.any(years == 2023):
            selection_mask = (
                (years == 2023)
                & (next_years == 2023)
                & contiguous
                & np.isin(target, (-1.0, 1.0))
            )
            if "tradeable" in bars.columns:
                selection_mask &= bars["tradeable"].to_numpy(dtype=bool)
            evaluation_mask = years >= 2024
            selection_period = "2023 only"
        else:
            split = max(2, min(n - 1, int(np.floor(n * 0.60))))
            selection_mask = (
                (rows < split - 1)
                & contiguous
                & np.isin(target, (-1.0, 1.0))
            )
            evaluation_mask = rows >= split
            selection_period = "first 60% chronological fallback"
    else:
        split = max(2, min(n - 1, int(np.floor(n * 0.60))))
        selection_mask = (
            (rows < split - 1)
            & np.isin(target, (-1.0, 1.0))
        )
        evaluation_mask = rows >= split
        selection_period = "first 60% chronological fallback"

    votes, names = generate_statistical_slop_votes(bars, base)
    inverted, diagnostics = select_frozen_stable_best_then_invert_statistical_slop(
        votes, target, selection_mask, names
    )
    prediction = -base.copy()
    prediction[evaluation_mask] = inverted[evaluation_mask]
    diagnostics.update({
        "selection_period": selection_period,
        "evaluation_rows": int(evaluation_mask.sum()),
        "warmup_rows": int((~evaluation_mask).sum()),
        "statistical_slop_count": STATISTICAL_SLOP_COUNT,
    })
    return prediction, diagnostics


def apply_frozen_2023_quartile_stable_best_statistical_slop(
    bars: pd.DataFrame,
    base_signal: pd.Series | np.ndarray,
) -> tuple[np.ndarray, dict]:
    """Fit the most stable statistical vote across four 2023 chronological blocks, then invert it from 2024 onward."""
    base = np.asarray(base_signal, dtype=np.int8).reshape(-1)
    if len(base) != len(bars) or not np.isin(base, (-1, 1)).all():
        raise ValueError("base_signal must align with bars and contain only +/-1")
    n = len(base)
    if n == 0:
        return base.copy(), {
            "selection_method": "frozen 2023 quartile-stable best expert then invert",
            "training_observations": 0,
            "selected_name": None,
            "training_accuracy": None,
            "output_transform": "negate selected candidate forecast",
        }

    open_ = pd.to_numeric(bars["open"], errors="coerce").to_numpy(dtype=float)
    close = pd.to_numeric(bars["close"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(open_).all() or not np.isfinite(close).all():
        raise ValueError("Frozen statistical selection requires finite open and close")
    bar_direction = np.sign(close - open_).astype(np.int8)
    target = np.full(n, np.nan, dtype=float)
    if n > 1:
        target[:-1] = bar_direction[1:]

    rows = np.arange(n)
    if "timestamp" in bars.columns:
        timestamps = pd.to_datetime(bars["timestamp"], errors="coerce", utc=True)
        if timestamps.isna().any() or not timestamps.is_monotonic_increasing:
            raise ValueError("Frozen statistical selection requires ascending timestamps")
        years = timestamps.dt.year.to_numpy(dtype=int)
        next_years = np.concatenate((years[1:], np.array([-1], dtype=int)))
        next_gap = (timestamps.shift(-1) - timestamps).dt.total_seconds().to_numpy()
        contiguous = np.isclose(next_gap, 300.0, rtol=0.0, atol=0.0)
        if np.any(years == 2023):
            selection_mask = (
                (years == 2023)
                & (next_years == 2023)
                & contiguous
                & np.isin(target, (-1.0, 1.0))
            )
            if "tradeable" in bars.columns:
                selection_mask &= bars["tradeable"].to_numpy(dtype=bool)
            evaluation_mask = years >= 2024
            selection_period = "2023 only"
        else:
            split = max(2, min(n - 1, int(np.floor(n * 0.60))))
            selection_mask = (
                (rows < split - 1)
                & contiguous
                & np.isin(target, (-1.0, 1.0))
            )
            evaluation_mask = rows >= split
            selection_period = "first 60% chronological fallback"
    else:
        split = max(2, min(n - 1, int(np.floor(n * 0.60))))
        selection_mask = (
            (rows < split - 1)
            & np.isin(target, (-1.0, 1.0))
        )
        evaluation_mask = rows >= split
        selection_period = "first 60% chronological fallback"

    votes, names = generate_statistical_slop_votes(bars, base)
    inverted, diagnostics = select_frozen_quartile_stable_best_then_invert_statistical_slop(
        votes, target, selection_mask, names
    )
    prediction = -base.copy()
    prediction[evaluation_mask] = inverted[evaluation_mask]
    diagnostics.update({
        "selection_period": selection_period,
        "evaluation_rows": int(evaluation_mask.sum()),
        "warmup_rows": int((~evaluation_mask).sum()),
        "statistical_slop_count": STATISTICAL_SLOP_COUNT,
    })
    return prediction, diagnostics


def apply_frozen_2023_stable_best_statistical_slop(
    bars: pd.DataFrame,
    base_signal: pd.Series | np.ndarray,
) -> tuple[np.ndarray, dict]:
    """Fit the most stable high-accuracy statistical vote on two 2023 subperiods, then invert it from 2024 onward."""
    base = np.asarray(base_signal, dtype=np.int8).reshape(-1)
    if len(base) != len(bars) or not np.isin(base, (-1, 1)).all():
        raise ValueError("base_signal must align with bars and contain only +/-1")
    n = len(base)
    if n == 0:
        return base.copy(), {
            "selection_method": "frozen 2023 stable-best expert then invert",
            "training_observations": 0,
            "selected_name": None,
            "training_accuracy": None,
            "output_transform": "negate selected candidate forecast",
        }

    open_ = pd.to_numeric(bars["open"], errors="coerce").to_numpy(dtype=float)
    close = pd.to_numeric(bars["close"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(open_).all() or not np.isfinite(close).all():
        raise ValueError("Frozen statistical selection requires finite open and close")
    bar_direction = np.sign(close - open_).astype(np.int8)
    target = np.full(n, np.nan, dtype=float)
    if n > 1:
        target[:-1] = bar_direction[1:]

    rows = np.arange(n)
    if "timestamp" in bars.columns:
        timestamps = pd.to_datetime(bars["timestamp"], errors="coerce", utc=True)
        if timestamps.isna().any() or not timestamps.is_monotonic_increasing:
            raise ValueError("Frozen statistical selection requires ascending timestamps")
        years = timestamps.dt.year.to_numpy(dtype=int)
        next_years = np.concatenate((years[1:], np.array([-1], dtype=int)))
        next_gap = (timestamps.shift(-1) - timestamps).dt.total_seconds().to_numpy()
        contiguous = np.isclose(next_gap, 300.0, rtol=0.0, atol=0.0)
        if np.any(years == 2023):
            selection_mask = (
                (years == 2023)
                & (next_years == 2023)
                & contiguous
                & np.isin(target, (-1.0, 1.0))
            )
            if "tradeable" in bars.columns:
                selection_mask &= bars["tradeable"].to_numpy(dtype=bool)
            evaluation_mask = years >= 2024
            selection_period = "2023 only"
        else:
            split = max(2, min(n - 1, int(np.floor(n * 0.60))))
            selection_mask = (
                (rows < split - 1)
                & contiguous
                & np.isin(target, (-1.0, 1.0))
            )
            evaluation_mask = rows >= split
            selection_period = "first 60% chronological fallback"
    else:
        split = max(2, min(n - 1, int(np.floor(n * 0.60))))
        selection_mask = (
            (rows < split - 1)
            & np.isin(target, (-1.0, 1.0))
        )
        evaluation_mask = rows >= split
        selection_period = "first 60% chronological fallback"

    votes, names = generate_statistical_slop_votes(bars, base)
    inverted, diagnostics = select_frozen_stable_best_then_invert_statistical_slop(
        votes, target, selection_mask, names
    )
    prediction = -base.copy()
    prediction[evaluation_mask] = inverted[evaluation_mask]
    diagnostics.update({
        "selection_period": selection_period,
        "evaluation_rows": int(evaluation_mask.sum()),
        "warmup_rows": int((~evaluation_mask).sum()),
        "statistical_slop_count": STATISTICAL_SLOP_COUNT,
    })
    return prediction, diagnostics


def select_frozen_worst_then_keep_statistical_slop(
    votes: np.ndarray,
    target: np.ndarray,
    selection_mask: np.ndarray,
    candidate_names: tuple[str, ...],
    *,
    criterion: str = "accuracy",
) -> tuple[np.ndarray, dict]:
    """Freeze the statistically worst development-period expert and keep its raw vote.

    This is a deliberately weak negative-control selection rule. It chooses the
    lowest-accuracy candidate on a historical development interval, then leaves
    that candidate's later forecasts untouched. No evaluation-period labels are
    used to pick or alter the candidate.
    """
    matrix = np.asarray(votes, dtype=np.int8)
    truth = np.asarray(target, dtype=float).reshape(-1)
    mask = np.asarray(selection_mask, dtype=bool).reshape(-1)
    if matrix.ndim != 2 or matrix.shape[1] != STATISTICAL_SLOP_COUNT:
        raise ValueError(f"votes must have shape (n_rows, {STATISTICAL_SLOP_COUNT})")
    if not (len(truth) == len(mask) == matrix.shape[0]):
        raise ValueError("votes, target and selection_mask must have equal row counts")
    if len(candidate_names) != STATISTICAL_SLOP_COUNT:
        raise ValueError("candidate_names must describe exactly 1,000 statistical slops")
    if not np.isin(matrix, (-1, 1)).all():
        raise ValueError("votes must contain only -1 and +1")

    valid = mask & np.isfinite(truth) & np.isin(truth, (-1.0, 1.0))
    observations = int(valid.sum())
    if observations < 1:
        raise ValueError("selection_mask must include at least one valid development outcome")

    if criterion not in {"accuracy", "balanced_accuracy"}:
        raise ValueError("criterion must be 'accuracy' or 'balanced_accuracy'")
    selected_votes = matrix[valid]
    selected_truth = truth[valid]
    correct = selected_votes == selected_truth[:, None]
    correct_counts = np.sum(correct, axis=0, dtype=np.int64)
    training_accuracies = correct_counts / observations

    positive = selected_truth == 1.0
    negative = selected_truth == -1.0
    positive_count = int(positive.sum())
    negative_count = int(negative.sum())
    true_positive = np.sum(selected_votes[positive] == 1, axis=0, dtype=np.int64)
    true_negative = np.sum(selected_votes[negative] == -1, axis=0, dtype=np.int64)
    positive_recall = true_positive / max(1, positive_count)
    negative_recall = true_negative / max(1, negative_count)
    balanced_accuracies = 0.5 * (positive_recall + negative_recall)

    if criterion == "accuracy":
        selected_index = int(np.argmin(training_accuracies))
    else:
        selected_index = int(np.argmin(balanced_accuracies))
    training_accuracy = float(training_accuracies[selected_index])
    training_balanced_accuracy = float(balanced_accuracies[selected_index])
    raw_prediction = matrix[:, selected_index].copy()
    diagnostics = {
        "selection_method": f"single worst-{criterion} candidate on frozen historical development period",
        "selection_criterion": criterion,
        "selected_index": selected_index,
        "selected_name": candidate_names[selected_index],
        "training_observations": observations,
        "training_correct": int(correct_counts[selected_index]),
        "training_accuracy": training_accuracy,
        "training_balanced_accuracy": training_balanced_accuracy,
        "output_transform": "keep raw candidate forecast",
        "candidate_count": STATISTICAL_SLOP_COUNT,
    }
    return raw_prediction, diagnostics


def apply_frozen_2023_worst_statistical_slop(
    bars: pd.DataFrame,
    base_signal: pd.Series | np.ndarray,
    *,
    criterion: str = "accuracy",
) -> tuple[np.ndarray, dict]:
    """Apply the raw vote of the least accurate 2023 statistical candidate from 2024 onward."""
    base = np.asarray(base_signal, dtype=np.int8).reshape(-1)
    if len(base) != len(bars) or not np.isin(base, (-1, 1)).all():
        raise ValueError("base_signal must align with bars and contain only +/-1")
    n = len(base)
    if n == 0:
        return base.copy(), {
            "selection_method": "frozen 2023 worst expert, raw vote",
            "training_observations": 0,
            "selected_name": None,
            "training_accuracy": None,
            "output_transform": "keep raw candidate forecast",
        }

    open_ = pd.to_numeric(bars["open"], errors="coerce").to_numpy(dtype=float)
    close = pd.to_numeric(bars["close"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(open_).all() or not np.isfinite(close).all():
        raise ValueError("Frozen statistical selection requires finite open and close")
    bar_direction = np.sign(close - open_).astype(np.int8)
    target = np.full(n, np.nan, dtype=float)
    if n > 1:
        target[:-1] = bar_direction[1:]

    rows = np.arange(n)
    if "timestamp" in bars.columns:
        timestamps = pd.to_datetime(bars["timestamp"], errors="coerce", utc=True)
        if timestamps.isna().any() or not timestamps.is_monotonic_increasing:
            raise ValueError("Frozen statistical selection requires ascending timestamps")
        years = timestamps.dt.year.to_numpy(dtype=int)
        next_years = np.concatenate((years[1:], np.array([-1], dtype=int)))
        next_gap = (timestamps.shift(-1) - timestamps).dt.total_seconds().to_numpy()
        contiguous = np.isclose(next_gap, 300.0, rtol=0.0, atol=0.0)
        if np.any(years == 2023):
            selection_mask = (
                (years == 2023)
                & (next_years == 2023)
                & contiguous
                & np.isin(target, (-1.0, 1.0))
            )
            if "tradeable" in bars.columns:
                selection_mask &= bars["tradeable"].to_numpy(dtype=bool)
            evaluation_mask = years >= 2024
            selection_period = "2023 only"
        else:
            split = max(2, min(n - 1, int(np.floor(n * 0.60))))
            selection_mask = (
                (rows < split - 1)
                & contiguous
                & np.isin(target, (-1.0, 1.0))
            )
            evaluation_mask = rows >= split
            selection_period = "first 60% chronological fallback"
    else:
        split = max(2, min(n - 1, int(np.floor(n * 0.60))))
        selection_mask = (
            (rows < split - 1)
            & np.isin(target, (-1.0, 1.0))
        )
        evaluation_mask = rows >= split
        selection_period = "first 60% chronological fallback"

    votes, names = generate_statistical_slop_votes(bars, base)
    raw_prediction, diagnostics = select_frozen_worst_then_keep_statistical_slop(
        votes, target, selection_mask, names, criterion=criterion
    )
    prediction = -base.copy()
    prediction[evaluation_mask] = raw_prediction[evaluation_mask]
    diagnostics.update({
        "selection_period": selection_period,
        "evaluation_rows": int(evaluation_mask.sum()),
        "warmup_rows": int((~evaluation_mask).sum()),
        "statistical_slop_count": STATISTICAL_SLOP_COUNT,
    })
    return prediction, diagnostics


def select_frozen_stable_best_then_invert_statistical_slop(
    votes: np.ndarray,
    target: np.ndarray,
    selection_mask: np.ndarray,
    candidate_names: tuple[str, ...],
) -> tuple[np.ndarray, dict]:
    """Select the expert with the strongest worst-half accuracy, then invert it.

    The historical development interval is split chronologically into two
    contiguous parts. The selector maximizes the lower of the two accuracies,
    with pooled accuracy as a tie-break. No evaluation-period label is read.
    """
    matrix = np.asarray(votes, dtype=np.int8)
    truth = np.asarray(target, dtype=float).reshape(-1)
    mask = np.asarray(selection_mask, dtype=bool).reshape(-1)
    if matrix.ndim != 2 or matrix.shape[1] != STATISTICAL_SLOP_COUNT:
        raise ValueError("votes must have shape (n_rows, STATISTICAL_SLOP_COUNT)")
    if not (len(truth) == len(mask) == matrix.shape[0]):
        raise ValueError("votes, target and selection_mask must have equal row counts")
    if len(candidate_names) != STATISTICAL_SLOP_COUNT:
        raise ValueError("candidate_names must describe STATISTICAL_SLOP_COUNT statistical slops")
    if not np.isin(matrix, (-1, 1)).all():
        raise ValueError("votes must contain only -1 and +1")

    valid_rows = np.flatnonzero(
        mask & np.isfinite(truth) & np.isin(truth, (-1.0, 1.0))
    )
    observations = int(valid_rows.size)
    if observations < 4:
        raise ValueError("at least four valid development outcomes are required")
    split = observations // 2
    first_rows = valid_rows[:split]
    second_rows = valid_rows[split:]

    first_accuracy = np.mean(
        matrix[first_rows] == truth[first_rows, None], axis=0
    )
    second_accuracy = np.mean(
        matrix[second_rows] == truth[second_rows, None], axis=0
    )
    pooled_accuracy = np.mean(
        matrix[valid_rows] == truth[valid_rows, None], axis=0
    )
    worst_half_accuracy = np.minimum(first_accuracy, second_accuracy)

    # lexicographic: strongest worst half first, then highest pooled score.
    ordering = np.lexsort((-pooled_accuracy, -worst_half_accuracy))
    selected_index = int(ordering[0])
    raw_prediction = matrix[:, selected_index].copy()
    diagnostics = {
        "selection_method": "frozen best expert by max-min accuracy across two chronological development halves",
        "selection_criterion": "maximize minimum of first-half and second-half 2023 accuracy",
        "selected_index": selected_index,
        "selected_name": candidate_names[selected_index],
        "training_observations": observations,
        "first_half_observations": int(first_rows.size),
        "second_half_observations": int(second_rows.size),
        "first_half_accuracy": float(first_accuracy[selected_index]),
        "second_half_accuracy": float(second_accuracy[selected_index]),
        "worst_half_accuracy": float(worst_half_accuracy[selected_index]),
        "training_accuracy": float(pooled_accuracy[selected_index]),
        "output_transform": "negate selected candidate forecast",
        "candidate_count": STATISTICAL_SLOP_COUNT,
    }
    return -raw_prediction, diagnostics


def select_frozen_quartile_stable_best_then_invert_statistical_slop(
    votes: np.ndarray,
    target: np.ndarray,
    selection_mask: np.ndarray,
    candidate_names: tuple[str, ...],
) -> tuple[np.ndarray, dict]:
    """Select an expert by maximizing its worst accuracy across four chronological blocks."""
    matrix = np.asarray(votes, dtype=np.int8)
    truth = np.asarray(target, dtype=float).reshape(-1)
    mask = np.asarray(selection_mask, dtype=bool).reshape(-1)
    if matrix.ndim != 2 or matrix.shape[1] != STATISTICAL_SLOP_COUNT:
        raise ValueError("votes must have shape (n_rows, STATISTICAL_SLOP_COUNT)")
    if not (len(truth) == len(mask) == matrix.shape[0]):
        raise ValueError("votes, target and selection_mask must have equal row counts")
    if len(candidate_names) != STATISTICAL_SLOP_COUNT:
        raise ValueError("candidate_names must describe STATISTICAL_SLOP_COUNT statistical slops")
    if not np.isin(matrix, (-1, 1)).all():
        raise ValueError("votes must contain only -1 and +1")

    valid_rows = np.flatnonzero(
        mask & np.isfinite(truth) & np.isin(truth, (-1.0, 1.0))
    )
    observations = int(valid_rows.size)
    if observations < 8:
        raise ValueError("at least eight valid development outcomes are required")
    blocks = [block for block in np.array_split(valid_rows, 4) if block.size]
    block_accuracies = np.vstack([
        np.mean(matrix[block] == truth[block, None], axis=0)
        for block in blocks
    ])
    pooled_accuracy = np.mean(
        matrix[valid_rows] == truth[valid_rows, None], axis=0
    )
    worst_block_accuracy = np.min(block_accuracies, axis=0)
    ordering = np.lexsort((-pooled_accuracy, -worst_block_accuracy))
    selected_index = int(ordering[0])
    raw_prediction = matrix[:, selected_index].copy()
    selected_block_scores = [float(scores[selected_index]) for scores in block_accuracies]
    diagnostics = {
        "selection_method": "frozen best expert by max-min accuracy across four chronological development blocks",
        "selection_criterion": "maximize minimum accuracy across four chronological 2023 blocks",
        "selected_index": selected_index,
        "selected_name": candidate_names[selected_index],
        "training_observations": observations,
        "block_observations": [int(block.size) for block in blocks],
        "block_accuracies": selected_block_scores,
        "worst_block_accuracy": float(worst_block_accuracy[selected_index]),
        "training_accuracy": float(pooled_accuracy[selected_index]),
        "output_transform": "negate selected candidate forecast",
        "candidate_count": STATISTICAL_SLOP_COUNT,
    }
    return -raw_prediction, diagnostics


def select_frozen_octile_stable_best_then_invert_statistical_slop(
    votes: np.ndarray,
    target: np.ndarray,
    selection_mask: np.ndarray,
    candidate_names: tuple[str, ...],
) -> tuple[np.ndarray, dict]:
    """Select the expert maximizing its minimum accuracy across eight chronological blocks."""
    matrix = np.asarray(votes, dtype=np.int8)
    truth = np.asarray(target, dtype=float).reshape(-1)
    mask = np.asarray(selection_mask, dtype=bool).reshape(-1)
    if matrix.ndim != 2 or matrix.shape[1] != STATISTICAL_SLOP_COUNT:
        raise ValueError("votes must have shape (n_rows, STATISTICAL_SLOP_COUNT)")
    if not (len(truth) == len(mask) == matrix.shape[0]):
        raise ValueError("votes, target and selection_mask must have equal row counts")
    if len(candidate_names) != STATISTICAL_SLOP_COUNT:
        raise ValueError("candidate_names must describe STATISTICAL_SLOP_COUNT statistical slops")
    if not np.isin(matrix, (-1, 1)).all():
        raise ValueError("votes must contain only -1 and +1")

    valid_rows = np.flatnonzero(
        mask & np.isfinite(truth) & np.isin(truth, (-1.0, 1.0))
    )
    observations = int(valid_rows.size)
    if observations < 16:
        raise ValueError("at least sixteen valid development outcomes are required")
    blocks = [block for block in np.array_split(valid_rows, 8) if block.size]
    block_accuracies = np.vstack([
        np.mean(matrix[block] == truth[block, None], axis=0)
        for block in blocks
    ])
    pooled_accuracy = np.mean(
        matrix[valid_rows] == truth[valid_rows, None], axis=0
    )
    worst_block_accuracy = np.min(block_accuracies, axis=0)
    ordering = np.lexsort((-pooled_accuracy, -worst_block_accuracy))
    selected_index = int(ordering[0])
    raw_prediction = matrix[:, selected_index].copy()
    selected_block_scores = [float(scores[selected_index]) for scores in block_accuracies]
    diagnostics = {
        "selection_method": "frozen best expert by max-min accuracy across eight chronological development blocks",
        "selection_criterion": "maximize minimum accuracy across eight chronological 2023 blocks",
        "selected_index": selected_index,
        "selected_name": candidate_names[selected_index],
        "training_observations": observations,
        "block_observations": [int(block.size) for block in blocks],
        "block_accuracies": selected_block_scores,
        "worst_block_accuracy": float(worst_block_accuracy[selected_index]),
        "training_accuracy": float(pooled_accuracy[selected_index]),
        "output_transform": "negate selected candidate forecast",
        "candidate_count": STATISTICAL_SLOP_COUNT,
    }
    return -raw_prediction, diagnostics
