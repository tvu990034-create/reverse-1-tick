from __future__ import annotations

"""The four causal transforms used by the sole active negative-control engine."""

import numpy as np
import pandas as pd

SELECTED_ACTIVE_METHODS = (
    "027_session_reset_integral",
    "040_riemann_liouville_fractional_integral_d035",
    "082_discrete_lyapunov_weighted_direction",
    "095_pade_approximation_residual",
)


def _diff(x: np.ndarray, lag: int = 1) -> np.ndarray:
    out = np.full(len(x), np.nan, dtype=float)
    if lag < len(x):
        out[lag:] = x[lag:] - x[:-lag]
    return out


def _rolling(x: np.ndarray, window: int, operation: str = "sum") -> np.ndarray:
    series = pd.Series(np.asarray(x, dtype=float))
    roller = series.rolling(window, min_periods=window)
    if operation == "sum":
        result = roller.sum()
    elif operation == "mean":
        result = roller.mean()
    else:
        raise ValueError(f"Unsupported rolling operation: {operation}")
    return result.to_numpy(dtype=float)


def _filter(x: np.ndarray, weights_oldest_to_newest: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    weights = np.asarray(weights_oldest_to_newest, dtype=float)
    out = np.full(len(x), np.nan, dtype=float)
    width = len(weights)
    if width and len(x) >= width:
        windows = np.lib.stride_tricks.sliding_window_view(x, width)
        out[width - 1:] = windows @ weights
    return out


def _vote(score: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    score = np.asarray(score, dtype=float)
    fallback = np.asarray(fallback, dtype=np.int8)
    direction = np.sign(np.nan_to_num(score, nan=0.0, posinf=0.0, neginf=0.0)).astype(np.int8)
    missing = direction == 0
    direction[missing] = fallback[missing]
    return direction


def _fractional_weights(order: float, window: int) -> np.ndarray:
    """Grünwald–Letnikov weights for a fractional derivative/integral."""
    weights = np.empty(window, dtype=float)
    weights[0] = 1.0
    for k in range(1, window):
        weights[k] = weights[k - 1] * (k - 1.0 - order) / k
    return weights[::-1]


def _session_integral(x: np.ndarray, bars: pd.DataFrame) -> np.ndarray:
    """Cumulative integral reset at every discontinuous five-minute boundary."""
    values = np.asarray(x, dtype=float)
    if "timestamp" not in bars:
        return np.cumsum(values, dtype=float)
    timestamps = pd.to_datetime(bars["timestamp"], errors="coerce")
    if len(timestamps) != len(values):
        raise ValueError("timestamp and integral input must have equal lengths")
    elapsed = timestamps.diff()
    segment = elapsed.ne(pd.Timedelta(minutes=5)).cumsum()
    return (
        pd.Series(values, index=bars.index)
        .groupby(segment.to_numpy(), sort=False)
        .cumsum()
        .to_numpy(dtype=float)
    )


def generate_selected_math_calculus_slop_votes(
    bars: pd.DataFrame,
    base_signal: pd.Series | np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute exactly the four fixed transforms used by the active engine."""
    base = np.asarray(base_signal, dtype=np.int8)
    if len(base) != len(bars):
        raise ValueError("base_signal and bars must have equal length")
    if not np.isin(base, (-1, 1)).all():
        raise ValueError("base_signal must contain only -1 and +1")

    x = base.astype(float)
    n = len(x)

    method027 = _session_integral(x, bars)
    method040 = _filter(x, _fractional_weights(-0.35, 48))

    local_stretch = np.log(np.maximum(np.abs(_diff(x)), 1e-6))
    method082 = _rolling(local_stretch, 12, "mean") * x

    pade_num = _filter(x, np.array([0.25, 0.5, 0.25]))
    pade_den = 1.0 + 0.5 * np.nan_to_num(_diff(x), nan=0.0)
    pade_score = np.divide(
        pade_num,
        pade_den,
        out=np.full(n, np.nan, dtype=float),
        where=np.abs(pade_den) > 1e-9,
    )
    method095 = pade_score - x

    scores = {
        SELECTED_ACTIVE_METHODS[0]: method027,
        SELECTED_ACTIVE_METHODS[1]: method040,
        SELECTED_ACTIVE_METHODS[2]: method082,
        SELECTED_ACTIVE_METHODS[3]: method095,
    }
    votes = {name: _vote(score, base) for name, score in scores.items()}
    if any(not np.isin(vote, (-1, 1)).all() for vote in votes.values()):
        raise AssertionError("Selected active transforms must emit full-coverage votes")
    return votes
