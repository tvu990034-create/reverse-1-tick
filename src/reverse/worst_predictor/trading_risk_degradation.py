from __future__ import annotations

"""Explicitly adverse portfolio overlays for negative-control research.

This module does not change labels or prediction accuracy. It applies named,
causal risk-management anti-patterns to an existing UP/DOWN signal and reports
their economic consequences in index points.
"""

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd

_REQUIRED = ("timestamp", "open", "high", "low", "close", "volume")
_BAR_NS = pd.Timedelta(minutes=5).value


@dataclass(frozen=True)
class RiskPolicy:
    name: str
    description: str
    sizing_modes: tuple[str, ...] = ()
    max_leverage: float = 1.0
    stop_atr_multiple: float | None = None
    take_profit_atr_multiple: float | None = None


RISK_POLICIES: tuple[RiskPolicy, ...] = (
    RiskPolicy(
        "fixed_control",
        "One contract per signal; no stop/target overlay. Reference control.",
    ),
    RiskPolicy(
        "anti_volatility_sizing",
        "Increases exposure as trailing ATR volatility rises instead of reducing it.",
        ("anti_volatility",),
        max_leverage=4.0,
    ),
    RiskPolicy(
        "loss_chasing_martingale",
        "Doubles exposure after each prior losing trade, capped at 8x.",
        ("martingale",),
        max_leverage=8.0,
    ),
    RiskPolicy(
        "drawdown_chasing",
        "Adds exposure while the reference equity curve is below its prior peak.",
        ("drawdown_chasing",),
        max_leverage=8.0,
    ),
    RiskPolicy(
        "absolute_kelly_overbet",
        "Uses the absolute distance from 50% as an edge estimate, ignoring its sign.",
        ("absolute_kelly_overbet",),
        max_leverage=5.0,
    ),
    RiskPolicy(
        "tight_stop_wide_target",
        "Uses a 0.25-ATR stop and an 8-ATR target; stop takes priority if both are touched.",
        stop_atr_multiple=0.25,
        take_profit_atr_multiple=8.0,
    ),
    RiskPolicy(
        "wide_stop_tiny_target",
        "Uses a 4-ATR stop and a 0.25-ATR target, creating adverse reward/risk asymmetry.",
        stop_atr_multiple=4.0,
        take_profit_atr_multiple=0.25,
    ),
    RiskPolicy(
        "stacked_risk_slop",
        "Stacks anti-volatility sizing, martingale, drawdown chasing and absolute-Kelly overbetting, then adds a 0.25/8-ATR bracket.",
        (
            "anti_volatility",
            "martingale",
            "drawdown_chasing",
            "absolute_kelly_overbet",
        ),
        max_leverage=12.0,
        stop_atr_multiple=0.25,
        take_profit_atr_multiple=8.0,
    ),
)


def _validate_inputs(
    bars: pd.DataFrame, signals: Iterable[int]
) -> tuple[pd.DataFrame, np.ndarray]:
    missing = sorted(set(_REQUIRED).difference(bars.columns))
    if missing:
        raise ValueError(f"Risk simulator requires columns: {missing}")
    work = bars.loc[:, _REQUIRED].copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"], errors="coerce", utc=True)
    if work["timestamp"].isna().any():
        raise ValueError("Risk simulator requires valid timestamps")
    if work["timestamp"].duplicated().any():
        raise ValueError("Risk simulator requires unique timestamps")
    if not work["timestamp"].is_monotonic_increasing:
        raise ValueError("Risk simulator requires ascending timestamps")

    for column in ("open", "high", "low", "close", "volume"):
        work[column] = pd.to_numeric(work[column], errors="coerce")
    values = work.loc[:, ("open", "high", "low", "close", "volume")].to_numpy(
        dtype=float
    )
    if not np.isfinite(values).all():
        raise ValueError("Risk simulator received non-finite OHLCV values")
    if (work[["open", "high", "low", "close"]] <= 0.0).any().any():
        raise ValueError("Risk simulator requires positive OHLC prices")
    if (work["volume"] < 0.0).any():
        raise ValueError("Risk simulator cannot use negative volume")
    if (work["high"] < work[["open", "close", "low"]].max(axis=1)).any():
        raise ValueError("Invalid OHLC: high is below open, close, or low")
    if (work["low"] > work[["open", "close", "high"]].min(axis=1)).any():
        raise ValueError("Invalid OHLC: low is above open, close, or high")

    if work.empty:
        raise ValueError("Risk simulator requires at least two bars")
    try:
        raw_signals = np.asarray(list(signals), dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Signals must be numeric -1/+1 values") from exc
    if raw_signals.ndim != 1 or len(raw_signals) != len(work):
        raise ValueError("Signals must be a one-dimensional array aligned to bars")
    if not np.isfinite(raw_signals).all() or not np.isin(raw_signals, (-1.0, 1.0)).all():
        raise ValueError("Signals must contain only -1 (DOWN) or +1 (UP)")
    return work.reset_index(drop=True), raw_signals.astype(np.int8)


def _market_arrays(
    work: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    open_ = work["open"].to_numpy(dtype=float)
    high = work["high"].to_numpy(dtype=float)
    low = work["low"].to_numpy(dtype=float)
    close = work["close"].to_numpy(dtype=float)

    previous_close = np.concatenate(([close[0]], close[:-1]))
    true_range = np.maximum.reduce(
        (high - low, np.abs(high - previous_close), np.abs(low - previous_close))
    )
    atr = (
        pd.Series(true_range)
        .rolling(14, min_periods=1)
        .mean()
        .to_numpy(dtype=float)
    )
    volatility = atr / close
    volatility_reference = (
        pd.Series(volatility)
        .rolling(40, min_periods=5)
        .median()
        .to_numpy(dtype=float)
    )
    volatility_ratio = np.divide(
        volatility,
        volatility_reference,
        out=np.ones_like(volatility),
        where=np.isfinite(volatility_reference) & (volatility_reference > 0.0),
    )
    volatility_ratio = np.clip(
        np.nan_to_num(volatility_ratio, nan=1.0, posinf=4.0, neginf=0.5),
        0.5,
        4.0,
    )

    next_open = np.concatenate((open_[1:], [np.nan]))
    next_high = np.concatenate((high[1:], [np.nan]))
    next_low = np.concatenate((low[1:], [np.nan]))
    next_close = np.concatenate((close[1:], [np.nan]))
    # Compare Timestamp/Timedelta objects instead of raw int64 values: pandas
    # may preserve ns, us, or another datetime resolution depending on input.
    next_deltas = work["timestamp"].shift(-1) - work["timestamp"]
    contiguous = next_deltas.eq(pd.Timedelta(minutes=5)).to_numpy(dtype=bool)
    valid_next = (
        contiguous
        & np.isfinite(next_open)
        & np.isfinite(next_high)
        & np.isfinite(next_low)
        & np.isfinite(next_close)
    )
    return atr, volatility_ratio, next_open, next_high, next_low, next_close, valid_next


def _validate_policy(policy: RiskPolicy) -> None:
    if not np.isfinite(policy.max_leverage) or policy.max_leverage < 1.0:
        raise ValueError("max_leverage must be finite and at least 1.0")
    if policy.stop_atr_multiple is not None and (
        not np.isfinite(policy.stop_atr_multiple) or policy.stop_atr_multiple <= 0.0
    ):
        raise ValueError("stop_atr_multiple must be finite and positive")
    if policy.take_profit_atr_multiple is not None and (
        not np.isfinite(policy.take_profit_atr_multiple)
        or policy.take_profit_atr_multiple <= 0.0
    ):
        raise ValueError("take_profit_atr_multiple must be finite and positive")


def compute_position_size_multipliers(
    bars: pd.DataFrame,
    signals: Iterable[int],
    policy: RiskPolicy,
    *,
    fee_points_per_side: float = 0.0,
    slippage_points_per_side: float = 0.0,
) -> np.ndarray:
    """Build a causal position-size path using only already-closed outcomes.

    Dynamic sizing is referenced to the original signal direction once, then
    reused unchanged by the original and inverted portfolios. This matched
    schedule makes their gross P&L exactly opposite when no asymmetric stops
    are enabled.
    """
    work, signal_array = _validate_inputs(bars, signals)
    _validate_policy(policy)
    if fee_points_per_side < 0.0 or slippage_points_per_side < 0.0:
        raise ValueError("Fees and slippage must be non-negative")
    if not np.isfinite(fee_points_per_side + slippage_points_per_side):
        raise ValueError("Fees and slippage must be finite")

    atr, volatility_ratio, next_open, _, _, next_close, valid = _market_arrays(work)
    cost_per_round_trip = 2.0 * (
        float(fee_points_per_side) + float(slippage_points_per_side)
    )
    reference_net_per_unit = (
        signal_array * (next_close - next_open) - cost_per_round_trip
    )
    reference_net_per_unit = np.where(valid, reference_net_per_unit, np.nan)

    size = np.zeros(len(work), dtype=float)
    modes = set(policy.sizing_modes)
    allowed = {
        "anti_volatility",
        "martingale",
        "drawdown_chasing",
        "absolute_kelly_overbet",
    }
    unknown = modes.difference(allowed)
    if unknown:
        raise ValueError(f"Unknown risk sizing modes: {sorted(unknown)}")

    equity = 0.0
    peak_equity = 0.0
    loss_streak = 0
    recent_outcomes: list[float] = []
    # Drawdown normalization is strictly trailing; never use a full-sample scale.
    trailing_risk_unit = (
        pd.Series(atr).rolling(40, min_periods=5).median().to_numpy(dtype=float)
    )

    for row in range(len(work)):
        if not valid[row]:
            continue
        multiplier = 1.0

        if "anti_volatility" in modes:
            multiplier *= float(volatility_ratio[row])

        if "martingale" in modes:
            multiplier *= float(2 ** min(loss_streak, 3))

        if "drawdown_chasing" in modes:
            drawdown = max(0.0, peak_equity - equity)
            risk_unit = trailing_risk_unit[row]
            if not np.isfinite(risk_unit) or risk_unit <= 0.0:
                risk_unit = atr[row]
            multiplier *= 1.0 + min(drawdown / (2.0 * max(float(risk_unit), 1e-9)), 3.0)

        if "absolute_kelly_overbet" in modes and len(recent_outcomes) >= 8:
            estimated_win_rate = float(np.mean(np.asarray(recent_outcomes[-40:]) > 0.0))
            # Deliberately discards the sign of the estimated edge. A reliably
            # losing process is treated as a reason to increase the bet as well.
            multiplier *= 1.0 + min(8.0 * abs(estimated_win_rate - 0.5), 3.0)

        size[row] = float(np.clip(multiplier, 1.0, policy.max_leverage))
        realized_reference = float(reference_net_per_unit[row]) * size[row]
        equity += realized_reference
        peak_equity = max(peak_equity, equity)
        recent_outcomes.append(float(reference_net_per_unit[row]))
        if realized_reference < 0.0:
            loss_streak += 1
        else:
            loss_streak = 0

    return size


def simulate_portfolio(
    bars: pd.DataFrame,
    signals: Iterable[int],
    policy: RiskPolicy,
    *,
    direction_multiplier: int = 1,
    position_size: np.ndarray | None = None,
    fee_points_per_side: float = 0.0,
    slippage_points_per_side: float = 0.0,
    vnd_per_point: float | None = None,
) -> pd.DataFrame:
    """Simulate next-contiguous-bar open-to-close trades for one direction."""
    if direction_multiplier not in (-1, 1):
        raise ValueError("direction_multiplier must be +1 or -1")
    _validate_policy(policy)
    if fee_points_per_side < 0.0 or slippage_points_per_side < 0.0:
        raise ValueError("Fees and slippage must be non-negative")
    if not np.isfinite(fee_points_per_side + slippage_points_per_side):
        raise ValueError("Fees and slippage must be finite")
    if vnd_per_point is not None and (
        not np.isfinite(vnd_per_point) or vnd_per_point <= 0.0
    ):
        raise ValueError("vnd_per_point must be finite and positive")

    work, signal_array = _validate_inputs(bars, signals)
    atr, _, next_open, next_high, next_low, next_close, valid = _market_arrays(work)
    if position_size is None:
        sizes = np.ones(len(work), dtype=float)
    else:
        sizes = np.asarray(position_size, dtype=float)
        if sizes.shape != (len(work),) or not np.isfinite(sizes).all():
            raise ValueError("position_size must be a finite array aligned to bars")
        if (sizes < 0.0).any():
            raise ValueError("position_size cannot be negative")

    timestamps = work["timestamp"]
    records: list[dict] = []
    for row in np.flatnonzero(valid & (sizes > 0.0)):
        direction = int(signal_array[row]) * direction_multiplier
        entry = float(next_open[row])
        exit_price = float(next_close[row])
        exit_reason = "next_bar_close"
        current_atr = max(float(atr[row]), 1e-12)

        if policy.stop_atr_multiple is not None:
            stop_distance = policy.stop_atr_multiple * current_atr
            target_distance = (
                policy.take_profit_atr_multiple * current_atr
                if policy.take_profit_atr_multiple is not None
                else None
            )
            stop_price = entry - direction * stop_distance
            target_price = (
                entry + direction * target_distance
                if target_distance is not None
                else None
            )

            if direction > 0:
                stop_hit = float(next_low[row]) <= stop_price
                target_hit = (
                    target_price is not None
                    and float(next_high[row]) >= target_price
                )
            else:
                stop_hit = float(next_high[row]) >= stop_price
                target_hit = (
                    target_price is not None
                    and float(next_low[row]) <= target_price
                )

            # OHLC bars do not reveal intrabar ordering. If both are touched,
            # assume the adverse stop happened first rather than inventing a win.
            if stop_hit:
                exit_price = float(stop_price)
                exit_reason = "stop_loss"
            elif target_hit:
                exit_price = float(target_price)
                exit_reason = "take_profit"

        units = float(sizes[row])
        gross_points = float(direction * (exit_price - entry) * units)
        fees_points = float(2.0 * fee_points_per_side * units)
        slippage_points = float(2.0 * slippage_points_per_side * units)
        net_points = gross_points - fees_points - slippage_points
        record = {
            "signal_timestamp": timestamps.iloc[row].isoformat(),
            "entry_timestamp": timestamps.iloc[row + 1].isoformat(),
            "exit_timestamp": timestamps.iloc[row + 1].isoformat(),
            "signal": int(signal_array[row]),
            "direction": int(direction),
            "entry_price": entry,
            "exit_price": exit_price,
            "atr_at_signal": current_atr,
            "position_units": units,
            "exit_reason": exit_reason,
            "gross_pnl_points": gross_points,
            "fees_points": fees_points,
            "slippage_points": slippage_points,
            "net_pnl_points": net_points,
        }
        if vnd_per_point is not None:
            record["gross_pnl_vnd"] = gross_points * vnd_per_point
            record["net_pnl_vnd"] = net_points * vnd_per_point
        records.append(record)

    return pd.DataFrame.from_records(records)


def summarize_trading_performance(ledger: pd.DataFrame) -> dict:
    """Summarize trade P&L, drawdown, downside risk and turnover."""
    if ledger.empty:
        return {
            "trades": 0,
            "gross_pnl_points": 0.0,
            "net_pnl_points": 0.0,
            "net_expectancy_points": None,
            "win_rate": None,
            "profit_factor": None,
            "gross_profit_points": 0.0,
            "gross_loss_points": 0.0,
            "fees_points": 0.0,
            "slippage_points": 0.0,
            "max_drawdown_points": 0.0,
            "drawdown_duration_trades": 0,
            "recovery_factor": None,
            "ulcer_index_points": 0.0,
            "var_95_points": None,
            "cvar_95_points": None,
            "worst_trade_points": None,
            "best_trade_points": None,
            "max_consecutive_losses": 0,
            "trade_sharpe_unannualized": None,
            "trade_sortino_unannualized": None,
            "turnover_contracts": 0.0,
            "average_position_units": None,
            "maximum_position_units": None,
            "average_holding_bars": None,
        }

    net = ledger["net_pnl_points"].to_numpy(dtype=float)
    gross = ledger["gross_pnl_points"].to_numpy(dtype=float)
    equity = np.cumsum(net)
    peaks = np.maximum.accumulate(np.concatenate(([0.0], equity)))[1:]
    drawdown = equity - peaks
    negative = net[net < 0.0]
    positive = net[net > 0.0]
    var_95 = float(np.quantile(net, 0.05))
    tail = net[net <= var_95]
    gains = float(positive.sum())
    losses = float(-negative.sum())
    max_loss_streak = 0
    current_loss_streak = 0
    drawdown_streak = 0
    max_drawdown_streak = 0
    for value, dd in zip(net, drawdown):
        if value < 0.0:
            current_loss_streak += 1
            max_loss_streak = max(max_loss_streak, current_loss_streak)
        else:
            current_loss_streak = 0
        if dd < 0.0:
            drawdown_streak += 1
            max_drawdown_streak = max(max_drawdown_streak, drawdown_streak)
        else:
            drawdown_streak = 0

    std = float(np.std(net, ddof=1)) if len(net) > 1 else 0.0
    downside = net[net < 0.0]
    downside_std = float(np.std(downside, ddof=1)) if len(downside) > 1 else 0.0
    max_dd = float(min(0.0, drawdown.min()))
    result = {
        "trades": int(len(ledger)),
        "gross_pnl_points": float(gross.sum()),
        "net_pnl_points": float(net.sum()),
        "net_expectancy_points": float(net.mean()),
        "win_rate": float(np.mean(net > 0.0)),
        "profit_factor": float(gains / losses) if losses > 0.0 else None,
        "gross_profit_points": float(np.maximum(gross, 0.0).sum()),
        "gross_loss_points": float(-np.minimum(gross, 0.0).sum()),
        "fees_points": float(ledger["fees_points"].sum()),
        "slippage_points": float(ledger["slippage_points"].sum()),
        "max_drawdown_points": max_dd,
        "drawdown_duration_trades": int(max_drawdown_streak),
        "recovery_factor": float(net.sum() / abs(max_dd)) if max_dd < 0.0 else None,
        "ulcer_index_points": float(np.sqrt(np.mean(np.square(drawdown)))),
        "var_95_points": var_95,
        "cvar_95_points": float(tail.mean()),
        "worst_trade_points": float(net.min()),
        "best_trade_points": float(net.max()),
        "max_consecutive_losses": int(max_loss_streak),
        "trade_sharpe_unannualized": float(net.mean() / std) if std > 0.0 else None,
        "trade_sortino_unannualized": (
            float(net.mean() / downside_std) if downside_std > 0.0 else None
        ),
        "turnover_contracts": float(2.0 * ledger["position_units"].sum()),
        "average_position_units": float(ledger["position_units"].mean()),
        "maximum_position_units": float(ledger["position_units"].max()),
        "average_holding_bars": 1.0,
    }
    if "net_pnl_vnd" in ledger.columns:
        result["net_pnl_vnd"] = float(ledger["net_pnl_vnd"].sum())
        result["gross_pnl_vnd"] = float(ledger["gross_pnl_vnd"].sum())
    return result


def run_risk_degradation_suite(
    bars: pd.DataFrame,
    signals: Iterable[int],
    *,
    fee_points_per_side: float = 0.0,
    slippage_points_per_side: float = 0.0,
    vnd_per_point: float | None = None,
    policies: tuple[RiskPolicy, ...] = RISK_POLICIES,
) -> list[dict]:
    """Evaluate each adverse policy against matched original/inverted portfolios."""
    work, signal_array = _validate_inputs(bars, signals)
    results: list[dict] = []
    baseline_net: float | None = None

    for policy in policies:
        sizes = compute_position_size_multipliers(
            work,
            signal_array,
            policy,
            fee_points_per_side=fee_points_per_side,
            slippage_points_per_side=slippage_points_per_side,
        )
        original_ledger = simulate_portfolio(
            work,
            signal_array,
            policy,
            direction_multiplier=1,
            position_size=sizes,
            fee_points_per_side=fee_points_per_side,
            slippage_points_per_side=slippage_points_per_side,
            vnd_per_point=vnd_per_point,
        )
        inverse_ledger = simulate_portfolio(
            work,
            signal_array,
            policy,
            direction_multiplier=-1,
            position_size=sizes,
            fee_points_per_side=fee_points_per_side,
            slippage_points_per_side=slippage_points_per_side,
            vnd_per_point=vnd_per_point,
        )
        original_metrics = summarize_trading_performance(original_ledger)
        inverse_metrics = summarize_trading_performance(inverse_ledger)
        if policy.name == "fixed_control":
            baseline_net = original_metrics["net_pnl_points"]
        results.append(
            {
                "policy": policy,
                "position_size": sizes,
                "original_metrics": original_metrics,
                "inverted_metrics": inverse_metrics,
                "original_ledger": original_ledger,
                "inverted_ledger": inverse_ledger,
            }
        )

    for item in results:
        item["original_net_pnl_delta_vs_fixed_points"] = (
            None
            if baseline_net is None
            else item["original_metrics"]["net_pnl_points"] - baseline_net
        )
        item["worse_original_net_pnl_than_fixed"] = (
            None
            if baseline_net is None
            else item["original_metrics"]["net_pnl_points"] < baseline_net
        )
    return results
