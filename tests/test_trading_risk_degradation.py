from __future__ import annotations

import numpy as np
import pandas as pd

from reverse.worst_predictor.trading_risk_degradation import (
    RISK_POLICIES,
    RiskPolicy,
    compute_position_size_multipliers,
    run_risk_degradation_suite,
    simulate_portfolio,
    summarize_trading_performance,
)


def _flat_bars(n: int = 80) -> pd.DataFrame:
    open_ = np.full(n, 100.0)
    close = np.full(n, 100.0)
    high = np.full(n, 100.2)
    low = np.full(n, 99.8)
    return pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-05 09:00", periods=n, freq="5min"),
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": np.full(n, 1000.0),
        }
    )


def _losing_bars(n: int = 24) -> pd.DataFrame:
    bars = _flat_bars(n)
    bars["close"] = 99.0
    bars["high"] = 100.2
    bars["low"] = 98.8
    return bars


def test_risk_catalog_contains_distinct_adverse_overlays() -> None:
    names = {policy.name for policy in RISK_POLICIES}
    assert len(RISK_POLICIES) >= 8
    assert {
        "anti_volatility_sizing",
        "loss_chasing_martingale",
        "drawdown_chasing",
        "absolute_kelly_overbet",
        "tight_stop_wide_target",
        "wide_stop_tiny_target",
        "stacked_risk_slop",
    }.issubset(names)


def test_martingale_only_uses_already_closed_losses() -> None:
    bars = _losing_bars()
    signals = np.ones(len(bars), dtype=np.int8)
    policy = RiskPolicy(
        "martingale_test",
        "Test loss-streak sizing.",
        ("martingale",),
        max_leverage=8.0,
    )
    size = compute_position_size_multipliers(bars, signals, policy)
    np.testing.assert_array_equal(size[:5], [1.0, 2.0, 4.0, 8.0, 8.0])
    assert size[-1] == 0.0


def test_anti_volatility_sizing_increases_exposure_on_a_volatility_spike() -> None:
    bars = _flat_bars(100)
    bars.loc[50, "high"] = 110.0
    bars.loc[50, "low"] = 90.0
    signals = np.ones(len(bars), dtype=np.int8)
    policy = next(p for p in RISK_POLICIES if p.name == "anti_volatility_sizing")
    size = compute_position_size_multipliers(bars, signals, policy)
    assert size[50] > 1.0
    assert size[50] <= policy.max_leverage


def test_position_sizing_is_causal_under_future_bar_mutation() -> None:
    bars = _flat_bars(100)
    signals = np.where(np.arange(len(bars)) % 3 == 0, -1, 1).astype(np.int8)
    policy = next(p for p in RISK_POLICIES if p.name == "stacked_risk_slop")
    original = compute_position_size_multipliers(bars, signals, policy)

    changed = bars.copy()
    changed.loc[40:, ["open", "high", "low", "close"]] *= 1.07
    changed.loc[40:, "volume"] *= 4.0
    mutated = compute_position_size_multipliers(changed, signals, policy)
    np.testing.assert_array_equal(original[:40], mutated[:40])


def test_both_bracket_levels_touched_assumes_stop_first() -> None:
    bars = _flat_bars(12)
    bars.loc[1, "high"] = 102.0
    bars.loc[1, "low"] = 98.0
    signals = np.ones(len(bars), dtype=np.int8)
    policy = RiskPolicy(
        "ambiguous_bar_test",
        "Both barrier levels are crossed in one OHLC bar.",
        stop_atr_multiple=0.25,
        take_profit_atr_multiple=0.25,
    )
    ledger = simulate_portfolio(bars, signals, policy)
    first = ledger.iloc[0]
    assert first["exit_reason"] == "stop_loss"
    assert first["exit_price"] < first["entry_price"]


def test_fees_and_slippage_are_charged_on_entry_and_exit() -> None:
    bars = _flat_bars(10)
    bars.loc[1:, "close"] = 101.0
    bars.loc[1:, "high"] = 101.2
    bars.loc[1:, "low"] = 99.8
    signals = np.ones(len(bars), dtype=np.int8)
    policy = next(p for p in RISK_POLICIES if p.name == "fixed_control")
    ledger = simulate_portfolio(
        bars,
        signals,
        policy,
        fee_points_per_side=0.1,
        slippage_points_per_side=0.2,
    )
    first = ledger.iloc[0]
    assert first["gross_pnl_points"] == 1.0
    assert np.isclose(first["fees_points"], 0.2)
    assert np.isclose(first["slippage_points"], 0.4)
    assert np.isclose(first["net_pnl_points"], 0.4)


def test_matched_original_and_inverse_gross_pnl_are_opposites_without_brackets() -> None:
    bars = _flat_bars(30)
    bars["close"] = 100.0 + np.sin(np.arange(len(bars)) / 2.0)
    bars["high"] = np.maximum(bars["open"], bars["close"]) + 0.25
    bars["low"] = np.minimum(bars["open"], bars["close"]) - 0.25
    signals = np.where(np.arange(len(bars)) % 2 == 0, 1, -1).astype(np.int8)
    policy = next(p for p in RISK_POLICIES if p.name == "fixed_control")
    size = compute_position_size_multipliers(bars, signals, policy)
    original = simulate_portfolio(bars, signals, policy, position_size=size)
    inverse = simulate_portfolio(
        bars, signals, policy, direction_multiplier=-1, position_size=size
    )
    assert np.isclose(
        original["gross_pnl_points"].sum() + inverse["gross_pnl_points"].sum(),
        0.0,
    )


def test_summary_reports_tail_risk_drawdown_and_turnover() -> None:
    bars = _losing_bars()
    signals = np.ones(len(bars), dtype=np.int8)
    policy = next(p for p in RISK_POLICIES if p.name == "fixed_control")
    ledger = simulate_portfolio(bars, signals, policy)
    metrics = summarize_trading_performance(ledger)
    for key in (
        "profit_factor",
        "max_drawdown_points",
        "drawdown_duration_trades",
        "var_95_points",
        "cvar_95_points",
        "ulcer_index_points",
        "max_consecutive_losses",
        "turnover_contracts",
    ):
        assert key in metrics
    assert metrics["net_pnl_points"] < 0.0
    assert metrics["max_consecutive_losses"] == len(ledger)


def test_suite_compares_every_overlay_with_matched_inversion() -> None:
    bars = _losing_bars()
    signals = np.ones(len(bars), dtype=np.int8)
    results = run_risk_degradation_suite(bars, signals)
    assert len(results) == len(RISK_POLICIES)
    assert all("original_metrics" in item for item in results)
    assert all("inverted_metrics" in item for item in results)
    assert all(len(item["original_ledger"]) == len(item["inverted_ledger"]) for item in results)


def test_invalid_or_missing_signal_is_rejected() -> None:
    bars = _flat_bars(10)
    with np.testing.assert_raises(ValueError):
        compute_position_size_multipliers(bars, np.zeros(len(bars), dtype=np.int8), RISK_POLICIES[0])
