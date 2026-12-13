from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from reverse.data.loader import load_primary_5m
from reverse.data.preprocessing import build_labeled_frame
from reverse.paths import RAW, REPORTS, ensure_dirs
from reverse.worst_predictor.supertrend_volume_engine import (
    ENGINE_ID,
    hybrid_misaligned_bb2_vol2_signal,
)
from reverse.worst_predictor.trading_risk_degradation import (
    RISK_POLICIES,
    run_risk_degradation_suite,
    summarize_trading_performance,
)


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _year_metrics(ledger: pd.DataFrame) -> dict[str, dict]:
    if ledger.empty:
        return {}
    years = pd.to_datetime(ledger["signal_timestamp"], utc=True).dt.year
    return {
        str(int(year)): summarize_trading_performance(ledger.loc[years == year])
        for year in sorted(years.unique())
    }


def _fmt(value, digits: int = 2) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):,.{digits}f}"


def run(args: argparse.Namespace) -> dict:
    ensure_dirs()
    bars = load_primary_5m()
    labeled = build_labeled_frame(bars, bar_minutes=5)
    timestamps = pd.to_datetime(labeled["timestamp"], errors="coerce")
    next_return = pd.to_numeric(labeled["next_oc_return"], errors="coerce").to_numpy(dtype=float)
    finite_return = np.isfinite(next_return)
    target = np.zeros(len(next_return), dtype=np.int8)
    target[finite_return] = np.sign(next_return[finite_return]).astype(np.int8)
    eligible = (
        labeled["tradeable"].to_numpy(dtype=bool)
        & finite_return
        & np.isin(target, (-1, 1))
    )
    selection_mask = eligible & (timestamps.dt.year.to_numpy() == 2023)
    signal_series, engine_diagnostics = hybrid_misaligned_bb2_vol2_signal(
        labeled,
        target,
        selection_mask,
        return_diagnostics=True,
    )
    signals = signal_series.to_numpy(dtype="int8")

    suite = run_risk_degradation_suite(
        bars,
        signals,
        fee_points_per_side=args.fee_points_per_side,
        slippage_points_per_side=args.slippage_points_per_side,
        vnd_per_point=args.vnd_per_point,
    )

    source_path = RAW / "VN30F1M_5m.csv"
    report_dir = REPORTS / "trading_risk_degradation"
    report_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for item in suite:
        policy = item["policy"]
        original_ledger = item["original_ledger"]
        inverse_ledger = item["inverted_ledger"]
        original_ledger.to_csv(
            report_dir / f"{policy.name}__original.csv", index=False
        )
        inverse_ledger.to_csv(
            report_dir / f"{policy.name}__inverted.csv", index=False
        )
        rows.append(
            {
                "policy": asdict(policy),
                "original_metrics": item["original_metrics"],
                "inverted_metrics": item["inverted_metrics"],
                "original_net_pnl_delta_vs_fixed_points": (
                    item["original_net_pnl_delta_vs_fixed_points"]
                ),
                "worse_original_net_pnl_than_fixed": (
                    item["worse_original_net_pnl_than_fixed"]
                ),
                "original_by_year": _year_metrics(original_ledger),
                "inverted_by_year": _year_metrics(inverse_ledger),
                "ledger_files": {
                    "original": f"trading_risk_degradation/{policy.name}__original.csv",
                    "inverted": f"trading_risk_degradation/{policy.name}__inverted.csv",
                },
            }
        )

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_id": "trading-performance-risk-degradation-v1",
        "base_engine_id": ENGINE_ID,
        "engine_selection_diagnostics": engine_diagnostics,
        "description": (
            "Research-only adverse trading risk overlays applied to the active "
            "engine's unmodified UP/DOWN signals."
        ),
        "data": {
            "file": "data/raw/VN30F1M_5m.csv",
            "sha256": sha256_file(source_path),
            "rows": int(len(bars)),
            "timestamp_start": pd.to_datetime(bars["timestamp"], utc=True).min().isoformat(),
            "timestamp_end": pd.to_datetime(bars["timestamp"], utc=True).max().isoformat(),
            "eligible_trades": int(len(suite[0]["original_ledger"])),
            "execution": (
                "Signal after close t; enter at open of the next contiguous 5-minute "
                "bar; default exit at that bar's close."
            ),
        },
        "cost_assumptions": {
            "fee_points_per_side": float(args.fee_points_per_side),
            "slippage_points_per_side": float(args.slippage_points_per_side),
            "vnd_per_point": (
                None if args.vnd_per_point is None else float(args.vnd_per_point)
            ),
            "warning": (
                "Zero fees/slippage are placeholders, not a realistic net-P&L "
                "estimate. Supply verified execution costs before interpreting "
                "net results economically."
                if args.fee_points_per_side == 0.0
                and args.slippage_points_per_side == 0.0
                else "Cost inputs are user-supplied scenario assumptions, not verified broker fills."
            ),
        },
        "methodology": {
            "signal_and_labels_modified": False,
            "position_sizing": (
                "Feature and dynamic sizing factors are computed causally from "
                "completed bars and previously closed reference trades. The same "
                "size path is applied to original and inverted portfolios."
            ),
            "stop_target_ambiguity": (
                "If OHLC touches both stop and target within one bar, stop is "
                "assumed first. OHLC cannot identify the true intrabar path."
            ),
            "currency_conversion": (
                "VND values are omitted unless --vnd-per-point is supplied."
            ),
            "risk_metrics": [
                "profit factor",
                "maximum drawdown and drawdown duration",
                "recovery factor",
                "ulcer index",
                "historical VaR and CVaR at 95%",
                "worst trade and consecutive-loss streak",
                "unannualized trade Sharpe and Sortino",
                "turnover and position-size exposure",
            ],
        },
        "policies": rows,
    }

    json_path = REPORTS / "TRADING_RISK_DEGRADATION_LATEST.json"
    md_path = REPORTS / "TRADING_RISK_DEGRADATION_LATEST.md"
    json_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")

    lines = [
        "# Trading Performance & Risk Degradation",
        "",
        f"- Generated (UTC): {report['generated_at_utc']}",
        f"- Base engine: {ENGINE_ID}",
        f"- Rows: {len(bars):,}",
        f"- Matched contiguous-bar trades: {report['data']['eligible_trades']:,}",
        f"- Data SHA-256: {report['data']['sha256']}",
        f"- Fee assumption: {_fmt(args.fee_points_per_side, 4)} points/side",
        f"- Slippage assumption: {_fmt(args.slippage_points_per_side, 4)} points/side",
        "",
        "> Research-only negative-control experiment. The active prediction engine and labels are unchanged. Zero cost inputs are not a realistic net-P&L estimate.",
        "",
        "| Policy | Original net (pts) | Inverted net (pts) | Original PF | Original max DD (pts) | Max units | Worse than fixed? |",
        "|---|---:|---:|---:|---:|---:|:---:|",
    ]
    for row in rows:
        original = row["original_metrics"]
        inverse = row["inverted_metrics"]
        lines.append(
            "| "
            + " | ".join(
                (
                    row["policy"]["name"],
                    _fmt(original.get("net_pnl_points")),
                    _fmt(inverse.get("net_pnl_points")),
                    _fmt(original.get("profit_factor")),
                    _fmt(original.get("max_drawdown_points")),
                    _fmt(original.get("maximum_position_units")),
                    str(row["worse_original_net_pnl_than_fixed"]),
                )
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- fixed_control is the one-contract reference portfolio.",
            "- Dynamic sizing factors are computed once from the original signal path and reused for the inverted path, avoiding side-specific sizing look-ahead.",
            "- Martingale and drawdown-chasing intentionally increase risk after losses; they are anti-patterns, not recommended controls.",
            "- Stop/target results depend on OHLC barrier assumptions. Stop is assumed first when both levels are touched.",
            "- Compare original and inverted net P&L, drawdown, profit factor and tail loss on the exact same trade timestamps. A worse original result alone does not establish a successful inversion.",
            "- Historical results are retrospective and do not establish prospective or live profitability.",
            "",
            "## Policy details",
            "",
        ]
    )
    for row in rows:
        lines.extend(
            [
                f"### {row['policy']['name']}",
                "",
                row["policy"]["description"],
                "",
                f"- Original yearly net P&L (points): { {year: _fmt(value.get('net_pnl_points')) for year, value in row['original_by_year'].items()} }",
                f"- Inverted yearly net P&L (points): { {year: _fmt(value.get('net_pnl_points')) for year, value in row['inverted_by_year'].items()} }",
                f"- Original net P&L delta vs fixed: {_fmt(row['original_net_pnl_delta_vs_fixed_points'])}",
                f"- Original worse than fixed: {row['worse_original_net_pnl_than_fixed']}",
                f"- Ledgers: {row['ledger_files']['original']}, {row['ledger_files']['inverted']}",
                "",
            ]
        )
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")
    for row in rows:
        print(
            row["policy"]["name"],
            "original_net=",
            _fmt(row["original_metrics"].get("net_pnl_points")),
            "inverse_net=",
            _fmt(row["inverted_metrics"].get("net_pnl_points")),
            "worse=",
            row["worse_original_net_pnl_than_fixed"],
        )
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run adverse trading performance and risk overlays."
    )
    parser.add_argument(
        "--fee-points-per-side",
        type=float,
        default=0.0,
        help="User-supplied fee in VN30 index points per side; default 0 is not realistic.",
    )
    parser.add_argument(
        "--slippage-points-per-side",
        type=float,
        default=0.0,
        help="User-supplied slippage in VN30 index points per side; default 0 is not realistic.",
    )
    parser.add_argument(
        "--vnd-per-point",
        type=float,
        default=None,
        help="Optional verified VND multiplier; omitted unless supplied explicitly.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
