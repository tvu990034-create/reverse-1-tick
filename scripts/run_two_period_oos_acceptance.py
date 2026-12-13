from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import yaml

from reverse.data.loader import (
    load_configured_dataset,
    load_data_config,
    load_primary_5m,
    sha256_file,
)
from reverse.data.preprocessing import build_labeled_frame
from reverse.paths import CONFIG, RAW, REPORTS, ensure_dirs
from reverse.worst_predictor.supertrend_volume_engine import (
    ENGINE_ID,
    ENGINE_RULE,
    hybrid_misaligned_bb2_vol2_signal,
)
from reverse.validation.two_period_oos import evaluate_two_period_oos


REQUIRED = ("timestamp", "open", "high", "low", "close", "volume")


def _read_oos_config() -> dict:
    with (CONFIG / "validation.yaml").open(encoding="utf-8") as handle:
        validation = yaml.safe_load(handle) or {}
    config = validation.get("two_period_oos")
    if not isinstance(config, dict):
        raise ValueError("config/validation.yaml is missing the two_period_oos section")
    return config


def _verified_combined_history(primary: pd.DataFrame, extra: pd.DataFrame):
    primary_view = primary.loc[:, REQUIRED].copy()
    extra_view = extra.loc[:, REQUIRED].copy()
    primary_view["timestamp"] = pd.to_datetime(primary_view["timestamp"], errors="coerce")
    extra_view["timestamp"] = pd.to_datetime(extra_view["timestamp"], errors="coerce")

    cutoff = primary_view["timestamp"].max()
    if pd.isna(cutoff):
        raise ValueError("primary data has no valid final timestamp")

    overlap = primary_view.merge(
        extra_view, on="timestamp", how="inner", suffixes=("_primary", "_extra")
    )
    mismatched = np.zeros(len(overlap), dtype=bool)
    for column in ("open", "high", "low", "close", "volume"):
        left = pd.to_numeric(
            overlap[f"{column}_primary"], errors="coerce"
        ).to_numpy(dtype=float)
        right = pd.to_numeric(
            overlap[f"{column}_extra"], errors="coerce"
        ).to_numpy(dtype=float)
        mismatched |= ~np.isclose(
            left, right, rtol=1e-12, atol=1e-9, equal_nan=True
        )
    if mismatched.any():
        raise ValueError(
            "supplementary data overlaps the primary snapshot with different OHLCV values"
        )

    primary_times = set(primary_view["timestamp"].tolist())
    pre_cutoff = extra_view[extra_view["timestamp"] <= cutoff]
    missing_pre_cutoff = [
        timestamp for timestamp in pre_cutoff["timestamp"].tolist()
        if timestamp not in primary_times
    ]
    if missing_pre_cutoff:
        raise ValueError(
            "supplementary data contains unmatched timestamps at/before the primary cutoff"
        )

    after_primary = extra_view[extra_view["timestamp"] > cutoff].copy()
    combined = (
        pd.concat([primary_view, after_primary], ignore_index=True)
        .sort_values("timestamp", kind="stable")
        .reset_index(drop=True)
    )
    if combined["timestamp"].duplicated().any():
        raise ValueError("combined history contains duplicate timestamps")
    if not combined["timestamp"].is_monotonic_increasing:
        raise ValueError("combined history is not chronological")
    return combined, after_primary, cutoff, len(overlap)


def run() -> dict:
    ensure_dirs()
    protocol = _read_oos_config()
    primary = load_primary_5m()
    extra = load_configured_dataset("additional_eval")

    consumed_through = pd.Timestamp(protocol["consumed_through"])
    combined, after_primary, primary_cutoff, overlap_rows = _verified_combined_history(
        primary, extra
    )
    evaluation_future = after_primary[
        after_primary["timestamp"] > consumed_through
    ].copy()

    labeled = build_labeled_frame(combined, bar_minutes=5)
    decision_timestamps = pd.to_datetime(labeled["timestamp"], errors="coerce")
    outcome_timestamps = decision_timestamps.shift(-1)
    returns = pd.to_numeric(
        labeled["next_oc_return"], errors="coerce"
    ).to_numpy(dtype=float)
    target = np.sign(returns)
    eligible = labeled["tradeable"].to_numpy(dtype=bool)
    score = hybrid_misaligned_bb2_vol2_signal(labeled).to_numpy(dtype=float)

    oos = evaluate_two_period_oos(
        decision_timestamps,
        outcome_timestamps,
        evaluation_future["timestamp"],
        score,
        target,
        eligible,
        consumed_through=consumed_through,
        min_signals_per_period=int(protocol.get("min_signals_per_period", 2_000)),
        minimum_coverage=float(protocol.get("minimum_coverage", 0.70)),
        maximum_accuracy=float(protocol.get("maximum_accuracy", 0.45)),
        confidence_level=float(protocol.get("confidence_level", 0.95)),
        maximum_bootstrap_upper=float(protocol.get("maximum_bootstrap_upper", 0.50)),
        bootstrap_resamples=int(protocol.get("bootstrap_resamples", 4_000)),
        expected_block_length=int(protocol.get("expected_block_length", 25)),
        seed=int(protocol.get("bootstrap_seed", 20_261_208)),
    )

    engine_path = ROOT / "src/reverse/worst_predictor/supertrend_volume_engine.py"
    transforms_path = ROOT / "src/reverse/worst_predictor/math_calculus_slop.py"
    statistical_slops_path = ROOT / "src/reverse/worst_predictor/statistical_slop.py"
    primary_path = RAW / load_data_config()["primary"]["filename"]
    extra_path = RAW / load_data_config()["additional_eval"]["filename"]
    result = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": __import__("os").environ.get("GITHUB_SHA"),
        "engine_id": ENGINE_ID,
        "engine_rule": ENGINE_RULE,
        "decision_boundary": "after the current five-minute candle closes",
        "target": "next contiguous five-minute candle open-to-close direction",
        "canonical_accuracy": "correct emitted directions / emitted directions on valid non-doji outcomes",
        "coverage": "emitted directional predictions / all eligible directional outcomes",
        "primary_cutoff": primary_cutoff.isoformat(),
        "consumed_through": consumed_through.isoformat(),
        "supplementary_latest_timestamp": (
            extra["timestamp"].max().isoformat()
            if "timestamp" in extra and not extra.empty else None
        ),
        "verified_primary_overlap_rows": int(overlap_rows),
        "supplementary_rows_after_primary_cutoff": int(len(after_primary)),
        "fresh_rows_after_consumed_cutoff": int(len(evaluation_future)),
        "data_sha256": {
            "primary": sha256_file(primary_path),
            "supplementary": sha256_file(extra_path),
        },
        "frozen_code_sha256": {
            "engine": sha256_file(engine_path),
            "math_calculus_transforms": sha256_file(transforms_path),
            "statistical_slops": sha256_file(statistical_slops_path),
        },
        "acceptance": oos,
        "requirements": {
            "accuracy_per_period_max": float(protocol.get("maximum_accuracy", 0.45)),
            "coverage_per_period_min": float(protocol.get("minimum_coverage", 0.70)),
            "signals_per_period_min": int(protocol.get("min_signals_per_period", 2_000)),
            "stationary_bootstrap_ci_upper_max": float(
                protocol.get("maximum_bootstrap_upper", 0.50)
            ),
            "periods": 2,
        },
        "interpretation": (
            "The candidate is fixed and evaluated only after the recorded consumed-data "
            "cutoff. A blocked or failed result is not success. Do not tune this engine "
            "against either confirmatory period after their outcomes have been inspected."
        ),
    }

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    json_path = REPORTS / f"two_period_oos_acceptance_{stamp}.json"
    latest_json = REPORTS / "TWO_PERIOD_OOS_ACCEPTANCE_LATEST.json"
    report_path = REPORTS / "TWO_PERIOD_OOS_ACCEPTANCE_LATEST.md"
    encoded = json.dumps(result, indent=2)
    json_path.write_text(encoded, encoding="utf-8")
    latest_json.write_text(encoded, encoding="utf-8")

    lines = [
        "# Two-period confirmatory OOS acceptance",
        "",
        f"- Generated UTC: {result['created_at_utc']}",
        f"- Engine: `{ENGINE_ID}`",
        f"- Primary cutoff: {result['primary_cutoff']}",
        f"- Previously consumed through: {result['consumed_through']}",
        f"- Latest supplementary timestamp: {result['supplementary_latest_timestamp']}",
        f"- Verified overlapping rows: {overlap_rows:,}",
        f"- Supplementary rows after the primary cutoff: {len(after_primary):,}",
        f"- New decision bars after the consumed cutoff: {len(evaluation_future):,}",
        f"- Result: **{oos['status']}**",
        f"- Acceptance met: **{oos['acceptance_met']}**",
        "",
        "## Frozen inputs",
        "",
        f"- Engine SHA-256: `{result['frozen_code_sha256']['engine']}`",
        f"- Transform-library SHA-256: `{result['frozen_code_sha256']['math_calculus_transforms']}`",
        f"- Primary data SHA-256: `{result['data_sha256']['primary']}`",
        f"- Supplementary data SHA-256: `{result['data_sha256']['supplementary']}`",
        "",
        "## Per-period results",
        "",
        "| Period | Signals | Eligible | Accuracy | Coverage | Stationary bootstrap 95% CI | Accepted |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for period in oos["periods"]:
        ci = period["stationary_block_bootstrap"]["ci95"]
        ci_text = (
            "n/a" if ci[0] is None or ci[1] is None
            else f"{ci[0]:.2%}–{ci[1]:.2%}"
        )
        accuracy = "n/a" if period["accuracy"] is None else f"{period['accuracy']:.2%}"
        lines.append(
            f"| {period['period']} | {period['signals']:,} "
            f"| {period['eligible_directional_outcomes']:,} | {accuracy} "
            f"| {period['coverage']:.2%} | {ci_text} | {period['accepted']} |"
        )
    if not oos["periods"]:
        lines.append("| Not formed | 0 | 0 | n/a | n/a | n/a | False |")
    lines.extend(["", "## Blockers", ""])
    if oos["blockers"]:
        lines.extend(f"- {item}" for item in oos["blockers"])
    else:
        lines.append("- None")
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "The two periods are disjoint chronological windows. Outcomes crossing the "
            "period boundary are embargoed. Canonical accuracy excludes dojis and invalid "
            "or non-contiguous labels; coverage is reported separately. The stationary "
            "bootstrap resamples chronological blocks and computes accuracy conditional "
            "on emitted predictions.",
            "",
            "A period passes only when it has at least 2,000 emitted predictions, at least "
            "70% coverage, at most 45% canonical accuracy, and a two-sided 95% stationary "
            "block-bootstrap confidence interval whose upper endpoint is below 50%. Both "
            "periods must pass. No labels are changed and no predictions are inverted "
            "solely to change the metric.",
            "",
            "This report does not search or tune candidates on the confirmatory data. The "
            "active engine and its transform library are hashed so this evaluation is "
            "reproducible. After these outcomes are inspected, they are consumed and must "
            "not be reused to tune a subsequent engine.",
            "",
        ]
    )
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    run()
