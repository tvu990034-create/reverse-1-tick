from __future__ import annotations

import csv
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd

from reverse.data.loader import load_configured_dataset, load_data_config, load_primary_5m, sha256_file
from reverse.data.preprocessing import build_labeled_frame
from reverse.data.validator import validate_ohlcv
from reverse.paths import RAW, REPORTS, ensure_dirs
from reverse.validation.data_freshness import assess_data_freshness
from reverse.validation.direction_metrics import directional_diagnostics
from reverse.validation.direction_metrics import forced_direction_diagnostics
from reverse.worst_predictor.supertrend_volume_engine import (
    ENGINE_DESCRIPTION,
    ENGINE_ID,
    ENGINE_RULE,
    hybrid_misaligned_bb2_vol2_signal,
)


ENGINE_POLARITY = (
    "1,000-variant causal statistical worst-expert selector over the previous "
    "512 completed eligible outcomes; current and future target labels are not read"
)


def _metrics(score, target, eligible, mask, volume):
    return directional_diagnostics(score, target, eligible, mask, volume)

def _period_row(label, score, target, eligible, mask, volume):
    return {"period": label, **_metrics(score, target, eligible, mask, volume)}


def _forced_eligibility_mask(labeled: pd.DataFrame) -> np.ndarray:
    """Include only contiguous next bars with finite, positive OHLC endpoints."""
    timestamps = pd.to_datetime(labeled["timestamp"], errors="coerce")
    contiguous = (
        timestamps.shift(-1) - timestamps
    ).eq(pd.Timedelta(minutes=5)).to_numpy(dtype=bool)
    returns = pd.to_numeric(labeled["next_oc_return"], errors="coerce").to_numpy(dtype=float)
    next_open = pd.to_numeric(labeled["next_open"], errors="coerce").to_numpy(dtype=float)
    next_close = pd.to_numeric(labeled["next_close"], errors="coerce").to_numpy(dtype=float)
    return (
        contiguous
        & np.isfinite(returns)
        & np.isfinite(next_open)
        & np.isfinite(next_close)
        & (next_open > 0.0)
        & (next_close > 0.0)
    )


def _evaluate_incremental_holdout(primary: pd.DataFrame) -> dict:
    """Evaluate only additional-eval candles strictly after the primary cutoff.

    Overlapping timestamps must match the primary snapshot exactly. The final
    primary candle is retained as a decision row so its next-bar label can be
    scored when the additional data begins with a contiguous five-minute bar.
    """
    config = load_data_config()
    spec = config.get("additional_eval") or {}
    filename = spec.get("filename")
    if not filename:
        return {"available": False, "reason": "No additional_eval dataset is configured."}

    try:
        extra = load_configured_dataset("additional_eval")
    except (FileNotFoundError, OSError, pd.errors.EmptyDataError) as exc:
        return {"available": False, "reason": f"Optional additional_eval dataset unavailable: {exc}"}

    if extra.empty:
        return {"available": False, "reason": "The additional_eval dataset is empty."}

    required = ["timestamp", "open", "high", "low", "close", "volume"]
    if any(column not in extra.columns for column in required):
        raise ValueError("additional_eval dataset does not contain normalized OHLCV columns")
    primary_view = primary.loc[:, required].copy()
    extra_view = extra.loc[:, required].copy()
    cutoff = pd.to_datetime(primary_view["timestamp"], errors="coerce").max()
    if pd.isna(cutoff):
        raise ValueError("primary dataset has no valid cutoff timestamp")

    overlap = primary_view.merge(
        extra_view, on="timestamp", how="inner", suffixes=("_primary", "_extra")
    )
    mismatched_overlap_rows = np.zeros(len(overlap), dtype=bool)
    for column in ("open", "high", "low", "close", "volume"):
        left = pd.to_numeric(overlap[f"{column}_primary"], errors="coerce").to_numpy(dtype=float)
        right = pd.to_numeric(overlap[f"{column}_extra"], errors="coerce").to_numpy(dtype=float)
        mismatched_overlap_rows |= ~np.isclose(left, right, rtol=1e-12, atol=1e-9, equal_nan=True)
    if np.any(mismatched_overlap_rows):
        raise ValueError(
            "additional_eval overlaps primary with different OHLCV values; "
            "refusing to mix inconsistent source snapshots"
        )

    primary_times = set(pd.to_datetime(primary_view["timestamp"], errors="coerce"))
    pre_cutoff_extra = extra_view[
        pd.to_datetime(extra_view["timestamp"], errors="coerce") <= cutoff
    ]
    unmatched_pre_cutoff = sum(
        timestamp not in primary_times
        for timestamp in pd.to_datetime(pre_cutoff_extra["timestamp"], errors="coerce")
    )
    if unmatched_pre_cutoff:
        raise ValueError(
            "additional_eval contains timestamps at/before the primary cutoff "
            "that are absent from primary; refusing ambiguous historical mixing"
        )

    future = extra_view[
        pd.to_datetime(extra_view["timestamp"], errors="coerce") > cutoff
    ].copy()
    if future.empty:
        return {
            "available": True,
            "reason": "additional_eval contains no rows later than the primary cutoff.",
            "boundary_timestamp": str(cutoff),
            "overlap_rows_verified": int(len(overlap)),
            "new_bars": 0,
            "sample_adequate_for_decision": False,
        }

    combined = (
        pd.concat([primary_view, future], ignore_index=True)
        .sort_values("timestamp")
        .drop_duplicates("timestamp", keep="last")
        .reset_index(drop=True)
    )
    labeled = build_labeled_frame(combined, bar_minutes=5)
    timestamps = pd.to_datetime(labeled["timestamp"], errors="coerce")
    evaluation_mask = (timestamps >= cutoff).to_numpy(dtype=bool)
    returns = pd.to_numeric(labeled["next_oc_return"], errors="coerce").to_numpy(dtype=float)
    target = np.sign(returns)
    volume = pd.to_numeric(labeled["volume"], errors="coerce").to_numpy(dtype=float)
    eligible = (
        labeled["tradeable"].to_numpy(dtype=bool)
        & np.isfinite(returns)
        & (target != 0.0)
    )
    score = hybrid_misaligned_bb2_vol2_signal(labeled).to_numpy(dtype=float)
    forced_eligible = _forced_eligibility_mask(labeled)

    directional = _metrics(score, target, eligible, evaluation_mask, volume)
    forced = forced_direction_diagnostics(score, target, forced_eligible, evaluation_mask)
    sample_adequate = directional["signals"] >= 2000
    return {
        "available": True,
        "reason": None,
        "boundary_timestamp": str(cutoff),
        "decision_rows_including_boundary": int(evaluation_mask.sum()),
        "overlap_rows_verified": int(len(overlap)),
        "new_bars": int(len(future)),
        "first_new_bar": str(pd.to_datetime(future["timestamp"]).min()),
        "last_new_bar": str(pd.to_datetime(future["timestamp"]).max()),
        "directional_metrics": directional,
        "forced_action_metrics": forced,
        "sample_adequate_for_decision": bool(sample_adequate),
        "interpretation": (
            "Strictly post-primary incremental replay; the candidate rule was not fitted "
            "on these post-cutoff labels. This is informative only unless at least 2,000 "
            "directional signals are available."
        ),
    }


def run_validation() -> dict:
    """Evaluate exactly one fixed UP/DOWN engine. No search or model selection."""
    ensure_dirs()
    bars = load_primary_5m()
    data_quality = validate_ohlcv(bars)
    if not data_quality["ok"]:
        details = "; ".join(data_quality["issues"])
        raise ValueError(f"primary OHLCV data failed integrity validation: {details}")
    labeled = build_labeled_frame(bars, bar_minutes=5)
    timestamps = pd.to_datetime(labeled["timestamp"], errors="coerce")
    if timestamps.isna().any():
        raise ValueError("primary dataset contains invalid timestamps")

    validation_time = datetime.now(timezone.utc)
    data_freshness = assess_data_freshness(timestamps.max(), validation_time)
    data_config = load_data_config()
    primary_path = RAW / data_config["primary"]["filename"]
    additional_eval_filename = (data_config.get("additional_eval") or {}).get("filename")
    additional_eval_path = RAW / additional_eval_filename if additional_eval_filename else None
    additional_eval_present = bool(additional_eval_path and additional_eval_path.is_file())
    data_source = {
        "source_repo": data_config.get("source_repo"),
        "source_snapshot_sha": data_config.get("source_snapshot_sha"),
        "primary_filename": data_config["primary"]["filename"],
        "primary_sha256": sha256_file(primary_path) if primary_path.is_file() else None,
        "additional_eval_filename": additional_eval_filename,
        "additional_eval_present": additional_eval_present,
        "additional_eval_sha256": (
            sha256_file(additional_eval_path)
            if additional_eval_present and additional_eval_path is not None else None
        ),
    }

    returns = pd.to_numeric(labeled["next_oc_return"], errors="coerce").to_numpy(dtype=float)
    target = np.sign(returns)
    volume = pd.to_numeric(labeled["volume"], errors="coerce").to_numpy(dtype=float)
    eligible = (
        labeled["tradeable"].to_numpy(dtype=bool)
        & np.isfinite(returns)
        & (target != 0.0)
    )
    # Secondary forced-action denominator: every valid contiguous next bar,
    # including dojis. A doji is a miss for a forced UP/DOWN prediction.
    next_open = pd.to_numeric(labeled["next_open"], errors="coerce").to_numpy(dtype=float)
    contiguous_next = (
        labeled["timestamp"].shift(-1) - labeled["timestamp"]
    ).eq(pd.Timedelta(minutes=5)).to_numpy(dtype=bool)
    forced_eligible = _forced_eligibility_mask(labeled)
    score = hybrid_misaligned_bb2_vol2_signal(labeled).to_numpy(dtype=float)
    years = timestamps.dt.year.to_numpy()
    quarters = timestamps.dt.year.astype(str) + "Q" + timestamps.dt.quarter.astype(str)

    annual_rows = []
    for year in sorted(np.unique(years)):
        mask = years == year
        annual_rows.append(_period_row(str(year), score, target, eligible, mask, volume))

    quarterly_rows = []
    for quarter in sorted(quarters.unique()):
        mask = (quarters == quarter).to_numpy(dtype=bool)
        quarterly_rows.append(_period_row(str(quarter), score, target, eligible, mask, volume))

    overall = _metrics(score, target, eligible, np.ones(len(target), dtype=bool), volume)
    test_mask = years >= 2024
    test_overall = _metrics(score, target, eligible, test_mask, volume)
    incremental_holdout = _evaluate_incremental_holdout(bars)

    forced_annual_rows = [
        {
            "period": str(year),
            **forced_direction_diagnostics(
                score, target, forced_eligible, years == year
            ),
        }
        for year in sorted(np.unique(years))
    ]
    forced_quarterly_rows = [
        {
            "period": str(quarter),
            **forced_direction_diagnostics(
                score, target, forced_eligible,
                (quarters == quarter).to_numpy(dtype=bool),
            ),
        }
        for quarter in sorted(quarters.unique())
    ]
    forced_overall = forced_direction_diagnostics(
        score, target, forced_eligible, np.ones(len(target), dtype=bool)
    )
    forced_test_overall = forced_direction_diagnostics(
        score, target, forced_eligible, test_mask
    )
    created_at = validation_time.isoformat()
    stamp = validation_time.strftime("%Y%m%dT%H%M%SZ")
    annual_csv = REPORTS / f"temporal_generalization_annual_{stamp}.csv"
    quarterly_csv = REPORTS / f"temporal_generalization_quarterly_{stamp}.csv"
    report_path = REPORTS / "TEMPORAL_GENERALIZATION_LATEST.md"
    json_path = REPORTS / f"temporal_generalization_{stamp}.json"

    for path, rows in ((annual_csv, annual_rows), (quarterly_csv, quarterly_rows)):
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    result = {
        "created_at_utc": created_at,
        "git_commit": os.getenv("GITHUB_SHA"),
        "primary_bars": int(len(bars)),
        "data_quality": data_quality,
        "data_start": str(timestamps.min()),
        "data_end": str(timestamps.max()),
        "data_freshness": data_freshness,
        "data_source": data_source,
        "engine_count": 1,
        "engine_id": ENGINE_ID,
        "engine_description": ENGINE_DESCRIPTION,
        "engine_rule": ENGINE_RULE,
        "polarity": ENGINE_POLARITY,
        "target": "next contiguous 5-minute candle open-to-close direction; UP=+1, DOWN=-1",
        "decision_boundary": "completed current candle close",
        "eligibility": "valid contiguous next 5-minute candle; doji and invalid outcomes excluded",
        "annual_results": annual_rows,
        "quarterly_results": quarterly_rows,
        "full_history_metrics_including_2023": overall,
        "2024_onward_historical_replay_metrics": test_overall,
        "incremental_post_primary_holdout": incremental_holdout,
        "binary_action_metrics_including_dojis": {
            "definition": (
                "Correct UP/DOWN calls divided by all valid contiguous next candles; "
                "dojis and abstentions count as misses. This is secondary and does "
                "not replace canonical directional accuracy, which excludes dojis."
            ),
            "full_history": forced_overall,
            "2024_onward": forced_test_overall,
            "annual_results": forced_annual_rows,
            "quarterly_results": forced_quarterly_rows,
        },
        "warnings": [
            "This engine was selected after inspecting historical candidate diagnostics; historical scores are not a fresh untouched holdout.",
            "2023 is reported for completeness but is not an independent out-of-sample year.",
            "2026 Q4 and the 2026 annual result are partial through the dataset end date.",
            "Directional accuracy is shown beside target balance, signal balance, constant-direction baselines, and balanced accuracy to expose prediction bias.",
            "Only future unseen observations can confirm whether low accuracy persists.",
        ],
        "files": {
            "annual_csv": annual_csv.name,
            "quarterly_csv": quarterly_csv.name,
            "markdown": report_path.name,
        },
    }
    if not incremental_holdout.get("available"):
        result["warnings"].append(
            "No independently later additional_eval rows were available; the benchmark remains a historical replay."
        )
    elif not incremental_holdout.get("sample_adequate_for_decision", False):
        result["warnings"].append(
            "The post-primary incremental holdout has fewer than 2,000 directional signals and is informational only."
        )

    if data_freshness["is_stale"]:
        result["warnings"].append(
            f"Primary 5-minute data is stale: latest bar is {data_freshness['age_days']} calendar days before the UTC run date."
        )
    if data_freshness["is_future_dated"]:
        result["warnings"].append(
            "Primary 5-minute data contains a latest bar dated after the UTC run date; verify timestamp timezone handling."
        )

    json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    def pct(value):
        return "n/a" if value is None else f"{100.0 * value:.2f}%"

    def table(rows):
        lines = [
            "| Period | Accuracy | Correct | Wrong | Signals | Eligible | Coverage | Signal volume total | Avg volume/signal |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for row in rows:
            lines.append(
                f"| {row['period']} | {pct(row['accuracy'])} | {row['correct']} | {row['wrong']} "
                f"| {row['signals']} | {row['eligible_outcomes']} | {row['coverage']:.2%} "
                f"| {row['signal_volume_total']:,.0f} | {row['signal_volume_mean']:,.0f} |"
            )
        return lines

    def balance_table(rows):
        lines = [
            "| Period | Accuracy | Balanced accuracy | Target UP | Signal UP | Always-UP baseline | Always-DOWN baseline | Lift vs best constant |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for row in rows:
            lines.append(
                f"| {row['period']} | {pct(row['accuracy'])} | {pct(row['balanced_accuracy'])} "
                f"| {pct(row['target_up_share'])} | {pct(row['signal_up_share'])} "
                f"| {pct(row['always_up_accuracy'])} | {pct(row['always_down_accuracy'])} "
                f"| {pct(row['accuracy_lift_vs_best_constant'])} |"
            )
        return lines
    def forced_table(rows):
        lines = [
            "| Period | Forced accuracy incl. dojis | Correct / wrong | Signals | Contiguous outcomes | Coverage | Dojis | Abstentions |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for row in rows:
            lines.append(
                f"| {row['period']} | {pct(row['forced_accuracy'])} "
                f"| {row['correct']} / {row['wrong']} | {row['signals']} "
                f"| {row['contiguous_outcomes']} | {row['coverage']:.2%} "
                f"| {row['doji_outcomes']} | {row['abstentions']} |"
            )
        return lines

    if incremental_holdout.get("available") and incremental_holdout.get("directional_metrics"):
        holdout_metrics = incremental_holdout["directional_metrics"]
        holdout_forced = incremental_holdout["forced_action_metrics"]
        incremental_holdout_lines = [
            "## Incremental holdout after the primary-data cutoff",
            "",
            f"- Decision boundary: **{incremental_holdout['boundary_timestamp']}**",
            f"- New bars strictly after the boundary: **{incremental_holdout['new_bars']:,}**",
            f"- Identical overlapping rows verified: **{incremental_holdout['overlap_rows_verified']:,}**",
            f"- Directional signals: **{holdout_metrics['signals']:,}**",
            f"- Directional accuracy: **{pct(holdout_metrics['accuracy'])}**",
            f"- Coverage: **{holdout_metrics['coverage']:.2%}**",
            f"- Forced-action accuracy including dojis: **{pct(holdout_forced['forced_accuracy'])}**",
            f"- Adequate for a decision (at least 2,000 directional signals): **{incremental_holdout['sample_adequate_for_decision']}**",
            "",
            "Only rows after the primary cutoff are scored. This is a chronological incremental replay, not part of the primary historical score.",
            "",
        ]
    else:
        incremental_holdout_lines = [
            "## Incremental holdout after the primary-data cutoff",
            "",
            f"- Not available: {incremental_holdout.get('reason', 'no usable incremental data')}",
            "",
        ]

    lines = [
        "# Single-Engine UP/DOWN Benchmark",
        "",
        f"- Generated UTC: {created_at}",
        f"- Commit: {result['git_commit'] or 'local'}",
        f"- Data: {result['data_start']} through {result['data_end']}",
        f"- Data freshness: **{'STALE' if data_freshness['is_stale'] else 'fresh'}** — {data_freshness['age_days']} calendar days old (stale after {data_freshness['stale_after_days']} days).",
        f"- Source snapshot: `{data_source['source_snapshot_sha'] or 'not recorded'}`; primary CSV SHA-256: `{data_source['primary_sha256'] or 'not recorded'}`.",
        f"- Incremental evaluation file present: **{data_source['additional_eval_present']}**; file: `{data_source['additional_eval_filename'] or 'not configured'}`; SHA-256: `{data_source['additional_eval_sha256'] or 'not available'}`.",
        f"- Primary bars: {len(bars):,}",
        f"- OHLCV integrity: **passed** ({data_quality['n']:,} rows checked)",
        "- Active engines: **1**",
        f"- Engine: **{ENGINE_ID}**",
        f"- Rule: {ENGINE_RULE}",
        "- Prediction target: next contiguous 5-minute candle open-to-close UP/DOWN.",
        "- Signal timing: after the current candle closes.",
        "- Fixed four-vote additive overlay; no runtime candidate sweep, automatic polarity flip, or per-quarter model selection.",
        "- Lower directional accuracy is the research objective; the active engine emits one UP/DOWN forecast for every eligible directional outcome.",
        "",
        "## 2024 onward historical replay",
        "",
        f"- Accuracy: **{pct(test_overall['accuracy'])}**",
        f"- Correct/wrong: **{test_overall['correct']} / {test_overall['wrong']}**",
        f"- Signals: **{test_overall['signals']:,}**",
        f"- Eligible outcomes: **{test_overall['eligible_outcomes']:,}**",
        f"- Coverage: **{test_overall['coverage']:.2%}**",
        "",
        "This is a historical replay of the now-fixed engine. The engine was chosen after prior inspection of these years, so this is not an untouched final holdout.",
        "",
        *incremental_holdout_lines,
        "## Secondary forced-action score — dojis count as misses",
        "",
        "This score asks how often a forced UP/DOWN action matches when every contiguous next candle is included. Dojis and abstentions count as misses. It must not be compared as if it were the canonical doji-excluding directional accuracy.",
        "",
        *forced_table(
            [{"period": "Full history", **forced_overall},
             {"period": "2024 onward", **forced_test_overall}]
            + forced_annual_rows + forced_quarterly_rows
        ),
        "",
        "## Directional balance and constant baselines — 2024 onward and annual",
        "",
        *balance_table([{"period": "2024 onward", **test_overall}] + annual_rows),
        "",
        "The always-UP/DOWN baselines predict one direction on every eligible outcome. Balanced accuracy averages class-conditional recall among emitted signals; coverage remains reported separately.",
        "",
        "## Annual results — all available years",
        "",
        *table(annual_rows),
        "",
        "## Quarterly directional balance",
        "",
        *balance_table(quarterly_rows),
        "",
        "## Quarterly results — all available quarters",
        "",
        *table(quarterly_rows),
        "",
        "## Interpretation and safeguards",
        "",
        "- 2023 is included for completeness, but was previously part of the research/training history.",
        "- 2024–2026 results are retrospective diagnostics after engine discovery, not fresh independent validation.",
        "- 2026 annual and Q4 figures are partial through the data end date.",
        "- Volume is the source OHLCV volume on signal bars; it is not executed trade volume.",
        "- The next benchmark should be run on newly collected, untouched data. Do not change the engine after seeing that holdout.",
    ]
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run_validation(), indent=2))
