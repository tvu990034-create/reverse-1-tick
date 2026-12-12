from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import csv
import hashlib
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from .engine import TickDirectionalEngine
from .events import TradeEvent, next_same_contract_indices
from .features import build_causal_features
from .metrics import block_bootstrap_ratio_ci, score_predictions, wilson_interval

LOCAL_TZ = ZoneInfo("Asia/Ho_Chi_Minh")


def _month_key(timestamp_ns: int) -> str:
    return datetime.fromtimestamp(timestamp_ns / 1e9, tz=timezone.utc).astimezone(LOCAL_TZ).strftime("%Y-%m")


def _month_start_ns(month: str) -> int:
    local = datetime.strptime(month + "-01", "%Y-%m-%d").replace(tzinfo=LOCAL_TZ)
    return int(local.astimezone(timezone.utc).timestamp() * 1e9)


def month_range(start: str = "2023-01", end: str = "2026-12") -> list[str]:
    start_year, start_month = map(int, start.split("-"))
    end_year, end_month = map(int, end.split("-"))
    if (start_year, start_month) > (end_year, end_month):
        raise ValueError("start month must not be after end month")
    result = []
    year, month = start_year, start_month
    while (year, month) <= (end_year, end_month):
        result.append(f"{year:04d}-{month:02d}")
        month += 1
        if month == 13:
            year, month = year + 1, 1
    return result


def mature_training_mask(timestamps_ns: np.ndarray, next_timestamps_ns: np.ndarray, cutoff_ns: int) -> np.ndarray:
    """Training labels are usable only when their next trade occurred before cutoff."""
    timestamps_ns = np.asarray(timestamps_ns, dtype=np.int64).reshape(-1)
    next_timestamps_ns = np.asarray(next_timestamps_ns, dtype=np.int64).reshape(-1)
    if len(timestamps_ns) != len(next_timestamps_ns):
        raise ValueError("current and next-event timestamps must align")
    return (timestamps_ns < int(cutoff_ns)) & (next_timestamps_ns >= 0) & (next_timestamps_ns < int(cutoff_ns))


def _event_identity(event: TradeEvent, index: int) -> str:
    if event.event_id:
        return event.event_id
    return f"{event.source_file}#{event.source_row or index + 1}"


def _reason_for_uncovered(event: TradeEvent, next_index: int) -> str | None:
    if not event.contract_id:
        return "contract_identity_unknown"
    if next_index < 0:
        return "no_later_same_contract_trade_in_archive"
    return None


def run_benchmark(
    events: list[TradeEvent],
    output_dir: Path,
    *,
    start_month: str = "2023-01",
    end_month: str = "2026-12",
    min_training_rows: int = 100,
    random_seed: int = 20261212,
    source_timezone: str = "Asia/Ho_Chi_Minh",
) -> dict:
    """Replay month-by-month; model training labels must mature before each month."""
    if not events:
        raise ValueError("no canonical trade events were supplied")
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"output directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    features, feature_names = build_causal_features(events)
    next_indices = np.asarray(next_same_contract_indices(events), dtype=np.int64)
    timestamps = np.asarray([event.timestamp_ns for event in events], dtype=np.int64)
    prices = np.asarray([event.price for event in events], dtype=np.float64)
    target = np.zeros(len(events), dtype=np.int8)
    next_timestamps = np.full(len(events), -1, dtype=np.int64)
    for index, next_index in enumerate(next_indices):
        if next_index >= 0:
            target[index] = np.sign(prices[next_index] - prices[index]).astype(np.int8)
            next_timestamps[index] = timestamps[next_index]

    by_month: dict[str, list[int]] = {}
    for index, event in enumerate(events):
        by_month.setdefault(_month_key(event.timestamp_ns), []).append(index)

    monthly_rows: list[dict] = []
    ledger_path = output_dir / "prediction_ledger.csv"
    ledger_fields = [
        "month", "decision_index", "source_event_id", "source_file", "source_row",
        "prediction_timestamp_ns", "current_price", "symbol", "contract_id",
        "prediction", "model", "training_rows", "training_cutoff_ns",
        "outcome_event_id", "outcome_timestamp_ns", "next_price", "target",
        "correct", "score_status", "uncovered_reason",
    ]
    all_predictions: list[int] = []
    all_targets: list[int] = []
    all_correct: list[int] = []
    all_directional: list[int] = []
    total_uncovered_reasons: Counter[str] = Counter()
    total_next_available = 0

    with ledger_path.open("w", newline="", encoding="utf-8") as ledger_handle:
        writer = csv.DictWriter(ledger_handle, fieldnames=ledger_fields)
        writer.writeheader()
        for month in month_range(start_month, end_month):
            decision_indices = np.asarray(by_month.get(month, []), dtype=np.int64)
            eligible = int(len(decision_indices))
            cutoff_ns = _month_start_ns(month)
            train_mask = mature_training_mask(timestamps, next_timestamps, cutoff_ns)
            train_indices = np.flatnonzero(train_mask)
            engine = TickDirectionalEngine(min_training_rows=min_training_rows, random_seed=random_seed)
            predictions, diagnostics = engine.fit_predict(
                features[train_indices], target[train_indices], features[decision_indices],
                training_cutoff_ns=cutoff_ns,
            )
            if len(predictions) != eligible:
                raise AssertionError("engine failed to emit exactly one prediction per eligible event")

            scored_local: list[int] = []
            targets_local: list[int] = []
            next_available = 0
            reason_counts: Counter[str] = Counter()
            for local_pos, index in enumerate(decision_indices):
                next_index = int(next_indices[index])
                reason = _reason_for_uncovered(events[index], next_index)
                prediction = int(predictions[local_pos])
                if next_index >= 0:
                    next_available += 1
                    scored_local.append(prediction)
                    targets_local.append(int(target[index]))
                else:
                    reason_counts[reason or "unknown"] += 1
                target_value = int(target[index]) if next_index >= 0 else ""
                is_correct = int(prediction == target[index] and target[index] != 0) if next_index >= 0 else ""
                writer.writerow({
                    "month": month, "decision_index": int(index),
                    "source_event_id": _event_identity(events[index], int(index)),
                    "source_file": events[index].source_file, "source_row": events[index].source_row,
                    "prediction_timestamp_ns": int(timestamps[index]), "current_price": float(prices[index]),
                    "symbol": events[index].symbol, "contract_id": events[index].contract_id or "",
                    "prediction": prediction, "model": diagnostics.model,
                    "training_rows": diagnostics.training_rows, "training_cutoff_ns": diagnostics.training_cutoff_ns,
                    "outcome_event_id": _event_identity(events[next_index], next_index) if next_index >= 0 else "",
                    "outcome_timestamp_ns": int(timestamps[next_index]) if next_index >= 0 else "",
                    "next_price": float(prices[next_index]) if next_index >= 0 else "",
                    "target": target_value, "correct": is_correct,
                    "score_status": "scored" if next_index >= 0 else "uncovered",
                    "uncovered_reason": reason or "",
                })

            if targets_local:
                scored_prediction = np.asarray(scored_local, dtype=np.int8)
                scored_target = np.asarray(targets_local, dtype=np.int8)
                scores = score_predictions(scored_prediction, scored_target)
                all_predictions.extend(scored_prediction.tolist())
                all_targets.extend(scored_target.tolist())
                all_correct.extend(scores["correct_mask"].astype(np.int8).tolist())
                all_directional.extend(scores["directional_mask"].astype(np.int8).tolist())
            else:
                scores = {
                    "scored": 0, "correct": 0, "incorrect": 0, "flat": 0,
                    "conditional_da": None, "all_outcome_hit_rate": None, "flat_rate": None,
                    "conditional_da_wilson_95": None, "all_outcome_hit_rate_wilson_95": None,
                }
            predictions_count = eligible
            scored = int(scores["scored"])
            uncovered = eligible - scored
            prediction_coverage = predictions_count / eligible if eligible else None
            next_tick_availability = next_available / eligible if eligible else None
            matched_coverage = scored / eligible if eligible else None
            total_uncovered_reasons.update(reason_counts)
            total_next_available += next_available

            local_dates = [
                datetime.fromtimestamp(timestamps[i] / 1e9, tz=timezone.utc).astimezone(LOCAL_TZ).date()
                for i in decision_indices
            ]
            source_file_counts: Counter[str] = Counter(events[i].source_file for i in decision_indices)
            monthly_rows.append({
                "month": month, "eligible": eligible, "predictions": predictions_count, "scored": scored,
                "coverage": matched_coverage, "correct": scores["correct"], "incorrect": scores["incorrect"],
                "flat": scores["flat"], "conditional_da": scores["conditional_da"],
                "all_outcome_hit_rate": scores["all_outcome_hit_rate"],
                "conditional_da_wilson_95": scores["conditional_da_wilson_95"],
                "all_outcome_hit_rate_wilson_95": scores["all_outcome_hit_rate_wilson_95"],
                "prediction_coverage": prediction_coverage, "missing_predictions": eligible - predictions_count,
                "next_tick_available": next_available, "next_tick_availability": next_tick_availability,
                "matched_trade_coverage": matched_coverage, "final_scoring_coverage": matched_coverage,
                "uncovered": uncovered, "uncovered_reasons": dict(reason_counts),
                "model": diagnostics.model, "training_rows": diagnostics.training_rows,
                "training_classes": list(diagnostics.training_classes), "training_cutoff_ns": cutoff_ns,
                "available_first_date": min(local_dates).isoformat() if local_dates else None,
                "available_last_date": max(local_dates).isoformat() if local_dates else None,
                "observed_trade_ticks": eligible, "source_file_count": len(source_file_counts),
                "source_file_event_counts": dict(sorted(source_file_counts.items())),
                "month_status": "OBSERVATIONS_PRESENT_COMPLETENESS_NOT_PROVEN" if eligible else "NO_LOCAL_OBSERVATIONS_COMPLETENESS_UNKNOWN",
            })

    pooled = score_predictions(np.asarray(all_predictions, dtype=np.int8), np.asarray(all_targets, dtype=np.int8)) if all_targets else {
        "scored": 0, "correct": 0, "incorrect": 0, "flat": 0, "conditional_da": None,
        "all_outcome_hit_rate": None, "flat_rate": None,
        "conditional_da_wilson_95": None, "all_outcome_hit_rate_wilson_95": None,
    }
    bootstrap = block_bootstrap_ratio_ci(
        np.asarray(all_correct, dtype=np.int8), np.asarray(all_directional, dtype=np.int8),
        n_resamples=1000, block_length=500, seed=random_seed,
    ) if all_targets else None
    total_eligible = sum(row["eligible"] for row in monthly_rows)
    total_predictions = sum(row["predictions"] for row in monthly_rows)
    total_scored = int(pooled["scored"])
    overall = {
        "eligible_oos_decisions": total_eligible, "predictions_generated": total_predictions,
        "missing_predictions": total_eligible - total_predictions,
        "prediction_coverage": total_predictions / total_eligible if total_eligible else None,
        "actual_next_tick_available": total_next_available,
        "actual_next_tick_availability_rate": total_next_available / total_eligible if total_eligible else None,
        "scored_decisions": total_scored,
        "final_scoring_coverage": total_scored / total_eligible if total_eligible else None,
        "correct": pooled["correct"], "incorrect_directional": pooled["incorrect"],
        "flat_outcomes": pooled["flat"], "conditional_da": pooled["conditional_da"],
        "conditional_da_wilson_95": pooled["conditional_da_wilson_95"],
        "conditional_da_block_bootstrap_95": bootstrap,
        "all_outcome_hit_rate": pooled["all_outcome_hit_rate"],
        "all_outcome_hit_rate_wilson_95": pooled["all_outcome_hit_rate_wilson_95"],
        "flat_rate": pooled["flat_rate"], "uncovered_decisions": total_eligible - total_scored,
        "uncovered_reasons": dict(total_uncovered_reasons),
    }
    ledger_sha = hashlib.sha256(ledger_path.read_bytes()).hexdigest()
    report = {
        "benchmark": "VN30F1M next eligible same-contract matched trade tick direction",
        "coverage_universe": "observed eligible trade events in the acquired source archive",
        "source_completeness_verified": False,
        "coverage_interpretation": "Archive-observation coverage only; do not claim full exchange-universe coverage until source completeness is independently verified.",
        "target": "sign(next_trade_price - current_trade_price)",
        "prediction_protocol": "predict after current event; outcome is the next later matched trade in the same exact contract",
        "timezone": source_timezone, "feature_names": list(feature_names), "overall": overall,
        "monthly": monthly_rows, "prediction_ledger": {"path": ledger_path.name, "sha256": ledger_sha},
        "limitations": [
            "This run is a historical replay, not a previously frozen live prediction stream.",
            "Unknown/continuous contract aliases cannot be canonical matched across a roll.",
            "Raw source identity, sequence, timezone and contract semantics govern canonical eligibility.",
        ],
    }
    (output_dir / "overall.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (output_dir / "overall_summary.json").write_text(json.dumps(overall, indent=2, ensure_ascii=False), encoding="utf-8")
    (output_dir / "monthly.json").write_text(json.dumps(monthly_rows, indent=2, ensure_ascii=False), encoding="utf-8")

    columns = [
        "month", "eligible", "predictions", "scored", "coverage", "correct", "incorrect", "flat",
        "conditional_da", "all_outcome_hit_rate", "conditional_da_wilson_95",
        "all_outcome_hit_rate_wilson_95", "prediction_coverage", "missing_predictions",
        "next_tick_available", "next_tick_availability", "matched_trade_coverage", "final_scoring_coverage",
        "uncovered", "uncovered_reasons", "model", "training_rows", "available_first_date", "available_last_date",
        "observed_trade_ticks", "source_file_count", "source_file_event_counts", "month_status",
    ]
    with (output_dir / "monthly.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in monthly_rows:
            writer.writerow({
                key: json.dumps(row[key], ensure_ascii=False) if isinstance(row.get(key), (dict, list)) else row.get(key)
                for key in columns
            })

    years: dict[str, dict] = {}
    for year in sorted({row["month"][:4] for row in monthly_rows}):
        group = [row for row in monthly_rows if row["month"].startswith(year)]
        directional = sum(row["correct"] + row["incorrect"] for row in group)
        scored_year = sum(row["scored"] for row in group)
        correct_year = sum(row["correct"] for row in group)
        eligible_year = sum(row["eligible"] for row in group)
        years[year] = {
            "eligible": eligible_year, "predictions": sum(row["predictions"] for row in group),
            "scored": scored_year, "correct": correct_year,
            "incorrect": sum(row["incorrect"] for row in group), "flat": sum(row["flat"] for row in group),
            "conditional_da_wilson_95": list(wilson_interval(correct_year, directional)) if directional else None,
            "all_outcome_hit_rate_wilson_95": list(wilson_interval(correct_year, scored_year)) if scored_year else None,
            "conditional_da": correct_year / directional if directional else None,
            "all_outcome_hit_rate": correct_year / scored_year if scored_year else None,
            "coverage": scored_year / eligible_year if eligible_year else None,
        }
    (output_dir / "yearly.json").write_text(json.dumps(years, indent=2), encoding="utf-8")
    with (output_dir / "yearly.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["year", *next(iter(years.values())).keys()])
        writer.writeheader()
        for year, row in years.items():
            writer.writerow({"year": year, **row})

    lines = [
        "# Monthly one-tick-ahead Conditional DA", "",
        "All percentages are pooled from raw counts. N/A means no matched observations.", "",
        "| Month | Eligible | Predictions | Scored | Coverage | Correct | Incorrect | Flat | Conditional DA | All-outcome hit rate | 95% Wilson CI |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    def pct(value): return "N/A" if value is None else f"{value:.2%}"
    for row in monthly_rows:
        ci = row["conditional_da_wilson_95"]
        ci_text = "N/A" if ci is None else f"[{ci[0]:.2%}, {ci[1]:.2%}]"
        lines.append(
            f"| {row['month']} | {row['eligible']} | {row['predictions']} | {row['scored']} | {pct(row['coverage'])} | "
            f"{row['correct']} | {row['incorrect']} | {row['flat']} | {pct(row['conditional_da'])} | "
            f"{pct(row['all_outcome_hit_rate'])} | {ci_text} |"
        )
    lines.extend(["", "## Monthly source coverage detail", "",
        "Date ranges below describe locally observed events only; source completeness is not inferred from these bounds.", "",
        "| Month | Observed trade ticks | First local date | Last local date | Source files | Uncovered decisions | Missing reasons | Status |",
        "|---|---:|---|---|---:|---:|---|---|"])
    for row in monthly_rows:
        reasons = json.dumps(row["uncovered_reasons"], ensure_ascii=False) if row["uncovered_reasons"] else "—"
        lines.append(
            f"| {row['month']} | {row['observed_trade_ticks']} | {row['available_first_date'] or 'N/A'} | "
            f"{row['available_last_date'] or 'N/A'} | {row['source_file_count']} | {row['uncovered']} | "
            f"{reasons} | {row['month_status']} |"
        )
    (output_dir / "monthly.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report
