#!/usr/bin/env python3
"""Memory-bounded, causal VN30F1M next-trade-tick OOS benchmark.

The model is refit at each calendar-month boundary. Training rows are a
predeclared 1-in-100 source-row sample, and a training label is admitted only
when its next same-contract trade timestamp is strictly before the next
month's cutoff. Every observed row still receives a prediction.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reverse_tick.engine import TickDirectionalEngine
from reverse_tick.features import FEATURE_NAMES, WINDOWS

FILE_PATTERN = re.compile(r"^(VN30F\d{4})_(\d{8})\.csv\.gz$")
START_MONTH = "2023-01"
END_MONTH = "2026-12"
TRAIN_SAMPLE_EVERY = 100
MIN_TRAINING_ROWS = 100


def _json_default(value: Any) -> Any:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"object of type {type(value).__name__} is not JSON serializable")


def month_range(start: str, end: str) -> list[str]:
    sy, sm = map(int, start.split("-"))
    ey, em = map(int, end.split("-"))
    if (sy, sm) > (ey, em):
        raise ValueError("start month must not be after end month")
    out: list[str] = []
    y, m = sy, sm
    while (y, m) <= (ey, em):
        out.append(f"{y:04d}-{m:02d}")
        m += 1
        if m == 13:
            y, m = y + 1, 1
    return out


def month_cutoff_ns(month: str) -> int:
    # The source timestamps are naive. Keep comparisons in the original local
    # timestamp scale rather than pretending the source timezone is verified.
    return int(pd.Timestamp(month + "-01 00:00:00").value)


def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> list[float] | None:
    if total <= 0:
        return None
    p = successes / total
    den = 1 + z * z / total
    center = (p + z * z / (2 * total)) / den
    half = z * np.sqrt((p * (1 - p) + z * z / (4 * total)) / total) / den
    return [float(max(0.0, center - half)), float(min(1.0, center + half))]


def block_bootstrap_ci(
    daily: list[dict[str, int]], *, n_resamples: int = 1000,
    block_days: int = 5, seed: int = 20261213,
) -> list[float] | None:
    """Circular moving-block bootstrap over observed trading-date clusters."""
    if len(daily) < max(10, block_days * 2):
        return None
    correct = np.asarray([x["correct"] for x in daily], dtype=np.int64)
    directional = np.asarray([x["directional"] for x in daily], dtype=np.int64)
    n = len(daily)
    rng = np.random.default_rng(seed)
    rates: list[float] = []
    offsets = np.arange(block_days)
    blocks_needed = int(np.ceil(n / block_days))
    for _ in range(n_resamples):
        starts = rng.integers(0, n, size=blocks_needed)
        idx = ((starts[:, None] + offsets[None, :]) % n).reshape(-1)[:n]
        den = int(directional[idx].sum())
        if den:
            rates.append(float(correct[idx].sum() / den))
    if not rates:
        return None
    return [float(np.quantile(rates, 0.025)), float(np.quantile(rates, 0.975))]


def aggregate_period_metrics(
    monthly_rows: list[dict[str, Any]],
    daily_rows: list[dict[str, int]],
    start_month: str,
    end_month: str,
) -> dict[str, Any]:
    """Pool metrics from source counts for a predeclared contiguous month range."""
    selected = [
        row for row in monthly_rows
        if start_month <= row["month"] <= end_month and int(row.get("eligible", 0) or 0) > 0
    ]
    counts: Counter[str] = Counter()
    baseline_counts: Counter[str] = Counter()
    for row in selected:
        for key in ("eligible", "predictions", "scored", "correct", "incorrect", "flat", "directional", "uncovered"):
            counts[key] += int(row.get(key, 0) or 0)
        baseline = row.get("baseline_3class", {})
        for key in ("eligible", "predictions", "scored", "correct", "incorrect", "flat", "directional", "uncovered"):
            baseline_counts[key] += int(baseline.get(key, 0) or 0)
    metrics = _metrics(dict(counts))
    baseline_metrics = _metrics(dict(baseline_counts))
    selected_days = [row for row in daily_rows if start_month <= str(row["date"])[:7] <= end_month]
    metrics.update({
        "month_start": start_month,
        "month_end": end_month,
        "observed_trading_dates": len(selected_days),
        "directional_outcomes": counts["correct"] + counts["incorrect"],
        "five_session_moving_block_bootstrap_95": block_bootstrap_ci(selected_days),
        "baseline_3class": {
            "correct": baseline_metrics["correct"],
            "incorrect_directional": baseline_metrics["incorrect"],
            "flat_outcomes": baseline_metrics["flat"],
            "conditional_da": baseline_metrics["conditional_da"],
            "all_outcome_hit_rate": baseline_metrics["all_outcome_hit_rate"],
        },
    })
    return metrics


def _prefix_sum(values: np.ndarray) -> np.ndarray:
    return np.concatenate((np.zeros(1, dtype=np.float64), np.cumsum(values, dtype=np.float64)))


def build_chunk_features(
    frame: pd.DataFrame,
    history_prices: np.ndarray,
    history_volumes: np.ndarray,
    history_times_ns: np.ndarray,
    prior_count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized equivalent of build_causal_features for one daily file.

    Uses the last 101 observed trades of this exact contract and the current
    file only. No next-event values are read here.
    """
    prices_current = frame["Price"].to_numpy(dtype=np.float64, copy=False)
    volumes_current = frame["Volume"].to_numpy(dtype=np.float64, copy=False)
    times_current = pd.to_datetime(frame["DateTime"], errors="raise").to_numpy(dtype="datetime64[ns]").astype(np.int64)
    n = len(frame)
    hp = np.asarray(history_prices, dtype=np.float64)
    hv = np.asarray(history_volumes, dtype=np.float64)
    ht = np.asarray(history_times_ns, dtype=np.int64)
    history_len = len(hp)
    if len(hv) != history_len or len(ht) != history_len:
        raise ValueError("history arrays must have equal length")

    prices = np.concatenate((hp, prices_current))
    volumes = np.concatenate((hv, volumes_current))
    times = np.concatenate((ht, times_current))
    idx = history_len + np.arange(n, dtype=np.int64)
    x = np.zeros((n, len(FEATURE_NAMES)), dtype=np.float32)
    col = {name: i for i, name in enumerate(FEATURE_NAMES)}

    def put(name: str, values: np.ndarray) -> None:
        values = np.asarray(values, dtype=np.float64)
        values = np.where(np.isfinite(values), values, 0.0)
        x[:, col[name]] = values.astype(np.float32, copy=False)

    put("log_volume", np.log1p(volumes_current))
    elapsed = np.zeros(n, dtype=np.float64)
    has_previous = idx > 0
    elapsed[has_previous] = np.maximum(
        0.0, (times[idx[has_previous]] - times[idx[has_previous] - 1]) / 1e9
    )
    put("log_intertrade_seconds", np.log1p(elapsed))
    put("history_count_log", np.log1p(np.minimum(101, prior_count + np.arange(n, dtype=np.int64))))
    # The public MarketOrderType values (B/M/-) are not documented aggressor
    # sides, so these fields deliberately remain zero.

    log_prices = np.log(prices)
    changes = np.diff(log_prices)
    signs = np.sign(changes)
    abs_changes = np.abs(changes)
    prefix_sign = _prefix_sum(signs)
    prefix_nonzero = _prefix_sum((signs != 0).astype(np.float64))
    prefix_sq = _prefix_sum(changes * changes)
    prefix_abs = _prefix_sum(abs_changes)
    ends = idx

    for window in WINDOWS:
        starts = np.maximum(0, ends - window)
        first_price_index = np.maximum(0, ends - window)
        put(f"return_{window}_ticks", prices[ends] / prices[first_price_index] - 1.0)
        sum_sign = prefix_sign[ends] - prefix_sign[starts]
        count_nonzero = prefix_nonzero[ends] - prefix_nonzero[starts]
        put(f"tick_imbalance_{window}_ticks", sum_sign / np.maximum(1.0, count_nonzero))
        sum_sq = prefix_sq[ends] - prefix_sq[starts]
        put(f"realized_volatility_{window}_ticks", np.sqrt(np.maximum(0.0, sum_sq)))
        sum_abs = prefix_abs[ends] - prefix_abs[starts]
        put(f"mean_abs_return_{window}_ticks", sum_abs / np.maximum(1.0, ends - starts))

    # Share of the most recent <=10 prices equal to the current price.
    equal_count = np.zeros(n, dtype=np.float64)
    available = np.minimum(10, idx + 1).astype(np.float64)
    for offset in range(10):
        mask = idx >= offset
        if np.any(mask):
            equal_count[mask] += (prices[idx[mask]] == prices[idx[mask] - offset])
    put("same_price_share_10_ticks", equal_count / np.maximum(1.0, available))

    # Consecutive equal-price run, bounded by the same 101-event history as the
    # reference feature builder.
    new_run = np.ones(len(prices), dtype=bool)
    if len(prices) > 1:
        new_run[1:] = prices[1:] != prices[:-1]
    positions = np.arange(len(prices), dtype=np.int64)
    run_start = np.maximum.accumulate(np.where(new_run, positions, 0))
    run_length = positions - run_start + 1
    # Reference builder retains only the previous 101 events, so the maximum
    # observable same-price run including the current event is 102.
    put("price_run_length_log", np.log1p(np.minimum(102, run_length[idx])))

    # Previous-volume statistics exclude the current event, matching the
    # original feature implementation.
    vol_prefix = _prefix_sum(volumes)
    vol_sq_prefix = _prefix_sum(volumes * volumes)
    for window, prefix_name in ((5, "volume_mean_5_ticks_log"), (20, "volume_std_20_ticks_log")):
        start = np.maximum(0, idx - window)
        count = idx - start
        sum_v = vol_prefix[idx] - vol_prefix[start]
        mean_v = sum_v / np.maximum(1, count)
        if window == 5:
            out = np.where(count > 0, np.log1p(mean_v), 0.0)
        else:
            sum_v2 = vol_sq_prefix[idx] - vol_sq_prefix[start]
            variance = np.maximum(0.0, sum_v2 / np.maximum(1, count) - mean_v * mean_v)
            out = np.where(count > 0, np.log1p(np.sqrt(variance)), 0.0)
        put(prefix_name, out)

    if not np.isfinite(x).all():
        raise ValueError("feature matrix contains non-finite values")
    return x, prices_current, volumes_current, times_current


def _read_first_trade(path: Path) -> tuple[str, float, int]:
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        row = next(reader, None)
    if row is None:
        raise ValueError(f"empty next-trade file: {path.name}")
    timestamp_text = str(row["DateTime"])
    timestamp_ns = int(pd.Timestamp(timestamp_text).value)
    price = float(row["Price"])
    return timestamp_text, price, timestamp_ns


def _month_from_filename(path: Path) -> tuple[str, str, str]:
    match = FILE_PATTERN.fullmatch(path.name)
    if not match:
        raise ValueError(f"unexpected daily archive filename: {path.name}")
    contract, ymd = match.groups()
    return contract, ymd[:4] + "-" + ymd[4:6], ymd


def _score_counts(pred: np.ndarray, target: np.ndarray, valid: np.ndarray) -> dict[str, int]:
    directional = valid & (target != 0)
    correct_mask = directional & (pred == target)
    incorrect_mask = directional & ~correct_mask
    flat_mask = valid & (target == 0)
    return {
        "predictions": int(len(pred)),
        "scored": int(valid.sum()),
        "correct": int(correct_mask.sum()),
        "incorrect": int(incorrect_mask.sum()),
        "flat": int(flat_mask.sum()),
        "directional": int(directional.sum()),
    }


def _metrics(counts: dict[str, int]) -> dict[str, Any]:
    correct = counts.get("correct", 0)
    incorrect = counts.get("incorrect", 0)
    flat = counts.get("flat", 0)
    scored = counts.get("scored", 0)
    directional = correct + incorrect
    return {
        "eligible": counts.get("eligible", 0),
        "predictions": counts.get("predictions", 0),
        "scored": scored,
        "coverage": scored / counts["eligible"] if counts.get("eligible", 0) else None,
        "prediction_coverage": counts.get("predictions", 0) / counts["eligible"] if counts.get("eligible", 0) else None,
        "next_tick_available": scored,
        "next_tick_availability": scored / counts["eligible"] if counts.get("eligible", 0) else None,
        "matched_trade_coverage": scored / counts["eligible"] if counts.get("eligible", 0) else None,
        "final_scoring_coverage": scored / counts["eligible"] if counts.get("eligible", 0) else None,
        "uncovered": counts.get("eligible", 0) - scored,
        "correct": correct,
        "incorrect": incorrect,
        "flat": flat,
        "conditional_da": correct / directional if directional else None,
        "conditional_da_wilson_95": wilson_interval(correct, directional),
        "all_outcome_hit_rate": correct / scored if scored else None,
        "all_outcome_hit_rate_wilson_95": wilson_interval(correct, scored),
        "flat_rate": flat / scored if scored else None,
    }


def run_streaming_benchmark(
    raw_dir: Path,
    output_dir: Path,
    *,
    start_month: str = START_MONTH,
    end_month: str = END_MONTH,
    train_sample_every: int = TRAIN_SAMPLE_EVERY,
    min_training_rows: int = MIN_TRAINING_ROWS,
    source_timezone_assumption: str = "Asia/Ho_Chi_Minh (unverified source metadata)",
    resume: bool = False,
) -> dict[str, Any]:
    raw_dir, output_dir = Path(raw_dir), Path(output_dir)
    checkpoint_json = output_dir / "checkpoint.json"
    checkpoint_npz = output_dir / "checkpoint.npz"
    if output_dir.exists() and any(output_dir.iterdir()) and not resume:
        raise FileExistsError(f"output directory is not empty: {output_dir}; pass --resume to continue")
    if train_sample_every < 1:
        raise ValueError("train_sample_every must be positive")
    output_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(raw_dir.glob("VN30F????_????????.csv.gz"), key=lambda p: (_month_from_filename(p)[2], _month_from_filename(p)[0]))
    if not files:
        raise FileNotFoundError(f"no VN30F daily gzip files found in {raw_dir}")

    contract_files: dict[str, list[Path]] = {}
    month_files: dict[str, list[Path]] = {}
    for path in files:
        contract, month, _ = _month_from_filename(path)
        contract_files.setdefault(contract, []).append(path)
        month_files.setdefault(month, []).append(path)
    for rows in contract_files.values():
        rows.sort(key=lambda p: _month_from_filename(p)[2])
    for rows in month_files.values():
        rows.sort(key=lambda p: (_month_from_filename(p)[2], _month_from_filename(p)[0]))

    next_file: dict[str, Path | None] = {}
    for rows in contract_files.values():
        for i, path in enumerate(rows):
            next_file[path.name] = rows[i + 1] if i + 1 < len(rows) else None

    # Immutable source inventory and exact file checksums.
    source_files: list[dict[str, Any]] = []
    for path in files:
        contract, month, ymd = _month_from_filename(path)
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        source_files.append({"file": path.name, "contract_id": contract, "month": month,
                             "source_date": f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:]}",
                             "bytes": path.stat().st_size, "sha256": digest.hexdigest()})

    history: dict[str, dict[str, Any]] = {}
    train_x_parts: list[np.ndarray] = []
    train_y_parts: list[np.ndarray] = []
    monthly_rows: list[dict[str, Any]] = []
    yearly_acc: dict[str, Counter[str]] = {}
    daily_stats: dict[str, Counter[str]] = {}
    ledger_manifest: list[dict[str, Any]] = []
    source_sha_by_file = {item["file"]: item["sha256"] for item in source_files}
    predictions_root = output_dir / "predictions"
    audit_counts: Counter[str] = Counter()
    months = month_range(start_month, end_month)
    first_month_to_process = start_month

    if resume and checkpoint_json.exists() and checkpoint_npz.exists():
        meta = json.loads(checkpoint_json.read_text(encoding="utf-8"))
        if meta.get("start_month") != start_month or meta.get("end_month") != end_month:
            raise ValueError("resume range differs from saved checkpoint range")
        first_month_to_process = meta.get("next_month", "")
        monthly_rows = meta.get("monthly_rows", [])
        for saved_row in monthly_rows:
            if saved_row.get("source_file_count", 0):
                saved_year = saved_row["month"][:4]
                counter = yearly_acc.setdefault(saved_year, Counter())
                for key in ("eligible", "predictions", "scored", "correct", "incorrect", "flat", "directional", "uncovered"):
                    counter[key] += int(saved_row.get(key, 0) or 0)
        daily_stats = {day: Counter(values) for day, values in meta.get("daily_stats", {}).items()}
        ledger_manifest = meta.get("ledger_manifest", [])
        audit_counts = Counter(meta.get("audit_counts", {}))
        saved = np.load(checkpoint_npz, allow_pickle=False)
        train_x = saved["train_x"]
        train_y = saved["train_y"]
        if len(train_x):
            train_x_parts = [train_x]
            train_y_parts = [train_y]
        contracts = meta.get("history_contracts", [])
        for i, contract in enumerate(contracts):
            history[contract] = {
                "prices": saved[f"hp_{i}"], "volumes": saved[f"hv_{i}"],
                "times": saved[f"ht_{i}"], "count": int(meta["history_counts"][contract]),
            }
        print(f"Resuming benchmark at {first_month_to_process}; prior completed months={len(monthly_rows)}", flush=True)
    elif resume and any(output_dir.iterdir()):
        raise FileNotFoundError("--resume requested but no complete checkpoint exists; use a new output directory")

    def save_checkpoint(next_month: str) -> None:
        train_x = np.concatenate(train_x_parts, axis=0) if train_x_parts else np.empty((0, len(FEATURE_NAMES)), dtype=np.float32)
        train_y = np.concatenate(train_y_parts, axis=0) if train_y_parts else np.empty(0, dtype=np.int8)
        arrays: dict[str, np.ndarray] = {"train_x": train_x, "train_y": train_y}
        history_contracts = sorted(history)
        history_counts: dict[str, int] = {}
        for i, contract in enumerate(history_contracts):
            arrays[f"hp_{i}"] = history[contract]["prices"]
            arrays[f"hv_{i}"] = history[contract]["volumes"]
            arrays[f"ht_{i}"] = history[contract]["times"]
            history_counts[contract] = int(history[contract]["count"])
        tmp_npz = checkpoint_npz.with_suffix(".tmp.npz")
        with tmp_npz.open("wb") as checkpoint_handle:
            np.savez_compressed(checkpoint_handle, **arrays)
        os.replace(tmp_npz, checkpoint_npz)
        meta = {
            "start_month": start_month, "end_month": end_month, "next_month": next_month,
            "monthly_rows": monthly_rows,
            "daily_stats": {day: dict(values) for day, values in daily_stats.items()},
            "ledger_manifest": ledger_manifest, "audit_counts": dict(audit_counts),
            "history_contracts": history_contracts, "history_counts": history_counts,
        }
        tmp_json = checkpoint_json.with_suffix(".tmp.json")
        tmp_json.write_text(json.dumps(meta, ensure_ascii=False, default=_json_default), encoding="utf-8")
        os.replace(tmp_json, checkpoint_json)

    for month in months[months.index(first_month_to_process):] if first_month_to_process else []:
        current_files = month_files.get(month, [])
        cutoff_ns = month_cutoff_ns(month)
        if train_x_parts:
            train_x = np.concatenate(train_x_parts, axis=0)
            train_y = np.concatenate(train_y_parts, axis=0)
        else:
            train_x = np.empty((0, len(FEATURE_NAMES)), dtype=np.float32)
            train_y = np.empty(0, dtype=np.int8)
        engine = TickDirectionalEngine(min_training_rows=min_training_rows)
        month_counts: Counter[str] = Counter()  # primary: directional-only classifier
        baseline_counts: Counter[str] = Counter()
        first_timestamp: str | None = None
        last_timestamp: str | None = None
        first_date: str | None = None
        last_date: str | None = None
        seen_contracts: set[str] = set()
        uncovered_no_next_contract = 0
        if current_files:
            (predictions_root / month).mkdir(parents=True, exist_ok=True)
        model_name = "directional_only_logistic"
        baseline_model_name = "three_class_logistic"
        training_classes: list[int] = sorted(set(train_y.tolist()))
        model = None
        baseline_model = None
        directional_train_mask = train_y != 0
        directional_train_x = train_x[directional_train_mask]
        directional_train_y = train_y[directional_train_mask]
        fallback = engine._majority(directional_train_y) if len(directional_train_y) else 0
        baseline_fallback = engine._majority(train_y) if len(train_y) else 0
        if current_files:
            # The primary model optimizes the Conditional-DA task: it learns UP
            # versus DOWN from matured directional outcomes and does not let the
            # dominant FLAT class collapse every prediction to FLAT. Flat actual
            # outcomes remain in scoring and count against all-outcome hit rate.
            # The original three-class model is retained as a baseline.
            training_classes = [int(v) for v in np.unique(train_y)]
            from sklearn.linear_model import LogisticRegression
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler
            if len(directional_train_y) >= min_training_rows and len(np.unique(directional_train_y)) >= 2:
                model = make_pipeline(StandardScaler(), LogisticRegression(
                    C=0.25, max_iter=1000, solver="lbfgs", random_state=20261212,
                ))
                try:
                    model.fit(directional_train_x, directional_train_y)
                except (ValueError, FloatingPointError, RuntimeError):
                    model = None
                    model_name = "fit_error_directional_majority_fallback"
            elif len(directional_train_y) == 0:
                model_name, fallback = "cold_start_flat", 0
            else:
                model_name = "directional_training_majority_fallback"
            if len(train_y) >= min_training_rows and len(training_classes) >= 2:
                baseline_model = make_pipeline(StandardScaler(), LogisticRegression(
                    C=0.25, max_iter=1000, solver="lbfgs", random_state=20261212,
                ))
                try:
                    baseline_model.fit(train_x, train_y)
                except (ValueError, FloatingPointError, RuntimeError):
                    baseline_model = None
                    baseline_model_name = "fit_error_three_class_majority_fallback"
            elif len(train_y) == 0:
                baseline_model_name, baseline_fallback = "cold_start_flat", 0
            else:
                baseline_model_name = "three_class_training_majority_fallback"

        for path in current_files:
            contract, _, ymd = _month_from_filename(path)
            date_text = f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:]}"
            seen_contracts.add(contract)
            frame = pd.read_csv(path, compression="gzip", dtype={"DateTime": "string"})
            if not {"DateTime", "Price", "Volume"}.issubset(frame.columns):
                raise ValueError(f"{path.name}: missing required fields")
            if frame.empty:
                raise ValueError(f"{path.name}: empty trade file")
            frame["Price"] = pd.to_numeric(frame["Price"], errors="raise")
            frame["Volume"] = pd.to_numeric(frame["Volume"], errors="raise")
            if (frame["Price"] <= 0).any() or not np.isfinite(frame["Price"].to_numpy(dtype=float)).all():
                raise ValueError(f"{path.name}: invalid non-positive/non-finite trade price")
            if (frame["Volume"] < 0).any() or not np.isfinite(frame["Volume"].to_numpy(dtype=float)).all():
                raise ValueError(f"{path.name}: invalid negative/non-finite trade volume")
            ts = pd.to_datetime(frame["DateTime"], errors="raise")
            frame["_source_row"] = np.arange(2, len(frame) + 2, dtype=np.int64)
            original_ts = pd.to_datetime(frame["DateTime"], errors="raise").to_numpy(dtype="datetime64[ns]").astype(np.int64)
            if np.any(np.diff(original_ts) < 0):
                audit_counts["out_of_order_source_files"] += 1
                audit_counts["out_of_order_adjacent_pairs"] += int(np.count_nonzero(np.diff(original_ts) < 0))
                frame["_sort_ts"] = ts
                frame = frame.sort_values("_sort_ts", kind="mergesort").drop(columns="_sort_ts")
            audit_counts["same_timestamp_adjacent_pairs"] += int(np.count_nonzero(np.diff(original_ts) == 0))
            audit_counts["duplicate_full_rows_without_event_id"] += int(frame.duplicated(subset=["DateTime", "Price", "Volume", "MarketOrderType"], keep="first").sum()) if "MarketOrderType" in frame.columns else 0
            audit_counts["invalid_prices"] += int(((frame["Price"] <= 0) | ~np.isfinite(frame["Price"].to_numpy(dtype=float))).sum())
            audit_counts["invalid_volumes"] += int(((frame["Volume"] < 0) | ~np.isfinite(frame["Volume"].to_numpy(dtype=float))).sum())
            audit_counts["rows"] += len(frame)
            audit_counts["files"] += 1
            timestamp_texts = frame["DateTime"].astype(str).to_numpy()
            if timestamp_texts[0][:10] != date_text:
                raise ValueError(f"{path.name}: source timestamp date differs from filename date")
            timestamp_texts_last = timestamp_texts[-1]
            if first_timestamp is None or timestamp_texts[0] < first_timestamp:
                first_timestamp = timestamp_texts[0]
            if last_timestamp is None or timestamp_texts_last > last_timestamp:
                last_timestamp = timestamp_texts_last
            if first_date is None or date_text < first_date:
                first_date = date_text
            if last_date is None or date_text > last_date:
                last_date = date_text

            state = history.setdefault(contract, {
                "prices": np.empty(0, dtype=np.float64),
                "volumes": np.empty(0, dtype=np.float64),
                "times": np.empty(0, dtype=np.int64),
                "count": 0,
            })
            x, prices, volumes, times = build_chunk_features(
                frame, state["prices"], state["volumes"], state["times"], int(state["count"]),
            )
            state["prices"] = np.concatenate((state["prices"], prices))[-101:]
            state["volumes"] = np.concatenate((state["volumes"], volumes))[-101:]
            state["times"] = np.concatenate((state["times"], times))[-101:]
            state["count"] += len(frame)

            # Freeze both prediction variants before constructing or reading
            # any outcome labels for this file.
            if model is not None:
                prediction = model.predict(x).astype(np.int8, copy=False)
            else:
                prediction = np.full(len(frame), fallback, dtype=np.int8)
            if baseline_model is not None:
                baseline_prediction = baseline_model.predict(x).astype(np.int8, copy=False)
            else:
                baseline_prediction = np.full(len(frame), baseline_fallback, dtype=np.int8)

            next_path = next_file[path.name]
            if next_path is None:
                uncovered_no_next_contract += 1
            if len(frame) > 1:
                next_price = np.empty(len(frame), dtype=np.float64)
                next_price[:-1] = prices[1:]
                next_time_ns = np.empty(len(frame), dtype=np.int64)
                next_time_ns[:-1] = times[1:]
                next_ts_text = np.empty(len(frame), dtype=object)
                next_ts_text[:-1] = timestamp_texts[1:]
                if next_path is not None:
                    next_ts_text[-1], next_price[-1], next_time_ns[-1] = _read_first_trade(next_path)
                else:
                    next_ts_text[-1], next_price[-1], next_time_ns[-1] = "", np.nan, -1
            else:
                if next_path is not None:
                    first_text, first_price, first_time = _read_first_trade(next_path)
                else:
                    first_text, first_price, first_time = "", np.nan, -1
                next_price = np.asarray([first_price], dtype=np.float64)
                next_time_ns = np.asarray([first_time], dtype=np.int64)
                next_ts_text = np.asarray([first_text], dtype=object)
            valid = next_time_ns >= 0
            target = np.zeros(len(frame), dtype=np.int8)
            target[valid] = np.sign(next_price[valid] - prices[valid]).astype(np.int8)

            scores = _score_counts(prediction, target, valid)
            baseline_scores = _score_counts(baseline_prediction, target, valid)
            month_counts.update({k: int(v) for k, v in scores.items()})
            baseline_counts.update({k: int(v) for k, v in baseline_scores.items()})
            # Daily clusters aggregate all exact contracts on the same source date.
            day_counter = daily_stats.setdefault(date_text, Counter())
            day_counter.update({"correct": scores["correct"], "directional": scores["directional"],
                                "scored": scores["scored"], "eligible": len(frame), "flat": scores["flat"]})

            # A compact frozen prediction ledger: row j in this int8 array
            # maps to source CSV data row j+2. The source SHA binds the array
            # to the exact immutable input bytes; -1/0/+1 encode DOWN/FLAT/UP.
            source_stem = path.name.removesuffix(".csv.gz")
            prediction_path = predictions_root / month / f"{source_stem}.directional.pred.npy"
            baseline_path = predictions_root / month / f"{source_stem}.threeclass.pred.npy"
            np.save(prediction_path, prediction.astype(np.int8, copy=False), allow_pickle=False)
            np.save(baseline_path, baseline_prediction.astype(np.int8, copy=False), allow_pickle=False)
            outcome_path = predictions_root / month / f"{source_stem}.outcome.npy"
            # 127 is an explicit uncovered sentinel; -1/0/+1 are observed target labels.
            frozen_outcomes = np.where(valid, target, 127).astype(np.int8, copy=False)
            np.save(outcome_path, frozen_outcomes, allow_pickle=False)
            def file_sha256(source_path: Path) -> str:
                digest = hashlib.sha256()
                with source_path.open("rb") as hash_handle:
                    for hash_chunk in iter(lambda: hash_handle.read(1024 * 1024), b""):
                        digest.update(hash_chunk)
                return digest.hexdigest()
            ledger_manifest.append({
                "month": month, "source_file": path.name,
                "source_sha256": source_sha_by_file[path.name],
                "source_row_start": 2, "source_row_end": len(frame) + 1,
                "prediction_file": str(prediction_path.relative_to(output_dir)),
                "prediction_sha256": file_sha256(prediction_path),
                "baseline_prediction_file": str(baseline_path.relative_to(output_dir)),
                "baseline_prediction_sha256": file_sha256(baseline_path),
                "outcome_file": str(outcome_path.relative_to(output_dir)),
                "outcome_sha256": file_sha256(outcome_path),
                "prediction_count": int(len(prediction)),
                "scored_count": int(valid.sum()), "uncovered_count": int((~valid).sum()),
                "next_same_contract_file": next_path.name if next_path is not None else None,
                "encoding": {"-1": "DOWN", "0": "FLAT", "1": "UP", "127": "UNCOVERED"},
                "model": model_name,
                "baseline_model": baseline_model_name,
            })

            # Train sample is added only after OOS predictions are frozen. The
            # next trade timestamp must be strictly before next month's cutoff.
            next_month = month_range(month, month)[0]
            y, m = map(int, next_month.split("-"))
            m += 1
            if m == 13:
                y, m = y + 1, 1
            next_cutoff = month_cutoff_ns(f"{y:04d}-{m:02d}")
            source_rows = frame["_source_row"].to_numpy(dtype=np.int64)
            sample_mask = valid & (next_time_ns < next_cutoff) & (source_rows % train_sample_every == 0)
            if sample_mask.any():
                train_x_parts.append(x[sample_mask].copy())
                train_y_parts.append(target[sample_mask].copy())

        month_counts["eligible"] = int(month_counts["predictions"])
        baseline_counts["eligible"] = int(baseline_counts["predictions"])
        month_counts["training_rows"] = int(len(train_y))
        month_counts["training_classes_count"] = len(training_classes)
        month_summary = {
            "month": month,
            **_metrics(dict(month_counts)),
            "baseline_3class": _metrics(dict(baseline_counts)),
            "observed_trade_ticks": int(month_counts["eligible"]),
            "source_file_count": len(current_files),
            "contracts_observed": len(seen_contracts),
            "available_first_date": first_date,
            "available_last_date": last_date,
            "available_first_timestamp": first_timestamp,
            "available_last_timestamp": last_timestamp,
            "training_rows": len(train_y),
            "directional_training_rows": len(directional_train_y),
            "training_sample_every_n_source_rows": train_sample_every,
            "model": model_name if current_files else "N/A",
            "baseline_3class_model": baseline_model_name if current_files else "N/A",
            "training_classes": training_classes,
            "month_status": "PARTIAL_SOURCE_COVERAGE_NOT_VERIFIED" if current_files else "NO_ARCHIVE_FILES_SOURCE_COMPLETENESS_UNKNOWN",
            "uncovered_reasons": {"no_later_same_contract_trade_in_archive": uncovered_no_next_contract} if current_files else {},
        }
        monthly_rows.append(month_summary)
        year = month[:4]
        if current_files:
            year_counter = yearly_acc.setdefault(year, Counter())
            for key in ("eligible", "predictions", "scored", "correct", "incorrect", "flat", "directional", "uncovered"):
                year_counter[key] += int(month_summary.get(key, 0) or 0)
        next_index = months.index(month) + 1
        next_month = months[next_index] if next_index < len(months) else ""
        save_checkpoint(next_month)
        print(f"Completed {month}: eligible={month_summary['eligible']:,}, scored={month_summary['scored']:,}, training_rows={month_summary['training_rows']:,}", flush=True)

    # Ensure every 2023-01..2026-12 month exists even when no archive file exists.
    monthly_map = {row["month"]: row for row in monthly_rows}
    monthly_rows = []
    for month in month_range(start_month, end_month):
        row = monthly_map.get(month)
        if row is None:
            row = {"month": month, **_metrics({"eligible": 0, "predictions": 0, "scored": 0,
                                                "correct": 0, "incorrect": 0, "flat": 0}),
                   "observed_trade_ticks": 0, "source_file_count": 0, "contracts_observed": 0,
                   "available_first_date": None, "available_last_date": None,
                   "available_first_timestamp": None, "available_last_timestamp": None,
                   "training_rows": 0, "directional_training_rows": 0,
                   "training_sample_every_n_source_rows": train_sample_every,
                   "model": "N/A", "baseline_3class_model": "N/A",
                   "baseline_3class": _metrics({"eligible": 0, "predictions": 0, "scored": 0, "correct": 0, "incorrect": 0, "flat": 0}),
                   "training_classes": [],
                   "month_status": "NO_ARCHIVE_FILES_SOURCE_COMPLETENESS_UNKNOWN", "uncovered_reasons": {}}
        monthly_rows.append(row)

    overall_counts: Counter[str] = Counter()
    for row in monthly_rows:
        for key in ("eligible", "predictions", "scored", "correct", "incorrect", "flat", "directional", "uncovered"):
            overall_counts[key] += int(row.get(key, 0) or 0)
    overall = _metrics(dict(overall_counts))
    overall["eligible_oos_decisions"] = overall_counts["eligible"]
    overall["predictions_generated"] = overall_counts["predictions"]
    overall["actual_next_tick_available"] = overall_counts["scored"]
    overall["scored_decisions"] = overall_counts["scored"]
    overall["correct_predictions"] = overall_counts["correct"]
    overall["incorrect_directional_predictions"] = overall_counts["incorrect"]
    overall["flat_outcomes"] = overall_counts["flat"]
    overall["uncovered_decisions"] = overall_counts["uncovered"]
    daily_list = [{"date": date, **dict(values)} for date, values in sorted(daily_stats.items())]
    overall["conditional_da_block_bootstrap_95"] = block_bootstrap_ci(daily_list)
    evaluation_periods = {
        "development_selection_2025-09_to_2026-02": aggregate_period_metrics(
            monthly_rows, daily_list, "2025-09", "2026-02"
        ),
        "temporal_holdout_2026-03_to_2026-12": aggregate_period_metrics(
            monthly_rows, daily_list, "2026-03", "2026-12"
        ),
    }
    baseline_overall_counts: Counter[str] = Counter()
    for row in monthly_rows:
        baseline = row.get("baseline_3class", {})
        for key in ("eligible", "predictions", "scored", "correct", "incorrect", "flat", "uncovered"):
            baseline_overall_counts[key] += int(baseline.get(key, 0) or 0)
    overall["baseline_3class"] = _metrics(dict(baseline_overall_counts))
    overall["observed_trading_dates"] = len(daily_list)
    overall["source_completeness_verified"] = False
    overall["coverage_universe"] = "observed eligible matched-trade records in the pinned public archive only"
    overall["training_sample_every_n_source_rows"] = train_sample_every
    overall["final_training_sample_rows"] = sum(len(x) for x in train_y_parts)

    yearly: dict[str, Any] = {}
    for year, counts in sorted(yearly_acc.items()):
        yearly[year] = _metrics({**dict(counts), "eligible": counts["eligible"], "predictions": counts["predictions"]})
    for year in sorted({month[:4] for month in month_range(start_month, end_month)}):
        if year not in yearly:
            yearly[year] = _metrics({"eligible": 0, "predictions": 0, "scored": 0, "correct": 0,
                                     "incorrect": 0, "flat": 0, "directional": 0, "uncovered": 0})

    report = {
        "benchmark": "VN30F1M one actual next same-contract trade tick direction",
        "target": "sign(next_same_contract_trade_price - current_trade_price)",
        "prediction_protocol": "one prediction emitted for every observed event using only current and prior ticks; next trade is scored separately",
        "primary_model": "directional-only logistic regression trained on matured UP/DOWN outcomes; actual FLAT outcomes remain in scoring",
        "baseline_model": "original three-class logistic regression trained on UP/DOWN/FLAT outcomes",
        "source": "smtrading/VN30F1M_CSV",
        "source_revision": "5a2e583e8cfc7c8601e90678f56cc0a39fc52d46",
        "source_timezone_assumption": source_timezone_assumption,
        "source_timezone_verified": False,
        "source_completeness_verified": False,
        "coverage_universe": "observed archive events, not independently verified full exchange universe",
        "source_files": source_files,
        "source_file_count": len(source_files),
        "data_quality_audit": {
            **dict(audit_counts),
            "out_of_order_source_files": int(audit_counts.get("out_of_order_source_files", 0)),
            "out_of_order_adjacent_pairs": int(audit_counts.get("out_of_order_adjacent_pairs", 0)),
        },
        "source_event_count": overall_counts["eligible"],
        "first_source_date": min(x["source_date"] for x in source_files),
        "last_source_date": max(x["source_date"] for x in source_files),
        "feature_names": list(FEATURE_NAMES),
        "training": {
            "protocol": "expanding monthly chronological training",
            "label_maturity_rule": "next same-contract event timestamp strictly before first instant of the scored month",
            "training_sample_every_n_source_rows": train_sample_every,
            "sample_selection": "source row number modulo fixed stride; independent of labels and scores",
            "minimum_training_rows": min_training_rows,
        },
        "overall": overall,
        "evaluation_periods": evaluation_periods,
        "model_selection_protocol": {
            "development_selection_period": "2025-09 through 2026-02",
            "holdout_period": "2026-03 through 2026-12",
            "reason": "The three-class baseline was inspected on the initial source period; its FLAT-dominant collapse motivated introducing the directional-only primary variant. The primary model specification was then held fixed for March-December 2026. Monthly model refits use only previously matured labels.",
            "holdout_caveat": "Chronological retrospective holdout within one unverified third-party archive; not independent-source replication or a prospective live test.",
        },
        "yearly": yearly,
        "monthly": monthly_rows,
        "daily_cluster_counts": daily_list,
        "prediction_ledger": {
            "format": "per-source-file NumPy int8 primary prediction, three-class baseline prediction, and outcome arrays; index 0 maps to CSV data row 2",
            "entries": ledger_manifest,
            "total_predictions": sum(item["prediction_count"] for item in ledger_manifest),
        },
        "limitations": [
            "This is a retrospective chronological replay, not a previously frozen live stream.",
            "The public dataset uploader is not independently verified as an official exchange export.",
            "The original source timezone is not formally documented; Asia/Ho_Chi_Minh is an explicit working assumption.",
            "MarketOrderType B/M/- is preserved in raw files but not interpreted as aggressor side.",
            "Archive completeness versus all exchange trades is not independently verified.",
            "The last observed event of each exact contract in the archive has no identifiable next event and remains uncovered.",
        ],
    }
    (output_dir / "overall.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, default=_json_default), encoding="utf-8")
    (output_dir / "overall_summary.json").write_text(json.dumps(overall, indent=2, ensure_ascii=False, default=_json_default), encoding="utf-8")
    (output_dir / "monthly.json").write_text(json.dumps(monthly_rows, indent=2, ensure_ascii=False, default=_json_default), encoding="utf-8")
    (output_dir / "yearly.json").write_text(json.dumps(yearly, indent=2, ensure_ascii=False, default=_json_default), encoding="utf-8")
    (output_dir / "daily_cluster_counts.json").write_text(json.dumps(daily_list, indent=2, default=_json_default), encoding="utf-8")

    monthly_cols = ["month", "eligible", "predictions", "scored", "coverage", "correct", "incorrect", "flat",
                    "conditional_da", "all_outcome_hit_rate", "conditional_da_wilson_95", "prediction_coverage",
                    "next_tick_available", "next_tick_availability", "matched_trade_coverage", "final_scoring_coverage",
                    "uncovered", "available_first_date", "available_last_date", "source_file_count", "contracts_observed",
                    "training_rows", "model", "baseline_3class_conditional_da",
                "baseline_3class_all_outcome_hit_rate", "baseline_3class_coverage", "month_status"]
    with (output_dir / "monthly.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=monthly_cols)
        writer.writeheader()
        for row in monthly_rows:
            output_row = {k: row.get(k) for k in monthly_cols}
            baseline_metrics = row.get("baseline_3class", {})
            output_row["baseline_3class_conditional_da"] = baseline_metrics.get("conditional_da")
            output_row["baseline_3class_all_outcome_hit_rate"] = baseline_metrics.get("all_outcome_hit_rate")
            output_row["baseline_3class_coverage"] = baseline_metrics.get("coverage")
            writer.writerow({k: json.dumps(v, ensure_ascii=False, default=_json_default) if isinstance(v, (list, dict)) else v for k, v in output_row.items()})

    yearly_cols = ["year", "eligible", "predictions", "scored", "coverage", "correct", "incorrect", "flat",
                   "conditional_da", "all_outcome_hit_rate", "flat_rate"]
    with (output_dir / "yearly.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=yearly_cols)
        writer.writeheader()
        for year, row in yearly.items():
            writer.writerow({"year": year, **{k: row.get(k) for k in yearly_cols if k != "year"}})

    def pct(value: Any) -> str:
        # Six decimals keep 99.9999% coverage from being rounded to 100.00%.
        return "N/A" if value is None else f"{value:.6%}"

    def interval_text(value: Any) -> str:
        return "N/A" if value is None else f"[{pct(value[0])}, {pct(value[1])}]"
    lines = [
        "# VN30F1M One-Tick-Ahead Conditional DA — Monthly Report", "",
        "Metrics are pooled from row counts. The universe is the downloaded archive, not a verified complete exchange feed. Each month from 2023-01 through 2026-12 is shown; N/A means no source archive rows were available, not zero exchange trades.", "",
        "| Month | Eligible | Predictions | Prediction coverage | Scored | Next tick available | Next-tick availability | Matched coverage | Final scoring coverage | Correct | Incorrect | Flat | Conditional DA | All-outcome hit rate | 95% Wilson CI | 3-class baseline DA |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|"]
    for row in monthly_rows:
        ci = row.get("conditional_da_wilson_95")
        ci_text = "N/A" if ci is None else f"[{pct(ci[0])}, {pct(ci[1])}]"
        baseline_da = row.get("baseline_3class", {}).get("conditional_da")
        lines.append(f"| {row['month']} | {row['eligible']} | {row['predictions']} | {pct(row['prediction_coverage'])} | {row['scored']} | {row['next_tick_available']} | {pct(row['next_tick_availability'])} | {pct(row['matched_trade_coverage'])} | {pct(row['final_scoring_coverage'])} | {row['correct']} | {row['incorrect']} | {row['flat']} | {pct(row['conditional_da'])} | {pct(row['all_outcome_hit_rate'])} | {ci_text} | {pct(baseline_da)} |")
    lines += ["", "## Coverage and data availability", "", "| Month | First date | Last date | Files | Contracts | Training rows | Model | Status |", "|---|---|---|---:|---:|---:|---|---|"]
    for row in monthly_rows:
        lines.append(f"| {row['month']} | {row.get('available_first_date') or 'N/A'} | {row.get('available_last_date') or 'N/A'} | {row.get('source_file_count', 0)} | {row.get('contracts_observed', 0)} | {row.get('training_rows', 0)} | {row.get('model', 'N/A')} | {row.get('month_status')} |")
    (output_dir / "monthly.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    overall_lines = [
        "# Overall VN30F1M One-Trade-Tick-Ahead Benchmark", "",
        f"- Eligible observed decisions: {overall['eligible_oos_decisions']:,}",
        f"- Predictions: {overall['predictions_generated']:,} ({pct(overall['prediction_coverage'])})",
        f"- Scored next-tick outcomes: {overall['scored_decisions']:,} ({pct(overall['final_scoring_coverage'])})",
        f"- Uncovered: {overall['uncovered_decisions']:,}",
        f"- Conditional DA: {pct(overall['conditional_da'])}",
        f"- 95% Wilson CI: {interval_text(overall['conditional_da_wilson_95'])}",
        f"- 95% five-session moving-block bootstrap CI: {interval_text(overall['conditional_da_block_bootstrap_95'])}",
        f"- All-outcome hit rate: {pct(overall['all_outcome_hit_rate'])}",
        f"- Flat outcome rate: {pct(overall['flat_rate'])}",
        f"- 3-class baseline Conditional DA: {pct(overall['baseline_3class']['conditional_da'])}",
        f"- 3-class baseline all-outcome hit rate: {pct(overall['baseline_3class']['all_outcome_hit_rate'])}",
        f"- Correct / incorrect directional / flat: {overall['correct']} / {overall['incorrect']} / {overall['flat']}",
        "", "## Interpretation", "",
        "The primary model trains only on matured UP/DOWN labels because the headline metric is Conditional DA. Actual FLAT outcomes remain in the scored denominator for all-outcome hit rate; when the model predicts FLAT, that prediction is incorrect on every directional outcome for Conditional DA.",
        "The three-class baseline was inspected through February 2026. Its FLAT-dominant collapse motivated the directional-only primary classifier; September 2025-February 2026 is therefore development/selection data, not confirmatory holdout.",
        "The directional-only model specification was frozen after February 2026. March-December 2026 is reported separately as a chronological holdout, but remains retrospective evaluation within one unverified third-party archive.",
        "| Period | Eligible | Scored | Coverage | Correct | Incorrect | Flat | Conditional DA | Wilson 95% CI | 5-session block bootstrap 95% CI |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---|",
        *[f"| {label} | {period['eligible']:,} | {period['scored']:,} | {pct(period['coverage'])} | {period['correct']:,} | {period['incorrect']:,} | {period['flat']:,} | {pct(period['conditional_da'])} | {interval_text(period['conditional_da_wilson_95'])} | {interval_text(period['five_session_moving_block_bootstrap_95'])} |" for label, period in (("Development/selection 2025-09 to 2026-02", evaluation_periods['development_selection_2025-09_to_2026-02']), ("Temporal holdout 2026-03 to 2026-12", evaluation_periods['temporal_holdout_2026-03_to_2026-12']))],
        "The score is conditional next-trade price direction on the observed archive. It is not executable fill accuracy, profitability, or proof of full exchange coverage.",
        "The source timezone and uploader provenance are not independently verified. Side codes are not interpreted.",
    ]
    (output_dir / "overall_report.md").write_text("\n".join(overall_lines) + "\n", encoding="utf-8")
    (output_dir / "source_inventory.json").write_text(json.dumps(source_files, indent=2, default=_json_default), encoding="utf-8")
    quality_text = ["# Data Quality Audit — Downloaded HF Tick Archive", "",
                    f"- Files scanned: {audit_counts['files']:,}",
                    f"- Rows scanned: {audit_counts['rows']:,}",
                    f"- Non-positive/non-finite prices: {audit_counts['invalid_prices']:,}",
                    f"- Negative/non-finite volumes: {audit_counts['invalid_volumes']:,}",
                    f"- Adjacent equal-timestamp pairs: {audit_counts['same_timestamp_adjacent_pairs']:,}",
                    f"- Duplicate full rows (no event ID supplied): {audit_counts['duplicate_full_rows_without_event_id']:,}",
                    f"- Out-of-order files: {audit_counts['out_of_order_source_files']:,}",
                    f"- Out-of-order adjacent pairs: {audit_counts['out_of_order_adjacent_pairs']:,}",
                    "", "Source timestamps are naive and the exporter does not document its timezone in the archive schema.",
                    "The file-name expiry is used as exact contract identity; uploader provenance and exchange-universe completeness remain unverified."]
    (output_dir / "data_quality_audit.md").write_text("\n".join(quality_text) + "\n", encoding="utf-8")
    with (output_dir / "source_inventory.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(source_files[0].keys()))
        writer.writeheader()
        writer.writerows(source_files)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a memory-bounded one-next-trade-tick VN30F1M benchmark")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/huggingface"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/streaming-run"))
    parser.add_argument("--start-month", default=START_MONTH)
    parser.add_argument("--end-month", default=END_MONTH)
    parser.add_argument("--train-sample-every", type=int, default=TRAIN_SAMPLE_EVERY)
    parser.add_argument("--min-training-rows", type=int, default=MIN_TRAINING_ROWS)
    parser.add_argument("--resume", action="store_true", help="resume from a completed-month checkpoint")
    args = parser.parse_args()
    report = run_streaming_benchmark(args.raw_dir, args.output_dir,
                                     start_month=args.start_month, end_month=args.end_month,
                                     train_sample_every=args.train_sample_every,
                                     min_training_rows=args.min_training_rows,
                                     resume=args.resume)
    print(json.dumps(report["overall"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
