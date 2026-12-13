from __future__ import annotations

import json
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from reverse.data.loader import load_primary_5m
from reverse.data.preprocessing import build_labeled_frame
from reverse.paths import REPORTS, ensure_dirs
from reverse.worst_predictor.external_weak_models import (
    source_style_ohlcv_features,
    stationary_block_accuracy_ci,
)
from reverse.worst_predictor.supertrend_volume_engine import (
    ENGINE_ID,
    hybrid_misaligned_bb2_vol2_signal,
)
from reverse.worst_predictor.third_party_poor_hit_models import (
    fit_arima_causal,
    fit_huber_xgb,
    fit_lagged_linear,
    fit_torch_forecaster,
    lag_windows,
)

SEED = 20261210
LOOKBACK = 24
LINEAR_LOOKBACK = 30
BOOTSTRAP_REPLICATES = 1_000
EXPECTED_BLOCK_LENGTH = 25
MIN_COVERAGE = 0.70
MIN_SIGNALS_PER_PERIOD = 2_000
MAX_ACCURACY = 0.45

SOURCE_NOTES = {
    "HASSAN_ARIMA_2_1_0": {
        "repository": "HassanKhal1d/FX-Time-Series-Analysis-Forecasting",
        "reported_accuracy": 0.3696,
        "source_horizon": "4-hour AUD/USD; source ARIMA(2,1,0)",
        "adaptation": "ARIMA(2,1,0) on cumulative VN30F1M open-close log returns; 5-minute next-bar target",
    },
    "HASSAN_ARIMA_0_1_1": {
        "repository": "HassanKhal1d/FX-Time-Series-Analysis-Forecasting",
        "reported_accuracy": 0.3684,
        "source_horizon": "4-hour EUR/USD; source ARIMA(0,1,1)",
        "adaptation": "ARIMA(0,1,1) on cumulative VN30F1M open-close log returns; 5-minute next-bar target",
    },
    "SHAMRATHA_GRU": {
        "repository": "Shamratha/stockmarket-prediction-models",
        "reported_accuracy": 0.37,
        "source_horizon": "Daily GOOG, last 100 days walk-forward",
        "adaptation": "Small GRU forecaster over trailing 24 causal OHLCV feature rows",
    },
    "SHAMRATHA_PATCHTST": {
        "repository": "Shamratha/stockmarket-prediction-models",
        "reported_accuracy": 0.40,
        "source_horizon": "Daily GOOG, last 100 days walk-forward",
        "adaptation": "Patch-token transformer over trailing 24 causal OHLCV feature rows",
    },
    "SHAMRATHA_NBEATS": {
        "repository": "Shamratha/stockmarket-prediction-models",
        "reported_accuracy": 0.41,
        "source_horizon": "Daily GOOG, last 100 days walk-forward",
        "adaptation": "Compact N-BEATS-style residual MLP over trailing realized open-close returns",
    },
    "GURTEJBALI_LINEAR_30": {
        "repository": "gurtejbali/stock-price-prediction",
        "reported_accuracy": 0.442,
        "source_horizon": "Daily Reliance shares, chronological 80/20 test",
        "adaptation": "Linear regression over 30 trailing realized open-close returns",
    },
    "CHRIS_UNCALIBRATED_HUBER_XGB": {
        "repository": "chrisbarreras/stock-prediction-ml",
        "reported_accuracy": 0.43,
        "source_horizon": "Quarterly S&P 500 excess-return model; uncalibrated intermediate",
        "adaptation": "Uncalibrated pseud-Huber XGBoost on causal OHLCV features; fundamentals omitted",
    },
}


def _accuracy(signal, target, eligible, mask) -> dict:
    score = np.asarray(signal, dtype=float)
    labels = np.asarray(target, dtype=float)
    valid = np.asarray(eligible, dtype=bool) & np.asarray(mask, dtype=bool)
    denominator = int(valid.sum())
    emitted = valid & np.isfinite(score) & (np.sign(score) != 0.0)
    signals = int(emitted.sum())
    correct = int((np.sign(score[emitted]) == labels[emitted]).sum()) if signals else 0
    accuracy = correct / signals if signals else None
    coverage = signals / denominator if denominator else 0.0
    return {
        "accuracy": accuracy,
        "inverted_accuracy": None if accuracy is None else 1.0 - accuracy,
        "eligible_outcomes": denominator,
        "signals": signals,
        "correct": correct,
        "incorrect": signals - correct,
        "coverage": coverage,
    }


def _score_model(model_id, signal, target, eligible, early_mask, late_mask):
    periods = {}
    for name, mask in (("holdout_early", early_mask), ("holdout_late", late_mask)):
        metrics = _accuracy(signal, target, eligible, mask)
        ci = stationary_block_accuracy_ci(
            signal,
            target,
            eligible,
            mask,
            seed=SEED + (0 if name == "holdout_early" else 1),
            replicates=BOOTSTRAP_REPLICATES,
            expected_block_length=EXPECTED_BLOCK_LENGTH,
        )
        metrics["stationary_bootstrap_95ci"] = ci
        metrics["passes_accuracy"] = (
            metrics["accuracy"] is not None and metrics["accuracy"] <= MAX_ACCURACY
        )
        metrics["passes_coverage"] = metrics["coverage"] >= MIN_COVERAGE
        metrics["passes_count"] = metrics["signals"] >= MIN_SIGNALS_PER_PERIOD
        metrics["ci_upper_below_50"] = (
            ci.get("upper") is not None and ci["upper"] < 0.50
        )
        periods[name] = metrics

    passed = all(
        periods[name]["passes_accuracy"]
        and periods[name]["passes_coverage"]
        and periods[name]["passes_count"]
        and periods[name]["ci_upper_below_50"]
        for name in ("holdout_early", "holdout_late")
    )
    combined_signals = sum(periods[name]["signals"] for name in periods)
    combined_correct = sum(periods[name]["correct"] for name in periods)
    combined_accuracy = (
        combined_correct / combined_signals if combined_signals else None
    )
    combined_eligible = sum(periods[name]["eligible_outcomes"] for name in periods)
    return {
        "model_id": model_id,
        "status": "completed",
        "source": SOURCE_NOTES[model_id],
        **periods,
        "combined": {
            "accuracy": combined_accuracy,
            "inverted_accuracy": (
                None if combined_accuracy is None else 1.0 - combined_accuracy
            ),
            "signals": combined_signals,
            "correct": combined_correct,
            "eligible_outcomes": combined_eligible,
            "coverage": (
                combined_signals / combined_eligible if combined_eligible else 0.0
            ),
        },
        "passes_both_periods": passed,
    }


def _pct(value):
    return "n/a" if value is None else f"{100.0 * float(value):.2f}%"


def run() -> dict:
    ensure_dirs()
    warnings.filterwarnings("ignore", category=FutureWarning)
    bars = load_primary_5m()
    labeled = build_labeled_frame(bars, bar_minutes=5)
    features = source_style_ohlcv_features(bars)
    if len(features) != len(labeled):
        raise RuntimeError("feature and label rows are not aligned")

    y_return = pd.to_numeric(labeled["next_oc_return"], errors="coerce").to_numpy(float)
    eligible = labeled["tradeable"].to_numpy(bool)
    target_sign = np.where(eligible, np.sign(y_return), np.nan)
    idx = np.arange(len(labeled))
    n = len(labeled)
    train_end = int(n * 0.60)
    validation_end = int(n * 0.80)
    holdout_mid = validation_end + (n - validation_end) // 2
    if n < 10_000 or not (0 < train_end < validation_end < n):
        raise RuntimeError(f"insufficient rows for fixed chronological split: {n}")

    early_mask = (idx >= validation_end) & (idx < holdout_mid)
    late_mask = idx >= holdout_mid

    open_ = pd.to_numeric(labeled["open"], errors="coerce").to_numpy(float)
    close = pd.to_numeric(labeled["close"], errors="coerce").to_numpy(float)
    realized_oc = (close - open_) / open_

    raw = features.to_numpy(dtype=float)
    train_feature_rows = (idx < train_end - 1) & eligible
    if not train_feature_rows.any():
        raise RuntimeError("no eligible development rows")
    medians = np.nanmedian(raw[train_feature_rows], axis=0)
    medians = np.where(np.isfinite(medians), medians, 0.0)
    raw = np.where(np.isfinite(raw), raw, medians[None, :])
    scaler = StandardScaler()
    scaler.fit(raw[train_feature_rows])
    scaled = scaler.transform(raw).astype(np.float32)

    feature_windows = np.nan_to_num(
        lag_windows(scaled, LOOKBACK), nan=0.0, posinf=0.0, neginf=0.0
    )
    oc_windows = np.nan_to_num(
        lag_windows(realized_oc, LOOKBACK), nan=0.0, posinf=0.0, neginf=0.0
    )

    model_predictions: dict[str, np.ndarray] = {}
    errors: dict[str, str] = {}

    for model_id, order in (
        ("HASSAN_ARIMA_2_1_0", (2, 1, 0)),
        ("HASSAN_ARIMA_0_1_1", (0, 1, 1)),
    ):
        try:
            model_predictions[model_id] = fit_arima_causal(
                realized_oc, train_end, order
            )
        except Exception as exc:
            errors[model_id] = f"{type(exc).__name__}: {exc}"

    for model_id, kind, seq in (
        ("SHAMRATHA_GRU", "gru", feature_windows),
        ("SHAMRATHA_PATCHTST", "patchtst", feature_windows),
        ("SHAMRATHA_NBEATS", "nbeats", oc_windows),
    ):
        try:
            model_predictions[model_id] = fit_torch_forecaster(
                kind, seq, y_return, eligible, train_end,
                seed=SEED + len(model_predictions), epochs=10,
            )
        except Exception as exc:
            errors[model_id] = f"{type(exc).__name__}: {exc}"

    try:
        model_predictions["GURTEJBALI_LINEAR_30"] = fit_lagged_linear(
            realized_oc, y_return, eligible, train_end, lookback=LINEAR_LOOKBACK
        )
    except Exception as exc:
        errors["GURTEJBALI_LINEAR_30"] = f"{type(exc).__name__}: {exc}"

    try:
        model_predictions["CHRIS_UNCALIBRATED_HUBER_XGB"] = fit_huber_xgb(
            scaled, y_return, eligible, train_end, seed=SEED
        )
    except Exception as exc:
        errors["CHRIS_UNCALIBRATED_HUBER_XGB"] = f"{type(exc).__name__}: {exc}"

    active = hybrid_misaligned_bb2_vol2_signal(labeled).to_numpy(dtype=float)
    active_early = _accuracy(active, target_sign, eligible, early_mask)
    active_late = _accuracy(active, target_sign, eligible, late_mask)
    active_denominator = active_early["signals"] + active_late["signals"]
    active_accuracy = (
        (active_early["correct"] + active_late["correct"]) / active_denominator
        if active_denominator else None
    )

    results = []
    for model_id, signal in model_predictions.items():
        results.append(_score_model(
            model_id, signal, target_sign, eligible, early_mask, late_mask
        ))
    for model_id, error in errors.items():
        results.append({
            "model_id": model_id,
            "status": "failed",
            "error": error,
            "source": SOURCE_NOTES[model_id],
            "passes_both_periods": False,
        })

    completed = [row for row in results if row["status"] == "completed"]
    qualifying = [row for row in completed if row["passes_both_periods"]]
    lowest = min(
        completed,
        key=lambda row: (
            row["combined"]["accuracy"]
            if row["combined"]["accuracy"] is not None else 1.0,
            row["model_id"],
        ),
        default=None,
    )
    delta_vs_active = (
        None if lowest is None or active_accuracy is None
        else lowest["combined"]["accuracy"] - active_accuracy
    )

    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "repository": "tvu990034-create/reverse",
        "branch": "experiment/external-poor-hit-rate-ports-2026-12-10",
        "dataset": {
            "path": "data/raw/VN30F1M_5m.csv",
            "rows": n,
            "start": str(pd.to_datetime(labeled["timestamp"]).min()),
            "end": str(pd.to_datetime(labeled["timestamp"]).max()),
            "target": "next contiguous five-minute candle open-to-close return",
        },
        "split": {
            "training": f"first 60%; rows [0, {train_end})",
            "validation": f"middle 20%; rows [{train_end}, {validation_end})",
            "holdout_early": f"first half of final 20%; rows [{validation_end}, {holdout_mid})",
            "holdout_late": f"second half of final 20%; rows [{holdout_mid}, {n})",
            "holdout_is_retrospective": True,
        },
        "acceptance": {
            "max_accuracy_each_period": MAX_ACCURACY,
            "minimum_coverage_each_period": MIN_COVERAGE,
            "minimum_signals_each_period": MIN_SIGNALS_PER_PERIOD,
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "mean_block_length": EXPECTED_BLOCK_LENGTH,
            "ci_upper_must_be_below": 0.50,
        },
        "active_engine": {
            "engine_id": ENGINE_ID,
            "early": active_early,
            "late": active_late,
            "combined_accuracy": active_accuracy,
        },
        "lowest_accuracy_candidate": (
            None if lowest is None else {
                "model_id": lowest["model_id"],
                "combined_accuracy": lowest["combined"]["accuracy"],
                "combined_inverted_accuracy": lowest["combined"]["inverted_accuracy"],
                "combined_coverage": lowest["combined"]["coverage"],
                "delta_vs_active_percentage_points": (
                    None if delta_vs_active is None else 100.0 * delta_vs_active
                ),
                "passes_both_periods": lowest["passes_both_periods"],
            }
        ),
        "qualifying_models": [row["model_id"] for row in qualifying],
        "models": results,
        "decision": (
            "At least one source-inspired model passed both exploratory subperiod gates. "
            "Keep it as a separately named experimental candidate; do not overwrite the "
            "retained engine or claim prospective profitability."
            if qualifying else
            "No source-inspired model passed both strict poor-hit-rate gates. Do not "
            "degrade the retained engine or manipulate labels/predictions. Keep the "
            "adapters as rejected diagnostics and gather fresh unseen data."
        ),
        "limitations": [
            "Published source hit rates come from different instruments and horizons; they are not expected to transfer.",
            "The neural architectures are compact research adapters, not byte-for-byte reproductions of the source repositories.",
            "The XGBoost adapter omits SEC fundamentals and macro features unavailable in the VN30F1M OHLCV snapshot.",
            "The final 20% is historical and has previously been inspected; it is exploratory retrospective OOS, not fresh prospective evidence.",
            "Mechanical inverted accuracy equals 1 minus original accuracy on the same emitted rows; it is not an independent experiment.",
            "No net P&L is reported in this classification-only screen. A separate execution ledger with verified VN30F1M fees and slippage is required.",
        ],
    }

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    REPORTS.mkdir(parents=True, exist_ok=True)
    json_path = REPORTS / f"third_party_poor_hit_screen_{stamp}.json"
    markdown_path = REPORTS / "THIRD_PARTY_POOR_HIT_SCREEN_LATEST.md"
    json_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")

    lines = [
        "# Third-party poor-hit-rate model screen",
        "",
        f"- Generated UTC: {report['created_at_utc']}",
        f"- Data: {report['dataset']['path']} ({n:,} bars, {report['dataset']['start']} to {report['dataset']['end']})",
        "- Target: next contiguous 5-minute candle open-to-close direction",
        "- Fit: first 60% only; final 20% split into two chronological exploratory holdouts",
        "- Inversion: mechanical complement on identical emitted rows",
        "",
        f"Active engine accuracy: **{_pct(active_accuracy)}**; coverage early/late: {active_early['coverage']:.2%}/{active_late['coverage']:.2%}.",
        "",
        "| Model | Source score | Early original | Early inverse | Early coverage | Late original | Late inverse | Late coverage | Combined original | Pass? |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in results:
        if row["status"] != "completed":
            lines.append(
                f"| {row['model_id']} | {_pct(row['source']['reported_accuracy'])} | failed | n/a | n/a | failed | n/a | n/a | n/a | no |"
            )
            continue
        early = row["holdout_early"]
        late = row["holdout_late"]
        lines.append(
            f"| {row['model_id']} | {_pct(row['source']['reported_accuracy'])} "
            f"| {_pct(early['accuracy'])} | {_pct(early['inverted_accuracy'])} | {early['coverage']:.2%} "
            f"| {_pct(late['accuracy'])} | {_pct(late['inverted_accuracy'])} | {late['coverage']:.2%} "
            f"| {_pct(row['combined']['accuracy'])} | {row['passes_both_periods']} |"
        )
    lines.extend([
        "",
        "## Result",
        "",
        report["decision"],
        "",
        "### Model transfer notes",
        "",
    ])
    for row in results:
        lines.append(
            f"- **{row['model_id']}** — {row['source']['repository']}: "
            f"published {_pct(row['source']['reported_accuracy'])}; {row['source']['adaptation']}."
        )
        if row["status"] == "failed":
            lines.append(f"  - Execution error: {row['error']}")
    lines.extend([
        "",
        "### Integrity limits",
        "",
        *[f"- {note}" for note in report["limitations"]],
        "",
        f"JSON: {json_path.name}",
        "",
    ])
    markdown_path.write_text("\n".join(lines), encoding="utf-8")

    print(json.dumps({
        "report": markdown_path.name,
        "json": json_path.name,
        "active_accuracy": active_accuracy,
        "lowest_accuracy_candidate": report["lowest_accuracy_candidate"],
        "qualifying_models": report["qualifying_models"],
        "failures": errors,
    }, indent=2, allow_nan=False))
    return report


if __name__ == "__main__":
    run()
