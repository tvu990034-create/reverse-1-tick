from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

from reverse.data.loader import load_primary_5m
from reverse.data.preprocessing import build_labeled_frame
from reverse.paths import REPORTS, ensure_dirs
from reverse.validation.direction_metrics import directional_diagnostics
from reverse.worst_predictor.external_weak_models import (
    external_weak_model_specs,
    fit_external_model,
    predict_external_model,
    source_style_ohlcv_features,
    stationary_block_accuracy_ci,
    select_lowest_full_coverage_candidates,
)
from reverse.worst_predictor.supertrend_volume_engine import (
    ENGINE_ID,
    hybrid_misaligned_bb2_vol2_signal,
)

MIN_COVERAGE = 0.70
MIN_SIGNALS_PER_PERIOD = 2_000
SEED = 20261208
BOOTSTRAP_REPLICATES = 1_000
EXPECTED_BLOCK_LENGTH = 25


def _diagnostics(signal, active, target, eligible, mask, volume) -> dict:
    own = directional_diagnostics(signal, target, eligible, mask, volume)
    emitted = (
        np.asarray(mask, dtype=bool)
        & np.asarray(eligible, dtype=bool)
        & np.isfinite(signal)
        & (np.sign(signal) != 0.0)
    )
    matched_active = directional_diagnostics(
        active, target, eligible, emitted, volume
    )
    own["matched_active_accuracy"] = matched_active["accuracy"]
    own["delta_pp_vs_active_on_same_signals"] = (
        None
        if own["accuracy"] is None or matched_active["accuracy"] is None
        else 100.0 * (own["accuracy"] - matched_active["accuracy"])
    )
    return own


def run() -> dict:
    ensure_dirs()
    bars = load_primary_5m()
    labeled = build_labeled_frame(bars, bar_minutes=5)
    features = source_style_ohlcv_features(labeled)
    if len(features) != len(labeled):
        raise RuntimeError("source-style feature frame lost row alignment")

    timestamps = pd.to_datetime(labeled["timestamp"], errors="coerce")
    returns = pd.to_numeric(
        labeled["next_oc_return"], errors="coerce"
    ).to_numpy(dtype=float)
    target = np.sign(returns)
    eligible = labeled["tradeable"].to_numpy(dtype=bool)
    volume = pd.to_numeric(labeled["volume"], errors="coerce").to_numpy(dtype=float)
    active = hybrid_misaligned_bb2_vol2_signal(labeled).to_numpy(dtype=float)

    n = len(labeled)
    development_end = int(n * 0.60)
    validation_end = int(n * 0.80)
    if n < 10_000 or not (0 < development_end < validation_end < n):
        raise ValueError(f"not enough rows for the fixed chronological protocol: {n}")

    feature_values = features.to_numpy(dtype=float)
    valid_features = np.isfinite(feature_values).all(axis=1)
    train_mask = (
        (np.arange(n) < development_end - 1)
        & eligible
        & valid_features
        & np.isfinite(returns)
    )
    validation_mask = (
        (np.arange(n) >= development_end)
        & (np.arange(n) < validation_end - 1)
        & eligible
        & valid_features
    )
    holdout_start = validation_end
    holdout_mid = validation_end + (n - validation_end) // 2
    period_row_masks = {
        "holdout_early": (
            (np.arange(n) >= holdout_start)
            & (np.arange(n) < holdout_mid)
        ),
        "holdout_late": np.arange(n) >= holdout_mid,
    }
    periods = {
        name: row_mask & eligible
        for name, row_mask in period_row_masks.items()
    }

    if int(train_mask.sum()) < 1_000:
        raise RuntimeError("too few eligible development rows for model training")

    x_train = feature_values[train_mask]
    y_train = returns[train_mask]
    specs = external_weak_model_specs(SEED)
    results: list[dict] = []

    for name, model in specs.items():
        fitted, special_column = fit_external_model(
            name,
            model,
            x_train,
            y_train,
            feature_names=list(features.columns),
        )
        predictions = np.full(n, np.nan, dtype=float)
        valid_rows = np.flatnonzero(valid_features)
        if len(valid_rows):
            predictions[valid_rows] = predict_external_model(
                name,
                fitted,
                feature_values[valid_rows],
                ar1_column=special_column[0] if special_column else None,
            )
        if not np.isfinite(predictions[valid_features]).all():
            raise RuntimeError(f"{name} produced non-finite model predictions")

        signal = np.sign(predictions)
        row = {
            "model_id": name,
            "source_family": (
                "maddhhavv/stock-prediction-ml"
                if name.startswith("MADDHHAVV_")
                else "adapted baseline/control"
            ),
            "train_rows": int(train_mask.sum()),
            "validation_rows": int(validation_mask.sum()),
            "feature_count": int(features.shape[1]),
        }

        for period_name, period_mask in {
            "validation": validation_mask,
            **periods,
        }.items():
            metrics = _diagnostics(
                signal, active, target, eligible, period_mask, volume
            )
            row[period_name] = metrics
            row[f"{period_name}_passes_coverage_and_count"] = (
                metrics["coverage"] >= MIN_COVERAGE
                and metrics["signals"] >= MIN_SIGNALS_PER_PERIOD
            )
            confidence = stationary_block_accuracy_ci(
                signal,
                target,
                eligible,
                period_row_masks[period_name],
                seed=SEED + (0 if period_name == "holdout_early" else 1),
                replicates=BOOTSTRAP_REPLICATES,
                expected_block_length=EXPECTED_BLOCK_LENGTH,
            ) if period_name.startswith("holdout_") else {
                "replicates": 0, "lower": None, "upper": None
            }
            row[f"{period_name}_stationary_bootstrap_95ci"] = confidence
            row[f"{period_name}_ci_upper_below_50"] = (
                confidence["upper"] is not None and confidence["upper"] < 0.50
            )
            row[f"{period_name}_accuracy_at_or_below_45"] = (
                metrics["accuracy"] is not None
                and metrics["accuracy"] <= 0.45
            )

        eval_mask = (
            (periods["holdout_early"] | periods["holdout_late"])
            & valid_features
            & np.isfinite(returns)
        )
        if eval_mask.any():
            row["holdout_regression_rmse"] = float(
                np.sqrt(mean_squared_error(returns[eval_mask], predictions[eval_mask]))
            )
            row["holdout_regression_mae"] = float(
                mean_absolute_error(returns[eval_mask], predictions[eval_mask])
            )
        else:
            row["holdout_regression_rmse"] = None
            row["holdout_regression_mae"] = None

        row["passes_both_periods"] = all(
            row[f"{period_name}_passes_coverage_and_count"]
            and row[f"{period_name}_accuracy_at_or_below_45"]
            and row[f"{period_name}_ci_upper_below_50"]
            for period_name in ("holdout_early", "holdout_late")
        )
        results.append(row)

    baseline = {
        period_name: directional_diagnostics(
            active, target, eligible, mask, volume
        )
        for period_name, mask in periods.items()
    }

    # Apply the best external candidate independently to each requested metric.
    # These three metrics are algebraically identical for full-coverage hard
    # UP/DOWN predictions, so a shared winner is expected and explicitly shown.
    metric_winners = select_lowest_full_coverage_candidates(results)
    selected = metric_winners["prediction_accuracy"]

    baseline_correct = sum(
        int(baseline[name]["correct"]) for name in ("holdout_early", "holdout_late")
    )
    baseline_signals = sum(
        int(baseline[name]["signals"]) for name in ("holdout_early", "holdout_late")
    )
    if baseline_signals == 0 or any(
        baseline[name]["coverage"] != 1.0
        for name in ("holdout_early", "holdout_late")
    ):
        raise RuntimeError("active engine baseline must have 100% holdout coverage")
    baseline_accuracy = baseline_correct / baseline_signals
    active_comparison = {
        "active_engine_id": ENGINE_ID,
        "active_accuracy": baseline_accuracy,
        "selected_external_model_id": selected["model_id"],
        "selected_external_accuracy": selected["accuracy"],
        "delta_percentage_points_vs_active": 100.0 * (
            selected["accuracy"] - baseline_accuracy
        ),
        "same_holdout_observations": baseline_signals == selected["signals"],
        "decision": (
            "keep active engine: selected external candidate is worse on the "
            "minimization objective"
            if selected["accuracy"] > baseline_accuracy
            else "external candidate is no worse than active engine; research-only pending independent confirmation"
        ),
    }
    result = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "repository": "tvu990034-create/reverse",
        "data_rows": int(n),
        "data_start": str(timestamps.min()),
        "data_end": str(timestamps.max()),
        "target": "next contiguous five-minute candle open-to-close direction",
        "feature_method": "causal OHLCV features adapted from maddhhavv/stock-prediction-ml",
        "feature_count": int(features.shape[1]),
        "development_rows": int(development_end),
        "validation_rows": int(validation_end - development_end),
        "holdout_rows": int(n - validation_end),
        "train_rows": int(train_mask.sum()),
        "protocol": (
            "60% chronological development, 20% validation, 20% holdout. "
            "All models are fitted only on development rows. The final holdout "
            "is split into two adjacent chronological subperiods for stability "
            "screening; these are exploratory, not pristine external evidence."
        ),
        "minimum_coverage_per_period": MIN_COVERAGE,
        "minimum_signals_per_period": MIN_SIGNALS_PER_PERIOD,
        "active_engine_id": ENGINE_ID,
        "active_engine_baseline": baseline,
        "metric_winners": metric_winners,
        "active_engine_comparison": active_comparison,
        "models": results,
        "source_metric_notes": {
            "maddhhavv": (
                "Its README reports 48.04% average OOS directional accuracy for "
                "Random Forest regression across six US equities. That is a "
                "source-reported result, not a prediction of VN30F1M performance."
            ),
            "navyaneel": (
                "Its README reports 47.56%, but its evaluate.py compares "
                "np.diff(y_true) with np.diff(y_pred), i.e. slopes of two price "
                "series. This is not the standard next-day close-vs-prior-close "
                "directional accuracy, so it is excluded from the comparable "
                "low-accuracy ranking."
            ),
            "pacifik": (
                "Its README reports 48.6%-51.6% for ARIMA across five stocks, "
                "with the random-walk case abstaining. The AR(1) return model "
                "here is an aligned proxy, not a claim of exact ARIMA replication."
            ),
        },
        "interpretation": [
            "Lower accuracy is useful only when measured at the same target and coverage.",
            "Each fitted model uses only the first 60% development window.",
            "No model is selected or promoted on the basis of holdout labels.",
            "A low trade win rate, negative PnL, or price-level RMSE is not directional accuracy.",
            "This reused historical dataset is exploratory and cannot satisfy the separate fresh two-period confirmatory acceptance protocol.",
        ],
    }

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    json_path = REPORTS / f"external_weak_model_screen_{stamp}.json"
    markdown_path = REPORTS / "EXTERNAL_WEAK_MODEL_SCREEN_LATEST.md"
    json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    def pct(value):
        return "n/a" if value is None else f"{100.0 * float(value):.2f}%"

    lines = [
        "# External weak-model benchmark screen",
        "",
        f"- Generated UTC: {result['created_at_utc']}",
        f"- Dataset: {result['data_start']} -> {result['data_end']} ({n:,} bars)",
        f"- Target: {result['target']}",
        f"- Features: {features.shape[1]} causal OHLCV features",
        f"- Train / validation / holdout: {train_mask.sum():,} / {validation_mask.sum():,} / {n - validation_end:,}",
        f"- Holdout split into two chronological halves; exploratory only; stationary bootstrap mean block length {EXPECTED_BLOCK_LENGTH}",
        f"- Bootstrap replicates per holdout subperiod/model: {BOOTSTRAP_REPLICATES}",
        "",
        "| Model | Early accuracy | Early 95% CI | Early coverage | Early signals | Late accuracy | Late 95% CI | Late coverage | Late signals | Pass? |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in results:
        early = row["holdout_early"]
        late = row["holdout_late"]
        early_ci = row["holdout_early_stationary_bootstrap_95ci"]
        late_ci = row["holdout_late_stationary_bootstrap_95ci"]
        early_ci_text = (
            "n/a" if early_ci["lower"] is None
            else f"{pct(early_ci['lower'])}-{pct(early_ci['upper'])}"
        )
        late_ci_text = (
            "n/a" if late_ci["lower"] is None
            else f"{pct(late_ci['lower'])}-{pct(late_ci['upper'])}"
        )
        lines.append(
            f"| {row['model_id']} | {pct(early['accuracy'])} | {early_ci_text} "
            f"| {early['coverage']:.2%} | {early['signals']:,} "
            f"| {pct(late['accuracy'])} | {late_ci_text} "
            f"| {late['coverage']:.2%} | {late['signals']:,} | {row['passes_both_periods']} |"
        )
    lines.extend([
        "",
        "## Applied best candidate for the three requested metrics",
        "",
        "All three requested metrics use the same correct-prediction numerator and eligible-row denominator for a hard UP/DOWN predictor with 100% coverage. The selected candidate is therefore shared, not three statistically independent winners.",
        "",
        "| Metric | Selected model | Combined holdout score | Early | Late | Coverage |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for metric_name, winner in metric_winners.items():
        lines.append(
            f"| {metric_name} | {winner['model_id']} | {pct(winner['accuracy'])} "
            f"| {pct(winner['holdout_early']['accuracy'])} "
            f"| {pct(winner['holdout_late']['accuracy'])} | {winner['coverage']:.2%} |"
        )
    lines.extend([
        "",
        f"Active engine baseline on the same {baseline_signals:,} outcomes: **{pct(baseline_accuracy)}**.",
        f"Selected external candidate: **{pct(selected['accuracy'])}** "
        f"({active_comparison['delta_percentage_points_vs_active']:+.2f} percentage points versus active).",
        "",
        f"**Decision:** {active_comparison['decision']}. Selection is diagnostic only because the same historical holdout was used to rank candidates; the active engine is not replaced.",
        "",
        "## Source benchmark interpretation",
        "",
        "- maddhhavv/stock-prediction-ml reports 48.04% out-of-sample Random Forest directional accuracy, but on daily US equities, not VN30F1M.",
        "- navyaneel/stock-prediction reports 47.56%, but its metric implementation compares consecutive changes in the actual-price and predicted-price sequences. It is not directly comparable directional accuracy.",
        "- PACIFIK10/stock-arima-analysis reports 48.6%-51.6% across four stocks with defined directional calls. Its AR(1) adaptation here is explicitly approximate.",
        "",
        "## Safety of interpretation",
        "",
        "The model screen does not shift labels, corrupt targets, use future rows, or change the denominator. Accuracy and coverage are reported separately. These results do not replace the repository's fresh-data, two-period confirmatory acceptance test.",
        "",
        f"JSON report: {json_path.name}",
        "",
    ])
    markdown_path.write_text("\n".join(lines), encoding="utf-8")

    print(json.dumps({
        "json": json_path.name,
        "markdown": markdown_path.name,
        "model_count": len(results),
        "candidates_passing_both_periods": [
            row["model_id"] for row in results if row["passes_both_periods"]
        ],
        "metric_winners": metric_winners,
        "active_engine_comparison": active_comparison,
        "holdout_results": [
            {
                "model_id": row["model_id"],
                "early_accuracy": row["holdout_early"]["accuracy"],
                "early_coverage": row["holdout_early"]["coverage"],
                "early_signals": row["holdout_early"]["signals"],
                "late_accuracy": row["holdout_late"]["accuracy"],
                "late_coverage": row["holdout_late"]["coverage"],
                "late_signals": row["holdout_late"]["signals"],
                "early_ci95": row["holdout_early_stationary_bootstrap_95ci"],
                "late_ci95": row["holdout_late_stationary_bootstrap_95ci"],
                "passes_both_periods": row["passes_both_periods"],
            }
            for row in results
        ],
    }, indent=2))
    return result


if __name__ == "__main__":
    run()
