from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import yaml

from reverse.data.loader import load_primary_5m
from reverse.data.preprocessing import build_labeled_frame
from reverse.data.validator import validate_ohlcv
from reverse.paths import CONFIG, RAW, REPORTS, ensure_dirs
from reverse.validation.prediction_metrics import (
    METRIC_NAMES,
    classification_metrics,
    rolling_volatility_regimes,
)
from reverse.worst_predictor.supertrend_volume_engine import (
    ENGINE_ID,
    ENGINE_DESCRIPTION,
    ENGINE_RULE,
    calculus_hybrid_base_signal,
    hybrid_misaligned_bb2_vol2_signal,
)
from reverse.worst_predictor.statistical_slop import (
    apply_frozen_2023_best_statistical_slop,
    apply_frozen_2023_stable_best_statistical_slop,
    apply_frozen_2023_quartile_stable_best_statistical_slop,
    apply_frozen_2023_octile_stable_best_statistical_slop,
    apply_frozen_2023_worst_statistical_slop,
)


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def percent(value):
    return "n/a" if value is None else f"{value:.2%}"


def evaluate(prediction, target, eligible, period_mask, regimes, timestamps):
    mask = np.asarray(eligible, dtype=bool) & np.asarray(period_mask, dtype=bool)
    return classification_metrics(
        prediction, target, mask, regimes=regimes, timestamps=timestamps
    )


def run():
    ensure_dirs()
    bars = load_primary_5m()
    quality = validate_ohlcv(bars)
    if not quality.get("ok"):
        raise ValueError(f"OHLCV integrity failed: {quality.get('issues')}")

    labeled = build_labeled_frame(bars, bar_minutes=5)
    timestamps = pd.to_datetime(labeled["timestamp"], errors="coerce")
    if timestamps.isna().any() or not timestamps.is_monotonic_increasing:
        raise ValueError("timestamps must be valid and chronological")

    next_return = pd.to_numeric(
        labeled["next_oc_return"], errors="coerce"
    ).to_numpy(dtype=float)
    target = np.sign(next_return)
    eligible = (
        labeled["tradeable"].to_numpy(dtype=bool)
        & np.isfinite(next_return)
        & np.isin(target, (-1.0, 1.0))
    )

    # The calculus-only rule is the comparator. Statistical experts are scored
    # only after their next-candle outcomes have become observable.
    baseline_prediction = calculus_hybrid_base_signal(labeled).to_numpy(dtype=float)
    frozen_best_inverse, frozen_best_diagnostics = apply_frozen_2023_best_statistical_slop(
        labeled, baseline_prediction
    )
    frozen_best_inverse = np.asarray(frozen_best_inverse, dtype=float)
    frozen_best_raw = -frozen_best_inverse
    frozen_stable_inverse, frozen_stable_diagnostics = (
        apply_frozen_2023_stable_best_statistical_slop(labeled, baseline_prediction)
    )
    frozen_stable_inverse = np.asarray(frozen_stable_inverse, dtype=float)
    frozen_stable_raw = -frozen_stable_inverse
    frozen_quartile_inverse, frozen_quartile_diagnostics = (
        apply_frozen_2023_quartile_stable_best_statistical_slop(
            labeled, baseline_prediction
        )
    )
    frozen_quartile_inverse = np.asarray(frozen_quartile_inverse, dtype=float)
    frozen_quartile_raw = -frozen_quartile_inverse
    frozen_octile_inverse, frozen_octile_diagnostics = (
        apply_frozen_2023_octile_stable_best_statistical_slop(
            labeled, baseline_prediction
        )
    )
    frozen_octile_inverse = np.asarray(frozen_octile_inverse, dtype=float)
    frozen_octile_raw = -frozen_octile_inverse
    worst_statistical_prediction, statistical_diagnostics = apply_frozen_2023_worst_statistical_slop(
        labeled, baseline_prediction
    )
    worst_statistical_prediction = np.asarray(worst_statistical_prediction, dtype=float)
    worst_statistical_diagnostics = statistical_diagnostics
    years = timestamps.dt.year.to_numpy()
    test_mask = years >= 2024
    selection_mask = eligible & (years == 2023)
    prediction, advanced_ml_diagnostics = hybrid_misaligned_bb2_vol2_signal(
        labeled, target, selection_mask, return_diagnostics=True
    )
    prediction = np.asarray(prediction, dtype=float)
    balanced_worst_prediction, balanced_worst_diagnostics = (
        apply_frozen_2023_worst_statistical_slop(
            labeled, baseline_prediction, criterion="balanced_accuracy"
        )
    )
    balanced_worst_prediction = np.asarray(balanced_worst_prediction, dtype=float)
    best_statistical_prediction = frozen_best_raw
    regimes = rolling_volatility_regimes(labeled)
    frozen_inverse = frozen_best_inverse
    frozen_raw = frozen_best_raw
    frozen_diagnostics = frozen_best_diagnostics

    active = evaluate(prediction, target, eligible, test_mask, regimes, timestamps)
    baseline = evaluate(
        baseline_prediction, target, eligible, test_mask, regimes, timestamps
    )
    best_statistical = evaluate(
        best_statistical_prediction, target, eligible, test_mask, regimes, timestamps
    )
    stable_inverse_metrics = evaluate(
        frozen_stable_inverse, target, eligible, test_mask, regimes, timestamps
    )
    stable_raw_metrics = evaluate(
        frozen_stable_raw, target, eligible, test_mask, regimes, timestamps
    )
    quartile_inverse_metrics = evaluate(
        frozen_quartile_inverse, target, eligible, test_mask, regimes, timestamps
    )
    quartile_raw_metrics = evaluate(
        frozen_quartile_raw, target, eligible, test_mask, regimes, timestamps
    )
    octile_inverse_metrics = evaluate(
        frozen_octile_inverse, target, eligible, test_mask, regimes, timestamps
    )
    octile_raw_metrics = evaluate(
        frozen_octile_raw, target, eligible, test_mask, regimes, timestamps
    )
    worst_statistical = evaluate(
        worst_statistical_prediction, target, eligible, test_mask, regimes, timestamps
    )
    balanced_worst_statistical = evaluate(
        balanced_worst_prediction, target, eligible, test_mask, regimes, timestamps
    )
    frozen_inverse_metrics = evaluate(
        frozen_inverse, target, eligible, test_mask, regimes, timestamps
    )
    frozen_raw_metrics = evaluate(
        frozen_raw, target, eligible, test_mask, regimes, timestamps
    )

    folds = []
    for year in (2024, 2025, 2026):
        fold = evaluate(
            prediction, target, eligible, years == year, regimes, timestamps
        )
        baseline_fold = evaluate(
            baseline_prediction, target, eligible, years == year, regimes, timestamps
        )
        best_statistical_fold = evaluate(
            best_statistical_prediction, target, eligible, years == year, regimes, timestamps
        )
        stable_inverse_fold = evaluate(
            frozen_stable_inverse, target, eligible, years == year, regimes, timestamps
        )
        stable_raw_fold = evaluate(
            frozen_stable_raw, target, eligible, years == year, regimes, timestamps
        )
        quartile_inverse_fold = evaluate(
            frozen_quartile_inverse, target, eligible, years == year, regimes, timestamps
        )
        quartile_raw_fold = evaluate(
            frozen_quartile_raw, target, eligible, years == year, regimes, timestamps
        )
        octile_inverse_fold = evaluate(
            frozen_octile_inverse, target, eligible, years == year, regimes, timestamps
        )
        octile_raw_fold = evaluate(
            frozen_octile_raw, target, eligible, years == year, regimes, timestamps
        )
        worst_statistical_fold = evaluate(
            worst_statistical_prediction, target, eligible, years == year, regimes, timestamps
        )
        balanced_worst_fold = evaluate(
            balanced_worst_prediction, target, eligible, years == year, regimes, timestamps
        )
        frozen_inverse_fold = evaluate(
            frozen_inverse, target, eligible, years == year, regimes, timestamps
        )
        frozen_raw_fold = evaluate(
            frozen_raw, target, eligible, years == year, regimes, timestamps
        )
        if fold["observations"]:
            folds.append({
                "year": year,
                "metrics": fold,
                "baseline_metrics": baseline_fold,
                "best_statistical_metrics": best_statistical_fold,
                "stable_best_inverted_metrics": stable_inverse_fold,
                "stable_best_raw_metrics": stable_raw_fold,
                "quartile_stable_best_inverted_metrics": quartile_inverse_fold,
                "quartile_stable_best_raw_metrics": quartile_raw_fold,
                "octile_stable_best_inverted_metrics": octile_inverse_fold,
                "octile_stable_best_raw_metrics": octile_raw_fold,
                "worst_statistical_metrics": worst_statistical_fold,
                "balanced_worst_statistical_metrics": balanced_worst_fold,
                "frozen_inverted_metrics": frozen_inverse_fold,
                "frozen_raw_metrics": frozen_raw_fold,
            })

    cv_accuracy = (
        float(np.mean([fold["metrics"]["prediction_accuracy"] for fold in folds]))
        if folds else None
    )
    baseline_cv_accuracy = (
        float(np.mean([fold["baseline_metrics"]["prediction_accuracy"] for fold in folds]))
        if folds else None
    )
    active["cross_validation_accuracy"] = cv_accuracy
    baseline["cross_validation_accuracy"] = baseline_cv_accuracy

    with (CONFIG / "data.yaml").open(encoding="utf-8") as handle:
        data_config = yaml.safe_load(handle) or {}
    source = {
        "repository": data_config.get("source_repo"),
        "snapshot": data_config.get("source_snapshot_sha"),
        "file": data_config["primary"]["filename"],
        "sha256": sha256_file(RAW / data_config["primary"]["filename"]),
    }

    definitions = {
        "prediction_accuracy_sign_accuracy_hit_rate": (
            "Identical for one forced binary prediction per eligible observation."
        ),
        "precision_recall_f1": (
            "UP is the positive class. Undefined denominators are null."
        ),
        "specificity": "True-negative rate for DOWN outcomes, with UP as positive.",
        "balanced_accuracy": "Mean of UP recall and DOWN specificity.",
        "selective_accuracy": (
            "Equals accuracy because abstention is prohibited and coverage is 100%."
        ),
        "out_of_sample_accuracy": (
            "Prediction accuracy over the 2024-onward chronological prequential replay."
        ),
        "cross_validation_accuracy": (
            "Unweighted mean of the 2024, 2025 and 2026 chronological annual folds."
        ),
        "regime_accuracy": (
            "Macro-average across represented low, medium and high causal rolling-volatility regimes."
        ),
        "prediction_consistency": (
            "Share of adjacent eligible, exactly five-minute prediction pairs with the same sign."
        ),
        "top_k_accuracy": (
            "Top-1 accuracy; the retained engine emits hard class labels, not a ranked class list."
        ),
    }

    result = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "engine_id": ENGINE_ID,
        "engine_description": ENGINE_DESCRIPTION,
        "engine_rule": ENGINE_RULE,
        "baseline_engine_id": "calculus_baseline_before_statistical_slops",
        "statistical_slop_diagnostics": statistical_diagnostics,
        "advanced_ml_diagnostics": advanced_ml_diagnostics,
        "frozen_best_statistical_diagnostics": frozen_best_diagnostics,
        "accuracy_delta_vs_calculus_baseline": (
            active["prediction_accuracy"] - baseline["prediction_accuracy"]
            if active["prediction_accuracy"] is not None and baseline["prediction_accuracy"] is not None
            else None
        ),
        "worse_than_calculus_baseline": (
            active["prediction_accuracy"] < baseline["prediction_accuracy"]
            if active["prediction_accuracy"] is not None and baseline["prediction_accuracy"] is not None
            else None
        ),
        "data_start": timestamps.min().isoformat(),
        "data_end": timestamps.max().isoformat(),
        "primary_rows": int(len(bars)),
        "eligible_2024_onward_outcomes": int(np.sum(eligible & test_mask)),
        "correct_predictions": int(active["true_positive"] + active["true_negative"]),
        "incorrect_predictions": int(active["false_positive"] + active["false_negative"]),
        "coverage_required": 1.0,
        "coverage_verified": bool(active["coverage"] == 1.0),
        "target": "Next contiguous five-minute candle open-to-close direction; UP=+1, DOWN=-1",
        "decision_timing": "After the current completed candle closes",
        "objective": {
            "minimize": list(METRIC_NAMES),
            "directional_accuracy_excluded": True,
            "no_abstention": True,
            "no_label_or_class_reweighting": True,
        },
        "active_metrics": active,
        "best_statistical_expert_metrics": best_statistical,
        "frozen_octile_stable_best_statistical_expert": {
            **frozen_octile_diagnostics,
            "raw_holdout_metrics": octile_raw_metrics,
            "inverted_holdout_metrics": octile_inverse_metrics,
            "worse_than_calculus_baseline": (
                octile_inverse_metrics["prediction_accuracy"] < baseline["prediction_accuracy"]
                if octile_inverse_metrics["prediction_accuracy"] is not None and baseline["prediction_accuracy"] is not None
                else None
            ),
            "selection_period": "eligible 2023 outcomes only, split into eight chronological blocks",
            "evaluation_period": "eligible 2024-2026 outcomes only",
        },
        "frozen_quartile_stable_best_statistical_expert": {
            **frozen_quartile_diagnostics,
            "raw_holdout_metrics": quartile_raw_metrics,
            "inverted_holdout_metrics": quartile_inverse_metrics,
            "worse_than_calculus_baseline": (
                quartile_inverse_metrics["prediction_accuracy"] < baseline["prediction_accuracy"]
                if quartile_inverse_metrics["prediction_accuracy"] is not None and baseline["prediction_accuracy"] is not None
                else None
            ),
            "selection_period": "eligible 2023 outcomes only, split into four chronological blocks",
            "evaluation_period": "eligible 2024-2026 outcomes only",
        },
        "frozen_stable_best_statistical_expert": {
            **frozen_stable_diagnostics,
            "raw_holdout_metrics": stable_raw_metrics,
            "inverted_holdout_metrics": stable_inverse_metrics,
            "worse_than_calculus_baseline": (
                stable_inverse_metrics["prediction_accuracy"] < baseline["prediction_accuracy"]
                if stable_inverse_metrics["prediction_accuracy"] is not None and baseline["prediction_accuracy"] is not None
                else None
            ),
            "selection_period": "eligible 2023 outcomes only, split into two chronological halves",
            "evaluation_period": "eligible 2024-2026 outcomes only",
        },
        "frozen_worst_statistical_expert": {
            **worst_statistical_diagnostics,
            "holdout_metrics": worst_statistical,
            "worse_than_calculus_baseline": (
                worst_statistical["prediction_accuracy"] < baseline["prediction_accuracy"]
                if worst_statistical["prediction_accuracy"] is not None and baseline["prediction_accuracy"] is not None
                else None
            ),
            "selection_period": "eligible 2023 outcomes only",
            "evaluation_period": "eligible 2024-2026 outcomes only",
        },
        "frozen_balanced_worst_statistical_expert": {
            **balanced_worst_diagnostics,
            "holdout_metrics": balanced_worst_statistical,
            "worse_than_calculus_baseline": (
                balanced_worst_statistical["prediction_accuracy"] < baseline["prediction_accuracy"]
                if balanced_worst_statistical["prediction_accuracy"] is not None and baseline["prediction_accuracy"] is not None
                else None
            ),
            "selection_period": "eligible 2023 outcomes only",
            "evaluation_period": "eligible 2024-2026 outcomes only",
        },
        "frozen_train_best_expert": {
            **frozen_diagnostics,
            "raw_holdout_metrics": frozen_raw_metrics,
            "inverted_holdout_metrics": frozen_inverse_metrics,
            "worse_than_calculus_baseline": (
                frozen_inverse_metrics["prediction_accuracy"] < baseline["prediction_accuracy"]
                if frozen_inverse_metrics["prediction_accuracy"] is not None and baseline["prediction_accuracy"] is not None
                else None
            ),
            "selection_period": "eligible 2023 outcomes only",
            "evaluation_period": "eligible 2024-2026 outcomes only",
        },
        "baseline_metrics": baseline,
        "annual_walk_forward_folds": folds,
        "rejected_candidate_experiments": [{
            "engine_id": "prequential_conditional_failure_maximizer",
            "selection_period": "2023 only",
            "thresholds_tested": [4, 8, 16, 24, 32, 48, 64, 96],
            "historical_disagreements_on_2024_onward": 0,
            "decision": "Historical rejection against the previous statistical engine only; not re-benchmarked against the advanced-ML engine.",
        }],
        "metric_definitions": definitions,
        "data_source": source,
        "validation_notes": [
            "Every prediction is generated from current and prior completed OHLCV observations.",
            "Eligible outcomes require a valid, non-doji next candle at an exact five-minute timestamp interval.",
            "The 2024-2026 results are a historical chronological replay, not a fresh prospective holdout.",
            "The 2024, 2025 and 2026 folds are evaluated in time order; each decision uses only history available by that decision.",
            "The active output is the frozen lowest-accuracy candidate from the advanced-ML model-intelligence catalogue. It uses only eligible 2023 labels for fitting and development-slice selection, applies 1/3/8-step horizon variants to the unchanged one-bar target, and freezes the selected model/ensemble and probability transform before 2024. The 4,000-expert statistical catalogue remains a separately reported comparator.",
            "At decision row t, bar t open-to-close direction is used only to score forecasts made at t-1; it is not used as the target for the forecast made at t.",
            "The non-inverted selected statistical expert is also reported so the inversion relationship can be audited. Frozen stable-best challengers are chosen by maximizing minimum accuracy across two, four and eight chronological 2023 subperiods, then inverted without reselection on 2024-2026. The fixed four-transform calculus engine is evaluated as a same-row baseline on identical eligible observations.",
        ],
    }

    json_path = REPORTS / "PREDICTION_MINIMIZATION_LATEST.json"
    markdown_path = REPORTS / "PREDICTION_MINIMIZATION_LATEST.md"
    json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    lines = [
        "# Prediction metric minimization benchmark",
        "",
        f"- Generated UTC: {result['generated_at_utc']}",
        f"- Retained engine: {ENGINE_ID}",
        f"- Data: {result['data_start']} through {result['data_end']}",
        f"- Primary rows: {len(bars):,}",
        f"- 2024-onward eligible outcomes: {result['eligible_2024_onward_outcomes']:,}",
        f"- Correct / incorrect: {result['correct_predictions']:,} / {result['incorrect_predictions']:,}",
        f"- Coverage: {active['coverage']:.2%}",
        "",
        "## Advanced ML & Model Intelligence degradation catalogue",
        "",
        f"- Candidates scored on the frozen 2023 development slice: {advanced_ml_diagnostics['candidate_count']:,}",
        f"- Model families: {advanced_ml_diagnostics['model_family_count']}",
        f"- Horizons: {advanced_ml_diagnostics['horizons']}",
        f"- Selected candidate: {advanced_ml_diagnostics['selected_candidate']}",
        f"- 2023 selection-slice accuracy: {percent(advanced_ml_diagnostics['development_slice_accuracy'])}",
        f"- Test-period labels used for fitting/selection: {advanced_ml_diagnostics['test_labels_used_for_fit_or_selection']}",
        "",
        "## Active advanced-ML engine versus calculus-only baseline",
        "",
        "| Metric | Advanced-ML engine | Calculus baseline |",
        "|---|---:|---:|",
    ]
    for name in METRIC_NAMES:
        lines.append(
            f"| {name} | {percent(active.get(name))} | {percent(baseline.get(name))} |"
        )

    lines.extend([
        "",
        f"- Statistical slops: {statistical_diagnostics['statistical_slop_count']:,}",
        f"- Selection method: {statistical_diagnostics['selection_method']}",
        f"- Selected expert: {statistical_diagnostics['selected_name']}",
        f"- Training outcomes: {statistical_diagnostics['training_observations']:,}",
        f"- Training accuracy: {percent(statistical_diagnostics['training_accuracy'])}",
        f"- Accuracy delta vs calculus baseline: {percent(result['accuracy_delta_vs_calculus_baseline'])}",
        f"- Worse than calculus baseline: {result['worse_than_calculus_baseline']}",
        "",
        "## Chronological annual folds",
        "",
        "| Year | Active accuracy | Frozen worst raw | Calculus accuracy | Coverage |",
        "|---:|---:|---:|---:|---:|",
    ])
    for fold in folds:
        lines.append(
            f"| {fold['year']} | {percent(fold['metrics']['prediction_accuracy'])} "
            f"| {percent(fold['worst_statistical_metrics']['prediction_accuracy'])} "
            f"| {percent(fold['baseline_metrics']['prediction_accuracy'])} "
            f"| {fold['metrics']['coverage']:.2%} |"
        )

    lines.extend([
        "",
        "## Frozen worst-statistical negative control",
        "",
        "All 4,000 statistical forecasts are evaluated on the eligible 2023 development interval. The single lowest-accuracy expert is frozen before the 2024 evaluation period begins, and its raw forecast is kept from 2024 onward. No 2024-2026 labels are used to reselect or alter the candidate. The frozen-best inverse is reported as a comparison, not as the active engine.",
        "",
        "## Frozen 2023 statistical winner, inverted on 2024-2026",
        "",
        f"- Selected expert: {frozen_diagnostics['selected_name']}",
        f"- 2023 training accuracy: {percent(frozen_diagnostics['training_accuracy'])}",
        f"- Raw expert 2024-2026 accuracy: {percent(frozen_raw_metrics['prediction_accuracy'])}",
        f"- Inverted expert 2024-2026 accuracy: {percent(frozen_inverse_metrics['prediction_accuracy'])}",
        f"- Calculus baseline 2024-2026 accuracy: {percent(baseline['prediction_accuracy'])}",
        f"- Inverted frozen expert worse than calculus baseline: {frozen_inverse_metrics['prediction_accuracy'] < baseline['prediction_accuracy']}",
        "",
        "## Frozen 2023 worst statistical candidate, raw on 2024-2026",
        "",
        f"- Selection criterion: {worst_statistical_diagnostics['selection_criterion']}",
        f"- Selected expert: {worst_statistical_diagnostics['selected_name']}",
        f"- 2023 training accuracy: {percent(worst_statistical_diagnostics['training_accuracy'])}",
        f"- Raw expert 2024-2026 accuracy: {percent(worst_statistical['prediction_accuracy'])}",
        f"- Calculus baseline 2024-2026 accuracy: {percent(baseline['prediction_accuracy'])}",
        f"- Raw worst expert worse than calculus baseline: {worst_statistical['prediction_accuracy'] < baseline['prediction_accuracy']}",
        "",
        "## Frozen eight-block stable-best statistical expert, inverted on 2024-2026",
        "",
        f"- Selected expert: {frozen_octile_diagnostics['selected_name']}",
        f"- Eight 2023 block accuracies: {', '.join(percent(value) for value in frozen_octile_diagnostics['block_accuracies'])}",
        f"- Worst 2023 block accuracy: {percent(frozen_octile_diagnostics['worst_block_accuracy'])}",
        f"- Raw expert 2024-2026 accuracy: {percent(octile_raw_metrics['prediction_accuracy'])}",
        f"- Inverted expert 2024-2026 accuracy: {percent(octile_inverse_metrics['prediction_accuracy'])}",
        f"- Calculus baseline 2024-2026 accuracy: {percent(baseline['prediction_accuracy'])}",
        f"- Inverted eight-block stable-best expert worse than calculus baseline: {octile_inverse_metrics['prediction_accuracy'] < baseline['prediction_accuracy']}",
        "",
        "## Frozen four-block stable-best statistical expert, inverted on 2024-2026",
        "",
        f"- Selected expert: {frozen_quartile_diagnostics['selected_name']}",
        f"- Four 2023 block accuracies: {', '.join(percent(value) for value in frozen_quartile_diagnostics['block_accuracies'])}",
        f"- Worst 2023 block accuracy: {percent(frozen_quartile_diagnostics['worst_block_accuracy'])}",
        f"- Raw expert 2024-2026 accuracy: {percent(quartile_raw_metrics['prediction_accuracy'])}",
        f"- Inverted expert 2024-2026 accuracy: {percent(quartile_inverse_metrics['prediction_accuracy'])}",
        f"- Calculus baseline 2024-2026 accuracy: {percent(baseline['prediction_accuracy'])}",
        f"- Inverted four-block stable-best expert worse than calculus baseline: {quartile_inverse_metrics['prediction_accuracy'] < baseline['prediction_accuracy']}",
        "",
        "## Frozen stable-best statistical expert, inverted on 2024-2026",
        "",
        f"- Selected expert: {frozen_stable_diagnostics['selected_name']}",
        f"- First-half 2023 accuracy: {percent(frozen_stable_diagnostics['first_half_accuracy'])}",
        f"- Second-half 2023 accuracy: {percent(frozen_stable_diagnostics['second_half_accuracy'])}",
        f"- Worst-half 2023 accuracy: {percent(frozen_stable_diagnostics['worst_half_accuracy'])}",
        f"- Raw expert 2024-2026 accuracy: {percent(stable_raw_metrics['prediction_accuracy'])}",
        f"- Inverted expert 2024-2026 accuracy: {percent(stable_inverse_metrics['prediction_accuracy'])}",
        f"- Calculus baseline 2024-2026 accuracy: {percent(baseline['prediction_accuracy'])}",
        f"- Inverted stable-best expert worse than calculus baseline: {stable_inverse_metrics['prediction_accuracy'] < baseline['prediction_accuracy']}",
        "",
        "## Frozen 2023 worst balanced-accuracy statistical candidate",
        "",
        f"- Selected expert: {balanced_worst_diagnostics['selected_name']}",
        f"- 2023 training balanced accuracy: {percent(balanced_worst_diagnostics['training_balanced_accuracy'])}",
        f"- Raw expert 2024-2026 accuracy: {percent(balanced_worst_statistical['prediction_accuracy'])}",
        f"- Raw expert 2024-2026 balanced accuracy: {percent(balanced_worst_statistical['balanced_accuracy'])}",
        f"- Calculus baseline 2024-2026 accuracy: {percent(baseline['prediction_accuracy'])}",
        f"- Worse than calculus baseline: {balanced_worst_statistical['prediction_accuracy'] < baseline['prediction_accuracy']}",
        "",
        "## Metric interpretation",
        "",
    ])
    for name, definition in definitions.items():
        lines.append(f"- **{name}:** {definition}")
    lines.extend([
        "",
        "## Integrity and limitations",
        "",
        "- Every eligible outcome receives exactly one UP/DOWN prediction.",
        "- No abstention, relabeling, class reweighting or future information is used.",
        "- Undefined metrics are represented as null/n/a, not converted to zero.",
        "- The data span is 3 January 2023 through 26 November 2026.",
        "- The 2024-2026 replay is chronological and causal, but is not a fresh prospective holdout.",
        "",
        "## Reproduction",
        "",
        "Run: PYTHONPATH=src python scripts/run_prediction_minimization.py",
        "Tests: PYTHONPATH=src pytest -q",
        "",
    ])
    markdown_path.write_text("\n".join(lines), encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
