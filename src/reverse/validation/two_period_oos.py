from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd


def stationary_bootstrap_accuracy_ci(
    correct: Sequence[float] | np.ndarray,
    emitted: Sequence[bool] | np.ndarray,
    *,
    n_resamples: int = 4_000,
    expected_block_length: int = 25,
    confidence_level: float = 0.95,
    seed: int = 20_261_208,
) -> dict:
    """Estimate a chronological accuracy CI with the circular stationary bootstrap.

    Blocks have geometrically distributed lengths with the configured expected
    length. Correctness and emission are resampled together, so the estimate is
    correct calls divided by emitted calls rather than treating abstentions as
    directional errors. The original time order is preserved within each block.
    """
    correct_values = np.asarray(correct, dtype=float).reshape(-1)
    emitted_values = np.asarray(emitted, dtype=bool).reshape(-1)
    if len(correct_values) != len(emitted_values):
        raise ValueError("correct and emitted arrays must have equal lengths")
    if not len(correct_values):
        raise ValueError("bootstrap input cannot be empty")
    if not np.isfinite(correct_values).all() or not np.isin(correct_values, (0.0, 1.0)).all():
        raise ValueError("correctness values must be finite binary values")
    if np.any((correct_values > 0.0) & ~emitted_values):
        raise ValueError("a correct prediction must also be an emitted prediction")
    if n_resamples < 100:
        raise ValueError("n_resamples must be at least 100")
    if expected_block_length < 1:
        raise ValueError("expected_block_length must be positive")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must be between zero and one")
    if not emitted_values.any():
        return {
            "accuracy": None,
            "ci95": [None, None],
            "upper_95": None,
            "valid_resamples": 0,
            "n_resamples": int(n_resamples),
            "expected_block_length": int(expected_block_length),
        }

    observed = float(correct_values.sum() / emitted_values.sum())
    n = len(correct_values)
    rng = np.random.default_rng(seed)
    restart_probability = 1.0 / float(expected_block_length)
    estimates = np.empty(n_resamples, dtype=float)
    valid = 0

    for _ in range(n_resamples):
        position = 0
        correct_sum = 0.0
        emitted_sum = 0
        while position < n:
            start = int(rng.integers(0, n))
            length = min(int(rng.geometric(restart_probability)), n - position)
            indices = (start + np.arange(length, dtype=np.int64)) % n
            correct_sum += float(correct_values[indices].sum())
            emitted_sum += int(emitted_values[indices].sum())
            position += length
        if emitted_sum:
            estimates[valid] = correct_sum / emitted_sum
            valid += 1

    if valid < max(100, int(0.9 * n_resamples)):
        lower = upper = None
    else:
        alpha = 1.0 - confidence_level
        lower, upper = np.quantile(estimates[:valid], [alpha / 2.0, 1.0 - alpha / 2.0])
        lower, upper = float(lower), float(upper)

    return {
        "accuracy": observed,
        "ci95": [lower, upper],
        "upper_95": upper,
        "valid_resamples": int(valid),
        "n_resamples": int(n_resamples),
        "expected_block_length": int(expected_block_length),
    }


def evaluate_two_period_oos(
    decision_timestamps: Sequence[object] | pd.Series,
    outcome_timestamps: Sequence[object] | pd.Series,
    evaluation_timestamps: Sequence[object] | pd.Series,
    score: Sequence[float] | np.ndarray,
    target: Sequence[float] | np.ndarray,
    eligible: Sequence[bool] | np.ndarray,
    *,
    consumed_through: object,
    min_signals_per_period: int = 2_000,
    minimum_coverage: float = 0.70,
    maximum_accuracy: float = 0.45,
    confidence_level: float = 0.95,
    maximum_bootstrap_upper: float = 0.50,
    bootstrap_resamples: int = 4_000,
    expected_block_length: int = 25,
    seed: int = 20_261_208,
) -> dict:
    """Evaluate one frozen candidate on two disjoint, strictly later periods.

    The supplied evaluation timestamps must be genuinely new decision bars.
    Each period is split at a predeclared chronological midpoint. Predictions
    whose next-candle outcome would cross that midpoint are embargoed, so each
    period's decision and target candles remain within the same period.
    """
    decisions = pd.to_datetime(pd.Series(decision_timestamps), errors="coerce")
    outcomes = pd.to_datetime(pd.Series(outcome_timestamps), errors="coerce")
    evaluation = pd.to_datetime(pd.Series(evaluation_timestamps), errors="coerce")
    scores = np.asarray(score, dtype=float).reshape(-1)
    targets = np.asarray(target, dtype=float).reshape(-1)
    eligible_values = np.asarray(eligible, dtype=bool).reshape(-1)
    n = len(decisions)

    if any(len(values) != n for values in (outcomes, scores, targets, eligible_values)):
        raise ValueError("all decision arrays and timestamps must have equal lengths")
    if decisions.isna().any() or evaluation.isna().any():
        raise ValueError("decision and evaluation timestamps must be valid")
    if not decisions.is_monotonic_increasing or decisions.duplicated().any():
        raise ValueError("decision timestamps must be unique and chronological")
    if not evaluation.is_monotonic_increasing or evaluation.duplicated().any():
        raise ValueError("evaluation timestamps must be unique and chronological")
    if not np.isfinite(targets[eligible_values]).all() or not np.isin(
        targets[eligible_values], (-1.0, 1.0)
    ).all():
        raise ValueError("eligible canonical targets must be finite -1 or +1")
    if eligible_values.any():
        eligible_decisions = decisions.loc[eligible_values]
        eligible_outcomes = outcomes.loc[eligible_values]
        if eligible_outcomes.isna().any() or not (
            (eligible_outcomes - eligible_decisions)
            .eq(pd.Timedelta(minutes=5))
            .all()
        ):
            raise ValueError(
                "eligible outcome timestamps must be exactly five minutes after decisions"
            )
    if min_signals_per_period < 1:
        raise ValueError("min_signals_per_period must be positive")
    if not 0.0 <= minimum_coverage <= 1.0:
        raise ValueError("minimum_coverage must be between zero and one")
    if not 0.0 <= maximum_accuracy <= 1.0:
        raise ValueError("maximum_accuracy must be between zero and one")
    if not 0.0 < maximum_bootstrap_upper <= 1.0:
        raise ValueError("maximum_bootstrap_upper must be in (0, 1]")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must be between zero and one")

    cutoff = pd.Timestamp(consumed_through)
    if pd.isna(cutoff):
        raise ValueError("consumed_through must be a valid timestamp")
    if len(evaluation) and not bool((evaluation > cutoff).all()):
        raise ValueError("evaluation timestamps must be strictly after consumed_through")

    base = {
        "available": False,
        "acceptance_met": False,
        "status": "insufficient_fresh_data",
        "consumed_through": cutoff.isoformat(),
        "fresh_decision_bars": int(len(evaluation)),
        "minimum_signals_per_period": int(min_signals_per_period),
        "minimum_coverage": float(minimum_coverage),
        "maximum_accuracy": float(maximum_accuracy),
        "maximum_bootstrap_upper": float(maximum_bootstrap_upper),
        "confidence_level": float(confidence_level),
        "periods": [],
        "blockers": [],
    }
    if len(evaluation) < 4:
        base["blockers"].append(
            "Fewer than four unconsumed decision bars are available; two non-empty "
            "chronological periods cannot be formed."
        )
        return base

    decision_set = set(decisions.tolist())
    missing = [stamp for stamp in evaluation.tolist() if stamp not in decision_set]
    if missing:
        raise ValueError("every evaluation timestamp must exist in decision_timestamps")
    # Only rows explicitly present in the supplementary, unconsumed evaluation
    # stream may be scored. Time-range inclusion alone would accidentally admit
    # primary-history rows if a supplementary stream had holes.
    evaluation_index = pd.Index(evaluation)
    is_evaluation_row = decisions.isin(evaluation_index).to_numpy(dtype=bool)
    # A fresh decision is not a valid confirmatory observation unless its
    # next-candle outcome is also explicitly present in the fresh evaluation
    # stream. This prevents a gap in the supplementary file from borrowing a
    # label from an older or otherwise unlisted row.
    is_evaluation_outcome = outcomes.isin(evaluation_index).to_numpy(dtype=bool)

    split_index = len(evaluation) // 2
    boundary = evaluation.iloc[split_index]
    first_start = evaluation.iloc[0]
    final_end = evaluation.iloc[-1]
    outcome_valid = outcomes.notna().to_numpy(dtype=bool)
    decision_values = decisions.to_numpy()
    outcome_values = outcomes.to_numpy()

    first_mask = (
        is_evaluation_row
        & (decision_values >= first_start.to_datetime64())
        & (decision_values < boundary.to_datetime64())
        & outcome_valid
        & is_evaluation_outcome
        & (outcome_values < boundary.to_datetime64())
    )
    second_mask = (
        is_evaluation_row
        & (decision_values >= boundary.to_datetime64())
        & (decision_values <= final_end.to_datetime64())
        & outcome_valid
        & is_evaluation_outcome
        & (outcome_values >= boundary.to_datetime64())
        & (outcome_values <= final_end.to_datetime64())
    )
    if np.any(first_mask & second_mask):
        raise AssertionError("chronological evaluation periods overlap")

    period_specs = (
        ("period_1", first_start, evaluation.iloc[split_index - 1], first_mask, seed),
        ("period_2", boundary, final_end, second_mask, seed + 1),
    )
    period_results: list[dict] = []

    for label, start, end, period_mask, period_seed in period_specs:
        period_eligible = period_mask & eligible_values
        has_signal = np.isfinite(scores) & (np.sign(scores) != 0.0)
        emitted = period_eligible & has_signal
        correct = emitted & (np.sign(scores) == targets)
        eligible_count = int(period_eligible.sum())
        signal_count = int(emitted.sum())
        accuracy = float(correct.sum() / signal_count) if signal_count else None
        coverage = float(signal_count / eligible_count) if eligible_count else 0.0

        correctness_window = correct[period_mask].astype(float)
        emitted_window = emitted[period_mask]
        bootstrap = (
            stationary_bootstrap_accuracy_ci(
                correctness_window,
                emitted_window,
                n_resamples=bootstrap_resamples,
                expected_block_length=expected_block_length,
                confidence_level=confidence_level,
                seed=period_seed,
            )
            if period_mask.any()
            else {
                "accuracy": None,
                "ci95": [None, None],
                "upper_95": None,
                "valid_resamples": 0,
                "n_resamples": int(bootstrap_resamples),
                "expected_block_length": int(expected_block_length),
            }
        )

        checks = {
            "sample_size": signal_count >= min_signals_per_period,
            "coverage": coverage >= minimum_coverage,
            "accuracy": accuracy is not None and accuracy <= maximum_accuracy,
            "statistical_evidence": (
                bootstrap["upper_95"] is not None
                and bootstrap["upper_95"] < maximum_bootstrap_upper
            ),
        }
        period_result = {
            "period": label,
            "start": start.isoformat(),
            "end": end.isoformat(),
            "decision_rows": int(period_mask.sum()),
            "eligible_directional_outcomes": eligible_count,
            "signals": signal_count,
            "correct": int(correct.sum()),
            "wrong": int(signal_count - correct.sum()),
            "accuracy": accuracy,
            "coverage": coverage,
            "stationary_block_bootstrap": bootstrap,
            "checks": checks,
            "accepted": bool(all(checks.values())),
        }
        period_results.append(period_result)

    base.update(
        {
            "available": True,
            "status": "accepted"
            if all(item["accepted"] for item in period_results)
            else "criteria_not_met",
            "period_boundary": boundary.isoformat(),
            "periods_are_non_overlapping": True,
            "periods_are_chronological": True,
            "cross_period_target_rows_embargoed": True,
            "periods": period_results,
        }
    )
    base["acceptance_met"] = bool(all(item["accepted"] for item in period_results))
    for item in period_results:
        if not item["accepted"]:
            failed = [key for key, passed in item["checks"].items() if not passed]
            base["blockers"].append(f"{item['period']} failed: {', '.join(failed)}")
    return base
