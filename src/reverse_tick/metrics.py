from __future__ import annotations

import numpy as np

Z_975 = 1.959963984540054


def wilson_interval(successes: int, trials: int, z: float = Z_975) -> tuple[float, float] | None:
    if trials <= 0:
        return None
    if successes < 0 or successes > trials:
        raise ValueError("successes must be between zero and trials")
    n = float(trials)
    p = successes / n
    denominator = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denominator
    margin = (z / denominator) * np.sqrt((p * (1.0 - p) / n) + (z * z / (4.0 * n * n)))
    return float(max(0.0, center - margin)), float(min(1.0, center + margin))


def block_bootstrap_ratio_ci(
    correct: np.ndarray,
    directional: np.ndarray,
    *,
    n_resamples: int = 1000,
    block_length: int = 500,
    seed: int = 20261212,
) -> dict | None:
    """Circular moving-block bootstrap for pooled Conditional DA."""
    correct = np.asarray(correct, dtype=np.int8).reshape(-1)
    directional = np.asarray(directional, dtype=np.int8).reshape(-1)
    if len(correct) != len(directional) or not len(correct):
        return None
    if not np.isin(correct, (0, 1)).all() or not np.isin(directional, (0, 1)).all():
        raise ValueError("bootstrap inputs must be binary")
    if int(directional.sum()) == 0:
        return None
    n = len(correct)
    block = max(1, min(int(block_length), n))
    rng = np.random.default_rng(seed)
    estimates = np.empty(n_resamples, dtype=np.float64)
    blocks_needed = int(np.ceil(n / block))
    doubled_correct = np.r_[correct, correct]
    doubled_directional = np.r_[directional, directional]
    for sample in range(n_resamples):
        starts = rng.integers(0, n, size=blocks_needed)
        indices = np.concatenate([np.arange(start, start + block) for start in starts])[:n]
        c = int(doubled_correct[indices].sum())
        d = int(doubled_directional[indices].sum())
        estimates[sample] = c / d if d else np.nan
    valid = estimates[np.isfinite(estimates)]
    if not len(valid):
        return None
    lower, upper = np.quantile(valid, [0.025, 0.975])
    return {
        "lower": float(lower), "upper": float(upper), "confidence_level": 0.95,
        "method": "circular_moving_block_bootstrap",
        "n_resamples": int(n_resamples), "block_length_ticks": block,
        "seed": int(seed),
    }


def score_predictions(prediction: np.ndarray, target: np.ndarray) -> dict:
    prediction = np.asarray(prediction, dtype=np.int8).reshape(-1)
    target = np.asarray(target, dtype=np.int8).reshape(-1)
    if len(prediction) != len(target):
        raise ValueError("prediction and target arrays must have equal lengths")
    if not np.isin(prediction, (-1, 0, 1)).all():
        raise ValueError("predictions must be -1, 0, or +1")
    if not np.isin(target, (-1, 0, 1)).all():
        raise ValueError("targets must be -1, 0, or +1")
    flat = target == 0
    directional = ~flat
    correct_mask = (prediction == target) & directional  # Every FLAT outcome is scored incorrect.
    correct = int(correct_mask.sum())
    incorrect_directional = int(directional.sum()) - correct
    flat_count = int(flat.sum())
    scored = int(len(target))
    conditional_denominator = int(directional.sum())
    all_ci = wilson_interval(correct, scored)
    conditional_ci = wilson_interval(correct, conditional_denominator)
    return {
        "scored": scored,
        "correct": correct,
        "incorrect": incorrect_directional,
        "flat": flat_count,
        "directional_outcomes": conditional_denominator,
        "conditional_da": correct / conditional_denominator if conditional_denominator else None,
        "all_outcome_hit_rate": correct / scored if scored else None,
        "flat_rate": flat_count / scored if scored else None,
        "conditional_da_wilson_95": list(conditional_ci) if conditional_ci else None,
        "all_outcome_hit_rate_wilson_95": list(all_ci) if all_ci else None,
        "correct_mask": correct_mask,
        "directional_mask": directional,
    }
