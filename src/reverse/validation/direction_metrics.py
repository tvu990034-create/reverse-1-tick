from __future__ import annotations

import numpy as np


def _aligned_arrays(score, target, eligible, mask, volume=None):
    score = np.asarray(score, dtype=float).reshape(-1)
    target = np.asarray(target, dtype=float).reshape(-1)
    eligible = np.asarray(eligible, dtype=bool).reshape(-1)
    mask = np.asarray(mask, dtype=bool).reshape(-1)
    arrays = [score, target, eligible, mask]
    if volume is not None:
        volume = np.asarray(volume, dtype=float).reshape(-1)
        arrays.append(volume)
    if len({len(array) for array in arrays}) != 1:
        raise ValueError("score, target, eligibility, mask, and volume lengths must match")
    return score, target, eligible & mask, volume


def directional_diagnostics(score, target, eligible, mask, volume) -> dict:
    """Summarize directional accuracy, coverage, class balance, and signal bias.

    The canonical metric is conditional on an emitted non-zero signal, and
    eligible outcomes must be directional (-1 or +1). Dojis belong in the
    separate forced-action metric, not in this denominator.
    """
    score, target, eligible_mask, volume = _aligned_arrays(
        score, target, eligible, mask, volume
    )
    invalid_targets = eligible_mask & (
        ~np.isfinite(target) | ~np.isin(target, (-1.0, 1.0))
    )
    if np.any(invalid_targets):
        raise ValueError("eligible directional targets must be finite -1 or +1")

    selected = eligible_mask & np.isfinite(score) & (np.sign(score) != 0.0)
    signals = int(selected.sum())
    eligible_count = int(eligible_mask.sum())
    correct = int(np.sum(np.sign(score[selected]) == target[selected])) if signals else 0

    target_up = int(np.sum(eligible_mask & (target > 0.0)))
    target_down = int(np.sum(eligible_mask & (target < 0.0)))
    signal_up = int(np.sum(selected & (score > 0.0)))
    signal_down = int(np.sum(selected & (score < 0.0)))
    selected_target_up = int(np.sum(selected & (target > 0.0)))
    selected_target_down = int(np.sum(selected & (target < 0.0)))
    true_up = int(np.sum(selected & (score > 0.0) & (target > 0.0)))
    true_down = int(np.sum(selected & (score < 0.0) & (target < 0.0)))

    recall_up = true_up / selected_target_up if selected_target_up else None
    recall_down = true_down / selected_target_down if selected_target_down else None
    balanced_accuracy = (
        float((recall_up + recall_down) / 2.0)
        if recall_up is not None and recall_down is not None else None
    )
    always_up_accuracy = target_up / eligible_count if eligible_count else None
    always_down_accuracy = target_down / eligible_count if eligible_count else None
    selected_volume = volume[selected & np.isfinite(volume)]
    target_up_share = target_up / eligible_count if eligible_count else None
    signal_up_share = signal_up / signals if signals else None
    accuracy = float(correct / signals) if signals else None
    best_constant_accuracy = (
        max(always_up_accuracy, always_down_accuracy)
        if always_up_accuracy is not None and always_down_accuracy is not None else None
    )

    return {
        "signals": signals,
        "eligible_outcomes": eligible_count,
        "correct": correct,
        "wrong": signals - correct,
        "accuracy": accuracy,
        "coverage": float(signals / eligible_count) if eligible_count else 0.0,
        "target_up": target_up,
        "target_down": target_down,
        "target_up_share": target_up_share,
        "target_down_share": (target_down / eligible_count) if eligible_count else None,
        "signal_up": signal_up,
        "signal_down": signal_down,
        "signal_up_share": signal_up_share,
        "signal_down_share": (signal_down / signals) if signals else None,
        "always_up_accuracy": always_up_accuracy,
        "always_down_accuracy": always_down_accuracy,
        "best_constant_accuracy": best_constant_accuracy,
        "accuracy_lift_vs_best_constant": (
            accuracy - best_constant_accuracy
            if accuracy is not None and best_constant_accuracy is not None else None
        ),
        "balanced_accuracy": balanced_accuracy,
        "signal_target_up_share_gap": (
            signal_up_share - target_up_share
            if signal_up_share is not None and target_up_share is not None else None
        ),
        "signal_volume_total": float(np.sum(selected_volume)) if len(selected_volume) else 0.0,
        "signal_volume_mean": float(np.mean(selected_volume)) if len(selected_volume) else 0.0,
    }


def forced_direction_diagnostics(score, target, eligible, mask) -> dict:
    """Score forced UP/DOWN actions over contiguous valid next candles.

    Dojis and abstentions count as misses. Invalid/gapped candles are excluded.
    """
    score = np.asarray(score, dtype=float).reshape(-1)
    target = np.asarray(target, dtype=float).reshape(-1)
    eligible = np.asarray(eligible, dtype=bool).reshape(-1)
    mask = np.asarray(mask, dtype=bool).reshape(-1)
    if not (len(score) == len(target) == len(eligible) == len(mask)):
        raise ValueError("score, target, eligibility, and mask lengths must match")
    eligible_mask = eligible & mask
    invalid_targets = eligible_mask & (
        ~np.isfinite(target) | ~np.isin(target, (-1.0, 0.0, 1.0))
    )
    if np.any(invalid_targets):
        raise ValueError("eligible targets must be finite -1, 0, or +1")

    n = int(eligible_mask.sum())
    has_action = np.isfinite(score) & (np.sign(score) != 0.0)
    acted = eligible_mask & has_action
    doji = eligible_mask & (target == 0.0)
    directional = eligible_mask & (target != 0.0)
    correct = int(np.sum(acted & directional & (np.sign(score) == target)))
    abstentions = int(np.sum(eligible_mask & ~has_action))
    doji_count = int(doji.sum())

    return {
        "contiguous_outcomes": n,
        "signals": int(acted.sum()),
        "correct": correct,
        "wrong": n - correct,
        "forced_accuracy": float(correct / n) if n else None,
        "coverage": float(acted.sum() / n) if n else 0.0,
        "directional_outcomes": int(directional.sum()),
        "doji_outcomes": doji_count,
        "doji_rate": float(doji_count / n) if n else None,
        "abstentions": abstentions,
    }
