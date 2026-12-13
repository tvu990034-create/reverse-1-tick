from __future__ import annotations

import numpy as np
import pandas as pd


METRIC_NAMES = (
    "prediction_accuracy",
    "sign_accuracy",
    "hit_rate",
    "precision",
    "recall",
    "specificity",
    "f1_score",
    "balanced_accuracy",
    "selective_accuracy",
    "out_of_sample_accuracy",
    "cross_validation_accuracy",
    "regime_accuracy",
    "prediction_consistency",
    "top_k_accuracy",
)


def rolling_volatility_regimes(bars: pd.DataFrame) -> np.ndarray:
    """Return low/medium/high volatility labels from completed bars only.

    The current 20-bar volatility is classified using rolling quantiles from
    volatility observations strictly before the current row.
    """
    missing = [name for name in ("open", "close") if name not in bars.columns]
    if missing:
        raise ValueError(f"regime calculation requires columns: {missing}")
    open_ = pd.to_numeric(bars["open"], errors="coerce")
    close = pd.to_numeric(bars["close"], errors="coerce")
    if open_.isna().any() or close.isna().any() or (open_ <= 0).any():
        raise ValueError("regime calculation requires finite positive prices")

    returns = close.pct_change(fill_method=None)
    volatility = returns.rolling(20, min_periods=10).std(ddof=1)
    prior_volatility = volatility.shift(1)
    lower = prior_volatility.rolling(1000, min_periods=100).quantile(1.0 / 3.0)
    upper = prior_volatility.rolling(1000, min_periods=100).quantile(2.0 / 3.0)

    regime = np.full(len(bars), "medium", dtype=object)
    vol = volatility.to_numpy(dtype=float)
    lo = lower.to_numpy(dtype=float)
    hi = upper.to_numpy(dtype=float)
    known = np.isfinite(vol) & np.isfinite(lo) & np.isfinite(hi)
    regime[known & (vol <= lo)] = "low"
    regime[known & (vol > hi)] = "high"
    return regime


def classification_metrics(
    prediction,
    target,
    mask,
    *,
    regimes=None,
    timestamps=None,
) -> dict:
    """Evaluate hard binary UP/DOWN predictions without abstention."""
    pred = np.asarray(prediction, dtype=float).reshape(-1)
    truth = np.asarray(target, dtype=float).reshape(-1)
    selected = np.asarray(mask, dtype=bool).reshape(-1)
    if not (len(pred) == len(truth) == len(selected)):
        raise ValueError("prediction, target, and mask lengths must match")

    if regimes is not None:
        regimes = np.asarray(regimes).reshape(-1)
        if len(regimes) != len(pred):
            raise ValueError("regimes length must match prediction length")
    times = None
    if timestamps is not None:
        times = pd.to_datetime(pd.Series(timestamps), errors="coerce")
        if len(times) != len(pred):
            raise ValueError("timestamps length must match prediction length")

    if np.any(selected & (~np.isfinite(truth) | ~np.isin(truth, (-1.0, 1.0)))):
        raise ValueError("selected targets must be finite -1 or +1")
    if np.any(selected & (~np.isfinite(pred) | ~np.isin(pred, (-1.0, 1.0)))):
        raise ValueError("full coverage requires one finite UP/DOWN prediction per selected row")

    n = int(selected.sum())
    if n == 0:
        result = {name: None for name in METRIC_NAMES}
        result.update({
            "observations": 0,
            "coverage": 0.0,
            "true_positive": 0,
            "false_positive": 0,
            "true_negative": 0,
            "false_negative": 0,
            "adjacent_prediction_pairs": 0,
            "regime_count": 0,
            "precision_positive_class": "UP",
            "top_k": 1,
        })
        return result

    y_pred = pred[selected].astype(np.int8)
    y_true = truth[selected].astype(np.int8)
    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    fp = int(np.sum((y_pred == 1) & (y_true == -1)))
    tn = int(np.sum((y_pred == -1) & (y_true == -1)))
    fn = int(np.sum((y_pred == -1) & (y_true == 1)))

    accuracy = float((tp + tn) / n)
    precision = float(tp / (tp + fp)) if tp + fp else None
    recall = float(tp / (tp + fn)) if tp + fn else None
    specificity = float(tn / (tn + fp)) if tn + fp else None
    f1 = (
        float(2.0 * precision * recall / (precision + recall))
        if precision is not None and recall is not None and precision + recall > 0.0
        else (0.0 if precision == 0.0 and recall == 0.0 else None)
    )
    balanced = (
        float((recall + specificity) / 2.0)
        if recall is not None and specificity is not None else None
    )

    adjacent = selected[:-1] & selected[1:]
    if times is not None and len(times) > 1:
        exact_step = times.diff().iloc[1:].eq(
            pd.Timedelta(minutes=5)
        ).to_numpy(dtype=bool)
        adjacent &= exact_step
    pair_count = int(adjacent.sum())
    consistency = (
        float(np.mean(pred[1:][adjacent] == pred[:-1][adjacent]))
        if pair_count else None
    )

    regime_scores = []
    if regimes is not None:
        for value in np.unique(regimes[selected]):
            group = selected & (regimes == value)
            if group.any():
                regime_scores.append(float(np.mean(pred[group] == truth[group])))
    regime_accuracy = float(np.mean(regime_scores)) if regime_scores else None

    return {
        # These four names are identical for one forced binary class per row.
        "prediction_accuracy": accuracy,
        "sign_accuracy": accuracy,
        "hit_rate": accuracy,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1_score": f1,
        "balanced_accuracy": balanced,
        # At exactly 100% coverage selective accuracy has the same denominator.
        "selective_accuracy": accuracy,
        # This function is passed only the named chronological evaluation window.
        "out_of_sample_accuracy": accuracy,
        "cross_validation_accuracy": None,
        "regime_accuracy": regime_accuracy,
        "prediction_consistency": consistency,
        # No ranking scores are emitted; top-k therefore means hard-label top-1.
        "top_k_accuracy": accuracy,
        "top_k": 1,
        "observations": n,
        "coverage": 1.0,
        "true_positive": tp,
        "false_positive": fp,
        "true_negative": tn,
        "false_negative": fn,
        "adjacent_prediction_pairs": pair_count,
        "regime_count": len(regime_scores),
        "precision_positive_class": "UP",
    }
