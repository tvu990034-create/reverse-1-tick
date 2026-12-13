from __future__ import annotations

"""Causal feature set and model families adapted from weak external benchmarks.

Primary source: maddhhavv/stock-prediction-ml, whose README reports 48.04%
average out-of-sample directional accuracy for RandomForestRegressor across
six US equities. This module adapts its price/volume regression approach to
the reverse project's next-contiguous-bar open-to-close target.

The feature builder reads only the current and past completed OHLCV bars.
No target values are accepted by feature construction.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

_REQUIRED = ("timestamp", "open", "high", "low", "close", "volume")
_EPS = 1e-12


def source_style_ohlcv_features(bars: pd.DataFrame) -> pd.DataFrame:
    """Build a compact source-inspired OHLCV feature set, aligned to bar t.

    Features are available after bar t closes and predict the next contiguous
    bar's open-to-close return. Every rolling window is trailing-only.
    """
    missing = sorted(set(_REQUIRED).difference(bars.columns))
    if missing:
        raise ValueError(f"external benchmark features require OHLCV columns: {missing}")
    if bars.empty:
        return pd.DataFrame(index=bars.index)

    ts = pd.to_datetime(bars["timestamp"], errors="coerce")
    if ts.isna().any() or ts.duplicated().any() or not ts.is_monotonic_increasing:
        raise ValueError("external benchmark features require unique ascending timestamps")

    x = bars.loc[:, ("open", "high", "low", "close", "volume")].apply(
        pd.to_numeric, errors="coerce"
    ).astype(float)
    values = x.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("external benchmark features received non-finite OHLCV")
    if (x[["open", "high", "low", "close"]] <= 0.0).any().any():
        raise ValueError("external benchmark features require positive OHLC prices")
    if (x["volume"] < 0.0).any():
        raise ValueError("external benchmark features reject negative volume")
    if (x["high"] < x[["open", "close", "low"]].max(axis=1)).any():
        raise ValueError("invalid OHLC high")
    if (x["low"] > x[["open", "close", "high"]].min(axis=1)).any():
        raise ValueError("invalid OHLC low")

    o, h, l, c, v = (x[name] for name in ("open", "high", "low", "close", "volume"))
    ret = c.pct_change(fill_method=None)
    previous_close = c.shift(1)
    features: dict[str, pd.Series] = {}

    for window in (5, 10, 20):
        ma = c.rolling(window, min_periods=window).mean()
        features[f"close_vs_ma_{window}"] = c / ma - 1.0

    for horizon in (1, 2, 3, 5, 10, 20):
        features[f"return_{horizon}"] = c.pct_change(horizon, fill_method=None)
    for lag in (1, 2, 3, 5, 10):
        features[f"lagged_return_{lag}"] = ret.shift(lag)
    for window in (5, 10, 20):
        features[f"rolling_volatility_{window}"] = ret.rolling(
            window, min_periods=window
        ).std(ddof=1)

    prior_volume_mean = v.shift(1).rolling(10, min_periods=10).mean()
    features["volume_ratio_10"] = v / prior_volume_mean.replace(0.0, np.nan)
    features["log_volume"] = np.log1p(v)

    candle_range = (h - l).replace(0.0, np.nan)
    features["intraday_range_pct"] = (h - l) / c
    features["open_gap_pct"] = (o - previous_close) / previous_close
    features["open_close_return"] = (c - o) / o
    features["close_location"] = (2.0 * c - h - l) / candle_range
    features["upper_wick_pct"] = (h - pd.concat([o, c], axis=1).max(axis=1)) / candle_range
    features["lower_wick_pct"] = (pd.concat([o, c], axis=1).min(axis=1) - l) / candle_range

    frame = pd.DataFrame(features, index=bars.index)
    frame = frame.replace([np.inf, -np.inf], np.nan)
    return frame


def external_weak_model_specs(seed: int = 20261208) -> dict[str, object]:
    """Return fixed regressors inspired by source repositories.

    Random-forest, linear, decision-tree and KNN regressors reproduce the
    model families described in maddhhavv/stock-prediction-ml. Ridge and
    one-lag return persistence are controls. Hyperparameters are fixed before
    inspecting the holdout; there is no holdout-driven tuning.
    """
    return {
        "MADDHHAVV_random_forest_regressor": RandomForestRegressor(
            n_estimators=200,
            max_depth=6,
            min_samples_leaf=35,
            max_features=0.8,
            n_jobs=-1,
            random_state=seed,
        ),
        "MADDHHAVV_linear_regression": make_pipeline(
            StandardScaler(),
            LinearRegression(),
        ),
        "MADDHHAVV_decision_tree_regressor": DecisionTreeRegressor(
            max_depth=3,
            min_samples_leaf=50,
            random_state=seed,
        ),
        "MADDHHAVV_knn_regressor": make_pipeline(
            StandardScaler(),
            KNeighborsRegressor(
                n_neighbors=15,
                weights="distance",
                p=2,
                n_jobs=-1,
            ),
        ),
        "RIDGE_price_volume_regressor": make_pipeline(
            StandardScaler(),
            Ridge(alpha=10.0),
        ),
        "PACIFIK_AR1_return_persistence": LinearRegression(),
    }



def stationary_block_accuracy_ci(
    signal: np.ndarray,
    target: np.ndarray,
    eligible: np.ndarray,
    period_mask: np.ndarray,
    *,
    seed: int,
    replicates: int = 1_000,
    expected_block_length: int = 25,
) -> dict:
    """Stationary-block bootstrap CI for accuracy conditional on emitted calls.

    Resampling is over chronological rows, not individual trades. Ineligible
    rows remain inside the sampled timeline as non-emitting observations.
    Intervals are descriptive when used after model comparison on a reused
    historical holdout; they are not post-selection confirmatory p-values.
    """
    arrays = [
        np.asarray(signal, dtype=float).reshape(-1),
        np.asarray(target, dtype=float).reshape(-1),
        np.asarray(eligible, dtype=bool).reshape(-1),
        np.asarray(period_mask, dtype=bool).reshape(-1),
    ]
    if len({len(array) for array in arrays}) != 1:
        raise ValueError("signal, target, eligibility, and period mask lengths must match")
    if replicates < 100 or expected_block_length < 1:
        raise ValueError("bootstrap requires at least 100 replicates and positive block length")

    score, labels, is_eligible, in_period = arrays
    positions = np.flatnonzero(in_period)
    if len(positions) == 0:
        return {"replicates": 0, "lower": None, "upper": None}

    period_signal = score[positions]
    period_target = labels[positions]
    period_eligible = is_eligible[positions]
    emitted = (
        period_eligible
        & np.isfinite(period_signal)
        & (np.sign(period_signal) != 0.0)
    )
    if int(emitted.sum()) < 100:
        return {"replicates": 0, "lower": None, "upper": None}

    invalid = period_eligible & (
        ~np.isfinite(period_target) | ~np.isin(period_target, (-1.0, 1.0))
    )
    if np.any(invalid):
        raise ValueError("eligible bootstrap targets must be finite -1 or +1")

    correct = (
        emitted
        & (np.sign(period_signal) == period_target)
    ).astype(float)
    n = len(positions)
    rng = np.random.default_rng(seed)
    restart_probability = 1.0 / expected_block_length
    estimates: list[float] = []

    for _ in range(replicates):
        draw = np.empty(n, dtype=np.int64)
        draw[0] = int(rng.integers(0, n))
        for i in range(1, n):
            if rng.random() < restart_probability:
                draw[i] = int(rng.integers(0, n))
            else:
                draw[i] = (draw[i - 1] + 1) % n
        selected = emitted[draw]
        if int(selected.sum()) >= 100:
            estimates.append(float(correct[draw][selected].mean()))

    if len(estimates) < 100:
        return {"replicates": len(estimates), "lower": None, "upper": None}
    lower, upper = np.quantile(np.asarray(estimates), [0.025, 0.975])
    return {
        "replicates": len(estimates),
        "block_length_mean": expected_block_length,
        "lower": float(lower),
        "upper": float(upper),
    }

def fit_external_model(
    name: str,
    model,
    x_train: np.ndarray,
    y_train: np.ndarray,
    *,
    feature_names: list[str],
):
    """Fit one fixed model. KNN uses a deterministic capped training sample."""
    if len(x_train) != len(y_train) or len(y_train) == 0:
        raise ValueError("external model training arrays must be non-empty and aligned")

    if name == "PACIFIK_AR1_return_persistence":
        try:
            column = feature_names.index("open_close_return")
        except ValueError as exc:
            raise ValueError("AR(1) proxy requires open_close_return feature") from exc
        model.fit(x_train[:, [column]], y_train)
        return model, [column]

    if name == "MADDHHAVV_knn_regressor" and len(x_train) > 4000:
        take = np.linspace(0, len(x_train) - 1, num=4000, dtype=np.int64)
        x_fit, y_fit = x_train[take], y_train[take]
    else:
        x_fit, y_fit = x_train, y_train

    model.fit(x_fit, y_fit)
    return model, None


def predict_external_model(
    name: str,
    model,
    x_eval: np.ndarray,
    *,
    ar1_column: int | None = None,
) -> np.ndarray:
    if name == "PACIFIK_AR1_return_persistence":
        if ar1_column is None:
            raise ValueError("AR(1) proxy requires its feature column index")
        return np.asarray(model.predict(x_eval[:, [ar1_column]]), dtype=float)
    return np.asarray(model.predict(x_eval), dtype=float)

FULL_COVERAGE_DIRECTIONAL_METRICS = (
    "prediction_accuracy",
    "side_accuracy",
    "hit_rate",
)


def select_lowest_full_coverage_candidates(results: list[dict]) -> dict:
    """Select the lowest-accuracy candidate for each equivalent binary metric.

    Prediction accuracy, side accuracy and directional hit rate are the same
    numerator/denominator when every eligible row receives one UP/DOWN label.
    Selection uses the combined, observation-weighted result from both
    chronological holdout halves. All candidates must have exactly 100%
    coverage in both halves. This is a research-screen selector only: it must
    not promote a candidate selected on the same holdout.
    """
    if not results:
        raise ValueError("at least one model result is required")

    scored: list[dict] = []
    for row in results:
        model_id = row.get("model_id")
        if not isinstance(model_id, str) or not model_id:
            raise ValueError("every candidate must have a non-empty model_id")

        total_correct = 0
        total_observations = 0
        period_summaries: dict[str, dict] = {}
        for period_name in ("holdout_early", "holdout_late"):
            metrics = row.get(period_name)
            if not isinstance(metrics, dict):
                raise ValueError(f"{model_id} is missing {period_name} metrics")

            signals = int(metrics.get("signals", -1))
            eligible = int(metrics.get("eligible_outcomes", -1))
            correct = int(metrics.get("correct", -1))
            coverage = float(metrics.get("coverage", float("nan")))
            if eligible <= 0 or signals != eligible or coverage != 1.0:
                raise ValueError(
                    f"{model_id} does not have exact 100% coverage in {period_name}"
                )
            if correct < 0 or correct > signals:
                raise ValueError(f"{model_id} has invalid correct count in {period_name}")

            total_correct += correct
            total_observations += eligible
            period_summaries[period_name] = {
                "accuracy": correct / signals,
                "correct": correct,
                "signals": signals,
                "eligible_outcomes": eligible,
                "coverage": 1.0,
            }

        scored.append({
            "model_id": model_id,
            "accuracy": total_correct / total_observations,
            "correct": total_correct,
            "signals": total_observations,
            "eligible_outcomes": total_observations,
            "coverage": 1.0,
            "holdout_early": period_summaries["holdout_early"],
            "holdout_late": period_summaries["holdout_late"],
        })

    # Lexical tie-break makes selection deterministic.
    winner = min(scored, key=lambda item: (item["accuracy"], item["model_id"]))
    return {
        metric: {
            **winner,
            "selection_scope": "combined chronological holdout; weighted by eligible outcomes",
            "selection_is_diagnostic_only": True,
        }
        for metric in FULL_COVERAGE_DIRECTIONAL_METRICS
    }
