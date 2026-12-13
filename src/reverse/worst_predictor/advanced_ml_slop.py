from __future__ import annotations

"""Deliberately misapplied advanced-ML catalogue for negative-control research.

Labels are not changed. Models are trained only on a caller-supplied historical
development mask, with intentionally mismatched forecast horizons. Selection is
performed on a later slice against the unchanged one-bar target, then frozen.
"""

from dataclasses import dataclass
import warnings

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.ensemble import AdaBoostClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Perceptron, RidgeClassifier, SGDClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer, RobustScaler, StandardScaler
from sklearn.svm import LinearSVC, SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

ADVANCED_ML_HORIZONS = (1, 3, 8)
ADVANCED_ML_TRANSFORMS = (
    "argmax",
    "underconfident_threshold_035",
    "overconfident_threshold_065",
    "confidence_reversal_020",
    "entropy_reversal_080",
    "prior_odds_x9",
    "uncertainty_fallback",
)
_ADVANCED_ML_SEED = 20261211
# Deliberately small chronological fit samples keep the bad-model catalogue
# computationally bounded without subsampling the evaluation period.
_MODEL_FIT_ROW_CAP = 2048
_KERNEL_FIT_ROW_CAP = 512


@dataclass(frozen=True)
class _ModelSpec:
    name: str
    scale: str = "standard"


_MODEL_SPECS = (
    _ModelSpec("logistic_l2_overregularized"),
    _ModelSpec("logistic_l1_sparse"),
    _ModelSpec("ridge_high_penalty"),
    _ModelSpec("linear_svc_tiny_margin"),
    _ModelSpec("rbf_svc_low_c"),
    _ModelSpec("knn_cosine_large_k", "robust"),
    _ModelSpec("decision_stump"),
    _ModelSpec("shallow_tree_large_leaf"),
    _ModelSpec("random_forest_stunted"),
    _ModelSpec("extra_trees_random_subspace"),
    _ModelSpec("hist_gradient_underfit"),
    _ModelSpec("gaussian_nb_over_smoothed"),
    _ModelSpec("qda_heavy_regularization"),
    _ModelSpec("lda_auto_shrinkage"),
    _ModelSpec("mlp_bottleneck"),
    _ModelSpec("mlp_wide_short_training"),
    _ModelSpec("sgd_modified_huber"),
    _ModelSpec("passive_aggressive_tiny_step"),
    _ModelSpec("perceptron_early_stop"),
    _ModelSpec("adaboost_weak_stumps"),
    _ModelSpec("pca_logistic"),
    _ModelSpec("quantile_rbf_svc", "quantile"),
)


def _causal_features(bars: pd.DataFrame, baseline: np.ndarray | None = None) -> np.ndarray:
    required = ("open", "high", "low", "close", "volume")
    missing = sorted(set(required).difference(bars.columns))
    if missing:
        raise ValueError(f"advanced-ML features require OHLCV columns: {missing}")

    raw = bars.loc[:, required].apply(pd.to_numeric, errors="coerce").astype(float)
    if not np.isfinite(raw.to_numpy()).all():
        raise ValueError("advanced-ML features require finite OHLCV values")
    if (raw[["open", "high", "low", "close"]] <= 0.0).any().any():
        raise ValueError("advanced-ML features require positive prices")
    if (raw["volume"] < 0.0).any():
        raise ValueError("advanced-ML features cannot use negative volume")

    o, h, l, c, v = (raw[name] for name in required)
    previous_close = c.shift(1)
    returns = c.pct_change(fill_method=None)
    body = c / o - 1.0
    candle_range = (h - l) / previous_close.replace(0.0, np.nan)
    close_location = (c - l) / (h - l).replace(0.0, np.nan)
    upper_wick = (h - pd.concat([o, c], axis=1).max(axis=1)) / c
    lower_wick = (pd.concat([o, c], axis=1).min(axis=1) - l) / c
    log_volume = np.log1p(v)

    features: dict[str, pd.Series] = {
        "close_return_1": returns,
        "body_return": body,
        "gap_return": o / previous_close - 1.0,
        "range_fraction": candle_range,
        "close_location": close_location,
        "upper_wick_fraction": upper_wick,
        "lower_wick_fraction": lower_wick,
        "log_volume": log_volume,
        "log_volume_change": log_volume.diff(),
    }
    for window in (2, 3, 5, 8, 13, 21, 34, 55):
        min_periods = min(window, max(2, window // 2))
        features[f"momentum_{window}"] = c / c.shift(window) - 1.0
        features[f"return_mean_{window}"] = returns.rolling(window, min_periods=min_periods).mean()
        features[f"return_volatility_{window}"] = returns.rolling(window, min_periods=min_periods).std(ddof=1)
        features[f"direction_balance_{window}"] = np.sign(returns).rolling(window, min_periods=min_periods).mean()
        features[f"body_mean_{window}"] = body.rolling(window, min_periods=min_periods).mean()
        features[f"range_mean_{window}"] = candle_range.rolling(window, min_periods=min_periods).mean()
        vol_mean = log_volume.rolling(window, min_periods=min_periods).mean()
        vol_std = log_volume.rolling(window, min_periods=min_periods).std(ddof=1)
        features[f"volume_z_{window}"] = (log_volume - vol_mean) / vol_std.replace(0.0, np.nan)

    for fast, slow in ((3, 13), (5, 21), (8, 34)):
        features[f"moving_average_gap_{fast}_{slow}"] = (
            c.rolling(fast, min_periods=fast).mean()
            / c.rolling(slow, min_periods=slow).mean()
            - 1.0
        )

    if "timestamp" in bars.columns:
        ts = pd.to_datetime(bars["timestamp"], errors="coerce")
        if ts.isna().any() or not ts.is_monotonic_increasing:
            raise ValueError("advanced-ML timestamps must be valid and ascending")
        minute = (ts.dt.hour * 60 + ts.dt.minute).to_numpy(dtype=float)
        weekday = ts.dt.dayofweek.to_numpy(dtype=float)
        features["clock_sin"] = pd.Series(np.sin(2.0 * np.pi * minute / 1440.0), index=bars.index)
        features["clock_cos"] = pd.Series(np.cos(2.0 * np.pi * minute / 1440.0), index=bars.index)
        features["weekday_sin"] = pd.Series(np.sin(2.0 * np.pi * weekday / 7.0), index=bars.index)
        features["weekday_cos"] = pd.Series(np.cos(2.0 * np.pi * weekday / 7.0), index=bars.index)

    if baseline is not None:
        base = np.asarray(baseline, dtype=float).reshape(-1)
        if len(base) != len(bars) or not np.isin(base, (-1.0, 1.0)).all():
            raise ValueError("baseline feature must be one -1/+1 value per row")
        features["calculus_baseline_vote"] = pd.Series(base, index=bars.index)

    matrix = pd.DataFrame(features, index=bars.index).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return np.nan_to_num(matrix.to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def _build_estimator(spec: _ModelSpec, train_rows: int, seed: int = _ADVANCED_ML_SEED):
    name = spec.name
    if name == "logistic_l2_overregularized":
        model = LogisticRegression(C=0.0005, penalty="l2", max_iter=250, random_state=seed)
    elif name == "logistic_l1_sparse":
        model = LogisticRegression(C=0.015, penalty="l1", solver="liblinear", max_iter=250, random_state=seed)
    elif name == "ridge_high_penalty":
        model = RidgeClassifier(alpha=150.0)
    elif name == "linear_svc_tiny_margin":
        model = LinearSVC(C=0.0005, max_iter=3000, random_state=seed)
    elif name == "rbf_svc_low_c":
        model = SVC(C=0.025, gamma="scale", probability=False, random_state=seed)
    elif name == "knn_cosine_large_k":
        model = KNeighborsClassifier(
            n_neighbors=max(1, min(61, train_rows // 5)),
            weights="distance", metric="cosine", algorithm="brute",
        )
    elif name == "decision_stump":
        model = DecisionTreeClassifier(max_depth=1, min_samples_leaf=100, random_state=seed)
    elif name == "shallow_tree_large_leaf":
        model = DecisionTreeClassifier(max_depth=2, min_samples_leaf=180, min_samples_split=360, random_state=seed)
    elif name == "random_forest_stunted":
        model = RandomForestClassifier(
            n_estimators=23, max_depth=2, min_samples_leaf=120,
            max_features=0.35, bootstrap=True, random_state=seed, n_jobs=1,
        )
    elif name == "extra_trees_random_subspace":
        model = ExtraTreesClassifier(
            n_estimators=27, max_depth=3, min_samples_leaf=80,
            max_features=0.2, bootstrap=False, random_state=seed, n_jobs=1,
        )
    elif name == "hist_gradient_underfit":
        model = HistGradientBoostingClassifier(
            max_iter=7, max_leaf_nodes=3, min_samples_leaf=120,
            learning_rate=0.015, l2_regularization=120.0, random_state=seed,
        )
    elif name == "gaussian_nb_over_smoothed":
        model = GaussianNB(var_smoothing=0.15)
    elif name == "qda_heavy_regularization":
        model = QuadraticDiscriminantAnalysis(reg_param=0.97)
    elif name == "lda_auto_shrinkage":
        model = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    elif name == "mlp_bottleneck":
        model = MLPClassifier(
            hidden_layer_sizes=(3,), activation="tanh", alpha=12.0,
            learning_rate_init=0.0005, max_iter=35, random_state=seed,
        )
    elif name == "mlp_wide_short_training":
        model = MLPClassifier(
            hidden_layer_sizes=(48, 12), activation="relu", alpha=0.2,
            learning_rate_init=0.02, max_iter=12, random_state=seed,
        )
    elif name == "sgd_modified_huber":
        model = SGDClassifier(
            loss="modified_huber", alpha=0.5, max_iter=25,
            learning_rate="constant", eta0=0.0001, random_state=seed,
        )
    elif name == "passive_aggressive_tiny_step":
        # Current scikit-learn exposes the PA-I algorithm through SGDClassifier;
        # PassiveAggressiveClassifier is deprecated and scheduled for removal.
        model = SGDClassifier(
            loss="hinge",
            penalty=None,
            learning_rate="pa1",
            eta0=0.00002,
            max_iter=12,
            tol=None,
            random_state=seed,
        )
    elif name == "perceptron_early_stop":
        model = Perceptron(penalty="l2", alpha=25.0, max_iter=8, tol=None, random_state=seed)
    elif name == "adaboost_weak_stumps":
        model = AdaBoostClassifier(n_estimators=7, learning_rate=0.015, random_state=seed)
    elif name == "pca_logistic":
        return Pipeline([
            ("scale", StandardScaler()),
            ("pca", PCA(n_components=7, whiten=True, svd_solver="full")),
            ("model", LogisticRegression(C=0.02, max_iter=250, random_state=seed)),
        ])
    elif name == "quantile_rbf_svc":
        return Pipeline([
            ("scale", QuantileTransformer(
                n_quantiles=max(10, min(100, train_rows)),
                output_distribution="normal", random_state=seed,
            )),
            ("model", SVC(C=0.04, gamma="auto", probability=False, random_state=seed)),
        ])
    else:
        raise ValueError(f"unknown advanced-ML model: {name}")

    scaler = RobustScaler(quantile_range=(10.0, 90.0)) if spec.scale == "robust" else StandardScaler()
    return Pipeline([("scale", scaler), ("model", model)])


def _positive_probability(estimator, matrix: np.ndarray) -> np.ndarray:
    if hasattr(estimator, "predict_proba"):
        proba = np.asarray(estimator.predict_proba(matrix), dtype=float)
        classes = np.asarray(estimator.classes_)
        index = int(np.flatnonzero(classes == 1)[0]) if np.any(classes == 1) else proba.shape[1] - 1
        values = proba[:, index]
    elif hasattr(estimator, "decision_function"):
        margin = np.asarray(estimator.decision_function(matrix), dtype=float).reshape(-1)
        classes = np.asarray(estimator.classes_)
        if len(classes) == 2 and classes[1] != 1:
            margin = -margin
        values = 1.0 / (1.0 + np.exp(-np.clip(margin, -30.0, 30.0)))
    else:
        values = np.asarray(estimator.predict(matrix), dtype=float).reshape(-1)
        values = np.where(values == 1, 0.51, 0.49)
    return np.clip(np.nan_to_num(values, nan=0.5, posinf=1.0, neginf=0.0), 0.0, 1.0)


def _horizon_labels(target: np.ndarray, train_mask: np.ndarray, horizon: int):
    n = len(target)
    labels = np.full(n, np.nan, dtype=float)
    valid_source = np.arange(max(0, n - horizon + 1), dtype=int)
    target_rows = valid_source + horizon - 1
    labels[valid_source] = target[target_rows]
    label_in_train = np.zeros(n, dtype=bool)
    label_in_train[valid_source] = train_mask[target_rows]
    usable = train_mask & label_in_train & np.isfinite(labels) & np.isin(labels, (0.0, 1.0))
    return labels, usable


def _candidate_prediction(probability: np.ndarray, transform: str, baseline: np.ndarray):
    p = np.asarray(probability, dtype=float)
    direction = (p >= 0.5).astype(np.int8)
    confidence = np.abs(p - 0.5) * 2.0
    clipped_p = np.clip(p, 1e-8, 1.0 - 1e-8)
    entropy = -(clipped_p * np.log(clipped_p) + (1.0 - clipped_p) * np.log(1.0 - clipped_p)) / np.log(2.0)

    if transform == "argmax":
        output = direction
    elif transform == "underconfident_threshold_035":
        output = (p >= 0.35).astype(np.int8)
    elif transform == "overconfident_threshold_065":
        output = (p >= 0.65).astype(np.int8)
    elif transform == "confidence_reversal_020":
        output = direction.copy()
        output[confidence >= 0.20] = 1 - output[confidence >= 0.20]
    elif transform == "entropy_reversal_080":
        output = direction.copy()
        output[entropy >= 0.80] = 1 - output[entropy >= 0.80]
    elif transform == "prior_odds_x9":
        odds = clipped_p / np.clip(1.0 - p, 1e-8, 1.0)
        output = (odds * 9.0 >= 1.0).astype(np.int8)
    elif transform == "uncertainty_fallback":
        output = direction.copy()
        uncertain = confidence < 0.12
        output[uncertain] = (baseline[uncertain] > 0).astype(np.int8)
    else:
        raise ValueError(f"unknown probability transform: {transform}")
    return np.where(output > 0, 1, -1).astype(np.int8)


def _model_train_indices(
    train_mask: np.ndarray,
    usable_labels: np.ndarray,
    split_boundary: int | None,
    *,
    horizon: int = 1,
):
    """Keep both each feature row and its shifted label strictly before boundary."""
    indices = np.flatnonzero(train_mask & usable_labels)
    if split_boundary is not None:
        indices = indices[(indices < split_boundary) & (indices + horizon - 1 < split_boundary)]
    return indices


def _pool_probabilities(name: str, stack: np.ndarray, weights: np.ndarray, confidence_weights: np.ndarray):
    if name == "soft_vote_mean":
        return np.mean(stack, axis=1)
    if name == "soft_vote_median":
        return np.median(stack, axis=1)
    if name == "geometric_probability_pool":
        return np.exp(np.mean(np.log(np.clip(stack, 1e-6, 1.0)), axis=1))
    if name == "in_sample_accuracy_weighted_bma":
        return np.average(stack, axis=1, weights=weights)
    if name == "inverse_in_sample_accuracy_bma":
        return np.average(stack, axis=1, weights=1.0 / np.maximum(weights, 1e-6))
    if name == "confidence_weighted_bma":
        return np.average(stack, axis=1, weights=confidence_weights)
    if name == "anti_confidence_weighted_bma":
        return np.average(stack, axis=1, weights=1.0 / np.maximum(confidence_weights, 1e-6))
    if name == "hard_vote_fraction":
        return np.mean((stack >= 0.5).astype(float), axis=1)
    raise ValueError(f"unknown ensemble: {name}")


def apply_frozen_2023_worst_advanced_ml(bars: pd.DataFrame, target, selection_mask, baseline):
    """Select and freeze the worst advanced-ML expert using a historical mask."""
    y = np.asarray(target, dtype=float).reshape(-1)
    train_mask = np.asarray(selection_mask, dtype=bool).reshape(-1)
    base = np.asarray(baseline, dtype=float).reshape(-1)
    if not (len(y) == len(train_mask) == len(base) == len(bars)):
        raise ValueError("bars, target, selection_mask, and baseline lengths must match")
    if np.any(train_mask & (~np.isfinite(y) | ~np.isin(y, (-1.0, 1.0)))):
        raise ValueError("advanced-ML training labels must be finite -1/+1 on the selection mask")
    if not np.isin(base, (-1.0, 1.0)).all():
        raise ValueError("advanced-ML baseline must contain only -1/+1")
    train_rows = np.flatnonzero(train_mask)
    if len(train_rows) < 120:
        raise ValueError("advanced-ML selection needs at least 120 historical development rows")

    split_position = int(np.floor(len(train_rows) * 0.70))
    split_position = min(max(split_position, 60), len(train_rows) - 30)
    split_boundary = int(train_rows[split_position])
    dev_rows = train_rows[split_position:]
    x = _causal_features(bars, base)
    y_binary = np.where(y > 0, 1.0, 0.0)
    candidates: list[dict] = []
    dev_probability_map: dict[tuple[str, int], np.ndarray] = {}
    train_probability_map: dict[tuple[str, int], np.ndarray] = {}
    fit_rows_map: dict[tuple[str, int], np.ndarray] = {}
    specs = {spec.name: spec for spec in _MODEL_SPECS}
    fit_failures: list[str] = []

    for horizon in ADVANCED_ML_HORIZONS:
        horizon_y, usable = _horizon_labels(y_binary, train_mask, horizon)
        fit_rows = _model_train_indices(train_mask, usable, split_boundary, horizon=horizon)
        if len(fit_rows) < 60:
            continue
        valid_dev_rows = dev_rows[np.isfinite(y[dev_rows]) & np.isin(y[dev_rows], (-1.0, 1.0))]
        if len(valid_dev_rows) < 30:
            continue
        fit_labels = horizon_y[fit_rows].astype(np.int8)
        if len(np.unique(fit_labels)) < 2:
            continue
        for spec in _MODEL_SPECS:
            try:
                estimator = _build_estimator(spec, len(fit_rows))
                active_fit_rows = fit_rows
                fit_cap = (
                    _KERNEL_FIT_ROW_CAP
                    if spec.name in {"knn_cosine_large_k", "rbf_svc_low_c", "quantile_rbf_svc"}
                    else _MODEL_FIT_ROW_CAP
                )
                if len(active_fit_rows) > fit_cap:
                    active_fit_rows = active_fit_rows[
                        np.linspace(0, len(active_fit_rows) - 1, fit_cap, dtype=int)
                    ]
                estimator.fit(x[active_fit_rows], horizon_y[active_fit_rows].astype(np.int8))
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    dev_p = _positive_probability(estimator, x[valid_dev_rows])
                    train_p = _positive_probability(estimator, x[active_fit_rows])
                key = (spec.name, horizon)
                dev_probability_map[key] = dev_p
                train_probability_map[key] = train_p
                fit_rows_map[key] = active_fit_rows
                train_accuracy = float(np.mean(
                    (train_p >= 0.5).astype(np.int8) == horizon_y[active_fit_rows].astype(np.int8)
                ))
                for transform in ADVANCED_ML_TRANSFORMS:
                    pred = _candidate_prediction(dev_p, transform, base[valid_dev_rows])
                    score = float(accuracy_score(y[valid_dev_rows].astype(np.int8), pred))
                    candidates.append({
                        "key": f"model:{spec.name}:h{horizon}:{transform}",
                        "kind": "model", "model": spec.name, "horizon": horizon,
                        "transform": transform, "accuracy": score,
                        "fit_accuracy": train_accuracy,
                    })
            except Exception as exc:
                fit_failures.append(f"{spec.name}/h{horizon}: {type(exc).__name__}: {exc}")

    ensemble_names = (
        "soft_vote_mean", "soft_vote_median", "geometric_probability_pool",
        "in_sample_accuracy_weighted_bma", "inverse_in_sample_accuracy_bma",
        "confidence_weighted_bma", "anti_confidence_weighted_bma", "hard_vote_fraction",
    )
    for horizon in ADVANCED_ML_HORIZONS:
        keys = [key for key in dev_probability_map if key[1] == horizon]
        if len(keys) < 4:
            continue
        dev_stack = np.column_stack([dev_probability_map[key] for key in keys])
        train_accuracy = np.array([
            float(np.mean(
                (train_probability_map[key] >= 0.5).astype(np.int8)
                == _horizon_labels(y_binary, train_mask, horizon)[0][fit_rows_map[key]].astype(np.int8)
            ))
            for key in keys
        ])
        weights = np.exp(np.clip(8.0 * (train_accuracy - 0.5), -8.0, 8.0))
        confidence_weights = np.array([
            max(1e-6, float(np.mean(np.abs(train_probability_map[key] - 0.5))))
            for key in keys
        ])
        for ensemble_name in ensemble_names:
            probability = _pool_probabilities(ensemble_name, dev_stack, weights, confidence_weights)
            for transform in ADVANCED_ML_TRANSFORMS:
                pred = _candidate_prediction(probability, transform, base[valid_dev_rows])
                score = float(accuracy_score(y[valid_dev_rows].astype(np.int8), pred))
                candidates.append({
                    "key": f"ensemble:{ensemble_name}:h{horizon}:{transform}",
                    "kind": "ensemble", "ensemble": ensemble_name, "horizon": horizon,
                    "transform": transform, "accuracy": score,
                })

    if not candidates:
        raise RuntimeError(
            "advanced-ML catalogue produced no usable candidates; "
            f"fit failures: {fit_failures[:5]}"
        )
    selected = min(candidates, key=lambda item: (item["accuracy"], item["key"]))
    selected_horizon = int(selected["horizon"])
    horizon_y, usable_full = _horizon_labels(y_binary, train_mask, selected_horizon)
    full_fit_rows = np.flatnonzero(train_mask & usable_full)
    if len(full_fit_rows) < 60 or len(np.unique(horizon_y[full_fit_rows])) < 2:
        raise RuntimeError("selected advanced-ML candidate has insufficient full-development labels")

    prediction_rows = np.flatnonzero(np.arange(len(bars)) > int(train_rows[-1]))

    if selected["kind"] == "model":
        selected_spec = specs[selected["model"]]
        final_estimator = _build_estimator(selected_spec, len(full_fit_rows))
        final_rows = full_fit_rows
        final_cap = (
            _KERNEL_FIT_ROW_CAP
            if selected_spec.name in {"knn_cosine_large_k", "rbf_svc_low_c", "quantile_rbf_svc"}
            else _MODEL_FIT_ROW_CAP
        )
        if len(final_rows) > final_cap:
            final_rows = final_rows[np.linspace(0, len(final_rows) - 1, final_cap, dtype=int)]
        final_estimator.fit(x[final_rows], horizon_y[final_rows].astype(np.int8))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            final_probability = _positive_probability(final_estimator, x[prediction_rows])
    else:
        keys = [key for key in dev_probability_map if key[1] == selected_horizon]
        final_probabilities = []
        final_train_probabilities = []
        final_weights = []
        for key in keys:
            spec = specs[key[0]]
            estimator = _build_estimator(spec, len(full_fit_rows))
            refit_rows = full_fit_rows
            refit_cap = (
                _KERNEL_FIT_ROW_CAP
                if spec.name in {"knn_cosine_large_k", "rbf_svc_low_c", "quantile_rbf_svc"}
                else _MODEL_FIT_ROW_CAP
            )
            if len(refit_rows) > refit_cap:
                refit_rows = refit_rows[np.linspace(0, len(refit_rows) - 1, refit_cap, dtype=int)]
            try:
                estimator.fit(x[refit_rows], horizon_y[refit_rows].astype(np.int8))
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    final_probabilities.append(_positive_probability(estimator, x[prediction_rows]))
                    final_train_probabilities.append(_positive_probability(estimator, x[refit_rows]))
                final_weights.append(float(np.mean(
                    (final_train_probabilities[-1] >= 0.5).astype(np.int8)
                    == horizon_y[refit_rows].astype(np.int8)
                )))
            except Exception:
                continue
        if len(final_probabilities) < 4:
            raise RuntimeError("selected advanced-ML ensemble could not refit four models")
        final_stack = np.column_stack(final_probabilities)
        weights = np.exp(np.clip(8.0 * (np.asarray(final_weights) - 0.5), -8.0, 8.0))
        confidence_weights = np.array([
            max(1e-6, float(np.mean(np.abs(values - 0.5))))
            for values in final_train_probabilities
        ])
        final_probability = _pool_probabilities(
            selected["ensemble"], final_stack, weights, confidence_weights
        )

    prediction = -base.copy()
    prediction[prediction_rows] = _candidate_prediction(
        final_probability, selected["transform"], base[prediction_rows]
    )
    diagnostics = {
        "catalogue": "advanced_ml_model_intelligence",
        "candidate_count": int(len(candidates)),
        "model_family_count": int(len(_MODEL_SPECS)),
        "model_fit_row_cap": int(_MODEL_FIT_ROW_CAP),
        "kernel_fit_row_cap": int(_KERNEL_FIT_ROW_CAP),
        "horizons": list(ADVANCED_ML_HORIZONS),
        "probability_transforms": list(ADVANCED_ML_TRANSFORMS),
        "ensemble_methods": list(ensemble_names),
        "selected_candidate": selected["key"],
        "selected_kind": selected["kind"],
        "selected_model": selected.get("model"),
        "selected_ensemble": selected.get("ensemble"),
        "selected_horizon": selected_horizon,
        "selected_transform": selected["transform"],
        "development_slice_accuracy": float(selected["accuracy"]),
        "development_fit_rows": int(len(full_fit_rows)),
        "development_selection_rows": int(len(dev_rows)),
        "model_fit_failures": fit_failures[:30],
        "model_fit_failure_count": int(len(fit_failures)),
        "development_start_index": int(train_rows[0]),
        "development_end_index": int(train_rows[-1]),
        "selection_boundary_index": int(split_boundary),
        "test_labels_used_for_fit_or_selection": False,
        "full_coverage": bool(np.isin(prediction, (-1, 1)).all()),
        "intentional_failure_modes": [
            "1/3/8-step horizon mismatch against the unchanged one-bar benchmark",
            "over-regularized/underfit linear, tree, kernel, and neural models",
            "sparse large-k cosine nearest-neighbour classification",
            "misused Gaussian, QDA, and LDA assumptions",
            "bottleneck and short-training MLP variants",
            "miscalibrated thresholds, confidence reversal, and entropy misuse",
            "resubstitution-weighted Bayesian-style model averaging",
            "soft/median/geometric pooling of correlated experts",
        ],
    }
    return prediction.astype(np.int8), diagnostics
