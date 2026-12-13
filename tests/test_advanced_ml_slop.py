from __future__ import annotations

import numpy as np
import pandas as pd

from reverse.worst_predictor import advanced_ml_slop as ml


def _bars(n: int = 420) -> pd.DataFrame:
    rng = np.random.default_rng(20261211)
    close = 1000.0 + np.cumsum(rng.normal(0.0, 1.7, n))
    open_ = close + rng.normal(0.0, 0.7, n)
    high = np.maximum(open_, close) + rng.uniform(0.05, 0.9, n)
    low = np.minimum(open_, close) - rng.uniform(0.05, 0.9, n)
    volume = rng.lognormal(mean=6.0, sigma=0.6, size=n)
    return pd.DataFrame({
        "timestamp": pd.date_range("2023-01-03 09:00", periods=n, freq="5min"),
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "volume": volume,
    })


def test_advanced_ml_features_do_not_depend_on_future_rows() -> None:
    bars = _bars()
    baseline = np.where(bars["close"] >= bars["open"], 1, -1).astype(np.int8)
    original = ml._causal_features(bars, baseline)

    changed = bars.copy()
    changed.loc[300:, ["open", "high", "low", "close"]] *= 1.04
    changed.loc[300:, "volume"] *= 2.0
    changed_baseline = baseline.copy()
    changed_baseline[300:] *= -1
    mutated = ml._causal_features(changed, changed_baseline)

    np.testing.assert_array_equal(original[:300], mutated[:300])


def test_horizon_labels_never_cross_the_development_boundary() -> None:
    target = np.array([0, 1, 1, 0, 1, 0, 1, 0], dtype=float)
    train_mask = np.array([True] * 6 + [False] * 2)
    labels, usable = ml._horizon_labels(target, train_mask, horizon=3)

    np.testing.assert_array_equal(labels[:6], target[2:8])
    np.testing.assert_array_equal(usable, [True, True, True, True, False, False, False, False])


def test_training_rows_purge_shifted_labels_at_inner_selection_boundary() -> None:
    mask = np.ones(12, dtype=bool)
    usable = np.ones(12, dtype=bool)
    fit_rows = ml._model_train_indices(mask, usable, split_boundary=7, horizon=3)

    np.testing.assert_array_equal(fit_rows, np.array([0, 1, 2, 3, 4]))
    assert np.all(fit_rows + 2 < 7)


def test_probability_pooling_methods_return_finite_probabilities() -> None:
    stack = np.array([
        [0.1, 0.2, 0.8, 0.9],
        [0.6, 0.4, 0.7, 0.3],
        [0.5, 0.5, 0.5, 0.5],
    ], dtype=float)
    weights = np.array([0.5, 0.8, 1.2, 1.5], dtype=float)
    confidence_weights = np.array([0.1, 0.2, 0.3, 0.4], dtype=float)
    names = (
        "soft_vote_mean", "soft_vote_median", "geometric_probability_pool",
        "in_sample_accuracy_weighted_bma", "inverse_in_sample_accuracy_bma",
        "confidence_weighted_bma", "anti_confidence_weighted_bma", "hard_vote_fraction",
    )
    for name in names:
        result = ml._pool_probabilities(name, stack, weights, confidence_weights)
        assert result.shape == (len(stack),)
        assert np.isfinite(result).all()
        assert ((result >= 0.0) & (result <= 1.0)).all()


def test_frozen_advanced_ml_selection_ignores_post_development_labels(monkeypatch) -> None:
    bars = _bars()
    rng = np.random.default_rng(20261212)
    target = rng.choice([-1.0, 1.0], size=len(bars))
    selection_mask = np.arange(len(bars)) < 320
    baseline = np.where(bars["close"].to_numpy() >= bars["open"].to_numpy(), 1, -1).astype(np.int8)

    # Keep this unit test fast while still exercising multiple model families,
    # horizon alignment, ensemble pooling, model refitting, and frozen output.
    monkeypatch.setattr(ml, "_MODEL_SPECS", ml._MODEL_SPECS[:4])
    monkeypatch.setattr(ml, "ADVANCED_ML_HORIZONS", (1, 3))

    first_prediction, first_diagnostics = ml.apply_frozen_2023_worst_advanced_ml(
        bars, target, selection_mask, baseline
    )
    changed_target = target.copy()
    changed_target[320:] *= -1.0
    second_prediction, second_diagnostics = ml.apply_frozen_2023_worst_advanced_ml(
        bars, changed_target, selection_mask, baseline
    )

    np.testing.assert_array_equal(first_prediction, second_prediction)
    assert first_diagnostics["selected_candidate"] == second_diagnostics["selected_candidate"]
    # Some estimators may be unavailable or reject this deliberately tiny
    # synthetic sample under a particular scikit-learn release. The minimum
    # verifies that model forecasts and all seven transforms were evaluated.
    assert first_diagnostics["candidate_count"] >= 28
    assert first_diagnostics["model_family_count"] == 4
    assert first_diagnostics["test_labels_used_for_fit_or_selection"] is False
    assert first_diagnostics["full_coverage"] is True
    assert np.isin(first_prediction, (-1, 1)).all()
