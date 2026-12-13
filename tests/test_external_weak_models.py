from __future__ import annotations

import numpy as np
import pandas as pd

from reverse.worst_predictor.external_weak_models import (
    external_weak_model_specs,
    source_style_ohlcv_features,
)


def _bars(n: int = 900, seed: int = 20261208) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    returns = rng.normal(0.0, 0.001, n)
    close = 1000.0 * np.exp(np.cumsum(returns))
    open_ = np.r_[close[0], close[:-1]] * np.exp(rng.normal(0.0, 0.0002, n))
    spread = rng.uniform(0.0002, 0.0010, n)
    high = np.maximum(open_, close) * (1.0 + spread)
    low = np.minimum(open_, close) * (1.0 - spread)
    volume = rng.lognormal(mean=8.0, sigma=0.45, size=n)
    return pd.DataFrame({
        "timestamp": pd.date_range("2025-01-02 02:00:00", periods=n, freq="5min"),
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "volume": volume,
    })


def test_source_style_features_are_aligned_and_finite_after_warmup():
    bars = _bars()
    features = source_style_ohlcv_features(bars)
    assert len(features) == len(bars)
    assert len(features.columns) >= 25
    assert features.index.equals(bars.index)
    assert features.notna().sum().max() == len(bars)
    assert features.notna().sum().min() > len(bars) - 100


def test_source_style_features_are_prefix_causal():
    bars = _bars()
    cutoff = 600
    baseline = source_style_ohlcv_features(bars)
    changed = bars.copy()
    changed.loc[cutoff:, ["open", "high", "low", "close"]] *= 1.03
    changed.loc[cutoff:, "volume"] *= 2.0
    mutated = source_style_ohlcv_features(changed)
    np.testing.assert_allclose(
        baseline.iloc[:cutoff].to_numpy(),
        mutated.iloc[:cutoff].to_numpy(),
        equal_nan=True,
        rtol=0.0,
        atol=0.0,
    )


def test_source_style_features_reject_invalid_input():
    bars = _bars(n=100)
    invalid = bars.copy()
    invalid.loc[20, "high"] = invalid.loc[20, "low"] - 1.0
    try:
        source_style_ohlcv_features(invalid)
    except ValueError:
        pass
    else:
        raise AssertionError("invalid OHLC should be rejected")


def test_external_weak_model_specs_are_fixed_and_named():
    models = external_weak_model_specs()
    assert {
        "MADDHHAVV_random_forest_regressor",
        "MADDHHAVV_linear_regression",
        "MADDHHAVV_decision_tree_regressor",
        "MADDHHAVV_knn_regressor",
        "RIDGE_price_volume_regressor",
        "PACIFIK_AR1_return_persistence",
    }.issubset(models)



def test_all_external_models_fit_and_return_finite_predictions():
    from reverse.worst_predictor.external_weak_models import (
        fit_external_model,
        predict_external_model,
    )

    bars = _bars(n=900)
    features = source_style_ohlcv_features(bars)
    matrix = features.to_numpy(dtype=float)
    valid = np.isfinite(matrix).all(axis=1)
    x = matrix[valid]
    rng = np.random.default_rng(20261208)
    y = 0.001 * rng.normal(size=len(x))
    split = int(len(x) * 0.70)
    x_train, y_train = x[:split], y[:split]
    x_eval = x[split:]
    names = list(features.columns)

    for name, model in external_weak_model_specs().items():
        fitted, special_column = fit_external_model(
            name,
            model,
            x_train,
            y_train,
            feature_names=names,
        )
        predictions = predict_external_model(
            name,
            fitted,
            x_eval,
            ar1_column=special_column[0] if special_column else None,
        )
        assert len(predictions) == len(x_eval)
        assert np.isfinite(predictions).all()



def test_stationary_bootstrap_reports_accuracy_interval_with_sparse_eligibility():
    from reverse.worst_predictor.external_weak_models import stationary_block_accuracy_ci

    n = 1200
    eligible = np.ones(n, dtype=bool)
    eligible[::9] = False  # retain non-eligible timestamps inside bootstrap blocks
    target = np.where(np.arange(n) % 5 < 2, 1.0, -1.0)
    signal = np.ones(n, dtype=float)
    row_mask = np.ones(n, dtype=bool)

    result = stationary_block_accuracy_ci(
        signal,
        target,
        eligible,
        row_mask,
        seed=20261208,
        replicates=200,
        expected_block_length=25,
    )
    assert result["replicates"] >= 100
    assert result["lower"] is not None
    assert result["upper"] is not None
    assert 0.0 <= result["lower"] <= result["upper"] <= 1.0


def test_full_coverage_metric_winners_select_lowest_combined_candidate():
    from reverse.worst_predictor.external_weak_models import (
        FULL_COVERAGE_DIRECTIONAL_METRICS,
        select_lowest_full_coverage_candidates,
    )

    results = [
        {
            "model_id": "higher",
            "holdout_early": {
                "signals": 100, "eligible_outcomes": 100,
                "correct": 52, "coverage": 1.0,
            },
            "holdout_late": {
                "signals": 100, "eligible_outcomes": 100,
                "correct": 51, "coverage": 1.0,
            },
        },
        {
            "model_id": "lowest",
            "holdout_early": {
                "signals": 100, "eligible_outcomes": 100,
                "correct": 48, "coverage": 1.0,
            },
            "holdout_late": {
                "signals": 100, "eligible_outcomes": 100,
                "correct": 49, "coverage": 1.0,
            },
        },
    ]
    winners = select_lowest_full_coverage_candidates(results)
    assert set(winners) == set(FULL_COVERAGE_DIRECTIONAL_METRICS)
    assert {item["model_id"] for item in winners.values()} == {"lowest"}
    assert {item["accuracy"] for item in winners.values()} == {0.485}


def test_full_coverage_metric_winner_rejects_abstaining_candidate():
    from reverse.worst_predictor.external_weak_models import (
        select_lowest_full_coverage_candidates,
    )

    results = [{
        "model_id": "abstaining",
        "holdout_early": {
            "signals": 90, "eligible_outcomes": 100,
            "correct": 40, "coverage": 0.9,
        },
        "holdout_late": {
            "signals": 100, "eligible_outcomes": 100,
            "correct": 45, "coverage": 1.0,
        },
    }]
    try:
        select_lowest_full_coverage_candidates(results)
    except ValueError as exc:
        assert "100% coverage" in str(exc)
    else:
        raise AssertionError("partial-coverage candidates must be rejected")
