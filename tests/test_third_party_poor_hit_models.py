import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("statsmodels")
pytest.importorskip("xgboost")

from reverse.worst_predictor.third_party_poor_hit_models import (
    fit_arima_causal,
    fit_lagged_linear,
    fit_torch_forecaster,
    lag_windows,
)


def test_lag_windows_are_trailing_and_row_aligned():
    values = np.arange(8, dtype=float)
    result = lag_windows(values, 3)
    assert result.shape == (8, 3, 1)
    assert np.isnan(result[0]).all()
    np.testing.assert_array_equal(result[2, :, 0], [0.0, 1.0, 2.0])
    np.testing.assert_array_equal(result[7, :, 0], [5.0, 6.0, 7.0])


def test_lagged_linear_fits_only_development_targets():
    rng = np.random.default_rng(7)
    realized = rng.normal(0.0, 0.01, 500)
    target = np.roll(realized, -1)
    target[-1] = np.nan
    eligible = np.ones(500, dtype=bool)
    a = fit_lagged_linear(realized, target, eligible, 300, lookback=12)
    changed = target.copy()
    changed[300:] = 1_000.0
    b = fit_lagged_linear(realized, changed, eligible, 300, lookback=12)
    np.testing.assert_allclose(a[300:], b[300:], rtol=0, atol=1e-12, equal_nan=True)


def test_arima_first_forecast_does_not_depend_on_future_observations():
    rng = np.random.default_rng(8)
    realized = rng.normal(0.0, 0.002, 500)
    changed = realized.copy()
    changed[300:] += 0.05
    a = fit_arima_causal(realized, 300, (1, 1, 0))
    b = fit_arima_causal(changed, 300, (1, 1, 0))
    assert np.isfinite(a[299])
    assert np.isfinite(b[299])
    assert abs(a[299] - b[299]) < 1e-10


def test_gru_adapter_emits_finite_predictions_with_fixed_training_split():
    rng = np.random.default_rng(9)
    n, lookback, features = 900, 8, 3
    seq = rng.normal(size=(n, lookback, features)).astype(np.float32)
    target = rng.normal(0.0, 0.01, n).astype(np.float32)
    eligible = np.ones(n, dtype=bool)
    eligible[-1] = False
    pred = fit_torch_forecaster(
        "gru", seq, target, eligible, 600, seed=11, epochs=2, batch_size=128
    )
    assert np.isfinite(pred[lookback - 1 :]).all()
    assert np.isnan(pred[: lookback - 1]).all()
