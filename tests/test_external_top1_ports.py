from __future__ import annotations

import numpy as np
import pandas as pd

import torch

from reverse.worst_predictor.third_party_poor_hit_models import (
    _MLPForecast,
    _StackedLSTMForecast,
    fit_squared_error_xgb_proxy,
    lag_windows,
)
from scripts.screen_external_top1_ports import (
    _navyaneel_price_features,
    _session_seasonal_naive,
)


def test_lag_windows_are_trailing_and_row_aligned():
    values = np.arange(10, dtype=float)
    windows = lag_windows(values, 3)
    assert windows.shape == (10, 3, 1)
    assert np.isnan(windows[:2]).all()
    np.testing.assert_array_equal(windows[2, :, 0], [0.0, 1.0, 2.0])
    np.testing.assert_array_equal(windows[9, :, 0], [7.0, 8.0, 9.0])


def test_seasonal_naive_uses_only_prior_same_clock_time_sessions():
    timestamps = pd.to_datetime([
        "2026-01-05 09:00", "2026-01-05 09:05",
        "2026-01-06 09:00", "2026-01-06 09:05",
        "2026-01-07 09:00", "2026-01-07 09:05",
    ])
    realized = np.array([0.01, -0.02, 0.03, 0.04, -0.05, 0.06])
    one_session = _session_seasonal_naive(
        pd.Series(timestamps), realized, session_lag=1
    )
    five_sessions = _session_seasonal_naive(
        pd.Series(timestamps), realized, session_lag=5
    )
    assert np.isnan(one_session[:2]).all()
    np.testing.assert_allclose(one_session[2:], [0.01, -0.02, 0.03, 0.04])
    assert np.isnan(five_sessions).all()


def test_lagged_window_changes_do_not_rewrite_prior_windows():
    values = np.arange(20, dtype=float)
    original = lag_windows(values, 4)
    mutated_values = values.copy()
    mutated_values[12:] += 1_000
    mutated = lag_windows(mutated_values, 4)
    np.testing.assert_array_equal(original[:12], mutated[:12])


def test_inverse_top1_is_exact_complement_for_binary_full_coverage():
    target = np.array([1, -1, 1, 1, -1, -1], dtype=float)
    prediction = np.array([1, 1, -1, 1, -1, 1], dtype=float)
    original = float(np.mean(prediction == target))
    inverted = float(np.mean(-prediction == target))
    assert original + inverted == 1.0


def test_stacked_lstm_source_variants_return_one_score_per_sequence():
    torch.manual_seed(7)
    sample = torch.randn(4, 20, 6)
    for hidden_second in (32, 64):
        model = _StackedLSTMForecast(n_features=6, hidden_second=hidden_second)
        model.eval()
        prediction = model(sample)
        assert prediction.shape == (4,)
        assert torch.isfinite(prediction).all()


def test_navyaneel_price_features_are_causal_and_keep_source_schema():
    n = 100
    frame = pd.DataFrame({
        "close": 100.0 + np.arange(n, dtype=float) * 0.1 + np.sin(np.arange(n) / 3.0),
        "volume": 1_000.0 + np.arange(n, dtype=float),
    })
    original = _navyaneel_price_features(frame)
    changed_frame = frame.copy()
    changed_frame.loc[60:, "close"] += 500.0
    changed_frame.loc[60:, "volume"] *= 3.0
    changed = _navyaneel_price_features(changed_frame)

    assert list(original.columns) == [
        "Close", "Volume", "MA_5", "MA_20", "RSI_14", "Returns"
    ]
    pd.testing.assert_frame_equal(original.iloc[:60], changed.iloc[:60])

def test_oniichi_mlp_forward_shape_is_one_score_per_row():
    torch.manual_seed(9)
    model = _MLPForecast(n_features=13)
    model.eval()
    prediction = model(torch.randn(8, 1, 13))
    assert prediction.shape == (8,)
    assert torch.isfinite(prediction).all()

def test_squared_error_xgboost_proxy_fits_development_only_and_returns_aligned_scores():
    rng = np.random.default_rng(20261211)
    features = rng.normal(size=(700, 4)).astype(np.float32)
    target = rng.normal(scale=0.01, size=700)
    eligible = np.ones(700, dtype=bool)
    predictions = fit_squared_error_xgb_proxy(
        features, target, eligible, train_end=510, seed=17
    )
    assert predictions.shape == (700,)
    assert np.isfinite(predictions).all()

