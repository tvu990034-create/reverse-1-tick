from __future__ import annotations

"""Causal adapters for external models with poor published directional scores.

These are model-family ports, not claims that their source-market results
transfer to VN30F1M. All models forecast the canonical next-bar open-to-close
return using information available at the current bar close.
"""

import numpy as np
import torch
from torch import nn
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.arima.model import ARIMA
from xgboost import XGBRegressor


def lag_windows(values: np.ndarray, lookback: int) -> np.ndarray:
    """Return a row-aligned trailing window ending at each row."""
    array = np.asarray(values, dtype=np.float32)
    if array.ndim == 1:
        array = array[:, None]
    if array.ndim != 2 or lookback < 1:
        raise ValueError("values must be 1D/2D and lookback must be positive")
    out = np.full((len(array), lookback, array.shape[1]), np.nan, dtype=np.float32)
    for end in range(lookback - 1, len(array)):
        out[end] = array[end - lookback + 1 : end + 1]
    return out


def fit_lagged_linear(
    realized_oc: np.ndarray,
    target: np.ndarray,
    eligible: np.ndarray,
    train_end: int,
    lookback: int = 30,
) -> np.ndarray:
    """Gurtejbali-style linear regression on a trailing price-return window."""
    realized = np.asarray(realized_oc, dtype=float)
    y = np.asarray(target, dtype=float)
    ok = np.asarray(eligible, dtype=bool)
    if not (len(realized) == len(y) == len(ok)):
        raise ValueError("realized, target and eligibility must align")
    windows = lag_windows(realized, lookback)
    ids = np.arange(len(y))
    train = ids[(ids < train_end - 1) & ok & np.isfinite(y)]
    train = train[np.isfinite(windows[train]).all(axis=(1, 2))]
    if len(train) < 100:
        raise ValueError("insufficient rows to fit lagged linear regression")
    model = LinearRegression()
    model.fit(windows[train, :, 0], y[train])
    valid = ids[(ids >= lookback - 1) & np.isfinite(windows).all(axis=(1, 2))]
    pred = np.full(len(y), np.nan, dtype=float)
    pred[valid] = model.predict(windows[valid, :, 0])
    return pred


class _GRUForecast(nn.Module):
    def __init__(self, n_features: int, hidden: int = 24):
        super().__init__()
        self.gru = nn.GRU(n_features, hidden, batch_first=True)
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, 1))

    def forward(self, x):
        output, _ = self.gru(x)
        return self.head(output[:, -1]).squeeze(-1)


class _PatchTSTForecast(nn.Module):
    """Small patch-token transformer, adapted to a scalar next-return target."""

    def __init__(self, n_features: int, lookback: int, patch_size: int = 4, d_model: int = 32):
        super().__init__()
        if lookback % patch_size:
            raise ValueError("lookback must be divisible by patch_size")
        self.patch_size = patch_size
        n_patches = lookback // patch_size
        self.projection = nn.Linear(patch_size * n_features, d_model)
        self.position = nn.Parameter(torch.zeros(1, n_patches, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=64,
            dropout=0.10, batch_first=True, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=1)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))

    def forward(self, x):
        batch, steps, features = x.shape
        patches = x.reshape(batch, steps // self.patch_size, self.patch_size * features)
        tokens = self.projection(patches) + self.position
        encoded = self.encoder(tokens)
        return self.head(encoded.mean(dim=1)).squeeze(-1)


class _MLPForecast(nn.Module):
    """Small dense return forecaster inspired by the Oniichi gold benchmark."""

    def __init__(self, n_features: int):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Linear(n_features, 64),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.network(x).squeeze(-1)


class _StackedLSTMForecast(nn.Module):
    """Stacked LSTM forecaster modeled on published small-market forecasting projects."""

    def __init__(self, n_features: int, hidden_second: int = 32):
        super().__init__()
        self.lstm_1 = nn.LSTM(n_features, 64, batch_first=True)
        self.dropout_1 = nn.Dropout(0.20)
        self.lstm_2 = nn.LSTM(64, hidden_second, batch_first=True)
        self.dropout_2 = nn.Dropout(0.20)
        self.head = nn.Sequential(
            nn.Linear(hidden_second, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        sequence, _ = self.lstm_1(x)
        sequence = self.dropout_1(sequence)
        sequence, _ = self.lstm_2(sequence)
        final_state = self.dropout_2(sequence[:, -1, :])
        return self.head(final_state).squeeze(-1)


class _NBeatsLite(nn.Module):
    """Compact fully-connected residual forecaster inspired by N-BEATS."""

    def __init__(self, lookback: int, hidden: int = 64):
        super().__init__()
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.Linear(lookback, hidden), nn.ReLU(),
                nn.Linear(hidden, hidden), nn.ReLU(),
                nn.Linear(hidden, lookback + 1),
            )
            for _ in range(2)
        ])

    def forward(self, x):
        residual = x.reshape(x.shape[0], -1)
        forecast = torch.zeros((x.shape[0], 1), device=x.device)
        for block in self.blocks:
            theta = block(residual)
            backcast = theta[:, :-1]
            forecast = forecast + theta[:, -1:]
            residual = residual - backcast
        return forecast.squeeze(-1)


def fit_torch_forecaster(
    kind: str,
    sequences: np.ndarray,
    target: np.ndarray,
    eligible: np.ndarray,
    train_end: int,
    *,
    seed: int = 20261210,
    epochs: int = 10,
    batch_size: int = 512,
) -> np.ndarray:
    """Fit a fixed-seed neural model on the first chronological 60% only."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(2)

    seq = np.asarray(sequences, dtype=np.float32)
    y = np.asarray(target, dtype=np.float32)
    ok = np.asarray(eligible, dtype=bool)
    if seq.ndim != 3 or len(seq) != len(y) or len(ok) != len(y):
        raise ValueError("sequence, target and eligibility shapes must align")
    lookback, n_features = seq.shape[1:]
    if not np.isfinite(seq).all():
        raise ValueError("neural input sequences must be finite")

    rows = np.arange(len(y))
    train = rows[(rows < train_end - 1) & ok & np.isfinite(y)]
    train = train[train >= lookback - 1]
    valid = rows[(rows >= lookback - 1) & np.isfinite(seq).all(axis=(1, 2))]
    if len(train) < 500 or len(valid) == 0:
        raise ValueError("insufficient usable rows for neural model")

    x_train = torch.from_numpy(seq[train])
    y_scale = float(np.std(y[train]))
    if not np.isfinite(y_scale) or y_scale <= 1e-12:
        y_scale = 1.0
    y_train = torch.from_numpy(y[train] / y_scale)

    if kind == "gru":
        model = _GRUForecast(n_features)
    elif kind == "patchtst":
        model = _PatchTSTForecast(n_features, lookback)
    elif kind == "nbeats":
        if n_features != 1:
            raise ValueError("N-BEATS adapter expects one realized-return channel")
        model = _NBeatsLite(lookback)
    elif kind == "oniichi_mlp":
        if lookback != 1:
            raise ValueError("Oniichi-style MLP adapter expects one feature row")
        model = _MLPForecast(n_features)
    elif kind == "navyaneel_lstm":
        model = _StackedLSTMForecast(n_features, hidden_second=64)
    elif kind == "mrrogue_lstm":
        model = _StackedLSTMForecast(n_features, hidden_second=32)
    else:
        raise ValueError(f"unknown neural model kind: {kind}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    model.train()
    for _ in range(epochs):
        order = torch.randperm(len(train))
        for start in range(0, len(order), batch_size):
            batch = order[start : start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            prediction = model(x_train[batch])
            loss = loss_fn(prediction, y_train[batch])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

    model.eval()
    pred = np.full(len(y), np.nan, dtype=float)
    with torch.no_grad():
        for start in range(0, len(valid), batch_size):
            batch_rows = valid[start : start + batch_size]
            batch = torch.from_numpy(seq[batch_rows])
            out = model(batch).cpu().numpy().astype(float) * y_scale
            pred[batch_rows] = out
    return pred


def fit_squared_error_xgb_proxy(
    features: np.ndarray,
    target: np.ndarray,
    eligible: np.ndarray,
    train_end: int,
    *,
    seed: int = 20261210,
) -> np.ndarray:
    """Fixed source-config XGBoost proxy for the macro-finance study.

    This deliberately uses OHLCV-only features because the source's FRED macro
    release history is not present in the VN30F1M repository. It is not an exact
    reproduction of the source's monthly macro feature model.
    """
    x = np.asarray(features, dtype=np.float32)
    y = np.asarray(target, dtype=float)
    ok = np.asarray(eligible, dtype=bool)
    rows = np.arange(len(y))
    finite = np.isfinite(x).all(axis=1)
    train = rows[(rows < train_end - 1) & ok & np.isfinite(y) & finite]
    valid = rows[finite]
    if len(train) < 500:
        raise ValueError("insufficient rows to fit squared-error XGBoost proxy")
    model = XGBRegressor(
        objective="reg:squarederror",
        n_estimators=300,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        n_jobs=2,
        random_state=seed,
        verbosity=0,
    )
    model.fit(x[train], y[train], verbose=False)
    pred = np.full(len(y), np.nan, dtype=float)
    pred[valid] = model.predict(x[valid]).astype(float)
    return pred


def fit_huber_xgb(
    features: np.ndarray,
    target: np.ndarray,
    eligible: np.ndarray,
    train_end: int,
    *,
    seed: int = 20261210,
) -> np.ndarray:
    """Chris Barreras-style uncalibrated Huber XGBoost return regressor."""
    x = np.asarray(features, dtype=np.float32)
    y = np.asarray(target, dtype=float)
    ok = np.asarray(eligible, dtype=bool)
    rows = np.arange(len(y))
    train = rows[(rows < train_end - 1) & ok & np.isfinite(y) & np.isfinite(x).all(axis=1)]
    valid = rows[np.isfinite(x).all(axis=1)]
    if len(train) < 500:
        raise ValueError("insufficient rows to fit Huber XGBoost")
    model = XGBRegressor(
        objective="reg:pseudohubererror",
        n_estimators=180,
        max_depth=3,
        learning_rate=0.025,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=10.0,
        min_child_weight=20,
        n_jobs=2,
        random_state=seed,
        verbosity=0,
    )
    model.fit(x[train], y[train], verbose=False)
    pred = np.full(len(y), np.nan, dtype=float)
    pred[valid] = model.predict(x[valid]).astype(float)
    return pred


def fit_arima_causal(
    realized_oc: np.ndarray,
    train_end: int,
    order: tuple[int, int, int],
) -> np.ndarray:
    """Fit ARIMA parameters on development only; filter updates are chronological.

    The model forecasts the next realized open-to-close return. For row t,
    data through the close of t is available; its forecast is mapped to t+1.
    """
    realized = np.asarray(realized_oc, dtype=float)
    if realized.ndim != 1 or not np.isfinite(realized).all():
        raise ValueError("ARIMA input must be a finite one-dimensional series")
    if not 100 <= train_end < len(realized):
        raise ValueError("train_end is outside the valid range")

    log_path = np.cumsum(np.log1p(np.clip(realized, -0.99, None)))
    fitted = ARIMA(log_path[:train_end], order=order).fit()
    extended = fitted.append(log_path[train_end:], refit=False)
    # Prediction at observation i uses information only through i-1.
    predicted_level = np.asarray(
        extended.get_prediction(
            start=train_end, end=len(realized) - 1, dynamic=False
        ).predicted_mean,
        dtype=float,
    )
    pred = np.full(len(realized), np.nan, dtype=float)
    for t, level in enumerate(predicted_level, start=train_end):
        row = t - 1
        pred[row] = np.expm1(level - log_path[row])
    return pred
