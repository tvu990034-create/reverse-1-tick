from __future__ import annotations

import hashlib
import json
import os
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet, LinearRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from reverse.data.loader import load_primary_5m
from reverse.data.preprocessing import build_labeled_frame
from reverse.paths import CONFIG, RAW, REPORTS, ensure_dirs
from reverse.validation.direction_metrics import directional_diagnostics
from reverse.worst_predictor.external_weak_models import (
    external_weak_model_specs,
    fit_external_model,
    predict_external_model,
    source_style_ohlcv_features,
    stationary_block_accuracy_ci,
)
from reverse.worst_predictor.supertrend_volume_engine import (
    ENGINE_ID,
    hybrid_misaligned_bb2_vol2_signal,
)
from reverse.worst_predictor.third_party_poor_hit_models import (
    fit_arima_causal,
    fit_huber_xgb,
    fit_squared_error_xgb_proxy,
    fit_torch_forecaster,
    lag_windows,
)

SEED = 20261210
LOOKBACK = 24
MIN_COVERAGE = 0.70
MIN_SIGNALS = 2_000
BOOTSTRAP_REPLICATES = 1_000
EXPECTED_BLOCK_LENGTH = 25
TORCH_EPOCHS = 6


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _session_seasonal_naive(
    timestamps: pd.Series,
    realized_oc_return: np.ndarray,
    session_lag: int,
) -> np.ndarray:
    """Use the same clock-time bar from a prior completed trading session."""
    if session_lag < 1:
        raise ValueError("session_lag must be positive")
    ts = pd.to_datetime(timestamps, errors="coerce")
    if ts.isna().any():
        raise ValueError("seasonal-naive model requires valid timestamps")
    clock_slot = ts.dt.hour * 60 + ts.dt.minute
    values = pd.Series(np.asarray(realized_oc_return, dtype=float))
    return values.groupby(clock_slot, sort=False).shift(session_lag).to_numpy(dtype=float)


def _navyaneel_price_features(labeled: pd.DataFrame) -> pd.DataFrame:
    """Causal 6-column price/volume/indicator set used by the SPY LSTM source."""
    close = pd.to_numeric(labeled["close"], errors="coerce")
    volume = pd.to_numeric(labeled["volume"], errors="coerce")
    delta = close.diff()
    average_gain = delta.clip(lower=0.0).rolling(14, min_periods=14).mean()
    average_loss = (-delta.clip(upper=0.0)).rolling(14, min_periods=14).mean()
    relative_strength = average_gain / (average_loss + 1e-10)
    rsi = 100.0 - (100.0 / (1.0 + relative_strength))
    return pd.DataFrame(
        {
            "Close": close,
            "Volume": volume,
            "MA_5": close.rolling(5, min_periods=5).mean(),
            "MA_20": close.rolling(20, min_periods=20).mean(),
            "RSI_14": rsi,
            "Returns": close.pct_change(fill_method=None),
        },
        index=labeled.index,
    )


def _period_summary(
    signal: np.ndarray,
    active: np.ndarray,
    target: np.ndarray,
    eligible: np.ndarray,
    mask: np.ndarray,
    volume: np.ndarray,
    seed: int,
) -> dict:
    own = directional_diagnostics(signal, target, eligible, mask, volume)
    emitted = (
        np.asarray(mask, dtype=bool)
        & np.asarray(eligible, dtype=bool)
        & np.isfinite(signal)
        & (np.sign(signal) != 0.0)
    )
    matched_active = directional_diagnostics(active, target, eligible, emitted, volume)
    accuracy = own["accuracy"]
    ci = stationary_block_accuracy_ci(
        signal,
        target,
        eligible,
        mask,
        seed=seed,
        replicates=BOOTSTRAP_REPLICATES,
        expected_block_length=EXPECTED_BLOCK_LENGTH,
    )
    return {
        **own,
        "top1_accuracy": accuracy,
        "inverted_top1_accuracy": None if accuracy is None else 1.0 - accuracy,
        "top_k": 1,
        "inverted_accuracy": None if accuracy is None else 1.0 - accuracy,
        "matched_active_accuracy": matched_active["accuracy"],
        "delta_percentage_points_vs_active": (
            None if accuracy is None or matched_active["accuracy"] is None
            else 100.0 * (accuracy - matched_active["accuracy"])
        ),
        "stationary_bootstrap_95ci": ci,
        "inverted_stationary_bootstrap_95ci": {
            "lower": None if ci.get("upper") is None else 1.0 - ci["upper"],
            "upper": None if ci.get("lower") is None else 1.0 - ci["lower"],
            "replicates": ci.get("replicates", 0),
            "expected_block_length": ci.get("block_length_mean", EXPECTED_BLOCK_LENGTH),
        },
    }


def _gross_points(
    signal: np.ndarray,
    labeled: pd.DataFrame,
    mask: np.ndarray,
    eligible: np.ndarray,
) -> dict:
    """Gross one-bar open-to-close diagnostic; this is not an executable fill model."""
    signal = np.asarray(signal, dtype=float)
    selected = (
        np.asarray(mask, dtype=bool)
        & np.asarray(eligible, dtype=bool)
        & np.isfinite(signal)
        & (np.sign(signal) != 0.0)
    )
    next_open = pd.to_numeric(labeled["next_open"], errors="coerce").to_numpy(dtype=float)
    next_close = pd.to_numeric(labeled["next_close"], errors="coerce").to_numpy(dtype=float)
    points = np.sign(signal[selected]) * (next_close[selected] - next_open[selected])
    if not len(points):
        return {"trades": 0, "original_gross_points": None, "inverted_gross_points": None, "net_pnl": None}
    return {
        "trades": int(len(points)),
        "original_gross_points": float(points.sum()),
        "inverted_gross_points": float(-points.sum()),
        "net_pnl": None,
        "net_pnl_reason": (
            "No verified broker/exchange fee, spread, slippage, and execution configuration."
        ),
        "fill_assumption": (
            "Signal after bar t close; enter at next bar open and exit at next bar close. "
            "OHLCV does not establish executable fills."
        ),
    }


def _fit_and_predict(
    labeled: pd.DataFrame,
    features: pd.DataFrame,
    target_return: np.ndarray,
    target_direction: np.ndarray,
    eligible: np.ndarray,
    train_end: int,
) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    n = len(labeled)
    rows = np.arange(n)
    feature_values = features.to_numpy(dtype=float)
    valid_features = np.isfinite(feature_values).all(axis=1)
    train_mask = (
        (rows < train_end - 1) & eligible & valid_features & np.isfinite(target_return)
    )
    if int(train_mask.sum()) < 1_000:
        raise RuntimeError("fewer than 1,000 eligible development rows")

    x_train = feature_values[train_mask]
    y_train = target_return[train_mask]
    feature_names = list(features.columns)
    predictions: dict[str, np.ndarray] = {}
    sources: dict[str, str] = {}

    # MADDHHAVV Random Forest, Linear Regression, Decision Tree, KNN;
    # Ridge and PACIFIK's AR(1)-style return-persistence control.
    for name, model in external_weak_model_specs(SEED).items():
        fitted, special_column = fit_external_model(
            name, model, x_train, y_train, feature_names=feature_names
        )
        output = np.full(n, np.nan, dtype=float)
        valid_rows = np.flatnonzero(valid_features)
        output[valid_rows] = predict_external_model(
            name,
            fitted,
            feature_values[valid_rows],
            ar1_column=special_column[0] if special_column else None,
        )
        predictions[name] = output
        if name.startswith("MADDHHAVV_"):
            sources[name] = "https://github.com/maddhhavv/stock-prediction-ml"
        elif name.startswith("RIDGE_"):
            sources[name] = "https://github.com/ITheClixs/crypto-return-predictability"
        else:
            sources[name] = "https://github.com/PACIFIK10/stock-arima-analysis"

    # Lagged OHLCV linear regression and ElasticNet adaptations.
    linear_name = "GURTEJBALI_lagged_linear_regression"
    linear_model = make_pipeline(StandardScaler(), LinearRegression())
    linear_model.fit(x_train, y_train)
    linear_output = np.full(n, np.nan, dtype=float)
    linear_output[valid_features] = linear_model.predict(feature_values[valid_features])
    predictions[linear_name] = linear_output
    sources[linear_name] = "https://github.com/gurtejbali/stock-price-prediction"

    elastic_name = "ITHECLIXS_elastic_net"
    elastic_model = make_pipeline(
        StandardScaler(),
        ElasticNet(alpha=0.001, l1_ratio=0.5, max_iter=5_000, random_state=SEED),
    )
    elastic_model.fit(x_train, y_train)
    elastic_output = np.full(n, np.nan, dtype=float)
    elastic_output[valid_features] = elastic_model.predict(feature_values[valid_features])
    predictions[elastic_name] = elastic_output
    sources[elastic_name] = "https://github.com/ITheClixs/crypto-return-predictability"

    # Gaussian Naive Bayes binary classifier.
    nb_name = "ZHABIBI_gaussian_naive_bayes"
    nb_train = train_mask & np.isin(target_direction, (-1.0, 1.0))
    nb_model = make_pipeline(StandardScaler(), GaussianNB())
    nb_model.fit(feature_values[nb_train], target_direction[nb_train].astype(int))
    nb_output = np.full(n, np.nan, dtype=float)
    if valid_features.any():
        probabilities = nb_model.predict_proba(feature_values[valid_features])
        classes = nb_model[-1].classes_
        up_index = int(np.flatnonzero(classes == 1)[0])
        down_index = int(np.flatnonzero(classes == -1)[0])
        nb_output[valid_features] = probabilities[:, up_index] - probabilities[:, down_index]
    predictions[nb_name] = nb_output
    sources[nb_name] = "https://github.com/zhabibi-z/stock_predictor"

    # Same-clock previous-session and five-session seasonal-naive variants.
    current_oc = (
        pd.to_numeric(labeled["close"], errors="coerce").to_numpy(dtype=float)
        - pd.to_numeric(labeled["open"], errors="coerce").to_numpy(dtype=float)
    ) / pd.to_numeric(labeled["open"], errors="coerce").to_numpy(dtype=float)
    for lag, name in (
        (1, "BOHLOULYSHEIDA_seasonal_naive_1session"),
        (5, "BOHLOULYSHEIDA_seasonal_naive_5sessions"),
    ):
        predictions[name] = _session_seasonal_naive(
            labeled["timestamp"], current_oc, session_lag=lag
        )
        sources[name] = "https://github.com/bohloulysheida-code/crypto-forecast-app"

    # ARIMA parameters are fitted on development only; subsequent states are
    # updated chronologically without parameter refitting.
    for order, suffix in (((1, 1, 1), "111"), ((1, 0, 0), "100")):
        name = f"HASSAN_ARIMA_{suffix}"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            predictions[name] = fit_arima_causal(current_oc, train_end, order)
        sources[name] = "https://github.com/HassanKhal1d/FX-Time-Series-Analysis-Forecasting"

    # The source macroeconomic features are unavailable, so OHLCV is an explicit
    # proxy input rather than an exact replication of the source model.
    xgb_name = "MUHAMMED_XGBOOST_HUBER_OHLCV_PROXY"
    predictions[xgb_name] = fit_huber_xgb(
        feature_values, target_return, eligible & valid_features, train_end, seed=SEED
    )
    sources[xgb_name] = "https://github.com/muhammedsaylik/macroeconomic-equity-return-prediction"

    # Second macro-finance XGBoost port: preserve the published squared-error
    # booster configuration, but explicitly substitute available VN30 OHLCV
    # features for unavailable point-in-time FRED / monthly macro features.
    xgb_sq_name = "MUHAMMED_XGBOOST_SQUARED_ERROR_OHLCV_PROXY"
    predictions[xgb_sq_name] = fit_squared_error_xgb_proxy(
        feature_values,
        target_return,
        eligible & valid_features,
        train_end,
        seed=SEED + 14,
    )
    sources[xgb_sq_name] = (
        "https://github.com/muhammedsaylik/macroeconomic-equity-return-prediction"
    )

    # GRU and PatchTST use standardized causal OHLCV sequences. The scaler is
    # fitted on development rows only.
    scaler = StandardScaler().fit(x_train)
    scaled = np.full_like(feature_values, np.nan, dtype=np.float32)
    scaled[valid_features] = scaler.transform(feature_values[valid_features]).astype(np.float32)
    raw_sequences = lag_windows(scaled, LOOKBACK)
    sequence_valid = np.isfinite(raw_sequences).all(axis=(1, 2))
    sequences = np.nan_to_num(raw_sequences, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    torch_eligible = eligible & sequence_valid
    for kind, name in (("gru", "SHAMRATHA_GRU"), ("patchtst", "SHAMRATHA_PATCHTST")):
        predictions[name] = fit_torch_forecaster(
            kind, sequences, target_return, torch_eligible, train_end,
            seed=SEED, epochs=TORCH_EPOCHS, batch_size=512,
        )
        sources[name] = "https://github.com/Shamratha/stockmarket-prediction-models"

    # Univariate N-BEATS adaptation on the completed current-bar return.
    realized_scaler = StandardScaler().fit(current_oc[:train_end].reshape(-1, 1))
    scaled_realized = realized_scaler.transform(current_oc.reshape(-1, 1)).ravel()
    univariate_raw = lag_windows(scaled_realized, LOOKBACK)
    univariate_sequences = np.nan_to_num(
        univariate_raw, nan=0.0, posinf=0.0, neginf=0.0
    ).astype(np.float32)
    predictions["SHAMRATHA_NBEATS"] = fit_torch_forecaster(
        "nbeats", univariate_sequences, target_return, eligible, train_end,
        seed=SEED, epochs=TORCH_EPOCHS, batch_size=512,
    )
    sources["SHAMRATHA_NBEATS"] = "https://github.com/Shamratha/stockmarket-prediction-models"

    # Oniichi MLP: Dense(64)->Dropout(.2)->Dense(32)->Dropout(.2)->Dense(1).
    # It is adapted from daily gold returns to current-bar OHLCV features and
    # the same next-contiguous-bar open-to-close return target.
    mlp_name = "ONIICHI_MLP_OC_RETURN_ADAPTATION"
    mlp_sequences = np.nan_to_num(
        scaled[:, None, :], nan=0.0, posinf=0.0, neginf=0.0
    ).astype(np.float32)
    predictions[mlp_name] = fit_torch_forecaster(
        "oniichi_mlp",
        mlp_sequences,
        target_return,
        eligible & valid_features,
        train_end,
        seed=SEED + 13,
        epochs=TORCH_EPOCHS,
        batch_size=512,
    )
    sources[mlp_name] = "https://github.com/Oniichi/Capstone_Project"

    # Navyaneel stacked LSTM: 60-step history and six price/volume/indicator
    # inputs. This is a target-aligned return adaptation; the source forecasts
    # next-day price levels on SPY and is not reproduced as an identical task.
    navy_frame = _navyaneel_price_features(labeled)
    navy_values = navy_frame.to_numpy(dtype=float)
    navy_valid = np.isfinite(navy_values).all(axis=1)
    navy_train_rows = rows[(rows < train_end) & navy_valid]
    if len(navy_train_rows) < 1_000:
        raise RuntimeError("insufficient development rows for Navyaneel LSTM inputs")
    navy_scaler = StandardScaler().fit(navy_values[navy_train_rows])
    navy_scaled = np.full(navy_values.shape, np.nan, dtype=np.float32)
    navy_scaled[navy_valid] = navy_scaler.transform(navy_values[navy_valid]).astype(np.float32)
    navy_raw_sequences = lag_windows(navy_scaled, 60)
    navy_sequence_valid = np.isfinite(navy_raw_sequences).all(axis=(1, 2))
    navy_sequences = np.nan_to_num(
        navy_raw_sequences, nan=0.0, posinf=0.0, neginf=0.0
    ).astype(np.float32)
    navy_name = "NAVYANEEL_STACKED_LSTM_OC_RETURN_ADAPTATION"
    predictions[navy_name] = fit_torch_forecaster(
        "navyaneel_lstm",
        navy_sequences,
        target_return,
        eligible & navy_sequence_valid,
        train_end,
        seed=SEED + 11,
        epochs=TORCH_EPOCHS,
        batch_size=512,
    )
    sources[navy_name] = "https://github.com/navyaneel/stock-prediction"

    # MrRogueKnight: 20-step 64->32 LSTM adapted to the same next-bar
    # open-to-close return target. The source publishes a fixed 40/60
    # ARIMA(1,1,1)/LSTM blend; retain those weights without holdout tuning.
    rogue_scaler = StandardScaler().fit(current_oc[:train_end].reshape(-1, 1))
    rogue_scaled = rogue_scaler.transform(current_oc.reshape(-1, 1)).ravel()
    rogue_raw_sequences = lag_windows(rogue_scaled, 20)
    rogue_sequence_valid = np.isfinite(rogue_raw_sequences).all(axis=(1, 2))
    rogue_sequences = np.nan_to_num(
        rogue_raw_sequences, nan=0.0, posinf=0.0, neginf=0.0
    ).astype(np.float32)
    rogue_lstm_name = "MRROGUEKNIGHT_LSTM_OC_RETURN_ADAPTATION"
    predictions[rogue_lstm_name] = fit_torch_forecaster(
        "mrrogue_lstm",
        rogue_sequences,
        target_return,
        eligible & rogue_sequence_valid,
        train_end,
        seed=SEED + 12,
        epochs=TORCH_EPOCHS,
        batch_size=512,
    )
    sources[rogue_lstm_name] = (
        "https://github.com/MrRogueKnight/arima-stock-forecasting-and-performance-evaluation"
    )
    rogue_blend_name = "MRROGUEKNIGHT_ARIMA_LSTM_40_60_BLEND"
    rogue_arima = predictions["HASSAN_ARIMA_111"]
    predictions[rogue_blend_name] = 0.40 * rogue_arima + 0.60 * predictions[rogue_lstm_name]
    sources[rogue_blend_name] = (
        "https://github.com/MrRogueKnight/arima-stock-forecasting-and-performance-evaluation"
    )

    return predictions, sources


def run() -> dict:
    ensure_dirs()
    bars = load_primary_5m()
    labeled = build_labeled_frame(bars, bar_minutes=5)
    features = source_style_ohlcv_features(labeled)

    timestamps = pd.to_datetime(labeled["timestamp"], errors="coerce")
    target_return = pd.to_numeric(labeled["next_oc_return"], errors="coerce").to_numpy(dtype=float)
    target_direction = np.sign(target_return)
    eligible = labeled["tradeable"].to_numpy(dtype=bool)
    volume = pd.to_numeric(labeled["volume"], errors="coerce").to_numpy(dtype=float)

    n = len(labeled)
    development_end = int(n * 0.60)
    validation_end = int(n * 0.80)
    if n < 10_000 or not (0 < development_end < validation_end < n):
        raise ValueError(f"invalid chronological split for {n} rows")
    rows = np.arange(n)

    validation_mask = (rows >= development_end) & (rows < validation_end - 1)
    holdout_mid = validation_end + (n - validation_end) // 2
    holdout_masks = {
        # Purge the last early-period decision because its next-candle target
        # would fall on the first row of the late period.
        "holdout_early": (rows >= validation_end) & (rows < holdout_mid - 1),
        "holdout_late": rows >= holdout_mid,
    }
    full_holdout_mask = holdout_masks["holdout_early"] | holdout_masks["holdout_late"]

    active = hybrid_misaligned_bb2_vol2_signal(labeled).to_numpy(dtype=float)
    predictions, sources = _fit_and_predict(
        labeled, features, target_return, target_direction, eligible, development_end
    )

    model_results = []
    for model_id, score in predictions.items():
        signal = np.sign(np.asarray(score, dtype=float))
        row = {
            "model_id": model_id,
            "source_repository": sources[model_id],
            "train_rows": int(np.sum(
                (rows < development_end - 1)
                & eligible
                & np.isfinite(features.to_numpy(dtype=float)).all(axis=1)
            )),
            "feature_count": int(features.shape[1]),
        }
        row["validation"] = _period_summary(
            signal, active, target_direction, eligible, validation_mask, volume, SEED + 100
        )
        row["holdout_early"] = _period_summary(
            signal, active, target_direction, eligible, holdout_masks["holdout_early"], volume, SEED + 101
        )
        row["holdout_late"] = _period_summary(
            signal, active, target_direction, eligible, holdout_masks["holdout_late"], volume, SEED + 102
        )
        row["passes_low_accuracy_screen"] = all(
            row[name]["accuracy"] is not None
            and row[name]["accuracy"] <= 0.45
            and row[name]["coverage"] >= MIN_COVERAGE
            and row[name]["signals"] >= MIN_SIGNALS
            and row[name]["stationary_bootstrap_95ci"]["upper"] is not None
            and row[name]["stationary_bootstrap_95ci"]["upper"] < 0.50
            for name in ("holdout_early", "holdout_late")
        )
        row["gross_pnl_diagnostic"] = _gross_points(signal, labeled, full_holdout_mask, eligible)
        model_results.append(row)

    active_validation = directional_diagnostics(active, target_direction, eligible, validation_mask, volume)
    active_early = directional_diagnostics(active, target_direction, eligible, holdout_masks["holdout_early"], volume)
    active_late = directional_diagnostics(active, target_direction, eligible, holdout_masks["holdout_late"], volume)
    active_holdout_correct = active_early["correct"] + active_late["correct"]
    active_holdout_signals = active_early["signals"] + active_late["signals"]
    active_accuracy = active_holdout_correct / active_holdout_signals if active_holdout_signals else None

    selectable = [
        row for row in model_results
        if row["validation"]["accuracy"] is not None
        and row["validation"]["coverage"] >= MIN_COVERAGE
        and row["validation"]["signals"] >= MIN_SIGNALS
    ]
    selected = min(
        selectable,
        key=lambda item: (item["validation"]["accuracy"], item["model_id"]),
    ) if selectable else None

    selected_holdout = None
    if selected is not None:
        early, late = selected["holdout_early"], selected["holdout_late"]
        candidate_count = early["signals"] + late["signals"]
        candidate_accuracy = (
            (early["correct"] + late["correct"]) / candidate_count
            if candidate_count else None
        )
        selected_holdout = {
            "model_id": selected["model_id"],
            "selection_rule": (
                "Lowest validation accuracy with >=70% validation coverage and "
                ">=2,000 validation signals; frozen before evaluating holdout."
            ),
            "validation_accuracy": selected["validation"]["accuracy"],
            "holdout_early": early,
            "holdout_late": late,
            "combined_holdout_accuracy": candidate_accuracy,
            "worse_than_active_on_combined_holdout": (
                candidate_accuracy is not None and active_accuracy is not None
                and candidate_accuracy < active_accuracy
            ),
            "promotion": "research-only; historical holdout has prior exposure",
        }

    execution_config = CONFIG / "execution.yaml"
    primary_path = RAW / "VN30F1M_5m.csv"
    result = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": os.environ.get("GITHUB_SHA"),
        "repository": "tvu990034-create/reverse",
        "branch": "research/top1-poor-model-ports-2026-12-10",
        "target": "next contiguous five-minute VN30F1M open-to-close direction",
        "metric": "binary hard-label Top-1 accuracy; equal to directional accuracy",
        "data": {
            "rows": int(n),
            "start": str(timestamps.min()),
            "end": str(timestamps.max()),
            "primary_path": "data/raw/VN30F1M_5m.csv",
            "primary_sha256": _sha256(primary_path),
            "supplemental_path": "data/raw/VN30F1M_5m_test.csv",
            "supplemental_used": False,
            "tick_data_used": False,
            "reason_tick_not_used": (
                "No tracked raw tick file exists in this branch. The documented "
                "trade archive does not establish historical best-bid/ask or L2 depth."
            ),
        },
        "protocol": {
            "development_fraction": 0.60,
            "validation_fraction": 0.20,
            "holdout_fraction": 0.20,
            "model_fitting": "development data only",
            "selection": "lowest validation accuracy subject to minimum coverage and signal count",
            "holdout_split": "two sequential chronological subperiods",
            "holdout_status": (
                "retrospective historical OOS; previously inspected research data, "
                "not untouched prospective confirmation"
            ),
            "bootstrap": {
                "method": "stationary block bootstrap",
                "replicates": BOOTSTRAP_REPLICATES,
                "expected_block_length": EXPECTED_BLOCK_LENGTH,
                "seed": SEED,
            },
            "min_coverage": MIN_COVERAGE,
            "min_signals_per_period": MIN_SIGNALS,
            "strict_accuracy_threshold": 0.45,
            "bootstrap_upper_threshold": 0.50,
        },
        "active_engine": {
            "engine_id": ENGINE_ID,
            "validation": active_validation,
            "holdout_early": active_early,
            "holdout_late": active_late,
            "combined_holdout_accuracy": active_accuracy,
            "combined_holdout_coverage": 1.0,
            "gross_pnl_diagnostic": _gross_points(active, labeled, full_holdout_mask, eligible),
        },
        "selected_on_validation": selected_holdout,
        "models": model_results,
        "not_tested": [
            {
                "repository": "https://github.com/anagh24/Project-1-LOB-Forecasting",
                "reason": (
                    "Requires historical order-book depth. No verified historical "
                    "bid/ask or L2 snapshots are available in the reverse repository; "
                    "an OHLCV-only substitute is not a faithful LOB model."
                ),
            },
            {
                "repository": "https://github.com/navyaneel/stock-prediction",
                "reason": (
                    "Its published evaluation compares differences in true and "
                    "predicted price sequences, not standard next-period direction."
                ),
            },
            {
                "repository": "https://github.com/eorgantzoglou/Stock-Prediction-Indicator-Evaluation",
                "reason": (
                    "Source documentation flags leakage concerns in some notebooks; "
                    "a fully audited clean branch is needed before porting."
                ),
            },
        ],
        "pnl_status": {
            "gross_open_to_close_points": "reported",
            "net_pnl": None,
            "reason": (
                "No verified broker/exchange fees, spread, slippage, or execution "
                "configuration was available. Net P&L is intentionally not fabricated."
            ),
            "execution_config_found": execution_config.exists(),
        },
        "decision": (
            "Do not replace the retained engine automatically. Keep any lower-accuracy "
            "candidate as a separately identified research engine until it passes fresh "
            "OOS validation and cost-adjusted P&L acceptance."
        ),
    }

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    json_path = REPORTS / f"external_top1_port_screen_{stamp}.json"
    latest_json = REPORTS / "EXTERNAL_TOP1_PORT_SCREEN_LATEST.json"
    markdown_path = REPORTS / "EXTERNAL_TOP1_PORT_SCREEN_LATEST.md"
    encoded = json.dumps(result, indent=2)
    json_path.write_text(encoded, encoding="utf-8")
    latest_json.write_text(encoded, encoding="utf-8")
    pct = lambda value: "n/a" if value is None else f"{100.0 * value:.2f}%"

    lines = [
        "# External poor-direction model ports — VN30F1M Top-1",
        "",
        f"- Generated UTC: {result['created_at_utc']}",
        f"- Commit: {result['git_commit']}",
        f"- Data: {n:,} bars, {result['data']['start']} through {result['data']['end']}",
        f"- Primary SHA-256: {result['data']['primary_sha256']}",
        "- Target: next contiguous five-minute candle open-to-close direction",
        "- Top-1: hard binary UP/DOWN accuracy; equal to directional accuracy",
        "",
        "## Protocol",
        "",
        "Models are fitted on the first 60% of the chronology. The next 20% is used "
        "only to select the lowest-accuracy candidate subject to minimum coverage and "
        "sample size. The final 20% is reported in two chronological halves. These are "
        "retrospective historical holdouts, not pristine prospective evidence.",
        "",
        f"- Minimum coverage: {MIN_COVERAGE:.0%}",
        f"- Minimum signals per holdout half: {MIN_SIGNALS:,}",
        "- Strict low-accuracy gate: <=45% in each half and bootstrap upper 95% bound <50%",
        "",
        "## Active Reverse baseline",
        "",
        f"- Engine: {ENGINE_ID}",
        f"- Validation accuracy: {pct(active_validation['accuracy'])}",
        f"- Early holdout accuracy: {pct(active_early['accuracy'])}",
        f"- Late holdout accuracy: {pct(active_late['accuracy'])}",
        f"- Combined holdout accuracy: {pct(active_accuracy)}",
        "",
        "## Model results",
        "",
        "| Model | Validation | Early OOS | Inverted early | Late OOS | Inverted late | Coverage early/late | Worse than Reverse? | <=45% both? |",
        "|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for row in sorted(
        model_results,
        key=lambda item: (
            float("inf") if item["holdout_early"]["accuracy"] is None
            else item["holdout_early"]["accuracy"],
            item["model_id"],
        ),
    ):
        early, late = row["holdout_early"], row["holdout_late"]
        count = early["signals"] + late["signals"]
        combined = (
            (early["correct"] + late["correct"]) / count
            if count and early["accuracy"] is not None and late["accuracy"] is not None
            else None
        )
        worse = combined is not None and active_accuracy is not None and combined < active_accuracy
        lines.append(
            f"| {row['model_id']} | {pct(row['validation']['accuracy'])} "
            f"| {pct(early['accuracy'])} | {pct(early['inverted_accuracy'])} "
            f"| {pct(late['accuracy'])} | {pct(late['inverted_accuracy'])} "
            f"| {early['coverage']:.1%}/{late['coverage']:.1%} "
            f"| {worse} | {row['passes_low_accuracy_screen']} |"
        )
    lines.extend(["", "## Validation-selected candidate", ""])
    if selected_holdout is None:
        lines.append("No candidate met validation coverage and sample-size requirements.")
    else:
        lines.extend([
            f"- Selected: {selected_holdout['model_id']}",
            f"- Validation accuracy: {pct(selected_holdout['validation_accuracy'])}",
            f"- Early holdout accuracy: {pct(selected_holdout['holdout_early']['accuracy'])}",
            f"- Late holdout accuracy: {pct(selected_holdout['holdout_late']['accuracy'])}",
            f"- Combined holdout accuracy: {pct(selected_holdout['combined_holdout_accuracy'])}",
            f"- Worse than active Reverse: {selected_holdout['worse_than_active_on_combined_holdout']}",
            "- Selection used validation only; the holdout score did not select the model.",
        ])
    lines.extend([
        "",
        "## P&L and tick-data limitations",
        "",
        "Gross one-bar open-to-close index points are reported. Net P&L is not calculated "
        "because verified fees, spread, slippage and contract execution settings are absent. "
        "The branch contains OHLCV but no tracked raw tick/L2 files.",
        "",
        "## Not tested",
        "",
    ])
    for item in result["not_tested"]:
        lines.append(f"- {item['repository']}: {item['reason']}")
    lines.extend([
        "",
        "## Interpretation",
        "",
        "Lower retrospective accuracy alone is not sufficient for promotion. Preserve "
        "the retained engine; keep any candidate as a separate research engine until "
        "it passes genuinely fresh OOS periods and cost-adjusted P&L testing.",
        "",
        f"JSON report: {json_path.name}",
        "",
    ])
    markdown_path.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({
        "json": json_path.name,
        "markdown": markdown_path.name,
        "active_accuracy": active_accuracy,
        "selected_on_validation": selected_holdout,
        "model_count": len(model_results),
        "strict_passes": [
            row["model_id"] for row in model_results if row["passes_low_accuracy_screen"]
        ],
    }, indent=2))
    return result


if __name__ == "__main__":
    run()
