from __future__ import annotations

import gzip
import csv
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from reverse_tick.events import TradeEvent
from reverse_tick.features import build_causal_features, FEATURE_NAMES
from scripts.run_benchmark_streaming import build_chunk_features, run_streaming_benchmark


def test_vectorized_features_match_reference_builder():
    rng = np.random.default_rng(12)
    for history_n in (0, 1, 4, 10, 50, 101):
        n = 40
        history_prices = np.round(2000 + np.cumsum(rng.normal(0, 0.1, history_n)), 1)
        history_volumes = rng.integers(0, 20, history_n).astype(float)
        history_times = np.arange(history_n, dtype=np.int64) * 100_000_000
        prices = np.round(2000 + np.cumsum(rng.normal(0, 0.1, n)), 1)
        volumes = rng.integers(0, 20, n).astype(float)
        times = (history_n + np.arange(n, dtype=np.int64)) * 100_000_000
        frame = pd.DataFrame({"DateTime": pd.to_datetime(times), "Price": prices, "Volume": volumes})
        actual, _, _, _ = build_chunk_features(frame, history_prices, history_volumes, history_times, history_n)
        events = [TradeEvent(int(t), float(p), float(v), "VN30F1M", "VN30F2601")
                  for t, p, v in zip(history_times, history_prices, history_volumes)]
        events.extend(TradeEvent(int(t), float(p), float(v), "VN30F1M", "VN30F2601")
                      for t, p, v in zip(times, prices, volumes))
        expected, names = build_causal_features(events)
        assert names == FEATURE_NAMES
        np.testing.assert_allclose(actual, expected[history_n:], atol=1e-6, rtol=1e-6)


def test_future_rows_do_not_change_earlier_vectorized_features():
    prices = np.array([100.0, 101.0, 100.5, 102.0, 99.0])
    volumes = np.array([1, 2, 3, 4, 5], dtype=float)
    times = np.arange(5, dtype=np.int64) * 1_000_000_000
    frame = pd.DataFrame({"DateTime": pd.to_datetime(times), "Price": prices, "Volume": volumes})
    base, *_ = build_chunk_features(frame.iloc[:4], np.empty(0), np.empty(0), np.empty(0, dtype=np.int64), 0)
    extended, *_ = build_chunk_features(frame, np.empty(0), np.empty(0), np.empty(0, dtype=np.int64), 0)
    np.testing.assert_array_equal(base, extended[:4])


def _write_daily(path: Path, rows: list[tuple[str, float, int]]):
    with gzip.open(path, "wt", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["DateTime", "Volume", "Price", "MarketOrderType"])
        for ts, price, volume in rows:
            writer.writerow([ts, volume, price, "B"])


def test_streaming_prediction_uses_next_trade_within_exact_contract(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    _write_daily(raw / "VN30F2601_20260102.csv.gz", [
        ("2026-01-02 09:00:00.000001", 100, 1),
        ("2026-01-02 09:00:00.000002", 101, 1),
    ])
    _write_daily(raw / "VN30F2601_20260105.csv.gz", [
        ("2026-01-05 09:00:00.000001", 100, 1),
        ("2026-01-05 09:00:00.000002", 100, 1),
    ])
    _write_daily(raw / "VN30F2602_20260105.csv.gz", [
        ("2026-01-05 09:00:00.000001", 500, 1),
        ("2026-01-05 09:00:00.000002", 501, 1),
    ])
    out = tmp_path / "out"
    result = run_streaming_benchmark(raw, out, start_month="2026-01", end_month="2026-01",
                                     train_sample_every=1, min_training_rows=100)
    row = result["monthly"][0]
    assert row["eligible"] == 6
    assert row["predictions"] == 6
    assert row["scored"] == 4  # one final tick for each contract is uncovered
    assert row["uncovered"] == 2
    assert row["uncovered_reasons"]["no_later_same_contract_trade_in_archive"] == 2
    entries = {entry["source_file"]: entry for entry in result["prediction_ledger"]["entries"]}
    first_file = entries["VN30F2601_20260102.csv.gz"]
    outcomes = np.load(out / first_file["outcome_file"], allow_pickle=False)
    assert outcomes.tolist() == [1, -1]
    final_contract_file = entries["VN30F2601_20260105.csv.gz"]
    final_targets = np.load(out / final_contract_file["outcome_file"], allow_pickle=False)
    assert final_targets.tolist() == [0, 127]
    assert first_file["next_same_contract_file"] == "VN30F2601_20260105.csv.gz"
    predictions = np.load(out / first_file["prediction_file"], allow_pickle=False)
    baseline_predictions = np.load(out / first_file["baseline_prediction_file"], allow_pickle=False)
    assert len(predictions) == 2 and set(predictions.tolist()).issubset({-1, 0, 1})
    assert len(baseline_predictions) == 2 and set(baseline_predictions.tolist()).issubset({-1, 0, 1})
    assert result["overall"]["baseline_3class"]["predictions"] == 6



def test_period_aggregation_pools_counts_and_daily_clusters():
    from scripts.run_benchmark_streaming import aggregate_period_metrics

    months = [
        {"month": "2025-09", "eligible": 10, "predictions": 10, "scored": 9,
         "correct": 3, "incorrect": 2, "flat": 4, "directional": 5,
         "baseline_3class": {"eligible": 10, "predictions": 10, "scored": 9,
                              "correct": 2, "incorrect": 3, "flat": 4, "directional": 5}},
        {"month": "2025-10", "eligible": 20, "predictions": 20, "scored": 20,
         "correct": 8, "incorrect": 4, "flat": 8, "directional": 12,
         "baseline_3class": {"eligible": 20, "predictions": 20, "scored": 20,
                              "correct": 6, "incorrect": 6, "flat": 8, "directional": 12}},
        {"month": "2026-03", "eligible": 100, "predictions": 100, "scored": 99,
         "correct": 60, "incorrect": 30, "flat": 9, "directional": 90,
         "baseline_3class": {"eligible": 100, "predictions": 100, "scored": 99,
                              "correct": 30, "incorrect": 60, "flat": 9, "directional": 90}},
    ]
    days = [
        {"date": "2025-09-01", "correct": 3, "directional": 5, "scored": 9, "eligible": 10, "flat": 4},
        {"date": "2025-10-01", "correct": 8, "directional": 12, "scored": 20, "eligible": 20, "flat": 8},
        {"date": "2026-03-01", "correct": 60, "directional": 90, "scored": 99, "eligible": 100, "flat": 9},
    ]
    result = aggregate_period_metrics(months, days, "2025-09", "2025-10")
    assert result["eligible"] == 30
    assert result["predictions"] == 30
    assert result["scored"] == 29
    assert result["correct"] == 11
    assert result["incorrect"] == 6
    assert result["flat"] == 12
    assert result["conditional_da"] == 11 / 17
    assert result["baseline_3class"]["conditional_da"] == 8 / 17
    assert result["observed_trading_dates"] == 2
    assert result["five_session_moving_block_bootstrap_95"] is None


def test_same_price_run_feature_respects_101_event_history_bound():
    n = 150
    times = np.arange(n, dtype=np.int64) * 1_000_000
    frame = pd.DataFrame({
        "DateTime": pd.to_datetime(times),
        "Price": np.full(n, 100.0),
        "Volume": np.ones(n),
    })
    actual, *_ = build_chunk_features(frame, np.empty(0), np.empty(0), np.empty(0, dtype=np.int64), 0)
    events = [TradeEvent(int(t), 100.0, 1.0, "VN30F1M", "VN30F2601") for t in times]
    expected, _ = build_causal_features(events)
    np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-6)
    run_col = FEATURE_NAMES.index("price_run_length_log")
    assert np.allclose(actual[101:, run_col], np.log1p(102))
