from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from reverse.data import loader


def _valid_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-05 09:00", periods=5, freq="5min"),
            "open": [100.0, 100.5, 100.25, 100.75, 100.5],
            "high": [101.0, 101.0, 101.0, 101.25, 101.0],
            "low": [99.5, 100.0, 99.75, 100.25, 100.0],
            "close": [100.5, 100.25, 100.75, 100.5, 100.75],
            "volume": [1000.0, 1100.0, 900.0, 1050.0, 980.0],
        }
    )


def _write_csv(tmp_path, monkeypatch, frame: pd.DataFrame) -> None:
    monkeypatch.setattr(loader, "RAW", tmp_path)
    frame.to_csv(tmp_path / "fixture.csv", index=False)


def test_load_csv_accepts_valid_ohlcv_without_reordering_or_dropping_rows(
    tmp_path, monkeypatch
) -> None:
    source = _valid_frame()
    _write_csv(tmp_path, monkeypatch, source)

    loaded = loader.load_csv("fixture.csv")

    assert len(loaded) == len(source)
    assert loaded["timestamp"].tolist() == source["timestamp"].tolist()
    assert loaded["open"].tolist() == source["open"].tolist()


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (
            lambda f: f.iloc[[0, 2, 1, 3, 4]].reset_index(drop=True),
            "timestamps not sorted",
        ),
        (
            lambda f: f.assign(
                timestamp=[
                    "2026-01-05 09:00",
                    "2026-01-05 09:05",
                    "2026-01-05 09:05",
                    "2026-01-05 09:15",
                    "2026-01-05 09:20",
                ]
            ),
            "duplicate timestamps",
        ),
        (
            lambda f: f.assign(
                timestamp=[
                    "2026-01-05 09:00",
                    "not-a-timestamp",
                    "2026-01-05 09:10",
                    "2026-01-05 09:15",
                    "2026-01-05 09:20",
                ]
            ),
            "invalid timestamps",
        ),
        (
            lambda f: f.assign(close=[100.5, np.inf, 100.75, 100.5, 100.75]),
            "non-finite or non-numeric OHLCV",
        ),
        (
            lambda f: f.assign(volume=[1000.0, 1100.0, -1.0, 1050.0, 980.0]),
            "negative volume",
        ),
        (
            lambda f: f.assign(open=[100.0, 102.0, 100.25, 100.75, 100.5]),
            "ohlc inequalities",
        ),
    ],
)
def test_load_csv_fails_closed_on_corrupt_source_rows(
    tmp_path, monkeypatch, mutate, message: str
) -> None:
    _write_csv(tmp_path, monkeypatch, mutate(_valid_frame()))

    with pytest.raises(ValueError, match=message):
        loader.load_csv("fixture.csv")


def test_normalizer_preserves_malformed_rows_but_loader_rejects_them(
    tmp_path, monkeypatch
) -> None:
    frame = _valid_frame()
    frame.loc[2, "close"] = np.nan

    normalized = loader._normalize_ohlcv(frame)
    assert len(normalized) == len(frame)
    assert pd.isna(normalized.loc[2, "close"])

    _write_csv(tmp_path, monkeypatch, frame)
    with pytest.raises(ValueError, match="non-finite or non-numeric OHLCV"):
        loader.load_csv("fixture.csv")


def test_normalizer_rejects_duplicate_alias_columns() -> None:
    frame = _valid_frame()
    frame["DateTime"] = frame["timestamp"]

    with pytest.raises(ValueError, match="duplicate columns"):
        loader._normalize_ohlcv(frame)


def test_load_csv_reports_when_ingestion_does_not_create_dataset(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(loader, "RAW", tmp_path)
    monkeypatch.setattr(loader, "ingest_datasets", lambda: {})

    with pytest.raises(FileNotFoundError, match="not materialized"):
        loader.load_csv("missing.csv")
