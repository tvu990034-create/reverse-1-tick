from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from reverse.data.loader import _normalize_ohlcv
from reverse.data.preprocessing import build_labeled_frame
from reverse.data.validator import validate_ohlcv


def _valid_bars() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-05 09:00", periods=4, freq="5min"),
            "open": [100.0, 100.5, 100.25, 100.75],
            "high": [101.0, 101.0, 101.0, 101.25],
            "low": [99.5, 100.0, 99.75, 100.25],
            "close": [100.5, 100.25, 100.75, 100.5],
            "volume": [1000.0, 1100.0, 900.0, 1050.0],
        }
    )


def test_validator_accepts_finite_consistent_ohlcv() -> None:
    result = validate_ohlcv(_valid_bars())
    assert result["ok"] is True
    assert result["invalid_timestamp_rows"] == 0
    assert result["nonfinite_numeric_rows"] == 0
    assert result["invalid_ohlc_rows"] == 0
    assert result["negative_volume_rows"] == 0


@pytest.mark.parametrize(
    ("mutate", "expected_key"),
    [
        (lambda frame: frame.assign(open=[102.0, 100.5, 100.25, 100.75]), "invalid_ohlc_rows"),
        (lambda frame: frame.assign(open=[99.0, 100.5, 100.25, 100.75]), "invalid_ohlc_rows"),
        (lambda frame: frame.assign(close=[np.inf, 100.25, 100.75, 100.5]), "nonfinite_numeric_rows"),
        (lambda frame: frame.assign(volume=[1000.0, np.nan, 900.0, 1050.0]), "nonfinite_numeric_rows"),
        (lambda frame: frame.assign(volume=[1000.0, -1.0, 900.0, 1050.0]), "negative_volume_rows"),
        (lambda frame: frame.assign(timestamp=["2026-01-05 09:00", None, "2026-01-05 09:10", "2026-01-05 09:15"]), "invalid_timestamp_rows"),
        (lambda frame: frame.assign(open=[100.0, 0.0, 100.25, 100.75]), "nonpositive_price_rows"),
    ],
)
def test_validator_rejects_invalid_market_rows(mutate, expected_key: str) -> None:
    result = validate_ohlcv(mutate(_valid_bars()))
    assert result["ok"] is False
    assert result[expected_key] >= 1


def test_validator_rejects_duplicate_and_unsorted_parsed_timestamps() -> None:
    bars = _valid_bars()
    duplicate = bars.copy()
    duplicate.loc[2, "timestamp"] = duplicate.loc[1, "timestamp"]
    assert validate_ohlcv(duplicate)["duplicate_timestamps"] == 1

    unsorted = bars.iloc[[0, 2, 1, 3]].reset_index(drop=True)
    assert any("not sorted" in issue for issue in validate_ohlcv(unsorted)["issues"])


@pytest.mark.parametrize(
    ("column", "bad_value", "row"),
    [
        ("open", -100.0, 1),
        ("open", 0.0, 1),
        ("close", -100.0, 1),
        ("close", np.inf, 1),
        ("close", np.nan, 1),
    ],
)
def test_label_builder_excludes_invalid_next_candle_prices(column, bad_value, row) -> None:
    bars = _valid_bars()
    bars.loc[row, column] = bad_value

    labeled = build_labeled_frame(bars, bar_minutes=5)

    # Row row-1 predicts the malformed candle and must not be eligible.
    assert not bool(labeled.loc[row - 1, "tradeable"])


def test_label_builder_excludes_invalid_timestamps_and_dojis() -> None:
    bars = _valid_bars()
    bars.loc[1, "timestamp"] = None
    labeled = build_labeled_frame(bars, bar_minutes=5)
    assert not bool(labeled.loc[0, "tradeable"])

    bars = _valid_bars()
    bars.loc[1, "close"] = bars.loc[1, "open"]
    labeled = build_labeled_frame(bars, bar_minutes=5)
    assert not bool(labeled.loc[0, "tradeable"])


@pytest.mark.parametrize("bar_minutes", [0, -5, 2.5, True])
def test_label_builder_rejects_invalid_bar_duration(bar_minutes) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        build_labeled_frame(_valid_bars(), bar_minutes=bar_minutes)


def test_label_builder_rejects_missing_required_columns() -> None:
    with pytest.raises(ValueError, match="missing columns"):
        build_labeled_frame(_valid_bars().drop(columns=["timestamp"]))


def test_normalizer_preserves_order_duplicates_and_invalid_numeric_rows() -> None:
    raw = pd.DataFrame(
        {
            "DateTime": [
                "2026-01-05 09:00",
                "2026-01-05 09:10",
                "2026-01-05 09:05",
                "2026-01-05 09:05",
            ],
            "Open": ["100.0", "100.5", None, "100.75"],
            "High": ["101.0", "101.0", "101.0", "101.25"],
            "Low": ["99.5", "100.0", "99.75", "100.25"],
            "Close": ["100.5", "100.25", "100.75", "100.5"],
            "Volume": ["1000", "1100", "900", "1050"],
        }
    )

    normalized = _normalize_ohlcv(raw)

    assert len(normalized) == len(raw)
    assert normalized["timestamp"].dt.minute.tolist() == [0, 10, 5, 5]
    assert pd.isna(normalized.loc[2, "open"])

    quality = validate_ohlcv(normalized)
    assert quality["duplicate_timestamps"] == 1
    assert quality["nonfinite_numeric_rows"] == 1
    assert any("not sorted" in issue for issue in quality["issues"])


def test_normalizer_preserves_invalid_timestamp_as_nat() -> None:
    raw = _valid_bars()
    raw["timestamp"] = raw["timestamp"].astype(object)
    raw.loc[1, "timestamp"] = "not-a-timestamp"

    normalized = _normalize_ohlcv(raw)

    assert len(normalized) == len(raw)
    assert pd.isna(normalized.loc[1, "timestamp"])
    quality = validate_ohlcv(normalized)
    assert quality["invalid_timestamp_rows"] == 1

def test_configured_optional_dataset_is_loaded_even_when_primary_cache_exists(
    tmp_path, monkeypatch
) -> None:
    from reverse.data import loader

    config = {
        "source_snapshot_sha": "snapshot123",
        "github_raw_base": "https://raw.example/source",
        "local_readonly_clone": "",
        "additional_eval": {
            "filename": "additional_eval.csv",
            "source_path": "data/additional_eval.csv",
        },
    }
    downloaded = []

    def fake_download(source, url, destination):
        downloaded.append((source, url))
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            "timestamp,open,high,low,close,volume" + chr(10)
            + "2026-01-05 09:00,100,101,99,100.5,1000" + chr(10)
            + "2026-01-05 09:05,100.5,101.5,100,101,1100" + chr(10),
            encoding="utf-8",
        )
        return f"download:{url}"

    monkeypatch.setattr(loader, "RAW", tmp_path)
    monkeypatch.setattr(loader, "load_data_config", lambda: config)
    monkeypatch.setattr(loader, "_copy_or_download", fake_download)
    monkeypatch.setattr(
        loader,
        "ingest_datasets",
        lambda: pytest.fail("single-dataset loading must not trigger a full ingest"),
    )

    result = loader.load_configured_dataset("additional_eval")

    assert len(result) == 2
    assert result["timestamp"].is_monotonic_increasing
    assert len(downloaded) == 1
    assert downloaded[0][1].endswith(
        "/snapshot123/data/additional_eval.csv"
    )


def test_configured_dataset_loader_rejects_unknown_key() -> None:
    from reverse.data.loader import load_configured_dataset

    with pytest.raises(KeyError, match="unknown configured dataset"):
        load_configured_dataset("not_a_dataset")

def test_configured_dataset_loader_rejects_corrupt_holdout_file(
    tmp_path, monkeypatch
) -> None:
    from reverse.data import loader

    config = {
        "source_snapshot_sha": "snapshot123",
        "github_raw_base": "https://raw.example/source",
        "local_readonly_clone": "",
        "additional_eval": {
            "filename": "additional_eval.csv",
            "source_path": "data/additional_eval.csv",
        },
    }
    tmp_path.joinpath("additional_eval.csv").write_text(
        "timestamp,open,high,low,close,volume" + chr(10)
        + "2026-01-05 09:00,100,101,99,100.5,1000" + chr(10)
        + "2026-01-05 09:05,100.5,101.5,0,101,1100" + chr(10),
        encoding="utf-8",
    )
    monkeypatch.setattr(loader, "RAW", tmp_path)
    monkeypatch.setattr(loader, "load_data_config", lambda: config)

    with pytest.raises(ValueError, match="Invalid configured OHLCV input"):
        loader.load_configured_dataset("additional_eval")
