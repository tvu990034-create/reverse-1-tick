from __future__ import annotations

import numpy as np
import pandas as pd


def validate_ohlcv(df: pd.DataFrame) -> dict:
    """Validate timestamp ordering and complete, finite, internally consistent OHLCV rows.

    Validation is intentionally non-mutating: callers must decide whether to
    reject, repair, or quarantine bad rows rather than receiving silently
    modified market data.
    """
    issues: list[str] = []
    required = ["timestamp", "open", "high", "low", "close", "volume"]
    missing_columns = [col for col in required if col not in df.columns]
    if missing_columns:
        return {
            "ok": False,
            "issues": [f"missing column {col}" for col in missing_columns],
            "n": len(df),
            "duplicate_timestamps": 0,
            "missing_any": 0,
            "invalid_timestamp_rows": 0,
            "nonfinite_numeric_rows": 0,
            "invalid_ohlc_rows": 0,
            "nonpositive_price_rows": 0,
            "negative_volume_rows": 0,
        }

    n = len(df)
    if n == 0:
        issues.append("empty dataset")

    timestamps = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
    invalid_timestamp_rows = int(timestamps.isna().sum())
    if invalid_timestamp_rows:
        issues.append(f"invalid timestamps on {invalid_timestamp_rows} rows")

    valid_timestamps = timestamps.dropna()
    duplicate_timestamps = int(valid_timestamps.duplicated().sum())
    if duplicate_timestamps:
        issues.append(f"duplicate timestamps ({duplicate_timestamps})")
    if not valid_timestamps.is_monotonic_increasing:
        issues.append("timestamps not sorted")

    numeric_columns = ("open", "high", "low", "close", "volume")
    numeric = df.loc[:, numeric_columns].apply(
        lambda column: pd.to_numeric(column, errors="coerce")
    )
    numeric_values = numeric.to_numpy(dtype=float)
    finite_rows = np.isfinite(numeric_values).all(axis=1)
    nonfinite_numeric_rows = int((~finite_rows).sum())
    if nonfinite_numeric_rows:
        issues.append(
            f"non-finite or non-numeric OHLCV values on {nonfinite_numeric_rows} rows"
        )

    price_values = numeric.loc[:, ["open", "high", "low", "close"]].to_numpy(dtype=float)
    finite_price_rows = np.isfinite(price_values).all(axis=1)
    nonpositive_price_rows = int(
        (finite_price_rows & (price_values <= 0.0).any(axis=1)).sum()
    )
    if nonpositive_price_rows:
        issues.append(f"non-positive OHLC prices on {nonpositive_price_rows} rows")

    # Require the entire candle body and both wicks to lie inside [low, high].
    open_values = numeric["open"].to_numpy(dtype=float)
    high_values = numeric["high"].to_numpy(dtype=float)
    low_values = numeric["low"].to_numpy(dtype=float)
    close_values = numeric["close"].to_numpy(dtype=float)
    valid_positive_prices = finite_price_rows & (price_values > 0.0).all(axis=1)
    invalid_ohlc = valid_positive_prices & (
        (high_values < low_values)
        | (open_values < low_values)
        | (open_values > high_values)
        | (close_values < low_values)
        | (close_values > high_values)
    )
    invalid_ohlc_rows = int(invalid_ohlc.sum())
    if invalid_ohlc_rows:
        issues.append(f"ohlc inequalities violated on {invalid_ohlc_rows} rows")

    volume_values = numeric["volume"].to_numpy(dtype=float)
    negative_volume_rows = int((np.isfinite(volume_values) & (volume_values < 0.0)).sum())
    if negative_volume_rows:
        issues.append(f"negative volume on {negative_volume_rows} rows")

    missing_any = int(df.loc[:, required].isna().any(axis=1).sum())
    return {
        "ok": not issues,
        "issues": issues,
        "n": n,
        "start": str(df["timestamp"].iloc[0]) if n else None,
        "end": str(df["timestamp"].iloc[-1]) if n else None,
        "duplicate_timestamps": duplicate_timestamps,
        "missing_any": missing_any,
        "invalid_timestamp_rows": invalid_timestamp_rows,
        "nonfinite_numeric_rows": nonfinite_numeric_rows,
        "invalid_ohlc_rows": invalid_ohlc_rows,
        "nonpositive_price_rows": nonpositive_price_rows,
        "negative_volume_rows": negative_volume_rows,
    }


def overlap_report(primary: pd.DataFrame, other: pd.DataFrame) -> dict:
    a = set(pd.to_datetime(primary["timestamp"]))
    b = set(pd.to_datetime(other["timestamp"]))
    inter = a & b
    return {
        "primary_n": len(a),
        "other_n": len(b),
        "overlap_n": len(inter),
        "other_only_n": len(b - a),
        "overlap_fraction_of_other": (len(inter) / len(b)) if b else 0.0,
        "independent_holdout": len(inter) == 0,
    }
