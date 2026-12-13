from __future__ import annotations

import numpy as np
import pandas as pd
import yaml

from reverse.paths import CONFIG


def load_execution_config() -> dict:
    with (CONFIG / "execution.yaml").open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def session_flags(ts: pd.Series) -> pd.DataFrame:
    minutes = ts.dt.hour * 60 + ts.dt.minute
    morning = (minutes >= 2 * 60) & (minutes <= 4 * 60 + 30)
    afternoon = (minutes >= 6 * 60) & (minutes <= 7 * 60 + 45)
    return pd.DataFrame(
        {
            "tod_minutes": minutes.astype(float),
            "is_morning": morning.astype(float),
            "is_afternoon": afternoon.astype(float),
            "is_session": (morning | afternoon).astype(float),
        },
        index=ts.index,
    )


def build_labeled_frame(ohlcv: pd.DataFrame, bar_minutes: int = 5) -> pd.DataFrame:
    """Label the next contiguous candle, excluding gaps and invalid prices.

    A target is eligible only when both next-candle prices are finite and
    strictly positive, the timestamp step is exact, and the open-to-close
    return is non-zero. Dojis remain explicitly untradeable for the canonical
    directional-accuracy metric.
    """
    if not isinstance(bar_minutes, (int, np.integer)) or isinstance(bar_minutes, bool) or bar_minutes <= 0:
        raise ValueError("bar_minutes must be a positive integer")
    required = ("timestamp", "open", "close")
    missing = [column for column in required if column not in ohlcv.columns]
    if missing:
        raise ValueError(f"cannot build labels; missing columns: {missing}")

    df = ohlcv.copy().reset_index(drop=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df["open"] = pd.to_numeric(df["open"], errors="coerce")
    df["close"] = pd.to_numeric(df["close"], errors="coerce")

    delta = df["timestamp"].shift(-1) - df["timestamp"]
    contiguous = delta.eq(pd.Timedelta(minutes=int(bar_minutes))).fillna(False)

    next_open = df["open"].shift(-1)
    next_close = df["close"].shift(-1)
    valid_next_prices = (
        np.isfinite(next_open.to_numpy(dtype=float))
        & np.isfinite(next_close.to_numpy(dtype=float))
        & (next_open.to_numpy(dtype=float) > 0.0)
        & (next_close.to_numpy(dtype=float) > 0.0)
    )
    safe_next_open = next_open.where(
        np.isfinite(next_open) & (next_open > 0.0), np.nan
    )
    next_ret = (next_close - next_open) / safe_next_open
    finite_return = np.isfinite(next_ret.to_numpy(dtype=float))
    directional = np.sign(next_ret.to_numpy(dtype=float)) != 0.0
    tradeable = (
        contiguous.to_numpy(dtype=bool)
        & valid_next_prices
        & finite_return
        & directional
    )

    df["next_open"] = next_open
    df["next_close"] = next_close
    df["next_oc_return"] = next_ret
    df["tradeable"] = tradeable
    df["y_direction"] = np.sign(df["next_oc_return"]).where(df["tradeable"], np.nan)

    flags = session_flags(df["timestamp"])
    df = pd.concat([df, flags], axis=1)
    df["session_break"] = (~contiguous).astype(float)
    return df
