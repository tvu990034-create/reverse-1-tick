import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def bars() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 400
    ts = pd.date_range("2024-01-02 02:00:00", periods=n, freq="5min")
    # skip lunch-like gaps every 50 bars
    price = 1000 + np.cumsum(rng.normal(0, 0.4, n))
    high = price + rng.uniform(0.1, 0.8, n)
    low = price - rng.uniform(0.1, 0.8, n)
    open_ = price + rng.normal(0, 0.1, n)
    close = price
    volume = rng.integers(100, 5000, n)
    return pd.DataFrame(
        {
            "timestamp": ts,
            "open": open_,
            "high": np.maximum(high, np.maximum(open_, close)),
            "low": np.minimum(low, np.minimum(open_, close)),
            "close": close,
            "volume": volume,
        }
    )
