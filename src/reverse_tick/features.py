from __future__ import annotations

from collections import defaultdict, deque
import math

import numpy as np

from .events import TradeEvent

WINDOWS = (1, 2, 5, 10, 20, 50)
FEATURE_NAMES = (
    "log_volume", "log_intertrade_seconds", "history_count_log",
    "side_known", "side_buy", "side_sell",
    *(f"return_{window}_ticks" for window in WINDOWS),
    *(f"tick_imbalance_{window}_ticks" for window in WINDOWS),
    *(f"realized_volatility_{window}_ticks" for window in WINDOWS),
    *(f"mean_abs_return_{window}_ticks" for window in WINDOWS),
    "same_price_share_10_ticks", "price_run_length_log",
    "volume_mean_5_ticks_log", "volume_std_20_ticks_log",
)


def build_causal_features(events: list[TradeEvent]) -> tuple[np.ndarray, tuple[str, ...]]:
    """Create one feature row immediately after each observed trade event.

    Every feature uses the current trade and strictly earlier events from the
    same contract. Side is used only when normalized to BUY/SELL; raw source
    categories such as B/M/- are intentionally not interpreted as aggressor side.
    """
    matrix = np.zeros((len(events), len(FEATURE_NAMES)), dtype=np.float32)
    histories: dict[tuple[str, str | None], deque[TradeEvent]] = defaultdict(
        lambda: deque(maxlen=101)
    )
    name_to_index = {name: index for index, name in enumerate(FEATURE_NAMES)}

    for row, event in enumerate(events):
        # Unknown continuous aliases cannot be proven to remain the same expiry
        # across a roll. Give each such event an isolated history instead of
        # leaking prior-contract features into a later, unidentified contract.
        key = (event.symbol, event.contract_id if event.contract_id else f"__unknown_event_{row}")
        history = histories[key]
        previous = list(history)
        prices = np.asarray([item.price for item in previous] + [event.price], dtype=np.float64)
        volumes = np.asarray([item.volume for item in previous], dtype=np.float64)

        def put(name: str, value: float) -> None:
            matrix[row, name_to_index[name]] = np.float32(value if math.isfinite(value) else 0.0)

        put("log_volume", math.log1p(event.volume))
        put("history_count_log", math.log1p(len(previous)))
        if previous:
            elapsed = max(0.0, (event.timestamp_ns - previous[-1].timestamp_ns) / 1e9)
            put("log_intertrade_seconds", math.log1p(elapsed))
        else:
            put("log_intertrade_seconds", 0.0)

        side = (event.side or "").strip().upper()
        side_known = side in {"BUY", "SELL"}
        put("side_known", float(side_known))
        put("side_buy", float(side == "BUY"))
        put("side_sell", float(side == "SELL"))

        for window in WINDOWS:
            selected_prices = prices[-(window + 1):]
            selected_changes = np.diff(np.log(selected_prices)) if len(selected_prices) > 1 else np.asarray([], dtype=float)
            if len(selected_prices) > 1 and selected_prices[0] > 0:
                put(f"return_{window}_ticks", float(selected_prices[-1] / selected_prices[0] - 1.0))
            else:
                put(f"return_{window}_ticks", 0.0)
            directional = np.sign(selected_changes)
            denominator = max(1, int(np.count_nonzero(directional)))
            put(f"tick_imbalance_{window}_ticks", float(directional.sum() / denominator))
            put(f"realized_volatility_{window}_ticks", float(np.sqrt(np.square(selected_changes).sum())))
            put(f"mean_abs_return_{window}_ticks", float(np.abs(selected_changes).mean()) if len(selected_changes) else 0.0)

        recent_prices = prices[-10:]
        same_share = float(np.count_nonzero(recent_prices == event.price) / len(recent_prices))
        run_length = 1
        for prior in reversed(previous):
            if prior.price != event.price:
                break
            run_length += 1
        put("same_price_share_10_ticks", same_share)
        put("price_run_length_log", math.log1p(run_length))

        recent_volumes = volumes[-20:]
        put("volume_mean_5_ticks_log", math.log1p(float(volumes[-5:].mean())) if len(volumes) else 0.0)
        put("volume_std_20_ticks_log", math.log1p(float(recent_volumes.std(ddof=0))) if len(recent_volumes) else 0.0)

        history.append(event)

    if not np.isfinite(matrix).all():
        raise ValueError("causal feature matrix contains non-finite values")
    return matrix, tuple(FEATURE_NAMES)
