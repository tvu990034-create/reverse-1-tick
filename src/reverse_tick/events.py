from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Iterable

TRADE_EVENT_TYPES = {"trade", "matched_trade", "match", "matched trade", "execution"}


@dataclass(frozen=True, slots=True)
class TradeEvent:
    timestamp_ns: int
    price: float
    volume: float
    symbol: str
    contract_id: str | None
    sequence: int | None = None
    event_id: str | None = None
    side: str | None = None
    event_type: str = "trade"
    source_file: str = ""
    source_row: int = 0

    def validate(self) -> None:
        if int(self.timestamp_ns) < 0:
            raise ValueError("timestamp_ns must be a non-negative UTC epoch value")
        if not isfinite(float(self.price)) or float(self.price) <= 0:
            raise ValueError("trade price must be finite and positive")
        if not isfinite(float(self.volume)) or float(self.volume) < 0:
            raise ValueError("trade volume must be finite and non-negative")
        if not self.symbol:
            raise ValueError("symbol is required")
        if self.sequence is not None and int(self.sequence) < 0:
            raise ValueError("sequence must be non-negative")


def canonicalize_events(events: Iterable[TradeEvent]) -> list[TradeEvent]:
    """Filter to trades and deterministically order them without timestamp deduplication.

    Primary order is exchange timestamp. For a same-timestamp group, exchange
    sequence is used only when every event has a distinct sequence; otherwise
    the original source order is retained for the whole group. Exact repeated
    event IDs are collapsed; conflicting records with one ID fail closed.
    Rows without an event ID are never removed merely because their values match.
    """
    indexed: list[tuple[int, TradeEvent]] = []
    for source_position, event in enumerate(events):
        if event.event_type.strip().lower() not in TRADE_EVENT_TYPES:
            continue
        event.validate()
        indexed.append((source_position, event))

    # Timestamp ordering is stable, so source order remains the tie-breaker.
    indexed.sort(key=lambda pair: pair[1].timestamp_ns)

    ordered: list[TradeEvent] = []
    start = 0
    while start < len(indexed):
        end = start + 1
        timestamp = indexed[start][1].timestamp_ns
        while end < len(indexed) and indexed[end][1].timestamp_ns == timestamp:
            end += 1
        group = indexed[start:end]
        sequences = [event.sequence for _, event in group]
        if all(value is not None for value in sequences) and len(set(sequences)) == len(sequences):
            group.sort(key=lambda pair: (int(pair[1].sequence), pair[0]))
        # Else preserve stable source order for every event at this timestamp.
        ordered.extend(event for _, event in group)
        start = end

    by_id: dict[str, TradeEvent] = {}
    result: list[TradeEvent] = []
    for event in ordered:
        if event.event_id:
            previous = by_id.get(event.event_id)
            if previous is not None:
                comparable = (
                    previous.timestamp_ns, previous.price, previous.volume,
                    previous.symbol, previous.contract_id, previous.sequence,
                    previous.side, previous.event_type,
                )
                current = (
                    event.timestamp_ns, event.price, event.volume, event.symbol,
                    event.contract_id, event.sequence, event.side, event.event_type,
                )
                if comparable != current:
                    raise ValueError(f"conflicting records share event_id={event.event_id!r}")
                continue
            by_id[event.event_id] = event
        result.append(event)
    return result


def next_same_contract_indices(events: list[TradeEvent]) -> list[int]:
    """Index of the next later trade for the exact same symbol and contract.

    A missing contract identity is deliberately not matched: a continuous alias
    such as VN30F1M cannot prove that two trades belong to the same expiry.
    """
    result = [-1] * len(events)
    next_by_key: dict[tuple[str, str], int] = {}
    for index in range(len(events) - 1, -1, -1):
        event = events[index]
        if event.contract_id:
            key = (event.symbol, event.contract_id)
            result[index] = next_by_key.get(key, -1)
            next_by_key[key] = index
    return result
