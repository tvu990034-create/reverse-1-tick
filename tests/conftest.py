from __future__ import annotations

import pytest

from reverse_tick.events import TradeEvent


@pytest.fixture
def trade_factory():
    def make(ts, price, *, seq=None, event_id=None, contract="VN30F2601", symbol="VN30F1M",
             volume=1.0, side=None, event_type="trade", source="fixture.csv", row=0):
        return TradeEvent(
            timestamp_ns=int(ts), price=float(price), volume=float(volume),
            symbol=symbol, contract_id=contract, sequence=seq, event_id=event_id,
            side=side, event_type=event_type, source_file=source, source_row=row,
        )
    return make
