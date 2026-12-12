from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path
import re
from zoneinfo import ZoneInfo

import pandas as pd

from .events import TradeEvent, canonicalize_events

HF_FILE_PATTERN = re.compile(r"^(VN30F\d{4})_(\d{8})\.csv\.gz$")


def _timestamp_ns(value: str, source_timezone: str) -> int:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize(ZoneInfo(source_timezone))
    else:
        timestamp = timestamp.tz_convert("UTC")
    return int(timestamp.tz_convert("UTC").value)


def load_huggingface_files(paths: list[Path], source_timezone: str = "Asia/Ho_Chi_Minh") -> list[TradeEvent]:
    """Read source daily CSVs as matched trades; never interpret MarketOrderType."""
    events: list[TradeEvent] = []
    source_position = 0
    for path in sorted((Path(p) for p in paths), key=lambda p: p.name):
        match = HF_FILE_PATTERN.match(path.name)
        if match is None:
            raise ValueError(f"unexpected HF archive filename: {path.name}")
        contract_id = match.group(1)
        with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            required = {"DateTime", "Price", "Volume"}
            if not required.issubset(set(reader.fieldnames or [])):
                raise ValueError(f"{path.name}: missing required columns {sorted(required)}")
            for row_number, row in enumerate(reader, start=2):
                try:
                    event = TradeEvent(
                        timestamp_ns=_timestamp_ns(row["DateTime"], source_timezone),
                        price=float(row["Price"]),
                        volume=float(row["Volume"]),
                        symbol="VN30F1M",
                        contract_id=contract_id,
                        event_id=(row.get("TradeID") or row.get("MatchID") or None),
                        # MarketOrderType B/M/- is preserved in raw data but not interpreted.
                        side=None,
                        event_type="trade",
                        source_file=path.name,
                        source_row=row_number,
                    )
                except (TypeError, ValueError, KeyError) as exc:
                    raise ValueError(f"{path.name}:{row_number}: invalid trade row") from exc
                events.append(event)
                source_position += 1
    return canonicalize_events(events)


def load_dnse_json_pages(paths: list[Path], source_timezone: str = "Asia/Ho_Chi_Minh") -> list[TradeEvent]:
    """Load raw DNSE history-trades JSON pages; aliases without expiry stay unmatched."""
    events: list[TradeEvent] = []
    for path in sorted((Path(p) for p in paths)):
        payload = json.loads(path.read_text(encoding="utf-8"))
        pages = payload.get("pages")
        if pages is None:
            pages = [{"trades": payload.get("trades", [])}]
        row_number = 0
        for page in pages:
            if "raw_response_utf8" in page:
                page_payload = json.loads(page["raw_response_utf8"])
                page_trades = page_payload.get("trades") or page_payload.get("data") or []
            else:
                page_trades = page.get("trades", [])
            for row in page_trades:
                row_number += 1
                raw_symbol = str(row.get("symbol") or "").strip()
                contract_id = raw_symbol if re.fullmatch(r"VN30F\d{4}", raw_symbol) else None
                # A continuous alias such as VN30F1M is not an expiry identifier.
                # Keep it unknown rather than creating cross-roll matches.
                events.append(TradeEvent(
                    timestamp_ns=_timestamp_ns(str(row["time"]), source_timezone),
                    price=float(row["matchPrice"]),
                    volume=float(row["matchQtty"]),
                    symbol="VN30F1M",
                    contract_id=contract_id,
                    event_id=str(row.get("matchId") or row.get("tradeId") or "") or None,
                    side=(str(row.get("side", "")).upper() if str(row.get("side", "")).upper() in {"BUY", "SELL"} else None),
                    event_type="trade",
                    source_file=path.name,
                    source_row=row_number,
                ))
    return canonicalize_events(events)
