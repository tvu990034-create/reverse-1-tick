from datetime import datetime, timezone


def test_naive_source_timestamp_uses_configured_vietnam_timezone():
    from reverse_tick.io import _timestamp_ns
    observed = _timestamp_ns("2025-09-15 09:00:00", "Asia/Ho_Chi_Minh")
    expected = int(datetime(2025, 9, 15, 2, 0, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    assert observed == expected


def test_explicit_utc_timestamp_is_not_localized_twice():
    from reverse_tick.io import _timestamp_ns
    observed = _timestamp_ns("2025-09-15T02:00:00Z", "Asia/Ho_Chi_Minh")
    expected = int(datetime(2025, 9, 15, 2, 0, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    assert observed == expected


def test_dnse_raw_response_body_is_parsed_but_alias_contract_stays_unknown(tmp_path):
    import json
    from reverse_tick.io import load_dnse_json_pages
    raw = json.dumps({"trades": [
        {"time": "2025-09-15T09:00:00", "matchPrice": 1000, "matchQtty": 2,
         "symbol": "VN30F1M", "side": "BUY", "matchId": "m1"},
        {"time": "2025-09-15T09:00:01", "matchPrice": 1001, "matchQtty": 3,
         "symbol": "VN30F1M", "side": "SELL", "matchId": "m2"},
    ]})
    path = tmp_path / "dnse_20250915.json"
    path.write_text(json.dumps({"pages": [{"raw_response_utf8": raw}]}), encoding="utf-8")
    events = load_dnse_json_pages([path])
    assert len(events) == 2
    assert events[0].contract_id is None
    assert events[0].side == "BUY"
    from reverse_tick.events import next_same_contract_indices
    assert next_same_contract_indices(events) == [-1, -1]


def test_dnse_rows_with_missing_quantity_fail_closed(tmp_path):
    import json
    import pytest
    from reverse_tick.io import load_dnse_json_pages
    path = tmp_path / "dnse_20250915.json"
    path.write_text(json.dumps({"trades": [
        {"time": "2025-09-15T09:00:00", "matchPrice": 1000, "symbol": "VN30F1M"}
    ]}), encoding="utf-8")
    with pytest.raises(KeyError):
        load_dnse_json_pages([path])


def test_huggingface_daily_file_preserves_exact_expiry_and_rows(tmp_path):
    import csv
    import gzip
    from reverse_tick.io import load_huggingface_files
    path = tmp_path / "VN30F2601_20260105.csv.gz"
    with gzip.open(path, "wt", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["DateTime", "Price", "Volume", "MarketOrderType"])
        writer.writeheader()
        writer.writerow({"DateTime": "2026-01-05 09:00:00.001", "Price": "1000", "Volume": "1", "MarketOrderType": "B"})
        writer.writerow({"DateTime": "2026-01-05 09:00:00.001", "Price": "1000", "Volume": "1", "MarketOrderType": "B"})
    events = load_huggingface_files([path])
    assert len(events) == 2  # same-value rows are not dropped without a provider event ID
    assert events[0].contract_id == "VN30F2601"
    assert events[0].side is None  # raw B category is not assigned an aggressor meaning
