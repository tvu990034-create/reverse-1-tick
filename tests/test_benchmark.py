import json

from reverse_tick.benchmark import run_benchmark, month_range
from reverse_tick.events import canonicalize_events


def test_month_range_includes_all_requested_calendar_months():
    assert month_range("2023-12", "2024-02") == ["2023-12", "2024-01", "2024-02"]


def test_benchmark_targets_the_next_actual_same_contract_trade(tmp_path, trade_factory):
    from datetime import datetime, timezone
    base = int(datetime(2024, 1, 2, 2, 0, tzinfo=timezone.utc).timestamp() * 1e9)
    events = []
    for i in range(120):
        events.append(trade_factory(base + i * 1000, 100 + (i % 3), seq=i,
                                    event_id=f"e{i}", source="a.csv", row=i + 2))
    events = canonicalize_events(events)
    output = tmp_path / "out"
    report = run_benchmark(events, output, start_month="2024-01", end_month="2024-01", min_training_rows=100)
    ledger = (output / "prediction_ledger.csv").read_text()
    assert "outcome_event_id" in ledger
    assert report["overall"]["eligible_oos_decisions"] == 120
    assert report["overall"]["predictions_generated"] == 120
    assert report["overall"]["actual_next_tick_available"] == 119
    assert report["overall"]["scored_decisions"] == 119
    assert report["overall"]["final_scoring_coverage"] == 119 / 120
    saved = json.loads((output / "overall.json").read_text())
    assert saved["target"] == "sign(next_trade_price - current_trade_price)"
    assert saved["source_completeness_verified"] is False
    assert (output / "monthly.json").exists()
    assert (output / "yearly.csv").exists()
    assert (output / "overall_summary.json").exists()


def test_benchmark_keeps_empty_months_as_na(tmp_path, trade_factory):
    from datetime import datetime, timezone
    base = int(datetime(2025, 1, 2, 2, 0, tzinfo=timezone.utc).timestamp() * 1e9)
    events = canonicalize_events([trade_factory(base, 100, event_id="one")])
    report = run_benchmark(events, tmp_path / "out", start_month="2024-12", end_month="2025-01")
    assert len(report["monthly"]) == 2
    assert report["monthly"][0]["eligible"] == 0
    assert report["monthly"][0]["conditional_da"] is None
    assert report["monthly"][1]["eligible"] == 1


def test_training_label_must_mature_strictly_before_month_cutoff():
    import numpy as np
    from reverse_tick.benchmark import mature_training_mask
    cutoff = 100
    current = np.array([10, 20, 30, 100, 101], dtype=np.int64)
    outcome = np.array([20, 99, 100, 120, 130], dtype=np.int64)
    mask = mature_training_mask(current, outcome, cutoff)
    assert mask.tolist() == [True, True, False, False, False]


def test_prediction_precedes_next_same_timestamp_event_by_canonical_index(trade_factory):
    from reverse_tick.events import next_same_contract_indices
    events = canonicalize_events([
        trade_factory(100, 100, seq=1, event_id="first"),
        trade_factory(100, 101, seq=2, event_id="next"),
    ])
    next_index = next_same_contract_indices(events)[0]
    assert next_index == 1
    assert events[next_index].timestamp_ns == events[0].timestamp_ns
    assert events[next_index].sequence > events[0].sequence
