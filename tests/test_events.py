from reverse_tick.events import canonicalize_events, next_same_contract_indices


def test_same_timestamp_uses_unique_exchange_sequence(trade_factory):
    events = [trade_factory(100, 102, seq=3), trade_factory(100, 100, seq=1), trade_factory(100, 101, seq=2)]
    ordered = canonicalize_events(events)
    assert [event.price for event in ordered] == [100, 101, 102]


def test_same_timestamp_without_complete_unique_sequence_preserves_source_order(trade_factory):
    events = [trade_factory(100, 102, seq=3), trade_factory(100, 100), trade_factory(100, 101, seq=2)]
    ordered = canonicalize_events(events)
    assert [event.price for event in ordered] == [102, 100, 101]


def test_duplicate_explicit_event_id_is_collapsed_but_same_values_without_id_survive(trade_factory):
    a = trade_factory(100, 100, event_id="x")
    b = trade_factory(100, 100, event_id="x")
    c = trade_factory(100, 100)
    d = trade_factory(100, 100)
    assert len(canonicalize_events([a, b, c, d])) == 3


def test_conflicting_duplicate_event_id_fails_closed(trade_factory):
    a = trade_factory(100, 100, event_id="x")
    b = trade_factory(101, 101, event_id="x")
    try:
        canonicalize_events([a, b])
    except ValueError as exc:
        assert "conflicting records" in str(exc)
    else:
        raise AssertionError("conflicting event IDs must raise")


def test_quotes_are_not_canonical_trade_events(trade_factory):
    events = [trade_factory(100, 100), trade_factory(101, 101, event_type="quote")]
    assert len(canonicalize_events(events)) == 1


def test_next_tick_is_matched_only_within_exact_contract(trade_factory):
    events = canonicalize_events([
        trade_factory(100, 100, contract="VN30F2601"),
        trade_factory(101, 200, contract="VN30F2602"),
        trade_factory(102, 101, contract="VN30F2601"),
    ])
    assert next_same_contract_indices(events) == [2, -1, -1]


def test_unknown_contract_never_gets_a_fabricated_match(trade_factory):
    events = canonicalize_events([
        trade_factory(100, 100, contract=None), trade_factory(101, 101, contract=None),
    ])
    assert next_same_contract_indices(events) == [-1, -1]


def test_out_of_order_timestamps_are_sorted_stably(trade_factory):
    events = canonicalize_events([trade_factory(200, 2), trade_factory(100, 1)])
    assert [event.timestamp_ns for event in events] == [100, 200]


def test_invalid_current_price_is_rejected(trade_factory):
    event = trade_factory(100, 0)
    try:
        canonicalize_events([event])
    except ValueError as exc:
        assert "price must be finite and positive" in str(exc)
    else:
        raise AssertionError("zero trade price must be rejected")


def test_negative_volume_is_rejected(trade_factory):
    event = trade_factory(100, 100, volume=-1)
    try:
        canonicalize_events([event])
    except ValueError as exc:
        assert "volume must be finite and non-negative" in str(exc)
    else:
        raise AssertionError("negative volume must be rejected")
