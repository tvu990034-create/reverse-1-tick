import numpy as np

from reverse_tick.events import canonicalize_events
from reverse_tick.features import build_causal_features


def test_future_events_do_not_change_prior_feature_rows(trade_factory):
    base = canonicalize_events([trade_factory(1_000_000_000, 100), trade_factory(2_000_000_000, 101)])
    extended = canonicalize_events(base + [trade_factory(3_000_000_000, 900, volume=999)])
    x1, names1 = build_causal_features(base)
    x2, names2 = build_causal_features(extended)
    assert names1 == names2
    np.testing.assert_array_equal(x1, x2[:len(base)])


def test_tick_feature_row_includes_current_trade_and_prior_ticks(trade_factory):
    events = canonicalize_events([trade_factory(1_000_000_000, 100), trade_factory(2_000_000_000, 110)])
    features, names = build_causal_features(events)
    assert features.shape == (2, len(names))
    assert features[1, names.index("return_1_ticks")] > 0
    assert features[1, names.index("history_count_log")] > 0


def test_unknown_side_categories_are_not_assumed_buy_or_sell(trade_factory):
    events = canonicalize_events([trade_factory(1, 100, side="B")])
    features, names = build_causal_features(events)
    assert features[0, names.index("side_known")] == 0
    assert features[0, names.index("side_buy")] == 0
    assert features[0, names.index("side_sell")] == 0


def test_unknown_contract_events_do_not_share_history(trade_factory):
    events = canonicalize_events([
        trade_factory(1, 100, contract=None), trade_factory(2, 101, contract=None),
    ])
    features, names = build_causal_features(events)
    assert features[1, names.index("history_count_log")] == 0
