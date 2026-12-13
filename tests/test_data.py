from reverse.data.preprocessing import build_labeled_frame
from reverse.data.validator import overlap_report, validate_ohlcv


def test_ohlcv_ok(bars):
    report = validate_ohlcv(bars)
    assert report["ok"]
    assert report["n"] == len(bars)


def test_last_bar_has_no_label(bars):
    labeled = build_labeled_frame(bars)
    assert not bool(labeled["tradeable"].iloc[-1])
    assert labeled["tradeable"].iloc[:-1].all() or labeled["tradeable"].sum() >= len(bars) - 5


def test_label_matches_next_open_close(bars):
    labeled = build_labeled_frame(bars)
    i = 10
    expected = (bars.loc[i + 1, "close"] - bars.loc[i + 1, "open"]) / bars.loc[i + 1, "open"]
    assert abs(labeled.loc[i, "next_oc_return"] - expected) < 1e-12


def test_overlap_detects_shared_timestamps(bars):
    other = bars.iloc[-20:].copy()
    report = overlap_report(bars, other)
    assert report["overlap_n"] == 20
    assert report["independent_holdout"] is False
