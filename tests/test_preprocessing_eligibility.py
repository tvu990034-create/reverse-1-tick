from __future__ import annotations

import pandas as pd

from reverse.data.preprocessing import build_labeled_frame


def test_tradeable_excludes_dojis_session_gaps_and_unlabeled_last_bar() -> None:
    bars = pd.DataFrame(
        {
            "timestamp": [
                "2026-01-05 02:00:00",
                "2026-01-05 02:05:00",
                "2026-01-05 02:10:00",
                "2026-01-05 02:15:00",
                "2026-01-05 02:30:00",
            ],
            "open": [100.0, 100.0, 100.0, 101.0, 100.0],
            "high": [101.0, 100.5, 101.0, 101.5, 101.0],
            "low": [99.5, 99.5, 99.5, 99.5, 99.5],
            "close": [100.5, 100.0, 100.5, 100.0, 100.5],
            "volume": [1000.0] * 5,
        }
    )

    labeled = build_labeled_frame(bars, bar_minutes=5)

    # Bar 0 points to a doji; bars 1-2 point to non-doji contiguous bars.
    # Bar 3 points across a 15-minute gap; bar 4 has no next-bar label.
    assert labeled["tradeable"].tolist() == [False, True, True, False, False]
    assert labeled.loc[0, "next_oc_return"] == 0.0
    assert pd.isna(labeled.loc[4, "next_oc_return"])
