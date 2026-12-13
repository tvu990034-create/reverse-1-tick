from __future__ import annotations

from datetime import datetime, timezone

import pytest

from reverse.validation.data_freshness import assess_data_freshness


def test_data_freshness_marks_old_source_bars_stale_without_mutating_dates() -> None:
    result = assess_data_freshness(
        datetime(2026, 11, 26, 7, 45),
        datetime(2026, 12, 8, 1, 34, tzinfo=timezone.utc),
        stale_after_days=5,
    )

    assert result["age_days"] == 12
    assert result["is_stale"] is True
    assert result["is_future_dated"] is False
    assert result["latest_bar_timestamp"] == "2026-11-26 07:45:00"


def test_data_freshness_threshold_is_inclusive_at_the_limit() -> None:
    result = assess_data_freshness(
        datetime(2026, 12, 3, 7, 45),
        datetime(2026, 12, 8, 1, 34, tzinfo=timezone.utc),
        stale_after_days=5,
    )

    assert result["age_days"] == 5
    assert result["is_stale"] is False


def test_data_freshness_rejects_invalid_timestamps_and_thresholds() -> None:
    with pytest.raises(ValueError):
        assess_data_freshness("not-a-date")

    with pytest.raises(ValueError):
        assess_data_freshness(datetime(2026, 11, 26), stale_after_days=-1)


def test_data_freshness_flags_future_dated_source_rows() -> None:
    result = assess_data_freshness(
        datetime(2026, 12, 10, 7, 45),
        datetime(2026, 12, 8, 1, 34, tzinfo=timezone.utc),
        stale_after_days=5,
    )

    assert result["age_days"] == -2
    assert result["is_stale"] is False
    assert result["is_future_dated"] is True
