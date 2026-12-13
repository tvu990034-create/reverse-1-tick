from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd


def assess_data_freshness(
    latest_bar_timestamp: object,
    as_of: datetime | pd.Timestamp | None = None,
    stale_after_days: int = 5,
) -> dict[str, object]:
    """Describe source-bar age without changing benchmark eligibility or scores.

    Source candle timestamps do not include timezone metadata. Calendar-date
    comparison with the UTC run date is used only for a multi-day warning.
    """
    if stale_after_days < 0:
        raise ValueError("stale_after_days must be non-negative")

    latest = pd.Timestamp(latest_bar_timestamp)
    if pd.isna(latest):
        raise ValueError("latest_bar_timestamp must be a valid timestamp")

    observed_at = pd.Timestamp(as_of if as_of is not None else datetime.now(timezone.utc))
    if pd.isna(observed_at):
        raise ValueError("as_of must be a valid timestamp")

    if latest.tzinfo is not None:
        latest = latest.tz_convert("UTC").tz_localize(None)
    if observed_at.tzinfo is not None:
        observed_at = observed_at.tz_convert("UTC").tz_localize(None)

    age_days = int((observed_at.date() - latest.date()).days)
    return {
        "latest_bar_timestamp": latest.isoformat(sep=" "),
        "as_of_utc": observed_at.isoformat(sep=" "),
        "age_days": age_days,
        "stale_after_days": int(stale_after_days),
        "is_stale": age_days > stale_after_days,
        "is_future_dated": age_days < 0,
    }
