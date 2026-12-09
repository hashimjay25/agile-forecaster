"""London calendar boundaries represented by aware UTC half-hours."""

from datetime import date, timedelta

import pandas as pd

from agile.config import Settings, utc


def delivery_slots(day: str | date, timezone: str = "Europe/London") -> pd.DatetimeIndex:
    start = pd.Timestamp(day).tz_localize(timezone)
    end = pd.Timestamp(start.date() + timedelta(days=1)).tz_localize(timezone)
    return pd.date_range(start, end, freq="30min", inclusive="left").tz_convert("UTC")


def issue_for(day: str | date, settings: Settings) -> pd.Timestamp:
    previous = pd.Timestamp(day).date() - timedelta(days=1)
    return (
        pd.Timestamp(previous)
        .tz_localize(settings.timezone)
        .replace(hour=settings.availability.issue_hour)
        .tz_convert("UTC")
    )


def publication_times(slots: pd.DatetimeIndex, settings: Settings) -> pd.DatetimeIndex:
    days = slots.tz_convert(settings.timezone).tz_localize(None).normalize()
    previous = days - pd.Timedelta(days=1)
    return (
        (previous + pd.Timedelta(hours=settings.availability.price_publication_hour))
        .tz_localize(settings.timezone)
        .tz_convert("UTC")
    )


def check_complete(frame: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> None:
    """Require the exact [start,end) UTC half-hour grid, including valid zero/negative prices."""
    start, end = utc(start), utc(end)
    if start.floor("30min") != start or end.floor("30min") != end or end <= start:
        raise ValueError("Window must be increasing and aligned to UTC half-hours")
    expected = pd.date_range(start, end, freq="30min", inclusive="left")
    actual = pd.DatetimeIndex(frame.valid_from)
    if actual.has_duplicates:
        raise ValueError("Duplicate delivery timestamps")
    missing, extra = expected.difference(actual), actual.difference(expected)
    if len(missing) or len(extra):
        raise ValueError(
            f"Incomplete window: expected {len(expected)}, got {len(actual)}; "
            f"missing={list(missing[:3])}, extra={list(extra[:3])}"
        )


def london_day_counts(slots: pd.DatetimeIndex, timezone: str) -> dict[str, int]:
    dates = pd.Series(slots.tz_convert(timezone).date)
    return {str(day): int(count) for day, count in dates.value_counts().sort_index().items()}
