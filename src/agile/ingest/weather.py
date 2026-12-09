"""Archived ECMWF individual runs, not observations or stitched near-analysis weather."""

import pandas as pd

from agile.config import Settings, utc
from agile.ingest.http import HttpClient
from agile.ingest.store import RawStore
from agile.io import event
from agile.time import check_complete


def ingest(
    settings: Settings, start: pd.Timestamp, end: pd.Timestamp, client: HttpClient | None = None
) -> pd.DataFrame:
    """Pull 00 UTC runs in [start,end), with an explicit conservative availability delay."""
    start, end = utc(start), utc(end)
    if start != start.normalize() or end != end.normalize() or end <= start:
        raise ValueError("Weather run windows must be increasing UTC midnight boundaries")
    client = client or HttpClient(settings)
    pieces = []
    for run in pd.date_range(start, end, inclusive="left", freq="D"):
        payload = client.get(
            settings.sources.weather,
            {
                "latitude": settings.latitude,
                "longitude": settings.longitude,
                "run": run.strftime("%Y-%m-%dT%H:%M"),
                "hourly": ",".join(settings.sources.weather_variables),
                "models": settings.sources.weather_model,
                "forecast_days": 3,
                "timezone": "UTC",
            },
        )
        hourly = pd.DataFrame(payload["hourly"])
        hourly["valid_from"] = pd.to_datetime(hourly.pop("time"), utc=True)
        hourly = hourly.set_index("valid_from")
        expected = pd.date_range(run, run + pd.Timedelta(days=3), freq="h", inclusive="left")
        if not hourly.index.equals(expected):
            raise ValueError(f"Weather run {run} has incomplete hourly coverage")
        missing = hourly[settings.sources.weather_variables].isna()
        # Accumulated radiation has no preceding interval at initialisation.
        if "shortwave_radiation" in missing:
            missing.loc[run, "shortwave_radiation"] = False
        if missing.any().any():
            raise ValueError("Weather run contains missing variables")
        slots = pd.date_range(run, run + pd.Timedelta(days=3), freq="30min", inclusive="left")
        frame = hourly.reindex(slots, method="ffill").rename_axis("valid_from").reset_index()
        frame["valid_to"] = frame.valid_from + pd.Timedelta(minutes=30)
        frame["region"] = settings.region
        frame["issued_at"] = run
        frame["available_at"] = run + pd.Timedelta(hours=settings.availability.weather_delay_hours)
        check_complete(frame, run, run + pd.Timedelta(days=3))
        pieces.append(frame)
    result = pd.concat(pieces, ignore_index=True)
    RawStore(settings).write("weather", result)
    event("ingest_complete", source="weather", runs=len(pieces), rows=len(result))
    return result
