"""NESO national forecasts and actuals (gCO2/kWh).

The archive does not expose original forecast issuance. Archived forecasts are
therefore only available from retrieval, never retrospectively used as day-ahead
features. Capture live snapshots before issue time to enable this feature.
"""

import pandas as pd

from agile.config import Settings, utc
from agile.ingest.http import HttpClient
from agile.ingest.store import RawStore
from agile.io import event
from agile.time import check_complete


def ingest(
    settings: Settings, start: pd.Timestamp, end: pd.Timestamp, client: HttpClient | None = None
) -> pd.DataFrame:
    start, end = utc(start), utc(end)
    if end <= start:
        raise ValueError("End must follow start")
    client = client or HttpClient(settings)
    pieces = []
    lower = start
    retrieved = pd.Timestamp.now(tz="UTC")
    while lower < end:
        upper = min(lower + pd.Timedelta(days=14), end)
        payload = client.get(
            f"{settings.sources.carbon}/intensity/"
            f"{lower.strftime('%Y-%m-%dT%H:%MZ')}/{upper.strftime('%Y-%m-%dT%H:%MZ')}"
        )
        rows = [
            {
                "valid_from": row["from"],
                "valid_to": row["to"],
                "forecast": row["intensity"]["forecast"],
                "actual": row["intensity"]["actual"],
            }
            for row in payload["data"]
        ]
        if not rows:
            raise ValueError("Empty carbon response")
        frame = pd.DataFrame(rows)
        for col in ("valid_from", "valid_to"):
            frame[col] = pd.to_datetime(frame[col], utc=True)
        frame = frame.loc[(frame.valid_from >= lower) & (frame.valid_from < upper)].copy()
        frame["region"] = "national"
        frame["retrieved_at"] = retrieved
        frame["available_at"] = retrieved
        for col in ("forecast", "actual"):
            frame[col] = pd.to_numeric(frame[col], errors="raise")
        if frame.forecast.isna().any():
            raise ValueError("Carbon forecast contains missing values")
        pieces.append(frame)
        lower = upper
    result = pd.concat(pieces, ignore_index=True)
    check_complete(result, start, end)
    RawStore(settings).write("carbon", result)
    event("ingest_complete", source="carbon", rows=len(result), historical_asof_usable=False)
    return result
