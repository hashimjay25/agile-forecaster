"""Octopus half-hourly exc-VAT and inc-VAT rates; never filter by sign."""

import pandas as pd

from agile.config import Settings, utc
from agile.ingest.http import HttpClient
from agile.ingest.store import RawStore
from agile.io import event
from agile.time import check_complete, publication_times


def discover_products(client: HttpClient, available_at: pd.Timestamp) -> list[dict]:
    """Discover historical on-sale products using available_at, rather than today's catalogue."""
    rows = client.pages(
        f"{client.settings.sources.octopus}/products/",
        {"available_at": utc(available_at).isoformat(), "page_size": 250},
    )
    return [p for p in rows if p["code"].startswith("AGILE-") and p["direction"] == "IMPORT"]


def pull(
    settings: Settings, start: pd.Timestamp, end: pd.Timestamp, client: HttpClient | None = None
) -> pd.DataFrame:
    """Fetch an exact [start,end) grid in UTC; validate every page before persisting."""
    start, end = utc(start), utc(end)
    client = client or HttpClient(settings)
    pieces = []
    for product in settings.products:
        lower = max(start, utc(product.start))
        upper = min(end, utc(product.end)) if product.end else end
        if lower >= upper:
            continue
        tariff = f"E-1R-{product.code}-{settings.region}"
        rows = client.pages(
            f"{settings.sources.octopus}/products/{product.code}/electricity-tariffs/"
            f"{tariff}/standard-unit-rates/",
            {
                "period_from": lower.isoformat(),
                "period_to": upper.isoformat(),
                "page_size": settings.http.page_size,
            },
        )
        if not rows:
            raise ValueError(f"No tariff data for {product.code} in requested window")
        frame = pd.DataFrame(rows)
        for col in ("valid_from", "valid_to"):
            frame[col] = pd.to_datetime(frame[col], utc=True, errors="raise")
        frame = frame.loc[(frame.valid_from >= lower) & (frame.valid_from < upper)].copy()
        for col in ("value_exc_vat", "value_inc_vat"):
            frame[col] = pd.to_numeric(frame[col], errors="raise")
            if not frame[col].map(lambda value: float("-inf") < value < float("inf")).all():
                raise ValueError("Malformed non-finite unit rate")
        if not (frame.valid_to - frame.valid_from).eq(pd.Timedelta(minutes=30)).all():
            raise ValueError("Tariff rows must each describe a half-hour")
        frame["product_code"], frame["region"] = product.code, settings.region
        frame["available_at"] = publication_times(pd.DatetimeIndex(frame.valid_from), settings)
        pieces.append(frame.drop(columns=["payment_method"], errors="ignore").drop_duplicates())
    if not pieces:
        raise ValueError("Configured products do not cover the requested window")
    result = pd.concat(pieces, ignore_index=True).sort_values("valid_from").reset_index(drop=True)
    check_complete(result, start, end)
    return result


def ingest(settings: Settings, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    frame = pull(settings, start, end)
    RawStore(settings).write("octopus", frame)
    event("ingest_complete", source="octopus", rows=len(frame), start=start, end=end)
    return frame
