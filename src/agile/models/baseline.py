"""Seasonal-naive prices (exc-VAT p/kWh), respecting historical publication."""

import numpy as np
import pandas as pd

from agile.config import utc
from agile.ingest.store import RawStore


def known_prices(store: RawStore, issue_time: pd.Timestamp) -> pd.DataFrame:
    """Use availability, not delivery time, to select already-published prices."""
    frame = store.prices()
    return frame.loc[frame.available_at <= utc(issue_time)].copy()


def local_lag(
    prices: pd.DataFrame, slots: pd.DatetimeIndex, days: int, timezone: str
) -> np.ndarray:
    """Same London wall-clock slot days ago, in p/kWh.

    Autumn duplicate hours are averaged. A missing spring half-hour uses the
    nearest preceding/following half-hour within 30 minutes, never a future day.
    """
    local_index = pd.DatetimeIndex(prices.valid_from).tz_convert(timezone).tz_localize(None)
    series = pd.Series(prices.value_exc_vat.to_numpy(), index=local_index)
    series = series.groupby(level=0).mean().sort_index()
    wanted = slots.tz_convert(timezone).tz_localize(None) - pd.Timedelta(days=days)
    return series.reindex(wanted, method="nearest", tolerance=pd.Timedelta("30min")).to_numpy()


def predict(store: RawStore, issue_time: pd.Timestamp, slots: pd.DatetimeIndex) -> pd.DataFrame:
    prices = known_prices(store, issue_time)
    result = pd.DataFrame(index=slots)
    for days in (1, 7):
        result[f"naive_{days}d"] = local_lag(prices, slots, days, store.settings.timezone)
    if result.isna().any().any():
        raise ValueError("Insufficient already-published history for seasonal baselines")
    return result
