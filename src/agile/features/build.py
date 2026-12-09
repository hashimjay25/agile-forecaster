"""Issue-time-safe numeric features; prices are exc-VAT p/kWh."""

import holidays
import numpy as np
import pandas as pd

from agile.config import utc
from agile.ingest.store import RawStore
from agile.models.baseline import known_prices, local_lag


def build_features(
    issue_time: pd.Timestamp, target_slots: pd.DatetimeIndex, store: RawStore
) -> pd.DataFrame:
    """Build features using only information available at the aware UTC issue time.

    Delivery timestamps of forecasts may be future; their available_at must not
    be. No target label, observed weather or retrospective carbon actual is read.
    """
    issue = utc(issue_time)
    if target_slots.tz is None or target_slots.has_duplicates:
        raise ValueError("Target slots must be unique timezone-aware instants")
    slots = target_slots.tz_convert("UTC")
    if (slots <= issue).any():
        raise ValueError("Every target slot must follow the forecast issue time")
    settings = store.settings
    local = slots.tz_convert(settings.timezone)
    hour = local.hour + local.minute / 60
    frame = pd.DataFrame(index=slots)
    frame["local_hour"] = hour
    frame["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    frame["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    frame["day_of_week"] = local.dayofweek
    frame["is_weekend"] = (local.dayofweek >= 5).astype(int)
    frame["month"] = local.month
    frame["day_of_year_sin"] = np.sin(2 * np.pi * local.dayofyear / 365.25)
    frame["day_of_year_cos"] = np.cos(2 * np.pi * local.dayofyear / 365.25)
    uk_holidays = holidays.UK(subdiv="England", years=sorted(set(local.year)))
    frame["is_bank_holiday"] = [int(day in uk_holidays) for day in local.date]
    midnight = local.normalize()
    tomorrow = midnight + pd.DateOffset(days=1)
    frame["is_clock_change_day"] = (
        (tomorrow.tz_convert("UTC") - midnight.tz_convert("UTC")) != pd.Timedelta(days=1)
    ).astype(int)
    frame["utc_offset_hours"] = [stamp.utcoffset().total_seconds() / 3600 for stamp in local]
    prices = known_prices(store, issue)
    for days in (1, 2, 7):
        frame[f"price_lag_{days}d"] = local_lag(prices, slots, days, settings.timezone)
    # Rolling statistics are about elapsed history, excluding future delivery even if published.
    for days in (7, 28):
        history = prices.loc[
            (prices.valid_from < issue) & (prices.valid_from >= issue - pd.Timedelta(days=days)),
            "value_exc_vat",
        ]
        frame[f"price_mean_{days}d"] = history.mean()
        frame[f"price_std_{days}d"] = history.std()
    if settings.model.use_exogenous:
        for source, columns in [
            ("weather", settings.sources.weather_variables),
            ("carbon", ["forecast"]),
        ]:
            data = store.read(source)
            if data.empty:
                raise ValueError(f"Exogenous features enabled but {source} has no snapshots")
            data = data.loc[data.available_at <= issue]
            if source == "weather":
                data = data.loc[data.issued_at <= issue]
            latest = data.sort_values("available_at").drop_duplicates("valid_from", keep="last")
            values = latest.set_index("valid_from").reindex(slots)
            for col in columns:
                frame[f"{source}_{col}"] = values[col].to_numpy(dtype=float)
    frame.attrs["issue_time"] = issue.isoformat()
    frame.attrs["information_cutoff"] = issue.isoformat()
    return frame.astype(float)
