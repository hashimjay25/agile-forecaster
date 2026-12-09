import numpy as np
import pandas as pd
import pytest

from agile.features.build import build_features
from agile.ingest.store import RawStore
from agile.time import delivery_slots, issue_for, publication_times


@pytest.mark.parametrize("day", ["2026-03-29", "2026-10-25"])
def test_future_unavailable_values_do_not_change_features(settings, day):
    settings.model.use_exogenous = True
    slots = delivery_slots(day)
    issue = issue_for(day, settings)
    history = pd.date_range(issue - pd.Timedelta(days=35), slots[-1], freq="30min")
    price = pd.DataFrame(
        {
            "valid_from": history,
            "valid_to": history + pd.Timedelta("30min"),
            "value_exc_vat": np.arange(len(history), dtype=float),
            "value_inc_vat": 1.0,
            "region": settings.region,
            "product_code": settings.products[0].code,
            "available_at": publication_times(history, settings),
        }
    )
    store = RawStore(settings)
    store._cache["octopus"] = price
    weather = pd.DataFrame(
        {
            "valid_from": slots.append(slots),
            "region": settings.region,
            "issued_at": [issue - pd.Timedelta("8h")] * len(slots) + [issue] * len(slots),
            "available_at": [issue] * len(slots) + [issue + pd.Timedelta("1h")] * len(slots),
            **{
                v: [1.0] * len(slots) + [9999.0] * len(slots)
                for v in settings.sources.weather_variables
            },
        }
    )
    carbon = pd.DataFrame(
        {
            "valid_from": slots.append(slots),
            "forecast": weather.temperature_2m,
            "actual": 999999.0,
            "available_at": weather.available_at,
        }
    )
    store._cache["weather"], store._cache["carbon"] = weather, carbon
    before = build_features(issue, slots, store)
    price.loc[price.available_at > issue, "value_exc_vat"] = -99999.0
    weather.loc[weather.available_at > issue, "temperature_2m"] = -99999.0
    carbon.loc[carbon.available_at > issue, "forecast"] = -99999.0
    carbon["actual"] = -99999.0
    after = build_features(issue, slots, store)
    pd.testing.assert_frame_equal(before, after)
    assert before.weather_temperature_2m.eq(1).all()
    assert before.carbon_forecast.eq(1).all()
    assert before.is_clock_change_day.eq(1).all()
    assert before.price_lag_1d.notna().all()
    # Published D-1 delivery after the issue is legitimate known-ahead input.
    assert (price.loc[price.available_at <= issue].valid_from > issue).any()
