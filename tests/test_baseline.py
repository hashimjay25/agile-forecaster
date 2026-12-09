import numpy as np
import pandas as pd

from agile.models.baseline import local_lag


def test_same_local_slot_across_spring_clock_change():
    history = pd.date_range("2026-03-28T00:00Z", periods=48, freq="30min")
    prices = pd.DataFrame({"valid_from": history, "value_exc_vat": np.arange(48)})
    slots = pd.DatetimeIndex(["2026-03-29T11:00Z"])
    assert local_lag(prices, slots, 1, "Europe/London")[0] == 24
