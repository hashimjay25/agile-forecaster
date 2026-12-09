import pandas as pd
import pytest

from agile.time import check_complete, delivery_slots, london_day_counts


@pytest.mark.parametrize("day,count", [("2026-03-29", 46), ("2026-10-25", 50)])
def test_clock_changes(day, count):
    slots = delivery_slots(day)
    assert len(slots) == count
    assert london_day_counts(slots, "Europe/London") == {day: count}
    check_complete(pd.DataFrame({"valid_from": slots}), slots[0], slots[-1] + pd.Timedelta("30min"))


def test_full_utc_year():
    slots = pd.date_range("2025-11-01", "2026-11-01", inclusive="left", freq="30min", tz="UTC")
    assert len(slots) == 365 * 48
    check_complete(pd.DataFrame({"valid_from": slots}), slots[0], pd.Timestamp("2026-11-01T00:00Z"))
    with pytest.raises(ValueError, match="Incomplete"):
        check_complete(
            pd.DataFrame({"valid_from": slots[1:]}), slots[0], pd.Timestamp("2026-11-01T00:00Z")
        )
    with pytest.raises(ValueError, match="Duplicate"):
        check_complete(
            pd.DataFrame({"valid_from": slots.append(slots[:1])}),
            slots[0],
            pd.Timestamp("2026-11-01T00:00Z"),
        )
