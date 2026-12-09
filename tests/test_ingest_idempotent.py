import pandas as pd
import pytest

from agile.ingest.octopus import pull
from agile.ingest.store import RawStore


class FakeClient:
    def pages(self, url, params):
        slots = pd.date_range(
            params["period_from"], params["period_to"], inclusive="left", freq="30min"
        )
        return [
            {
                "valid_from": slot.isoformat(),
                "valid_to": (slot + pd.Timedelta("30min")).isoformat(),
                "value_exc_vat": [-1.0, 0.0, 12.0][i % 3],
                "value_inc_vat": [-1.05, 0.0, 12.6][i % 3],
                "payment_method": None,
            }
            for i, slot in enumerate(slots)
        ]


def test_idempotent_and_immutable(settings):
    start, end = pd.Timestamp("2026-01-01T00:00Z"), pd.Timestamp("2026-01-02T00:00Z")
    frame = pull(settings, start, end, FakeClient())
    store = RawStore(settings)
    store.write("octopus", frame)
    store.write("octopus", frame)
    assert len(store.prices()) == 48
    assert not store.prices().duplicated(["product_code", "region", "valid_from"]).any()
    assert 0 in store.prices().value_exc_vat.values
    with store.duckdb() as connection:
        assert connection.sql("select count(*) from observations").fetchone()[0] == 48
    changed = frame.copy()
    changed.loc[0, "value_exc_vat"] = 999
    with pytest.raises(ValueError, match="Conflicting"):
        store.write("octopus", changed)


def test_incomplete_pull_is_not_written(settings):
    class Empty:
        def pages(self, url, params):
            return []

    with pytest.raises(ValueError, match="No tariff data"):
        pull(
            settings,
            pd.Timestamp("2026-01-01T00:00Z"),
            pd.Timestamp("2026-01-02T00:00Z"),
            Empty(),
        )
    assert RawStore(settings).read("octopus").empty
