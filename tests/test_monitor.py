import pandas as pd

from agile.forecast.predict import append_log
from agile.ingest.store import RawStore
from agile.io import write_json
from agile.monitor.drift import monitor
from agile.time import publication_times


def test_drift_threshold_and_delayed_labels(settings):
    asof = pd.Timestamp("2026-01-10T00:00Z")
    slots = pd.date_range("2026-01-02T00:00Z", "2026-01-10T00:00Z", freq="30min", inclusive="left")
    raw = pd.DataFrame(
        {
            "valid_from": slots,
            "valid_to": slots + pd.Timedelta("30min"),
            "value_exc_vat": 2.0,
            "value_inc_vat": 2.1,
            "product_code": settings.products[0].code,
            "region": settings.region,
            "available_at": publication_times(slots, settings),
        }
    )
    RawStore(settings).write("octopus", raw)
    log = pd.DataFrame(
        {
            "target_slot": slots,
            "issue_time": pd.Timestamp("2026-01-01T10:00Z"),
            "p10": -1.0,
            "p50": 0.0,
            "p90": 3.0,
            "origin": "fixture",
            "run_id": "test",
            "generated_at": pd.Timestamp("2026-01-01T10:00Z"),
        }
    )
    append_log(settings, log)
    write_json(settings.paths.reports / "backtest_metrics.json", {"metrics": {"p50": {"mae": 1.0}}})
    result = monitor(settings, asof)
    assert result["status"] == "ready"
    assert result["rolling_mae"] == 2
    assert result["rolling_coverage"] == 1
    assert result["drift"] is True
    assert result["latest_scored_slot"] == "2026-01-08T23:30:00+00:00"
    stale = monitor(settings, asof + pd.Timedelta(days=30))
    assert stale["status"] == "insufficient_recent_labels"
    assert stale["drift"] is None
