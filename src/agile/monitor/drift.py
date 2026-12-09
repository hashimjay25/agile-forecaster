"""Seven elapsed-day MAE and coverage, with an explicit one-day label delay."""

import json

import pandas as pd

from agile.config import Settings, utc
from agile.forecast.predict import read_log
from agile.ingest.store import RawStore
from agile.io import event, write_json, write_parquet


def monitor(settings: Settings, as_of: pd.Timestamp) -> dict:
    as_of = utc(as_of)
    report_path = settings.paths.reports / "backtest_metrics.json"
    reference = json.loads(report_path.read_text(encoding="utf-8"))["metrics"]["p50"]["mae"]
    log = read_log(settings)
    # Keep one forecast per target; do not score actuals until a full day after delivery.
    log = (
        log.loc[log.issue_time <= as_of]
        .sort_values("issue_time")
        .drop_duplicates("target_slot", keep="last")
    )
    labels = RawStore(settings).prices()[["valid_from", "value_exc_vat", "available_at"]]
    log = log.merge(labels, left_on="target_slot", right_on="valid_from", how="left")
    log = log.loc[
        (log.target_slot + pd.Timedelta(minutes=30, days=1) <= as_of) & (log.available_at <= as_of)
    ].sort_values("target_slot")
    log["absolute_error"] = (log.value_exc_vat - log.p50).abs()
    log["covered"] = (log.value_exc_vat >= log.p10) & (log.value_exc_vat <= log.p90)
    history = log.set_index("target_slot")
    history["rolling_mae"] = history.absolute_error.rolling(
        f"{settings.monitor.window_days}D", min_periods=settings.monitor.window_days * 46
    ).mean()
    history["rolling_coverage"] = (
        history.covered.astype(float)
        .rolling(f"{settings.monitor.window_days}D", min_periods=settings.monitor.window_days * 46)
        .mean()
    )
    write_parquet(
        settings.paths.reports / "monitoring_history.parquet",
        history.rename_axis("target_slot").reset_index(),
    )
    cutoff = as_of.floor("30min") - pd.Timedelta(days=1, minutes=30)
    lower = cutoff - pd.Timedelta(days=settings.monitor.window_days) + pd.Timedelta(minutes=30)
    recent = history.loc[(history.index >= lower) & (history.index <= cutoff)]
    expected = pd.date_range(lower.ceil("30min"), cutoff.floor("30min"), freq="30min")
    complete = len(expected) > 0 and pd.DatetimeIndex(recent.index).equals(expected)
    mae = float(recent.absolute_error.mean()) if complete else None
    coverage = float(recent.covered.mean()) if complete else None
    result = {
        "as_of": as_of.isoformat(),
        "window_end": cutoff.isoformat(),
        "status": "ready" if complete else "insufficient_recent_labels",
        "rolling_mae": mae,
        "rolling_coverage": coverage,
        "drift": bool(mae > settings.monitor.drift_multiplier * reference) if complete else None,
        "threshold_mae": settings.monitor.drift_multiplier * reference,
        "backtest_mae": reference,
        "scored_slots": len(recent),
        "expected_slots": len(expected),
        "latest_scored_slot": history.index.max().isoformat() if len(history) else None,
        "label_delay_hours": 24,
        "includes_replay": bool((recent.origin != "prospective").any()) if len(recent) else False,
    }
    write_json(settings.paths.reports / "monitoring.json", result)
    event("monitoring", **result)
    return result
