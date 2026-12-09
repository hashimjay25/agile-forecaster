"""Daily local job: ingest -> as-of features -> retrain -> stored forecast -> monitor."""

import argparse
import json
from datetime import timedelta

import numpy as np
import pandas as pd

from agile.config import Settings, load_settings
from agile.forecast.predict import append_log, generate
from agile.ingest.octopus import ingest
from agile.ingest.store import RawStore
from agile.io import configure_logging, event, write_json
from agile.models.backtest import training_examples
from agile.models.lgbm import fit, load_run, save_run
from agile.monitor.drift import monitor
from agile.time import delivery_slots, issue_for


def replay_backtest(settings: Settings) -> None:
    """Import backtest vintages, explicitly marked as replay rather than live forecasts."""
    frame = pd.read_parquet(settings.paths.reports / "backtest_predictions.parquet")
    frame["run_id"] = "backtest-weekly"
    frame["origin"] = "backtest_replay"
    frame["generated_at"] = pd.Timestamp.now(tz="UTC")
    append_log(
        settings,
        frame[
            ["target_slot", "issue_time", "p10", "p50", "p90", "run_id", "origin", "generated_at"]
        ],
    )


def train_for(settings: Settings, store: RawStore, day: str) -> tuple[dict, dict]:
    issue = issue_for(day, settings)
    first = store.prices().valid_from.min().tz_convert(settings.timezone).date() + timedelta(
        days=settings.model.history_days + 1
    )
    features, labels = training_examples(store, str(first), day)
    mask = labels.label_available_at <= issue
    if int(mask.sum()) < settings.model.min_train_days * 46:
        raise ValueError("Not enough historical labels to train safely")
    models = fit(features.loc[mask], labels.loc[mask, "actual"], settings)
    report = json.loads(
        (settings.paths.reports / "backtest_metrics.json").read_text(encoding="utf-8")
    )
    backtest = pd.read_parquet(settings.paths.reports / "backtest_predictions.parquet")
    backtest["label_available_at"] = backtest.target_slot.map(
        store.prices().set_index("valid_from").available_at
    )
    recent = backtest.loc[
        (backtest.label_available_at <= issue)
        & (backtest.target_slot >= issue - pd.Timedelta(days=28))
        & (backtest.issue_time < issue)
    ]
    correction = 0.0
    if len(recent) >= 7 * 46:
        scores = np.maximum(recent.raw_p10 - recent.actual, recent.actual - recent.raw_p90)
        correction = max(0.0, float(np.quantile(scores, 0.8, method="higher")))
    run_id = save_run(
        models,
        settings,
        {
            "features": list(features.columns),
            "training_start": features.index[mask].min().isoformat(),
            "training_end": features.index[mask].max().isoformat(),
            "trained_as_of": issue.isoformat(),
            "metrics": report["metrics"],
            "calibration_correction": correction,
            "calibration_status": "recent_backtest" if len(recent) >= 7 * 46 else "uncalibrated",
        },
    )
    metadata = json.loads(
        (settings.paths.models / run_id / "metadata.json").read_text(encoding="utf-8")
    )
    return models, metadata


def run(settings: Settings, day: str, offline: bool = False, import_backtest: bool = False) -> dict:
    now = pd.Timestamp.now(tz="UTC")
    issue = issue_for(day, settings)
    if issue > now:
        raise ValueError("Cannot produce an as-issued forecast before its issue time")
    if import_backtest:
        replay_backtest(settings)
    store = RawStore(settings)
    if not offline:
        stored = store.read("octopus")
        # Refresh the last stored day as well, testing immutable idempotency.
        start = (
            stored.valid_from.max().floor("D")
            if len(stored)
            else pd.Timestamp(settings.products[0].start)
        )
        # Training needs completed delivery days, not tomorrow's target labels.
        # Winter's latest published tariff often stops at 23 UTC, not midnight.
        end = delivery_slots(day, settings.timezone)[0]
        if end > start:
            ingest(settings, start, end)
        store = RawStore(settings)
    # A rerun reuses its exact trained vintage rather than rewriting the forecast log.
    pointer = settings.paths.models / "latest.json"
    models, metadata = load_run(settings) if pointer.exists() else ({}, {})
    if metadata.get("trained_as_of") != issue.isoformat():
        models, metadata = train_for(settings, store, day)
    frame = generate(models, metadata, store, day, now)
    append_log(settings, frame)
    write_json(pointer, {"run_id": metadata["run_id"]})
    monitoring = monitor(settings, now)
    event(
        "pipeline_complete", date=day, run_id=metadata["run_id"], rows=len(frame), offline=offline
    )
    return {"run_id": metadata["run_id"], "slots": len(frame), "monitoring": monitoring}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", help="London delivery date, default tomorrow")
    parser.add_argument("--offline", action="store_true", help="Do not fetch upstream data")
    parser.add_argument("--replay-backtest", action="store_true")
    args = parser.parse_args()
    settings = load_settings()
    day = args.date or str(pd.Timestamp.now(tz=settings.timezone).date() + timedelta(days=1))
    configure_logging()
    run(settings, day, args.offline, args.replay_backtest)


if __name__ == "__main__":
    main()
