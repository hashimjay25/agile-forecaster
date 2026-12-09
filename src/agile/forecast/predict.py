"""Forecast artefact creation and offline repository."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from agile.config import Settings
from agile.features.build import build_features
from agile.ingest.store import RawStore
from agile.io import write_parquet
from agile.models.lgbm import predict
from agile.time import delivery_slots, issue_for


def append_log(settings: Settings, forecast: pd.DataFrame) -> None:
    """Persist immutable forecast vintages keyed by (issue_time,target_slot)."""
    directory = settings.paths.processed / "forecast_log"
    pending = []
    for issue, group in forecast.groupby("issue_time"):
        filename = issue.strftime("%Y%m%dT%H%M%SZ") + ".parquet"
        path = directory / filename
        if path.exists():
            saved = pd.read_parquet(path)
            compare = ["issue_time", "target_slot", "p10", "p50", "p90"]
            original = saved[compare].sort_values("target_slot").reset_index(drop=True)
            repeated = group[compare].sort_values("target_slot").reset_index(drop=True)
            if not original.equals(repeated):
                raise ValueError(
                    f"Forecast vintage {issue} already exists with different predictions"
                )
        else:
            if group.duplicated(["issue_time", "target_slot"]).any():
                raise ValueError("Duplicate forecast keys")
            pending.append((path, group))
    for path, group in pending:
        write_parquet(path, group)


def read_log(settings: Settings) -> pd.DataFrame:
    files = sorted((settings.paths.processed / "forecast_log").glob("*.parquet"))
    if not files:
        raise FileNotFoundError("No stored forecasts; run python -m agile.pipeline")
    frame = pd.concat([pd.read_parquet(path) for path in files], ignore_index=True)
    if frame.duplicated(["issue_time", "target_slot"]).any():
        raise ValueError("Forecast log has duplicate issue/slot keys")
    return frame


def generate(
    models: dict, metadata: dict, store: RawStore, day: str, generated_at: pd.Timestamp
) -> pd.DataFrame:
    settings = store.settings
    issue = issue_for(day, settings)
    if pd.Timestamp(metadata["trained_as_of"]) > issue:
        raise ValueError("Model training cutoff is after the requested issue time")
    slots = delivery_slots(day, settings.timezone)
    features = build_features(issue, slots, store)
    if list(features.columns) != metadata["features"]:
        raise ValueError("Feature schema differs from model metadata; retrain first")
    frame = predict(models, features)
    correction = float(metadata.get("calibration_correction", 0.0))
    frame["p10"] -= correction
    frame["p90"] += correction
    frame["issue_time"] = issue
    frame["generated_at"] = generated_at
    frame["run_id"] = metadata["run_id"]
    frame["origin"] = "prospective" if generated_at <= issue else "asof_replay"
    return frame.rename_axis("target_slot").reset_index()


class ArtifactRepository:
    """Read-only local snapshots shared by the API and dashboard."""

    def __init__(self, settings: Settings):
        self.settings = settings
        pointer = json.loads((settings.paths.models / "latest.json").read_text(encoding="utf-8"))
        self.run_id = pointer["run_id"]
        if Path(self.run_id).name != self.run_id or "/" in self.run_id or "\\" in self.run_id:
            raise ValueError("Invalid run ID")
        self.metadata = json.loads(
            (settings.paths.models / self.run_id / "metadata.json").read_text(encoding="utf-8")
        )
        self.forecasts = read_log(settings)
        if not np.isfinite(self.forecasts[["p10", "p50", "p90"]].to_numpy()).all():
            raise ValueError("Stored forecast contains non-finite prices")
        if not (
            (self.forecasts.p10 <= self.forecasts.p50) & (self.forecasts.p50 <= self.forecasts.p90)
        ).all():
            raise ValueError("Stored forecast quantiles cross")

    def day(self, day: str) -> pd.DataFrame:
        local_dates = self.forecasts.target_slot.dt.tz_convert(self.settings.timezone).dt.strftime(
            "%Y-%m-%d"
        )
        frame = self.forecasts.loc[local_dates == day].copy()
        if frame.empty:
            raise FileNotFoundError(f"No stored forecast for London delivery date {day}")
        frame = frame.loc[frame.issue_time == frame.issue_time.max()].sort_values("target_slot")
        expected = delivery_slots(day, self.settings.timezone)
        if not pd.DatetimeIndex(frame.target_slot).equals(expected):
            raise ValueError(f"Stored forecast for {day} is incomplete")
        return frame

    def window(
        self, plug_in: pd.Timestamp, departure: pd.Timestamp, planning_time: pd.Timestamp
    ) -> pd.DataFrame:
        slots = pd.date_range(plug_in, departure, freq="30min", inclusive="left").tz_convert("UTC")
        frame = (
            self.forecasts.loc[self.forecasts.issue_time <= planning_time]
            .sort_values("issue_time")
            .drop_duplicates("target_slot", keep="last")
            .set_index("target_slot")
            .reindex(slots)
        )
        if frame.p50.isna().any():
            raise FileNotFoundError("The complete charging window has no eligible stored forecast")
        return frame.rename_axis("target_slot").reset_index()
