"""Validated, project-relative configuration; timestamps are timezone-aware UTC."""

import os
from pathlib import Path
from typing import Self

import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

ROOT = Path(__file__).resolve().parents[2]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Product(StrictModel):
    code: str
    start: str
    end: str | None = None


class Paths(StrictModel):
    raw: Path
    processed: Path
    models: Path
    reports: Path


class VatRate(StrictModel):
    start: str
    rate: float = Field(ge=0, le=1)


class Charger(StrictModel):
    efficiency: float = Field(gt=0, le=1)
    max_kw: float = Field(gt=0)
    kwh_needed: float = Field(ge=0)
    arrival_hour: int = Field(ge=0, le=23)
    departure_hour: int = Field(ge=0, le=23)


class ModelSettings(StrictModel):
    n_estimators: int = Field(gt=0)
    num_leaves: int = Field(gt=1)
    learning_rate: float = Field(gt=0, le=1)
    min_child_samples: int = Field(gt=0)
    seed: int
    threads: int = Field(gt=0)
    retrain_days: int = Field(gt=0)
    min_train_days: int = Field(gt=0)
    history_days: int = Field(ge=28)
    use_exogenous: bool


class Availability(StrictModel):
    price_publication_hour: int = Field(ge=0, le=23)
    issue_hour: int = Field(ge=0, le=23)
    weather_delay_hours: int = Field(ge=0)
    carbon_delay_hours: int = Field(ge=0)


class MonitorSettings(StrictModel):
    window_days: int = Field(gt=0)
    drift_multiplier: float = Field(gt=1)


class HttpSettings(StrictModel):
    timeout_seconds: float = Field(gt=0)
    retries: int = Field(ge=0)
    backoff_seconds: float = Field(ge=0)
    page_size: int = Field(ge=1, le=1500)


class Sources(StrictModel):
    octopus: str
    carbon: str
    weather: str
    weather_live: str
    weather_model: str
    weather_variables: list[str]


class Settings(StrictModel):
    region: str
    timezone: str
    latitude: float
    longitude: float
    products: list[Product]
    paths: Paths
    quantiles: list[float]
    vat: list[VatRate]
    charger: Charger
    model: ModelSettings
    availability: Availability
    monitor: MonitorSettings
    http: HttpSettings
    sources: Sources

    @model_validator(mode="after")
    def validate_policy(self) -> Self:
        if self.quantiles != [0.1, 0.5, 0.9]:
            raise ValueError("The public forecast schema requires quantiles [0.1, 0.5, 0.9]")
        starts = [utc(v.start) for v in self.vat]
        if starts != sorted(set(starts)):
            raise ValueError("VAT schedule starts must be strictly increasing")
        for product in self.products:
            if product.end is not None and utc(product.end) <= utc(product.start):
                raise ValueError("Product end must follow start")
        return self


def utc(value: str | pd.Timestamp) -> pd.Timestamp:
    """Require an aware instant and return UTC; never guess a naive timezone."""
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None:
        raise ValueError("Timestamp must include a timezone")
    return stamp.tz_convert("UTC")


def load_settings(path: Path | None = None) -> Settings:
    """Resolve paths relative to the YAML's project root, not the current directory."""
    path = path or Path(os.environ.get("AGILE_CONFIG", ROOT / "config" / "settings.yaml"))
    with path.open(encoding="utf-8") as handle:
        settings = Settings.model_validate(yaml.safe_load(handle))
    for name in type(settings.paths).model_fields:
        value = getattr(settings.paths, name)
        if not value.is_absolute():
            setattr(settings.paths, name, (path.resolve().parent.parent / value).resolve())
    return settings


def vat_multipliers(slots: pd.DatetimeIndex, settings: Settings) -> pd.Series:
    """VAT multipliers by UTC slot instant, for converting exc-VAT p/kWh to costs."""
    if slots.tz is None:
        raise ValueError("Slots must be timezone aware")
    values = pd.Series(float("nan"), index=slots)
    for entry in settings.vat:
        values.loc[slots >= utc(entry.start)] = 1 + entry.rate
    if values.isna().any():
        raise ValueError("VAT schedule does not cover requested dates")
    return values
