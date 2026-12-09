"""Run: python -m uvicorn agile.api.main:app --host 127.0.0.1 --port 8000."""

from contextlib import asynccontextmanager
from datetime import date
from time import perf_counter

import pandas as pd
from fastapi import FastAPI, HTTPException, Request

from agile.api.schemas import (
    ForecastResponse,
    HealthResponse,
    ScheduleRequest,
    ScheduleResponse,
)
from agile.config import Settings, load_settings, vat_multipliers
from agile.forecast.predict import ArtifactRepository
from agile.io import configure_logging, event
from agile.optimise.charging_lp import InfeasibleScheduleError, optimise


def schedule_payload(repository: ArtifactRepository, request: ScheduleRequest) -> dict:
    """Shared offline scheduler for API and dashboard."""
    settings = repository.settings
    arrival = pd.Timestamp(request.plug_in).tz_convert("UTC")
    departure = pd.Timestamp(request.departure).tz_convert("UTC")
    planning_time = min(arrival, pd.Timestamp.now(tz="UTC"))
    frame = repository.window(arrival, departure, planning_time)
    slots = pd.DatetimeIndex(frame.target_slot)
    prices = pd.Series(frame[request.quantile].to_numpy(), index=slots)
    prices *= vat_multipliers(slots, settings)
    solved = optimise(prices, request.kwh_needed, request.max_kw, settings.charger.efficiency)
    return {
        "quantile": request.quantile,
        "expected_cost_gbp": solved.cost_gbp,
        "grid_kwh": solved.grid_kwh,
        "energy_delivered_kwh": solved.battery_kwh,
        "efficiency": settings.charger.efficiency,
        "slots": [
            {
                "target_slot": slot.to_pydatetime(),
                "local_time": slot.tz_convert(settings.timezone).isoformat(),
                "power_kw": float(power),
                "grid_kwh": float(power * 0.5),
                "battery_kwh": float(power * 0.5 * settings.charger.efficiency),
                "price_inc_vat_p_kwh": float(price),
                "cost_gbp": float(price * power * 0.5 / 100),
                "forecast_issue_time": frame.issue_time.iloc[i].to_pydatetime(),
                "run_id": frame.run_id.iloc[i],
            }
            for i, (slot, power, price) in enumerate(
                zip(slots, solved.power_kw, prices, strict=True)
            )
        ],
    }


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or load_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        configure_logging()
        try:
            app.state.repository = ArtifactRepository(settings)
            app.state.pointer_version = (settings.paths.models / "latest.json").stat().st_mtime_ns
            event("api_loaded", run_id=app.state.repository.run_id)
        except FileNotFoundError as error:
            app.state.repository = None
            app.state.pointer_version = None
            event("api_not_ready", error=str(error))
        yield

    app = FastAPI(title="Agile price forecaster", version="0.1.0", lifespan=lifespan)

    @app.middleware("http")
    async def log_request(request: Request, call_next):
        started = perf_counter()
        response = await call_next(request)
        event(
            "http_request",
            method=request.method,
            path=request.url.path,
            status=response.status_code,
            duration_ms=round((perf_counter() - started) * 1000, 2),
        )
        return response

    def repository() -> ArtifactRepository:
        pointer = settings.paths.models / "latest.json"
        version = pointer.stat().st_mtime_ns if pointer.exists() else None
        if version is not None and version != app.state.pointer_version:
            app.state.repository = ArtifactRepository(settings)
            app.state.pointer_version = version
            event("api_reloaded", run_id=app.state.repository.run_id)
        value = app.state.repository
        if value is None:
            raise HTTPException(503, "No forecast artefacts loaded; run the local pipeline")
        return value

    @app.get("/health", response_model=HealthResponse)
    def health():
        repo = repository()
        latest = repo.forecasts.target_slot.max().tz_convert(settings.timezone).date()
        return {"status": "ok", "run_id": repo.run_id, "latest_delivery_date": latest}

    @app.get("/forecast", response_model=ForecastResponse)
    def forecast(date: date):
        repo = repository()
        try:
            frame = repo.day(date.isoformat())
        except FileNotFoundError as error:
            raise HTTPException(404, str(error)) from error
        return {
            "date": date,
            "issue_time": frame.issue_time.iloc[0],
            "generated_at": frame.generated_at.iloc[0],
            "run_id": frame.run_id.iloc[0],
            "origin": frame.origin.iloc[0],
            "slots": [
                {
                    "target_slot": row.target_slot,
                    "local_time": row.target_slot.tz_convert(settings.timezone).isoformat(),
                    "p10": row.p10,
                    "p50": row.p50,
                    "p90": row.p90,
                }
                for row in frame.itertuples()
            ],
        }

    @app.post("/schedule", response_model=ScheduleResponse)
    def schedule(request: ScheduleRequest):
        try:
            return schedule_payload(repository(), request)
        except (InfeasibleScheduleError, ValueError, FileNotFoundError) as error:
            event("schedule_rejected", error=str(error))
            raise HTTPException(422, str(error)) from error

    return app


app = create_app()
