"""Typed API units: exc-VAT p/kWh, kW, battery kWh and VAT-inclusive GBP."""

from datetime import date, datetime
from typing import Literal, Self

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator


class RequestModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class ScheduleRequest(RequestModel):
    plug_in: AwareDatetime
    departure: AwareDatetime
    kwh_needed: float = Field(ge=0)
    max_kw: float = Field(gt=0, le=350)
    quantile: Literal["p50", "p90"] = "p50"

    @model_validator(mode="after")
    def validate_window(self) -> Self:
        if self.departure <= self.plug_in:
            raise ValueError("Departure must follow plug-in")
        if (self.departure - self.plug_in).total_seconds() > 7 * 86400:
            raise ValueError("Charging window must not exceed seven days")
        for value in (self.plug_in, self.departure):
            if value.minute % 30 or value.second or value.microsecond:
                raise ValueError("Times must align to half-hour boundaries")
        return self


class ForecastSlot(BaseModel):
    target_slot: datetime
    local_time: str
    p10: float
    p50: float
    p90: float


class ForecastResponse(BaseModel):
    date: date
    issue_time: datetime
    generated_at: datetime
    run_id: str
    origin: str
    price_unit: str = "p/kWh excluding VAT"
    slots: list[ForecastSlot]


class ScheduleSlot(BaseModel):
    target_slot: datetime
    local_time: str
    power_kw: float
    grid_kwh: float
    battery_kwh: float
    price_inc_vat_p_kwh: float
    cost_gbp: float
    forecast_issue_time: datetime
    run_id: str


class ScheduleResponse(BaseModel):
    quantile: str
    expected_cost_gbp: float
    grid_kwh: float
    energy_delivered_kwh: float
    efficiency: float
    slots: list[ScheduleSlot]
    caveat: str = "Negative prices may cause overdelivery; battery capacity is not modelled."


class HealthResponse(BaseModel):
    status: str
    run_id: str
    latest_delivery_date: date
