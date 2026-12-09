"""Continuous half-hour EV charging with PuLP's bundled CBC solver."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pulp


class InfeasibleScheduleError(ValueError):
    """The available charging window cannot deliver the requested battery kWh."""


@dataclass(frozen=True)
class Schedule:
    slots: pd.DatetimeIndex
    power_kw: np.ndarray
    battery_kwh: float
    grid_kwh: float
    cost_gbp: float


def validate(prices: pd.Series, kwh_needed: float, max_kw: float, efficiency: float) -> None:
    if not isinstance(prices.index, pd.DatetimeIndex) or prices.index.tz is None:
        raise ValueError("Prices require timezone-aware half-hour timestamps")
    if prices.empty or prices.index.has_duplicates or not prices.index.is_monotonic_increasing:
        raise ValueError("Prices must have a non-empty, unique, increasing index")
    if not (prices.index == prices.index.floor("30min")).all():
        raise ValueError("Price timestamps must align to UTC half-hours")
    if (
        len(prices) > 1
        and not (prices.index[1:] - prices.index[:-1] == pd.Timedelta("30min")).all()
    ):
        raise ValueError("Charging requires a complete contiguous half-hour price grid")
    if not np.isfinite(prices.to_numpy(dtype=float)).all():
        raise ValueError("Charging prices must be finite")
    if not np.isfinite([kwh_needed, max_kw, efficiency]).all():
        raise ValueError("Charging parameters must be finite")
    if kwh_needed < 0 or max_kw <= 0 or not 0 < efficiency <= 1:
        raise ValueError("Require kWh >= 0, kW > 0 and 0 < efficiency <= 1")
    if efficiency * max_kw * 0.5 * len(prices) + 1e-8 < kwh_needed:
        raise InfeasibleScheduleError(
            f"Window can deliver only {efficiency * max_kw * 0.5 * len(prices):.2f} kWh "
            f"to the battery; {kwh_needed:.2f} kWh requested"
        )


def result(prices: pd.Series, power: np.ndarray, efficiency: float) -> Schedule:
    grid = float(power.sum() * 0.5)
    return Schedule(
        slots=prices.index,
        power_kw=power,
        battery_kwh=grid * efficiency,
        grid_kwh=grid,
        cost_gbp=float(np.dot(prices.to_numpy(), power) * 0.5 / 100),
    )


def optimise(prices: pd.Series, kwh_needed: float, max_kw: float, efficiency: float) -> Schedule:
    """Minimise GBP at VAT-inclusive p/kWh; battery requirement uses a >= constraint.

    Negative-price slots may deliberately overdeliver battery energy. There is
    no battery-capacity constraint: this is a documented stylised scheduling LP.
    """
    validate(prices, kwh_needed, max_kw, efficiency)
    problem = pulp.LpProblem("ev_charging", pulp.LpMinimize)
    power = [pulp.LpVariable(f"kw_{i}", lowBound=0, upBound=max_kw) for i in range(len(prices))]
    problem += pulp.lpSum(float(price) * kw * 0.5 for price, kw in zip(prices, power, strict=True))
    problem += pulp.lpSum(efficiency * kw * 0.5 for kw in power) >= kwh_needed
    status = problem.solve(pulp.PULP_CBC_CMD(msg=False, threads=1))
    if status != pulp.LpStatusOptimal:
        raise RuntimeError(f"CBC failed to find an optimum: {pulp.LpStatus[status]}")
    values = np.array([pulp.value(kw) or 0.0 for kw in power])
    solved = result(prices, values, efficiency)
    if solved.battery_kwh + 1e-6 < kwh_needed or (values > max_kw + 1e-6).any():
        raise RuntimeError("CBC returned a solution outside feasibility tolerances")
    return solved


def plug_in(prices: pd.Series, kwh_needed: float, max_kw: float, efficiency: float) -> Schedule:
    """Naive full-power-first charging; final slot may use fractional power."""
    validate(prices, kwh_needed, max_kw, efficiency)
    remaining = kwh_needed
    power = []
    for _ in prices:
        kw = min(max_kw, max(0.0, remaining) / (efficiency * 0.5))
        power.append(kw)
        remaining -= kw * efficiency * 0.5
    return result(prices, np.asarray(power), efficiency)
