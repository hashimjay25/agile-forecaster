import numpy as np
import pandas as pd
import pytest

from agile.optimise.charging_lp import InfeasibleScheduleError, optimise, plug_in


def prices(values):
    return pd.Series(
        values, index=pd.date_range("2026-01-01", periods=len(values), freq="30min", tz="UTC")
    )


def test_feasible_and_uniform_cost():
    uniform = prices([20.0] * 26)
    solved = optimise(uniform, 30, 7, 0.9)
    assert solved.battery_kwh >= 30 - 1e-6
    assert ((solved.power_kw >= 0) & (solved.power_kw <= 7)).all()
    assert solved.cost_gbp == pytest.approx(plug_in(uniform, 30, 7, 0.9).cost_gbp)
    assert solved.cost_gbp == pytest.approx(30 / 0.9 * 0.2)


def test_chooses_cheapest_and_negative_overdelivery():
    negative = prices([-10.0, -5.0, 100.0])
    solved = optimise(negative, 1, 7, 0.9)
    np.testing.assert_array_equal(solved.power_kw, [7, 7, 0])
    assert solved.battery_kwh > 1
    assert solved.cost_gbp == pytest.approx(-0.525)


def test_infeasible_and_invalid():
    with pytest.raises(InfeasibleScheduleError, match="only"):
        optimise(prices([1.0, 2.0]), 30, 7, 0.9)
    with pytest.raises(ValueError, match="finite"):
        optimise(prices([float("nan")]), 0, 7, 0.9)
    with pytest.raises(ValueError, match="complete"):
        optimise(prices([1.0, 2.0, 3.0]).iloc[[0, 2]], 1, 7, 0.9)


def test_zero_prices_and_zero_energy():
    solved = optimise(prices([0.0] * 3), 0, 7, 0.9)
    assert solved.cost_gbp == 0
    assert solved.battery_kwh >= 0
