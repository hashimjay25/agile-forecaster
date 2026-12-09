"""Realised charging costs from as-issued backtest forecasts, never future forecasts."""

import json
from datetime import timedelta

import pandas as pd

from agile.config import Settings, load_settings, vat_multipliers
from agile.io import write_json, write_parquet
from agile.optimise.charging_lp import optimise, plug_in


def evaluate_savings(settings: Settings) -> dict:
    path = settings.paths.reports / "backtest_predictions.parquet"
    forecasts = pd.read_parquet(path)
    forecasts["local_date"] = forecasts.target_slot.dt.tz_convert(settings.timezone).dt.date
    config = settings.charger
    daily = []
    excluded = []
    for day in sorted(forecasts.local_date.unique()):
        arrival = pd.Timestamp(day).tz_localize(settings.timezone).replace(hour=config.arrival_hour)
        departure = (
            pd.Timestamp(day + timedelta(days=1))
            .tz_localize(settings.timezone)
            .replace(hour=config.departure_hour)
        )
        slots = pd.date_range(arrival, departure, freq="30min", inclusive="left").tz_convert("UTC")
        known = (
            forecasts.loc[forecasts.issue_time <= arrival.tz_convert("UTC")]
            .sort_values("issue_time")
            .drop_duplicates("target_slot", keep="last")
            .set_index("target_slot")
            .reindex(slots)
        )
        if known.actual.isna().any():
            excluded.append(str(day))
            continue
        multipliers = vat_multipliers(slots, settings)
        actual = pd.Series(known.actual.to_numpy(), index=slots) * multipliers
        naive = plug_in(actual, config.kwh_needed, config.max_kw, config.efficiency)
        oracle = optimise(actual, config.kwh_needed, config.max_kw, config.efficiency)
        row = {"date": str(day), "plug_in_gbp": naive.cost_gbp, "perfect_gbp": oracle.cost_gbp}
        for quantile in ("p50", "p90"):
            predicted = pd.Series(known[quantile].to_numpy(), index=slots) * multipliers
            planned = optimise(predicted, config.kwh_needed, config.max_kw, config.efficiency)
            realised = float((actual.to_numpy() * planned.power_kw).sum() * 0.5 / 100)
            if realised + 1e-6 < oracle.cost_gbp:
                raise RuntimeError("Realised cost is below the perfect-foresight lower bound")
            row[f"{quantile}_gbp"] = realised
            row[f"{quantile}_battery_kwh"] = planned.battery_kwh
            row[f"{quantile}_saving_gbp"] = naive.cost_gbp - realised
            row[f"{quantile}_regret_gbp"] = realised - oracle.cost_gbp
        daily.append(row)
    if not daily:
        raise ValueError("No complete overnight forecast/actual windows")
    frame = pd.DataFrame(daily)
    report = {
        "nights": len(frame),
        "excluded_incomplete_nights": excluded,
        "start": frame.date.iloc[0],
        "end_inclusive": frame.date.iloc[-1],
        "scenario": config.model_dump(),
        "annualisation": "Mean saving per complete night times 365; no claim of a full-year test",
        "forecast_selection": "Latest per-slot issue available at plug-in (never after arrival)",
        "negative_prices": "Energy >= request; negative slots may cause overdelivery",
        "summary": {
            col: {
                "total_gbp": float(frame[col].sum()),
                "mean_gbp_per_night": float(frame[col].mean()),
                "annualised_gbp": float(frame[col].mean() * 365),
            }
            for col in frame.columns
            if col.endswith("_gbp")
        },
    }
    write_json(settings.paths.reports / "savings.json", report)
    write_parquet(settings.paths.reports / "charging_daily.parquet", frame)
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    evaluate_savings(load_settings())
