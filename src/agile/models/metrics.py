"""Forecast error metrics, measured in exc-VAT p/kWh unless explicitly squared."""

import numpy as np
import pandas as pd


def point_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    actual, predicted = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    if not len(actual) or not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Metrics require non-empty finite actuals and predictions")
    errors = actual - predicted
    return {"mae": float(np.abs(errors).mean()), "rmse": float(np.sqrt((errors**2).mean()))}


def evaluate(frame: pd.DataFrame, columns: list[str], timezone: str) -> dict:
    local = pd.DatetimeIndex(frame.target_slot).tz_convert(timezone)
    hours = local.hour + local.minute / 60
    peak = (hours >= 16) & (hours < 19)
    result: dict = {}
    for col in columns:
        entry: dict = point_metrics(frame.actual.to_numpy(), frame[col].to_numpy())
        entry["peak_16_19_mae"] = point_metrics(
            frame.actual.to_numpy()[peak], frame[col].to_numpy()[peak]
        )["mae"]
        slot_errors = pd.DataFrame(
            {"local_hour": hours, "absolute_error": (frame.actual - frame[col]).abs().to_numpy()}
        )
        entry["mae_by_local_hour"] = {
            str(slot): float(value)
            for slot, value in slot_errors.groupby("local_hour").absolute_error.mean().items()
        }
        result[col] = entry
    if {"p10", "p50", "p90"}.issubset(frame.columns):
        pinball = {}
        for alpha, col in [(0.1, "p10"), (0.5, "p50"), (0.9, "p90")]:
            error = frame.actual.to_numpy() - frame[col].to_numpy()
            pinball[col] = float(np.maximum(alpha * error, (alpha - 1) * error).mean())
        result["interval"] = {
            "coverage": float(((frame.actual >= frame.p10) & (frame.actual <= frame.p90)).mean()),
            "mean_width": float((frame.p90 - frame.p10).mean()),
            "pinball": pinball,
        }
    return result
