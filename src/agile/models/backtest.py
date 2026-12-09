"""Rolling-origin evaluation; all target windows are London calendar days."""

import argparse
from datetime import timedelta

import numpy as np
import pandas as pd

from agile.config import Settings, load_settings
from agile.features.build import build_features
from agile.ingest.store import RawStore
from agile.io import configure_logging, event, write_json, write_parquet
from agile.models.baseline import predict
from agile.models.lgbm import fit, save_run
from agile.models.lgbm import predict as model_predict
from agile.models.metrics import evaluate
from agile.time import delivery_slots, issue_for


def baseline_backtest(settings: Settings, start: str, end: str) -> pd.DataFrame:
    store = RawStore(settings)
    prices = store.prices().set_index("valid_from").value_exc_vat
    pieces = []
    for day in pd.date_range(start, end, inclusive="left", freq="D"):
        slots = delivery_slots(day.date(), settings.timezone)
        issue = issue_for(day.date(), settings)
        frame = predict(store, issue, slots)
        frame["actual"] = prices.reindex(slots)
        if frame.actual.isna().any():
            raise ValueError(f"Incomplete target labels for {day.date()}")
        frame["issue_time"] = issue
        pieces.append(frame.rename_axis("target_slot").reset_index())
    if not pieces:
        raise ValueError("Backtest must cover at least one target day")
    result = pd.concat(pieces, ignore_index=True)
    metrics = evaluate(result, ["naive_1d", "naive_7d"], settings.timezone)
    write_json(settings.paths.reports / "baseline_metrics.json", metrics)
    write_parquet(settings.paths.reports / "baseline_predictions.parquet", result)
    event("baseline_backtest", days=len(pieces), rows=len(result), metrics=metrics)
    print(pd.DataFrame({name: {"MAE": item["mae"]} for name, item in metrics.items()}).T)
    return result


def training_examples(
    store: RawStore, first_day: str, final_day: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build one immutable as-issued feature row per target, with separate label metadata."""
    settings = store.settings
    labels = store.prices().set_index("valid_from")
    pieces, provenance = [], []
    for day in pd.date_range(first_day, final_day, inclusive="left", freq="D"):
        slots = delivery_slots(day.date(), settings.timezone)
        issue = issue_for(day.date(), settings)
        features = build_features(issue, slots, store)
        if features[["price_lag_1d", "price_lag_7d"]].isna().any().any():
            raise ValueError(f"Insufficient lag history for training day {day.date()}")
        values = labels.reindex(slots)
        if values.value_exc_vat.isna().any():
            raise ValueError(f"Missing training labels for {day.date()}")
        pieces.append(features)
        provenance.append(
            pd.DataFrame(
                {
                    "actual": values.value_exc_vat.to_numpy(),
                    "label_available_at": values.available_at.to_numpy(),
                    "example_issue": issue,
                },
                index=slots,
            )
        )
    if not pieces:
        raise ValueError("No training examples")
    return pd.concat(pieces), pd.concat(provenance)


def run_backtest(settings: Settings, start: str, end: str, quantiles: bool = True) -> dict:
    if pd.Timestamp(end) < pd.Timestamp(start) + pd.DateOffset(months=6):
        raise ValueError("The reported backtest must cover at least six calendar months")
    store = RawStore(settings)
    first = store.prices().valid_from.min().tz_convert(settings.timezone).date() + timedelta(
        days=settings.model.history_days + 1
    )
    features, labels = training_examples(store, str(first), end)
    baseline = baseline_backtest(settings, start, end).set_index("target_slot")
    predictions = []
    models = None
    retrained = None
    models_fit_at = None
    training_end = None
    for day in pd.date_range(start, end, inclusive="left", freq="D"):
        issue = issue_for(day.date(), settings)
        slots = delivery_slots(day.date(), settings.timezone)
        train_mask = (labels.label_available_at <= issue) & (labels.example_issue < issue)
        # Explicit target separation protects even unusually early publication assumptions.
        train_mask &= features.index < slots[0]
        if models is None or (day - retrained).days >= settings.model.retrain_days:
            if int(train_mask.sum()) < settings.model.min_train_days * 46:
                raise ValueError("Training history is shorter than the configured minimum")
            models = fit(
                features.loc[train_mask], labels.loc[train_mask, "actual"], settings, quantiles
            )
            retrained = day
            models_fit_at = issue
            training_end = features.index[train_mask].max()
        forecast = model_predict(models, features.loc[slots])
        forecast["actual"] = labels.loc[slots, "actual"]
        forecast["naive_1d"] = baseline.loc[slots, "naive_1d"]
        forecast["naive_7d"] = baseline.loc[slots, "naive_7d"]
        forecast["issue_time"] = issue
        forecast["models_fit_at"] = models_fit_at
        forecast["training_end"] = training_end
        # Calibrate only on genuinely out-of-sample, already-published errors.
        if quantiles:
            forecast["raw_p10"] = forecast.p10
            forecast["raw_p90"] = forecast.p90
            past = pd.concat(predictions) if predictions else pd.DataFrame()
            correction = 0.0
            if not past.empty:
                usable = past.loc[
                    (past.index >= issue - pd.Timedelta(days=28))
                    & (labels.loc[past.index, "label_available_at"].to_numpy() <= issue)
                ]
                if len(usable) >= 7 * 46:
                    scores = np.maximum(
                        usable.raw_p10 - usable.actual, usable.actual - usable.raw_p90
                    )
                    correction = max(0.0, float(np.quantile(scores, 0.8, method="higher")))
            forecast["p10"] -= correction
            forecast["p90"] += correction
            forecast["calibration_correction"] = correction
        predictions.append(forecast)
    result = pd.concat(predictions).rename_axis("target_slot").reset_index()
    columns = ["naive_1d", "naive_7d", "l2", "l1"] + (["p50"] if quantiles else [])
    metrics = evaluate(result, columns, settings.timezone)
    if quantiles:
        metrics["raw_interval"] = {
            "coverage": float(
                ((result.actual >= result.raw_p10) & (result.actual <= result.raw_p90)).mean()
            ),
            "mean_width": float((result.raw_p90 - result.raw_p10).mean()),
        }
    report = {
        "start": start,
        "end_exclusive": end,
        "target_days": len(predictions),
        "slots": len(result),
        "retrain_days": settings.model.retrain_days,
        "point_winner": min(["l1", "l2"], key=lambda col: metrics[col]["mae"]),
        "features": list(features.columns),
        "metrics": metrics,
        "exogenous_enabled": settings.model.use_exogenous,
        "availability_policy": "Prices assumed published at configured D-1 London hour",
    }
    if quantiles:
        write_parquet(settings.paths.reports / "backtest_predictions.parquet", result)
        write_json(settings.paths.reports / "backtest_metrics.json", report)
    else:
        write_json(settings.paths.reports / "point_metrics.json", report)
    print(
        pd.DataFrame(
            {
                name: {
                    key: value for key, value in metrics[name].items() if key != "mae_by_local_hour"
                }
                for name in columns
            }
        ).T.to_string()
    )
    if quantiles:
        print("Interval:", metrics["interval"])
        save_run(
            models,
            settings,
            {
                "features": list(features.columns),
                "training_start": str(features.index.min()),
                "training_end": str(training_end),
                "trained_as_of": str(models_fit_at),
                "metrics": metrics,
                "calibration_correction": float(result.calibration_correction.iloc[-1]),
                "purpose": "backtest-final-week; not promoted for serving",
            },
        )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2026-05-01")
    parser.add_argument("--end", default="2026-11-01")
    parser.add_argument("--baseline-only", action="store_true")
    parser.add_argument("--point-only", action="store_true")
    args = parser.parse_args()
    configure_logging()
    settings = load_settings()
    if args.baseline_only:
        baseline_backtest(settings, args.start, args.end)
    else:
        run_backtest(settings, args.start, args.end, quantiles=not args.point_only)


if __name__ == "__main__":
    main()
