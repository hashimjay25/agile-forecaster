"""Small deterministic LightGBM point and quantile ensembles."""

import json
import subprocess
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import lightgbm as lgb
import numpy as np
import pandas as pd

from agile.config import ROOT, Settings
from agile.io import write_json


def fit(
    features: pd.DataFrame, target: pd.Series, settings: Settings, quantiles: bool = True
) -> dict[str, lgb.Booster]:
    """Train only preselected chronological labels, in exc-VAT p/kWh."""
    if features.empty or target.isna().any() or not np.isfinite(target).all():
        raise ValueError("Training requires finite non-empty labels")
    models = {}
    objectives: list[tuple[str, str, float | None]] = [
        ("l2", "regression", None),
        ("l1", "regression_l1", None),
    ]
    if quantiles:
        objectives += [(f"p{int(q * 100)}", "quantile", q) for q in settings.quantiles]
    for name, objective, alpha in objectives:
        kwargs = dict(
            objective=objective,
            n_estimators=settings.model.n_estimators,
            num_leaves=settings.model.num_leaves,
            learning_rate=settings.model.learning_rate,
            min_child_samples=settings.model.min_child_samples,
            random_state=settings.model.seed,
            n_jobs=settings.model.threads,
            deterministic=True,
            force_col_wise=True,
            verbosity=-1,
        )
        if alpha is not None:
            kwargs["alpha"] = alpha
        model = lgb.LGBMRegressor(**kwargs)
        model.fit(features, target)
        models[name] = model.booster_
    return models


def ordered_quantiles(values: np.ndarray) -> np.ndarray:
    """Resolve crossing by row-wise sorting; preserve negative and zero prices."""
    if values.ndim != 2 or values.shape[1] != 3 or not np.isfinite(values).all():
        raise ValueError("Expected finite (n,3) quantile predictions")
    return np.sort(values, axis=1)


def predict(models: dict[str, lgb.Booster], features: pd.DataFrame) -> pd.DataFrame:
    frame = pd.DataFrame(
        {name: model.predict(features, num_threads=2) for name, model in models.items()},
        index=features.index,
    )
    if {"p10", "p50", "p90"}.issubset(frame.columns):
        frame[["p10", "p50", "p90"]] = ordered_quantiles(frame[["p10", "p50", "p90"]].to_numpy())
    return frame


def save_run(
    models: dict[str, lgb.Booster], settings: Settings, metadata: dict, promote: bool = False
) -> str:
    run_id = datetime.now().strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex[:8]
    directory = settings.paths.models / run_id
    directory.mkdir(parents=True, exist_ok=False)
    for name, model in models.items():
        filename = f"model_q{int(name[1:]) / 100:g}.txt" if name.startswith("p") else f"{name}.txt"
        model.save_model(str(directory / filename))
    git = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False
    )
    metadata = {
        **metadata,
        "run_id": run_id,
        "git_sha": git.stdout.strip() if git.returncode == 0 else None,
        "model_names": list(models),
        "model_settings": settings.model.model_dump(),
        "quantiles": settings.quantiles,
        "region": settings.region,
    }
    write_json(directory / "metadata.json", metadata)
    if promote:
        write_json(settings.paths.models / "latest.json", {"run_id": run_id})
    return run_id


def load_run(settings: Settings) -> tuple[dict[str, lgb.Booster], dict]:
    pointer = settings.paths.models / "latest.json"
    run_id = json.loads(pointer.read_text(encoding="utf-8"))["run_id"]
    if Path(run_id).name != run_id or "/" in run_id or "\\" in run_id:
        raise ValueError("Invalid run ID in latest.json")
    directory = settings.paths.models / run_id
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    models = {}
    for name in metadata["model_names"]:
        filename = f"model_q{int(name[1:]) / 100:g}.txt" if name.startswith("p") else f"{name}.txt"
        models[name] = lgb.Booster(model_file=str(directory / filename))
    return models, metadata
