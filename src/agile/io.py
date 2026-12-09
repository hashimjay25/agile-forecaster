"""Atomic local artefacts and structured JSON logs."""

import json
import logging
import os
from pathlib import Path
from uuid import uuid4

import pandas as pd


def write_json(path: Path, payload: dict) -> None:
    """Replace one JSON artefact atomically; reject NaN/Infinity."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{uuid4().hex}.tmp")
    try:
        temporary.write_text(
            json.dumps(payload, indent=2, allow_nan=False, default=str), encoding="utf-8"
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_parquet(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{uuid4().hex}.tmp")
    try:
        frame.to_parquet(temporary, index=False)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def event(name: str, **fields: object) -> None:
    logging.getLogger("agile").info(json.dumps({"event": name, **fields}, default=str))


def configure_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
