"""Immutable observations with idempotent, atomic, touched-month partition updates.

Single-writer storage: use one ingestion/pipeline process at a time. Conflicting
revisions are rejected rather than rewriting the historical truth silently.
"""

from pathlib import Path

import duckdb
import pandas as pd

from agile.config import Settings
from agile.io import write_parquet

KEYS = {
    "octopus": ["product_code", "region", "valid_from"],
    "carbon": ["region", "valid_from", "forecast", "actual"],
    "weather": ["region", "valid_from", "issued_at"],
}


class RawStore:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._cache: dict[str, pd.DataFrame] = {}

    def read(self, source: str) -> pd.DataFrame:
        if source not in KEYS:
            raise ValueError(f"Unknown source {source}")
        if source not in self._cache:
            files = sorted((self.settings.paths.raw / source).glob("year=*/month=*/*.parquet"))
            self._cache[source] = (
                pd.concat([pd.read_parquet(file) for file in files], ignore_index=True)
                if files
                else pd.DataFrame()
            )
        return self._cache[source].copy()

    def write(self, source: str, frame: pd.DataFrame) -> None:
        if source not in KEYS:
            raise ValueError(f"Unknown source {source}")
        if frame.empty:
            raise ValueError("Refusing to persist an empty source pull")
        frame = frame.copy()
        if source == "carbon":
            previous = self.read(source)
            if not previous.empty:
                # Identical archive payloads retain the first genuine retrieval time.
                frame = pd.concat([previous, frame], ignore_index=True).drop_duplicates(
                    subset=KEYS[source], keep="first"
                )
        for column in ("valid_from", "valid_to", "available_at", "issued_at", "retrieved_at"):
            if column in frame:
                if not isinstance(frame[column].dtype, pd.DatetimeTZDtype):
                    raise ValueError(f"{column} must be a timezone-aware UTC datetime")
                if str(frame[column].dt.tz) != "UTC":
                    raise ValueError(f"{column} must use UTC")
                if frame[column].isna().any():
                    raise ValueError(f"{column} contains missing timestamps")
        keys = KEYS[source]
        frame = self._deduplicate(frame, keys)
        pending: list[tuple[Path, pd.DataFrame]] = []
        for (year, month), group in frame.groupby(
            [frame.valid_from.dt.year, frame.valid_from.dt.month]
        ):
            path = (
                self.settings.paths.raw
                / source
                / f"year={year}"
                / f"month={month:02d}"
                / "observations.parquet"
            )
            previous = pd.read_parquet(path) if path.exists() else group.iloc[:0]
            merged = self._deduplicate(pd.concat([previous, group], ignore_index=True), keys)
            if len(merged) != len(previous):
                pending.append((path, merged.sort_values(keys).reset_index(drop=True)))
        # Validate all months before replacing any partition.
        for path, merged in pending:
            write_parquet(path, merged)
        self._cache.pop(source, None)

    @staticmethod
    def _deduplicate(frame: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
        unique = frame.drop_duplicates()
        if unique.duplicated(keys).any():
            raise ValueError("Conflicting immutable observations for an existing key")
        return unique

    def prices(self) -> pd.DataFrame:
        frame = self.read("octopus")
        if frame.empty:
            raise FileNotFoundError("No Octopus history; run python -m agile.ingest first")
        pieces = []
        for product in self.settings.products:
            mask = (
                (frame.product_code == product.code)
                & (frame.region == self.settings.region)
                & (frame.valid_from >= pd.Timestamp(product.start))
            )
            if product.end is not None:
                mask &= frame.valid_from < pd.Timestamp(product.end)
            pieces.append(frame.loc[mask])
        result = pd.concat(pieces).sort_values("valid_from")
        if result.valid_from.duplicated().any():
            raise ValueError("Overlapping product validity windows")
        return result.reset_index(drop=True)

    def duckdb(self, source: str = "octopus") -> duckdb.DuckDBPyConnection:
        """Return a live DuckDB view over source Parquet; caller closes connection."""
        if source not in KEYS:
            raise ValueError(f"Unknown source {source}")
        files = sorted((self.settings.paths.raw / source).glob("year=*/month=*/*.parquet"))
        if not files:
            raise FileNotFoundError(f"No {source} Parquet files")
        connection = duckdb.connect()
        connection.from_parquet([str(file) for file in files]).create_view("observations")
        return connection
