"""Example: python -m agile.ingest --source octopus --start 2025-11-01 --end 2026-11-01."""

import argparse

import pandas as pd

from agile.config import load_settings
from agile.ingest import carbon, octopus, weather
from agile.io import configure_logging


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["octopus", "carbon", "weather"], required=True)
    parser.add_argument("--start", required=True, help="Inclusive UTC date")
    parser.add_argument("--end", required=True, help="Exclusive UTC date")
    args = parser.parse_args()
    configure_logging()
    sources = {"octopus": octopus.ingest, "carbon": carbon.ingest, "weather": weather.ingest}
    sources[args.source](
        load_settings(), pd.Timestamp(args.start, tz="UTC"), pd.Timestamp(args.end, tz="UTC")
    )


if __name__ == "__main__":
    main()
