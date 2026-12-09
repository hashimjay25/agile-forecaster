# Local build log

## Phase 1 - Packaging and configuration

Created pinned Python 3.11 packaging, a Conda environment specification, strict
Pydantic configuration and project-relative paths. Conda is not installed on this
machine; local verification uses an isolated Python 3.11 virtual environment.
Acceptance commands and results are appended after execution.

Phase 1 verified: `ruff check .` clean; `pytest` 1 passed under Python 3.11.9.

## Phase 2 - Tariff ingestion

Implemented complete pagination, bounded HTTP retries, product validity selection,
strict UTC completeness and immutable month-partitioned Parquet with a DuckDB view.
Live discovery with `available_at=2025-11-01T00:00Z` found the configured import product.
The live rates endpoint reports 17,520 observations for the specified full year.
The spec's winter 23:00 boundary is incorrect for a London calendar day; delivery
days use local midnight (00:00 UTC in winter, 23:00 UTC the preceding day in BST).

Phase 2 verified: 6 tests passed; the live ingestion persisted 17,520 real prices
from 2025-11-01 inclusive to 2026-11-01 exclusive.

## Phase 3 - Carbon and weather

Added complete-window NESO national snapshots and Open-Meteo ECMWF single-run
archives, with both issuance and conservative eight-hour availability for weather.
The historical stitched forecast endpoint is deliberately not used: its initial
hours are not the day-ahead information set. NESO historical issuance is unknown;
archive forecasts become available at retrieval, not fabricated historical issue
times. Price-only modelling is the explicit default until exogenous history is
captured with defensible vintages. No observed weather enters model features.

The real ECMWF run returns null shortwave radiation at lead zero (there is no
preceding accumulation interval). Preserve that null rather than inventing zero;
all other missing variables/lead times fail the pull.

Phase 3 verified: 9 tests passed, including idempotency for both sources.
Live pulls persisted 48 carbon slots and 144 half-hourly weather forecast slots.
The year-long Octopus re-ingestion completed without changing the observation count.

## Phase 4 - Baselines

Added day/week seasonal-naive models with publication-time filtering, explicit
London wall-clock DST lag mapping, a chronological daily evaluation harness, MAE
by half-hour and 16:00-19:00 peak error. Outputs are persisted under reports.

Phase 4 verified: 184 target days / 8,834 slots; previous-day MAE 5.151303
p/kWh, previous-week MAE 6.416986 p/kWh. Ten tests passed.

## Phases 5-6 - Shared features and uncertainty

Added one availability-aware feature function, poisoning tests on both clock
changes, deterministic L1/L2 comparisons and three LightGBM quantile models.
Training expands and is repeated weekly; labels must have been published before
the retraining issue. Raw and online-calibrated coverage are reported separately.
Calibration uses only prior out-of-sample, already-available labels, never the
current target or a random split. Models and training provenance are saved.

Phases 5-6 verified: 14 tests passed. L1 beats L2 on MAE (4.764216 vs
4.851136 p/kWh); quantile P50 MAE is 4.738609. Calibrated coverage is
76.50%, mean width 13.491940 p/kWh. This is measured, not claimed to be exactly 80%.

## Phase 7 - Charging optimisation

Added CBC LP, bounded power, explicit infeasibility and realised-cost comparison
against fractional-final-slot plug-in charging and perfect foresight. VAT is
applied per delivery instant. P50/P90 select only forecasts issued by arrival.
The final backtest night lacks next-day forecasts and is excluded explicitly;
annualisation uses only complete nights. Negative-price overdelivery is retained
as specified and reported as a physical/battery-capacity limitation.

Phase 7 verified: 19 tests passed and 183 complete nights solved. P50 realised
saving is GBP 671.61 / GBP 1,339.55 annualised; regret versus perfect foresight is
GBP 33.69 / GBP 67.19 annualised. P90 saving is GBP 1,348.27 annualised.

## Phases 8-9 - Pipeline, monitoring and API

Added atomic immutable forecast logs, explicit historical replay provenance,
label-availability-filtered retraining, latest-pointer rollback and delayed-label
monitoring. Missing/stale labels produce an unknown drift state, not a false green.
The API and scheduling helper read only stored artefacts; response schemas expose
units, UTC/local timestamps and the actual forecast vintage used for each slot.
An offline pipeline mode supports reproducible historical execution.

Phases 8-9 verified: 23 tests passed, including HTTP-disabled API tests,
infeasible/invalid inputs and delayed-label drift thresholds. The offline replay
pipeline completed for 2026-11-01. The actual daily pipeline then refreshed
history through 2026-12-09 and wrote all 48 forecast slots for 2026-12-10.
It correctly reports unknown current drift until seven days of recent forecasts
have accumulated. The pipeline does not require unpublished target-day labels.

## Phases 10-11 - Local operations

Added multi-stage non-root container, local-only Compose bindings, push/PR lint
and test workflow, offline Streamlit visualisation and a current-user Windows
Task Scheduler registration script for 17:15 UTC daily. No Azure resource or
public endpoint is created; cloud deployment is outside the user's local-only scope.

Phases 10-11 verified: `ruff check .` clean, `pytest` 23 passed, `AppTest` ran
`dashboard/app.py` with zero exceptions, and `docker compose config --quiet`
validated `compose.yaml` (Docker Desktop Linux daemon was not running locally, so
image build is covered in `.github/workflows/ci.yml`).

## Phase 12 - README and technical write-up

Created `README.md` (Mermaid architecture diagram, backtest and LP savings tables,
problem framing, PowerShell quickstart, and limitations) and `docs/writeup.md`
(~1,050-word technical narrative grounded in the verified artefacts).
