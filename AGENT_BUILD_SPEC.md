# Build Spec: Agile Price Forecaster + EV Charging Optimiser

You are building a complete, production-style ML project end to end. Read this whole file before writing code. Work through the phases in order, and do not start a phase until the previous phase's acceptance checks pass.

## 1. Goal

Forecast Octopus Agile half-hourly electricity prices for London (region C) with P10/P50/P90 uncertainty bands. Use the forecast to schedule EV charging at minimum cost, and measure the £ saved against naive "plug-in" charging. Deploy it as a monitored API on Azure.

Target pitch: *"I forecast half-hourly prices with calibrated P10–P90 bands, fed them into an LP scheduler, and showed it saves £X a year versus plug-in charging, deployed as a monitored API on Azure."*

## 2. Definition of done

All of these must be true:

1. A public URL serves `GET /forecast` and `POST /schedule`, plus a Streamlit dashboard.
2. A rolling-origin backtest over at least 6 months beats a seasonal-naive baseline on MAE, or the README explains honestly why not.
3. P10–P90 interval coverage is reported and close to 80%.
4. Optimiser savings are reported against plug-in charging and against perfect foresight.
5. CI runs ruff and pytest on every push, and a daily scheduled job refreshes data and forecasts.
6. A drift flag is raised when the 7-day rolling MAE exceeds the backtest MAE by 30%.
7. The README has an architecture diagram, results tables and a limitations section, and a roughly 1,000-word write-up exists in `docs/writeup.md`.

## 3. Non-negotiable design rules

- **UTC everywhere internally.** Every timestamp column is a tz-aware UTC datetime. Convert to `Europe/London` only for display and for calendar features.
- **Raw data is immutable.** Ingestion writes raw data, and it is never edited. Features and models must be rebuildable from raw alone.
- **One feature function.** Training, backtesting and serving all import the same `build_features()`. No notebook-only transforms.
- **Config, not constants.** Product codes, region, VAT schedule, battery and charger defaults, paths and quantiles all live in `config/settings.yaml`.
- **No external calls at request time.** The API and dashboard read only stored artefacts.
- **No leakage.** Every feature must be known at the forecast issue time (Section 6.2). This is enforced by a test.
- **Never delete real observations.** Zero and negative prices are valid data. Drop rows only if they are duplicates or malformed.

## 4. Environment and stack

- Python 3.11, Conda env, dependencies pinned in `pyproject.toml`.
- Local machine is Windows with PowerShell. Use bash only in the Dockerfile and CI.
- Libraries: `requests` (or `httpx`), `pydantic`, `pandas`, `pyarrow`, `duckdb`, `lightgbm`, `pulp` (bundled CBC solver), `fastapi`, `uvicorn`, `streamlit`, `pyyaml`, `holidays` (UK bank holidays), `pytest`, `ruff`.
- Cloud: Azure Container Registry, Azure Container Apps (API, scale to zero), Container Apps Job (daily cron), Blob Storage accessed through managed identity, never connection strings. Stay within a $150/month credit.

## 5. Repo layout

```
agile-forecaster/
├── config/settings.yaml
├── data/raw/                # gitignored
├── data/processed/          # gitignored
├── src/agile/
│   ├── config.py            # loads settings.yaml into a Pydantic model
│   ├── ingest/              # octopus.py, carbon.py, weather.py, store.py
│   ├── features/            # build.py
│   ├── models/              # baseline.py, lgbm.py, backtest.py, metrics.py
│   ├── forecast/            # predict.py
│   ├── optimise/            # charging_lp.py
│   ├── monitor/             # drift.py
│   ├── pipeline.py          # daily entry point: ingest -> features -> forecast -> monitor
│   └── api/                 # main.py, schemas.py
├── dashboard/app.py
├── tests/
├── notebooks/               # EDA only, never imported
├── docs/writeup.md
├── Dockerfile
├── .github/workflows/ci.yml
└── README.md
```

## 6. Component specifications

### 6.1 Ingestion (`src/agile/ingest/`)

**Octopus Agile** (public REST API, no key needed for tariff data):

- Products: `GET https://api.octopus.energy/v1/products/`. Agile products have codes like `AGILE-24-10-01`. Check whether the list returns only products on sale now, and how to include historical versions. Verify this against the live API docs.
- Region from postcode: `GET /v1/industry/grid-supply-points/?postcode=...` returns `group_id` `_C` for London.
- Unit rates: `GET /v1/products/{product}/electricity-tariffs/E-1R-{product}-{region}/standard-unit-rates/?period_from=...&period_to=...&page_size=1500`.
- Responses are paginated: `{"count", "next", "previous", "results"}`. Follow `next` until it is `None`.
- Each result is `{value_exc_vat, value_inc_vat, valid_from, valid_to, payment_method}`. Timestamps are ISO strings with a `Z` suffix. Results come back newest-first.
- History may span several Agile product versions. Stitch them into one continuous series: for each slot, keep the version whose validity covers it, and fail loudly on overlaps or gaps.

**Carbon intensity:** NESO Carbon Intensity API, half-hourly, regional or national, forecast and actual. Store both.

**Weather:** Open-Meteo for London. **For backtesting, use Open-Meteo's historical *forecast* data, not observed weather**, otherwise the backtest knows tomorrow's weather. Variables: temperature, wind speed at 100 m, shortwave radiation.

**Storage (`store.py`):**

- Parquet under `data/raw/{source}/year=YYYY/month=MM/`, with timestamps in UTC.
- The unique key is `(source, product_code, region, valid_from)` for prices, and the analogous key for the other sources.
- **Idempotent:** re-ingesting any window must not create duplicates. Upsert by key, rewriting only the touched month partitions.
- A DuckDB view or table over the Parquet files is available for queries.
- HTTP: timeout, retry with backoff on 5xx and 429, and raise if a page still fails. Never write a partial pull silently.
- CLI: `python -m agile.ingest --source octopus --start 2025-01-01 --end 2026-12-01`.

**Completeness checks to implement:**

- The row count over a UTC window equals `days × 48`.
- Grouped by `Europe/London` date, every day has 48 slots, except clock-change days, which have 46 (last Sunday in March) or 50 (last Sunday in October).
- No timestamp appears more than once.

### 6.2 Problem framing and features (`src/agile/features/build.py`)

- **Issue time:** Agile prices for delivery day D are published on the afternoon of D−1. Define the issue time as **10:00 Europe/London on D−1**, which is before publication. The target is all slots of delivery day D, from 23:00 UTC on D−1 to 23:00 UTC on D in winter (adjust for BST). Document this in the README.
- **Target:** `value_exc_vat` (p/kWh). Do not train on `value_inc_vat` (see Section 7).
- **Signature:** `build_features(issue_time: pd.Timestamp, target_slots: pd.DatetimeIndex, store) -> pd.DataFrame`. It must only read data with timestamps at or before `issue_time` (weather and carbon *forecasts* issued at or before `issue_time` are allowed).
- **Candidate features:**
  - Slot of day: define it from London local time and handle the 46- and 50-slot days explicitly, for example with a fractional local hour plus a `is_clock_change_day` flag. Document the choice.
  - Day of week, weekend flag, UK bank holiday flag.
  - Price lags available at issue time. At 10:00 on D−1, prices exist up to the end of day D−1, but not for D. So use same slot on D−1, same slot on D−7, and rolling means and standard deviations over the past 7 and 28 days.
  - Weather forecast for the target slot, and the carbon-intensity forecast.
- The same function is used for backtest, training and serving.

### 6.3 Models (`src/agile/models/`)

- **Baselines:** same slot on the previous day, and same slot on the previous week. Every model is judged against both.
- **LightGBM point model:** compare `objective="regression"` (L2) with `"regression_l1"`, and report which matches MAE better.
- **Quantile models:** LightGBM with `objective="quantile"` at `alpha` = 0.1, 0.5 and 0.9.
- **Quantile crossing:** enforce P10 ≤ P50 ≤ P90 by sorting the three predictions per row. Test it.
- Prices can be negative or exactly zero, and the product terms cap them. Tree models cannot extrapolate beyond the training target range; note this in the limitations.
- Save artefacts as `models/{run_id}/model_q{alpha}.txt` plus `metadata.json` (training window, features, metrics, git SHA). A `latest.json` pointer names the current run, which gives a rollback mechanism.

### 6.4 Evaluation (`src/agile/models/backtest.py`)

- **Rolling-origin backtest:** expanding training window, retrained weekly, each target day forecast as if live from its issue time, covering at least 6 months of target days.
- **Metrics (`metrics.py`):** MAE, RMSE, mean pinball loss per quantile, P10–P90 coverage (target ≈ 80%), mean interval width, and MAE by slot of day with 16:00–19:00 London called out separately.
- **Outputs:** `reports/backtest_metrics.json`, plus a markdown results table pasted into the README.
- Never use a random K-fold split.

### 6.5 Charging optimiser (`src/agile/optimise/charging_lp.py`)

The linear program covers the slots between plug-in and departure:

```
minimise    Σ_t c_t · p_t · Δt
subject to  Σ_t η · p_t · Δt ≥ E
            0 ≤ p_t ≤ P   for all t
```

Here `p_t` is power (kW), `Δt` = 0.5 h, `c_t` is price (p/kWh), `η` is charger efficiency (default 0.9), `E` is the energy needed in the battery (kWh), and `P` is the charger limit (kW, default 7).

- Use PuLP with CBC.
- If `η · P · Δt · n_slots < E`, raise a clear `InfeasibleScheduleError`.
- When prices are negative, the LP still respects `p_t ≤ P`, and charging more than `E` is allowed by the `≥` constraint. Document the behaviour.
- **Evaluation:** realised cost is the schedule chosen from the forecast (default P50; also test P90 as a pessimistic plan), priced at the *actual* prices. Compare it against:
  - Plug-in charging: full power from arrival until `E` is met.
  - Perfect foresight: the LP run on actual prices.
- **Default scenario for headline savings:** plug in at 18:00 London time, depart at 07:00, 30 kWh needed, 7 kW charger, every day across the backtest period. Annualise the savings.
- **VAT for £ figures:** apply the VAT schedule from config to the exc-VAT prices by slot date (Section 7).

### 6.6 API (`src/agile/api/`)

- `GET /health` returns status and the run ID of the loaded artefacts.
- `GET /forecast?date=YYYY-MM-DD` returns stored P10/P50/P90 per slot for that London delivery date, in UTC with London local time added.
- `POST /schedule` takes `{plug_in: datetime, departure: datetime, kwh_needed: float, max_kw: float, quantile: "p50"|"p90"}` and returns the per-slot schedule, expected cost and energy delivered.
- Use Pydantic request and response models. Invalid input returns 422, and an infeasible request returns 422 with a clear message.
- The API reads artefacts from local disk or Blob Storage, chosen by config, and never calls external APIs.

### 6.7 Dashboard (`dashboard/app.py`)

Streamlit, reading the same artefacts, showing:
- Forecast band vs actual prices.
- Schedule vs price.
- Rolling 7-day MAE.
- The drift flag.

### 6.8 Monitoring (`src/agile/monitor/drift.py`)

- Store every forecast at issue time in `data/processed/forecast_log/`, keyed by `(issue_time, target_slot)`.
- Join actuals once they're published.
- Compute 7-day rolling MAE and coverage. Set `drift = rolling_mae > 1.3 × backtest_mae`. Write it to `reports/monitoring.json` and log it.
- Labels arrive a day late; document what this means for alerting.
- Use structured JSON logging across the pipeline and API.

### 6.9 Packaging, CI and deployment

- **Dockerfile:** multi-stage build, slim base, pinned dependencies, non-root user, exposes the Uvicorn port.
- **`.github/workflows/ci.yml`:** run ruff and pytest on every push. On `main`, also build and push to ACR, then deploy.
- **Azure:**
  - Container Apps for the API, scaling to zero.
  - A Container Apps Job on a daily cron running `python -m agile.pipeline` after Agile publication (for example 17:00 London).
  - Blob Storage holds the artefacts, accessed through managed identity.
- **Fallback if behind schedule:** a GitHub Actions cron for the daily job.
- **Rollback:** repoint `latest.json` to the previous run ID.

## 7. Known data facts (verified during exploration)

- `AGILE-24-10-01`, region C, covers 1 Nov 2025 to 1 Nov 2026 completely: 17,520 rows = 365 × 48, with nothing missing. Older history may need other product versions.
- **VAT:** domestic electricity VAT went from 5% to 0% from 1 Oct 2026 00:00 London time (`2026-09-30T23:00Z`). The temporary cut was announced to run until 31 March 2027, with reports of an extension to July 2027; verify the end date on GOV.UK. So:
  - Train on `value_exc_vat`.
  - Store the VAT schedule in config as dated rates, and apply it only when reporting £.
- Zero prices (exactly 0.00p) and negative prices occur (for example overnight in December and around midday in March). Keep them. Never compute `inc / exc` ratios without guarding against division by zero.
- Clock-change days in the window: 29 Mar 2026 has 46 London slots, and 25 Oct 2026 has 50.

## 8. Required tests (`tests/`)

| Test | Asserts |
|---|---|
| `test_leakage.py` | No feature value is derived from data timestamped after `issue_time`, on a fixture that includes a clock-change day |
| `test_ingest_idempotent.py` | Ingesting the same window twice gives the same row count and no duplicate keys |
| `test_completeness.py` | Slot counts are 48 per UTC day, and 46 or 50 on London clock-change days |
| `test_quantiles.py` | P10 ≤ P50 ≤ P90 for every row |
| `test_lp.py` | Feasible case solves; delivered energy ≥ `E`; power within bounds; infeasible case raises `InfeasibleScheduleError`; with uniform prices, cost equals the plug-in cost |
| `test_api.py` | FastAPI `TestClient`: `/health` returns 200, `/forecast` follows the schema, `/schedule` works on valid input and returns 422 on invalid or infeasible input |
| `test_vat.py` | The VAT schedule applies 5% before `2026-09-30T23:00Z` and 0% from then |

Use fixtures and mocks for HTTP. Tests must not hit live APIs.

## 9. Build order and acceptance checks

| Phase | Build | Accept when |
|---|---|---|
| 1 | Env, `pyproject.toml`, ruff, config loader, `.gitignore` | `ruff check` and `pytest` run clean on an empty suite |
| 2 | Octopus ingestion + store + DuckDB | ≥ 12 months ingested; idempotency and completeness tests pass |
| 3 | Carbon + weather ingestion | Same checks pass for both sources |
| 4 | Baselines + backtest harness | Baseline MAE by slot printed |
| 5 | Features + leakage test + LightGBM point model | LightGBM vs baselines table produced |
| 6 | Quantile models + metrics | Coverage, pinball loss and peak-slot error reported |
| 7 | LP optimiser + savings evaluation | Annual £ saving versus plug-in and perfect foresight, with method stated |
| 8 | Forecast pipeline + monitoring | `python -m agile.pipeline` runs end to end locally and writes the forecast log and monitoring JSON |
| 9 | FastAPI + tests | API tests pass |
| 10 | Dockerfile + CI | Image runs locally; CI is green |
| 11 | Azure deploy + scheduled job + Streamlit | Public URL works end to end; the job runs on cron |
| 12 | README + write-up | Architecture diagram, results tables, limitations, ~1,000-word write-up |

**If short on time, cut in this order:** Streamlit polish, then the drift alert, then the Container Apps Job (switch to a GitHub Actions cron). Never cut the backtest or the baseline comparison.

## 10. Output expectations

- Small, typed, documented functions. Docstrings state units (p/kWh, kW, kWh) and timezone.
- Never hard-code secrets. Nothing under `data/` is committed.
- At the end of each phase, append a short entry to `docs/build_log.md`: what was built, how it was verified, and open issues.
- The README limitations section must cover: the VAT policy change, tree-model extrapolation at price extremes, the one-day label delay in monitoring, and the use of a single region and product version.
