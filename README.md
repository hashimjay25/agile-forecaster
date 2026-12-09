# Agile Price Forecaster + EV Charging Optimiser

End-to-end local ML forecasting, uncertainty calibration, linear-program EV charging optimisation, monitoring, FastAPI serving, and Streamlit dashboard for **Octopus Agile London (`region C`, `AGILE-24-10-01`)**.

> **Summary result (1 May 2026 – 1 Nov 2026 rolling-origin backtest, 184 target days / 8,834 half-hour slots):**
> Weekly-retrained LightGBM quantile regression (`P50`) achieves **4.74 p/kWh MAE** vs **5.15 p/kWh** for the previous-day (`D-1`) seasonal-naive baseline (**8.0% lower MAE**) and **6.42 p/kWh** for `D-7` (**26.2% lower MAE**), with **76.5%** empirical `P10–P90` coverage after online conformal calibration. Feeding `P50` forecasts into a PuLP/CBC charging LP saves **£671.61 over 183 complete overnight windows** (**£1,339.55/year annualised**, VAT-inclusive) versus naive plug-in charging—capturing **95.2%** of perfect-foresight LP savings.

---

## Architecture

```mermaid
flowchart LR
    subgraph Ingest["1. Immutable Raw Ingestion (UTC Parquet)"]
        O["Octopus Agile API<br/>AGILE-24-10-01 (Region C)"] --> S[("data/raw/{source}<br/>year=YYYY/month=MM")]
        W["Open-Meteo Single Runs<br/>ECMWF IFS 00Z runs"] --> S
        C["NESO Carbon Intensity<br/>National half-hourly"] --> S
    end

    subgraph Core["2. Leak-Free Modelling & Optimisation"]
        S --> D["DuckDB View + RawStore<br/>(available_at <= issue_time)"]
        D --> F["build_features()<br/>Shared train / backtest / serve"]
        F --> M["LightGBM L1 / L2 +<br/>Quantiles P10 / P50 / P90"]
        M --> K["Online Conformal Calibration<br/>+ Row-wise Monotonic Sort"]
        K --> L[("data/processed/forecast_log<br/>models/latest.json")]
        L --> LP["PuLP CBC Charging LP<br/>+ Dated VAT Multipliers"]
        L --> DR["7-Day Rolling Drift Monitor<br/>(> 1.3x Backtest MAE)"]
    end

    subgraph Serve["3. Offline Local Serving (Zero Request-Time HTTP)"]
        L --> API["FastAPI<br/>GET /health, /forecast<br/>POST /schedule"]
        L --> UI["Streamlit Dashboard<br/>Bands, LP Plan & Drift"]
        DR --> UI
    end
```

---

## Problem Framing & Timezone Conventions

- **UTC everywhere internally:** Every stored timestamp (`valid_from`, `valid_to`, `available_at`, `issued_at`, `issue_time`, `target_slot`) is timezone-aware UTC. Conversion to `Europe/London` happens only for calendar feature extraction, delivery-day slicing, and display.
- **Delivery day `D`:** Midnight-to-midnight `Europe/London` (`00:00Z–00:00Z` in GMT winter; `23:00Z` on `D-1` to `23:00Z` on `D` during BST, with **46 slots** on `2026-03-29` and **50 slots** on `2026-10-25`).
- **Issue time (`10:00 Europe/London` on `D-1`):** Forecasts for all half-hour slots of London delivery day `D` are issued at `10:00` London local time on `D-1`, six hours before assumed Agile rate publication (`16:00` London on `D-1`). At `10:00` on `D-1`, all slots of `D-1` have already been published (on `D-2` afternoon), so `price_lag_1d` is genuinely available without leakage while delivery-day `D` prices are strictly excluded.
- **VAT handling:** Models train and evaluate on **`value_exc_vat` (p/kWh)**. Dated VAT multipliers from `config/settings.yaml` (`5%` before `2026-09-30T23:00:00Z`, `0%` from `2026-09-30T23:00:00Z` to `2027-03-31T23:00:00Z` per UK SI 2026/987, `5%` thereafter) are applied only when computing £ charging costs.

---

## Backtest Results (1 May 2026 – 1 Nov 2026)

Expanding-window rolling-origin backtest over **184 London delivery days (8,834 half-hour slots)**, retrained every **7 days** using only labels whose `available_at <= issue_time`:

### Point & Median Forecast Accuracy (`value_exc_vat`, p/kWh)

| Model | Overall MAE (p/kWh) | Overall RMSE (p/kWh) | London Peak 16:00–19:00 MAE (p/kWh) | Notes |
|---|---:|---:|---:|---|
| Seasonal Naive (`D-7`, same local slot) | 6.42 | 9.92 | 6.51 | Weekly wall-clock lag |
| Seasonal Naive (`D-1`, same local slot) | 5.15 | 8.13 | 5.11 | Strong persistence during stable evening peaks |
| LightGBM Point (`regression` / L2) | 4.85 | 6.87 | **4.95** | Best RMSE and best 16:00–19:00 peak MAE |
| LightGBM Point (`regression_l1` / L1) | 4.76 | 7.02 | 5.35 | Beats L2 on overall MAE as expected for L1 loss |
| **LightGBM Quantile (`P50`)** | **4.74** | 7.02 | 5.30 | **Best overall MAE** (-8.0% vs `D-1`, -26.2% vs `D-7`) |

### Uncertainty Calibration (`P10–P90`)

| Interval Variant | Empirical Coverage (Target 80%) | Mean Width (p/kWh) | Pinball P10 | Pinball P50 | Pinball P90 |
|---|---:|---:|---:|---:|---:|
| Raw LightGBM Quantiles (sorted) | 67.1% | 10.69 | — | — | — |
| **Online Conformalised `P10–P90`** | **76.5%** | **13.49** | **1.42** | **2.37** | **0.92** |

Online conformalisation widens raw sorted `[P10, P90]` symmetrically using the 80th percentile of non-conformity scores over the preceding 28 days of already-published out-of-sample forecasts, lifting coverage from `67.1%` to `76.5%` without peeking at future labels.

---

## EV Charging Optimiser Savings

Evaluated over **183 complete overnight windows** (`2026-05-01` through `2026-10-30`; `2026-10-31` is excluded because `2026-11-01` lies outside the 6-month backtest horizon).
Scenario: plug in **`18:00` London**, depart **`07:00` London**, **`30.0 kWh`** battery energy required, **`7.0 kW`** max charger power, **`η = 0.90`** charger efficiency, priced at realised **VAT-inclusive** Agile unit rates:

| Charging Strategy | 183-Night Cost (£) | Mean Cost / Night (£) | Annualised Cost (£/yr) | Annualised Saving vs Plug-In (£/yr) | Annualised Regret vs Perfect Foresight (£/yr) |
|---|---:|---:|---:|---:|---:|
| Naive Plug-In (7 kW on arrival) | £1,893.38 | £10.35 | £3,776.41 | £0.00 | £1,406.75 |
| **LP on `P50` Forecast** | **£1,221.77** | **£6.68** | **£2,436.86** | **£1,339.55** | **£67.19** |
| LP on `P90` Forecast (pessimistic) | £1,217.40 | £6.65 | £2,428.15 | £1,348.27 | £58.48 |
| Perfect Foresight LP (actual prices) | £1,188.08 | £6.49 | £2,369.67 | £1,406.75 | £0.00 |

*Annualisation method:* mean realised GBP per complete backtest night × `365` (this is an annualised daily-30-kWh benchmark scenario, not a typical household mileage bill).

---

## Local Quickstart (Windows PowerShell)

```powershell
# 1. Create Python 3.11 virtual environment and install pinned dependencies
uv venv --python 3.11 .venv
.\.venv\Scripts\python.exe -m ensurepip
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"

# 2. Ingest Octopus Agile history (idempotent UTC Parquet + DuckDB view)
.\.venv\Scripts\python.exe -m agile.ingest --source octopus --start 2025-11-01 --end 2026-11-01

# 3. Run 6-month rolling-origin backtest + EV charging evaluation
.\.venv\Scripts\python.exe -m agile.models.backtest --start 2026-05-01 --end 2026-11-01
.\.venv\Scripts\python.exe -m agile.optimise.evaluate

# 4. Refresh latest prices, write forecast_log + latest.json + monitoring.json
.\.venv\Scripts\python.exe -m agile.pipeline --replay-backtest

# 5. Serve FastAPI and Streamlit dashboard locally (offline artefact readers)
.\.venv\Scripts\python.exe -m uvicorn agile.api.main:app --host 127.0.0.1 --port 8000
.\.venv\Scripts\python.exe -m streamlit run dashboard\app.py
```

Optional daily local scheduling on Windows (17:15 UTC, after afternoon Agile publication):

```powershell
.\scripts\Register-DailyTask.ps1
```

Rollback to a prior model run at any time by updating `models/latest.json` (`{"run_id": "<previous-run-id>"}`); FastAPI hot-reloads when `latest.json` changes.

---

## Limitations

1. **VAT policy discontinuity:** UK domestic electricity VAT dropped from `5%` to `0%` between `1 Oct 2026` (`2026-09-30T23:00Z`) and `31 Mar 2027` (`2027-03-31T23:00Z`). Training on `value_exc_vat` prevents policy-step distortion in the model, while dated VAT multipliers price £ schedules accurately, but future legislative extensions require updating `config/settings.yaml`.
2. **Tree-model extrapolation at price extremes:** LightGBM trees predict piecewise-constant averages of training leaves and cannot extrapolate beyond historically observed minimum or maximum prices ( up to Agile's tariff cap or deeper negative wholesale plunges).
3. **One-day label delay in drift monitoring:** Half-hourly forecasts issued on `D-1` for delivery day `D` cannot be scored over a full delivery day until `D+1` (`label_delay_hours = 24`). Consequently, `reports/monitoring.json` reflects a 24-hour delayed 7-day rolling MAE (`drift = rolling_mae > 1.3 × backtest_mae`) and explicitly reports `status = "insufficient_recent_labels"` (`drift = null`) if fewer than 7 contiguous days of recent forecasts exist.
4. **Single region, single tariff version, and exogenous archive vintages:** Evaluation covers London (`region C`) on `AGILE-24-10-01`. Historical NESO carbon forecasts do not expose original issuance timestamps, so `use_exogenous` defaults to `false` for strict leak-free historical backtesting even though archived ECMWF single-run weather (`single-runs-api.open-meteo.com`) and carbon ingestion are implemented and tested.
5. **Stylised battery LP:** The charging LP enforces `Σ η p_t Δt >= E` and `0 <= p_t <= P` without an upper battery state-of-charge cap; during negative-price slots, the solver intentionally charges at `P` and can overdeliver above `E`.

See [`docs/writeup.md`](./docs/writeup.md) for the full ~1,000-word technical write-up and [`docs/build_log.md`](./docs/build_log.md) for phase-by-phase verification notes.
