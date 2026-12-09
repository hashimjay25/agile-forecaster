# Agile Price Forecasting and EV Charging Optimisation: Design, Backtest, and Operational Lessons

## 1. Problem Framing and Operational Constraints

Octopus Agile exposes half-hourly residential electricity tariffs tied to day-ahead wholesale auction settlements in Great Britain. Prices vary sharply across the day—routinely dipping to zero or negative values overnight and on windy afternoons while spiking between 16:00 and 19:00 London time due to peak distribution charges and tight thermal margins. For an electric vehicle owner who plugs in at 18:00 and departs at 07:00 needing 30 kWh of battery energy, naive "charge immediately on arrival" behaviour concentrates demand directly inside the early-evening peak.

To turn price forecasting into an honest decision-support system rather than a hindsight exercise, every design choice was anchored to **information availability at issue time**. Octopus publishes Agile rates for London delivery day $D$ around 16:00 `Europe/London` on day $D-1$. We fix the forecast issue time at **10:00 `Europe/London` on $D-1$**—six hours before publication—and predict all half-hour slots of London calendar day $D$ (local midnight to local midnight: 48 slots on standard days, 46 slots on the 29 March 2026 GMT-to-BST spring-forward Sunday, and 50 slots on the 25 October 2026 BST-to-GMT autumn-back Sunday). Internally, every timestamp is stored and validated in UTC (`DatetimeTZDtype` UTC), converting to `Europe/London` strictly for local calendar alignment and human-readable outputs.

Crucially, distinguishing **delivery timestamp (`valid_from`)** from **information availability (`available_at`)** avoids both data leakage and artificial blindness. At 10:00 London on $D-1$, delivery slots later that afternoon on $D-1$ lie in the future on the clock, yet their Agile tariff rates were already published at 16:00 on $D-2$. Filtering historical series by `available_at <= issue_time` allows `price_lag_1d` (same London wall-clock slot on $D-1$) to be used legitimately for every slot of day $D$, while strictly blocking any unpublished slot of day $D$ itself. By contrast, rolling 7-day and 28-day mean and volatility features are restricted to `valid_from < issue_time` so summary statistics reflect elapsed market history. This contract is enforced by automated poisoning tests across both 2026 clock-change days.

## 2. Data Engineering, Exogenous Vintages, and the October 2026 VAT Cut

Raw observations are written once to month-partitioned Parquet files under `data/raw/{source}/year=YYYY/month=MM/observations.parquet` and exposed via DuckDB views. Writes are idempotent for identical re-ingestions and fail loudly if a repeat pull attempts to mutate an existing primary key, or if pagination or slot completeness (`days × 48` in UTC) fails. Zero (`0.00 p/kWh`) and negative prices are preserved untouched.

Building leak-free exogenous pipelines surfaced two practical archive subtleties that naive backtests often miss:

1. **Weather forecast vintages:** Open-Meteo's standard Historical Forecast API stitches the earliest hours of successive model updates into a near-analysis time series, understatedly leaking short-lead accuracy into a 14-to-38-hour day-ahead forecast. Instead, our weather module queries Open-Meteo's **Single Runs API** (`ecmwf_ifs` 00:00 UTC runs) and tags each run with an explicit conservative 8-hour availability delay (`available_at = issued_at + 8h`). It also preserves ECMWF's null `shortwave_radiation` at lead-zero initialisation rather than fabricating zeros.
2. **Carbon intensity vintages:** While NESO's Carbon Intensity API provides historical half-hourly `forecast` and `actual` series, the public archive does not expose the original issuance timestamp of historical forecasts. Treating archived carbon forecasts as known at 10:00 on $D-1$ cannot be proven leak-free retrospectively. Therefore, carbon snapshots are stamped with `available_at = retrieved_at`, and `use_exogenous` defaults to `false` in the baseline historical backtest until prospective snapshots accumulate.

Policy regimes also shift independently of wholesale electricity fundamentals. Under UK Statutory Instrument 2026/987 (HMRC Revenue and Customs Brief 10, 2026), Great Britain domestic electricity VAT dropped from **5% to 0%** from `1 October 2026 00:00 BST` (`2026-09-30T23:00:00Z`) through `31 March 2027` (`2027-03-31T23:00:00Z`). Training on `value_inc_vat` would bake a 5% structural break directly into October 2026 labels. Training exclusively on **`value_exc_vat`** isolates wholesale-linked tariff dynamics, while dated VAT multipliers in `config/settings.yaml` convert scheduled kWh into accurate £ costs.

## 3. Rolling-Origin Backtest and Uncertainty Calibration

We ingested all **17,520 half-hour slots** of `AGILE-24-10-01` (region `C`) from `2025-11-01T00:00Z` to `2026-11-01T00:00Z` (plus live refresh through December 2026) and ran an expanding-window rolling-origin backtest across **6 full calendar months** (`2026-05-01` to `2026-11-01`, 184 target days, 8,834 slots). Models retrain every 7 days using deterministic LightGBM trees (`n_estimators=140`, `num_leaves=15`, `min_child_samples=60`) on a single shared `build_features()` implementation.

Across all 8,834 out-of-sample slots:
- **Weekly seasonal naive (`D-7`)** scored **6.42 p/kWh MAE** (`9.92` RMSE; `6.51` peak 16:00–19:00 MAE).
- **Daily seasonal naive (`D-1`)** proved a much tougher benchmark at **5.15 p/kWh MAE** (`8.13` RMSE; `5.11` peak MAE).
- **LightGBM L2 (`regression`)** reduced overall MAE to **4.85 p/kWh**, achieved the best **RMSE (`6.87 p/kWh`)**, and delivered the lowest **16:00–19:00 London peak MAE (`4.95 p/kWh`)**.
- **LightGBM L1 (`regression_l1`)** matched the MAE evaluation metric better overall at **4.76 p/kWh MAE** (`7.02` RMSE), though shrinking toward conditional medians slightly underpredicted sharp evening spikes (`5.35` peak MAE).
- **LightGBM Quantile `P50`** achieved the best overall **4.74 p/kWh MAE** (**8.0% below `D-1`** and **26.2% below `D-7`**).

Raw LightGBM quantile models (`alpha = 0.1, 0.5, 0.9`), even after row-wise monotonic sorting (`P10 <= P50 <= P90`), were overconfident under non-stationary wholesale volatility, achieving only **67.1% empirical coverage** (mean width `10.69 p/kWh`). Adding an **online split-conformal adjustment**—computing the 80th percentile of symmetric interval residuals over the trailing 28 days of already-published out-of-sample predictions—raised `P10–P90` coverage to **76.5%** (mean width `13.49 p/kWh`, pinball losses `1.42 / 2.37 / 0.92` p/kWh), substantially closer to the nominal 80% target without leaking future errors.

## 4. LP Charging Value, Serving Hygiene, and Limitations

Forecast accuracy only matters if its ordinal price rankings induce low-cost schedules. For each of the **183 complete overnight windows** (`18:00` to `07:00` London, `30 kWh` battery demand, `7 kW` charger limit, `η = 0.9`), PuLP's bundled CBC solver minimised expected VAT-inclusive cost using only forecasts issued at or before plug-in time, then evaluated the chosen power profile against realised VAT-inclusive prices:

- **Naive plug-in charging** cost **£1,893.38** (£10.35/night; **£3,776.41/year** annualised).
- **LightGBM `P50` LP scheduling** cost **£1,221.77** (£6.68/night; **£2,436.86/year** annualised), saving **£671.61** over 6 months (**£1,339.55/year** annualised).
- **Risk-averse `P90` LP scheduling** performed slightly better still at **£1,217.40** (**£1,348.27/year** annualised saving), because penalising upper-tail uncertainty steered charging away from shoulder slots prone to price spikes.
- **Perfect foresight LP** cost **£1,188.08** (**£2,369.67/year** annualised), meaning day-ahead `P50` forecasts captured **95.2%** of all theoretically attainable shifting value (mean regret of just **18.4p per night**).

For local production hygiene, neither FastAPI (`/health`, `/forecast`, `/schedule`) nor the Streamlit dashboard makes external HTTP calls at request time; both read immutable forecast logs and hot-reload via `models/latest.json` for one-step rollback. Key limitations remain explicit: tree ensembles cannot extrapolate beyond training price extremes; the stylised LP (`Σ η p_t Δt >= E`) lacks a battery capacity ceiling and intentionally over-charges during negative-price periods; historical backtests omit carbon forecasts due to unarchived issuance times; and rolling 7-day drift alerts (`rolling_mae > 1.3 × backtest_mae = 6.16 p/kWh`) carry an unavoidable 24-hour label delay until a full delivery day has elapsed.
