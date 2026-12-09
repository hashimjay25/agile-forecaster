"""Offline Streamlit UI: python -m streamlit run dashboard\\app.py."""

import json
from datetime import timedelta

import altair as alt
import pandas as pd
import streamlit as st

from agile.api.main import schedule_payload
from agile.api.schemas import ScheduleRequest
from agile.config import load_settings
from agile.forecast.predict import ArtifactRepository
from agile.ingest.store import RawStore
from agile.optimise.charging_lp import InfeasibleScheduleError

st.set_page_config(page_title="Agile | Forecast & charge", page_icon="⚡", layout="wide")
settings = load_settings()


@st.cache_resource(ttl=60)
def repository():
    return ArtifactRepository(settings)


def report(name):
    path = settings.paths.reports / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


st.title("Agile | Forecast & charge")
st.caption(
    "London region C · half-hourly forecasts · stored artefacts only · no request-time network"
)
try:
    repo = repository()
except FileNotFoundError as error:
    st.error(f"Forecast artefacts are missing: {error}. Run python -m agile.pipeline first.")
    st.stop()

dates = sorted(repo.forecasts.target_slot.dt.tz_convert(settings.timezone).dt.date.unique())
overnights = [day for day in dates if day + timedelta(days=1) in dates]
default_day = overnights[-1] if overnights else dates[-1]
with st.sidebar:
    st.header("Delivery day")
    selected = st.selectbox("London date", dates, index=dates.index(default_day))
    st.caption(f"Loaded model: {repo.run_id}")
    st.caption(f"Latest stored delivery date: {dates[-1]}")
    st.caption("Restart API or wait up to 60 seconds here after a pipeline refresh.")
    if st.button("Reload artefacts"):
        st.cache_resource.clear()
        st.rerun()

metrics = report("backtest_metrics.json")
savings = report("savings.json")
monitoring = report("monitoring.json")
columns = st.columns(4)
columns[0].metric(
    "Backtest P50 MAE",
    f"{metrics['metrics']['p50']['mae']:.2f} p/kWh" if metrics else "Not evaluated",
)
columns[1].metric(
    "P10–P90 coverage",
    f"{metrics['metrics']['interval']['coverage']:.1%}" if metrics else "Not evaluated",
)
columns[2].metric(
    "Annualised P50 saving",
    f"£{savings['summary']['p50_saving_gbp']['annualised_gbp']:,.0f}"
    if savings
    else "Not evaluated",
)
drift = monitoring.get("drift") if monitoring else None
columns[3].metric("Drift flag", "Unknown" if drift is None else ("Raised" if drift else "Clear"))
st.caption(
    "Savings use the configured 30 kWh daily overnight scenario, not an actual annual bill. "
    "Intervals are empirically calibrated, not a coverage guarantee."
)

forecast = repo.day(str(selected))
actuals = RawStore(settings).prices().set_index("valid_from").value_exc_vat
chart_data = forecast.copy()
chart_data["actual"] = actuals.reindex(pd.DatetimeIndex(forecast.target_slot)).to_numpy()
st.subheader("Forecast band vs actual price")
st.caption(
    f"Issue: {forecast.issue_time.iloc[0].tz_convert(settings.timezone).isoformat()} · "
    f"Origin: {forecast.origin.iloc[0]} · chart axis UTC; table and forms London local time."
)
if forecast.origin.iloc[0] != "prospective":
    st.info(
        "This is an as-of historical replay, not a forecast physically published at its issue time."
    )
base = alt.Chart(chart_data).encode(x=alt.X("target_slot:T", title="Delivery time (UTC)"))
band = base.mark_area(opacity=0.2).encode(
    y=alt.Y("p10:Q", title="Price (p/kWh excluding VAT)"), y2="p90:Q"
)
lines = (
    base.transform_fold(["p50", "actual"], as_=["series", "price"])
    .mark_line()
    .encode(y="price:Q", strokeDash="series:N", tooltip=["target_slot:T", "series:N", "price:Q"])
)
st.altair_chart((band + lines).properties(height=320), use_container_width=True)
with st.expander("Half-hourly forecast table"):
    table = chart_data[["target_slot", "p10", "p50", "p90", "actual"]].copy()
    table.insert(1, "London time", table.target_slot.dt.tz_convert(settings.timezone).astype(str))
    st.dataframe(table, hide_index=True, use_container_width=True)

st.subheader("Plan charging")
with st.form("schedule"):
    fields = st.columns(4)
    arrival_date = fields[0].date_input("Plug-in date (London)", value=selected)
    arrival_time = fields[0].time_input(
        "Plug-in time", value=pd.Timestamp("18:00").time(), step=1800
    )
    departure_date = fields[1].date_input(
        "Departure date (London)", value=selected + timedelta(days=1)
    )
    departure_time = fields[1].time_input(
        "Departure time", value=pd.Timestamp("07:00").time(), step=1800
    )
    energy = fields[2].number_input(
        "Battery energy needed (kWh)", min_value=0.0, value=settings.charger.kwh_needed
    )
    power = fields[2].number_input(
        "Charger limit (kW)", min_value=0.1, value=settings.charger.max_kw
    )
    quantile = fields[3].selectbox("Planning quantile", ["p50", "p90"])
    submitted = st.form_submit_button("Optimise charging", type="primary")
if submitted:
    try:
        arrival = pd.Timestamp(f"{arrival_date}T{arrival_time}").tz_localize(settings.timezone)
        departure = pd.Timestamp(f"{departure_date}T{departure_time}").tz_localize(
            settings.timezone
        )
        request = ScheduleRequest(
            plug_in=arrival.to_pydatetime(),
            departure=departure.to_pydatetime(),
            kwh_needed=energy,
            max_kw=power,
            quantile=quantile,
        )
        plan = schedule_payload(repo, request)
        totals = st.columns(3)
        totals[0].metric("Expected cost, including VAT", f"£{plan['expected_cost_gbp']:.2f}")
        totals[1].metric("Battery energy delivered", f"{plan['energy_delivered_kwh']:.2f} kWh")
        totals[2].metric("Grid energy purchased", f"{plan['grid_kwh']:.2f} kWh")
        schedule = pd.DataFrame(plan["slots"])
        bars = (
            alt.Chart(schedule)
            .mark_bar()
            .encode(x="target_slot:T", y=alt.Y("power_kw:Q", title="Charging power (kW)"))
        )
        price_line = (
            alt.Chart(schedule)
            .mark_line(strokeDash=[4, 3])
            .encode(
                x="target_slot:T",
                y=alt.Y("price_inc_vat_p_kwh:Q", title="VAT-inclusive price (p/kWh)"),
            )
        )
        st.altair_chart(
            (bars + price_line).resolve_scale(y="independent"), use_container_width=True
        )
        st.dataframe(schedule, hide_index=True, use_container_width=True)
        st.warning(
            "The LP may buy extra energy at negative prices. It has no battery-capacity "
            "or state-of-charge limit and must not control a real vehicle without those safeguards."
        )
    except (ValueError, InfeasibleScheduleError, FileNotFoundError) as error:
        st.error(str(error))

st.subheader("Rolling seven-day forecast health")
if monitoring:
    if monitoring["status"] != "ready":
        st.warning(
            "Current drift is unknown: there are not seven complete days of recent labelled "
            "forecasts. Historical replay performance below is not live monitoring evidence."
        )
    st.caption(f"Monitoring as of {monitoring['as_of']} · labels delayed by 24 hours")
history_path = settings.paths.reports / "monitoring_history.parquet"
if history_path.exists():
    history = pd.read_parquet(history_path)
    if len(history):
        st.line_chart(
            history.set_index("target_slot")[["rolling_mae"]],
            y_label="MAE (p/kWh)",
            x_label="Target slot (UTC)",
        )
        st.caption(
            f"Drift threshold: {monitoring['threshold_mae']:.2f} p/kWh (1.3 × backtest P50 MAE)."
        )
st.caption(
    "Single-region research project. Price publication times and archived weather availability "
    "are explicit assumptions; future market conditions may differ from the backtest."
)
