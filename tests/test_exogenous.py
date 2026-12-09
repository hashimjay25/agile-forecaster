import pandas as pd
import pytest

from agile.ingest import carbon, weather
from agile.ingest.store import RawStore


class WeatherClient:
    def get(self, url, params):
        run = pd.Timestamp(params["run"], tz="UTC")
        times = pd.date_range(run, periods=72, freq="h")
        return {
            "hourly": {
                "time": times.strftime("%Y-%m-%dT%H:%M").tolist(),
                "temperature_2m": [10.0] * 72,
                "wind_speed_100m": [20.0] * 72,
                "shortwave_radiation": [0.0] * 72,
            }
        }


class CarbonClient:
    def get(self, url):
        times = pd.date_range("2026-03-29T00:00Z", periods=48, freq="30min")
        return {
            "data": [
                {
                    "from": t.isoformat(),
                    "to": (t + pd.Timedelta("30min")).isoformat(),
                    "intensity": {"forecast": 120, "actual": 121},
                }
                for t in times
            ]
        }


@pytest.mark.parametrize(
    "source,client,expected", [(weather, WeatherClient(), 144), (carbon, CarbonClient(), 48)]
)
def test_exogenous_idempotent(settings, source, client, expected):
    start, end = pd.Timestamp("2026-03-29T00:00Z"), pd.Timestamp("2026-03-30T00:00Z")
    source.ingest(settings, start, end, client)
    source.ingest(settings, start, end, client)
    name = source.__name__.rsplit(".", 1)[-1]
    saved = RawStore(settings).read(name)
    assert len(saved) == expected
    assert str(saved.valid_from.dt.tz) == "UTC"
    if name == "weather":
        assert (saved.available_at == saved.issued_at + pd.Timedelta(hours=8)).all()
    else:
        assert (saved.available_at > end).all()


def test_partial_weather_fails_before_write(settings):
    class Broken(WeatherClient):
        def get(self, url, params):
            response = super().get(url, params)
            response["hourly"]["temperature_2m"][0] = None
            return response

    with pytest.raises(ValueError, match="missing"):
        weather.ingest(
            settings, pd.Timestamp("2026-01-01T00:00Z"), pd.Timestamp("2026-01-02T00:00Z"), Broken()
        )
    assert RawStore(settings).read("weather").empty
