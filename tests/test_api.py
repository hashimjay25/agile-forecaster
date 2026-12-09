import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from agile.api.main import create_app
from agile.forecast.predict import append_log
from agile.io import write_json


@pytest.fixture
def client(settings, monkeypatch):
    import requests

    def forbidden(*args, **kwargs):
        raise AssertionError("Serving must not call upstream HTTP")

    monkeypatch.setattr(requests.Session, "request", forbidden)
    write_json(settings.paths.models / "latest.json", {"run_id": "test-run"})
    write_json(settings.paths.models / "test-run" / "metadata.json", {"features": []})
    slots = pd.date_range("2026-01-01T00:00Z", periods=96, freq="30min")
    frame = pd.DataFrame(
        {
            "target_slot": slots,
            "issue_time": pd.Timestamp("2025-12-31T10:00Z"),
            "generated_at": pd.Timestamp("2025-12-31T10:00Z"),
            "run_id": "test-run",
            "origin": "fixture",
            "p10": 10.0,
            "p50": 20.0,
            "p90": 30.0,
        }
    )
    append_log(settings, frame)
    with TestClient(create_app(settings)) as test_client:
        yield test_client


def test_health_and_forecast(client):
    assert client.get("/health").json()["run_id"] == "test-run"
    response = client.get("/forecast?date=2026-01-01")
    assert response.status_code == 200
    forecast = response.json()
    assert len(forecast["slots"]) == 48
    assert forecast["slots"][0]["target_slot"].endswith("Z")
    assert forecast["slots"][0]["local_time"].endswith("+00:00")
    assert client.get("/forecast?date=bad").status_code == 422
    assert client.get("/forecast?date=2027-01-01").status_code == 404


def test_schedule(client):
    request = {
        "plug_in": "2026-01-01T18:00Z",
        "departure": "2026-01-02T07:00Z",
        "kwh_needed": 30,
        "max_kw": 7,
        "quantile": "p50",
    }
    response = client.post("/schedule", json=request)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["energy_delivered_kwh"] >= 30 - 1e-6
    assert body["expected_cost_gbp"] == pytest.approx(30 / 0.9 * 0.21)
    assert len(body["slots"]) == 26
    assert client.post("/schedule", json={**request, "kwh_needed": 1000}).status_code == 422
    assert client.post("/schedule", json={**request, "max_kw": -1}).status_code == 422
    assert client.post("/schedule", json={**request, "plug_in": "2026-01-01"}).status_code == 422
    assert (
        client.post("/schedule", json={**request, "departure": "2026-01-02T07:15Z"}).status_code
        == 422
    )
    assert (
        client.post("/schedule", json={**request, "departure": "2026-01-01T07:00Z"}).status_code
        == 422
    )
    assert (
        client.post(
            "/schedule",
            content=json.dumps({**request, "kwh_needed": "NaN"}),
            headers={"content-type": "application/json"},
        ).status_code
        == 422
    )


def test_missing_artifacts_is_not_healthy(settings):
    with TestClient(create_app(settings)) as client:
        assert client.get("/health").status_code == 503
