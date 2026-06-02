from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "api"))

from data_validation import validate_raw_data
from etl import build_lakehouse
from predict import forecast_zone, model_info, top_zones


def test_raw_data_validation_report():
    report = validate_raw_data()
    assert report["rows"] > 0
    assert report["valid_duration_rate"] > 0.95
    assert "NYC TLC" in report["source"]


def test_lakehouse_marts_exist():
    result = build_lakehouse()
    assert result["clean_rows"] > 0
    assert (ROOT / "data" / "marts" / "hourly_zone_demand.csv").exists()
    hourly = pd.read_csv(ROOT / "data" / "marts" / "hourly_zone_demand.csv")
    assert {"pickup_hour", "pickup_zone", "trips"}.issubset(hourly.columns)


def test_model_info_and_forecast():
    info = model_info()
    assert info["metrics"]["mae"] >= 0
    zones = top_zones(3)
    assert len(zones) == 3
    fc = forecast_zone(zones[0]["zone"], 6)
    assert len(fc["forecasts"]) == 6
    assert fc["forecasts"][0]["predicted_trips"] >= 0


def test_api_health_and_forecast():
    from fastapi.testclient import TestClient
    from app import app

    client = TestClient(app)
    assert client.get("/healthz").json()["status"] == "ok"
    zone = top_zones(1)[0]["zone"]
    response = client.get("/v1/forecast", params={"zone": zone, "horizon_hours": 4})
    assert response.status_code == 200
    assert response.json()["horizon_hours"] == 4
