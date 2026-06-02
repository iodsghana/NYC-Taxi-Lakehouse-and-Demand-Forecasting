"""Prediction utilities for the NYC taxi demand model."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "taxi_demand_model.pkl"
META_PATH = ROOT / "models" / "model_metadata.json"
MART_DIR = ROOT / "data" / "marts"


class DemandRegistry:
    _artifact = None
    _metadata = None

    @classmethod
    def load(cls):
        if cls._artifact is None:
            cls._artifact = joblib.load(MODEL_PATH)
        if cls._metadata is None:
            cls._metadata = json.loads(META_PATH.read_text(encoding="utf-8"))
        return cls._artifact, cls._metadata

    @classmethod
    def reload(cls):
        cls._artifact = None
        cls._metadata = None
        return cls.load()


def forecast_zone(zone: str, horizon_hours: int = 24) -> dict:
    artifact, metadata = DemandRegistry.load()
    model = artifact["forecast_model"]
    hourly = pd.read_csv(MART_DIR / "hourly_zone_demand.csv", parse_dates=["pickup_hour"])
    zone_df = hourly[hourly["pickup_zone"].str.lower() == zone.lower()].sort_values("pickup_hour")
    if zone_df.empty:
        raise ValueError(f"Unknown or unmodeled zone: {zone}")

    latest = zone_df.iloc[-1].copy()
    future_rows = []
    last_hour = pd.Timestamp(latest["pickup_hour"])
    lag_value = float(zone_df["trips"].tail(24).mean())
    rolling_value = float(zone_df["trips"].tail(24).mean())

    for i in range(1, horizon_hours + 1):
        ts = last_hour + pd.Timedelta(hours=i)
        row = latest.copy()
        row["pickup_hour"] = ts
        row["hour"] = ts.hour
        row["dayofweek"] = ts.dayofweek
        row["is_weekend"] = int(ts.dayofweek in [5, 6])
        row["is_rush_hour"] = int(ts.hour in [7, 8, 9, 16, 17, 18])
        row["lag_24h_trips"] = lag_value
        row["rolling_24h_trips"] = rolling_value
        future_rows.append(row)

    future = pd.DataFrame(future_rows)
    preds = model.predict(future[artifact["feature_num"] + artifact["feature_cat"]]).clip(min=0)
    return {
        "zone": zone_df.iloc[-1]["pickup_zone"],
        "horizon_hours": horizon_hours,
        "model_version": metadata["sha256"][:12],
        "forecasts": [
            {
                "pickup_hour": str(ts),
                "predicted_trips": round(float(pred), 2),
            }
            for ts, pred in zip(future["pickup_hour"], preds)
        ],
    }


def top_zones(limit: int = 10) -> list[dict]:
    summary = pd.read_csv(MART_DIR / "zone_summary.csv")
    rows = summary.head(limit).copy()
    return [
        {
            "zone": r["pickup_zone"],
            "borough": r["pickup_borough"],
            "trips": int(r["trips"]),
            "revenue": round(float(r["revenue"]), 2),
            "avg_distance": round(float(r["avg_distance"]), 2),
        }
        for _, r in rows.iterrows()
    ]


def model_info() -> dict:
    _, metadata = DemandRegistry.load()
    return metadata
