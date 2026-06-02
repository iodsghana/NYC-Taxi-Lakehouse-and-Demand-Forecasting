"""Lakehouse-style ETL from raw TLC trips to curated demand marts."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MART_DIR = ROOT / "data" / "marts"


def _load_weather() -> pd.DataFrame:
    path = RAW_DIR / "weather_hourly.csv"
    if not path.exists():
        return pd.DataFrame(columns=[
            "pickup_hour", "temperature_2m", "precipitation", "wind_speed_10m"
        ])
    weather = pd.read_csv(path, parse_dates=["pickup_hour"])
    return weather


def build_lakehouse(raw_dir: Path = RAW_DIR) -> dict:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    MART_DIR.mkdir(parents=True, exist_ok=True)

    trips = pd.read_parquet(raw_dir / "green_tripdata_2024-01.parquet")
    zones = pd.read_csv(raw_dir / "taxi_zone_lookup.csv")
    weather = _load_weather()

    trips["pickup_datetime"] = pd.to_datetime(trips["lpep_pickup_datetime"])
    trips["dropoff_datetime"] = pd.to_datetime(trips["lpep_dropoff_datetime"])
    trips["duration_min"] = (
        trips["dropoff_datetime"] - trips["pickup_datetime"]
    ).dt.total_seconds() / 60

    clean = trips[
        (trips["pickup_datetime"] >= "2024-01-01")
        & (trips["pickup_datetime"] < "2024-02-01")
        & (trips["duration_min"].between(1, 180))
        & (trips["trip_distance"].between(0.1, 100))
        & (trips["total_amount"].between(1, 500))
        & trips["PULocationID"].notna()
    ].copy()

    zone_cols = zones.rename(columns={
        "LocationID": "PULocationID",
        "Borough": "pickup_borough",
        "Zone": "pickup_zone",
        "service_zone": "pickup_service_zone",
    })
    clean = clean.merge(
        zone_cols[["PULocationID", "pickup_borough", "pickup_zone", "pickup_service_zone"]],
        on="PULocationID",
        how="left",
    )
    clean["pickup_hour"] = clean["pickup_datetime"].dt.floor("h")
    clean["pickup_date"] = clean["pickup_datetime"].dt.date

    hourly = clean.groupby(["pickup_hour", "PULocationID", "pickup_zone", "pickup_borough"], dropna=False).agg(
        trips=("PULocationID", "size"),
        total_revenue=("total_amount", "sum"),
        avg_fare=("total_amount", "mean"),
        avg_distance=("trip_distance", "mean"),
        avg_duration_min=("duration_min", "mean"),
        avg_passengers=("passenger_count", "mean"),
    ).reset_index()

    if not weather.empty:
        hourly = hourly.merge(weather, on="pickup_hour", how="left")
    for col in ["temperature_2m", "precipitation", "wind_speed_10m"]:
        if col not in hourly.columns:
            hourly[col] = np.nan
        hourly[col] = hourly[col].ffill().bfill().fillna(0)

    hourly["hour"] = hourly["pickup_hour"].dt.hour
    hourly["dayofweek"] = hourly["pickup_hour"].dt.dayofweek
    hourly["is_weekend"] = hourly["dayofweek"].isin([5, 6]).astype(int)
    hourly["is_rush_hour"] = hourly["hour"].isin([7, 8, 9, 16, 17, 18]).astype(int)
    hourly = hourly.sort_values(["PULocationID", "pickup_hour"])
    hourly["lag_24h_trips"] = hourly.groupby("PULocationID")["trips"].shift(24)
    hourly["rolling_24h_trips"] = (
        hourly.groupby("PULocationID")["trips"].shift(1).rolling(24, min_periods=1).mean()
    ).reset_index(level=0, drop=True)
    hourly["lag_24h_trips"] = hourly["lag_24h_trips"].fillna(hourly["trips"].median())
    hourly["rolling_24h_trips"] = hourly["rolling_24h_trips"].fillna(hourly["trips"].median())

    daily = clean.groupby(["pickup_date", "pickup_borough", "pickup_zone"], dropna=False).agg(
        trips=("PULocationID", "size"),
        revenue=("total_amount", "sum"),
        avg_fare=("total_amount", "mean"),
        avg_distance=("trip_distance", "mean"),
    ).reset_index()

    zone_summary = clean.groupby(["PULocationID", "pickup_zone", "pickup_borough"], dropna=False).agg(
        trips=("PULocationID", "size"),
        revenue=("total_amount", "sum"),
        avg_distance=("trip_distance", "mean"),
    ).reset_index().sort_values("trips", ascending=False)

    clean.to_parquet(PROCESSED_DIR / "fact_green_taxi_trips.parquet", index=False)
    hourly.to_csv(MART_DIR / "hourly_zone_demand.csv", index=False)
    daily.to_csv(MART_DIR / "daily_zone_kpis.csv", index=False)
    zone_summary.to_csv(MART_DIR / "zone_summary.csv", index=False)

    return {
        "raw_rows": int(len(trips)),
        "clean_rows": int(len(clean)),
        "hourly_rows": int(len(hourly)),
        "daily_rows": int(len(daily)),
        "top_zone": str(zone_summary.iloc[0]["pickup_zone"]),
    }


if __name__ == "__main__":
    print(build_lakehouse())
