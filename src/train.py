"""Train zone-level taxi demand forecast and anomaly models."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer

ROOT = Path(__file__).resolve().parents[1]
MART_DIR = ROOT / "data" / "marts"
MODEL_DIR = ROOT / "models"
MONITORING_DIR = ROOT / "monitoring"

FEATURES_NUM = [
    "hour",
    "dayofweek",
    "is_weekend",
    "is_rush_hour",
    "temperature_2m",
    "precipitation",
    "wind_speed_10m",
    "lag_24h_trips",
    "rolling_24h_trips",
]
FEATURES_CAT = ["pickup_zone", "pickup_borough"]
TARGET = "trips"


def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    mask = y_true > 0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def build_model() -> Pipeline:
    pre = ColumnTransformer([
        ("num", "passthrough", FEATURES_NUM),
        ("cat", OneHotEncoder(handle_unknown="ignore"), FEATURES_CAT),
    ])
    model = RandomForestRegressor(
        n_estimators=250,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )
    return Pipeline([("features", pre), ("model", model)])


def train() -> dict:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    MONITORING_DIR.mkdir(parents=True, exist_ok=True)
    hourly = pd.read_csv(MART_DIR / "hourly_zone_demand.csv", parse_dates=["pickup_hour"])

    top_zones = (
        hourly.groupby("pickup_zone")["trips"].sum()
        .sort_values(ascending=False)
        .head(12)
        .index
    )
    df = hourly[hourly["pickup_zone"].isin(top_zones)].copy()
    split_time = df["pickup_hour"].max() - pd.Timedelta(days=7)
    train_df = df[df["pickup_hour"] <= split_time].copy()
    test_df = df[df["pickup_hour"] > split_time].copy()

    model = build_model()
    model.fit(train_df[FEATURES_NUM + FEATURES_CAT], train_df[TARGET])
    preds = model.predict(test_df[FEATURES_NUM + FEATURES_CAT]).clip(min=0)

    rmse = float(np.sqrt(mean_squared_error(test_df[TARGET], preds)))
    mae = float(mean_absolute_error(test_df[TARGET], preds))
    model_mape = mape(test_df[TARGET].values, preds)

    anomaly_features = df[["trips", "total_revenue", "avg_fare", "avg_distance", "hour", "dayofweek"]].fillna(0)
    anomaly_model = IsolationForest(contamination=0.03, random_state=42)
    anomaly_model.fit(anomaly_features)
    anomaly_scores = anomaly_model.decision_function(anomaly_features)
    df["anomaly_score"] = anomaly_scores
    df["is_anomaly"] = anomaly_model.predict(anomaly_features) == -1

    artifact = {
        "forecast_model": model,
        "anomaly_model": anomaly_model,
        "feature_num": FEATURES_NUM,
        "feature_cat": FEATURES_CAT,
        "top_zones": list(top_zones),
        "trained_at": datetime.utcnow().isoformat(),
        "split_time": str(split_time),
    }
    model_path = MODEL_DIR / "taxi_demand_model.pkl"
    joblib.dump(artifact, model_path)
    sha = hashlib.sha256(model_path.read_bytes()).hexdigest()

    metadata = {
        "trained_at": artifact["trained_at"],
        "sha256": sha,
        "source_data": "NYC TLC Green Taxi Trip Records, January 2024",
        "training_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "zones_modeled": int(len(top_zones)),
        "metrics": {
            "rmse": round(rmse, 4),
            "mae": round(mae, 4),
            "mape": round(model_mape, 4),
        },
        "top_zones": list(top_zones),
        "anomaly_rate": round(float(df["is_anomaly"].mean()), 4),
    }
    (MODEL_DIR / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    report = f"""# Model Card: NYC Taxi Demand Forecasting

## Intended Use

Forecast hourly taxi pickup demand by NYC pickup zone and flag abnormal demand/revenue patterns for operations monitoring.

## Data

- Source: NYC Taxi and Limousine Commission Green Taxi Trip Records.
- Period: January 2024.
- Enrichment: Taxi zone lookup and Open-Meteo historical weather.

## Evaluation

| Metric | Value |
| --- | ---: |
| RMSE | {metadata['metrics']['rmse']} |
| MAE | {metadata['metrics']['mae']} |
| MAPE | {metadata['metrics']['mape']}% |
| Test rows | {metadata['test_rows']} |

## Governance Notes

- Raw data comes from public official NYC TLC records.
- The model is for operational planning, not driver compensation or individual-level decisioning.
- Time split uses the final 7 days as a holdout set.
- Drift monitoring should compare future hourly demand distributions against this January 2024 baseline.
"""
    (MONITORING_DIR / "model_card.md").write_text(report, encoding="utf-8")

    plot_dashboard(test_df, preds, df)
    return metadata


def plot_dashboard(test_df: pd.DataFrame, preds: np.ndarray, scored: pd.DataFrame) -> None:
    sample_zone = test_df.groupby("pickup_zone")["trips"].sum().idxmax()
    zone_test = test_df[test_df["pickup_zone"] == sample_zone].copy()
    zone_preds = preds[test_df["pickup_zone"].values == sample_zone]

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    axes[0, 0].plot(zone_test["pickup_hour"], zone_test["trips"], label="actual")
    axes[0, 0].plot(zone_test["pickup_hour"], zone_preds, label="forecast")
    axes[0, 0].set_title(f"Hourly Demand Forecast: {sample_zone}")
    axes[0, 0].tick_params(axis="x", rotation=30)
    axes[0, 0].legend()

    scored.groupby("pickup_zone")["trips"].sum().sort_values(ascending=False).head(10).plot(
        kind="bar", ax=axes[0, 1], color="#2563eb"
    )
    axes[0, 1].set_title("Top Pickup Zones")
    axes[0, 1].set_ylabel("Trips")

    scored.groupby("hour")["trips"].sum().plot(ax=axes[1, 0], color="#16a34a")
    axes[1, 0].set_title("Demand by Hour of Day")
    axes[1, 0].set_ylabel("Trips")

    anomaly_counts = scored.groupby("pickup_zone")["is_anomaly"].sum().sort_values(ascending=False).head(10)
    anomaly_counts.plot(kind="bar", ax=axes[1, 1], color="#dc2626")
    axes[1, 1].set_title("Anomaly Counts by Zone")
    axes[1, 1].set_ylabel("Flagged Hours")

    fig.tight_layout()
    fig.savefig(MONITORING_DIR / "taxi_demand_dashboard.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    print(json.dumps(train(), indent=2))
