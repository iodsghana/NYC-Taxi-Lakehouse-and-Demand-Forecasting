"""Data quality checks for the NYC taxi lakehouse pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
MONITORING_DIR = ROOT / "monitoring"

REQUIRED_TRIP_COLUMNS = {
    "lpep_pickup_datetime",
    "lpep_dropoff_datetime",
    "PULocationID",
    "DOLocationID",
    "trip_distance",
    "total_amount",
}


def validate_raw_data(raw_dir: Path = RAW_DIR, output_dir: Path = MONITORING_DIR) -> dict:
    trip_path = raw_dir / "green_tripdata_2024-01.parquet"
    zone_path = raw_dir / "taxi_zone_lookup.csv"
    if not trip_path.exists():
        raise FileNotFoundError(f"Missing {trip_path}. Run src/download_data.py.")
    if not zone_path.exists():
        raise FileNotFoundError(f"Missing {zone_path}. Run src/download_data.py.")

    trips = pd.read_parquet(trip_path)
    zones = pd.read_csv(zone_path)
    missing = sorted(REQUIRED_TRIP_COLUMNS - set(trips.columns))
    if missing:
        raise ValueError(f"Trip data missing required columns: {missing}")

    pickup = pd.to_datetime(trips["lpep_pickup_datetime"])
    dropoff = pd.to_datetime(trips["lpep_dropoff_datetime"])
    valid_duration = ((dropoff - pickup).dt.total_seconds() > 0).mean()
    valid_distance = (trips["trip_distance"] > 0).mean()
    valid_amount = (trips["total_amount"] > 0).mean()

    report = {
        "source": "NYC TLC Green Taxi Trip Records, January 2024",
        "rows": int(len(trips)),
        "columns": int(trips.shape[1]),
        "pickup_start": str(pickup.min()),
        "pickup_end": str(pickup.max()),
        "zone_rows": int(len(zones)),
        "valid_duration_rate": round(float(valid_duration), 4),
        "valid_distance_rate": round(float(valid_distance), 4),
        "valid_amount_rate": round(float(valid_amount), 4),
        "null_rate_max": round(float(trips.isna().mean().max()), 4),
        "checks": [
            "Required trip columns present.",
            "Pickup/dropoff timestamps parsed.",
            "Positive distance and fare checks computed.",
            "Taxi zone lookup available for location enrichment.",
        ],
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "data_quality_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    print(json.dumps(validate_raw_data(), indent=2))
