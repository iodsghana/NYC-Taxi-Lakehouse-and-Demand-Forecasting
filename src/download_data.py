"""Download official external data used by the project."""

from __future__ import annotations

import json
import ssl
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

GREEN_TAXI_URL = (
    "https://d37ci6vzurychx.cloudfront.net/trip-data/"
    "green_tripdata_2024-01.parquet"
)
ZONE_LOOKUP_URL = "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv"
WEATHER_API = "https://archive-api.open-meteo.com/v1/archive"


def download_file(url: str, path: Path) -> Path:
    if path.exists() and path.stat().st_size > 0:
        return path
    urllib.request.urlretrieve(url, path)
    return path


def download_weather() -> Path:
    params = {
        "latitude": 40.7128,
        "longitude": -74.0060,
        "start_date": "2024-01-01",
        "end_date": "2024-01-31",
        "hourly": "temperature_2m,precipitation,wind_speed_10m",
        "timezone": "America/New_York",
    }
    url = f"{WEATHER_API}?{urllib.parse.urlencode(params)}"
    try:
        with urllib.request.urlopen(url, timeout=30) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except Exception:
        context = ssl._create_unverified_context()
        with urllib.request.urlopen(url, timeout=30, context=context) as response:
            payload = json.loads(response.read().decode("utf-8"))
    hourly = payload["hourly"]
    df = pd.DataFrame({
        "pickup_hour": pd.to_datetime(hourly["time"]),
        "temperature_2m": hourly["temperature_2m"],
        "precipitation": hourly["precipitation"],
        "wind_speed_10m": hourly["wind_speed_10m"],
    })
    path = RAW_DIR / "weather_hourly.csv"
    df.to_csv(path, index=False)
    return path


def main() -> None:
    download_file(GREEN_TAXI_URL, RAW_DIR / "green_tripdata_2024-01.parquet")
    download_file(ZONE_LOOKUP_URL, RAW_DIR / "taxi_zone_lookup.csv")
    download_weather()
    print(f"Downloaded data to {RAW_DIR}")


if __name__ == "__main__":
    main()
