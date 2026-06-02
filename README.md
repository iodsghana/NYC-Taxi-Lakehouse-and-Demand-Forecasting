# NYC Taxi Lakehouse and Demand Forecasting

End-to-end data engineering and machine learning project using official NYC Taxi and Limousine Commission trip records.

This project is designed to show production data skills: external data ingestion, lakehouse-style ETL, data quality checks, analytics marts, demand forecasting, anomaly detection, model governance, API serving, Docker, and CI.

## Real External Data

- NYC TLC Green Taxi Trip Records, January 2024.
- NYC TLC Taxi Zone Lookup Table.
- Open-Meteo historical weather API for New York City hourly weather enrichment.

Raw parquet files are not committed to git. They are downloaded reproducibly with:

```bash
python src/download_data.py
```

## Architecture

```text
Official NYC TLC parquet + zone lookup
  -> raw data validation
  -> cleaned trip fact table
  -> hourly zone demand mart
  -> daily zone KPI mart
  -> demand forecasting model
  -> anomaly detection model
  -> model card + dashboard
  -> FastAPI endpoints
```

## Results

The checked-in artifacts were generated from real NYC TLC January 2024 green taxi data.

| Metric | Value |
| --- | ---: |
| Raw TLC trips | 56,551 |
| Cleaned trips | 52,595 |
| Hourly zone-demand rows | 14,733 |
| Zones modeled | 12 |
| Forecast MAE | 2.0084 trips/hour |
| Forecast RMSE | 3.0479 trips/hour |
| Anomaly rate | 3.01% |

See:

- `models/model_metadata.json`
- `monitoring/data_quality_report.json`
- `monitoring/model_card.md`
- `monitoring/taxi_demand_dashboard.png`

## Quick Start

```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt

python src/download_data.py
python src/data_validation.py
python src/etl.py
python src/train.py
pytest tests/ -q
uvicorn api.app:app --reload
```

Open:

```text
http://127.0.0.1:8000/docs
```

## API Endpoints

- `GET /healthz` - liveness check.
- `GET /readyz` - model readiness check.
- `GET /v1/model/info` - model metadata and metrics.
- `GET /v1/zones/top?limit=10` - top pickup zones by trips.
- `GET /v1/forecast?zone=East Harlem North&horizon_hours=24` - hourly demand forecast.

## Why This Is Portfolio-Grade

- Uses real official external data, not synthetic data.
- Demonstrates data engineering and ML together.
- Reads parquet directly, matching modern lakehouse workflows.
- Produces curated marts that analytics teams can query.
- Uses a time-based holdout for demand forecasting.
- Includes model governance and data quality reports.
- Ships with API, tests, Docker, and CI.

## Author

Isaac Asiedu  
GitHub: [iodsghana](https://github.com/iodsghana)
