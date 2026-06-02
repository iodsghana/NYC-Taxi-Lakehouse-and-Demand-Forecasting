# Model Card: NYC Taxi Demand Forecasting

## Intended Use

Forecast hourly taxi pickup demand by NYC pickup zone and flag abnormal demand/revenue patterns for operations monitoring.

## Data

- Source: NYC Taxi and Limousine Commission Green Taxi Trip Records.
- Period: January 2024.
- Enrichment: Taxi zone lookup and Open-Meteo historical weather.

## Evaluation

| Metric | Value |
| --- | ---: |
| RMSE | 3.0479 |
| MAE | 2.0084 |
| MAPE | 55.2499% |
| Test rows | 1463 |

## Governance Notes

- Raw data comes from public official NYC TLC records.
- The model is for operational planning, not driver compensation or individual-level decisioning.
- Time split uses the final 7 days as a holdout set.
- Drift monitoring should compare future hourly demand distributions against this January 2024 baseline.
