"""FastAPI app for NYC taxi demand forecasting."""

from __future__ import annotations

import sys
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from predict import DemandRegistry, forecast_zone, model_info, top_zones


class ForecastPoint(BaseModel):
    pickup_hour: str
    predicted_trips: float


class ForecastResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    request_id: str
    zone: str
    horizon_hours: int
    model_version: str
    forecasts: list[ForecastPoint]
    latency_ms: float


app = FastAPI(
    title="NYC Taxi Lakehouse and Demand Forecasting API",
    description="Zone-level demand forecasts from official NYC TLC taxi trip data.",
    version="1.0.0",
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.middleware("http")
async def add_latency_header(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Response-Time-Ms"] = f"{(time.perf_counter() - start) * 1000:.2f}"
    return response


@app.get("/")
def root():
    return {"service": "NYC Taxi Demand Forecasting", "docs": "/docs"}


@app.get("/healthz")
def healthz():
    return {"status": "ok"}


@app.get("/readyz")
def readyz():
    try:
        _, meta = DemandRegistry.load()
        return {"status": "ready", "model_version": meta["sha256"][:12]}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@app.get("/v1/model/info")
def info():
    return model_info()


@app.get("/v1/zones/top")
def zones(limit: int = Query(10, ge=1, le=25)):
    return {"zones": top_zones(limit)}


@app.get("/v1/forecast", response_model=ForecastResponse)
def forecast(zone: str = "East Harlem North", horizon_hours: int = Query(24, ge=1, le=72)):
    start = time.perf_counter()
    try:
        result = forecast_zone(zone, horizon_hours)
    except Exception as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return ForecastResponse(
        request_id=str(uuid.uuid4()),
        latency_ms=round((time.perf_counter() - start) * 1000, 2),
        **result,
    )
