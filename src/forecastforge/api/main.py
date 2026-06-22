"""FastAPI app exposing /forecast, /backtest, /series, /leaderboard.

The app lazily caches the loaded data and a fitted-on-demand champion per series
so repeated calls are cheap. CORS is open so the Vite dashboard (localhost:5173)
can call it during development.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from ..config import AppConfig, load_config
from ..data.ingest import load_data, to_series_dict
from ..paths import DEFAULT_CONFIG
from ..selection import backtest_series, final_forecast

app = FastAPI(title="ForecastForge", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@lru_cache(maxsize=1)
def get_config() -> AppConfig:
    try:
        return load_config(DEFAULT_CONFIG)
    except FileNotFoundError:
        return AppConfig()


@lru_cache(maxsize=1)
def get_series() -> dict:
    cfg = get_config()
    long, bottom_to_region = load_data(cfg)
    return {"series": to_series_dict(long), "regions": bottom_to_region}


class ForecastPoint(BaseModel):
    h: int
    yhat: float
    lower: float
    upper: float


class ForecastResponse(BaseModel):
    series_id: str
    champion: str
    horizon: int
    history_dates: list[str]
    history_values: list[float]
    points: list[ForecastPoint]


class BacktestResponse(BaseModel):
    series_id: str
    scores: dict[str, dict[str, float]]
    champion: str


@app.get("/series")
def list_series() -> dict:
    data = get_series()
    return {
        "series": list(data["series"].keys()),
        "regions": data["regions"],
    }


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


def _get_y(series_id: str) -> tuple[np.ndarray, list[str]]:
    data = get_series()
    if series_id not in data["series"]:
        raise HTTPException(status_code=404, detail=f"unknown series {series_id}")
    s = data["series"][series_id]
    return s.to_numpy(dtype=float), [d.strftime("%Y-%m-%d") for d in s.index]


@app.get("/backtest/{series_id}", response_model=BacktestResponse)
def backtest(series_id: str) -> BacktestResponse:
    cfg = get_config()
    y, _ = _get_y(series_id)
    scores = backtest_series(y, cfg)
    champion = min(scores, key=lambda k: scores[k].get("wmape", float("inf")))
    return BacktestResponse(series_id=series_id, scores=scores, champion=champion)


@app.get("/forecast/{series_id}", response_model=ForecastResponse)
def forecast(series_id: str, tail: int = 120) -> ForecastResponse:
    cfg = get_config()
    y, dates = _get_y(series_id)
    scores = backtest_series(y, cfg)
    champion = min(scores, key=lambda k: scores[k].get("wmape", float("inf")))
    point, lower, upper = final_forecast(y, champion, cfg)
    pts = [
        ForecastPoint(h=h, yhat=float(point[h]), lower=float(lower[h]), upper=float(upper[h]))
        for h in range(len(point))
    ]
    tail = max(1, min(tail, len(y)))
    return ForecastResponse(
        series_id=series_id,
        champion=champion,
        horizon=len(point),
        history_dates=dates[-tail:],
        history_values=[float(v) for v in y[-tail:]],
        points=pts,
    )
