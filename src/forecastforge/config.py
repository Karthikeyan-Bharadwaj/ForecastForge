"""Pydantic configuration models and YAML loader."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field


class DataConfig(BaseModel):
    csv_path: Path | None = None
    date_column: str = "date"
    series_column: str = "series_id"
    target_column: str = "target"
    format: Literal["long", "wide"] = "long"
    synthetic_series: int = Field(12, gt=0)
    synthetic_length: int = Field(730, gt=0)
    frequency: str = "D"


class FeaturesConfig(BaseModel):
    lags: list[int] = Field(default_factory=lambda: [1, 7, 14, 28])
    rolling_windows: list[int] = Field(default_factory=lambda: [7, 28])
    seasonality: int = 7


class BacktestConfig(BaseModel):
    mode: Literal["expanding", "sliding"] = "expanding"
    initial: int = Field(540, gt=0)
    horizon: int = Field(28, gt=0)
    step: int = Field(28, gt=0)
    window: int = Field(365, gt=0)
    quantiles: list[float] = Field(default_factory=lambda: [0.1, 0.5, 0.9])


class IntervalsConfig(BaseModel):
    alpha: float = Field(0.1, gt=0, lt=1)
    method: Literal["conformal", "quantile"] = "conformal"


class HierarchyConfig(BaseModel):
    enabled: bool = True
    method: Literal["bottom_up", "mint"] = "mint"


class ModelSpec(BaseModel):
    enabled: bool = True


class ModelsConfig(BaseModel):
    seasonal_naive: ModelSpec = Field(default_factory=ModelSpec)
    ets: ModelSpec = Field(default_factory=ModelSpec)
    lgbm: ModelSpec = Field(default_factory=ModelSpec)


class StoreConfig(BaseModel):
    db_path: Path = Path("artifacts/forecastforge.db")


class ApiConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8000


class AppConfig(BaseModel):
    seed: int = 42
    data: DataConfig = Field(default_factory=DataConfig)
    features: FeaturesConfig = Field(default_factory=FeaturesConfig)
    backtest: BacktestConfig = Field(default_factory=BacktestConfig)
    intervals: IntervalsConfig = Field(default_factory=IntervalsConfig)
    hierarchy: HierarchyConfig = Field(default_factory=HierarchyConfig)
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    store: StoreConfig = Field(default_factory=StoreConfig)
    api: ApiConfig = Field(default_factory=ApiConfig)


def load_config(path: str | Path) -> AppConfig:
    raw = yaml.safe_load(Path(path).read_text()) or {}
    return AppConfig.model_validate(raw)
