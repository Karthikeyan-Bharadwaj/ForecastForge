"""Seasonal-naive baseline: forecast = value one season ago.

For horizon ``h`` the forecast repeats the last full season of observations.
Quantile forecasts add the empirical quantiles of in-sample seasonal residuals
to the point forecast, giving a cheap-but-honest uncertainty band.
"""

from __future__ import annotations

import numpy as np

from .base import Forecaster


class SeasonalNaive(Forecaster):
    name = "seasonal_naive"

    def __init__(self, seasonality: int = 7) -> None:
        self.seasonality = max(1, int(seasonality))
        self._y: np.ndarray | None = None
        self._resid: np.ndarray | None = None

    def fit(self, y: np.ndarray, X: np.ndarray | None = None) -> "SeasonalNaive":
        self._y = np.asarray(y, dtype=float)
        m = self.seasonality
        if len(self._y) > m:
            self._resid = self._y[m:] - self._y[:-m]
        else:
            self._resid = np.diff(self._y) if len(self._y) > 1 else np.array([0.0])
        return self

    def _point(self, horizon: int) -> np.ndarray:
        assert self._y is not None, "fit must be called first"
        m = self.seasonality
        last_season = self._y[-m:]
        reps = int(np.ceil(horizon / m))
        return np.tile(last_season, reps)[:horizon]

    def predict(
        self,
        horizon: int,
        X: np.ndarray | None = None,
        quantiles: list[float] | None = None,
    ) -> np.ndarray | tuple[np.ndarray, dict[float, np.ndarray]]:
        point = self._point(horizon)
        if quantiles is None:
            return point
        resid = self._resid if self._resid is not None and len(self._resid) else np.array([0.0])
        qmap: dict[float, np.ndarray] = {}
        for q in quantiles:
            offset = float(np.quantile(resid, q))
            qmap[q] = point + offset
        return point, qmap
