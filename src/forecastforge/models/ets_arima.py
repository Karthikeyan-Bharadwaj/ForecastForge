"""ETS / ExponentialSmoothing forecaster, guarded behind statsmodels.

If statsmodels is unavailable or the fit fails (a common cause of instability on
short or degenerate series), we transparently fall back to ``SeasonalNaive`` so a
backtest never crashes mid-run.
"""

from __future__ import annotations

import warnings

import numpy as np

from .base import Forecaster
from .seasonal_naive import SeasonalNaive

try:  # pragma: no cover - exercised indirectly
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    _HAS_STATSMODELS = True
except Exception:  # pragma: no cover
    _HAS_STATSMODELS = False


class ETSForecaster(Forecaster):
    name = "ets"

    def __init__(self, seasonality: int = 7, trend: str | None = "add") -> None:
        self.seasonality = max(1, int(seasonality))
        self.trend = trend
        self._model = None
        self._fallback: SeasonalNaive | None = None
        self._resid: np.ndarray | None = None

    def fit(self, y: np.ndarray, X: np.ndarray | None = None) -> "ETSForecaster":
        y = np.asarray(y, dtype=float)
        use_seasonal = self.seasonality > 1 and len(y) >= 2 * self.seasonality
        if not _HAS_STATSMODELS or len(y) < 2 * self.seasonality:
            self._fallback = SeasonalNaive(self.seasonality).fit(y)
            return self
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = ExponentialSmoothing(
                    y,
                    trend=self.trend,
                    seasonal="add" if use_seasonal else None,
                    seasonal_periods=self.seasonality if use_seasonal else None,
                    initialization_method="estimated",
                )
                self._model = model.fit()
            self._resid = y - self._model.fittedvalues
        except Exception:
            self._fallback = SeasonalNaive(self.seasonality).fit(y)
        return self

    def predict(
        self,
        horizon: int,
        X: np.ndarray | None = None,
        quantiles: list[float] | None = None,
    ) -> np.ndarray | tuple[np.ndarray, dict[float, np.ndarray]]:
        if self._fallback is not None:
            return self._fallback.predict(horizon, X, quantiles)
        assert self._model is not None
        point = np.asarray(self._model.forecast(horizon), dtype=float)
        if quantiles is None:
            return point
        resid = self._resid if self._resid is not None and len(self._resid) else np.array([0.0])
        qmap = {q: point + float(np.quantile(resid, q)) for q in quantiles}
        return point, qmap
