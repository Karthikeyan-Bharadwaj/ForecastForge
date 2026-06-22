"""Unified forecaster interface.

Every model implements ``fit(y, X=None)`` and ``predict(horizon, X=None, quantiles=None)``.
``predict`` returns point forecasts; when ``quantiles`` is given it also returns a
dict mapping each quantile level to a forecast array of length ``horizon``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class Forecaster(ABC):
    """Abstract base for all forecasters."""

    name: str = "base"

    @abstractmethod
    def fit(self, y: np.ndarray, X: np.ndarray | None = None) -> "Forecaster":
        ...

    @abstractmethod
    def predict(
        self,
        horizon: int,
        X: np.ndarray | None = None,
        quantiles: list[float] | None = None,
    ) -> np.ndarray | tuple[np.ndarray, dict[float, np.ndarray]]:
        ...
