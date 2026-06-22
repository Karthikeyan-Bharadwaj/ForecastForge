"""Split-conformal prediction intervals with finite-sample coverage.

Given absolute residuals on a calibration set, the conformal half-width is the
``ceil((n+1)(1-alpha))/n`` empirical quantile of ``|residual|``. The resulting
symmetric interval ``yhat +/- q`` has marginal coverage at least ``1 - alpha``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class ConformalInterval:
    half_width: float
    alpha: float

    def apply(self, point_forecast: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p = np.asarray(point_forecast, dtype=float)
        return p - self.half_width, p + self.half_width


def split_conformal(cal_residuals: np.ndarray, alpha: float = 0.1) -> ConformalInterval:
    res = np.abs(np.asarray(cal_residuals, dtype=float))
    n = len(res)
    if n == 0:
        return ConformalInterval(half_width=0.0, alpha=alpha)
    level = min(1.0, math.ceil((n + 1) * (1 - alpha)) / n)
    q = float(np.quantile(res, level, method="higher"))
    return ConformalInterval(half_width=q, alpha=alpha)
