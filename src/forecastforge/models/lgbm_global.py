"""Global gradient-boosted forecaster over lag/rolling/calendar features.

A single model is trained across all series on tabular features (see
``features.py``). Forecasting is recursive: each predicted step is appended to
the history so later lags see the model's own forecasts. Quantile forecasts use
one LightGBM model per quantile with ``objective="quantile"``; if LightGBM is
unavailable we fall back to a scikit-learn ``GradientBoostingRegressor`` for the
point forecast and a conformal-style residual band for quantiles.
"""

from __future__ import annotations

import warnings

import numpy as np

from ..features import FeatureSpec, build_training_frame, make_feature_row
from .base import Forecaster

try:  # pragma: no cover
    import lightgbm as lgb

    _HAS_LGBM = True
except Exception:  # pragma: no cover
    _HAS_LGBM = False

try:  # pragma: no cover
    from sklearn.ensemble import GradientBoostingRegressor

    _HAS_SKLEARN = True
except Exception:  # pragma: no cover
    _HAS_SKLEARN = False


class GlobalLGBM(Forecaster):
    """Recursive global model. ``fit`` expects the *single* training series here;
    a cross-series variant is wired in the pipeline via ``fit_global``."""

    name = "lgbm"

    def __init__(self, spec: FeatureSpec) -> None:
        self.spec = spec
        self._point_model = None
        self._q_models: dict[float, object] = {}
        self._resid: np.ndarray | None = None
        self._y: np.ndarray | None = None
        self._fallback_offsets: dict[float, float] = {}

    # -- training -----------------------------------------------------------
    def fit(self, y: np.ndarray, X: np.ndarray | None = None) -> "GlobalLGBM":
        self._y = np.asarray(y, dtype=float)
        feats, target = build_training_frame(self._y, self.spec)
        if len(target) == 0:
            return self
        self._point_model = self._train_one(feats, target, objective=None)
        preds = self._raw_predict(self._point_model, feats)
        self._resid = target - preds
        return self

    def fit_quantiles(self, quantiles: list[float]) -> "GlobalLGBM":
        assert self._y is not None
        feats, target = build_training_frame(self._y, self.spec)
        if len(target) == 0:
            return self
        for q in quantiles:
            if _HAS_LGBM:
                self._q_models[q] = self._train_one(feats, target, objective=q)
            else:
                self._fallback_offsets[q] = float(np.quantile(self._resid, q)) if (
                    self._resid is not None and len(self._resid)
                ) else 0.0
        return self

    def _train_one(self, feats: np.ndarray, target: np.ndarray, objective: float | None):
        if _HAS_LGBM:
            params = dict(
                objective="quantile" if objective is not None else "regression",
                alpha=objective if objective is not None else 0.5,
                n_estimators=200,
                learning_rate=0.05,
                num_leaves=31,
                min_child_samples=10,
                verbosity=-1,
            )
            model = lgb.LGBMRegressor(**params)
            model.fit(feats, target)
            return model
        if _HAS_SKLEARN:
            if objective is not None:
                model = GradientBoostingRegressor(
                    loss="quantile", alpha=objective, n_estimators=200, learning_rate=0.05
                )
            else:
                model = GradientBoostingRegressor(n_estimators=200, learning_rate=0.05)
            model.fit(feats, target)
            return model
        # last-resort: mean predictor
        return float(np.mean(target))

    @staticmethod
    def _raw_predict(model, feats: np.ndarray) -> np.ndarray:
        if isinstance(model, float):
            return np.full(len(feats), model)
        with warnings.catch_warnings():
            # numpy inputs trigger a benign "no valid feature names" warning
            warnings.simplefilter("ignore")
            return np.asarray(model.predict(feats), dtype=float)

    # -- forecasting --------------------------------------------------------
    def _recursive(self, model, horizon: int) -> np.ndarray:
        assert self._y is not None
        history = list(self._y)
        out = []
        for h in range(horizon):
            row = make_feature_row(np.asarray(history, dtype=float), len(history), self.spec)
            pred = float(self._raw_predict(model, row.reshape(1, -1))[0])
            out.append(pred)
            history.append(pred)
        return np.asarray(out, dtype=float)

    def predict(
        self,
        horizon: int,
        X: np.ndarray | None = None,
        quantiles: list[float] | None = None,
    ) -> np.ndarray | tuple[np.ndarray, dict[float, np.ndarray]]:
        if self._point_model is None:
            point = np.full(horizon, float(np.mean(self._y)) if self._y is not None else 0.0)
        else:
            point = self._recursive(self._point_model, horizon)
        if quantiles is None:
            return point
        qmap: dict[float, np.ndarray] = {}
        for q in quantiles:
            if q in self._q_models:
                qmap[q] = self._recursive(self._q_models[q], horizon)
            else:
                qmap[q] = point + self._fallback_offsets.get(q, 0.0)
        return point, qmap


def lgbm_available() -> bool:
    return _HAS_LGBM
