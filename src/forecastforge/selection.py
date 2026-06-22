"""Backtest-driven model selection and final forecasting per series.

For each series we run a rolling-origin backtest over all enabled models,
average per-fold WMAPE (plus other metrics) and pick the lowest-WMAPE model.
The champion is then refit on the full history to produce the operational
forecast with conformal prediction intervals.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .backtest.metrics import coverage, mase, pinball_loss, smape, wmape
from .backtest.splitter import rolling_origin_splits
from .config import AppConfig
from .features import spec_from_config
from .intervals.conformal import split_conformal
from .logging_setup import get_logger
from .models import ETSForecaster, GlobalLGBM, SeasonalNaive

log = get_logger(__name__)


@dataclass
class SeriesResult:
    series_id: str
    scores: dict[str, dict[str, float]] = field(default_factory=dict)
    champion: str = ""
    forecast: np.ndarray = field(default_factory=lambda: np.array([]))
    lower: np.ndarray | None = None
    upper: np.ndarray | None = None


def _make_model(name: str, cfg: AppConfig):
    seasonality = cfg.features.seasonality
    if name == "seasonal_naive":
        return SeasonalNaive(seasonality)
    if name == "ets":
        return ETSForecaster(seasonality)
    if name == "lgbm":
        return GlobalLGBM(spec_from_config(cfg.features))
    raise ValueError(f"unknown model {name}")


def enabled_models(cfg: AppConfig) -> list[str]:
    names = []
    if cfg.models.seasonal_naive.enabled:
        names.append("seasonal_naive")
    if cfg.models.ets.enabled:
        names.append("ets")
    if cfg.models.lgbm.enabled:
        names.append("lgbm")
    return names


def backtest_series(y: np.ndarray, cfg: AppConfig) -> dict[str, dict[str, float]]:
    """Average backtest metrics per model over rolling-origin folds."""
    bt = cfg.backtest
    quantiles = bt.quantiles
    seasonality = cfg.features.seasonality
    results: dict[str, list[dict[str, float]]] = {m: [] for m in enabled_models(cfg)}

    splits = list(
        rolling_origin_splits(
            n_obs=len(y), initial=bt.initial, horizon=bt.horizon,
            step=bt.step, mode=bt.mode, window=bt.window,
        )
    )
    if not splits:  # series too short: single holdout
        cut = max(seasonality + 1, len(y) - bt.horizon)
        from .backtest.splitter import Split

        splits = [Split(np.arange(cut), np.arange(cut, len(y)), 0)]

    for name in results:
        for sp in splits:
            y_train = y[sp.train_idx]
            y_test = y[sp.test_idx]
            model = _make_model(name, cfg)
            model.fit(y_train)
            if name == "lgbm":
                model.fit_quantiles(quantiles)
            out = model.predict(len(y_test), quantiles=quantiles)
            if isinstance(out, tuple):
                point, qmap = out
            else:
                point, qmap = out, {}
            lo = qmap.get(min(quantiles)) if qmap else None
            hi = qmap.get(max(quantiles)) if qmap else None
            fold_metric = {
                "wmape": wmape(y_test, point),
                "smape": smape(y_test, point),
                "mase": mase(y_test, point, y_train, seasonality),
            }
            if qmap:
                med = qmap.get(0.5, point)
                fold_metric["pinball"] = float(
                    np.mean([pinball_loss(y_test, qmap[q], q) for q in quantiles])
                )
                if lo is not None and hi is not None:
                    fold_metric["coverage"] = coverage(y_test, lo, hi)
            results[name].append(fold_metric)

    averaged: dict[str, dict[str, float]] = {}
    for name, folds in results.items():
        keys = set().union(*[f.keys() for f in folds]) if folds else set()
        averaged[name] = {k: float(np.mean([f[k] for f in folds if k in f])) for k in keys}
    return averaged


def final_forecast(y: np.ndarray, champion: str, cfg: AppConfig):
    """Refit champion on full history; return (point, lower, upper) with conformal band."""
    bt = cfg.backtest
    quantiles = bt.quantiles
    # conformal calibration on the last holdout fold
    cut = max(cfg.features.seasonality + 1, len(y) - bt.horizon)
    cal_model = _make_model(champion, cfg)
    cal_model.fit(y[:cut])
    if champion == "lgbm":
        cal_model.fit_quantiles(quantiles)
    cal_out = cal_model.predict(len(y) - cut, quantiles=None)
    cal_point = cal_out[0] if isinstance(cal_out, tuple) else cal_out
    cal_resid = y[cut:] - cal_point
    conf = split_conformal(cal_resid, alpha=cfg.intervals.alpha)

    model = _make_model(champion, cfg)
    model.fit(y)
    if champion == "lgbm":
        model.fit_quantiles(quantiles)
    out = model.predict(bt.horizon, quantiles=None)
    point = out[0] if isinstance(out, tuple) else out
    lower, upper = conf.apply(point)
    return point, lower, upper
