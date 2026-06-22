"""Forecast accuracy metrics: WMAPE, MASE, sMAPE, and pinball (quantile) loss."""

from __future__ import annotations

import numpy as np

_EPS = 1e-12


def wmape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Weighted MAPE: sum|y - yhat| / sum|y|."""
    y, yhat = np.asarray(y_true, float), np.asarray(y_pred, float)
    denom = np.sum(np.abs(y))
    return float(np.sum(np.abs(y - yhat)) / (denom + _EPS))


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Symmetric MAPE in [0, 2]: mean( 2|y-yhat| / (|y|+|yhat|) )."""
    y, yhat = np.asarray(y_true, float), np.asarray(y_pred, float)
    denom = np.abs(y) + np.abs(yhat)
    return float(np.mean(2 * np.abs(y - yhat) / (denom + _EPS)))


def mase(y_true: np.ndarray, y_pred: np.ndarray, y_train: np.ndarray, seasonality: int = 1) -> float:
    """Mean Absolute Scaled Error using the in-sample seasonal-naive scale."""
    y, yhat = np.asarray(y_true, float), np.asarray(y_pred, float)
    yt = np.asarray(y_train, float)
    if len(yt) <= seasonality:
        scale = np.mean(np.abs(np.diff(yt))) if len(yt) > 1 else _EPS
    else:
        scale = np.mean(np.abs(yt[seasonality:] - yt[:-seasonality]))
    return float(np.mean(np.abs(y - yhat)) / (scale + _EPS))


def pinball_loss(y_true: np.ndarray, y_pred_q: np.ndarray, q: float) -> float:
    """Pinball (quantile) loss at quantile level ``q``."""
    y, yhat = np.asarray(y_true, float), np.asarray(y_pred_q, float)
    diff = y - yhat
    return float(np.mean(np.maximum(q * diff, (q - 1) * diff)))


def coverage(y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    """Empirical coverage: fraction of observations within [lower, upper]."""
    y = np.asarray(y_true, float)
    return float(np.mean((y >= np.asarray(lower)) & (y <= np.asarray(upper))))
