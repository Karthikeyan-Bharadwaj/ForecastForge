"""Closed-form metric tests on toy series."""

import numpy as np

from forecastforge.backtest.metrics import (
    coverage,
    mase,
    pinball_loss,
    smape,
    wmape,
)


def test_wmape_closed_form():
    y = np.array([10.0, 20.0, 30.0])
    yhat = np.array([12.0, 18.0, 33.0])
    # sum|err| = 2+2+3 = 7; sum|y| = 60 -> 7/60
    assert abs(wmape(y, yhat) - 7 / 60) < 1e-9


def test_smape_perfect_is_zero():
    y = np.array([1.0, 2.0, 3.0])
    assert smape(y, y) < 1e-6


def test_smape_known_value():
    y = np.array([100.0])
    yhat = np.array([110.0])
    # 2*10 / (100+110) = 20/210
    assert abs(smape(y, yhat) - 20 / 210) < 1e-9


def test_mase_seasonal_scale():
    # train: seasonal-naive (m=1) abs diffs all = 1 -> scale 1
    y_train = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y_true = np.array([6.0, 7.0])
    y_pred = np.array([6.5, 6.5])
    # mean abs err = (0.5+0.5)/2 = 0.5; scale 1 -> 0.5
    assert abs(mase(y_true, y_pred, y_train, seasonality=1) - 0.5) < 1e-9


def test_pinball_median_equals_half_mae():
    y = np.array([0.0, 10.0])
    yhat = np.array([5.0, 5.0])
    # q=0.5: 0.5 * mean(|err|) = 0.5 * 5 = 2.5
    assert abs(pinball_loss(y, yhat, 0.5) - 2.5) < 1e-9


def test_pinball_asymmetry():
    y = np.array([10.0])
    yhat = np.array([5.0])  # under-forecast, diff=+5
    # q=0.9 penalizes under-forecast: 0.9*5 = 4.5
    assert abs(pinball_loss(y, yhat, 0.9) - 4.5) < 1e-9


def test_coverage_fraction():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    lo = np.array([0.0, 0.0, 5.0, 0.0])
    hi = np.array([2.0, 1.5, 6.0, 5.0])
    # inside: idx0 yes, idx1 no, idx2 no, idx3 yes -> 0.5
    assert abs(coverage(y, lo, hi) - 0.5) < 1e-9
