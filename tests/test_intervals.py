"""Split-conformal interval correctness and empirical coverage."""

import numpy as np

from forecastforge.intervals.conformal import split_conformal


def test_half_width_quantile_known():
    # residuals 1..10; alpha=0.1 -> level = ceil(11*0.9)/10 = ceil(9.9)/10 = 10/10 = 1.0
    res = np.arange(1, 11, dtype=float)
    conf = split_conformal(res, alpha=0.1)
    assert abs(conf.half_width - 10.0) < 1e-9


def test_apply_symmetric():
    conf = split_conformal(np.array([2.0, -2.0, 1.0]), alpha=0.2)
    lo, hi = conf.apply(np.array([10.0, 20.0]))
    assert np.allclose(hi - lo, 2 * conf.half_width)


def test_empirical_coverage_near_nominal():
    rng = np.random.default_rng(0)
    alpha = 0.1
    covered = []
    for _ in range(400):
        cal = rng.normal(0, 1, size=200)        # calibration residuals
        conf = split_conformal(cal, alpha=alpha)
        test_resid = rng.normal(0, 1, size=50)   # fresh residuals around the point forecast
        lo, hi = -conf.half_width, conf.half_width
        covered.append(np.mean((test_resid >= lo) & (test_resid <= hi)))
    emp = float(np.mean(covered))
    assert emp >= 1 - alpha - 0.03  # finite-sample guarantee, small slack
