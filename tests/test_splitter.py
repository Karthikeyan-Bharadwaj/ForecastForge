"""Exact boundary tests for the rolling-origin splitter."""

import numpy as np

from forecastforge.backtest.splitter import rolling_origin_splits


def test_expanding_exact_boundaries():
    splits = list(rolling_origin_splits(n_obs=20, initial=10, horizon=3, step=3, mode="expanding"))
    # cutoffs 10,13,16 give test ends 13,16,19 (all <=20); next cutoff 19 -> 22>20 stops
    assert [s.fold for s in splits] == [0, 1, 2]
    assert np.array_equal(splits[0].train_idx, np.arange(0, 10))
    assert np.array_equal(splits[0].test_idx, np.arange(10, 13))
    assert np.array_equal(splits[1].train_idx, np.arange(0, 13))
    assert np.array_equal(splits[1].test_idx, np.arange(13, 16))
    assert np.array_equal(splits[2].train_idx, np.arange(0, 16))
    assert np.array_equal(splits[2].test_idx, np.arange(16, 19))


def test_no_future_leakage():
    for s in rolling_origin_splits(20, 10, 3, 3, mode="expanding"):
        assert s.train_idx.max() < s.test_idx.min()


def test_sliding_window_fixed_length():
    splits = list(
        rolling_origin_splits(n_obs=30, initial=10, horizon=2, step=2, mode="sliding", window=6)
    )
    for s in splits:
        assert len(s.train_idx) == 6
        # window ends exactly at the cutoff
        assert s.train_idx.max() + 1 == s.test_idx.min()


def test_sliding_first_fold_clipped():
    # window larger than initial -> first window starts at 0
    splits = list(
        rolling_origin_splits(n_obs=20, initial=5, horizon=2, step=2, mode="sliding", window=10)
    )
    assert splits[0].train_idx[0] == 0
    assert splits[0].train_idx[-1] == 4
