"""Rolling-origin (expanding / sliding window) backtest splitter."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Literal

import numpy as np


@dataclass
class Split:
    train_idx: np.ndarray
    test_idx: np.ndarray
    fold: int


def rolling_origin_splits(
    n_obs: int,
    initial: int,
    horizon: int,
    step: int,
    mode: Literal["expanding", "sliding"] = "expanding",
    window: int | None = None,
) -> Iterator[Split]:
    """Yield train/test index splits for rolling-origin evaluation.

    ``expanding``: training set grows from ``initial`` each fold.
    ``sliding``: training set is a fixed-length ``window`` ending at the cutoff.
    The test set is always the next ``horizon`` observations after the cutoff.
    """
    if window is None:
        window = initial
    fold = 0
    cutoff = initial
    while cutoff + horizon <= n_obs:
        if mode == "expanding":
            start = 0
        else:  # sliding
            start = max(0, cutoff - window)
        train_idx = np.arange(start, cutoff)
        test_idx = np.arange(cutoff, cutoff + horizon)
        yield Split(train_idx=train_idx, test_idx=test_idx, fold=fold)
        fold += 1
        cutoff += step
