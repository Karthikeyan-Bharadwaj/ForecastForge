"""Lag / rolling / calendar feature engineering for the global model.

The same feature contract is used both to build the training matrix (one row per
in-sample timestamp that has all required lags) and to build a single feature row
during recursive forecasting. Keeping both in this module guarantees train and
inference features are identical.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class FeatureSpec:
    lags: list[int] = field(default_factory=lambda: [1, 7, 14, 28])
    rolling_windows: list[int] = field(default_factory=lambda: [7, 28])
    seasonality: int = 7

    @property
    def min_history(self) -> int:
        """Smallest history length at which a full feature row can be built."""
        return max([*self.lags, *self.rolling_windows], default=1)


def make_feature_row(history: np.ndarray, t_index: int, spec: FeatureSpec) -> np.ndarray:
    """Build the feature vector predicting the value at position ``t_index``.

    ``history`` holds observed (or previously forecast) values for indices
    ``0 .. t_index - 1``. Features use only information strictly before
    ``t_index`` (no leakage).
    """
    h = np.asarray(history, dtype=float)
    feats: list[float] = []
    for lag in spec.lags:
        feats.append(h[t_index - lag] if t_index - lag >= 0 else 0.0)
    for w in spec.rolling_windows:
        lo = max(0, t_index - w)
        window = h[lo:t_index]
        if len(window):
            feats.append(float(np.mean(window)))
            feats.append(float(np.std(window)))
        else:
            feats.extend([0.0, 0.0])
    # calendar features from the position index (synthetic data is daily)
    feats.append(float(t_index % 7))                       # day-of-week
    feats.append(float(np.sin(2 * np.pi * (t_index % 7) / 7)))
    feats.append(float(np.cos(2 * np.pi * (t_index % 7) / 7)))
    feats.append(float((t_index % spec.seasonality) == 0)) # season boundary flag
    return np.asarray(feats, dtype=float)


def build_training_frame(y: np.ndarray, spec: FeatureSpec) -> tuple[np.ndarray, np.ndarray]:
    """Return (X, target) for all timestamps with a complete feature row."""
    y = np.asarray(y, dtype=float)
    start = spec.min_history
    rows, targets = [], []
    for t in range(start, len(y)):
        rows.append(make_feature_row(y, t, spec))
        targets.append(y[t])
    if not rows:
        n_feats = len(make_feature_row(np.zeros(spec.min_history + 1), spec.min_history, spec))
        return np.empty((0, n_feats)), np.empty((0,))
    return np.vstack(rows), np.asarray(targets, dtype=float)


def spec_from_config(features_cfg) -> FeatureSpec:
    return FeatureSpec(
        lags=list(features_cfg.lags),
        rolling_windows=list(features_cfg.rolling_windows),
        seasonality=int(features_cfg.seasonality),
    )
