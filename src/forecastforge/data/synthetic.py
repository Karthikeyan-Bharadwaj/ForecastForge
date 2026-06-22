"""M5/retail-style synthetic demand generator (zero network).

Each series = base level + linear trend + weekly & yearly seasonality + holiday
bumps + promo spikes + noise, clipped at zero. Series are assigned to stores and
stores to regions so the hierarchy (total -> region -> store) is well defined.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class SyntheticSpec:
    n_series: int = 12
    length: int = 730
    n_regions: int = 3
    seed: int = 42


def make_synthetic(spec: SyntheticSpec) -> tuple[pd.DataFrame, dict[str, str]]:
    """Return a long dataframe (date, series_id, target) and a store->region map."""
    rng = np.random.default_rng(spec.seed)
    dates = pd.date_range("2022-01-01", periods=spec.length, freq="D")
    t = np.arange(spec.length)

    rows = []
    bottom_to_region: dict[str, str] = {}
    for s in range(spec.n_series):
        series_id = f"store_{s:02d}"
        region = f"R{s % spec.n_regions}"
        bottom_to_region[series_id] = region

        base = rng.uniform(40, 120)
        trend = rng.uniform(-0.02, 0.05) * t
        weekly = rng.uniform(5, 20) * np.sin(2 * np.pi * t / 7 + rng.uniform(0, 2 * np.pi))
        yearly = rng.uniform(10, 30) * np.sin(2 * np.pi * t / 365.25 + rng.uniform(0, 2 * np.pi))

        # holiday bumps near year boundaries
        holiday = np.zeros(spec.length)
        for d in range(spec.length):
            doy = dates[d].dayofyear
            if doy >= 350 or doy <= 5:
                holiday[d] = rng.uniform(20, 50)

        # random promo spikes
        promo = np.zeros(spec.length)
        promo_days = rng.choice(spec.length, size=max(1, spec.length // 60), replace=False)
        promo[promo_days] = rng.uniform(15, 40, size=len(promo_days))

        noise = rng.normal(0, 5, spec.length)
        y = base + trend + weekly + yearly + holiday + promo + noise
        y = np.clip(y, 0, None).round(2)

        for d in range(spec.length):
            rows.append((dates[d], series_id, float(y[d])))

    df = pd.DataFrame(rows, columns=["date", "series_id", "target"])
    return df, bottom_to_region
