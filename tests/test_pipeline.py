"""Smoke test: full synthetic pipeline runs and produces coherent forecasts."""

import numpy as np

from forecastforge.config import AppConfig, BacktestConfig, DataConfig, ModelsConfig, ModelSpec
from forecastforge.pipeline import run_pipeline


def _fast_cfg(tmp_path):
    return AppConfig(
        data=DataConfig(synthetic_series=6, synthetic_length=120),
        backtest=BacktestConfig(initial=80, horizon=14, step=20, window=60),
        models=ModelsConfig(
            seasonal_naive=ModelSpec(enabled=True),
            ets=ModelSpec(enabled=False),   # keep the smoke test quick
            lgbm=ModelSpec(enabled=False),
        ),
    )


def test_pipeline_runs_and_reconciles(tmp_path):
    cfg = _fast_cfg(tmp_path)
    cfg.store.db_path = tmp_path / "ff.db"
    result = run_pipeline(cfg)
    assert len(result.series_ids) == 6
    assert all(len(result.forecasts[s]) == 14 for s in result.series_ids)
    assert result.coherence_error is not None
    assert result.coherence_error < 1e-6
    # intervals bracket the point forecast
    for s in result.series_ids:
        assert np.all(result.lower[s] <= result.forecasts[s] + 1e-9)
        assert np.all(result.upper[s] >= result.forecasts[s] - 1e-9)
