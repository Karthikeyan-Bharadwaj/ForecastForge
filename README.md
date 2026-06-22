# ForecastForge

Demand forecasting with **rigorous rolling-origin backtesting**, **conformal prediction
intervals**, and **hierarchical reconciliation** (bottom-up + MinT). Ships a FastAPI
service and a React + Vite dashboard. Runs fully offline on synthetic M5-style data — no
network, no API keys.

Author: Karthikeyan

## Why this exists

Most forecasting demos fit one model on one series and eyeball a plot. ForecastForge does
the things that actually matter in production:

- **Rolling-origin evaluation** (expanding *and* sliding windows) with exact, unit-tested
  split boundaries and no future leakage.
- **Multiple models behind one interface** — seasonal-naive baseline, ETS
  (statsmodels), and a global gradient-boosted model over lag/rolling/calendar features —
  selected per series by backtest WMAPE.
- **Honest uncertainty** via split-conformal intervals with finite-sample coverage
  (`yhat ± q`, where `q` is the `ceil((n+1)(1-α))/n` empirical quantile of `|residual|`).
- **Coherent hierarchies**: forecasts reconcile across `store → region → total` so every
  parent equals the sum of its children — to machine precision.

## Quick start

```bash
make install-dev          # numpy/pandas/scipy/sklearn/pydantic + statsmodels + lightgbm
make test                 # 20 tests, all closed-form / known-value where possible
make run                  # backtest + forecast all synthetic series -> SQLite
make serve                # FastAPI on http://127.0.0.1:8000  (/forecast, /backtest, /series)
make dashboard            # React + Vite dev server on http://127.0.0.1:5173
```

The pipeline needs zero network: with no `csv_path` in `config.yaml` it generates a
12-series, 730-day synthetic retail panel (trend + weekly/yearly seasonality + holidays +
promos + noise) assigned to 3 regions.

## Results (synthetic, seed 42)

Per-series backtest leaderboard (4 series × 400 days, 28-day horizon, expanding origin).
Lower is better for every metric except `coverage` (target ≈ 0.90); the per-series
champion is picked by WMAPE:

| model            | WMAPE  | sMAPE  | MASE   | pinball | coverage |
|------------------|--------|--------|--------|---------|----------|
| seasonal_naive   | 0.1342 | 0.1334 | 2.235  | 5.862   | 0.500    |
| ets              | 0.1175 | 0.1171 | 1.959  | 5.220   | 0.476    |
| **lgbm** (global)| **0.1110** | **0.1103** | **1.847** | **5.053** | 0.595 |

Hierarchical reconciliation coherence error (max parent-vs-children violation across the
forecast horizon): **0.0** (bottom-up) and **< 1e-9** (MinT).

> Numbers are reproducible: fixed seed, pinned requirements. The champion mix depends on
> series length — on the longer 730-day default panel ETS frequently wins.

## Architecture

```
src/forecastforge/
├── config.py            # pydantic AppConfig + YAML loader
├── data/                # synthetic generator + long/wide CSV ingest
├── features.py          # lag / rolling / calendar features (shared train + recursive infer)
├── models/              # Forecaster interface: seasonal_naive, ETS, global LGBM
├── backtest/            # rolling-origin splitter + WMAPE/MASE/sMAPE/pinball/coverage
├── intervals/           # split-conformal prediction intervals
├── hierarchy/           # bottom-up + MinT reconciliation, coherence checks
├── selection.py         # backtest-driven per-series model selection + final forecast
├── pipeline.py          # ingest -> backtest -> select -> forecast -> reconcile -> store
├── store.py             # SQLite results (runs, scores, selections, forecasts)
├── api/main.py          # FastAPI service
└── cli.py               # run | serve | show
dashboard/               # React + Vite: series selector, actual-vs-forecast + intervals,
                         # per-model backtest leaderboard (Recharts)
```

The CLI/API/dashboard are all thin callers of `pipeline.run_pipeline` / `selection.*`.

## Tests (the correctness gate)

`make test` runs 20 tests, closed-form or reference-checked wherever possible:

- **`test_splitter`** — exact expanding/sliding indices, fixed-length sliding window, no
  future leakage.
- **`test_metrics`** — WMAPE/sMAPE/MASE/pinball/coverage against hand-computed values,
  including pinball asymmetry at `q=0.9`.
- **`test_reconciliation`** — bottom-up *and* MinT produce coherent forecasts to `< 1e-9`;
  OLS-MinT reproduces an already-coherent input.
- **`test_intervals`** — conformal half-width matches the closed-form quantile; empirical
  coverage ≥ nominal across 400 simulations.
- **`test_pipeline`** — full synthetic run reconciles and intervals bracket the forecast.

## Optional dependencies & fallbacks

| dependency   | used for                        | if missing                                   |
|--------------|---------------------------------|----------------------------------------------|
| `lightgbm`   | global GBM + quantile models    | falls back to sklearn `GradientBoostingRegressor`, then mean predictor |
| `statsmodels`| ETS / ExponentialSmoothing      | falls back to seasonal-naive                 |
| `fastapi`/`uvicorn` | `serve` command          | only needed for the web API                  |

On Apple Silicon, LightGBM needs libomp: `brew install libomp`. Everything degrades
gracefully — a backtest never crashes because an optional model is unavailable.

## Configuration

All behavior is driven by `config.yaml` (validated by pydantic). Key knobs: `data`
(synthetic size or CSV path/format), `features` (lags, rolling windows, seasonality),
`backtest` (mode, initial, horizon, step, window, quantiles), `intervals` (alpha, method),
`hierarchy` (enabled, bottom_up | mint), and `models` (enable/disable each).

## License

MIT
