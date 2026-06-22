"""End-to-end orchestration: ingest -> backtest -> select -> forecast -> reconcile -> store."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import AppConfig
from .data.ingest import load_data, to_series_dict
from .hierarchy.reconcile import (
    build_hierarchy,
    reconcile_bottom_up,
    reconcile_mint,
)
from .logging_setup import get_logger
from .selection import backtest_series, final_forecast
from .store import ResultsStore

log = get_logger(__name__)


@dataclass
class PipelineResult:
    run_id: int
    series_ids: list[str]
    champions: dict[str, str]
    forecasts: dict[str, np.ndarray]
    lower: dict[str, np.ndarray]
    upper: dict[str, np.ndarray]
    leaderboard: list[dict]
    reconciled: dict[str, np.ndarray] | None = None
    coherence_error: float | None = None


def run_pipeline(cfg: AppConfig, store: ResultsStore | None = None) -> PipelineResult:
    own_store = store is None
    if store is None:
        store = ResultsStore(cfg.store.db_path)
    run_id = store.new_run(cfg.model_dump())

    long, bottom_to_region = load_data(cfg)
    series = to_series_dict(long)
    series_ids = list(series.keys())

    champions: dict[str, str] = {}
    forecasts: dict[str, np.ndarray] = {}
    lowers: dict[str, np.ndarray] = {}
    uppers: dict[str, np.ndarray] = {}

    for sid in series_ids:
        y = series[sid].to_numpy(dtype=float)
        scores = backtest_series(y, cfg)
        for model, m in scores.items():
            store.add_backtest_score(run_id, sid, model, m)
        champion = min(scores, key=lambda k: scores[k].get("wmape", float("inf")))
        champions[sid] = champion
        store.add_selection(run_id, sid, champion, scores[champion].get("wmape", float("nan")))

        point, lower, upper = final_forecast(y, champion, cfg)
        forecasts[sid] = point
        lowers[sid] = lower
        uppers[sid] = upper
        store.add_forecast(run_id, sid, point, lower, upper)
        log.info("series=%s champion=%s wmape=%.4f", sid, champion,
                 scores[champion].get("wmape", float("nan")))

    reconciled = None
    coh_err = None
    if cfg.hierarchy.enabled and len(series_ids) > 1:
        reconciled, coh_err = _reconcile(cfg, bottom_to_region, forecasts)

    result = PipelineResult(
        run_id=run_id,
        series_ids=series_ids,
        champions=champions,
        forecasts=forecasts,
        lower=lowers,
        upper=uppers,
        leaderboard=store.leaderboard(run_id),
        reconciled=reconciled,
        coherence_error=coh_err,
    )
    if own_store:
        store.close()
    return result


def _reconcile(cfg, bottom_to_region, forecasts):
    hier = build_hierarchy(bottom_to_region)
    horizon = len(next(iter(forecasts.values())))
    bottom = np.vstack([forecasts[b] for b in hier.bottom_labels])  # (n_bottom, horizon)

    if cfg.hierarchy.method == "bottom_up":
        all_fc = np.vstack([reconcile_bottom_up(hier, bottom[:, h]) for h in range(horizon)]).T
    else:  # mint: need base forecasts for *all* levels; aggregate bottom as base
        base_all = hier.S @ bottom  # (n_all, horizon) coherent base from bottom
        all_fc = np.vstack([reconcile_mint(hier, base_all[:, h]) for h in range(horizon)]).T

    from .hierarchy.reconcile import coherence_error

    coh = max(coherence_error(hier, all_fc[:, h]) for h in range(horizon))
    reconciled = {hier.all_labels[i]: all_fc[i] for i in range(len(hier.all_labels))}
    return reconciled, float(coh)
