"""ForecastForge command-line interface.

Subcommands:
  run     run the full backtest+forecast pipeline, write results to SQLite
  serve   launch the FastAPI app (uvicorn)
  show    print the leaderboard / selections for the latest (or given) run
"""

from __future__ import annotations

import argparse
import json

from .config import AppConfig, load_config
from .logging_setup import get_logger
from .paths import DEFAULT_CONFIG, ensure_dirs
from .pipeline import run_pipeline
from .store import ResultsStore

log = get_logger(__name__)


def _load(args) -> AppConfig:
    path = args.config or DEFAULT_CONFIG
    try:
        return load_config(path)
    except FileNotFoundError:
        log.warning("config %s not found; using defaults", path)
        return AppConfig()


def cmd_run(args) -> None:
    ensure_dirs()
    cfg = _load(args)
    result = run_pipeline(cfg)
    print(f"run_id={result.run_id}  series={len(result.series_ids)}")
    print(f"coherence_error={result.coherence_error}")
    print("series_id        champion          wmape")
    for row in result.leaderboard:
        if row["series_id"] in result.champions and result.champions[row["series_id"]] == row["model"]:
            print(f"{row['series_id']:<16} {row['model']:<16} {row['wmape']:.4f}")


def cmd_show(args) -> None:
    cfg = _load(args)
    store = ResultsStore(cfg.store.db_path)
    run_id = args.run_id or store.latest_run()
    if run_id is None:
        print("no runs found")
        return
    print(json.dumps({
        "run_id": run_id,
        "selections": store.selections(run_id),
        "leaderboard": store.leaderboard(run_id),
    }, indent=2))
    store.close()


def cmd_serve(args) -> None:
    import uvicorn

    cfg = _load(args)
    uvicorn.run("forecastforge.api.main:app", host=cfg.api.host, port=cfg.api.port, reload=False)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="forecastforge", description="Demand forecasting toolkit")
    p.add_argument("--config", help="path to config.yaml")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("run", help="run pipeline").set_defaults(func=cmd_run)

    show = sub.add_parser("show", help="show stored results")
    show.add_argument("--run-id", type=int)
    show.set_defaults(func=cmd_show)

    sub.add_parser("serve", help="serve FastAPI").set_defaults(func=cmd_serve)
    return p


def app(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    app()
