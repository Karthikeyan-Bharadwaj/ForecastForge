"""SQLite results store for backtests, per-series leaderboards, and forecasts."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS runs (
    run_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at  TEXT NOT NULL,
    config      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS backtest_scores (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id    INTEGER NOT NULL REFERENCES runs(run_id),
    series_id TEXT NOT NULL,
    model     TEXT NOT NULL,
    wmape     REAL, smape REAL, mase REAL,
    pinball   REAL, coverage REAL
);

CREATE TABLE IF NOT EXISTS selections (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id    INTEGER NOT NULL REFERENCES runs(run_id),
    series_id TEXT NOT NULL,
    model     TEXT NOT NULL,
    score     REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS forecasts (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id    INTEGER NOT NULL REFERENCES runs(run_id),
    series_id TEXT NOT NULL,
    h         INTEGER NOT NULL,
    yhat      REAL NOT NULL,
    lower     REAL, upper REAL
);
"""


class ResultsStore:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(_SCHEMA)
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def new_run(self, config: dict[str, Any]) -> int:
        cur = self.conn.execute(
            "INSERT INTO runs(created_at, config) VALUES(?, ?)",
            (datetime.now(timezone.utc).isoformat(), json.dumps(config, default=str)),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def add_backtest_score(self, run_id: int, series_id: str, model: str, m: dict[str, float]) -> None:
        self.conn.execute(
            """INSERT INTO backtest_scores(run_id, series_id, model, wmape, smape, mase, pinball, coverage)
               VALUES(?,?,?,?,?,?,?,?)""",
            (run_id, series_id, model, m.get("wmape"), m.get("smape"), m.get("mase"),
             m.get("pinball"), m.get("coverage")),
        )
        self.conn.commit()

    def add_selection(self, run_id: int, series_id: str, model: str, score: float) -> None:
        self.conn.execute(
            "INSERT INTO selections(run_id, series_id, model, score) VALUES(?,?,?,?)",
            (run_id, series_id, model, score),
        )
        self.conn.commit()

    def add_forecast(self, run_id: int, series_id: str, yhat, lower, upper) -> None:
        rows = [
            (run_id, series_id, h, float(yhat[h]),
             None if lower is None else float(lower[h]),
             None if upper is None else float(upper[h]))
            for h in range(len(yhat))
        ]
        self.conn.executemany(
            "INSERT INTO forecasts(run_id, series_id, h, yhat, lower, upper) VALUES(?,?,?,?,?,?)",
            rows,
        )
        self.conn.commit()

    def leaderboard(self, run_id: int) -> list[dict[str, Any]]:
        cur = self.conn.execute(
            "SELECT series_id, model, wmape, smape, mase, pinball, coverage "
            "FROM backtest_scores WHERE run_id=? ORDER BY series_id, wmape",
            (run_id,),
        )
        return [dict(r) for r in cur.fetchall()]

    def selections(self, run_id: int) -> list[dict[str, Any]]:
        cur = self.conn.execute(
            "SELECT series_id, model, score FROM selections WHERE run_id=? ORDER BY series_id",
            (run_id,),
        )
        return [dict(r) for r in cur.fetchall()]

    def forecasts(self, run_id: int, series_id: str) -> list[dict[str, Any]]:
        cur = self.conn.execute(
            "SELECT h, yhat, lower, upper FROM forecasts WHERE run_id=? AND series_id=? ORDER BY h",
            (run_id, series_id),
        )
        return [dict(r) for r in cur.fetchall()]

    def latest_run(self) -> int | None:
        cur = self.conn.execute("SELECT MAX(run_id) AS r FROM runs")
        row = cur.fetchone()
        return int(row["r"]) if row and row["r"] is not None else None
