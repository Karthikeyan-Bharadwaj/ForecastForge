"""Load demand data from CSV (long or wide) or fall back to synthetic.

Returns a tidy long dataframe with columns [date, series_id, target] sorted by
series then date, plus a store->region map (synthetic only; CSV ingestion derives
a flat single-region hierarchy unless a 'region' column is present).
"""

from __future__ import annotations

import pandas as pd

from ..config import AppConfig
from ..logging_setup import get_logger
from .synthetic import SyntheticSpec, make_synthetic

log = get_logger(__name__)


def load_data(cfg: AppConfig) -> tuple[pd.DataFrame, dict[str, str]]:
    dcfg = cfg.data
    if dcfg.csv_path is None:
        log.info("No csv_path set; generating synthetic demand data.")
        spec = SyntheticSpec(
            n_series=dcfg.synthetic_series, length=dcfg.synthetic_length, seed=cfg.seed
        )
        return make_synthetic(spec)

    raw = pd.read_csv(dcfg.csv_path)
    if dcfg.format == "wide":
        long = raw.melt(
            id_vars=[dcfg.date_column], var_name=dcfg.series_column, value_name=dcfg.target_column
        )
    else:
        long = raw.rename(
            columns={
                dcfg.date_column: "date",
                dcfg.series_column: "series_id",
                dcfg.target_column: "target",
            }
        )
    if "date" not in long.columns:
        long = long.rename(columns={dcfg.date_column: "date"})
    long["date"] = pd.to_datetime(long["date"])
    long = long.sort_values(["series_id", "date"]).reset_index(drop=True)

    if "region" in raw.columns:
        bottom_to_region = (
            raw[[dcfg.series_column, "region"]]
            .drop_duplicates()
            .set_index(dcfg.series_column)["region"]
            .to_dict()
        )
    else:
        bottom_to_region = {s: "R0" for s in long["series_id"].unique()}
    return long[["date", "series_id", "target"]], bottom_to_region


def to_series_dict(long: pd.DataFrame) -> dict[str, "pd.Series"]:
    """Map series_id -> target Series indexed by date."""
    out: dict[str, pd.Series] = {}
    for sid, grp in long.groupby("series_id"):
        out[sid] = grp.set_index("date")["target"].astype(float)
    return out
