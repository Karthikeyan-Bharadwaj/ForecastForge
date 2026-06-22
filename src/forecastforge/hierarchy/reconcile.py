"""Bottom-up and MinT hierarchical reconciliation.

A hierarchy is encoded by a summing matrix ``S`` (shape ``n_all x n_bottom``) that
maps the bottom-level series to every series in the hierarchy. Reconciliation
produces coherent forecasts: ``all = S @ bottom`` holds exactly, so every parent
equals the sum of its children.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Hierarchy:
    S: np.ndarray              # (n_all, n_bottom) summing matrix
    all_labels: list[str]      # row order, top-down
    bottom_labels: list[str]   # column order


def build_hierarchy(bottom_to_region: dict[str, str], total_label: str = "TOTAL") -> Hierarchy:
    """Build a 3-level hierarchy: total -> regions -> bottom series (stores)."""
    bottom_labels = list(bottom_to_region.keys())
    regions = sorted(set(bottom_to_region.values()))
    all_labels = [total_label, *[f"region:{r}" for r in regions], *bottom_labels]

    n_bottom = len(bottom_labels)
    rows = []
    # total row: all ones
    rows.append(np.ones(n_bottom))
    # region rows
    for r in regions:
        rows.append(np.array([1.0 if bottom_to_region[b] == r else 0.0 for b in bottom_labels]))
    # bottom rows: identity
    for j in range(n_bottom):
        e = np.zeros(n_bottom)
        e[j] = 1.0
        rows.append(e)
    return Hierarchy(S=np.vstack(rows), all_labels=all_labels, bottom_labels=bottom_labels)


def reconcile_bottom_up(hier: Hierarchy, bottom_forecasts: np.ndarray) -> np.ndarray:
    """Aggregate bottom-level forecasts up the hierarchy: ``all = S @ bottom``."""
    return hier.S @ np.asarray(bottom_forecasts, dtype=float)


def reconcile_mint(
    hier: Hierarchy, base_all: np.ndarray, weights: np.ndarray | None = None
) -> np.ndarray:
    """MinT reconciliation of base forecasts for *all* series.

    Solves ``bottom = (S' W^-1 S)^-1 S' W^-1 yhat`` then re-aggregates with S.
    ``weights`` is the diagonal of W (per-series error variance); identity gives
    the OLS reconciler.
    """
    S = hier.S
    yhat = np.asarray(base_all, dtype=float)
    n_all = S.shape[0]
    if weights is None:
        Winv = np.eye(n_all)
    else:
        Winv = np.diag(1.0 / np.asarray(weights, dtype=float))
    StWi = S.T @ Winv
    G = np.linalg.inv(StWi @ S) @ StWi
    bottom = G @ yhat
    return S @ bottom


def coherence_error(hier: Hierarchy, all_forecasts: np.ndarray) -> float:
    """Max absolute violation of the summing constraints (0 if perfectly coherent)."""
    fc = np.asarray(all_forecasts, dtype=float)
    n_bottom = hier.S.shape[1]
    bottom = fc[-n_bottom:]
    implied = hier.S @ bottom
    return float(np.max(np.abs(fc - implied)))
