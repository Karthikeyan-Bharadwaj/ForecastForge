"""Hierarchical reconciliation: exact coherence is the hardest correctness bar."""

import numpy as np

from forecastforge.hierarchy.reconcile import (
    build_hierarchy,
    coherence_error,
    reconcile_bottom_up,
    reconcile_mint,
)

BOTTOM_TO_REGION = {
    "s0": "A", "s1": "A", "s2": "B", "s3": "B",
}


def test_hierarchy_shape_and_labels():
    hier = build_hierarchy(BOTTOM_TO_REGION)
    # total + 2 regions + 4 bottom = 7 rows, 4 cols
    assert hier.S.shape == (7, 4)
    assert hier.all_labels[0] == "TOTAL"
    assert hier.bottom_labels == ["s0", "s1", "s2", "s3"]
    # total row is all ones
    assert np.array_equal(hier.S[0], np.ones(4))


def test_bottom_up_coherent_and_correct():
    hier = build_hierarchy(BOTTOM_TO_REGION)
    bottom = np.array([10.0, 20.0, 30.0, 40.0])
    all_fc = reconcile_bottom_up(hier, bottom)
    assert abs(all_fc[0] - 100.0) < 1e-12          # total
    # regions A=30, B=70
    region_vals = sorted(all_fc[1:3])
    assert abs(region_vals[0] - 30.0) < 1e-12
    assert abs(region_vals[1] - 70.0) < 1e-12
    assert coherence_error(hier, all_fc) < 1e-12


def test_mint_produces_coherent_forecasts():
    hier = build_hierarchy(BOTTOM_TO_REGION)
    rng = np.random.default_rng(0)
    # incoherent base forecasts for all 7 series
    base_all = rng.normal(50, 10, size=7)
    rec = reconcile_mint(hier, base_all)
    assert coherence_error(hier, rec) < 1e-9


def test_mint_ols_recovers_coherent_input():
    # if base is already coherent, OLS MinT should (near-)reproduce it
    hier = build_hierarchy(BOTTOM_TO_REGION)
    bottom = np.array([5.0, 7.0, 11.0, 13.0])
    coherent = reconcile_bottom_up(hier, bottom)
    rec = reconcile_mint(hier, coherent)
    assert np.allclose(rec, coherent, atol=1e-9)


def test_mint_weighted_is_coherent():
    hier = build_hierarchy(BOTTOM_TO_REGION)
    rng = np.random.default_rng(1)
    base_all = rng.normal(100, 20, size=7)
    weights = np.abs(rng.normal(1, 0.2, size=7)) + 0.1
    rec = reconcile_mint(hier, base_all, weights=weights)
    assert coherence_error(hier, rec) < 1e-9
