# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for the per-edge lag profile (causalts.experimental.leadlag.lead_lag_profile)."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from causalts import run_cedar
from causalts.ci_tests import ParCorrGPU
from causalts.experimental.leadlag import lead_lag_profile


def _chain(n=800, seed=0, lags=(3, 1)):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 3))
    for t in range(max(lags), n):
        x[t, 1] += 0.9 * x[t - lags[0], 0]
        x[t, 2] += 0.8 * x[t - lags[1], 1]
    return pd.DataFrame(x, columns=["a", "b", "c"])


def _fake_result(df, edges, max_lag=6, c_names=()):
    d = df.shape[1] + len(c_names)
    g = np.zeros((d, d, max_lag + 1), dtype=int)
    for i, j, k in edges:
        g[i, j, k] = 1
    names = list(df.columns) + list(c_names)
    return SimpleNamespace(
        cg_tig=g, var_names=names, c_node_names=list(c_names), _df=df
    )


def test_profile_recovers_lags_and_lead_direction():
    df = _chain()
    res = _fake_result(df, [(0, 1, 3), (1, 2, 1)])
    prof = lead_lag_profile(res, predictive_asymmetry=True)
    assert "predictive_asymmetry" not in lead_lag_profile(res).table.columns
    tab = prof.table.set_index(["cause", "effect"])
    assert tab.loc[("a", "b"), "best_predictive_lag"] == 3
    assert tab.loc[("b", "c"), "best_predictive_lag"] == 1
    assert (tab["predictive_asymmetry"] > 0.5).all()
    assert tab.loc[("a", "b"), "graph_lags"] == [3]
    assert set(prof.lag_paths) == {("a", "b"), ("b", "c")}  # committed paths
    assert prof.raw_lag_paths == {}  # forced paths need instability=True


def test_profile_speed_with_positions_and_step():
    df = _chain()
    res = _fake_result(df, [(0, 1, 3)])
    pos = {"a": (0.0, 0.0), "b": (30.0, 40.0), "c": (0.0, 1.0)}
    row = lead_lag_profile(res, positions=pos, step=0.5).table.iloc[0]
    assert row["dist"] == pytest.approx(50.0)
    assert row["speed"] == pytest.approx(50.0 / (3 * 0.5))


def test_profile_ignores_c_columns_and_self_and_lag0_edges():
    df = _chain()
    res = _fake_result(df, [(0, 1, 3), (1, 1, 1), (2, 0, 0)], c_names=("C",))
    tab = lead_lag_profile(res).table
    assert list(zip(tab.cause, tab.effect)) == [("a", "b")]


def test_conditioning_removes_other_parents():
    rng = np.random.default_rng(1)
    n = 1500
    z = rng.normal(size=n)
    x = rng.normal(size=n)
    y = rng.normal(size=n)
    for t in range(4, n):
        y[t] += 0.8 * x[t - 2] + 2.0 * z[t - 1]
    df = pd.DataFrame({"x": x, "z": z, "y": y})
    res = _fake_result(df, [(0, 2, 2), (1, 2, 1)])
    cond = lead_lag_profile(res, conditional=True).table.set_index("cause")
    raw = lead_lag_profile(res, conditional=False).table.set_index("cause")
    assert cond.loc["x", "best_predictive_lag"] == 2
    assert cond.loc["x", "lag_score"] > raw.loc["x", "lag_score"]


def test_drift_option_returns_p_gain_and_paths():
    df = _chain(600)
    res = _fake_result(df, [(0, 1, 3)])
    prof = lead_lag_profile(res, instability=True, n_boot=19)
    row = prof.table.iloc[0]
    assert 0.0 < row["tail_probability"] <= 1.0 and row["instability_per_n"] >= 0.0
    assert prof.lag_paths[("a", "b")].shape == (600,)


def test_errors_and_empty_graph():
    df = _chain(300)
    res = _fake_result(df, [(0, 1, 3)])
    res_nodf = SimpleNamespace(cg_tig=res.cg_tig, var_names=res.var_names)
    with pytest.raises(ValueError, match="pass df"):
        lead_lag_profile(res_nodf)
    bad = df.copy()
    bad.iloc[5, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        lead_lag_profile(res, bad)
    empty = _fake_result(df, [])
    assert len(lead_lag_profile(empty).table) == 0


def test_cedar_result_method_end_to_end():
    df = _chain(800)
    res = run_cedar(
        df, ParCorrGPU(np.zeros((2, 2)), device="cpu"), max_lag=6, n_permutations=50
    )
    tab = res.lead_lag_profile(predictive_asymmetry=True).table.set_index(
        ["cause", "effect"]
    )
    assert tab.loc[("a", "b"), "best_predictive_lag"] == 3
    assert tab.loc[("a", "b"), "predictive_asymmetry"] > 0.5


def test_cdnots_style_result_keeps_observed_variables():
    """CDNOTS var_names exclude context nodes even though c_node_names lists one."""
    df = _chain(600)[["a", "b"]]
    g = np.zeros((3, 3, 4), dtype=int)  # rows: a, b, C
    g[0, 1, 3] = 1
    res = SimpleNamespace(
        cg_tig=g, var_names=["a", "b"], c_node_names=["C"], _df=df, lag_list=None
    )
    tab = lead_lag_profile(res).table
    assert list(zip(tab.cause, tab.effect)) == [("a", "b")]


def test_lag_list_maps_graph_slots_to_actual_lags():
    df = _chain(800, lags=(3, 1))[["a", "b"]]
    g = np.zeros((2, 2, 3), dtype=int)  # slots: lag 0, lag 1, lag 3
    g[0, 1, 2] = 1
    res = SimpleNamespace(
        cg_tig=g, var_names=["a", "b"], c_node_names=None, _df=df, lag_list=[1, 3]
    )
    row = lead_lag_profile(res).table.iloc[0]
    assert row["graph_lags"] == [3]
    assert row["best_predictive_lag"] == 3


def test_conditioning_uses_actual_lag_of_other_parents():
    rng = np.random.default_rng(2)
    n = 1500
    x, z, y = rng.normal(size=n), rng.normal(size=n), rng.normal(size=n)
    for t in range(6, n):
        y[t] += 0.8 * x[t - 2] + 2.0 * z[t - 4]
    df = pd.DataFrame({"x": x, "z": z, "y": y})
    g = np.zeros((3, 3, 3), dtype=int)  # slots: lag 0, lag 2, lag 4
    g[0, 2, 1] = 1
    g[1, 2, 2] = 1
    res = SimpleNamespace(
        cg_tig=g, var_names=list(df.columns), c_node_names=None, _df=df, lag_list=[2, 4]
    )
    cond = lead_lag_profile(res, conditional=True).table.set_index("cause")
    raw = lead_lag_profile(res, conditional=False).table.set_index("cause")
    assert cond.loc["x", "best_predictive_lag"] == 2
    assert cond.loc["x", "lag_score"] > raw.loc["x", "lag_score"]


def test_data_column_sharing_a_context_node_name_is_kept():
    df = _chain(600)[["a", "b"]].rename(columns={"b": "C_lin"})
    g = np.zeros((3, 3, 4), dtype=int)  # rows: a, C_lin (observed), C_lin (context)
    g[0, 1, 3] = 1
    res = SimpleNamespace(
        cg_tig=g, var_names=["a", "C_lin"], c_node_names=["C_lin"], _df=df
    )
    tab = lead_lag_profile(res).table
    assert list(zip(tab.cause, tab.effect)) == [("a", "C_lin")]


def test_cedar_style_var_names_with_trailing_context_node():
    df = _chain(600)[["a", "b"]]
    g = np.zeros((3, 3, 4), dtype=int)  # var_names include the trailing C
    g[0, 1, 3] = 1
    res = SimpleNamespace(
        cg_tig=g, var_names=["a", "b", "C"], c_node_names=["C"], _df=df
    )
    tab = lead_lag_profile(res).table
    assert list(zip(tab.cause, tab.effect)) == [("a", "b")]


def test_pooled_block_results_are_refused_unless_allowed():
    from causalts.result import CausalResult

    class _Res(CausalResult):
        pass

    df = _chain(600)[["a", "b"]]
    res = _Res.__new__(_Res)
    res.cg_tig = np.zeros((2, 2, 4), dtype=int)
    res.cg_tig[0, 1, 3] = 1
    res.var_names = ["a", "b"]
    res._df = df
    res.block_id = np.repeat([0, 1], 300)
    with pytest.raises(ValueError, match="block_id"):
        res.lead_lag_profile()
    assert len(res.lead_lag_profile(allow_seams=True).table) == 1
    # one contiguous block passed explicitly cannot contain the seams
    assert len(res.lead_lag_profile(df.iloc[:300]).table) == 1
    # a single contiguous block has no seam
    res.block_id = np.zeros(600, dtype=int)
    assert len(res.lead_lag_profile().table) == 1


def test_conditioning_is_unit_free():
    rng = np.random.default_rng(4)
    n = 1500
    x, z1, z2, y = (rng.normal(size=n) for _ in range(4))
    for t in range(6, n):
        y[t] += 0.8 * x[t - 3] + 2.0 * z1[t - 1] + 2.0 * z2[t - 2]
    base = pd.DataFrame({"x": x, "z1": z1, "z2": z2, "y": y})
    scaled = base.assign(z1=z1 * 1e7, z2=z2 * 1e-6)
    g = np.zeros((4, 4, 4), dtype=int)
    g[0, 3, 3] = g[1, 3, 1] = g[2, 3, 2] = 1
    out = []
    for df in (base, scaled):
        res = _fake_result(df, [(0, 3, 3), (1, 3, 1), (2, 3, 2)])
        tab = lead_lag_profile(res, max_lag=6).table.set_index("cause")
        out.append(
            (tab.loc["x", "best_predictive_lag"], round(tab.loc["x", "lag_score"], 6))
        )
    assert out[0][0] == out[1][0] == 3
    assert out[0][1] == out[1][1]


def test_conditioning_ignores_the_mean_of_other_parents():
    rng = np.random.default_rng(5)
    n = 1500
    x, z, y = rng.normal(size=n), rng.normal(size=n), rng.normal(size=n)
    for t in range(6, n):
        y[t] += 0.8 * x[t - 2] + 2.0 * z[t - 1]
    res = {}
    for shift in (0.0, 10.0):
        df = pd.DataFrame({"x": x, "z": z + shift, "y": y})
        r = _fake_result(df, [(0, 2, 2), (1, 2, 1)])
        res[shift] = lead_lag_profile(r, max_lag=6).table.set_index("cause").loc["x"]
    assert res[0.0]["best_predictive_lag"] == res[10.0]["best_predictive_lag"] == 2
    assert res[0.0]["lag_score"] == pytest.approx(res[10.0]["lag_score"])


def test_empty_profile_keeps_requested_columns():
    df = _chain(300)
    empty = _fake_result(df, [])
    pos = {"a": (0.0, 0.0), "b": (1.0, 0.0), "c": (2.0, 0.0)}
    tab = lead_lag_profile(empty, positions=pos, instability=True).table
    assert len(tab) == 0
    assert {"dist", "speed", "tail_probability", "instability_per_n"} <= set(
        tab.columns
    )


def test_cropped_cdnots_graph_with_context_metadata_keeps_observed_variables():
    """Interventional discovery crops the graph to observed nodes but keeps C metadata."""
    df = _chain(600)[["a", "b"]]
    g = np.zeros((2, 2, 4), dtype=int)
    g[0, 1, 3] = 1
    res = SimpleNamespace(
        cg_tig=g, var_names=["a", "b"], c_node_names=["C"], _df=df, lag_list=None
    )
    tab = lead_lag_profile(res).table
    assert list(zip(tab.cause, tab.effect)) == [("a", "b")]
    # a context-node-sized tail that is NOT a data column is still dropped (Cedar layout)
    cedar = SimpleNamespace(
        cg_tig=np.zeros((3, 3, 4), dtype=int),
        var_names=["a", "b", "C"],
        c_node_names=["C"],
        _df=df,
    )
    cedar.cg_tig[0, 1, 3] = 1
    assert len(lead_lag_profile(cedar).table) == 1


def test_profile_keeps_the_surface_its_path_used():
    import matplotlib

    matplotlib.use("Agg")
    rng = np.random.default_rng(0)
    n = 800
    x = rng.normal(size=n)
    y = rng.normal(size=n)
    y[3:] += 0.8 * x[:-3]
    df = pd.DataFrame({"a": x, "b": y})
    g = np.zeros((2, 2, 4), dtype=int)
    g[0, 1, 3] = 1
    res = SimpleNamespace(cg_tig=g, var_names=["a", "b"], c_node_names=[], _df=df)
    prof = lead_lag_profile(res, instability=True, n_boot=9)
    lags, ev = prof.lag_surfaces[("a", "b")]
    assert ev.shape == (n, len(lags)) and lags[ev.sum(axis=0).argmax()] == 3
    fig, ax = prof.plot_surface("a", "b", true=np.full(n, 3))
    assert fig.axes[-1].get_ylabel() == "relative weight"
    fig2, _ = prof.plot_surface("a", "b", shading="evidence")
    assert fig2.axes[-1].get_ylabel() == "penalized score per window"
    with pytest.raises(ValueError, match="shading"):
        prof.plot_surface("a", "b", shading="share")


def _pair_profile(effect_fn, n=1500, seed=0, **kw):
    rng = np.random.default_rng(seed)
    x = np.zeros(n)
    e = rng.normal(size=n)
    for t in range(2, n):  # oscillating AR(2) cause, as in ex1
        x[t] = 1.34 * x[t - 1] - 0.9 * x[t - 2] + e[t]
    y = rng.normal(size=n)
    y[2:] += effect_fn(x[:-2])
    df = pd.DataFrame({"a": x, "b": y})
    g = np.zeros((2, 2, 7), dtype=int)
    g[0, 1, 2] = 1
    res = SimpleNamespace(cg_tig=g, var_names=["a", "b"], c_node_names=[], _df=df)
    return lead_lag_profile(res, max_lag=6, instability=True, n_boot=9, **kw)


def test_auto_finds_the_lag_of_squared_and_linear_effects():
    for fn in (lambda v: 0.3 * v**2, lambda v: 0.5 * v):
        prof = _pair_profile(fn, evidence="auto")
        row = prof.table.iloc[0]
        assert row["evidence"] == "auto" and row["best_predictive_lag"] == 2
        path = prof.lag_paths[("a", "b")]
        committed = path[np.isfinite(path)]
        # prewhitening amplifies the effect noise, so fewer windows commit, but the
        # committed ones must be right
        assert row["identified_share"] > 0.2 and np.mean(committed == 2) > 0.98


def test_default_evidence_is_auto():
    assert _pair_profile(lambda v: 0.5 * v).table.iloc[0]["evidence"] == "auto"


@pytest.mark.parametrize("ev", ["pearson", "poly", "partial_poly", "auto"])
def test_lag_score_is_not_positive_without_dependence(ev):
    # the BIC penalty puts every evidence kind on one scale with 0 = no dependence
    assert _pair_profile(lambda v: 0.0 * v, evidence=ev).table.iloc[0]["lag_score"] < 0


@pytest.mark.parametrize("ev", ["pearson", "auto"])
def test_committed_state_wins_its_segment_and_window(ev):
    # step-resolution path: a committed lag wins its segment by the margin (3) over
    # every other state, no dependence included, and its window evidence beats no
    # dependence by at least 2
    prof = _pair_profile(lambda v: 0.4 * v, evidence=ev)
    key = ("a", "b")
    lags, surf = prof.lag_surfaces[key]
    path = prof.lag_paths[key]
    t = np.flatnonzero(np.isfinite(path))
    assert t.size > 0
    idx = np.searchsorted(lags, path[t].astype(int))
    assert np.all(surf[t, idx] >= 2.0 - 1e-9)
    assert np.all(prof.segment_gap[key][t] >= 3.0 - 1e-9)
    low, high = prof.plausible_lags[key]
    assert np.all((low[t] <= path[t]) & (path[t] <= high[t]))


@pytest.mark.parametrize("robust", [False, True])
def test_path_abstains_without_dependence(robust):
    prof = _pair_profile(lambda v: 0.0 * v, robust=robust)
    row = prof.table.iloc[0]
    assert row["identified_share"] < 0.05
    assert np.isnan(prof.lag_paths[("a", "b")]).mean() > 0.95
    assert np.isfinite(prof.raw_lag_paths[("a", "b")]).all()
    low, high = prof.plausible_lags[("a", "b")]
    # the band follows the (uncommitted) reported state; the Huber weights fit the
    # record's best lag, so under robust it shows up somewhat more often
    floor = 0.8 if robust else 0.9
    assert np.isnan(low).mean() > floor and np.isnan(high).mean() > floor


def _spiky_pair(n=2000, seed=0, edge=0.0, cut=None):
    rng = np.random.default_rng(seed)
    x = rng.standard_t(2.5, size=n)
    y = rng.normal(size=n)
    for t in range(4, n):
        k = 1 if cut is None or t < cut else 4
        y[t] += edge * np.clip(x[t - k], -5, 5)
    spikes = rng.choice(n, size=n // 50, replace=False)
    y[spikes] += rng.choice([-1, 1], size=spikes.size) * 15
    df = pd.DataFrame({"a": x, "b": y})
    g = np.zeros((2, 2, 7), dtype=int)
    g[0, 1, 1] = 1
    return SimpleNamespace(cg_tig=g, var_names=["a", "b"], c_node_names=[], _df=df)


def test_robust_is_opt_in_and_cuts_spike_commits():
    commits = {False: [], True: []}
    for seed in range(3):
        res = _spiky_pair(seed=seed)
        for rob in (False, True):
            prof = lead_lag_profile(res, max_lag=6, robust=rob)
            commits[rob].append(np.isfinite(prof.lag_paths[("a", "b")]).mean())
    assert lead_lag_profile(res, max_lag=6).params["robust"] is False
    assert np.mean(commits[True]) <= np.mean(commits[False])
    assert max(commits[True]) < 0.05


def test_robust_keeps_a_moving_lag():
    prof = lead_lag_profile(_spiky_pair(edge=0.5, cut=1000), max_lag=6, robust=True)
    path = prof.lag_paths[("a", "b")]
    early, late = path[150:850], path[1150:1850]
    for seg, k in ((early, 1), (late, 4)):
        assert np.isfinite(seg).mean() > 0.5
        assert np.mean(seg[np.isfinite(seg)] == k) > 0.9


def test_profile_validates_evidence_and_prewhiten():
    with pytest.raises(ValueError, match="evidence"):
        _pair_profile(lambda v: v, evidence="cubic")
    with pytest.raises(ValueError, match="prewhiten"):
        _pair_profile(lambda v: v, prewhiten="yes")


def test_predictive_asymmetry_stays_in_range_without_dependence():
    tab = _pair_profile(lambda v: 0.0 * v, predictive_asymmetry=True).table
    assert tab["predictive_asymmetry"].between(-1, 1).all()


def test_cross_fit_score_is_penalized_like_lag_score():
    row = _pair_profile(lambda v: 0.0 * v, cross_fit=True).table.iloc[0]
    assert row["lag_score"] < 0 and row["cf_lag_score"] < 0


def test_profile_accepts_a_gaussian_kernel():
    prof = _pair_profile(lambda v: 0.4 * v, kernel="gaussian")
    row = prof.table.iloc[0]
    assert prof.params["kernel"] == "gaussian" and row["best_predictive_lag"] == 2
    committed = prof.lag_paths[("a", "b")]
    assert np.mean(committed[np.isfinite(committed)] == 2) > 0.98
    with pytest.raises(ValueError, match="kernel"):
        _pair_profile(lambda v: v, kernel="flat")


def test_paths_and_surfaces_need_no_bootstrap():
    rng = np.random.default_rng(4)
    n = 800
    x = rng.normal(size=n)
    y = rng.normal(size=n)
    y[2:] += 0.6 * x[:-2]
    g = np.zeros((2, 2, 5), dtype=int)
    g[0, 1, 2] = 1
    res = SimpleNamespace(
        cg_tig=g,
        var_names=["a", "b"],
        c_node_names=[],
        _df=pd.DataFrame({"a": x, "b": y}),
    )
    prof = lead_lag_profile(res)  # instability off
    row = prof.table.iloc[0]
    assert "identified_share" in prof.table and row["identified_share"] > 0.5
    assert ("a", "b") in prof.lag_surfaces and ("a", "b") in prof.lag_paths
    assert not prof.raw_lag_paths and "tail_probability" not in prof.table


def test_speed_is_blank_without_dependence():
    tab = _pair_profile(
        lambda v: 0.0 * v, positions={"a": (0.0, 0.0), "b": (3.0, 4.0)}
    ).table
    assert tab.iloc[0]["lag_score"] <= 0 and np.isnan(tab.iloc[0]["speed"])


def test_asymmetry_and_positions_together():
    pos = {"a": (0.0, 0.0), "b": (3.0, 4.0)}
    tab = _pair_profile(
        lambda v: 0.5 * v, predictive_asymmetry=True, positions=pos
    ).table
    row = tab.iloc[0]
    assert row["lag_score"] > 0 and row["speed"] == 5.0 / 2
    assert -1 <= row["predictive_asymmetry"] <= 1


def test_weight_shading_fades_without_dependence():
    import matplotlib

    matplotlib.use("Agg")
    strong = _pair_profile(lambda v: 0.5 * v)
    null = _pair_profile(lambda v: 0.0 * v)
    for prof, lo, hi in ((strong, 0.5, 1.0), (null, 0.0, 0.3)):
        fig, ax = prof.plot_surface("a", "b")
        img = ax.images[0].get_array()
        assert lo <= float(np.nanmax(img, axis=0).mean()) <= hi


def test_robust_asymmetry_treats_both_series_alike():
    # both directions use normal scores, so a monotone transform of the effect
    # (here a heavy-tailing cube) cannot tilt the asymmetry
    res = _spiky_pair(edge=0.5)
    df = res._df
    res3 = SimpleNamespace(**{**vars(res), "_df": df.assign(b=df["b"] ** 3)})
    a = [
        lead_lag_profile(
            r, max_lag=6, predictive_asymmetry=True, robust=True
        ).table.iloc[0]["predictive_asymmetry"]
        for r in (res, res3)
    ]
    assert np.isclose(a[0], a[1])
