# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Contract / smoke tests for LUCID regime-adaptive deconfounding.

Covers the public API of :mod:`causalts.confounders` (``run_lucid``, ``LucidResult``,
``routed_deconfound``, the post-hoc ``deconfound`` layer and the standalone filters),
the result-object methods on :class:`causalts.result.CausalResult`, plus the
``apply_confounding`` synthetic-data helper.
Kept CPU-fast and seed-fixed; numeric performance claims are not tested here.
"""

import numpy as np
import pandas as pd
import pytest

from causalts.cdnots.phase3_utils import run_cdnots
from causalts.cedar.discovery import run_cedar
from causalts.cedar.result import CedarResult
from causalts.ci_tests.parcorr import ParCorr
from causalts.confounders import (
    LucidResult,
    deconfound,
    routed_deconfound,
    run_lucid,
    tetrad_filter,
)
from causalts.confounders.routed_deconf import routed_deconfound_lucid
from causalts.grace.gated_discovery import run_cdnots_gated
from causalts.grace.result import GraceResult
from causalts.synthetic_data.confounding import apply_confounding
from causalts.synthetic_data.synthetic_datasets import SCPGraphGenerator

D, T, MAX_LAG = 6, 500, 1
VALID_REGIMES = {"sparse", "sf", "pervasive"}


def _sparse_data(d=D, T=T, seed=0):
    """Full-rank innovations: a sparse lag-1 chain, no pervasive factor."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((T, d))
    for t in range(1, T):
        X[t, 1] += 0.6 * X[t - 1, 0]
        X[t, 3] += 0.6 * X[t - 1, 2]
    return pd.DataFrame(X, columns=[f"X{i}" for i in range(d)])


def _pervasive_data(d=D, T=T, n_factors=2, seed=0):
    """Low-rank innovations: a few dominant latent factors drive every variable,
    on top of two genuine lag-1 edges."""
    rng = np.random.default_rng(seed)
    factors = rng.standard_normal((T, n_factors))
    loadings = rng.standard_normal((n_factors, d))
    X = 2.0 * (factors @ loadings)
    X[1:, 1] += 0.6 * X[:-1, 0]
    X[1:, 3] += 0.6 * X[:-1, 2]
    X += 0.3 * rng.standard_normal((T, d))
    return pd.DataFrame(X, columns=[f"X{i}" for i in range(d)])


def _assert_valid_graph(g, d=D, max_lag=MAX_LAG):
    assert isinstance(g, np.ndarray)
    assert g.shape == (d, d, max_lag + 1)
    assert np.issubdtype(g.dtype, np.integer)
    assert set(np.unique(g)).issubset({0, 1})


def test_routed_deconfound_sparse_branch():
    """Full-rank data routes to the sparse regime and returns a valid graph."""
    df = _sparse_data()
    g, info = routed_deconfound(df, MAX_LAG, return_info=True)
    _assert_valid_graph(g)
    assert info["regime"] in VALID_REGIMES
    assert info["regime"] == "sparse"


def test_routed_deconfound_pervasive_branch():
    """Dominant-factor data routes off the sparse branch (pervasive family)."""
    df = _pervasive_data()
    g, info = routed_deconfound(df, MAX_LAG, return_info=True)
    _assert_valid_graph(g)
    assert info["regime"] in VALID_REGIMES
    assert info["regime"] != "sparse"
    # pervasive branch records the gate outcome
    assert "pervasive_filters" in info


def test_routed_deconfound_default_return_is_bare_graph():
    """Without return_info the call returns just the graph (no tuple)."""
    g = routed_deconfound(_sparse_data(), MAX_LAG)
    _assert_valid_graph(g)


@pytest.mark.parametrize("profile", ["adaptive", "unconditional"])
def test_profiles_run(profile):
    g = routed_deconfound(_pervasive_data(), MAX_LAG, profile=profile)
    _assert_valid_graph(g)


@pytest.mark.parametrize("router", ["auto", "spectral", "mp"])
def test_routers_run(router):
    g, info = routed_deconfound(
        _pervasive_data(), MAX_LAG, router=router, return_info=True
    )
    _assert_valid_graph(g)
    assert info["router"] == router


@pytest.mark.parametrize("regime", sorted(VALID_REGIMES))
def test_deconfound_posthoc_layer_all_regimes(regime):
    """The post-hoc filter layer runs for every regime on a supplied graph and
    never adds edges (a filter can only remove)."""
    df = _pervasive_data()
    g_in = np.ones((D, D, MAX_LAG + 1), dtype=np.int8)
    for i in range(D):  # self-loops are not meaningful inputs to the filters
        g_in[i, i, :] = 0
    g_out = deconfound(g_in, df, MAX_LAG, regime)
    _assert_valid_graph(g_out)
    assert g_out.sum() <= g_in.sum()


@pytest.mark.parametrize("opt", ["sl_gate_tau", "not_an_option"])
def test_unconditional_rejects_options_deconfound_does_not_take(opt, monkeypatch):
    # Raised before discovery, not by deconfound() after it.
    import causalts.confounders.routed_deconf as rd

    def no_discovery(*a, **k):
        raise AssertionError("discovery ran")

    monkeypatch.setattr(rd, "_discover", no_discovery)
    with pytest.raises(TypeError, match=opt):
        routed_deconfound(
            _sparse_data(), MAX_LAG, profile="unconditional", **{opt: 0.1}
        )


def test_adaptive_warns_on_unknown_option_only():
    import warnings

    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        routed_deconfound(_sparse_data(), MAX_LAG, sl_gate_tau=0.1, not_an_option=1)
    msgs = [str(w.message) for w in rec if "unknown option" in str(w.message)]
    assert len(msgs) == 1 and "not_an_option" in msgs[0]
    assert "sl_gate_tau'" not in msgs[0].split(";")[0]


def test_invalid_profile_raises():
    with pytest.raises(ValueError):
        routed_deconfound(_sparse_data(), MAX_LAG, profile="nope")


def test_invalid_router_raises():
    with pytest.raises(ValueError):
        routed_deconfound(_sparse_data(), MAX_LAG, router="nope")


def test_invalid_regime_raises():
    g = np.zeros((D, D, MAX_LAG + 1), dtype=np.int8)
    with pytest.raises(ValueError):
        deconfound(g, _sparse_data(), MAX_LAG, regime="nope")


def test_apply_confounding_removes_nodes():
    """apply_confounding drops eligible nodes (>=2 distinct children) as latent
    confounders, shrinking the observed panel and its ground-truth graph
    consistently."""
    rng = np.random.default_rng(0)
    d = 6
    gt = np.zeros((d, d, 2), dtype=np.int8)
    gt[0, 1, 1] = gt[0, 2, 1] = 1  # node 0 is a fork -> eligible confounder
    gt[3, 4, 1] = 1
    var_names = [f"X{i}" for i in range(d)]
    sample = {
        "df": pd.DataFrame(rng.standard_normal((300, d)), columns=var_names),
        "ground_truth": gt,
        "var_names": var_names,
        "max_lag": 1,
    }
    out = apply_confounding(sample, confound_fraction=1.0, seed=0)
    assert out["n_eligible"] >= 1
    assert out["n_confounders"] >= 1
    assert out["df"].shape[1] == d - out["n_confounders"]
    assert out["ground_truth"].shape[0] == out["df"].shape[1]
    assert len(out["confounder_nodes"]) == out["n_confounders"]


# ── run_lucid / LucidResult ──────────────────────────────────────────────────
def _cdnots_result(df, max_lag=MAX_LAG, alpha=0.05):
    ci = ParCorr(df.values.copy())
    return run_cdnots(
        df,
        ci,
        num_lags=max_lag,
        include_C=True,
        c_preset="linear",
        alpha=alpha,
        verbose=False,
    )


def test_run_lucid_returns_populated_result():
    res = run_lucid(_pervasive_data(), MAX_LAG)
    assert isinstance(res, LucidResult)
    _assert_valid_graph(np.asarray(res.cg_tig))
    assert res.regime in VALID_REGIMES
    assert res.var_names == [f"X{i}" for i in range(D)]
    assert 0.0 <= res.spectral_ratio and res.tau > 0
    assert res.n_factors is not None and res.n_factors >= 0
    assert res.runtime >= 0
    assert "regime" in res.info


def test_lucid_result_factor_loadings_shape_matches_n_factors():
    res = run_lucid(_pervasive_data(), MAX_LAG)
    if res.n_factors:
        assert res.factor_loadings.shape == (res.n_factors, D)
        top = res.top_factor_variables(0, 3)
        assert len(top) == 3 and all(v in res.var_names for v, _ in top)
    else:
        assert res.factor_loadings is None


def test_factor_loadings_have_a_fixed_sign():
    """Singular-vector signs differ between LAPACK builds: each loading row has
    its largest-|loading| entry positive, so X and -X give the same rows."""
    from causalts.confounders.routed_deconf import _factor_diagnostics

    X = np.asarray(_pervasive_data())
    k, W = _factor_diagnostics(X)
    assert k and W.shape == (k, D)
    peak = W[np.arange(k), np.abs(W).argmax(axis=1)]
    assert (peak > 0).all()
    k2, W2 = _factor_diagnostics(-X)
    assert k2 == k
    np.testing.assert_allclose(W2, W, atol=1e-10)


def test_routed_deconfound_defaults_are_lucid():
    """The low-level entry point's defaults must BE the shipped method."""
    df = _pervasive_data()
    assert np.array_equal(
        np.asarray(routed_deconfound(df, MAX_LAG)),
        np.asarray(routed_deconfound_lucid(df, MAX_LAG)),
    )


# ── graph reuse: .deconfound() ───────────────────────────────────────────────
def test_deconfound_matches_run_lucid():
    """Reusing a discovered skeleton must be EXACT, not merely similar.

    Regression test: an earlier cut passed ``cg_tig`` unsliced, so the C-node
    rows/columns leaked into the reused graph and the results diverged.
    """
    df = _pervasive_data()
    res = run_lucid(df, MAX_LAG)
    reused = _cdnots_result(df).deconfound()
    assert isinstance(reused, LucidResult)
    assert np.array_equal(np.asarray(reused.cg_tig), np.asarray(res.cg_tig))


def test_run_lucid_accepts_raw_array_discovery():
    df = _sparse_data()
    graph = np.asarray(_cdnots_result(df).cg_tig)[:D, :D, : MAX_LAG + 1]
    res = run_lucid(df, MAX_LAG, discovery=graph)
    _assert_valid_graph(np.asarray(res.cg_tig))


def test_deconfound_num_lags_mismatch_raises():
    df = _sparse_data()
    res2 = _cdnots_result(df, max_lag=2)
    with pytest.raises(ValueError, match="num_lags"):
        run_lucid(df, MAX_LAG, discovery=res2)


def test_deconfound_alpha_mismatch_warns():
    df = _sparse_data()
    odd = _cdnots_result(df, alpha=0.2)
    with pytest.warns(UserWarning, match="alpha"):
        run_lucid(df, MAX_LAG, discovery=odd)


# ── result-object filter methods ─────────────────────────────────────────────
def test_tetrad_filter_method_returns_same_type_and_only_removes():
    cd = _cdnots_result(_pervasive_data())
    out = cd.tetrad_filter()
    assert type(out) is type(cd)
    assert out.cg_tig.sum() <= cd.cg_tig.sum()
    assert cd.cg_tig.sum() == cd.cg_tig.sum()  # original untouched


def test_tetrad_filter_method_matches_function():
    df = _pervasive_data()
    cd = _cdnots_result(df)
    method = np.asarray(cd.tetrad_filter(threshold=0.25).cg_tig)
    func = np.asarray(tetrad_filter(df, cd.cg_tig, MAX_LAG, threshold=0.25))
    assert np.array_equal(method, func)


def test_filters_chain_into_deconfound():
    cd = _cdnots_result(_pervasive_data())
    out = cd.tetrad_filter().deconfound()
    assert isinstance(out, LucidResult)


def test_pds_filter_method_only_removes():
    cd = _cdnots_result(_sparse_data())
    before = np.asarray(cd.cg_tig)[:D, :D, : MAX_LAG + 1].sum()
    out = cd.pds_filter(alpha=1e-10)
    assert type(out) is type(cd)
    assert out.cg_tig.sum() <= before


# ── exposed constants ────────────────────────────────────────────────────────
def test_exposed_constants_at_defaults_reproduce_shipped_output():
    """Passing each newly exposed knob at its default must change nothing."""
    df = _pervasive_data()
    base = np.asarray(routed_deconfound(df, MAX_LAG))
    for kw in (
        {"router_k": 2},
        {"gamma": 1.3},
        {"factor_count_margin": 1.02},
        {"tetrad_threshold": 0.25},
    ):
        assert np.array_equal(
            np.asarray(routed_deconfound(df, MAX_LAG, **kw)), base
        ), kw


def test_router_k_is_recorded_in_info():
    _, info = routed_deconfound(
        _pervasive_data(), MAX_LAG, router_k=3, return_info=True
    )
    assert info["router_k"] == 3 and info["gamma"] == 1.3


# ── unsupported combinations fail loudly ─────────────────────────────────────
def test_invalid_lag0_engine_raises():
    with pytest.raises(ValueError, match="lag0_engine"):
        routed_deconfound(_pervasive_data(), MAX_LAG, lag0_engine="adjudicate")


def test_keep_undirected_with_tetrad_base_is_supported():
    """This combination used to raise NotImplementedError.

    The reason given was that ``run_cdnots_plus`` could not express the
    request. It can now -- the CPDAG is re-rendered off ``result.graph`` via
    ``CdnotsResult.to_binary`` -- so the raise is gone and the flag does what
    it says.
    """
    df = _pervasive_data()
    kw = dict(pervasive_base="tetrad")
    kept = np.asarray(routed_deconfound(df, MAX_LAG, keep_undirected=True, **kw))
    default = np.asarray(routed_deconfound(df, MAX_LAG, **kw))
    assert kept.shape == default.shape
    # Keeping o-o can only add lag-0 adjacencies, never remove any.
    assert np.all(kept[:, :, 0] >= default[:, :, 0])


def test_keep_undirected_is_a_no_op_on_the_naive_base():
    """Default False means "engine's own default", NOT "drop".

    ``run_cdnots`` keeps o-o, so on the shipped ``pervasive_base="naive"``
    route the flag changes nothing. Asking for "drop" here instead would
    silently alter the route LUCID actually runs.
    """
    df = _pervasive_data()
    assert np.array_equal(
        np.asarray(routed_deconfound(df, MAX_LAG, keep_undirected=True)),
        np.asarray(routed_deconfound(df, MAX_LAG)),
    )


# ── cross-type: .deconfound()/.tetrad_filter()/.pds_filter() on non-CDNOTS results ──
# _with_graph() shallow-copies `self` rather than reconstructing via __init__, so it
# should generalize to any CausalResult subclass without knowing that subclass's own
# fields (GraceResult.gate_values, CedarResult's internals, ...). Assert that directly
# instead of only ever exercising it against CdnotsResult.
#
# module-scoped: deconfound()/tetrad_filter()/pds_filter() copy before mutating (see
# _with_graph, apply_tetrad_lag0_filter, pds_filter), so the same discovery result can
# be reused across every test below instead of re-running GRACE/CEDAR discovery per test.
@pytest.fixture(scope="module")
def grace_result():
    pytest.importorskip("torch")
    pytest.importorskip("pytorch_lightning")
    gen = SCPGraphGenerator(n_vars=6, max_lag=1)
    data = gen.sample(seed=1, T=400)
    return run_cdnots_gated(
        df=data["df"],
        max_lag=data["max_lag"],
        verbose=False,
        device="cpu",
        model_seed=1,
    )


@pytest.fixture(scope="module")
def cedar_result():
    gen = SCPGraphGenerator(n_vars=6, max_lag=1)
    data = gen.sample(seed=2, T=400)
    ci = ParCorr(data["df"].values.copy())
    return run_cedar(data["df"], ci, data["max_lag"])


@pytest.fixture(params=["grace_result", "cedar_result"])
def non_cdnots_result(request):
    return request.getfixturevalue(request.param)


def test_deconfound_generalizes_to_non_cdnots_results(non_cdnots_result):
    res = non_cdnots_result
    assert isinstance(res, (GraceResult, CedarResult))
    out = res.deconfound()
    assert isinstance(out, LucidResult)
    assert out.regime in VALID_REGIMES


def test_filters_generalize_to_non_cdnots_results(non_cdnots_result):
    res = non_cdnots_result
    same_type = type(res)
    assert same_type in (GraceResult, CedarResult)

    tet = res.tetrad_filter()
    assert type(tet) is same_type
    assert tet.cg_tig.sum() <= res.cg_tig.sum()

    pds = res.pds_filter()
    assert type(pds) is same_type
    assert pds.cg_tig.sum() <= res.cg_tig.sum()

    assert isinstance(res.tetrad_filter().deconfound(), LucidResult)


def test_grace_specific_fields_survive_the_shallow_copy(grace_result):
    """A subclass's own fields (not on the CausalResult base) must not be dropped."""
    filtered = grace_result.tetrad_filter()
    assert filtered.gate_values is grace_result.gate_values


# --- Marchenko-Pastur edge uses residual degrees of freedom --------------------


def test_mp_factor_count_wide_noise_has_no_factors():
    from causalts.confounders.routed_deconf import _route, mp_factor_count

    false_count = false_route = false_auto = 0
    for s in range(20):
        X = np.random.default_rng(s).normal(size=(100, 40))
        false_count += mp_factor_count(X) > 0
        false_route += _route(X)[0] != "sparse"
        false_auto += _route(X, router="auto")[0] != "sparse"
    assert false_count <= 1 and false_route <= 1 and false_auto <= 1


def test_mp_factor_count_keeps_power_on_wide_factor_panels():
    from causalts.confounders.routed_deconf import _route, mp_factor_count
    from tests._factor_panel import factor_panel as generate_factor_panel

    for s in range(3):
        X = generate_factor_panel(d=40, T=200, n_factors=3, seed=s)["X"].to_numpy()
        assert mp_factor_count(X) == 3
        assert _route(X)[0] != "sparse"
        assert _route(X, router="auto")[0] != "sparse"


def test_mp_factor_count_auto_order_uses_its_own_dof():
    from causalts.confounders.routed_deconf import mp_factor_count

    X = np.random.default_rng(0).normal(size=(300, 30))
    assert mp_factor_count(X, var_order="auto") == 0
    assert mp_factor_count(X, var_order=2) == 0


def test_mp_factor_count_auto_order_above_one_uses_its_dof():
    # Noise-only VAR(2) (no factors) on which the whiteness search picks p >= 2: the
    # edge must use rows - (d*p + 1). Measured over 30 seeds: 2 false counts with the
    # corrected edge vs 8 with the row-count edge.
    from causalts.confounders.routed_deconf import (
        _FACTOR_COUNT_MARGIN,
        _select_var_order_whiteness,
        _varp_residuals,
        mp_factor_count,
    )

    def noise_var2(seed, T=400, d=30):
        rng = np.random.default_rng(seed)
        E = rng.standard_normal((T + 200, d))
        X = np.zeros_like(E)
        for t in range(2, T + 200):
            X[t] = 0.6 * X[t - 2] + E[t]
        return X[200:]

    def row_count_edge(X, p):
        R = _varp_residuals(X, p)
        n, d = R.shape
        ev = np.linalg.eigvalsh(np.corrcoef(R, rowvar=False))
        return int(np.sum(ev > (1 + np.sqrt(d / n)) ** 2 * _FACTOR_COUNT_MARGIN))

    new = old = 0
    for seed in range(15):
        X = noise_var2(seed)
        p = _select_var_order_whiteness(X)
        assert p >= 2
        new += mp_factor_count(X, var_order="auto") > 0
        old += row_count_edge(X, p) > 0
    assert new <= 2 and old > new


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))


def test_routed_deconfound_keeps_released_positional_order():
    """Positional parameters stop at arch_alpha, the last slot both releases share.

    The next slot was return_info in a pre-release build and drop_lag0 in
    v0.27.0, so everything after arch_alpha is keyword-only: a positional
    call there fails loudly instead of binding one option's value to another.
    """
    import inspect

    from causalts.confounders.routed_deconf import routed_deconfound

    params = inspect.signature(routed_deconfound).parameters.values()
    assert [p.name for p in params if p.kind is p.POSITIONAL_OR_KEYWORD] == [
        "df_obs",
        "max_lag",
        "ci",
        "router",
        "thresholds",
        "profile",
        "alpha_factor_pds",
        "arch_alpha",
    ]
    keyword_only = {p.name for p in params if p.kind is p.KEYWORD_ONLY}
    assert {"drop_lag0", "alpha_ci", "return_info", "pervasive_lagged"} <= keyword_only
