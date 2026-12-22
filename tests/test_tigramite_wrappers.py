# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for the tigramite wrappers in ``causalts.tigramite_discovery``.

Covers the string-graph converter, the CI-test factory, ``CITestAdapter``
(a causal-ts CI test driving PCMCI) and the ``run_*`` wrappers on a small
series with a planted lag-1 chain X0 -> X1 -> X2.
"""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("tigramite")

from causalts import tigramite_discovery as td  # noqa: E402
from causalts import tigramite_result as _tr  # noqa: E402
from causalts.ci_tests import ParCorr  # noqa: E402


def _chain(T=300, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((T, 3))
    for t in range(1, T):
        x[t, 1] += 0.8 * x[t - 1, 0]
        x[t, 2] += 0.8 * x[t - 1, 1]
    return pd.DataFrame(x, columns=["X0", "X1", "X2"])


@pytest.fixture(scope="module")
def chain():
    return _chain()


def _cross_edges(G):
    return {(int(i), int(j), int(k)) for i, j, k in zip(*np.nonzero(G)) if i != j}


# ---------------------------------------------------------------------------
# tigramite_graph_to_binary
# ---------------------------------------------------------------------------


def _marks(entries, d=3, tau=2):
    g = np.full((d, d, tau + 1), "", dtype="<U3")
    for (i, j, k), m in entries.items():
        g[i, j, k] = m
    return g


def test_graph_to_binary_directed_and_partial_marks():
    g = _marks(
        {
            (0, 1, 1): "-->",
            (1, 2, 0): "o->",
            (2, 0, 0): "<--",  # lag 0: renders 0 -> 2
            (2, 1, 2): "<-o",  # lag 2: time order fixes 2(t-2) -> 1(t)
            (0, 2, 1): "<->",  # latent confounder: never an edge
        }
    )
    G = td.tigramite_graph_to_binary(g)
    assert G.dtype == np.int8 and G.shape == (3, 3, 3)
    assert {(int(i), int(j), int(k)) for i, j, k in zip(*np.nonzero(G))} == {
        (0, 1, 1),
        (1, 2, 0),
        (0, 2, 0),
        (2, 1, 2),
    }


def test_graph_to_binary_undirected_and_conflict_policies():
    g = _marks({(0, 1, 0): "o-o", (1, 0, 0): "o-o", (1, 2, 0): "x-x", (0, 2, 1): "o-o"})
    # Default: lag-0 o-o / x-x dropped; a lagged o-o is time-oriented.
    assert _cross_edges(td.tigramite_graph_to_binary(g)) == {(0, 2, 1)}
    G = td.tigramite_graph_to_binary(g, undirected="bidirected")
    assert _cross_edges(G) == {(0, 1, 0), (1, 0, 0), (0, 2, 1)}
    G = td.tigramite_graph_to_binary(g, conflict="bidirected")
    assert _cross_edges(G) == {(1, 2, 0), (2, 1, 0), (0, 2, 1)}


def test_graph_to_binary_accepts_bytes_marks():
    g = _marks({(0, 1, 1): "-->"}).astype("S3")
    assert _cross_edges(td.tigramite_graph_to_binary(g)) == {(0, 1, 1)}


def test_graph_to_binary_thresholds_on_p_matrix():
    g = _marks({(0, 1, 1): "-->", (1, 2, 1): "<--", (2, 0, 1): "o-o"})
    p = np.full(g.shape, 0.5)
    p[0, 1, 1] = 0.001
    G = td.tigramite_graph_to_binary(g, p_matrix=p, alpha_level=0.05)
    assert _cross_edges(G) == {(0, 1, 1)}
    # Without alpha_level the p_matrix is ignored.
    assert len(_cross_edges(td.tigramite_graph_to_binary(g, p_matrix=p))) == 3


@pytest.mark.parametrize("kw", [{"undirected": "keep"}, {"conflict": "keep"}])
def test_graph_to_binary_rejects_unknown_policies(kw):
    with pytest.raises(ValueError, match="must be 'drop' or 'bidirected'"):
        td.tigramite_graph_to_binary(_marks({}), **kw)


# ---------------------------------------------------------------------------
# CI-test factory and availability
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name, cls, module",
    [
        ("tigramite:parcorr", "ParCorr", "parcorr"),
        ("Tigramite:CMIknn", "CMIknn", "cmiknn"),
        ("gpdc", "GPDC", "gpdc"),
        ("tigramite:gpdc", "GPDC", "gpdc"),
        ("robust-parcorr", "RobustParCorr", "robust_parcorr"),
        ("parcorr_mult", "ParCorrMult", "parcorr_mult"),
        ("tigramite:cmiknn_mixed", "CMIknnMixed", "cmiknn_mixed"),
        ("tigramite:cmiknn-mixed", "CMIknnMixed", "cmiknn_mixed"),
        ("tigramite:gsquared", "Gsquared", "gsquared"),
    ],
)
def test_make_tigramite_ci_test_builds_named_tests(name, cls, module):
    pytest.importorskip(f"tigramite.independence_tests.{module}")
    test = td._make_tigramite_ci_test(name)
    assert type(test).__name__ == cls


@pytest.mark.parametrize(
    "name, cls",
    [
        ("parcorr", "ParCorr"),
        ("parcorr-gpu", "ParCorr"),
        ("cmiknn", "CMIknn"),
        ("cmiknn-gpu", "CMIknn"),
        ("cmiknn-mixed", "CMIknnMixed"),
        ("gsquared", "CausalLearnGsq"),
        ("kci", "KCI"),
    ],
)
def test_make_tigramite_ci_test_registry_names_build_causalts_tests(chain, name, cls):
    test = td._make_tigramite_ci_test(name, chain)
    assert isinstance(test, td.CITestAdapter)
    assert type(test._gpu_test).__name__ == cls


def test_resolve_pcmci_ci_test_namespace():
    from causalts.tigramite_result import is_tigramite_ci_test, resolve_pcmci_ci_test

    assert resolve_pcmci_ci_test("parcorr") == ("causal-ts", "parcorr")
    assert resolve_pcmci_ci_test("cmiknn-mixed-gpu") == ("causal-ts", "cmiknn-mixed")
    assert resolve_pcmci_ci_test(" TIGRAMITE:robust-parcorr") == (
        "tigramite",
        "robust_parcorr",
    )
    assert resolve_pcmci_ci_test("gpdc_torch") == ("tigramite", "gpdc_torch")
    assert is_tigramite_ci_test("tigramite:parcorr")
    assert not is_tigramite_ci_test("parcorr")
    assert not is_tigramite_ci_test("no-such-test")
    with pytest.raises(ValueError, match="Unknown tigramite CI test"):
        resolve_pcmci_ci_test("tigramite:kci")
    with pytest.raises(ValueError, match="Unknown CI test"):
        resolve_pcmci_ci_test("hsic")
    # a case variant of a causal-ts name never falls through to tigramite's
    for variant in ("Parcorr", "PARCORR", "CMIknn", "ParCorr-GPU", "cmiknn_mixed"):
        with pytest.raises(ValueError, match="causal-ts names are lower case"):
            resolve_pcmci_ci_test(variant)
        assert not is_tigramite_ci_test(variant)
    assert resolve_pcmci_ci_test("GPDC") == ("tigramite", "gpdc")
    # the tigramite: hint only names tests tigramite has
    with pytest.raises(ValueError, match="tigramite:parcorr"):
        resolve_pcmci_ci_test("Parcorr")
    with pytest.raises(ValueError, match="'cmiknn-mixed'"):
        resolve_pcmci_ci_test("CMIknn_Mixed")
    # ... and only ones the wrappers can run (cmiknn_mixed needs a data-type
    # mask they do not pass)
    for name in ("KCI", "cmiknn_mixed", "CMIknn_Mixed_GPU"):
        with pytest.raises(ValueError) as err:
            resolve_pcmci_ci_test(name)
        assert "tigramite:" not in str(err.value), name
    assert _tr.tigramite_alternative("cmiknn") == "tigramite:cmiknn"
    assert _tr.tigramite_alternative("cmiknn-mixed") is None


def test_default_pcmci_on_gappy_data_with_fdr_points_to_tigramite_parcorr():
    """The default is the causal-ts parcorr, which abstains on untestable
    queries, so FDR on gappy data raises; tigramite:parcorr keeps the old run."""
    pytest.importorskip("tigramite")
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.standard_normal((200, 3)), columns=list("abc"))
    df.iloc[5:15, 1] = np.nan
    kw = dict(tau_max=1, impute="pairwise_complete", fdr_method="fdr_bh")
    with pytest.raises(ValueError, match="tigramite:parcorr"):
        td.run_pcmci(df, **kw)
    td.run_pcmci(df, ci_test="tigramite:parcorr", **kw)


def test_tigramite_only_ci_kwargs_on_a_causal_ts_test_raise():
    """Options written for tigramite's ParCorr must not be dropped silently now
    that the default is the causal-ts parcorr."""
    pytest.importorskip("tigramite")
    df = pd.DataFrame(np.random.default_rng(0).standard_normal((120, 3)))
    for ci_test in (None, "parcorr"):
        with pytest.raises(ValueError, match="tigramite:parcorr"):
            td._make_tigramite_ci_test(ci_test, df, None, significance="shuffle_test")
    with pytest.raises(ValueError, match="not options of the causal-ts"):
        _tr.run_tigramite_algorithm(
            "pcmciplus", df, max_lag=1, ci_kwargs={"significance": "shuffle_test"}
        )
    # options the test does take still pass
    td._make_tigramite_ci_test("parcorr", df, None, method="ols")


def test_make_tigramite_ci_test_forwards_kwargs_and_passes_objects_through():
    t = td._make_tigramite_ci_test("tigramite:parcorr", significance="shuffle_test")
    assert t.significance == "shuffle_test"
    assert td._make_tigramite_ci_test(t) is t
    wrapped = td._make_tigramite_ci_test(ParCorr(np.zeros((2, 2))))
    assert isinstance(wrapped, td.CITestAdapter)
    assert wrapped.measure == "gpu_ParCorr"
    with pytest.raises(ValueError, match="Unknown CI test"):
        td._make_tigramite_ci_test("hsic")


def test_wrappers_require_tigramite(monkeypatch, chain):
    assert td.tigramite_available()
    monkeypatch.setattr(td, "tigramite_available", lambda: False)
    with pytest.raises(ImportError, match="PCMCI\\+ requires tigramite"):
        td.run_pcmciplus(chain, tau_max=1)


# ---------------------------------------------------------------------------
# CITestAdapter
# ---------------------------------------------------------------------------


def _adapter(df):
    from tigramite.data_processing import DataFrame as TigDF

    a = td.CITestAdapter(ParCorr(np.zeros((2, 2))))
    a.set_dataframe(TigDF(df.to_numpy(), var_names=list(df.columns)))
    return a


def test_adapter_pvalues_match_tigramite_parcorr(chain):
    from tigramite.data_processing import DataFrame as TigDF
    from tigramite.independence_tests.parcorr import ParCorr

    a = _adapter(chain)
    ref = ParCorr()
    ref.set_dataframe(TigDF(chain.to_numpy()))
    for X, Y, Z in [
        ([(0, -1)], [(1, 0)], None),  # dependent
        ([(0, -2)], [(2, 0)], [(1, -1)]),  # independent given the mediator
        ([(2, -1)], [(0, 0)], [(0, -1)]),
    ]:
        val, pval = a.run_test(X, Y, Z, tau_max=2)
        rval, rp = ref.run_test(X, Y, Z, tau_max=2)
        assert val == pytest.approx(rval, abs=1e-6)
        assert pval == pytest.approx(rp, rel=1e-3, abs=1e-8)
    assert a.n_tests == 3
    val, pval, dep = a.run_test([(0, -1)], [(1, 0)], alpha_or_thres=0.05)
    assert dep and pval < 1e-10


def test_adapter_get_array_cutoffs(chain):
    a = _adapter(chain)
    T = len(chain)
    arr, xyz, XYZ, *_ = a._get_array([(0, -1)], [(1, 0)], [(2, -2)], tau_max=3)
    assert arr.shape == (3, T - 6) and xyz.tolist() == [0, 1, 2]
    assert XYZ == ([0], [1], [2])
    # Row 0 is X0 lagged by one relative to row 1 (X1 at t).
    np.testing.assert_array_equal(arr[0], chain["X0"].to_numpy()[5 : T - 1])
    arr, *_ = a._get_array([(0, -1)], [(1, 0)], cut_off="max_lag")
    assert arr.shape == (2, T - 1)
    arr, xyz, XYZ, *_ = a._get_array([(0, -1)], [(1, 0)], tau_max=2, cut_off="other")
    assert arr.shape == (2, T - 2) and XYZ[2] is None


def test_adapter_run_test_raw_and_stubs(chain):
    a = _adapter(chain)
    x = chain[["X0"]].to_numpy()[:-1]
    y = chain[["X1"]].to_numpy()[1:]
    z = chain[["X2"]].to_numpy()[:-1]
    v1, p1 = a.run_test_raw(x, y)
    v2, p2 = a.run_test_raw(x, y, z)
    assert p1 < 1e-10 and p2 < 1e-10 and v1 > 0.4
    assert a.get_analytic_significance(v2, 10, 3) == p2
    assert a.get_shuffle_significance(None, None, v2) == p2
    assert a.get_confidence([(0, -1)], [(1, 0)]) is None
    from tigramite.independence_tests.parcorr import ParCorr

    ref = ParCorr()
    ref.set_dataframe(a.dataframe)
    for parents in ([(0, -1)], [(0, -1), (2, -2)]):
        assert a.get_model_selection_criterion(
            1, parents, tau_max=2
        ) == ref.get_model_selection_criterion(1, parents, tau_max=2)
    arr = np.ones((2, 3))
    assert a._get_array_hash(arr, np.array([0, 1]), None) == a._get_array_hash(
        arr.copy(), np.array([0, 1]), None
    )
    assert a.save_incremental_cache("k", "h", 0.1, 0.2) is None


def test_adapter_requires_a_dataframe_and_defaults_before_any_test():
    a = td.CITestAdapter(ParCorr(np.zeros((2, 2))))
    assert a.get_analytic_significance(0.0, 10, 2) == 0.0
    assert a.get_shuffle_significance(None, None, 0.0) == 0.0
    with pytest.raises(RuntimeError, match="dataframe not set"):
        a._get_array([(0, -1)], [(1, 0)])


def test_adapter_extract_data_handles_arrays_and_unknown_values():
    class _DF:
        def __init__(self, values):
            self.values = values

    a = td.CITestAdapter(ParCorr(np.zeros((2, 2))))
    arr = np.arange(6.0).reshape(3, 2)
    assert a._extract_data(_DF({0: arr})) is arr
    assert a._extract_data(_DF(arr)) is arr
    assert a._extract_data(_DF([1, 2])) is None


# ---------------------------------------------------------------------------
# run_* wrappers
# ---------------------------------------------------------------------------


def test_run_pcmciplus_recovers_the_chain(chain):
    G, info = td.run_pcmciplus(chain, tau_max=2, pc_alpha=0.01)
    assert G.shape == (3, 3, 3) and G.dtype == np.int8
    assert _cross_edges(G) == {(0, 1, 1), (1, 2, 1)}
    assert info["method"] == "pcmciplus"
    assert info["p_matrix"].shape == info["val_matrix"].shape == (3, 3, 3)
    assert info["graph_raw"][0, 1, 1] == "-->"
    assert isinstance(info["ambiguous_triples"], list)


def test_run_pcmciplus_orients_a_contemporaneous_collider():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((400, 3))
    x[:, 2] += 0.8 * x[:, 0] + 0.8 * x[:, 1]  # X0 -> X2 <- X1 at lag 0
    df = pd.DataFrame(x, columns=["a", "b", "c"])
    G, info = td.run_pcmciplus(df, tau_max=1, pc_alpha=0.01)
    assert _cross_edges(G) == {(0, 2, 0), (1, 2, 0)}
    assert info["graph_raw"][2, 0, 0] == "<--"


def test_run_pcmci_with_the_adapter_matches_tigramite_parcorr(chain):
    kw = dict(tau_max=2, alpha_level=0.01)
    G_ref, info_ref = td.run_pcmci(chain, ci_test="parcorr", **kw)
    G_gpu, info_gpu = td.run_pcmci(chain, ci_test=ParCorr(np.zeros((2, 2))), **kw)
    assert _cross_edges(G_ref) == _cross_edges(G_gpu) == {(0, 1, 1), (1, 2, 1)}
    # Same statistic; conditioning sets can differ slightly between the runs.
    np.testing.assert_allclose(
        info_gpu["val_matrix"], info_ref["val_matrix"], atol=0.02
    )
    assert info_ref["method"] == "pcmci" and info_ref["alpha_level"] == 0.01


def test_run_pcmci_alpha_level_thresholds_the_graph(chain):
    G, info = td.run_pcmci(chain, tau_max=2, tau_min=1, alpha_level=1e-300)
    assert G.sum() == 0
    assert info["p_matrix"][0, 1, 1] < 1e-10


def test_run_lpcmci_recovers_the_chain_and_counts_marks(chain):
    G, info = td.run_lpcmci(chain, tau_max=1, pc_alpha=0.01)
    assert {(0, 1, 1), (1, 2, 1)} <= _cross_edges(G)
    assert info["method"] == "lpcmci"
    raw = info["graph_raw"]
    assert sum(info["edge_types"].values()) == int((raw != "").sum())


def test_run_rpcmci_finds_regime_specific_links():
    # tigramite.rpcmci imports pywraplp; it fails to load if highspy loaded first
    try:
        from ortools.linear_solver import pywraplp  # noqa: F401
    except ImportError as err:
        pytest.skip(f"ortools unavailable: {err}")
    rng = np.random.default_rng(0)
    T = 300
    x = rng.standard_normal((T, 2))
    regime = (np.arange(T) // 75) % 2  # four blocks, alternating
    for t in range(1, T):
        coef = 0.9 if regime[t] == 0 else 0.0
        x[t, 1] += coef * x[t - 1, 0]
    df = pd.DataFrame(x, columns=["a", "b"])
    G, info = td.run_rpcmci(
        df,
        tau_max=1,
        num_regimes=2,
        max_transitions=4,
        num_iterations=10,
        max_anneal=3,
        n_jobs=1,
        seed=0,
    )
    assert G.shape == (2, 2, 2)
    assert info["regime_labels"].shape == (T,)
    assert set(info["regime_graphs"]) == {0, 1}
    # The union graph has the switching edge, found in one regime only.
    assert G[0, 1, 1] == 1
    assert sum(g[0, 1, 1] for g in info["regime_graphs"].values()) == 1
    labels = info["regime_labels"]
    # Regime ids are arbitrary; the labelling matches the truth up to a swap.
    assert max(np.mean(labels == regime), np.mean(labels != regime)) > 0.9


def test_run_rpcmci_raises_when_no_annealing_converges(monkeypatch, chain):
    # tigramite.rpcmci imports pywraplp; it fails to load if highspy loaded first
    try:
        from ortools.linear_solver import pywraplp  # noqa: F401
    except ImportError as err:
        pytest.skip(f"ortools unavailable: {err}")
    import tigramite.rpcmci

    monkeypatch.setattr(tigramite.rpcmci.RPCMCI, "run_rpcmci", lambda self, **kw: None)
    with pytest.raises(RuntimeError, match="no annealings converged"):
        td.run_rpcmci(chain, tau_max=1)


@pytest.mark.parametrize(
    "ci_test, hint",
    [
        ("parcorr", "tigramite:parcorr"),
        ("cmiknn-gpu", "tigramite:cmiknn"),
        ("kci", "tigramite:parcorr"),
        (ParCorr(np.zeros((4, 2))), "tigramite:parcorr"),
    ],
)
def test_run_rpcmci_refuses_causalts_tests(chain, ci_test, hint):
    """Causal-ts tests do not apply RPCMCI's per-regime masks."""
    try:
        from ortools.linear_solver import pywraplp  # noqa: F401
    except ImportError as err:
        pytest.skip(f"ortools unavailable: {err}")
    with pytest.raises(ValueError, match=f"sample masks; use .*{hint}"):
        td.run_rpcmci(chain, tau_max=1, ci_test=ci_test)


def _alpha_chain(T=400, seed=0):
    rng = np.random.default_rng(seed)
    x = np.zeros((T, 4))
    for t in range(1, T):
        e = rng.standard_normal(4)
        x[t, 0] = 0.5 * x[t - 1, 0] + e[0]
        x[t, 1] = 0.4 * x[t - 1, 1] + 0.5 * x[t - 1, 0] + e[1]
        x[t, 2] = 0.3 * x[t - 1, 2] + 0.3 * x[t - 1, 1] + e[2]
        x[t, 3] = 0.5 * x[t - 1, 3] + e[3]
    return pd.DataFrame(x, columns=list("abcd"))


@pytest.mark.parametrize("wrapper", ["run_pcmciplus", "run_pcmci"])
def test_parcorr_selects_pc_alpha_like_tigramite_parcorr(wrapper):
    """With pc_alpha a list, the adapter scores each level with tigramite
    ParCorr's criterion, so the order of the list does not matter and the
    graph is tigramite ParCorr's."""
    df = _alpha_chain()
    fn = getattr(td, wrapper)
    graphs = {
        (name, tuple(grid)): fn(df, tau_max=2, ci_test=name, pc_alpha=grid)[0]
        for name in ("parcorr", "tigramite:parcorr")
        for grid in ([0.001, 0.2], [0.2, 0.001])
    }
    ref = graphs[("tigramite:parcorr", (0.001, 0.2))]
    for g in graphs.values():
        np.testing.assert_array_equal(g, ref)


@pytest.mark.parametrize(
    "call, expected",
    [
        (lambda df: td.run_pcmciplus(df, 1, ci_test="dfcit", pc_alpha=0.001), 0.001),
        (
            lambda df: td.run_pcmci(
                df, 1, ci_test="dfcit", pc_alpha=0.2, alpha_level=0.01
            ),
            0.01,
        ),
        (lambda df: td.run_lpcmci(df, 1, ci_test="dfcit", pc_alpha=0.02), 0.02),
        (
            lambda df: td.run_tigramite(
                df, method="pcalg", tau_max=1, ci_test="dfcit", alpha_level=0.05
            ),
            0.01,
        ),
        (
            lambda df: td.run_pcmciplus(
                df, 1, ci_test="dfcit", pc_alpha=0.001, ci_kwargs={"alpha": 0.03}
            ),
            0.03,
        ),
        (
            lambda df: _tr.run_tigramite_algorithm(
                "pcmciplus", df, 1, ci_test="dfcit", alpha=0.001
            ),
            0.001,
        ),
    ],
)
def test_dfcit_by_name_gets_the_runs_smallest_level(monkeypatch, call, expected):
    """dfcit sizes its shuffle null from alpha: direct wrappers forward the
    smallest level they test at, as run_tigramite_algorithm does."""
    import causalts.ci_tests as cts

    seen = []
    real = cts.create_ci_test

    def spy(name, data, **kw):
        seen.append(kw.get("alpha"))
        return real(name, data, **kw)

    monkeypatch.setattr(cts, "create_ci_test", spy)
    call(_chain(T=60))
    assert seen == [expected]


def test_a_test_registered_over_dfcit_gets_no_alpha():
    """Level sizing is for the built-in DFCIT: an override whose constructor
    takes only data is built as is, by the wrappers and the CLI helper."""
    from causalts import ci_tests
    from causalts.ci_tests import register_ci_test
    from causalts.cli import _make_ci_test

    built = []

    class OnlyData(ParCorr):
        def __init__(self, data):
            built.append(1)
            super().__init__(data, device="cpu")

    assert _tr.ci_kwargs_for_level("dfcit", None, 0.01) == {"alpha": 0.01}
    register_ci_test("dfcit", override=True)(OnlyData)
    try:
        assert _tr.ci_kwargs_for_level("dfcit", None, 0.01) == {}
        td.run_pcmciplus(_chain(T=100), 1, ci_test="dfcit", pc_alpha=0.001)
        _tr.run_tigramite_algorithm("pcmci", _chain(T=100), 1, ci_test="dfcit")
        assert len(built) == 2
        assert isinstance(
            _make_ci_test("dfcit", np.zeros((4, 2)), None, alpha=0.01), OnlyData
        )
    finally:
        ci_tests._REGISTRY.pop("dfcit", None)


@pytest.mark.parametrize(
    "wrapper, kw, expected",
    [
        ("run_pcmciplus", {"pc_alpha": 0.001}, 0.001),
        ("run_pcmci", {"pc_alpha": 0.2, "alpha_level": 0.01}, 0.01),
        ("run_pcmciplus", {"pc_alpha": 0.001, "ci_kwargs": {"alpha": 0.03}}, 0.03),
    ],
)
def test_mi_pooled_dfcit_gets_the_runs_smallest_level(
    monkeypatch, wrapper, kw, expected
):
    """impute="mi" sizes the pooled dfcit by the run's level too."""
    import causalts.ci_tests as cts

    seen = []

    class Built(Exception):
        pass

    def spy(name, data, **ci_kw):
        seen.append(ci_kw.get("alpha"))
        raise Built

    monkeypatch.setattr(cts, "create_ci_test", spy)
    df = _chain(T=60)
    df = df.mask(np.random.default_rng(0).random(df.shape) < 0.05)
    with pytest.raises(Built):
        getattr(td, wrapper)(df, 1, ci_test="dfcit", impute="mi", **kw)
    assert seen == [expected]


def test_mi_pools_a_test_registered_over_parcorr(monkeypatch):
    """impute="mi" builds a causal-ts name through the registry, so an
    override of "parcorr" is the test pooled (tigramite's ParCorr still
    runs as the built-in ParCorr)."""
    from causalts import ci_tests
    from causalts.ci_tests import register_ci_test

    used = []

    class Mine(ParCorr):
        def __call__(self, *a, **k):
            used.append(type(self).__name__)
            return super().__call__(*a, **k)

        def batch_test(self, *a, **k):
            used.append(type(self).__name__)
            return super().batch_test(*a, **k)

    df = _chain(T=200)
    df = df.mask(np.random.default_rng(0).random(df.shape) < 0.05)
    kw = dict(tau_max=1, impute="mi", impute_kwargs={"m": 2, "seed": 0})
    try:
        register_ci_test("parcorr", override=True)(Mine)
        td.run_pcmciplus(df, ci_test="parcorr", **kw)
        assert used and set(used) == {"Mine"}
        used.clear()
        td.run_pcmciplus(df, **kw)  # the default is "parcorr"
        assert used and set(used) == {"Mine"}
        used.clear()
        td.run_pcmciplus(df, ci_test="tigramite:parcorr", **kw)
        assert not used
    finally:
        ci_tests._REGISTRY.pop("parcorr", None)


def test_provenance_tells_user_classes_from_built_ins(chain):
    """A class from outside causal-ts, or one registered over a built-in name,
    is reported as "user" with its class; built-ins and aliases as causal-ts."""
    from causalts import ci_tests
    from causalts.ci_tests import register_ci_test

    class Mine(ParCorr):
        pass

    def prov(ci_test):
        _, info = td.run_pcmciplus(chain, tau_max=1, ci_test=ci_test)
        rec = dict(info["ci_test"])
        rec.pop("execution", None)
        return rec

    assert prov("parcorr") == {"provider": "causal-ts", "name": "parcorr"}
    assert prov("parcorr-gpu") == {"provider": "causal-ts", "name": "parcorr"}
    assert prov(ParCorr(chain.to_numpy())) == {
        "provider": "causal-ts",
        "name": "ParCorr",
    }
    assert prov("tigramite:parcorr") == {"provider": "tigramite", "name": "ParCorr"}
    cls = f"{Mine.__module__}.{Mine.__qualname__}"
    assert prov(Mine(chain.to_numpy())) == {
        "provider": "user",
        "name": "Mine",
        "class": cls,
    }
    register_ci_test("parcorr", override=True)(Mine)
    try:
        assert prov("parcorr") == {"provider": "user", "name": "parcorr", "class": cls}
    finally:
        ci_tests._REGISTRY.pop("parcorr", None)


@pytest.mark.parametrize("pc_alpha", [None, [0.01, 0.05]])
def test_auto_pc_alpha_with_a_parcorr_override(chain, pc_alpha):
    """A ParCorr subclass registered over "parcorr" (the default) gets
    tigramite ParCorr's criterion, as ParCorr does."""
    from causalts import ci_tests
    from causalts.ci_tests import register_ci_test

    class Mine(ParCorr):
        pass

    G_ref, _ = td.run_pcmciplus(chain, tau_max=1, pc_alpha=pc_alpha)
    register_ci_test("parcorr", override=True)(Mine)
    try:
        G, info = td.run_pcmciplus(chain, tau_max=1, pc_alpha=pc_alpha)
        np.testing.assert_array_equal(G, G_ref)
        G, _ = td.run_pcmciplus(
            chain, tau_max=1, pc_alpha=pc_alpha, ci_test=Mine(chain.to_numpy())
        )
        np.testing.assert_array_equal(G, G_ref)
    finally:
        ci_tests._REGISTRY.pop("parcorr", None)


def test_auto_pc_alpha_refuses_tests_without_a_criterion(chain):
    with pytest.raises(ValueError, match="ci_test='tigramite:cmiknn' or a single"):
        td.run_pcmciplus(
            chain,
            tau_max=1,
            ci_test="cmiknn",
            pc_alpha=[0.01, 0.05],
            ci_kwargs={"sig_samples": 20},
        )
    with pytest.raises(ValueError, match="pass a single pc_alpha"):
        td.run_pcmciplus(chain, tau_max=1, ci_test="raft", pc_alpha=None)


@pytest.mark.parametrize("method", ["pcmciplus", "PCMCI", "lpcmci"])
def test_run_tigramite_delegates_to_the_wrappers(chain, method):
    G, info = td.run_tigramite(chain, method=method, tau_max=1)
    assert info["method"] == method.lower()
    assert {(0, 1, 1), (1, 2, 1)} <= _cross_edges(G)


@pytest.mark.parametrize("method", ["pcalg", "fullci", "bivci"])
def test_run_tigramite_generic_methods(chain, method):
    G, info = td.run_tigramite(chain, method=method, tau_max=1)
    assert G.shape == (3, 3, 2) and info["method"] == method
    assert {(0, 1, 1), (1, 2, 1)} <= _cross_edges(G)


def test_bivci_keeps_the_indirect_link_that_fullci_conditions_away(chain):
    # X0(t-2) -> X1(t-1) -> X2(t): the bivariate test sees X0 -> X2 at lag 2,
    # full CI conditions on X1(t-1) and drops it.
    G_biv, _ = td.run_tigramite(chain, method="bivci", tau_max=2)
    G_full, _ = td.run_tigramite(chain, method="fullci", tau_max=2)
    assert (0, 2, 2) in _cross_edges(G_biv)
    assert (0, 2, 2) not in _cross_edges(G_full)


def test_run_tigramite_without_a_graph_thresholds_the_p_matrix(monkeypatch, chain):
    from tigramite.pcmci import PCMCI

    p = np.full((3, 3, 2), 0.9)
    p[0, 1, 1] = p[1, 1, 0] = 0.001  # the lag-0 self entry must be cleared
    monkeypatch.setattr(
        PCMCI,
        "run_fullci",
        lambda self, **kw: {"p_matrix": p, "val_matrix": np.zeros_like(p)},
    )
    G, info = td.run_tigramite(chain, method="fullci", tau_max=1)
    assert {(int(i), int(j), int(k)) for i, j, k in zip(*np.nonzero(G))} == {(0, 1, 1)}
    assert info["graph_raw"] is None


def test_run_tigramite_rejects_unknown_methods(chain):
    with pytest.raises(ValueError, match="Unknown method"):
        td.run_tigramite(chain, method="granger")


# ---------------------------------------------------------------------------
# selected_links -> link_assumptions (#146)
# ---------------------------------------------------------------------------


def test_run_pcmciplus_accepts_link_assumptions():
    # Issue #146 example: the "o?o at lag 0" assumptions run cleanly.
    df = pd.DataFrame(
        np.random.default_rng(0).normal(size=(300, 2)), columns=["a", "b"]
    )
    old = {0: [(1, 0), (0, -1)], 1: [(0, 0), (1, -1)]}
    link_assumptions = {
        j: {k: ("o?o" if k[1] == 0 else "-?>") for k in links}
        for j, links in old.items()
    }
    G, _ = td.run_pcmciplus(df, tau_max=1, link_assumptions=link_assumptions)
    assert G.shape == (2, 2, 2)


def test_run_pcmciplus_link_assumptions_restricts_links(chain):
    # Links missing from link_assumptions are assumed absent by tigramite,
    # so only the allowed self-lags can appear and no cross edge survives.
    link_assumptions = {j: {(j, -1): "-?>"} for j in range(3)}
    G, _ = td.run_pcmciplus(chain, tau_max=1, link_assumptions=link_assumptions)
    assert _cross_edges(G) == set()


def test_run_pcmci_link_assumptions_restricts_links(chain):
    link_assumptions = {j: {(j, -1): "-?>"} for j in range(3)}
    G, _ = td.run_pcmci(chain, tau_max=1, link_assumptions=link_assumptions)
    assert _cross_edges(G) == set()


@pytest.mark.parametrize(
    "fn", [td.run_pcmciplus, td.run_pcmci], ids=["pcmciplus", "pcmci"]
)
def test_selected_links_raises_and_points_to_link_assumptions(fn, chain):
    selected = {0: [(0, -1)], 1: [(0, -1), (1, -1)]}
    with pytest.raises(ValueError, match="link_assumptions"):
        fn(chain, tau_max=1, selected_links=selected)
    # Passing both arguments still raises for selected_links.
    with pytest.raises(ValueError, match="link_assumptions"):
        fn(
            chain,
            tau_max=1,
            selected_links=selected,
            link_assumptions={0: {(0, -1): "-?>"}},
        )


# ---------------------------------------------------------------------------
# TigramiteResult (return_result=True) and the named runners
# ---------------------------------------------------------------------------

_WRAPPERS = {
    "pcmci": td.run_pcmci,
    "pcmciplus": td.run_pcmciplus,
    "lpcmci": td.run_lpcmci,
}


@pytest.mark.parametrize("method", list(_WRAPPERS))
def test_return_result_matches_the_tuple(chain, method):
    import matplotlib

    matplotlib.use("Agg")
    from causalts.result import CausalResult
    from causalts.tigramite_result import TigramiteResult

    fn = _WRAPPERS[method]
    out = fn(chain, tau_max=1, return_result=False)
    assert isinstance(out, tuple) and len(out) == 2
    G, info = out
    res = fn(chain, tau_max=1, return_result=True)
    assert isinstance(res, TigramiteResult) and isinstance(res, CausalResult)
    np.testing.assert_array_equal(res.cg_tig, G)
    np.testing.assert_array_equal(res.to_marks(), info["graph_raw"])
    # the result's p-values are NaN outside its search domain (the tuple's
    # are the backend's raw matrix); equal everywhere else
    dom = res.search_domain_mask
    assert np.isnan(res.p_matrix[~dom]).all()
    np.testing.assert_array_equal(res.p_matrix[dom], info["p_matrix"][dom])
    np.testing.assert_array_equal(res.val_matrix, info["val_matrix"])
    assert res.var_names == ["X0", "X1", "X2"] and res.method == method
    fig = res.plot()
    assert fig is not None
    import matplotlib.pyplot as plt

    plt.close("all")


def test_result_keeps_unoriented_marks_out_of_cg_tig():
    # Two copies of one noise series: an unorientable lag-0 link (o-o) that
    # the binary graph leaves out and the marks keep.
    rng = np.random.default_rng(0)
    x = rng.standard_normal(300)
    df = pd.DataFrame({"a": x, "b": x + 0.1 * rng.standard_normal(300)})
    res = td.run_pcmciplus(df, tau_max=1, return_result=True)
    assert res.to_marks()[0, 1, 0] == "o-o"
    assert res.cg_tig[0, 1, 0] == res.cg_tig[1, 0, 0] == 0
    assert res.to_binary(undirected="bidirected")[0, 1, 0] == 1
    # The bridge must not read cg_tig (o-o dropped) as a DAG.
    assert res.bridge_policy == "refuse"
    with pytest.raises(ValueError, match="unresolved"):
        res.estimate_effect("a", "b", treatment_lag=1)
    res.bridge_policy = "drop_unresolved"
    np.testing.assert_array_equal(res._bridge_graph(res.cg_tig), res.cg_tig)


def test_lpcmci_result_refuses_to_bridge_a_possible_cause():
    # o-> is a directed 1 in cg_tig, but only a possible cause: unresolved.
    from causalts.tigramite_result import TigramiteResult

    df = _chain(T=50)
    g = _marks({(0, 1, 1): "o->", (1, 2, 1): "-->"})
    info = {"method": "lpcmci", "graph_raw": g}
    res = TigramiteResult(td.tigramite_graph_to_binary(g), df, info)
    assert res.cg_tig[0, 1, 1] == 1
    with pytest.raises(ValueError, match="unresolved"):
        res._bridge_graph(res.cg_tig)
    res.bridge_policy = "drop_unresolved"
    bridged = res._bridge_graph(res.cg_tig)
    assert bridged[0, 1, 1] == 0 and bridged[1, 2, 1] == 1


def test_run_tigramite_algorithm_by_name(chain):
    from causalts.algorithms import list_algorithms, run_algorithm
    from causalts.tigramite_result import TIGRAMITE_ALGORITHMS

    assert set(TIGRAMITE_ALGORITHMS) <= set(list_algorithms())
    res = run_algorithm("pcmciplus", chain, ci_test=None, max_lag=1)
    G, _ = td.run_pcmciplus(chain, tau_max=1)
    np.testing.assert_array_equal(res.cg_tig, G)


def test_run_tigramite_algorithm_alpha_maps_to_each_wrapper(chain):
    from causalts.tigramite_result import run_tigramite_algorithm

    res = run_tigramite_algorithm("pcmci", chain, 1, alpha=0.01)
    assert res.info["alpha_level"] == 0.01
    G, _ = td.run_pcmciplus(chain, tau_max=1, pc_alpha=0.2)
    res = run_tigramite_algorithm("pcmciplus", chain, 1, alpha=0.2)
    np.testing.assert_array_equal(res.cg_tig, G)
    with pytest.raises(ValueError, match="not both"):
        run_tigramite_algorithm("pcmciplus", chain, 1, alpha=0.2, pc_alpha=0.1)
    with pytest.raises(ValueError, match="unknown algorithm"):
        run_tigramite_algorithm("pcalg", chain, 1)


def test_run_tigramite_algorithm_causalts_ci_test_and_nan(chain):
    from causalts.tigramite_result import run_tigramite_algorithm

    res = run_tigramite_algorithm("pcmciplus", chain, 1, ci_test="parcorr-gpu")
    assert {(0, 1, 1), (1, 2, 1)} <= _cross_edges(res.cg_tig)
    bad = chain.copy()
    bad.iloc[3, 1] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        run_tigramite_algorithm("pcmciplus", bad, 1)


def test_discover_df_runs_tigramite(chain):
    from causalts.inspection import discover_df
    from causalts.tigramite_result import TigramiteResult

    res = discover_df(chain, algorithm="lpcmci", max_lag=1)
    assert isinstance(res, TigramiteResult)
    G, _ = td.run_lpcmci(chain, tau_max=1)
    np.testing.assert_array_equal(res.cg_tig, G)
    with pytest.raises(ValueError, match="include_C"):
        discover_df(chain, algorithm="pcmci", max_lag=1, include_C=True)


def test_graph_raw_follows_filters():
    from causalts.tigramite_result import TigramiteResult

    df = _chain(T=50)
    g = _marks({(0, 1, 1): "-->", (1, 2, 1): "-->"})
    res = TigramiteResult(td.tigramite_graph_to_binary(g), df, {"graph_raw": g})
    assert res.graph_raw is res.graph_marks
    cg = res.cg_tig.copy()
    cg[0, 1, 1] = 0
    new = res._with_graph(cg)
    assert new.graph_raw[0, 1, 1] == "" and new.to_marks()[0, 1, 1] == ""
    assert res.info["graph_raw"][0, 1, 1] == "-->"  # engine output untouched


def test_discrete_column_ci_tests_are_rejected():
    from causalts.ci_tests import create_ci_test
    from causalts.inspection import discover_df
    from causalts.tigramite_result import run_tigramite_algorithm

    df = _chain(T=200)
    df["D"] = np.random.default_rng(1).integers(0, 3, len(df)).astype(float)
    ci = create_ci_test("cmiknn-mixed-gpu", df.to_numpy(), device="cpu")
    assert ci.discrete_cols
    with pytest.raises(ValueError, match="cmiknn-mixed with cdnots"):
        run_tigramite_algorithm("pcmciplus", df, 1, ci_test=ci)
    with pytest.raises(ValueError, match="cmiknn-mixed with cdnots"):
        discover_df(df, algorithm="pcmci", max_lag=1, ci_test="cmiknn-mixed-gpu")


@pytest.mark.parametrize(
    "algorithm, kw, expected",
    [
        ("pcmci", {"alpha": 0.001}, 0.001),  # alpha_level; pc_alpha 0.2
        ("pcmci", {}, 0.05),  # defaults: min(pc_alpha 0.2, alpha_level 0.05)
        ("pcmci", {"alpha": 0.1, "pc_alpha": 0.02}, 0.02),
        ("pcmciplus", {}, 0.01),
        ("pcmciplus", {"pc_alpha": [0.05, 0.002]}, 0.002),
        ("lpcmci", {"alpha": 0.001}, 0.001),
    ],
)
def test_dfcit_gets_the_runs_smallest_alpha(
    monkeypatch, chain, algorithm, kw, expected
):
    import causalts.ci_tests as ci_tests
    from causalts.tigramite_result import run_tigramite_algorithm

    seen = {}

    class _Stop(Exception):
        pass

    def fake_create(name, data, **ci_kw):
        seen.update(name=name, **ci_kw)
        raise _Stop

    monkeypatch.setattr(ci_tests, "create_ci_test", fake_create)
    with pytest.raises(_Stop):
        run_tigramite_algorithm(algorithm, chain, 1, ci_test="dfcit", **kw)
    assert seen["name"] == "dfcit" and seen["alpha"] == pytest.approx(expected)
    # Other causal-ts tests are built without an alpha.
    seen.clear()
    with pytest.raises(_Stop):
        run_tigramite_algorithm(algorithm, chain, 1, ci_test="parcorr-gpu", **kw)
    assert "alpha" not in seen


def test_causalts_ci_test_gets_ci_kwargs(monkeypatch, chain):
    import causalts.ci_tests as ci_tests
    from causalts.tigramite_result import run_tigramite_algorithm

    seen = {}

    class _Stop(Exception):
        pass

    def fake_create(name, data, **ci_kw):
        seen.clear()
        seen.update(ci_kw)
        raise _Stop

    monkeypatch.setattr(ci_tests, "create_ci_test", fake_create)
    with pytest.raises(_Stop):
        run_tigramite_algorithm(
            "pcmciplus", chain, 1, ci_test="dfcit", ci_kwargs={"seed": 7, "n_perm": 9}
        )
    assert seen["seed"] == 7 and seen["n_perm"] == 9 and seen["alpha"] == 0.01
    with pytest.raises(_Stop):  # an explicit ci_kwargs alpha wins
        run_tigramite_algorithm(
            "pcmciplus", chain, 1, ci_test="dfcit", ci_kwargs={"alpha": 0.02}
        )
    assert seen["alpha"] == 0.02


@pytest.mark.parametrize("algorithm, expected", [("pcmciplus", 0.001), ("pcmci", 0.05)])
def test_min_threshold_counts_the_automatic_pc_alpha_grid(algorithm, expected):
    from causalts.tigramite_result import _TIGRAMITE_METHODS, _min_threshold

    fn, key = _TIGRAMITE_METHODS[algorithm]
    got = _min_threshold(td, fn, algorithm, key, None, {"pc_alpha": None})
    assert got == pytest.approx(expected)


def test_cmiknn_mixed_is_refused(chain):
    from causalts.tigramite_result import run_tigramite_algorithm

    with pytest.raises(ValueError, match="data-type mask"):
        run_tigramite_algorithm("pcmciplus", chain, 1, ci_test="tigramite:cmiknn_mixed")


def test_filters_refuse_unresolved_marks_and_run_on_definite_ones():
    from causalts.tigramite_result import TigramiteResult

    df = _chain(T=200)
    g = _marks({(0, 1, 1): "o->", (1, 2, 1): "-->"})
    res = TigramiteResult(td.tigramite_graph_to_binary(g), df, {"graph_raw": g})
    for call in (res.tetrad_filter, res.pds_filter, res.deconfound):
        with pytest.raises(ValueError, match=r"such marks \(o->"):
            call()
    g = _marks({(0, 1, 1): "-->", (1, 2, 1): "-->"})
    res = TigramiteResult(td.tigramite_graph_to_binary(g), df, {"graph_raw": g})
    out = res.pds_filter()
    assert isinstance(out, TigramiteResult)
    assert out.cg_tig.shape == res.cg_tig.shape


@pytest.mark.parametrize(
    "algorithm, kw, expected",
    [
        ("lpcmci", {"alpha": np.float32(0.001)}, 0.001),
        ("pcmciplus", {"pc_alpha": np.array([0.05, 0.002], dtype=np.float32)}, 0.002),
        ("pcmciplus", {"pc_alpha": [float("nan"), 0.003]}, 0.003),
    ],
)
def test_min_threshold_takes_numpy_floats_and_skips_nan(algorithm, kw, expected):
    from causalts.tigramite_result import _TIGRAMITE_METHODS, _min_threshold

    fn, key = _TIGRAMITE_METHODS[algorithm]
    alpha = kw.pop("alpha", None)
    got = _min_threshold(td, fn, algorithm, key, alpha, kw)
    assert got == pytest.approx(expected, rel=1e-6)


def test_gpdc_torch_without_gpytorch_names_it(monkeypatch, chain):
    import importlib.util

    from causalts.tigramite_result import run_tigramite_algorithm

    real = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a: None if name == "gpytorch" else real(name, *a),
    )
    with pytest.raises(ImportError, match="pip install gpytorch") as exc:
        run_tigramite_algorithm("pcmciplus", chain, 1, ci_test="gpdc_torch")
    assert exc.value.name == "gpytorch"


@pytest.mark.parametrize("algo", ["pcmci", "pcmciplus"])
@pytest.mark.parametrize(
    "name, provider, cls",
    [
        (None, "causal-ts", "parcorr"),
        ("tigramite:parcorr", "tigramite", "ParCorr"),
        ("parcorr", "causal-ts", "parcorr"),
        ("cmiknn", "causal-ts", "cmiknn"),
        ("cmiknn-mixed", "causal-ts", "cmiknn-mixed"),
        ("robust_parcorr", "tigramite", "RobustParCorr"),
    ],
)
def test_pcmci_names_pick_the_provider(chain, algo, name, provider, cls):
    """Registry names run the causal-ts test, tigramite:<name> and
    tigramite-only names tigramite's; info["ci_test"] records which."""
    from causalts.inspection import discover_df

    kw = {"ci_kwargs": {"sig_samples": 20}} if name == "cmiknn" else {}
    res = discover_df(chain, algorithm=algo, max_lag=1, ci_test=name, **kw)
    rec = dict(res.info["ci_test"])
    ex = rec.pop("execution", None)
    assert rec == {"provider": provider, "name": cls}
    assert (ex is not None) == (provider == "causal-ts")
    wrapper = td.run_pcmci if algo == "pcmci" else td.run_pcmciplus
    named = {} if name is None else {"ci_test": name}
    _, info = wrapper(chain, tau_max=1, **named, **kw)
    assert {k: v for k, v in info["ci_test"].items() if k != "execution"} == {
        "provider": provider,
        "name": cls,
    }


@pytest.mark.parametrize("method", ["fullci", "bivci"])
def test_value_only_runs_match_tigramite_parcorr(chain, method):
    """val_only runs ask the test for its statistic alone (get_measure)."""
    kw = dict(method=method, tau_max=1, val_only=True)
    _, ref = td.run_tigramite(chain, ci_test="tigramite:parcorr", **kw)
    _, ours = td.run_tigramite(chain, **kw)
    np.testing.assert_allclose(ours["val_matrix"], ref["val_matrix"], atol=1e-12)


@pytest.mark.parametrize("method", ["fullci", "bivci"])
@pytest.mark.parametrize("order_independent", [True, False])
def test_value_only_cmiknn_runs_no_null(chain, monkeypatch, method, order_independent):
    """val_only asks CMIknn for its statistic alone: no shuffle null, no
    p-value cache entry, its generator untouched; the values are the full
    test's statistics."""
    from causalts.ci_tests import create_ci_test
    from causalts.ci_tests.cmiknn import CMIknn

    def make():
        return create_ci_test(
            "cmiknn",
            chain.to_numpy(),
            sig_samples=20,
            device="cpu",
            order_independent=order_independent,
        )

    kw = dict(method=method, tau_max=1)
    _, full = td.run_tigramite(chain, ci_test=make(), **kw)
    ci = make()
    state = ci.random_state.bit_generator.state

    def no_null(*a, **k):
        raise AssertionError("the null ran")

    monkeypatch.setattr(CMIknn, "_shuffle_significance", no_null)
    _, vals = td.run_tigramite(chain, ci_test=ci, val_only=True, **kw)
    # lagged entries: a full run also symmetrises lag 0 by p-value
    lagged = (slice(None), slice(None), slice(1, None))
    np.testing.assert_allclose(
        vals["val_matrix"][lagged], full["val_matrix"][lagged], atol=1e-12
    )
    assert not ci.pvalue_cache and ci.n_tests == 0
    assert ci.random_state.bit_generator.state == state


def test_value_only_run_refuses_a_test_without_a_statistic(chain, monkeypatch):
    real = ParCorr.__call__
    monkeypatch.setattr(
        ParCorr, "__call__", lambda self, *a, **k: (real(self, *a, **k)[0], None)
    )
    with pytest.raises(ValueError, match="ci_test=.tigramite:parcorr. or"):
        td.run_tigramite(chain, method="fullci", tau_max=1, val_only=True)


def test_pcmci_default_is_the_registry_parcorr(chain):
    """With no ci_test the PCMCI family runs whatever "parcorr" resolves to (an
    override included), pc_alpha=None still selects a level, and the default
    graph matches tigramite's ParCorr."""
    from causalts import ci_tests
    from causalts.ci_tests import ParCorr, register_ci_test

    calls = []

    class Mine(ParCorr):
        def __call__(self, *a, **k):
            calls.append(1)
            return super().__call__(*a, **k)

        def batch_test(self, *a, **k):
            calls.append(1)
            return super().batch_test(*a, **k)

    G_tig, _ = td.run_pcmciplus(chain, tau_max=1, ci_test="tigramite:parcorr")
    G_def, info = td.run_pcmciplus(chain, tau_max=1)
    assert info["ci_test"]["provider"] == "causal-ts"
    np.testing.assert_array_equal(G_def, G_tig)
    _, info = td.run_pcmciplus(chain, tau_max=1, pc_alpha=None)
    assert info["ci_test"]["name"] == "parcorr"
    _, info = td.run_lpcmci(chain, tau_max=1, ci_test=None)
    assert info["ci_test"]["provider"] == "causal-ts"
    register_ci_test("parcorr", override=True)(Mine)
    try:
        td.run_pcmci(chain, tau_max=1)
        assert calls
    finally:
        ci_tests._REGISTRY.pop("parcorr", None)


def test_filters_refuse_endpoint_conflict_marks():
    # LPCMCI can emit x-> (an endpoint conflict); cg_tig drops it, so the
    # post-processors must refuse it like o-o / o-> / <->.
    from causalts.tigramite_result import TigramiteResult

    df = _chain(T=200)
    g = _marks({(0, 1, 1): "x->", (1, 2, 1): "-->"})
    res = TigramiteResult(td.tigramite_graph_to_binary(g), df, {"graph_raw": g})
    for call in (res.tetrad_filter, res.pds_filter, res.deconfound):
        with pytest.raises(ValueError, match=r"such marks \(x->"):
            call()


def test_filters_let_lag0_o_o_through_with_the_base_class_warning():
    # PCMCI+-style result: a lag-0 o-o pair plus definite lagged arrows. As for
    # a CDNOTS CPDAG, the filters run, warn the pair is not tested, keep it.
    from causalts.tigramite_result import TigramiteResult

    df = _chain(T=200)
    g = _marks({(0, 1, 1): "-->", (1, 2, 0): "o-o", (2, 1, 0): "o-o"})
    res = TigramiteResult(td.tigramite_graph_to_binary(g), df, {"graph_raw": g})
    assert res.cg_tig[1, 2, 0] == res.cg_tig[2, 1, 0] == 0
    for name in ("tetrad_filter", "pds_filter"):
        with pytest.warns(UserWarning, match="unresolved adjacencies"):
            out = getattr(res, name)()
        assert isinstance(out, TigramiteResult)
        assert out.to_marks()[1, 2, 0] == out.to_marks()[2, 1, 0] == "o-o"
    with pytest.warns(UserWarning, match="unresolved adjacencies"):
        res.deconfound()
    # A lagged o-o is PAG-specific: still refused.
    g = _marks({(0, 1, 1): "o-o"})
    res = TigramiteResult(td.tigramite_graph_to_binary(g), df, {"graph_raw": g})
    with pytest.raises(ValueError, match=r"such marks \(o-o"):
        res.pds_filter()


def _chain_with_gaps(T=300, frac=0.05, seed=2):
    df = _chain(T=T)
    rng = np.random.default_rng(seed)
    mask = rng.random(df.shape) < frac
    mask[:5] = False
    return df.mask(mask)


@pytest.mark.parametrize(
    "impute, impute_kwargs",
    [("pairwise_complete", None), ("var_em", None), ("mi", {"m": 3, "seed": 0})],
)
def test_discover_df_passes_impute_to_pcmciplus(impute, impute_kwargs):
    from causalts.inspection import discover_df
    from causalts.tigramite_result import TigramiteResult

    df = _chain_with_gaps()
    kw = {"impute_kwargs": impute_kwargs} if impute_kwargs else {}
    res = discover_df(df, algorithm="pcmciplus", max_lag=1, impute=impute, **kw)
    assert isinstance(res, TigramiteResult)
    assert {(0, 1, 1), (1, 2, 1)} <= _cross_edges(res.cg_tig)
    # Same as calling the wrapper directly with the same impute=.
    G, _ = td.run_pcmciplus(df, tau_max=1, impute=impute, **kw)
    np.testing.assert_array_equal(res.cg_tig, G)


def test_return_result_keeps_the_wrappers_impute_info():
    df = _chain_with_gaps()
    G, info = td.run_pcmci(df, tau_max=1, impute="pairwise_complete")
    res = td.run_pcmci(df, tau_max=1, impute="pairwise_complete", return_result=True)
    np.testing.assert_array_equal(res.cg_tig, G)
    assert "impute_info" in info and res.info["impute_info"] == info["impute_info"]


def test_tigramite_algorithms_on_missing_values_without_impute_or_unsupported():
    from causalts.inspection import discover_df

    df = _chain_with_gaps()
    with pytest.raises(ValueError, match="impute"):  # the wrapper's own message
        discover_df(df, algorithm="pcmciplus", max_lag=1)
    with pytest.raises(ValueError, match="var_em"):
        discover_df(df, algorithm="lpcmci", max_lag=1)
    with pytest.raises(ValueError, match="impute='var_em' only"):
        discover_df(df, algorithm="lpcmci", max_lag=1, impute="pairwise_complete")
    res = discover_df(df, algorithm="lpcmci", max_lag=1, impute="var_em")
    assert {(0, 1, 1), (1, 2, 1)} <= _cross_edges(res.cg_tig)


def test_var_em_fills_the_results_data_and_gaps_block_the_bridge():
    from causalts.inspection import discover_df

    df = _chain_with_gaps()
    res = discover_df(df, algorithm="pcmciplus", max_lag=1, impute="var_em")
    assert not res._df.isna().any().any()  # the data discovery ran on
    assert res.info["impute"] == "var_em"
    # pairwise_complete keeps the gaps: bridge and filters refuse clearly.
    res = discover_df(df, algorithm="pcmciplus", max_lag=1, impute="pairwise_complete")
    assert res._df.isna().any().any()
    res.bridge_policy = "drop_unresolved"
    with pytest.raises(ValueError, match="needs complete data"):
        res.estimate_effect("X0", "X1", treatment_lag=1)
    with pytest.raises(ValueError, match="needs complete data"):
        res.pds_filter()


@pytest.mark.parametrize("fn", ["run_pcmci", "run_pcmciplus"])
def test_wrapper_return_result_with_var_em_stores_the_filled_data(fn):
    df = _chain_with_gaps()
    res = getattr(td, fn)(df, tau_max=1, impute="var_em", return_result=True)
    assert not res._df.isna().any().any()
    res.bridge_policy = "drop_unresolved"
    res._require_complete_data("check")  # no refusal: the data is complete


def test_wrapper_return_result_var_em_fits_once(monkeypatch):
    import causalts.imputation as imp

    calls = []
    real = imp.var_em_impute

    def counting(df, **kw):
        calls.append(1)
        return real(df, **kw)

    monkeypatch.setattr(imp, "var_em_impute", counting)
    df = _chain_with_gaps()
    res = td.run_pcmciplus(df, tau_max=1, impute="var_em", return_result=True)
    assert len(calls) == 1  # the wrapper's own fill is reused
    pd.testing.assert_frame_equal(res._df, real(df), check_dtype=False)


def test_wrapper_return_result_with_mi_matches_the_tuple():
    df = _chain_with_gaps()
    kw = dict(tau_max=1, impute="mi", impute_kwargs={"m": 3, "seed": 0})
    G, info = td.run_pcmciplus(df, **kw)
    res = td.run_pcmciplus(df, return_result=True, **kw)
    np.testing.assert_array_equal(res.cg_tig, G)
    assert res.info["impute_info"]["impute"] == "mi"
    assert res._df.isna().any().any()  # MI keeps the gaps in the stored data


@pytest.mark.parametrize("algorithm", ["pcmci", "pcmciplus", "lpcmci"])
def test_var_em_impute_kwargs_are_checked_like_the_wrapper(algorithm):
    from causalts.inspection import discover_df

    df = _chain_with_gaps()
    with pytest.raises(ValueError, match=r"takes impute_kwargs .*unknown \['m'\]"):
        discover_df(
            df, algorithm=algorithm, max_lag=1, impute="var_em", impute_kwargs={"m": 5}
        )
    # The same message as the wrapper's own check.
    if algorithm != "lpcmci":
        fn = getattr(td, f"run_{algorithm}")
        with pytest.raises(ValueError, match=r"takes impute_kwargs .*unknown \['m'\]"):
            fn(df, tau_max=1, impute="var_em", impute_kwargs={"m": 5})


@pytest.mark.parametrize("method", ["pcmciplus", "lpcmci", "pc_stable"])
def test_run_tigramite_warns_when_alpha_level_is_ignored(chain, method):
    import re
    import warnings

    # pc_stable does not select edges at alpha_level but may still size a
    # level-dependent test with it, so its message says only the former.
    said = (
        "does not select edges at alpha_level"
        if method == "pc_stable"
        else "ignores alpha_level"
    )
    kw = dict(method=method, tau_max=1, ci_test="tigramite:parcorr")
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        G_default, _ = td.run_tigramite(chain, **kw)
    assert not [w for w in rec if "alpha_level=" in str(w.message)]
    with pytest.warns(UserWarning, match=re.escape(said) + "=0.2.*pc_alpha"):
        G, _ = td.run_tigramite(chain, alpha_level=0.2, **kw)
    # Warning only: the graph is the same as before.
    np.testing.assert_array_equal(G, G_default)
    # pc_alpha already passed: still warns, without suggesting it again.
    with pytest.warns(UserWarning, match=re.escape(said)) as rec:
        td.run_tigramite(chain, alpha_level=0.2, pc_alpha=0.2, **kw)
    msgs = [str(w.message) for w in rec if said in str(w.message)]
    assert msgs and not any("Pass pc_alpha" in m for m in msgs)


def test_run_tigramite_pc_stable_alpha_level_still_sizes_dfcit(chain, monkeypatch):
    # The reason pc_stable's warning does not say "ignores": alpha_level still
    # reaches the level used to build a level-sized test.
    seen = []
    real = td._make_tigramite_ci_test

    def spy(ci_test, df, level, **kw):
        seen.append(level)
        return real(ci_test, df, level, **kw)

    monkeypatch.setattr(td, "_make_tigramite_ci_test", spy)
    with pytest.warns(UserWarning, match="does not select edges at alpha_level"):
        td.run_tigramite(
            chain,
            method="pc_stable",
            tau_max=1,
            ci_test="tigramite:parcorr",
            alpha_level=0.01,
        )
    assert seen == [0.01]


@pytest.mark.parametrize("fn", ["run_pcmciplus", "run_pcmci"])
def test_inf_with_a_tigramite_test_warns_and_keeps_the_result(chain, fn):
    import warnings

    df = chain.copy()
    df.iloc[100, 0] = np.inf
    run = getattr(td, fn)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # numpy's inf - inf
        with pytest.warns(UserWarning, match=r"\['.*'\] contain infinite values"):
            G, _ = run(df, tau_max=1, ci_test="tigramite:parcorr")
    # Warning only: the result is what it was without the warning.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        G_again, _ = run(df, tau_max=1, ci_test="tigramite:parcorr")
    np.testing.assert_array_equal(G, G_again)
    # The causal-ts default test raises on the infinite column instead.
    with pytest.raises(AssertionError, match="Inf"):
        run(df, tau_max=1)


# ---------------------------------------------------------------------------
# Input checks: NumPy input, too-short series, ignored ci_kwargs
# ---------------------------------------------------------------------------

_WRAPPER_FNS = [td.run_pcmciplus, td.run_pcmci, td.run_lpcmci]


@pytest.mark.parametrize("fn", _WRAPPER_FNS)
def test_numpy_input_raises_a_clear_type_error(fn):
    # It failed with an AttributeError ('isna' / 'to_numpy') before.
    with pytest.raises(TypeError, match="needs a pandas DataFrame.*pd.DataFrame"):
        fn(_chain().to_numpy(), tau_max=1)


def test_run_tigramite_numpy_input_raises_a_clear_type_error():
    for method in ("pcalg", "pcmciplus"):
        with pytest.raises(TypeError, match="needs a pandas DataFrame"):
            td.run_tigramite(_chain().to_numpy(), method=method, tau_max=1)


@pytest.mark.parametrize("fn", _WRAPPER_FNS)
def test_too_short_series_warns_and_still_returns_the_same_graph(fn):
    df = _chain().iloc[:6]
    with pytest.warns(UserWarning, match="6 rows.*2 usable samples.*fewer than 16"):
        G, _ = fn(df, tau_max=2)
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        G_again, _ = fn(df, tau_max=2)
    np.testing.assert_array_equal(G, G_again)


@pytest.mark.parametrize("fn", _WRAPPER_FNS)
def test_long_enough_series_does_not_warn_about_length(fn):
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        warnings.filterwarnings("ignore", message="(?!.*usable samples)")
        fn(_chain(T=200), tau_max=1)


@pytest.mark.parametrize("fn", _WRAPPER_FNS)
def test_ci_kwargs_with_a_test_object_warn_that_they_are_ignored(fn):
    from tigramite.independence_tests.parcorr import ParCorr as TigParCorr

    df = _chain(T=200)
    G_plain, _ = fn(df, tau_max=1, ci_test=TigParCorr())
    with pytest.warns(UserWarning, match="ci_kwargs \\['significance'\\] are ignored"):
        G, _ = fn(
            df,
            tau_max=1,
            ci_test=TigParCorr(),
            ci_kwargs={"significance": "shuffle_test"},
        )
    np.testing.assert_array_equal(G, G_plain)


@pytest.mark.parametrize("fn", _WRAPPER_FNS)
def test_short_series_warning_counts_the_2x_tau_max_cutoff(fn):
    # 19 rows, tau_max=2: the CI arrays hold 19 - 2 * 2 = 15 samples, under the
    # 2 * 3 + 10 = 16 bar (T - tau_max = 17 would miss it).
    with pytest.warns(UserWarning, match="19 rows.*15 usable samples.*fewer than 16"):
        fn(_chain().iloc[:19], tau_max=2)


def test_many_variables_with_enough_samples_per_test_do_not_warn():
    # d=20, tau_max=5, T=100: fewer samples (90) than lagged variables (120),
    # but PC1/MCI condition on a few selected parents, so no warning.
    import warnings

    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(100, 20)), columns=[f"v{i}" for i in range(20)])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        td._check_wrapper_input(df, 5, "PCMCI")
    with pytest.warns(UserWarning, match="21 usable samples.*fewer than 22"):
        td._check_wrapper_input(df.iloc[:31], 5, "PCMCI")


@pytest.mark.parametrize(
    "name, slot",
    [("run_pcmciplus", 12), ("run_pcmci", 11), ("run_lpcmci", 8)],
)
def test_return_result_keeps_its_released_positional_slot(name, slot):
    """New keywords go after ``return_result``, so positional calls written
    against v0.27/v0.28 still bind it (and not, say, ``impute``)."""
    import inspect

    params = list(inspect.signature(getattr(td, name)).parameters)
    assert params.index("return_result") == slot
