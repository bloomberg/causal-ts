# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Lag-range knowledge (forbid_edge / require_edge, quantifier any|all) outside Cedar: the shared
resolver, CDNOTS / CDNOTS+, PCMCI / PCMCI+, LGES / TGES / GES, and the
algorithms that refuse it."""

import warnings

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from causalts import run_cdnots, run_cdnots_plus
from causalts.baselines import ges_discovery
from causalts.cdnots.ancestral import CausalKnowledge
from causalts.cdnots.lag_groups import AnyLagGroups
from causalts.cdnots.phase3_utils import make_background_knowledge
from causalts.ci_tests import ParCorr
from causalts.lges import lges_discovery, tges_discovery

L = 3
NAMES = ["X0", "X1", "X2", "X3"]


@pytest.fixture(scope="module")
def chain_df():
    """X0 -(lag 3)-> X1 -(lag 1)-> X2; X3 independent noise."""
    rng = np.random.default_rng(0)
    T = 600
    x = rng.standard_normal((T, 4))
    for t in range(3, T):
        x[t, 1] += 0.6 * x[t - 3, 0]
        x[t, 2] += 0.6 * x[t - 1, 1]
    return pd.DataFrame(x, columns=NAMES)


def _ci():
    return ParCorr(np.zeros((2, 2)), device="cpu")


def _cd(fn, df, **kw):
    return fn(df, _ci(), num_lags=L, include_C=False, **kw)


def _quiet(fn, *a, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*a, **kw)


# ---------------------------------------------------------------------------
# Resolver
# ---------------------------------------------------------------------------


def test_resolver_expands_restricts_and_converts():
    k = (
        CausalKnowledge()
        .forbid_edge("X0", "X1")
        .require_edge("X2", "X3", lags=range(1, 3))  # any
        .require_edge("X1", "X2", lags=2)  # single lag
        .require_edge("X3", "X0", lags=[1, 2], quantifier="all")
    )
    lc = k.resolve_lag_constraints(NAMES, range(0, L + 1))
    assert {(0, 1, lg) for lg in range(4)} <= lc.forbidden
    assert lc.any_groups == {(2, 3): (1, 2)}
    # the "any" pair is restricted to its range
    assert {(2, 3, 0), (2, 3, 3)} <= lc.forbidden
    assert {(1, 2, 2), (3, 0, 1), (3, 0, 2)} == lc.required
    # lags=None follows the searched lags
    lc1 = (
        CausalKnowledge()
        .require_edge("X0", "X1")
        .resolve_lag_constraints(NAMES, range(1, L + 1))
    )
    assert lc1.any_groups == {(0, 1): (1, 2, 3)}


def test_resolver_any_drops_forbidden_and_collapses_to_required():
    k = CausalKnowledge().forbid_edge("X0", "X1", lags=[1, 2]).require_edge("X0", "X1")
    lc = k.resolve_lag_constraints(NAMES, range(1, L + 1))
    assert lc.any_groups == {} and (0, 1, 3) in lc.required


def test_resolver_errors():
    with pytest.raises(ValueError, match="unknown variable"):
        CausalKnowledge().forbid_edge("A", "X0").resolve_lag_constraints(NAMES, [1])
    with pytest.raises(ValueError, match="given twice"):
        CausalKnowledge().require_edge("X0", "X1").require_edge(
            "X0", "X1", lags=[1, 2]
        ).resolve_lag_constraints(NAMES, range(1, 4))
    with pytest.raises(ValueError, match="also forbidden"):
        CausalKnowledge().forbid_edge("X0", "X1", lags=2).require_edge(
            "X0", "X1", lags=[1, 2], quantifier="all"
        ).resolve_lag_constraints(NAMES, range(1, 4))
    with pytest.raises(ValueError, match="exceeds max_lag"):
        CausalKnowledge().require_edge("X0", "X1", lags=5).resolve_lag_constraints(
            NAMES, range(1, 4)
        )


def test_resolver_any_outside_search_raises():
    k = CausalKnowledge().require_edge("X0", "X1", lags=[2, 5])
    with pytest.raises(ValueError, match="outside the searched lags"):
        k.resolve_lag_constraints(NAMES, range(1, 4))
    k0 = CausalKnowledge().require_edge("X0", "X1", lags=[0, 1])
    with pytest.raises(ValueError, match="outside the searched lags"):
        k0.resolve_lag_constraints(NAMES, range(1, 4))


def test_resolver_repeated_any_raises_after_collapse():
    # the first group collapses to one lag; the repeat must still raise
    k = (
        CausalKnowledge()
        .forbid_edge("X0", "X1", lags=[1, 2])
        .require_edge("X0", "X1")
        .require_edge("X0", "X1", lags=[2, 3])
    )
    with pytest.raises(ValueError, match="given twice"):
        k.resolve_lag_constraints(NAMES, range(1, 4))


@pytest.mark.parametrize("legacy_edges", [False, True])
def test_resolver_legacy_required_vs_forbid_raises(legacy_edges):
    k = CausalKnowledge().add_required_edge("X0", "X1", 2, 0).forbid_edge("X0", "X1")
    with pytest.raises(ValueError, match="required and also forbidden"):
        k.resolve_lag_constraints(NAMES, range(1, 4), legacy_edges=legacy_edges)
    # a legacy forbidden lag is removed from a quantifier="any" range
    k2 = CausalKnowledge().add_forbidden_edge("X0", "X1", 1, 0).require_edge("X0", "X1")
    lc = k2.resolve_lag_constraints(NAMES, range(1, 4))
    assert lc.any_groups == {(0, 1): (2, 3)}


def test_resolver_legacy_edges():
    k = (
        CausalKnowledge()
        .add_forbidden_edge("X1", "X0", 0, 2)  # backwards: X0(t-2) -> X1(t)
        .add_required_edge("X2", "X3", 1, 0)
    )
    lc = k.resolve_lag_constraints(NAMES, range(0, 4), legacy_edges=True)
    assert lc.forbidden == {(0, 1, 2)} and lc.required == {(2, 3, 1)}
    assert k.resolve_lag_constraints(NAMES, range(4)).forbidden == set()


def test_to_background_knowledge_takes_forbid_but_not_any():
    k = CausalKnowledge().forbid_edge("A", "B", lags=1)
    bk = k.to_background_knowledge(["A", "B"], 2)
    ref = make_background_knowledge(["A", "B"], 2, False, forbidden=[("A", "B", 1, 0)])
    assert bk.forbidden_pattern_rules_specs == ref.forbidden_pattern_rules_specs
    assert bk.forbidden_pattern_rules_specs
    with pytest.raises(NotImplementedError, match="quantifier='any'"):
        CausalKnowledge().require_edge("A", "B").to_background_knowledge(["A", "B"], 2)


# ---------------------------------------------------------------------------
# AnyLagGroups
# ---------------------------------------------------------------------------


class _G:
    """Minimal CausalGraph stand-in: a set of undirected node pairs."""

    def __init__(self, edges):
        self.edges = {frozenset(e) for e in edges}
        self.G = self
        self.nodes = list(range(20))

    def get_edge(self, a, b):
        return True if frozenset((a, b)) in self.edges else None


def test_veto_keeps_smallest_max_p_copy():
    # pair (cause 1 -> effect 0), slots 1..3, 2 nodes per slice
    g = AnyLagGroups({(1, 0): (1, 2, 3)}, 2, ["a", "b"], [0, 1, 2, 3])
    cg = _G([(0, 3), (0, 5), (0, 7)])
    for node, p in ((3, 0.4), (5, 0.2), (7, 0.9)):
        g.record(0, node, p)
    g.record(5, 0, 0.3)  # max p of the lag-2 copy becomes 0.3
    assert g.veto(cg, [(0, 3), (0, 5)]) == set()  # lag 3 stays
    assert g.veto(cg, [(0, 3), (0, 5), (7, 0)]) == {(0, 5)}
    assert 0 in g.vetoed


# ---------------------------------------------------------------------------
# CDNOTS / CDNOTS+ on data
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fn", [run_cdnots, run_cdnots_plus])
def test_cdnots_forbid_and_all(chain_df, fn):
    base = _cd(fn, chain_df).cg_tig
    assert base[0, 1, 3] == 1 and base[1, 2, 1] == 1
    g = _cd(fn, chain_df, knowledge=CausalKnowledge().forbid_edge("X0", "X1")).cg_tig
    assert g[0, 1].sum() == 0 and g[1, 2, 1] == 1
    k = CausalKnowledge().require_edge("X3", "X2", lags=[1, 2], quantifier="all")
    g = _cd(fn, chain_df, knowledge=k).cg_tig
    assert g[3, 2, 1] == 1 and g[3, 2, 2] == 1


@pytest.mark.parametrize("fn", [run_cdnots, run_cdnots_plus])
def test_cdnots_any_true_pair_is_found_at_its_lag(chain_df, fn):
    base = _cd(fn, chain_df)
    k = CausalKnowledge().require_edge("X0", "X1", lags=range(1, L + 1))
    res = _cd(fn, chain_df, knowledge=k)
    assert np.array_equal(res.cg_tig, base.cg_tig)
    assert res.knowledge_unsupported == []


@pytest.mark.parametrize("stable", [True, False])
@pytest.mark.parametrize("fn", [run_cdnots, run_cdnots_plus])
def test_cdnots_any_null_pair_keeps_one_lag_and_warns(chain_df, fn, stable):
    k = CausalKnowledge().require_edge("X3", "X2", lags=range(1, L + 1))
    kw = {"stable": stable} if fn is run_cdnots else {}
    if fn is run_cdnots_plus and not stable:
        pytest.skip("CDNOTS+ has no unstable path")
    with pytest.warns(UserWarning, match="no significant lag"):
        res = _cd(fn, chain_df, knowledge=k, **kw)
    assert res.cg_tig[3, 2, 1:].sum() == 1 and res.cg_tig[3, 2, 0] == 0
    (v,) = res.knowledge_unsupported
    assert v["cause"] == "X3" and v["lags"] == (1, 2, 3)
    assert res.cg_tig[3, 2, v["kept_lags"][0]] == 1


def test_cdnots_lag_ranges_follow_real_lags_under_lag_list(chain_df):
    k = CausalKnowledge().forbid_edge("X0", "X1", lags=3)
    res = run_cdnots(chain_df, _ci(), lag_list=[1, 3], include_C=False, knowledge=k)
    assert res.cg_tig[0, 1].sum() == 0
    base = run_cdnots(chain_df, _ci(), lag_list=[1, 3], include_C=False)
    assert base.cg_tig[0, 1].sum() == 1


def test_cdnots_with_c_column(chain_df):
    k = CausalKnowledge().require_edge("X3", "X2", lags=[1, 2])
    res = _quiet(run_cdnots, chain_df, _ci(), num_lags=L, knowledge=k)
    assert res.cg_tig[3, 2, 1:3].sum() >= 1


def test_cdnots_refuses_lag_constraints_with_background_knowledge(chain_df):
    bk = make_background_knowledge(NAMES, L, include_C=False)
    k = CausalKnowledge().forbid_edge("X0", "X1")
    with pytest.raises(ValueError, match="background_knowledge"):
        _cd(run_cdnots, chain_df, knowledge=k, background_knowledge=bk)


def test_cdnots_raises_for_legacy_edges_with_background_knowledge(chain_df):
    bk = make_background_knowledge(NAMES, L, include_C=False)
    k = CausalKnowledge()._add_legacy_edge(False, "X0", "X1", 1, 0)
    with pytest.raises(ValueError, match="one of them only"):
        _cd(run_cdnots, chain_df, knowledge=k, background_knowledge=bk)


def test_cdnots_allows_ancestor_only_knowledge_with_background_knowledge(chain_df):
    bk = make_background_knowledge(NAMES, L, include_C=False)
    k = CausalKnowledge().forbid_ancestor("X3", "X0")
    _cd(run_cdnots, chain_df, knowledge=k, background_knowledge=bk)


# ---------------------------------------------------------------------------
# CDNOTS / CDNOTS+ against a d-separation oracle
# ---------------------------------------------------------------------------

# X0 -(2)-> X1 -(1)-> X2, X0 -(1)-> X3, X2 -(0)-> X3
TRUE_EDGES = [(0, 1, 2), (1, 2, 1), (0, 3, 1), (2, 3, 0)]


class _DSepOracle:
    """CI oracle on window nodes: node ``k`` is variable ``k % d`` at lag
    ``k // d``, tested by d-separation in the time-unrolled true graph."""

    def __init__(self, d, edges, horizon=16):
        self.d, self.h = d, horizon
        self.g = nx.DiGraph()
        for t in range(horizon):
            for v in range(d):
                self.g.add_node((v, t))
            for c, e, lag in edges:
                if t - lag >= 0:
                    self.g.add_edge((c, t - lag), (e, t))
        self.data = None

    def _node(self, k):
        return (int(k) % self.d, self.h - 1 - int(k) // self.d)

    def __call__(self, x, y, S=None):
        S = {self._node(s) for s in (S or [])}
        sep = nx.is_d_separator(self.g, {self._node(x)}, {self._node(y)}, S)
        return (0.9, 0.0) if sep else (0.0, 1.0)


@pytest.fixture(scope="module")
def noise_df():
    return pd.DataFrame(
        np.random.default_rng(1).standard_normal((300, 4)), columns=NAMES
    )


def _oracle_run(fn, df, **kw):
    kw.setdefault("include_C", False)
    return _quiet(fn, df, _DSepOracle(4, TRUE_EDGES), num_lags=L, **kw)


@pytest.mark.parametrize("fn", [run_cdnots, run_cdnots_plus])
def test_oracle_recovers_true_lagged_edges(noise_df, fn):
    g = _oracle_run(fn, noise_df).cg_tig
    lagged = {tuple(c) for c in np.argwhere(g[:, :, 1:]) + [0, 0, 1]}
    assert lagged == {e for e in TRUE_EDGES if e[2] > 0}


@pytest.mark.parametrize("fn", [run_cdnots, run_cdnots_plus])
def test_oracle_any_true_pair_changes_nothing(noise_df, fn):
    base = _oracle_run(fn, noise_df)
    k = CausalKnowledge().require_edge("X0", "X1", lags=range(1, L + 1))
    res = _oracle_run(fn, noise_df, knowledge=k)
    assert np.array_equal(res.cg_tig, base.cg_tig)
    assert res.knowledge_unsupported == []


@pytest.mark.parametrize("fn", [run_cdnots, run_cdnots_plus])
def test_oracle_any_wrong_pair_keeps_one_lag_and_the_true_edges(noise_df, fn):
    # X1 -> X0 does not exist; the prior forces one lag of it in.
    k = CausalKnowledge().require_edge("X1", "X0", lags=range(1, L + 1))
    res = _oracle_run(fn, noise_df, knowledge=k)
    assert res.cg_tig[1, 0, 1:].sum() == 1
    assert len(res.knowledge_unsupported) == 1
    for c, e, lag in TRUE_EDGES:
        if lag > 0:
            assert res.cg_tig[c, e, lag] == 1


# ---------------------------------------------------------------------------
# PCMCI / PCMCI+
# ---------------------------------------------------------------------------

tig = pytest.importorskip("tigramite")
from causalts.tigramite_discovery import (  # noqa: E402
    run_lpcmci,
    run_pcmci,
    run_pcmciplus,
    run_tigramite,
)


@pytest.mark.parametrize("fn", [run_pcmci, run_pcmciplus])
def test_pcmci_empty_knowledge_is_identical(chain_df, fn):
    G0, i0 = fn(chain_df, L)
    G1, i1 = fn(chain_df, L, knowledge=CausalKnowledge())
    assert np.array_equal(G0, G1) and np.array_equal(i0["p_matrix"], i1["p_matrix"])
    assert i1["knowledge_unsupported"] == []


@pytest.mark.parametrize("fn", [run_pcmci, run_pcmciplus])
def test_pcmci_forbid_and_all(chain_df, fn):
    if fn is run_pcmci:
        # lags=None includes lag 0, whose one direction PCMCI cannot forbid
        with pytest.raises(ValueError, match="one direction"):
            fn(chain_df, L, knowledge=CausalKnowledge().forbid_edge("X0", "X1"))
        lags = range(1, L + 1)
    else:
        lags = None
    G, info = fn(
        chain_df, L, knowledge=CausalKnowledge().forbid_edge("X0", "X1", lags=lags)
    )
    assert G[0, 1, 1:].sum() == 0 and (fn is run_pcmci or G[0, 1, 0] == 0)
    assert all((0, -t) not in info["link_assumptions"][1] for t in range(1, L + 1))
    k = CausalKnowledge().require_edge("X3", "X2", lags=[1, 2], quantifier="all")
    G, info = fn(chain_df, L, knowledge=k)
    assert G[3, 2, 1] == 1 and G[3, 2, 2] == 1
    assert info["link_assumptions"][2][(3, -1)] == "-->"


@pytest.mark.parametrize("fn", [run_pcmci, run_pcmciplus])
def test_pcmci_any(chain_df, fn):
    G0, _ = fn(chain_df, L)
    k = CausalKnowledge().require_edge("X0", "X1", lags=range(1, L + 1))
    G, info = fn(chain_df, L, knowledge=k)
    assert np.array_equal(G, G0) and info["knowledge_unsupported"] == []
    k = CausalKnowledge().require_edge("X3", "X2", lags=range(1, L + 1))
    with pytest.warns(UserWarning, match="not found at any lag"):
        G, info = fn(chain_df, L, knowledge=k)
    (v,) = info["knowledge_unsupported"]
    lag = v["kept_lags"][0]
    assert G[3, 2, 1:].sum() == 1 and G[3, 2, lag] == 1
    assert info["p_matrix"][3, 2, lag] == pytest.approx(v["max_pvalue"][lag])
    if fn is run_pcmci:
        # only the rescued target's MCI tests are re-run
        others = [j for j in range(4) if j != 2]
        assert np.array_equal(G[:, others], G0[:, others])


def test_pcmci_refusals(chain_df):
    k = CausalKnowledge().require_edge("X0", "X1", lags=range(1, L + 1))
    with pytest.raises(ValueError, match="fdr_method"):
        run_pcmci(chain_df, L, knowledge=k, fdr_method="fdr_bh")
    with pytest.raises(ValueError, match="not both"):
        run_pcmciplus(chain_df, L, knowledge=k, link_assumptions={})
    with pytest.raises(ValueError, match="lag-0"):
        run_pcmci(chain_df, L, knowledge=CausalKnowledge().require_edge("X0", "X1", 0))
    with pytest.raises(ValueError, match="one direction"):
        run_pcmci(chain_df, L, knowledge=CausalKnowledge().forbid_edge("X0", "X1", 0))
    with pytest.raises(NotImplementedError, match="ancestor"):
        run_pcmci(
            chain_df,
            L,
            knowledge=CausalKnowledge().add_forbidden_ancestor("X0", "X1"),
        )


def test_pcmciplus_lag0_forbid_and_require(chain_df):
    G, info = run_pcmciplus(
        chain_df, L, knowledge=CausalKnowledge().forbid_edge("X0", "X1", 0)
    )
    assert info["link_assumptions"][1][(0, 0)] == "<?-"
    k = CausalKnowledge().require_edge("X3", "X2", 0)
    G, info = run_pcmciplus(chain_df, L, knowledge=k)
    assert G[3, 2, 0] == 1 and G[2, 3, 0] == 0


def test_run_tigramite_forwards_and_refuses(chain_df):
    k = CausalKnowledge().forbid_edge("X0", "X1", lags=range(1, L + 1))
    G, _ = run_tigramite(chain_df, "pcmci", tau_max=L, knowledge=k)
    assert G[0, 1].sum() == 0
    with pytest.raises(NotImplementedError):
        run_tigramite(chain_df, "pcalg", tau_max=L, knowledge=k)
    with pytest.raises(NotImplementedError):
        run_lpcmci(chain_df, L, knowledge=k)


# ---------------------------------------------------------------------------
# LGES / TGES / GES
# ---------------------------------------------------------------------------

SCORE_FNS = [lges_discovery, tges_discovery, ges_discovery]


@pytest.mark.parametrize("fn", SCORE_FNS)
def test_score_based_knowledge(chain_df, fn):
    G0, _ = fn(chain_df, L)
    G, info = fn(chain_df, L, knowledge=CausalKnowledge())
    assert np.array_equal(G, G0) and info["knowledge_unsupported"] == []
    G, _ = fn(chain_df, L, knowledge=CausalKnowledge().forbid_edge("X0", "X1"))
    assert G[0, 1].sum() == 0
    G, _ = fn(
        chain_df, L, knowledge=CausalKnowledge().require_edge("X3", "X2", [1, 2], "all")
    )
    assert G[3, 2, 1] == 1 and G[3, 2, 2] == 1
    G, _ = fn(chain_df, L, knowledge=CausalKnowledge().require_edge("X3", "X2", 0))
    assert G[3, 2, 0] == 1 and G[2, 3, 0] == 0
    k = CausalKnowledge().require_edge("X0", "X1", lags=range(1, L + 1))
    G, info = fn(chain_df, L, knowledge=k)
    assert np.array_equal(G, G0) and info["knowledge_unsupported"] == []
    k = CausalKnowledge().require_edge("X3", "X2", lags=range(1, L + 1))
    with pytest.warns(UserWarning, match="does not improve the score"):
        G, info = fn(chain_df, L, knowledge=k)
    (v,) = info["knowledge_unsupported"]
    assert G[3, 2, 1:].sum() == 1 and G[3, 2, v["kept_lags"][0]] == 1


def test_score_based_refusals(chain_df):
    k = CausalKnowledge().forbid_edge("X0", "X1")
    with pytest.raises(NotImplementedError):
        ges_discovery(chain_df, 0, engine="causal-learn", knowledge=k)
    with pytest.raises(NotImplementedError, match="ancestor"):
        lges_discovery(
            chain_df,
            L,
            knowledge=CausalKnowledge().add_required_ancestor("X0", "X1"),
        )


def test_run_baseline_forwards_knowledge(chain_df):
    from causalts.baselines import run_lges

    res = run_lges(
        chain_df, max_lag=L, knowledge=CausalKnowledge().forbid_edge("X0", "X1")
    )
    assert res.cg_tig[0, 1].sum() == 0


# ---------------------------------------------------------------------------
# Algorithms that refuse lag-range knowledge
# ---------------------------------------------------------------------------


def test_grace_refuses_any_lag_ranges(chain_df):
    from causalts.grace import run_cdnots_gated

    kn = CausalKnowledge().require_edge("X0", "X1")
    with pytest.raises(NotImplementedError, match="not supported by GRACE"):
        run_cdnots_gated(chain_df, L, knowledge=kn, verbose=False)


# ---------------------------------------------------------------------------
# Single-lag and quantifier="all" requires are validated everywhere (as in Cedar)
# ---------------------------------------------------------------------------


def _runners():
    return {
        "cdnots": lambda df, k: _cd(run_cdnots, df, knowledge=k),
        "cdnots+": lambda df, k: _cd(run_cdnots_plus, df, knowledge=k),
        "pcmci": lambda df, k: run_pcmci(df, L, knowledge=k),
        "pcmciplus": lambda df, k: run_pcmciplus(df, L, knowledge=k),
        "lges": lambda df, k: lges_discovery(df, L, knowledge=k),
    }


@pytest.mark.parametrize("alg", ["cdnots", "cdnots+", "pcmci", "pcmciplus", "lges"])
def test_required_lags_are_validated(chain_df, alg):
    run = _runners()[alg]
    with pytest.raises(ValueError, match="exceeds max_lag"):
        run(chain_df, CausalKnowledge().require_edge("X3", "X1", lags=7))
    with pytest.raises(ValueError, match="also forbidden"):
        run(
            chain_df,
            CausalKnowledge().require_edge("X3", "X1", lags=2).forbid_edge("X3", "X1"),
        )
    k = (
        CausalKnowledge()
        .require_edge("X3", "X1", quantifier="all")
        .forbid_edge("X3", "X1", 2)
    )
    with pytest.raises(ValueError, match="also forbidden"):
        run(chain_df, k)
    with pytest.raises(ValueError, match="outside the searched lags"):
        run(chain_df, CausalKnowledge().require_edge("X3", "X1", lags=[2, 7]))
    k = CausalKnowledge().add_required_edge("X3", "X1", 2, 0).forbid_edge("X3", "X1")
    with pytest.raises(ValueError, match="required and also forbidden"):
        run(chain_df, k)


def test_require_all_never_forces_lag0():
    lc = (
        CausalKnowledge()
        .require_edge("X0", "X1", quantifier="all")
        .resolve_lag_constraints(NAMES, range(0, L + 1))
    )
    assert lc.required == {(0, 1, lg) for lg in range(1, L + 1)}


def test_lges_required_lag0_forbids_reverse_at_every_shift(chain_df):
    from causalts.baselines import _lag_embed
    from causalts.lges import GaussObsL0Pen, _knowledge_setup, temporal_forbidden

    d = len(NAMES)
    emb, _ = _lag_embed(chain_df, L)
    k = CausalKnowledge().require_edge("X0", "X3", lags=0)
    forb, req, _A0, _ = _knowledge_setup(
        k, NAMES, d, L, GaussObsL0Pen(emb), temporal_forbidden(d, L)
    )
    assert req[0, 3] == 1
    for s in range(L + 1):
        assert forb[s * d + 3, s * d + 0] == 1


def test_resolver_any_range_respects_legacy_required():
    # the range restricts the pair, so a legacy required lag outside it raises
    k = CausalKnowledge().add_required_edge("X0", "X1", 3, 0)
    k.require_edge("X0", "X1", lags=[1, 2])
    with pytest.raises(ValueError, match="outside the range"):
        k.resolve_lag_constraints(NAMES, range(1, 4))
    # one inside the range satisfies the group
    k2 = CausalKnowledge().add_required_edge("X0", "X1", 2, 0)
    k2.require_edge("X0", "X1", lags=[1, 2])
    assert k2.resolve_lag_constraints(NAMES, range(1, 4)).any_groups == {}


def test_resolver_lag0_direction_conflicts():
    # a required X1 -> X0 at lag 0 removes lag 0 from X0 -> X1's range
    k = CausalKnowledge().require_edge("X1", "X0", lags=0).require_edge("X0", "X1")
    lc = k.resolve_lag_constraints(NAMES, range(0, 4))
    assert lc.any_groups == {(0, 1): (1, 2, 3)} and (0, 1, 0) in lc.forbidden
    # both directions may pick lag 0: raise
    k2 = CausalKnowledge().require_edge("X0", "X1").require_edge("X1", "X0")
    with pytest.raises(ValueError, match="at lag 0"):
        k2.resolve_lag_constraints(NAMES, range(0, 4))
    # without lag 0 in the search, two-way feedback priors are fine
    lc3 = k2.resolve_lag_constraints(NAMES, range(1, 4))
    assert set(lc3.any_groups) == {(0, 1), (1, 0)}


class _FakeGraph:
    def __init__(self, n, edges):
        self.nodes = list(range(n))
        self.edges = {tuple(sorted(e)) for e in edges}

    def get_edge(self, a, b):
        return True if tuple(sorted((a, b))) in self.edges else None


class _FakeCG:
    def __init__(self, n, edges):
        self.G = _FakeGraph(n, edges)


def test_any_groups_shared_lag0_copy_vetoes_for_either_group():
    # X0 -> X1 and X1 -> X0 over slots (0, 1); 2 nodes per slice
    groups = AnyLagGroups({(0, 1): (0, 1), (1, 0): (0, 1)}, 2, ["a", "b"], [0, 1])
    # X0 -> X1's lag-1 copy is gone, X1 -> X0's is still present
    cg = _FakeCG(4, [(0, 1), (3, 0)])
    groups.record(0, 1, 0.5)
    groups.record(0, 3, 0.01)
    assert groups.is_copy(0, 1) and groups.key_group[(0, 1)] == [0, 1]
    assert groups.veto(cg, [(0, 1)]) == {(0, 1)}
    assert groups.vetoed == {0}


@pytest.mark.parametrize("stable", [True, False])
def test_cdnots_any_keeps_smallest_maxp_lag_in_both_modes(chain_df, stable):
    # X3 is noise: every lag of X3 -> X1 fails, and the kept lag must be the
    # one with the smallest max p-value whatever the test order
    k = CausalKnowledge().require_edge("X3", "X1", lags=[1, 2, 3])
    res = _quiet(
        _cd, run_cdnots, chain_df, knowledge=k, stable=stable, return_pvals=True
    )
    G, pvals = res.cg_tig, res.pvals
    (rec,) = res.knowledge_unsupported
    lag = rec["kept_lags"][0]
    assert G[3, 1].sum() == 1 and G[3, 1, lag] == 1
    maxp = {}
    for x, y, _S, p in pvals:
        for lg in (1, 2, 3):
            if {int(x), int(y)} == {1, 3 + 4 * lg}:
                maxp[lg] = max(maxp.get(lg, -1.0), p)
    assert lag == min(maxp, key=maxp.get)


def test_resolver_collapsed_any_still_restricts_the_pair():
    base = CausalKnowledge().require_edge("X0", "X1", lags=[1, 2])
    lc = base.resolve_lag_constraints(NAMES, range(1, 5))
    assert {(0, 1, 3), (0, 1, 4)} <= lc.forbidden
    k = (
        CausalKnowledge()
        .require_edge("X0", "X1", lags=[1, 2])
        .forbid_edge("X0", "X1", 2)
    )
    lc2 = k.resolve_lag_constraints(NAMES, range(1, 5))
    assert (0, 1, 1) in lc2.required
    assert {(0, 1, 2), (0, 1, 3), (0, 1, 4)} <= lc2.forbidden


def test_pcmci_accepts_two_way_feedback_priors(chain_df):
    k = CausalKnowledge().require_edge("X0", "X1").require_edge("X1", "X0")
    G, info = _quiet(run_pcmci, chain_df, L, knowledge=k)
    assert G[0, 1, 1:].any() and G[1, 0, 1:].any()
    # PCMCI+ orients lag 0, so the same priors are ambiguous there
    with pytest.raises(ValueError, match="at lag 0"):
        run_pcmciplus(chain_df, L, knowledge=k)


def test_lges_any_lag0_picks_never_form_a_cycle(chain_df):
    k = (
        CausalKnowledge()
        .require_edge("X0", "X1", lags=[0, 1])
        .require_edge("X1", "X2", lags=[0, 1])
        .require_edge("X2", "X0", lags=[0, 1])
    )
    G, info = _quiet(lges_discovery, chain_df, L, knowledge=k)
    lag0 = nx.DiGraph([(i, j) for i in range(4) for j in range(4) if G[i, j, 0]])
    assert nx.is_directed_acyclic_graph(lag0)
    with pytest.raises(ValueError, match="cycle"):
        lges_discovery(
            chain_df,
            L,
            knowledge=CausalKnowledge()
            .require_edge("X0", "X1", lags=0)
            .require_edge("X1", "X2", lags=0)
            .require_edge("X2", "X0", lags=0),
        )


def test_pcmciplus_rescue_never_fixes_a_lag0_cycle():
    # noise data: all three priors are rescued; seed 6 used to pick lag 0 for
    # each, and tigramite raised on the cyclic link assumptions
    rng = np.random.default_rng(6)
    df = pd.DataFrame(rng.standard_normal((400, 4)), columns=["A", "B", "C", "D"])
    k = (
        CausalKnowledge()
        .require_edge("A", "B", lags=[0, 1])
        .require_edge("B", "C", lags=[0, 1])
        .require_edge("C", "A", lags=[0, 1])
    )
    G, info = _quiet(run_pcmciplus, df, 1, knowledge=k)
    assert len(info["knowledge_unsupported"]) == 3
    lag0 = nx.DiGraph(
        [(i, j) for i in range(4) for j in range(4) if G[i, j, 0] and not G[j, i, 0]]
    )
    assert nx.is_directed_acyclic_graph(lag0)


def test_legacy_required_edge_outside_search_raises(chain_df):
    k = CausalKnowledge().add_required_edge("X0", "X1", 5, 0)
    with pytest.raises(ValueError, match="not among the searched lags"):
        k.resolve_lag_constraints(NAMES, range(0, 4), legacy_edges=True)
    with pytest.raises(ValueError, match="not among the searched lags"):
        lges_discovery(chain_df, L, knowledge=k)
    k0 = CausalKnowledge().add_required_edge("X0", "X1", 0, 0)
    with pytest.raises(ValueError, match="not among the searched lags"):
        run_pcmci(chain_df, L, tau_min=1, knowledge=k0)
    # CDNOTS keeps passing legacy edges through BackgroundKnowledge unchanged
    lc = k.resolve_lag_constraints(NAMES, range(0, 4))
    assert lc.required == set()


@pytest.mark.parametrize("fn", [run_cdnots, run_cdnots_plus])
def test_cdnots_any_pins_never_form_a_lag0_cycle(fn):
    # noise data: all three priors are kept by the veto; pinning each one's
    # lag-0 copy used to orient a directed lag-0 cycle
    df = pd.DataFrame(
        np.random.default_rng(0).standard_normal((400, 3)), columns=list("ABC")
    )
    k = (
        CausalKnowledge()
        .require_edge("A", "B", lags=[0, 1])
        .require_edge("B", "C", lags=[0, 1])
        .require_edge("C", "A", lags=[0, 1])
    )
    res = _quiet(fn, df, _ci(), num_lags=1, include_C=False, knowledge=k)
    G = res.cg_tig
    for a, b in [(0, 1), (1, 2), (2, 0)]:
        assert G[a, b].any()  # every prior is honoured at some lag
    lag0 = nx.DiGraph(
        [(i, j) for i in range(3) for j in range(3) if G[i, j, 0] and not G[j, i, 0]]
    )
    assert nx.is_directed_acyclic_graph(lag0)


def _pcmci_rescue_case(chain_df, **kw):
    k = CausalKnowledge().require_edge("X3", "X1", lags=[1, 2])
    base = run_pcmci(chain_df, L, max_conds_py=1, max_conds_px=0, **kw)[1]
    info = _quiet(
        run_pcmci, chain_df, L, knowledge=k, max_conds_py=1, max_conds_px=0, **kw
    )[1]
    assert info["knowledge_unsupported"]  # X3 is noise: rescued
    return base, info


def test_pcmci_rescued_parent_is_inside_the_conditioning_cap(chain_df):
    base, info = _pcmci_rescue_case(chain_df)
    # X1's other lagged links are retested conditioning on the rescued parent
    other = [(i, t) for i in range(4) for t in range(1, L + 1) if i != 3]
    assert any(info["p_matrix"][i, 1, t] != base["p_matrix"][i, 1, t] for i, t in other)


def test_pcmci_rescue_updates_confidence_intervals(chain_df):
    _, info = _pcmci_rescue_case(
        chain_df, ci_test="tigramite:parcorr", ci_kwargs={"confidence": "analytic"}
    )
    conf, val = info["conf_matrix"], info["val_matrix"]
    assert conf is not None
    # every retested link into X1 carries the interval of its own statistic:
    # the analytic ParCorr interval is (nearly) symmetric in Fisher z around it
    lo, hi, v = conf[:, 1, 1:, 0], conf[:, 1, 1:, 1], val[:, 1, 1:]
    np.testing.assert_allclose(
        np.arctanh(lo) + np.arctanh(hi), 2 * np.arctanh(v), atol=5e-3
    )


def test_resolver_two_way_lag0_includes_legacy_required():
    k = CausalKnowledge().add_required_edge("X1", "X0", 0, 0)
    k.require_edge("X0", "X1", lags=0)
    with pytest.raises(ValueError, match="at lag 0"):
        k.resolve_lag_constraints(NAMES, range(0, 4))


def test_pcmciplus_any_works_with_fdr(chain_df):
    k = CausalKnowledge().require_edge("X3", "X1", lags=[1, 2])
    G, info = _quiet(run_pcmciplus, chain_df, L, knowledge=k, fdr_method="fdr_bh")
    assert G[3, 1, 1:3].any() and info["knowledge_unsupported"]


def test_cdnots_gapped_lag_list_refuses_legacy_edges_with_ranges(chain_df):
    k = CausalKnowledge().add_required_edge("X0", "X1", 1, 0)
    k.forbid_edge("X0", "X1", lags=2)
    with pytest.raises(ValueError, match="gapped lag_list"):
        run_cdnots(chain_df, _ci(), lag_list=[2, 4], include_C=False, knowledge=k)


def test_pcmci_one_way_lag0_forbid_raises_on_any_pairs(chain_df):
    k = CausalKnowledge().forbid_edge("X3", "X1", lags=0)
    k.require_edge("X3", "X1", lags=[1, 2])
    with pytest.raises(ValueError, match="cannot forbid one direction at lag 0"):
        run_pcmci(chain_df, L, knowledge=k)


def test_any_groups_untested_copy_is_undecided():
    # CDNOTS+ phase 1 never tests the lag-0 copy: removing every tested
    # (lagged) copy must keep the best one, without counting a veto yet
    groups = AnyLagGroups({(0, 1): (0, 1, 2)}, 2, ["a", "b"], [0, 1, 2])
    cg = _FakeCG(6, [(0, 1), (1, 2), (1, 4)])  # lag-0, lag-1, lag-2 copies
    groups.record(2, 1, 0.4)
    groups.record(4, 1, 0.9)
    assert groups.veto(cg, [(2, 1), (4, 1)]) == {(1, 2)}
    assert groups.vetoed == set()


def test_cdnots_plus_any_with_lag0_is_not_always_kept_at_lag0():
    kept = set()
    for seed in range(10):
        x = np.random.default_rng(seed).standard_normal((500, 4))
        for t in range(3, 500):
            x[t, 1] += 0.6 * x[t - 3, 0]
        df = pd.DataFrame(x, columns=NAMES)
        k = CausalKnowledge().require_edge("X3", "X1")  # noise pair, lags=None
        G = _quiet(_cd, run_cdnots_plus, df, knowledge=k).cg_tig
        assert G[3, 1].sum() == 1
        kept.add(int(np.flatnonzero(G[3, 1])[0]))
    assert kept - {0}  # lagged copies compete; it used to be lag 0 every time


def test_require_all_without_positive_lags_raises():
    k = CausalKnowledge().require_edge("X0", "X1", quantifier="all")
    with pytest.raises(ValueError, match="no lag >= 1"):
        k.resolve_lag_constraints(NAMES, [0])


def test_cdnots_plus_veto_kept_copy_survives_the_conditioning_cap(chain_df):
    # X3 is noise: phase 1 removes every lag copy of X3 -> X1 but the veto
    # keeps one; with max_conds_py=1 it must still condition X1's MCI tests
    k = CausalKnowledge().require_edge("X3", "X1", lags=[1, 2])
    res = _quiet(
        _cd, run_cdnots_plus, chain_df, knowledge=k, max_conds_py=1, return_pvals=True
    )
    (v,) = res.knowledge_unsupported
    node = 3 + 4 * v["kept_lags"][0]
    others = [
        Z for j, parent, Z, _p in res.pvals if int(j) == 1 and int(parent) != node
    ]
    assert any(node in {int(z) for z in Z} for Z in others)


def test_pcmci_link_assumptions_show_rescued_links(chain_df):
    k = CausalKnowledge().require_edge("X3", "X1", lags=[1, 2])
    _, info = _quiet(run_pcmci, chain_df, L, knowledge=k)
    (v,) = info["knowledge_unsupported"]
    assert info["link_assumptions"][1][(3, -v["kept_lags"][0])] == "-->"


def test_pcmci_explicit_lag0_in_any_range_raises(chain_df):
    k = CausalKnowledge().require_edge("X3", "X1", lags=[0, 1])
    with pytest.raises(ValueError, match="does not orient lag-0"):
        run_pcmci(chain_df, L, knowledge=k)
    # lags=None leaves lag 0 out quietly; PCMCI+ accepts the explicit range
    _quiet(run_pcmci, chain_df, L, knowledge=CausalKnowledge().require_edge("X3", "X1"))
    _quiet(run_pcmciplus, chain_df, L, knowledge=k)


def test_pcmciplus_orienting_a_found_lag0_link_is_not_a_violation():
    # X0 -> X1 at lag 0 only: PCMCI+ finds X0 o-o X1 but cannot orient it
    rng = np.random.default_rng(0)
    x = rng.standard_normal((500, 2))
    x[:, 1] += 0.8 * x[:, 0]
    df = pd.DataFrame(x, columns=["X0", "X1"])
    _, base = run_pcmciplus(df, 1)
    assert str(base["graph_raw"][0, 1, 0]) in ("o-o", "x-x")
    k = CausalKnowledge().require_edge("X0", "X1", lags=[0, 1])
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        G, info = run_pcmciplus(df, 1, knowledge=k)
    assert G[0, 1, 0] == 1 and G[1, 0, 0] == 0
    assert info["knowledge_unsupported"] == []


@pytest.mark.parametrize("ci", ["parcorr", "gcm"])
def test_cdnots_any_with_early_stop_matches_full_search(chain_df, ci):
    """skeleton_early_stop must not change which lag a "require any" group keeps:
    group copies are searched fully, so the veto sees the same max p-values,
    and uncapped the graph equals skeleton_early_stop=False (batched and sequential)."""
    from causalts.ci_tests.gcm import GCM

    k = CausalKnowledge().require_edge("X3", "X1", lags=[1, 2, 3])

    def run(es):
        test = _ci() if ci == "parcorr" else GCM(np.asarray(chain_df))
        return _quiet(
            run_cdnots,
            chain_df,
            test,
            num_lags=L,
            include_C=False,
            knowledge=k,
            stable=True,
            max_combinations=None,
            skeleton_early_stop=es,
        )

    off, es = run(False), run(True)
    assert off.knowledge_unsupported[0]["kept_lags"] == (
        es.knowledge_unsupported[0]["kept_lags"]
    )
    assert np.array_equal(off.cg_tig, es.cg_tig)


def test_ancestral_knowledge_is_an_alias_of_causal_knowledge():
    import causalts
    from causalts.cdnots import AncestralKnowledge as A2

    assert causalts.AncestralKnowledge is causalts.CausalKnowledge is A2
    assert isinstance(causalts.AncestralKnowledge(), causalts.CausalKnowledge)
    assert repr(causalts.CausalKnowledge()).startswith("CausalKnowledge(")


def test_old_method_names_are_wrappers():
    a = (
        CausalKnowledge()
        .add_required_ancestor("X0", "X1")
        .add_forbidden_ancestor("X1", "X0")
    )
    b = CausalKnowledge().require_ancestor("X0", "X1").forbid_ancestor("X1", "X0")
    assert a._required_ancestors == b._required_ancestors == [("X0", "X1")]
    assert a._forbidden_ancestors == b._forbidden_ancestors == [("X1", "X0")]
    with pytest.raises(ValueError, match="quantifier"):
        CausalKnowledge().require_edge("X0", "X1", quantifier="some")
    with pytest.raises(TypeError):
        CausalKnowledge().require_edge("X0", "X1", mode="any")
