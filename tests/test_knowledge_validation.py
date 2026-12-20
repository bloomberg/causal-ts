# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""One resolver validates all edge knowledge: impossible legacy requirements,
lag-0 cycles and duplicate names raise in every consumer; evidence ranking
for "require any" never prefers a missing or NaN p-value; a forbidden lag-0
direction is never left possible."""

import warnings

import numpy as np
import pandas as pd
import pytest

from causalts.cdnots.ancestral import CausalKnowledge
from causalts.ci_tests import ParCorr


def _ci():
    return ParCorr(np.zeros((2, 2)), device="cpu")


def _df(cols=("X", "Y", "Z"), seed=0, T=200):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.normal(size=(T, len(cols))), columns=list(cols))


def _legacy_required(*edge):
    return CausalKnowledge()._add_legacy_edge(True, *edge)


# --- #3: legacy CDNOTS requirements ------------------------------------------


@pytest.mark.parametrize("runner", ["run_cdnots", "run_cdnots_plus"])
@pytest.mark.parametrize(
    "edge, match",
    [
        (("X", "Y", 3, 0), "not among the searched lags"),
        (("X", "Y", 0, 1), "backwards in time"),
    ],
)
def test_cdnots_impossible_legacy_require_raises(runner, edge, match):
    from causalts.cdnots import phase3_utils

    run = getattr(phase3_utils, runner)
    with pytest.raises(ValueError, match=match):
        run(
            _df(),
            _ci(),
            num_lags=1,
            include_C=False,
            knowledge=_legacy_required(*edge),
        )


def test_cdnots_impossible_legacy_require_raises_on_the_mixed_path():
    from causalts.cdnots.phase3_utils import run_cdnots

    kn = _legacy_required("X", "Y", 3, 0).forbid_edge("Z", "X", lags=1)
    with pytest.raises(ValueError, match="not among the searched lags"):
        run_cdnots(_df(), _ci(), num_lags=1, include_C=False, knowledge=kn)


def test_cdnots_legacy_slots_under_a_gapped_lag_list_still_validate_as_slots():
    """Legacy lags are window slots: with lag_list=[1, 3] there are
    slots 0..2, so slot 2 is valid and slot 3 is not."""
    from causalts.cdnots.phase3_utils import _resolve_knowledge

    args = (None, ["X", "Y", "Z"], 2, False, 0)
    _resolve_knowledge(_legacy_required("X", "Y", 2, 0), *args, lags=[0, 1, 3])
    with pytest.raises(ValueError, match="not among the searched lags"):
        _resolve_knowledge(_legacy_required("X", "Y", 3, 0), *args, lags=[0, 1, 3])


# --- #4: contexts --------------------------------------------------------------


# --- #5: Cedar target_var --------------------------------------------------------


def test_cedar_target_var_refuses_an_any_lag_range_on_another_effect():
    from causalts.cedar.discovery import run_cedar

    df = _df(("X0", "X1", "X2"), seed=5, T=300)
    kn = CausalKnowledge().require_edge("X0", "X1", lags=[1, 2], quantifier="any")
    with pytest.raises(ValueError, match="target_var='X2'"):
        run_cedar(df, _ci(), 2, target_var="X2", knowledge=kn)


def test_cedar_target_var_keeps_a_fixed_lag_require_on_another_effect():
    from causalts.cedar.discovery import run_cedar

    df = _df(("X0", "X1", "X2"), seed=5, T=300)
    kn = CausalKnowledge().require_edge("X0", "X1", lags=1)
    r = run_cedar(df, _ci(), 2, target_var="X2", knowledge=kn)
    assert r.cg_tig[0, 1, 1] == 1


def test_cedar_accepts_legacy_edges_with_a_none_lag():
    """make_knowledge stores Cedar's (cause, effect, None) triples with a None
    lag; the shared resolver reads them as every lag (required: lags >= 1)."""
    from causalts.cedar.discovery import run_cedar

    df = _df(("X0", "X1", "X2"), seed=5, T=300)
    kn = CausalKnowledge()._add_legacy_edge(True, "X0", "X2", None, 0)
    kn._add_legacy_edge(False, "X1", "X2", None, 0)
    r = run_cedar(df, _ci(), 2, knowledge=kn)
    assert r.cg_tig[0, 2, 1:].all() and not r.cg_tig[1, 2].any()
    lc = kn.resolve_lag_constraints(["X0", "X1", "X2"], range(3), legacy_edges=True)
    assert lc.required == {(0, 2, 1), (0, 2, 2)}
    assert lc.forbidden == {(1, 2, 0), (1, 2, 1), (1, 2, 2)}


# --- #6: lag-0 cycles -------------------------------------------------------------


def _three_cycle(legacy=False):
    kn = CausalKnowledge()
    for c, e in [("A", "B"), ("B", "C"), ("C", "A")]:
        if legacy:
            kn._add_legacy_edge(True, c, e, 0, 0)
        else:
            kn.require_edge(c, e, lags=0)
    return kn


@pytest.mark.parametrize("legacy", [False, True])
def test_resolver_refuses_a_required_lag0_three_cycle(legacy):
    with pytest.raises(ValueError, match="A -> B -> C -> A"):
        _three_cycle(legacy).resolve_lag_constraints(["A", "B", "C"], range(2))


def test_resolver_counts_a_collapsed_any_lag_group_in_the_cycle():
    kn = (
        CausalKnowledge()
        .require_edge("A", "B", lags=0)
        .require_edge("B", "C", lags=0)
        .require_edge("C", "A", lags=[0, 1])
        .forbid_edge("C", "A", lags=1)
    )
    with pytest.raises(ValueError, match="directed cycle"):
        kn.resolve_lag_constraints(["A", "B", "C"], range(2))


def test_resolver_accepts_an_acyclic_lag0_chain():
    kn = CausalKnowledge().require_edge("A", "B", lags=0).require_edge("B", "C", lags=0)
    lc = kn.resolve_lag_constraints(["A", "B", "C"], range(2))
    assert lc.required == {(0, 1, 0), (1, 2, 0)}


@pytest.mark.parametrize("algo", ["cdnots", "cdnots+", "cedar"])
def test_algorithms_refuse_a_required_lag0_cycle(algo):
    from causalts.cdnots.phase3_utils import run_cdnots, run_cdnots_plus
    from causalts.cedar.discovery import run_cedar

    df = _df(("A", "B", "C"))
    with pytest.raises(ValueError, match="directed cycle"):
        if algo == "cedar":
            run_cedar(df, _ci(), 1, include_lag0=True, knowledge=_three_cycle())
        else:
            run = run_cdnots if algo == "cdnots" else run_cdnots_plus
            run(df, _ci(), num_lags=1, include_C=False, knowledge=_three_cycle())


# --- duplicate names ------------------------------------------------------


def test_resolver_refuses_duplicate_names():
    kn = CausalKnowledge().forbid_edge("Y", "X", lags=1)
    with pytest.raises(ValueError, match="duplicate variable names"):
        kn.resolve_lag_constraints(["X", "Y", "X"], range(2))


@pytest.mark.tigramite
def test_pcmciplus_refuses_duplicate_names_with_knowledge():
    from causalts.tigramite_discovery import run_pcmciplus

    kn = CausalKnowledge().forbid_edge("Y", "X", lags=1)
    with pytest.raises(ValueError, match="duplicate variable names"):
        run_pcmciplus(_df(("X", "Y", "X")), tau_max=1, knowledge=kn)


# --- #1: PCMCI one-way lag-0 forbid -----------------------------------------------


@pytest.mark.tigramite
@pytest.mark.parametrize("lags", [0, None])
def test_pcmci_refuses_a_one_way_lag0_forbid(monkeypatch, lags):
    from tigramite.pcmci import PCMCI

    from causalts.tigramite_discovery import run_pcmci

    def boom(*a, **k):
        raise AssertionError("tigramite ran")

    monkeypatch.setattr(PCMCI, "run_pcmci", boom)
    kn = CausalKnowledge().forbid_edge("X", "Y", lags=lags)
    with pytest.raises(ValueError, match=r"lags=range\(1, tau_max \+ 1\)"):
        run_pcmci(_df(), tau_max=1, tau_min=0, knowledge=kn)


@pytest.mark.tigramite
def test_pcmci_accepts_a_two_way_lag0_forbid_and_positive_lag_ranges():
    from causalts.tigramite_discovery import run_pcmci

    kn = CausalKnowledge().forbid_edge("X", "Y", lags=0).forbid_edge("Y", "X", lags=0)
    G, _ = run_pcmci(_df(), tau_max=1, tau_min=0, knowledge=kn)
    assert not G[0, 1, 0] and not G[1, 0, 0]
    kn = CausalKnowledge().forbid_edge("X", "Y", lags=range(1, 2))
    run_pcmci(_df(), tau_max=1, tau_min=0, knowledge=kn)


# --- PCMCI rescue never prefers NaN ------------------------------------------


@pytest.mark.parametrize("nan_lag", [1, 2])
def test_pick_rescues_ranks_finite_p_values_first(nan_lag):
    from causalts.tigramite_discovery import _pick_rescues

    d, L = 2, 3
    graph = np.full((d, d, L), "", dtype="<U3")
    G = np.zeros((d, d, L), dtype=int)
    p = np.ones((d, d, L))
    p[0, 1, 1] = p[0, 1, 2] = 0.02
    p[0, 1, nan_lag] = np.nan
    pick = _pick_rescues({(0, 1): (1, 2)}, {}, graph, G, p)
    assert pick[(0, 1)] == 3 - nan_lag


# --- AnyLagGroups evidence ----------------------------------------------------


class _G:
    nodes = list(range(9))

    def get_edge(self, a, b):
        return (a, b)  # every edge present


class _CG:
    G = _G()


def _pinned(records):
    from causallearn.graph.GraphNode import GraphNode

    from causalts.cdnots.lag_groups import AnyLagGroups

    ag = AnyLagGroups({(0, 1): (1, 2)}, 3, ["X0", "X1", "X2"], [0, 1, 2])
    for slot, p, untested in records:
        ag.record(slot * 3, 1, p, untested=untested)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        bk, viol = ag.pin(_CG(), None)
    kept = [
        s for s in (1, 2) if bk.is_required(GraphNode(f"X{s * 3}"), GraphNode("X1"))
    ]
    return kept, viol, w


def test_pin_ranks_a_never_tested_copy_last():
    kept, _, _ = _pinned([(2, 0.02, False)])
    assert kept == [2]


def test_pin_ignores_an_abstained_query():
    from causalts.ci_tests.abstain import UNTESTED_P

    kept, _, _ = _pinned([(1, UNTESTED_P, True), (2, 0.02, False)])
    assert kept == [2]


def test_pin_reports_a_kept_copy_without_evidence():
    kept, viol, w = _pinned([])
    assert len(kept) == 1 and len(viol) == 1
    assert any("the kept lag was never tested" in str(x.message) for x in w)


def test_skeleton_flags_abstained_queries():
    from causalts.cdnots.skeleton_discovery import _abstained

    class Abst:
        def is_untested(self, x, y, S):
            return list(S) == [2]

    assert _abstained(Abst(), 0, 1, (2,))
    assert not _abstained(Abst(), 0, 1, ())
    assert not _abstained(object(), 0, 1, (2,))


# --- #7: contexts forbidden direction ----------------------------------------------


def test_cedar_refuses_a_cell_required_and_forbidden_by_legacy_edges():
    from causalts.cedar.discovery import run_cedar

    kn = CausalKnowledge()._add_legacy_edge(True, "X0", "X1", 1, 0)
    kn._add_legacy_edge(False, "X0", "X1", 1, 0)
    with pytest.raises(ValueError, match="required and also forbidden"):
        run_cedar(_df(("X0", "X1", "X2")), _ci(), 2, knowledge=kn)


def test_deprecation_hint_for_a_none_lag_require_says_all():
    with pytest.warns(DeprecationWarning, match="lags=None, quantifier='all'"):
        CausalKnowledge().add_required_edge("X0", "X1", None, 0)
    with pytest.warns(DeprecationWarning) as rec:
        CausalKnowledge().add_forbidden_edge("X0", "X1", None, 0)
    assert "quantifier" not in str(rec[0].message)
