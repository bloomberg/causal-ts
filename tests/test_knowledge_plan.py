# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""The compiled constraint plan (CausalKnowledge.compile) and the fixes that
came with it: Cedar's jointly acyclic lag-0 choices, legacy lag=None,
a fixed require outside an any-lag range, duplicate names."""

import dataclasses
import importlib.util
import warnings

import numpy as np
import pandas as pd
import pytest

from causalts import run_cdnots, run_cdnots_plus
from causalts.cdnots.ancestral import (
    CausalKnowledge,
    ConstraintPlan,
    ConstraintSource,
)
from causalts.cedar import run_cedar
from causalts.cedar.discovery import Cedar
from causalts.ci_tests import ParCorr
from causalts.lges import lges_discovery
from causalts.tigramite_discovery import run_pcmci, run_pcmciplus

needs_tigramite = pytest.mark.skipif(
    importlib.util.find_spec("tigramite") is None, reason="needs tigramite"
)

NAMES = ["A", "B", "C", "D"]
pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


def _ci():
    return ParCorr(np.zeros((2, 2)), device="cpu")


@pytest.fixture
def df3():
    rng = np.random.default_rng(0)
    return pd.DataFrame(rng.standard_normal((400, 3)), columns=["A", "B", "C"])


def _mixed():
    return (
        CausalKnowledge()
        .forbid_edge("A", "B", lags=[1, 2])
        .forbid_edge("D", "A")
        .require_edge("C", "D", lags=1)
        .require_edge("B", "C", lags=[1, 2, 3])
        .require_edge("A", "C", quantifier="all")
        .add_forbidden_edge("D", "B", 0, 2)
        .add_required_edge("A", "D", 2, 0)
        .require_ancestor("A", "D")
        .forbid_ancestor("D", "A")
    )


# ---------------------------------------------------------------------------
# the plan itself
# ---------------------------------------------------------------------------


def test_plan_is_frozen_and_idempotent():
    k = _mixed()
    plan = k.compile(NAMES, range(4))
    assert isinstance(plan, ConstraintPlan)
    with pytest.raises(dataclasses.FrozenInstanceError):
        plan.required = frozenset()
    assert k.compile(NAMES, range(4)) == plan
    assert isinstance(plan.forbidden, frozenset) and isinstance(
        plan.required, frozenset
    )
    assert plan.var_names == tuple(NAMES) and plan.lags == (0, 1, 2, 3)
    # a later call on the knowledge leaves the compiled plan alone
    k.forbid_edge("C", "A")
    assert plan == _mixed().compile(NAMES, range(4))


def test_plan_cells_and_no_overlap():
    plan = _mixed().compile(NAMES, range(4))
    assert not plan.forbidden & plan.required
    assert {(0, 1, 1), (0, 1, 2)} <= plan.forbidden
    assert {(3, 0, lg) for lg in range(4)} <= plan.forbidden
    assert (1, 3, 2) in plan.forbidden  # legacy backwards forbid D(t-0) <- B(t-2)
    assert {(2, 3, 1), (0, 3, 2)} <= plan.required
    assert {(0, 2, lg) for lg in (1, 2, 3)} <= plan.required
    assert plan.any_lags == {(1, 2): (1, 2, 3)}
    assert (1, 2, 0) in plan.forbidden  # outside the any range: restricted
    assert plan.required_ancestors == (("A", "D"),)
    assert plan.forbidden_ancestors == (("D", "A"),)
    assert plan.kinds() == _mixed().kinds()


def test_plan_provenance_names_the_calls():
    plan = _mixed().compile(NAMES, range(4))
    [src] = plan.sources_of("required", (0, 3, 2))
    assert src.method == "add_required_edge" and src.raw == (2, 0)
    assert src.label() == "add_required_edge('A', 'D', 2, 0)"
    [src] = plan.sources_of("forbidden", (1, 2, 0))
    assert src.method == "require_edge" and src.lags == (1, 2, 3)
    [src] = plan.sources_of("any", (1, 2))
    assert src.quantifier == "any"
    assert plan.sources_of("forbidden", (3, 0, 2))[0].lags is None
    # two calls behind one cell
    k = CausalKnowledge().forbid_edge("A", "B", 1).forbid_edge("A", "B")
    srcs = k.compile(NAMES, range(3)).sources_of("forbidden", (0, 1, 1))
    assert [s.index for s in srcs] == [0, 1]


def test_sources_of_is_indexed_and_plan_still_pickles():
    import pickle

    plan = _mixed().compile(NAMES, range(4))
    assert plan.sources_of("required", (0, 3, 2)) == plan.sources_of(
        "required", (0, 3, 2)
    )
    assert plan.sources_of("required", (3, 3, 3)) == []
    assert pickle.loads(pickle.dumps(plan)) == plan


def test_check_supported_rejects_a_non_knowledge_object():
    from causalts.knowledge_support import check_supported

    with pytest.raises(TypeError, match="must be a CausalKnowledge"):
        check_supported({0: {}}, "LPCMCI")


def test_both_given_guard_follows_kinds(df3, monkeypatch):
    from causalts.cdnots.phase3_utils import make_background_knowledge

    # a constraint call stored outside the raw lists (as a shorthand may be)
    # is still an edge constraint for the knowledge + background_knowledge rule
    k = CausalKnowledge()
    monkeypatch.setattr(
        CausalKnowledge,
        "_forbid_sources",
        lambda self: [ConstraintSource("forbid_edge", 0, "A", "B", (1,))],
    )
    bk = make_background_knowledge(["A", "B", "C"], 1, include_C=False)
    with pytest.raises(ValueError, match="background_knowledge is also given"):
        run_cdnots(
            df3,
            _ci(),
            num_lags=1,
            include_C=False,
            knowledge=k,
            background_knowledge=bk,
        )


def test_every_source_produces_cells_or_is_vacuous():
    k = _mixed().forbid_edge("A", "B", lags=7).forbid_edge("C", "C", lags=0)
    plan = k.compile(NAMES, range(4))
    produced = {i for _key, idx in plan.provenance for i in idx}
    vacuous = set(plan.vacuous)
    assert produced | vacuous == set(range(len(plan.sources)))
    assert {plan.sources[i].label() for i in vacuous} == {
        "forbid_edge('A', 'B', lags=[7])",
        "forbid_edge('C', 'C', lags=[0])",
    }
    assert len(plan.sources) == len(k._sources())


def test_plan_requested_lag_domain_is_kept():
    plan = (
        CausalKnowledge().forbid_edge("A", "B").require_edge("B", "C", lags=[1, 3])
    ).compile(NAMES, [1, 2, 3])
    by_method = {s.method: s for s in plan.sources}
    assert by_method["forbid_edge"].lags is None
    assert by_method["require_edge"].lags == (1, 3)
    assert {(0, 1, 1), (0, 1, 2), (0, 1, 3)} <= plan.forbidden
    with pytest.raises(ValueError, match="outside the searched"):
        CausalKnowledge().require_edge("B", "C", lags=[1, 3]).compile(NAMES, [1, 2])


# ---------------------------------------------------------------------------
# finding 8: a fixed require outside an any-lag range of the same pair
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("first", ["range", "fixed"])
def test_fixed_require_outside_any_range_raises(first):
    k = CausalKnowledge()
    calls = {
        "range": lambda: k.require_edge("A", "B", lags=[1, 2]),
        "fixed": lambda: k.require_edge("A", "B", lags=3),
    }
    calls[first]()
    calls["fixed" if first == "range" else "range"]()
    with pytest.raises(ValueError, match="outside the range"):
        k.compile(NAMES, range(4))


@needs_tigramite
def test_fixed_require_outside_any_range_raises_in_algorithms():
    rng = np.random.default_rng(1)
    df = pd.DataFrame(rng.standard_normal((200, 4)), columns=NAMES)
    k = CausalKnowledge().require_edge("A", "B", lags=[1, 2])
    k.require_edge("A", "B", lags=3, quantifier="all")
    with pytest.raises(ValueError, match="outside the range"):
        lges_discovery(df, 3, knowledge=k)
    # inside the range it satisfies the group
    ok = CausalKnowledge().require_edge("A", "B", lags=[1, 2])
    ok.require_edge("A", "B", lags=2)
    plan = ok.compile(NAMES, range(4))
    assert plan.any_groups == () and (0, 1, 2) in plan.required


@pytest.mark.tigramite
def test_fixed_require_outside_any_range_raises_in_pcmciplus():
    rng = np.random.default_rng(1)
    df = pd.DataFrame(rng.standard_normal((200, 4)), columns=NAMES)
    k = CausalKnowledge().require_edge("A", "B", lags=[1, 2])
    k.require_edge("A", "B", lags=3, quantifier="all")
    with pytest.raises(ValueError, match="outside the range"):
        run_pcmciplus(df, 3, knowledge=k)


# ---------------------------------------------------------------------------
# finding 7: legacy lag=None is expanded once, end to end
# ---------------------------------------------------------------------------


def test_legacy_none_lag_compiles_to_every_lag():
    k = CausalKnowledge().add_forbidden_edge("A", "B", None)
    k.add_required_edge("B", "C", None)
    plan = k.compile(NAMES, range(3))
    assert {(0, 1, lg) for lg in range(3)} <= plan.forbidden
    assert {(1, 2, 1), (1, 2, 2)} <= plan.required and (1, 2, 0) not in plan.required
    with pytest.raises(ValueError, match="no lag >= 1"):
        CausalKnowledge().add_required_edge("A", "B", None).compile(NAMES, [0])


def test_gapped_window_legacy_require_error_names_slots(df3):
    k = CausalKnowledge().add_required_edge("A", "B", 3, 0)
    with pytest.raises(ValueError, match="window slots, not lags"):
        k.compile(["A", "B", "C"], [0, 1, 3], legacy_window=[0, 1, 3])
    with pytest.raises(ValueError, match="window slots, not lags"):
        run_cdnots(df3, _ci(), lag_list=[1, 3], knowledge=k, include_C=False)


@pytest.mark.parametrize("runner", [run_cdnots, run_cdnots_plus])
def test_cdnots_legacy_none_lag(df3, runner):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        kf = CausalKnowledge().add_forbidden_edge("A", "B", None)
        assert not runner(df3, _ci(), num_lags=2, knowledge=kf).cg_tig[0, 1].any()
        kr = CausalKnowledge().add_required_edge("A", "B", None)
        g = runner(df3, _ci(), num_lags=2, knowledge=kr).cg_tig
    assert g[0, 1, 1:].all()


# ---------------------------------------------------------------------------
# finding 9: duplicate names raise before any name lookup
# ---------------------------------------------------------------------------


def test_duplicate_names_raise(df3):
    with pytest.raises(ValueError, match="duplicate variable names"):
        CausalKnowledge().require_ancestor("A", "B").compile(["A", "A", "B"], [0, 1])
    dup = df3.copy()
    dup.columns = ["A", "A", "C"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match="duplicate variable names"):
            run_cedar(dup, _ci(), 2, forbidden=[("A", "C", 1)])
        with pytest.raises(ValueError, match="duplicate variable names"):
            run_cedar(
                dup, _ci(), 2, knowledge=CausalKnowledge().forbid_edge("C", "A", 1)
            )


# ---------------------------------------------------------------------------
# finding 1: Cedar's dynamic any-lag choices are jointly acyclic at lag 0
# ---------------------------------------------------------------------------

_CYCLE = {(0, 1), (1, 2), (2, 0)}


def _cycle_knowledge():
    return (
        CausalKnowledge()
        .require_edge("A", "B", lags=[0, 1])
        .require_edge("B", "C", lags=[0, 1])
        .require_edge("C", "A", lags=[0, 1])
    )


def _lag0_acyclic(g, pairs):
    import networkx as nx

    arcs = [(c, e) for c, e in pairs if g[c, e, 0]]
    return nx.is_directed_acyclic_graph(nx.DiGraph(arcs))


def test_cedar_rescue_lag0_choices_are_acyclic(df3, monkeypatch):
    orig = Cedar._test_at_lag

    def fake(self, c, t, w, *a, **kw):  # lag 0 strongest, never accepted
        res = orig(self, c, t, w, *a, **kw)
        if (c, t) in _CYCLE and res is not None:
            return (1e-4 if w == 0 else 0.5, 0.3, 0.0, res[3])
        return res

    monkeypatch.setattr(Cedar, "_test_at_lag", fake)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = run_cedar(
            df3, _ci(), 2, knowledge=_cycle_knowledge(), include_lag0=True, prune=False
        )
    g = r.cg_tig
    assert _lag0_acyclic(g, _CYCLE)
    assert all(g[c, e, :2].any() for c, e in _CYCLE)  # every group kept a lag
    assert sum(g[c, e, 0] for c, e in _CYCLE) == 2


def test_cedar_mci_pin_lag0_choices_are_acyclic(df3, monkeypatch):
    orig, orig_ci = Cedar._test_at_lag, Cedar._ci_on

    def fake(self, c, t, w, *a, **kw):  # lag 0 accepted, lag 1 not
        res = orig(self, c, t, w, *a, **kw)
        if (c, t) in _CYCLE and res is not None:
            return (1e-4, 0.3, 1.0, res[3]) if w == 0 else (0.5, 0.1, 0.0, res[3])
        return res

    def fake_ci(self, data, cols, n, *a, label=None, **kw):  # MCI removes all
        if label is not None and label[3] == "mci" and label[:2] in _CYCLE:
            return (0.9, 0.0)
        return orig_ci(self, data, cols, n, *a, label=label, **kw)

    monkeypatch.setattr(Cedar, "_test_at_lag", fake)
    monkeypatch.setattr(Cedar, "_ci_on", fake_ci)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = run_cedar(df3, _ci(), 2, knowledge=_cycle_knowledge(), include_lag0=True)
    g = r.cg_tig
    assert _lag0_acyclic(g, _CYCLE)
    assert all(g[c, e, :2].any() for c, e in _CYCLE)
    # the positive lag that replaced lag 0 is marked untested (NaN; lag 0 was
    # accepted first, so lag 1 never got a Cond1 test), not rejected (1.0)
    [(c, e)] = [(c, e) for c, e in _CYCLE if g[c, e, 1]]
    assert np.isnan(r.pvalue_matrix[c, e, 1])


@pytest.mark.parametrize("runner", [run_cdnots, run_cdnots_plus])
def test_require_ancestor_force_add_respects_a_forbidden_edge(df3, runner):
    # independent noise: no A ~> B path, so require_ancestor would force-add
    # A(t-1) -> B, which forbid_edge rules out; the miss is reported instead
    k = CausalKnowledge().forbid_edge("A", "B").require_ancestor("A", "B")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = runner(df3, _ci(), num_lags=1, include_C=False, knowledge=k)
    assert not r.cg_tig[0, 1].any()
    assert ("A", "B") in r.ancestral_violations["required"]


def test_cdnots_check_ignores_data_oriented_lag0_group_copies():
    # all three groups pinned at lag 1; their lag-0 copies were oriented by
    # the data into a cycle, which is not the knowledge's doing
    from types import SimpleNamespace

    from causalts.cdnots.phase3_utils import _check_cdnots_output

    plan = _cycle_knowledge().compile(["A", "B", "C"], range(2))
    g = np.zeros((3, 3, 2), dtype=int)
    for c, e in _CYCLE:
        g[c, e, 0] = g[c, e, 1] = 1
    _check_cdnots_output(SimpleNamespace(knowledge_plan=plan, cg_tig=g))
    g[0, 1, :] = 0  # a group with no witness is still caught
    with pytest.raises(RuntimeError, match="has no lag"):
        _check_cdnots_output(SimpleNamespace(knowledge_plan=plan, cg_tig=g))


def test_cedar_never_readds_a_forbidden_legacy_self_lag():
    rng = np.random.default_rng(3)
    x = rng.standard_normal((500, 3))
    for t in range(1, 500):
        x[t] += 0.7 * x[t - 1]  # strong AR(1): include_autoreg adds X->X at lag 1
    df = pd.DataFrame(x, columns=["A", "B", "C"])
    k = CausalKnowledge().add_forbidden_edge("A", "A", 1, 0)
    assert (0, 0, 1) in k.compile(["A", "B", "C"], range(3)).forbidden
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = run_cedar(df, _ci(), 2, knowledge=k)
    assert r.cg_tig[0, 0, 1] == 0
    assert r.cg_tig[1, 1, 1] == 1  # other self-lags still added


def test_cedar_required_and_forbidden_lists_clash_up_front(df3):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match="required and also forbidden"):
            Cedar(df3, _ci(), 2, forbidden=[("A", "B", None)], required=[("A", "B", 1)])
        k = CausalKnowledge().add_required_edge("A", "B", 1, 0)
        with pytest.raises(ValueError, match="required and also forbidden"):
            Cedar(df3, _ci(), 2, knowledge=k, forbidden=[("A", "B", 1)])
        for lag in (5, -1):
            with pytest.raises(ValueError, match="exceeds max_lag|>= 0"):
                Cedar(df3, _ci(), 2, required=[("A", "B", lag)])


def test_cedar_discovered_lag0_witnesses_are_jointly_acyclic(df3, monkeypatch):
    # every group's lag 0 is accepted by discovery and survives MCI: the
    # witnesses never go through the rescue or the pin
    orig, orig_ci = Cedar._test_at_lag, Cedar._ci_on

    def fake(self, c, t, w, *a, **kw):
        res = orig(self, c, t, w, *a, **kw)
        if (c, t) in _CYCLE and res is not None:
            return (1e-4, 0.3, 1.0, res[3]) if w == 0 else (0.5, 0.1, 0.0, res[3])
        return res

    def fake_ci(self, data, cols, n, *a, label=None, **kw):  # MCI keeps them
        if label is not None and label[3] == "mci" and label[:2] in _CYCLE:
            return (1e-6, 0.5)
        return orig_ci(self, data, cols, n, *a, label=label, **kw)

    monkeypatch.setattr(Cedar, "_test_at_lag", fake)
    monkeypatch.setattr(Cedar, "_ci_on", fake_ci)
    for prune in (True, False):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = run_cedar(
                df3,
                _ci(),
                2,
                knowledge=_cycle_knowledge(),
                include_lag0=True,
                prune=prune,
            )
        g = r.cg_tig
        assert _lag0_acyclic(g, _CYCLE), prune
        assert all(g[c, e, :2].any() for c, e in _CYCLE)


def test_cedar_lag0_only_choice_closing_a_cycle_raises(df3):
    # required A -> B, B -> C at lag 0; C -> A can only be lag 0 (its lag 1 is
    # forbidden), which closes the cycle: the plan's fixed-lag check raises
    k = (
        CausalKnowledge()
        .require_edge("A", "B", lags=0)
        .require_edge("B", "C", lags=0)
        .require_edge("C", "A", lags=[0, 1])
        .forbid_edge("C", "A", lags=1)
    )
    with pytest.raises(ValueError, match="cycle"):
        run_cedar(df3, _ci(), 1, knowledge=k, include_lag0=True)


def test_cedar_required_list_lag0_cycle_raises_up_front(df3):
    k = CausalKnowledge().require_edge("A", "B", lags=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match="directed cycle"):
            Cedar(
                df3, _ci(), 1, knowledge=k, required=[("B", "A", 0)], include_lag0=True
            )
        with pytest.raises(ValueError, match="directed cycle"):
            Cedar(
                df3,
                _ci(),
                1,
                required=[("A", "B", 0), ("B", "A", 0)],
                include_lag0=True,
            )
        # a group that forbidden= collapses to lag 0 closes the cycle
        k3 = (
            CausalKnowledge()
            .require_edge("A", "B", lags=[0, 1])
            .require_edge("B", "C", lags=0)
            .require_edge("C", "A", lags=0)
        )
        with pytest.raises(ValueError, match="directed cycle"):
            Cedar(
                df3,
                _ci(),
                1,
                knowledge=k3,
                forbidden=[("A", "B", 1)],
                include_lag0=True,
            )


# ---------------------------------------------------------------------------
# result.knowledge_plan
# ---------------------------------------------------------------------------


@needs_tigramite
def test_results_carry_the_plan(df3):
    k = CausalKnowledge().forbid_edge("A", "B", lags=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for res in (
            run_cdnots(df3, _ci(), num_lags=2, knowledge=k),
            run_cdnots_plus(df3, _ci(), num_lags=2, knowledge=k),
            run_cedar(df3, _ci(), 2, knowledge=k),
        ):
            assert isinstance(res.knowledge_plan, ConstraintPlan)
            assert (0, 1, 1) in res.knowledge_plan.forbidden
        _, info = lges_discovery(df3, 2, knowledge=k)
        assert (0, 1, 1) in info["knowledge_plan"].forbidden
        for res in (run_cdnots(df3, _ci(), num_lags=2), run_cedar(df3, _ci(), 2)):
            assert res.knowledge_plan is None


@pytest.mark.tigramite
def test_pcmci_results_carry_the_plan(df3):
    k = CausalKnowledge().forbid_edge("A", "B", lags=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = run_pcmci(df3, 2, knowledge=k, tau_min=1, return_result=True)
        assert isinstance(res.knowledge_plan, ConstraintPlan)
        assert (0, 1, 1) in res.knowledge_plan.forbidden
        assert run_pcmci(df3, 2, return_result=True).knowledge_plan is None
        _, info = run_pcmciplus(df3, 2, knowledge=k)
        assert info["knowledge_plan"].lags == (0, 1, 2)


# ---------------------------------------------------------------------------
# round-4 fixes: undirected lag-0 pairs vs one-way forbids; gapped windows
# ---------------------------------------------------------------------------


def test_output_check_fails_an_undirected_pair_with_a_one_way_forbid():
    from causalts.cdnots.ancestral import check_plan_output

    g = np.zeros((2, 2, 2), dtype=int)
    g[0, 1, 0] = g[1, 0, 0] = 1  # A - B undirected: still permits A -> B
    with pytest.raises(RuntimeError, match="forbidden A -> B at lag 0"):
        check_plan_output(g, {(0, 1, 0)}, set(), [], ["A", "B"], "X", cpdag_lag0=True)
    with pytest.raises(RuntimeError, match="required A -> B at lag 0 is missing"):
        check_plan_output(g, set(), {(0, 1, 0)}, [], ["A", "B"], "X", cpdag_lag0=True)
    with pytest.raises(RuntimeError, match="has no lag"):
        check_plan_output(
            g, set(), set(), [((0, 1), (0,))], ["A", "B"], "X", cpdag_lag0=True
        )
    g[1, 0, 0] = 0  # now directed A -> B: the forbid still breaks
    with pytest.raises(RuntimeError, match="forbidden"):
        check_plan_output(g, {(0, 1, 0)}, set(), [], ["A", "B"], "X", cpdag_lag0=True)
    check_plan_output(g, {(1, 0, 0)}, {(0, 1, 0)}, [], ["A", "B"], "X", cpdag_lag0=True)


def _abd():
    rng = np.random.default_rng(0)
    T = 800
    a = rng.standard_normal(T)
    b = a + rng.standard_normal(T)
    d = a + b + rng.standard_normal(T)
    return pd.DataFrame({"A": a, "B": b, "D": d})


@pytest.mark.parametrize("runner", [run_cdnots, run_cdnots_plus])
def test_cdnots_removes_a_pair_whose_allowed_direction_closes_a_cycle(runner):
    # A -> B -> D required, A -> D forbidden; the data keep A - D, and D -> A
    # would close a cycle: the pair is removed, never left undirected
    k = (
        CausalKnowledge()
        .require_edge("A", "B", lags=0)
        .require_edge("B", "D", lags=0)
        .forbid_edge("A", "D", lags=0)
    )
    r = runner(_abd(), _ci(), num_lags=1, include_C=False, knowledge=k)
    m = r.to_marks()
    assert m[0, 2, 0] == m[2, 0, 0] == ""
    assert (m[0, 1, 0], m[1, 2, 0]) == ("-->", "-->")


def _gapped_plan():
    return (
        CausalKnowledge()
        .require_edge("A", "B", lags=3)
        .forbid_edge("B", "A", lags=3)
        .compile(["A", "B"], [0, 1, 3])
    )


def test_cdnots_output_check_runs_on_a_gapped_window():
    from types import SimpleNamespace

    from causalts.cdnots.phase3_utils import _check_cdnots_output

    plan = _gapped_plan()
    g = np.zeros((2, 2, 3), dtype=int)  # slots for lags 0, 1, 3
    g[0, 1, 2] = 1
    _check_cdnots_output(SimpleNamespace(knowledge_plan=plan, cg_tig=g))
    g[0, 1, 2] = 0  # required A -> B at lag 3 dropped
    with pytest.raises(RuntimeError, match="required A -> B at lag 3 is missing"):
        _check_cdnots_output(SimpleNamespace(knowledge_plan=plan, cg_tig=g))
    g[0, 1, 2] = g[1, 0, 2] = 1  # forbidden B -> A at lag 3 present
    with pytest.raises(RuntimeError, match="forbidden B -> A at lag 3"):
        _check_cdnots_output(SimpleNamespace(knowledge_plan=plan, cg_tig=g))


def test_cdnots_output_check_sees_undirected_pairs_dropped_from_cg_tig():
    # CDNOTS+ drops an undirected lag-0 pair from cg_tig; the marks keep it
    from types import SimpleNamespace

    from causalts.cdnots.phase3_utils import _check_cdnots_output

    plan = CausalKnowledge().forbid_edge("A", "B", lags=0).compile(["A", "B"], [0, 1])
    g = np.zeros((2, 2, 2), dtype=int)
    marks = np.full((2, 2, 2), "", dtype="<U3")
    marks[0, 1, 0] = marks[1, 0, 0] = "o-o"
    res = SimpleNamespace(knowledge_plan=plan, cg_tig=g, to_marks=lambda: marks)
    with pytest.raises(RuntimeError, match="forbidden A -> B at lag 0"):
        _check_cdnots_output(res)


@pytest.mark.parametrize(
    "lags, exc",
    [
        ([0.5, 1], TypeError),
        ([1.0, 2], TypeError),
        ([True, 2], TypeError),
        (["1"], TypeError),
        ("01", TypeError),
        (None, TypeError),
        ([-1, 0, 1], ValueError),
        ([], ValueError),
    ],
)
def test_compile_rejects_a_bad_lag_domain(lags, exc):
    k = CausalKnowledge().require_edge("A", "B", lags=1)
    with pytest.raises(exc, match="compile lags"):
        k.compile(["A", "B"], lags)


@pytest.mark.parametrize(
    "default, exc, msg",
    [
        ([1, 5], ValueError, "not in the compile lags"),
        ([0.5], TypeError, "default_lags"),
        ([True], TypeError, "default_lags"),
        ([], ValueError, "default_lags"),
    ],
)
def test_compile_rejects_a_bad_default_lags(default, exc, msg):
    """default_lags is checked like lags and must be a subset of them; a lag
    outside used to be dropped silently, 0.5 read as 0."""
    k = CausalKnowledge().forbid_edge("A", "B")
    with pytest.raises(exc, match=msg):
        k.compile(["A", "B"], [0, 1, 2], default_lags=default)


def test_compile_accepts_numpy_integer_lags():
    k = CausalKnowledge().require_edge("A", "B", lags=np.int64(2))
    plan = k.compile(["A", "B"], np.arange(3))
    assert plan.lags == (0, 1, 2) and all(type(lg) is int for lg in plan.lags)
    assert plan.required == frozenset({(0, 1, 2)})
    assert k.compile(["A", "B"], 2).lags == (2,)


@pytest.mark.parametrize("bad", [1.0, 0.5, True, "1", [1, 2.0], -1, []])
def test_edge_lag_arguments_share_the_strict_normalizer(bad):
    exc = ValueError if bad in (-1, []) else TypeError
    with pytest.raises(exc):
        CausalKnowledge().forbid_edge("A", "B", lags=bad)
    with pytest.raises(exc):
        CausalKnowledge().require_edge("A", "B", lags=bad)


@pytest.mark.parametrize("bad", [0.5, 1.0, True, "1", -1])
def test_legacy_edge_lags_are_strict(bad):
    exc = ValueError if bad == -1 else TypeError
    with pytest.raises(exc, match="cause_lag"):
        CausalKnowledge().add_forbidden_edge("A", "B", bad, 0)
    with pytest.raises(exc, match="effect_lag"):
        CausalKnowledge().add_required_edge("A", "B", 1, bad)


@pytest.mark.parametrize(
    "kw, exc, match",
    [
        ({"required": [("A", "A", 0)]}, ValueError, "lag-0 self-loop"),
        ({"forbidden": [("A", "A", 0)]}, ValueError, "lag-0 self-loop"),
        ({"required": [("A", "B", 0)], "include_lag0": False}, ValueError, "lag 0"),
        ({"required": [("A", "B", 1.5)]}, TypeError, "integer"),
        ({"required": [("A", "B", 1.0)]}, TypeError, "integer"),
        ({"forbidden": [("A", "B", True)]}, TypeError, "integer"),
        ({"forbidden": [("A", "B", -1)]}, ValueError, ">= 0"),
        ({"required": [("A", "B", 5)]}, ValueError, "exceeds max_lag"),
        ({"forbidden": [("A", "B")]}, ValueError, "triples"),
        ({"required": [("A", "B", 1, 0)]}, ValueError, "triples"),
        ({"forbidden": [("A", "Z", 1)]}, ValueError, "unknown variable 'Z'"),
        ({"required": [("Z", "B", None)]}, ValueError, "unknown variable 'Z'"),
    ],
)
def test_cedar_deprecated_lists_are_validated_like_knowledge(df3, kw, exc, match):
    kw = {"include_lag0": True, **kw}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(exc, match=match):
            Cedar(df3, _ci(), 2, **kw)


def test_cedar_deprecated_lists_warn_with_the_removal_release(df3):
    with pytest.warns(DeprecationWarning, match="removed in 0.31"):
        Cedar(df3, _ci(), 2, forbidden=[("A", "B", np.int64(1))])


@pytest.mark.parametrize("cols", [None, [10, 20, 30]])
def test_lges_knowledge_names_integer_column_labels(cols):
    # default pandas columns are integers 0..d-1; knowledge names them as such
    rng = np.random.default_rng(0)
    x = rng.standard_normal((300, 3))
    df = pd.DataFrame(x) if cols is None else pd.DataFrame(x, columns=cols)
    a, b, c = df.columns
    k = CausalKnowledge().require_edge(a, b, lags=1).forbid_edge(c, a)
    G, info = lges_discovery(df, max_lag=1, knowledge=k)
    assert G[0, 1, 1] == 1 and not G[2, 0].any()
    assert info["knowledge_plan"].var_names == tuple(df.columns)


def test_cedar_out_of_range_forbidden_list_entries_stay_no_ops(df3):
    # as knowledge=: a forbid with no searched lag has nothing to forbid
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Cedar(df3, _ci(), 2, forbidden=[("A", "B", 5)])
        Cedar(df3, _ci(), 2, forbidden=[("A", "B", 0)], include_lag0=False)


def test_cdnots_output_check_follows_an_unsorted_lag_list():
    # lag_list=[3, 1]: slot 1 is lag 3, slot 2 is lag 1 (plan.lags is sorted)
    from types import SimpleNamespace

    from causalts.cdnots.phase3_utils import _check_cdnots_output

    plan = (
        CausalKnowledge().require_edge("A", "B", lags=3).compile(["A", "B"], [0, 3, 1])
    )
    g = np.zeros((2, 2, 3), dtype=int)
    g[0, 1, 1] = 1
    res = SimpleNamespace(knowledge_plan=plan, cg_tig=g, lag_list=[3, 1])
    _check_cdnots_output(res)
    g[0, 1, 1], g[0, 1, 2] = 0, 1
    with pytest.raises(RuntimeError, match="required A -> B at lag 3 is missing"):
        _check_cdnots_output(res)


def test_make_knowledge_legacy_lags_are_strict():
    with pytest.raises(TypeError, match="cause_lag"):
        CausalKnowledge()._add_legacy_edge(True, "A", "B", 1.5, 0)


def test_cedar_legacy_lag0_require_needs_lag0_searched(df3):
    k = CausalKnowledge().add_required_edge("A", "B")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(
            ValueError, match=r"add_required_edge\('A', 'B', 0, 0\): lag 0 is not"
        ):
            Cedar(df3, _ci(), 2, knowledge=k)
        Cedar(df3, _ci(), 2, knowledge=k, include_lag0=True)


@pytest.mark.parametrize("runner", [run_cdnots, run_cdnots_plus])
def test_cdnots_reports_a_knowledge_dropped_pair(runner):
    k = (
        CausalKnowledge()
        .require_edge("A", "B", lags=0)
        .require_edge("B", "D", lags=0)
        .forbid_edge("A", "D", lags=0)
    )
    with pytest.warns(UserWarning, match="knowledge removed lag-0 adjacencies"):
        r = runner(_abd(), _ci(), num_lags=1, include_C=False, knowledge=k)
    assert r.knowledge_dropped == [
        ("D", "A", 0, "allowed direction closes a lag-0 cycle")
    ]
    r0 = runner(_abd(), _ci(), num_lags=1, include_C=False)
    assert r0.knowledge_dropped == []


def test_a_compiled_plan_is_not_accepted_as_knowledge(df3):
    plan = CausalKnowledge().forbid_edge("A", "B").compile(["A", "B", "C"], range(3))
    with pytest.raises(TypeError, match="not a compiled ConstraintPlan"):
        run_cdnots(df3, _ci(), num_lags=1, include_C=False, knowledge=plan)
    with pytest.raises(TypeError, match="not a compiled ConstraintPlan"):
        Cedar(df3, _ci(), 2, knowledge=plan)


@pytest.mark.parametrize("runner", [run_cdnots, run_cdnots_plus])
@pytest.mark.parametrize(
    "lag_list, match",
    [
        ([1, 1], "repeated lag"),
        ([0, 1], ">= 1"),
        ([2, 1, 2], "repeated lag"),
        ([], "must not be empty"),
    ],
)
def test_cdnots_rejects_a_lag_list_that_aliases_slots(df3, runner, lag_list, match):
    # [1, 1] gives slots for lags 0, 1, 1: a forbid at lag 1 reached one copy
    kn = CausalKnowledge().forbid_edge("A", "B", lags=1)
    with pytest.raises(ValueError, match=match):
        runner(df3, _ci(), lag_list=lag_list, include_C=False, knowledge=kn)


@pytest.mark.parametrize("runner", [run_cdnots, run_cdnots_plus])
def test_cdnots_lag_list_lags_are_strict_integers(df3, runner):
    with pytest.raises(TypeError, match="each of lag_list"):
        runner(df3, _ci(), lag_list=[1, 2.0], include_C=False)


def test_cdnots_keeps_an_unsorted_unique_lag_list(df3):
    r = run_cdnots(df3, _ci(), lag_list=[3, 1], include_C=False)
    assert list(r.lag_list) == [3, 1] and r.cg_tig.shape[2] == 3


@pytest.mark.parametrize(
    "window, exc, match",
    [
        ([], ValueError, "must not be empty"),
        ([0, 1, 1], ValueError, "repeated lag"),
        ([0, 1.0], TypeError, "each of legacy_window"),
    ],
)
def test_compile_rejects_a_bad_legacy_window(window, exc, match):
    kn = CausalKnowledge().add_required_edge("A", "B", 2, 0)
    with pytest.raises(exc, match=match):
        kn.compile(["A", "B"], [0, 1], legacy_edges=True, legacy_window=window)


def test_compile_keeps_the_legacy_window_order():
    kn = CausalKnowledge().add_required_edge("A", "B", 1, 0)
    plan = kn.compile(["A", "B"], [0, 3, 1], legacy_edges=True, legacy_window=[0, 3, 1])
    assert plan.required == {(0, 1, 3)}  # slot 1 is lag 3


def test_cedar_rejects_an_observed_column_named_like_its_c_node(df3):
    df = df3.rename(columns={"C": "C_lin"})
    with pytest.raises(ValueError, match=r"\['C_lin'\].*generated C node"):
        run_cedar(df, _ci(), 2, include_C=True, c_preset="linear")
    run_cedar(df, _ci(), 2, include_C=False)  # no generated node, no clash
