# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""CDNOTS+ with gaps: queries answered on reduced conditioning sets.

A reduced-set independence may remove an edge (separating set = the set
tested); a reduced-set dependence or an untestable query is no answer: it
keeps the edge, changes no strength or p-value record, and is an unknown
collider vote. Statuses are those of the latest call.
"""

import numpy as np
import pandas as pd
import pytest
from causallearn.graph.Edge import Edge
from causallearn.graph.Endpoint import Endpoint

from causalts.cdnots import phase3_utils as P3
from causalts.cdnots.lag_refine import refine_lagged
from causalts.cdnots.phase3_utils import run_cdnots_plus
from causalts.cdnots.skeleton_discovery import (
    initialize_graph,
    mci_skeleton,
    skeleton_discovery_pervar,
)
from causalts.cdnots.uc_sepset import uc_sepset
from causalts.ci_tests.abstain import (
    UNTESTED_P,
    AbstainingCIT,
    ReducingCIT,
    min_removal_plan,
    sequential_drops,
)
from causalts.ci_tests.cit_test import CIUntestableError
from causalts.ci_tests.parcorr import ParCorr

U = "U"  # an insufficient-samples answer
N = "N"  # a numerical failure


class _Table:
    """Fake strict test answering from ``table[(X, Y, sorted Z)]``.

    A value is ``(p, stat)``, ``U`` / ``N`` (raise), or a list of those
    consumed one per call (the last one repeats). Missing keys answer
    ``default``. Calls are logged.
    """

    def __init__(self, table=None, default=(0.001, 0.5)):
        self.table, self.default, self.calls = dict(table or {}), default, []
        self.strict_untestable = True
        self.data = None

    def __call__(self, X, Y, Z=None):
        key = (X, Y, tuple(sorted(int(v) for v in (Z or ()))))
        self.calls.append(key)
        val = self.table.get(key, self.table.get((Y, X, key[2]), self.default))
        if isinstance(val, list):
            val = val.pop(0) if len(val) > 1 else val[0]
        if val == U:
            raise CIUntestableError("insufficient_samples", "fake", 10)
        if val == N:
            raise CIUntestableError("numerical_failure", "fake", 100)
        return val


def _plan(table):
    """A plan from ``{(X, Y, sorted Z): [candidate set, ...]}``."""

    def plan(X, Y, Z, data=None, protect=frozenset()):
        for c in table.get((X, Y, tuple(sorted(Z))), []):
            yield tuple(c), None

    return plan


def _wrapped(table, plan=None):
    inner = _Table(table)
    return AbstainingCIT(ReducingCIT(inner, _plan(plan or {}))), inner


# --------------------------------------------------------------- the wrappers


def test_reducing_cit_answers_on_a_candidate_and_reports_the_set():
    test, inner = _wrapped({(0, 1, (3, 5, 7)): U, (0, 1, (3, 5)): U}, None)
    test.inner.plan = sequential_drops(lambda X, Y, Z: [7, 5])
    assert test(0, 1, [3, 5, 7]) == (0.001, 0.5)
    assert inner.calls == [(0, 1, (3, 5, 7)), (0, 1, (3, 5)), (0, 1, (3,))]
    oc = test.last_outcome
    assert (oc.status, oc.requested, oc.tested) == ("reduced", (3, 5, 7), (3,))
    assert test.reduced == [(0, 1, (3, 5, 7), (3,))]
    assert test.untested == []


def test_the_smallest_set_failing_abstains():
    test, _ = _wrapped({(0, 1, (3, 7)): U, (0, 1, (3,)): U}, {(0, 1, (3, 7)): [[3]]})
    assert test(0, 1, [3, 7]) == (UNTESTED_P, 0.0)
    assert test.last_outcome.status == "untestable"
    assert test.is_untested(0, 1, [3, 7])
    assert test.reduced == []


def test_a_numerical_failure_is_not_reduced_and_is_the_reason():
    test, inner = _wrapped({(0, 1, (3, 7)): N}, {(0, 1, (3, 7)): [[3]]})
    test(0, 1, [3, 7])
    assert len(inner.calls) == 1
    assert test.untested_counts == {"numerical_failure": 1}
    # a numerical failure on a reduced set is the recorded reason too
    test, _ = _wrapped({(0, 1, (5, 7)): U, (0, 1, (5,)): N}, {(0, 1, (5, 7)): [[5]]})
    test(0, 1, [5, 7])
    assert test.untested_counts == {"numerical_failure": 1}


def test_the_memo_returns_the_result_with_its_set():
    test, inner = _wrapped({(0, 1, (3, 5)): U}, {(0, 1, (3, 5)): [[3]]})
    test(0, 1, [3, 5])
    n = len(inner.calls)
    test(0, 1, [3, 5])
    assert len(inner.calls) == n + 1  # the full set is retried, the plan is not
    assert test.last_outcome.tested == (3,)


def test_reduced_then_data_switch_then_full_success():
    inner = _Table({(0, 1, (3, 5)): [U, (0.2, 0.1)]})
    test = AbstainingCIT(ReducingCIT(inner, _plan({(0, 1, (3, 5)): [[3]]})))
    test(0, 1, [3, 5])
    assert test.status(0, 1, [3, 5]).status == "reduced"
    test.data = None  # a new array (e.g. the deep MCI embedding)
    assert test.status(0, 1, [3, 5]) is None  # not carried to the new array
    assert test(0, 1, [3, 5]) == (0.2, 0.1)
    assert test.last_outcome.status == "full"
    assert test.status(0, 1, [3, 5]) is None
    assert not test.is_untested(0, 1, [3, 5])


def test_untestable_then_later_full_success_same_phase():
    inner = _Table({(0, 1, (3,)): [U, (0.2, 0.1)]})
    test = AbstainingCIT(inner)
    test(0, 1, [3])
    assert test.is_untested(0, 1, [3])
    test(0, 1, [3])
    assert not test.is_untested(0, 1, [3])
    assert test.untested == [(0, 1, (3,), "insufficient_samples")]  # audit list


def test_the_reverse_orientation_updates_the_same_query():
    inner = _Table({(0, 1, (3,)): U, (1, 0, (3,)): (0.2, 0.1)})
    test = AbstainingCIT(inner)
    test(0, 1, [3])
    assert test.is_untested(1, 0, [3])
    test(1, 0, [3])
    assert not test.is_untested(0, 1, [3])


def test_batch_statuses_are_the_latest():
    class _Batch(_Table):
        def batch_test(self, tests):
            return [self(X, Y, Z) for X, Y, Z in tests]

    # The batch fails as a whole on the first U; queries are then retried
    # one by one, so (0, 1, {3, 5}) is untestable on its first two calls.
    inner = _Batch({(0, 1, (3, 5)): [U, U, (0.2, 0.1)], (0, 2, ()): U})
    test = AbstainingCIT(ReducingCIT(inner, _plan({(0, 1, (3, 5)): [[3]]})))
    test.batch_test([(0, 1, [3, 5]), (0, 2, [])])
    assert [o.status for o in test.last_outcomes] == ["reduced", "untestable"]
    test.data = None
    test.batch_test([(0, 1, [3, 5])])
    assert [o.status for o in test.last_outcomes] == ["full"]
    assert test.status(0, 1, [3, 5]) is None


def test_a_new_phase_does_not_inherit_statuses():
    inner = _Table({(0, 1, (3,)): U})
    test = AbstainingCIT(inner)
    test(0, 1, [3])
    test.set_context("mci", 0.01)
    assert not test.is_untested(0, 1, [3])


def test_outcome_counts_by_phase_and_kind():
    inner = _Table(
        {
            (0, 1, (3, 5)): U,
            (0, 1, (3,)): (0.5, 0.0),
            (0, 2, (3, 5)): U,
            (0, 2, (3,)): U,
        }
    )
    plan = _plan({(0, 1, (3, 5)): [[3]], (0, 2, (3, 5)): [[3]]})
    test = AbstainingCIT(ReducingCIT(inner, plan))
    test.set_context("mci", 0.01)
    test(0, 1, [3, 5])
    test(0, 1, [3, 5])
    test(0, 2, [3, 5])
    test(1, 2, [])
    counts = test.outcome_counts()["mci"]
    assert counts["reduced_indep"] == {"events": 2, "queries": 1}
    assert counts["untestable"] == {"events": 1, "queries": 1}
    assert counts["full"] == {"events": 1, "queries": 1}
    kinds = [e.kind for e in test.events]
    assert kinds == ["reduced_indep", "reduced_indep", "untestable"]
    assert test.events[0].dropped == (5,)


# ------------------------------------------------------ phase 1 and MCI rules


def _complete(n_nodes):
    return initialize_graph(np.zeros((20, n_nodes)), None)


def test_phase1_reduced_dependence_changes_no_strength_or_record():
    # 2 variables, lag 1: nodes 0, 1 at lag 0; 2, 3 at lag 1. Target 0 has
    # candidate parents 2 and 3.
    inner = _Table(
        {
            (2, 0, ()): [(0.001, 0.5), (0.001, 0.1)],  # 2nd call: reduced answer
            (3, 0, ()): [(0.001, 0.3), (0.5, 0.0)],
            (2, 0, (3,)): U,
            (3, 0, (2,)): U,
        }
    )
    plan = _plan({(2, 0, (3,)): [[]], (3, 0, (2,)): [[]]})
    test = AbstainingCIT(ReducingCIT(inner, plan))
    cg, pvals = skeleton_discovery_pervar(
        _complete(4),
        0.01,
        test,
        num_lags=1,
        show_progress=False,
        return_pvals=True,
        rank_hook=lambda *a: None,
    )
    # 2: reduced dependence -> kept, strength still 0.5 (not 0.1), no record
    assert 2 in cg.parent_order[0]
    assert cg.parent_strength[0][2] == 0.5
    assert not any(r[1] == 2 and r[2] == (3,) for r in pvals if r[0] == 0)
    # 3: reduced independence -> removed, separating set = the set tested
    assert 3 not in cg.parent_order[0]
    assert () in cg.sepset[3, 0] and (2,) not in cg.sepset[3, 0]
    assert (0, 3, (), 0.5) in pvals


def test_phase1_parent_without_a_full_answer_ranks_last():
    inner = _Table({(2, 0, ()): U, (3, 0, ()): (0.001, 0.3)})
    test = AbstainingCIT(inner)
    cg = skeleton_discovery_pervar(
        _complete(4),
        0.01,
        test,
        num_lags=1,
        show_progress=False,
        max_degree=0,
        rank_hook=lambda *a: None,
    )
    assert cg.parent_order[0] == [3, 2]
    assert cg.parent_strength[0][2] == 0.0


def _mci_graph():
    # nodes 0, 1 (lag 0), 2, 3 (lag 1); 0 - 1 contemporaneous, 2 -> 0, 3 -> 1
    cg = _complete(4)
    for e in list(cg.G.get_graph_edges()):
        cg.G.remove_edge(e)
    n = cg.G.nodes
    cg.G.add_edge(Edge(n[0], n[1], Endpoint.TAIL, Endpoint.TAIL))
    cg.G.add_directed_edge(n[2], n[0])
    cg.G.add_directed_edge(n[3], n[1])
    return cg


@pytest.mark.parametrize("p_reduced, kept", [(0.5, False), (0.001, True)])
def test_mci_reduced_answer(p_reduced, kept):
    table = {(1, 0, (2, 3)): U, (1, 0, (2,)): (p_reduced, 0.2)}
    plan = {(1, 0, (2, 3)): [[2]]}
    test, _ = _wrapped(table, plan)
    cg, pvals = mci_skeleton(
        _mci_graph(),
        test,
        0.01,
        {0: [2], 1: [3]},
        num_lags=1,
        include_C=False,
        num_c_cols=0,
        show_progress=False,
        return_pvals=True,
    )
    adjacent = cg.G.get_edge(cg.G.nodes[0], cg.G.nodes[1]) is not None
    assert adjacent == kept
    if kept:
        assert not any(r[:2] == (0, 1) for r in pvals)
    else:
        assert cg.sepset[1, 0] == [(2,)]
        assert (0, 1, (2,), 0.5) in pvals


# ---------------------------------------------------------- collider votes


def _triple(extra=False):
    # x=0 - y=1 - z=2 (unshielded), optionally w=3 - x
    cg = _complete(4 if extra else 3)
    for e in list(cg.G.get_graph_edges()):
        cg.G.remove_edge(e)
    n = cg.G.nodes
    pairs = [(0, 1), (1, 2)] + ([(0, 3)] if extra else [])
    for a, b in pairs:
        cg.G.add_edge(Edge(n[a], n[b], Endpoint.TAIL, Endpoint.TAIL))
    return cg


def _vote(cg, test):
    return uc_sepset(
        cg, priority=2, contemp_collider_rule="majority", ci_test=test, alpha=0.01
    )


def test_an_unknown_vote_that_could_change_the_class_leaves_it_ambiguous():
    # Subsets {} (separates, y absent) and {y} (untestable). Read as a
    # dependence, {y} would make x - y - z a collider.
    test, _ = _wrapped({(0, 2, ()): (0.5, 0.0), (0, 2, (1,)): U})
    out = _vote(_triple(), test)
    assert (0, 1, 2) not in out.collider_triples
    assert (0, 1, 2) in out.ambiguous_triples
    assert out.undecided_by_unknown == {(0, 1, 2)}


def test_an_unknown_vote_that_cannot_change_the_class_is_ignored():
    # {} and {w} separate without y, {y} untestable, {y, w} a full dependence:
    # every assignment of the unknown vote gives a collider (1/3 or 0/2).
    table = {
        (0, 2, ()): (0.5, 0.0),
        (0, 2, (1,)): U,
        (0, 2, (3,)): (0.5, 0.0),
        (0, 2, (1, 3)): (0.001, 0.5),
    }
    test, _ = _wrapped(table)
    out = _vote(_triple(extra=True), test)
    assert (0, 1, 2) in out.collider_triples


def test_votes_that_collapse_to_the_same_query_count_once():
    # {w} is answered on {} (a separating set already counted). Counted twice
    # it would tip the vote to a collider (1 of 3 sets with y); once, it is
    # a tie.
    table = {
        (0, 2, ()): (0.5, 0.0),
        (0, 2, (1,)): (0.5, 0.0),
        (0, 2, (3,)): U,
        (0, 2, (1, 3)): (0.001, 0.5),
    }
    test, _ = _wrapped(table, {(0, 2, (3,)): [[]]})
    out = _vote(_triple(extra=True), test)
    assert (0, 1, 2) not in out.collider_triples
    assert (0, 1, 2) in out.ambiguous_triples


def test_a_reduced_vote_reads_y_from_the_set_tested():
    # {} and {y} are full dependences; {w} is answered on {} (a dependence:
    # unknown); {y, w} is answered on {w} and separates. y is not in that
    # set, so it is a vote for a collider, and the unknown vote cannot
    # change that (0 of 1 or 0 of 2 separating sets hold y). (The fake's rows
    # differ between calls, so {w} is untestable once and answers later.)
    table = {
        (0, 2, ()): (0.001, 0.5),
        (0, 2, (1,)): (0.001, 0.5),
        (0, 2, (3,)): [U, (0.5, 0.0)],
        (0, 2, (1, 3)): U,
    }
    test, _ = _wrapped(table, {(0, 2, (3,)): [[]], (0, 2, (1, 3)): [[3]]})
    out = _vote(_triple(extra=True), test)
    assert (0, 1, 2) in out.collider_triples


# -------------------------------------------------------------- refinement


def _window(n_vars, num_lags, directed=()):
    cg = initialize_graph(np.zeros((20, n_vars * (num_lags + 1))), None)
    for e in list(cg.G.get_graph_edges()):
        cg.G.remove_edge(e)
    for a, b in directed:
        cg.G.add_directed_edge(cg.G.nodes[a], cg.G.nodes[b])
    return cg


# 2 variables, lag 1: nodes 0, 1 at lag 0; 2, 3 at lag 1. The MCI query of
# 0(t-1) -> 1(t) is 2 vs 1 given {1(t-1)=3, 0(t-2)=4}; that of 1(t-1) -> 0(t)
# is 3 vs 0 given {2, 5}, untestable here (the default answer).


def _refine_test(table, plan=None):
    inner = _Table(table, default=U)
    return AbstainingCIT(ReducingCIT(inner, _plan(plan or {})))


def test_full_success_after_a_reduced_answer_still_adds_back():
    test = _refine_test(
        {(2, 1, (3, 4)): [U, (1e-6, 0.9)], (2, 1, (3,)): (1e-6, 0.9)},
        {(2, 1, (3, 4)): [[3]]},
    )
    test(2, 1, [3, 4])  # an earlier phase: answered on {3}
    assert test.last_outcome.status == "reduced"
    test.data = None  # the refinement assigns the deep array
    cg = _window(2, 1)
    changes = refine_lagged(
        cg, test, 1, c_start=2, alpha_add=0.05, outcome=lambda: test.last_outcome
    )
    assert [(c["cause"], c["effect"], c["action"]) for c in changes] == [
        (0, 1, "added")
    ]


def test_a_reduced_answer_never_adds_back():
    test = _refine_test(
        {(2, 1, (3, 4)): U, (2, 1, (3,)): (1e-6, 0.9)}, {(2, 1, (3, 4)): [[3]]}
    )
    changes = refine_lagged(
        _window(2, 1),
        test,
        1,
        c_start=2,
        alpha_add=0.05,
        outcome=lambda: test.last_outcome,
    )
    assert changes == []


def test_a_reduced_dependence_neither_vetoes_nor_records_a_p_value():
    test = _refine_test(
        {(2, 1, (3, 4)): U, (2, 1, (3,)): (0.001, 0.5)}, {(2, 1, (3, 4)): [[3]]}
    )
    tested = {}
    changes = refine_lagged(
        _window(2, 1, directed=[(2, 1)]),
        test,
        1,
        c_start=2,
        alpha_veto=0.01,
        tested=tested,
        outcome=lambda: test.last_outcome,
    )
    assert changes == [] and tested == {}


def test_a_reduced_independence_vetoes_with_the_set_tested():
    test = _refine_test(
        {(2, 1, (3, 4)): U, (2, 1, (3,)): (0.5, 0.0)}, {(2, 1, (3, 4)): [[3]]}
    )
    changes = refine_lagged(
        _window(2, 1, directed=[(2, 1)]),
        test,
        1,
        c_start=2,
        alpha_veto=0.01,
        outcome=lambda: test.last_outcome,
    )
    assert [(c["action"], c["conds"]) for c in changes] == [("removed", [3])]


# ------------------------------------------------------------ drop rules


def test_min_removal_plan_fewest_removals_then_least_strength():
    # droppable a, b, c; rows: 10 complete, 20 missing only a, 20 missing only
    # b, 25 missing a and c. need 40 rows whatever stays.
    patterns = np.array([0b000, 0b001, 0b010, 0b101], dtype=np.uint64)
    counts = np.array([10, 20, 20, 25])
    need = lambda n_kept: 30  # noqa: E731
    strength = [0.9, 0.2, 0.1]
    y_side = [False, False, False]
    plans = min_removal_plan([7, 8, 9], strength, y_side, patterns, counts, need)
    # one removal: drop a -> 30 rows; drop b -> 30 rows; drop c -> 10. Both
    # a and b pass with one removal; b discards less strength.
    assert plans[0] == ((1,), 30)
    assert plans[1] == ((0,), 30)


def test_min_removal_plan_ties_keep_the_effects_parents():
    patterns = np.array([0b01, 0b10], dtype=np.uint64)
    counts = np.array([30, 30])
    plans = min_removal_plan(
        [7, 8], [0.5, 0.5], [True, False], patterns, counts, lambda n: 30
    )
    assert plans[0][0] == (1,)


def test_min_removal_plan_stages_agree():
    rng = np.random.default_rng(3)
    for _ in range(30):
        m = int(rng.integers(3, 9))
        patterns, counts = np.unique(
            rng.integers(0, 2**m, 60).astype(np.uint64), return_counts=True
        )
        strength = list(rng.random(m))
        y_side = list(rng.random(m) < 0.5)

        def need(n_kept):
            return 12 + n_kept

        exact = min_removal_plan(
            list(range(m)), strength, y_side, patterns, counts, need, budget=10**6
        )
        bottom = min_removal_plan(
            list(range(m)), strength, y_side, patterns, counts, need, budget=m
        )
        greedy = min_removal_plan(
            list(range(m)), strength, y_side, patterns, counts, need, budget=0
        )
        if not exact:
            assert not bottom and not greedy
            continue
        assert len(exact[0][0]) == len(bottom[0][0]) <= len(greedy[0][0])
        if len(bottom) > 0 and bottom[0][0] != exact[0][0]:
            # bottom-up was cut by the budget too: it must still pass
            assert bottom[0][1] >= need(m - len(bottom[0][0]))
        assert greedy[0][1] >= need(m - len(greedy[0][0]))


def _plan_for(rule, strengths, data, n_inst=3, c_start=3):
    return P3._reduction_plan(
        rule, n_inst, c_start, lambda v: strengths.get(v), all_rows=False
    )


def test_reduction_plan_min_strength_protects_effect_lag_and_c():
    # 2 variables + 1 C column per slice (n_inst=3, C at 2); lags 0-2.
    # Query X = var1 lag1 (node 4) vs Y = var0 lag0 (0), Z = {1 (lag 0,
    # protected), 2 (C, protected), 3 (var0 lag1, Y-side), 6 (var0 lag2,
    # X-side via var1's parent 3 shifted by 1)}.
    rng = np.random.default_rng(0)
    data = rng.standard_normal((100, 9))
    data[:75, 3] = np.nan  # Y's parent 3 observed on 25 rows only
    strengths = {0: {3: 0.9}, 1: {3: 0.1}}
    plan = P3._reduction_plan("min_strength", 3, 2, lambda v: strengths.get(v))
    cands = list(plan(4, 0, [1, 2, 3, 6], data))
    # dropping 6 does not help (3 is the gap); 3 must go, alone
    assert cands[0][0] == (1, 2, 6)
    assert cands[0][1]["sides"] == {"x": 0, "y": 1, "other": 0}
    tiered = P3._reduction_plan("tiered", 3, 2, lambda v: strengths.get(v))
    assert [c for c, _i in tiered(4, 0, [1, 2, 3, 6], data)] == [(1, 2, 3), (1, 2)]


def test_reduction_plan_prefers_the_weaker_node_at_equal_removals():
    rng = np.random.default_rng(0)
    data = rng.standard_normal((100, 9))
    data[:40, 3] = np.nan
    data[40:80, 6] = np.nan  # each of 3, 6 alone leaves 60 rows; both 20
    strengths = {0: {3: 0.9}, 1: {3: 0.1}}
    plan = P3._reduction_plan("min_strength", 3, 2, lambda v: strengths.get(v))
    cands = list(plan(4, 0, [1, 3, 6], data))
    assert cands[0][0] == (1, 3)  # drops X-side 6 (0.1), keeps Y-side 3 (0.9)
    strengths = {0: {3: 0.1}, 1: {3: 0.9}}
    plan = P3._reduction_plan("min_strength", 3, 2, lambda v: strengths.get(v))
    assert list(plan(4, 0, [1, 3, 6], data))[0][0] == (1, 6)


# ------------------------------------------------------------- end to end


def _heavy(seed=0, T=300, d=5, rate=0.6):
    rng = np.random.default_rng(seed)
    x = np.zeros((T, d))
    e = rng.standard_normal((T, d))
    for t in range(1, T):
        x[t] = 0.5 * x[t - 1] + e[t]
        x[t, 1:] += 0.4 * x[t - 1, :-1]
    df = pd.DataFrame(x, columns=[f"v{i}" for i in range(d)])
    return df.mask(rng.random(df.shape) < rate)


def _parcorr():
    return ParCorr(np.zeros((4, 3)), device="cpu")


def test_heavy_gaps_record_reduced_answers_and_outcome_counts(monkeypatch):
    df = _heavy()
    kw = dict(num_lags=2, include_C=False, show_progress=False, return_pvals=True)
    res = run_cdnots_plus(df, _parcorr(), **kw)
    info = res.impute_info
    assert info["reduced_queries"] == len(res.reduced_queries) > 0
    for x, y, z, zu in res.reduced_queries:
        assert set(zu) < set(z)
    oc = info["ci_outcomes"]
    assert {"phase1", "mci", "collider"} <= set(oc)
    assert any(k in oc[ph] for ph in oc for k in ("reduced_indep", "reduced_dep"))
    assert sum(info["reduced_dropped_by_side"].values()) >= len(res.reduced_queries)
    # Phase 1 ranks what it drops by its current strengths: every dropped
    # node is a ranked parent of the effect (none "unranked").
    p1 = [e for e in res.ci_audit if e.phase == "phase1" and e.sides]
    assert p1 and all(e.sides["other"] == 0 and e.sides["y"] > 0 for e in p1)
    # ... and only the effect's: no other target's strengths leak in, so the
    # choice does not depend on the order targets are processed in.
    assert all(e.sides["x"] == 0 for e in p1)
    # no reduced-set dependence in the p-value records
    dep = {
        (e.y, e.x, e.requested)
        for e in res.ci_audit
        if e.kind in ("reduced_dep", "untestable", "numerical_failure")
    }
    full_or_indep = {
        (e.y, e.x, e.requested) for e in res.ci_audit if e.kind == "reduced_indep"
    }
    for r in res.pvals:
        key = (r[0], r[1], tuple(sorted(r[2])))
        assert key not in dep or key in full_or_indep or r[3] != 0.0

    # Without the fallback every such query abstains and keeps its edge.
    monkeypatch.setattr(P3, "_REDUCE_RULE", None)
    res0 = run_cdnots_plus(df, _parcorr(), **kw)
    assert res0.reduced_queries == []
    assert len(res0.untested_queries) > len(res.untested_queries)
    assert "reduced_indep" not in str(res0.impute_info["ci_outcomes"])
    assert res0.impute_info["collider_undecided_unknown"] >= 0


def test_tiered_rule_runs_end_to_end(monkeypatch):
    monkeypatch.setattr(P3, "_REDUCE_RULE", "tiered")
    res = run_cdnots_plus(_heavy(1), _parcorr(), num_lags=2, include_C=False)
    assert res.impute_info["reduced_queries"] == len(res.reduced_queries)


def test_complete_data_has_no_audit():
    df = _heavy(rate=0.0)
    res = run_cdnots_plus(df, _parcorr(), num_lags=1, include_C=False)
    assert res.impute_info is None
    assert res.ci_audit == [] and res.reduced_queries == []


def test_reduction_plan_falls_back_to_deeper_sets():
    # The sample rule passes once 3 goes, but a stricter test may still
    # refuse: the plan then drops more from the best set, weakest first.
    rng = np.random.default_rng(0)
    data = rng.standard_normal((100, 12))
    data[:75, 3] = np.nan
    strengths = {0: {3: 0.9, 6: 0.5}, 1: {3: 0.1}}
    plan = P3._reduction_plan("min_strength", 3, 2, lambda v: strengths.get(v))
    cands = [c for c, _i in plan(4, 0, [1, 3, 6, 9], data)]
    assert cands[0] == (1, 6, 9)
    assert cands[1:] == [(1, 6), (1,)]  # 9 (strength 0) goes before 6 (0.5)


def test_phase1_plan_strengths_cover_only_the_current_target():
    st = P3._PlanStrengths()
    st.start_phase1()
    st.hook(0, {3: 0.5}, set())
    st.hook(1, {4: np.inf}, {4})
    assert st(0) is None  # a finished target does not leak into later queries
    assert st(1) == {4: 0.0}
    st.finish({0: {3: 0.5}})
    assert st(0) == {3: 0.5} and st(1) is None


def test_reduction_plan_handles_more_than_62_droppable_nodes_under_mi():
    # Imputed copies: every row counts, so only a huge Z needs reducing.
    data = np.zeros((40, 80))
    plan = P3._reduction_plan("min_strength", 2, 2, lambda v: None, all_rows=True)
    first = next(iter(plan(2, 0, list(range(3, 75)), data)), None)
    assert first is not None and len(first[0]) == 71


def test_reducing_cit_tries_every_candidate_by_default():
    # An earlier version dropped nodes until the test answered; the tiered plan does too.
    Z = list(range(10, 22))
    table = {(0, 1, tuple(Z[: k + 1])): U for k in range(1, 12)}
    test, inner = _wrapped(table)
    test.inner.plan = sequential_drops(lambda X, Y, Z: list(reversed(Z)))
    test(0, 1, Z)
    assert test.last_outcome.status == "reduced"
    assert test.last_outcome.tested == (10,)


def test_lag_verification_ignores_a_reduced_set_without_the_other_lags():
    from causalts.cdnots.skeleton_discovery import lag_verification_pass

    # 2 variables, lags 0-2: var1 at lags 1 (3) and 2 (5) both adjacent to 0.
    cg = _complete(6)
    for e in list(cg.G.get_graph_edges()):
        cg.G.remove_edge(e)
    n = cg.G.nodes
    for a in (3, 5):
        cg.G.add_edge(Edge(n[a], n[0], Endpoint.TAIL, Endpoint.TAIL))
    table = {(3, 0, (5,)): U, (3, 0, ()): (0.9, 0.0), (5, 0, (3,)): (0.001, 0.5)}
    test, _ = _wrapped(table, {(3, 0, (5,)): [[]]})
    out, stats = lag_verification_pass(
        cg, test, alpha=0.05, num_lags=2, include_C=False, num_c_cols=0
    )
    assert out.G.get_edge(out.G.nodes[3], out.G.nodes[0]) is not None
    assert stats["n_edges_removed"] == 0


def test_collider_votes_ask_the_reducer_to_keep_y():
    # Votes are about y's membership: the plan is told to keep y, and the
    # protection is cleared after the vote.
    seen = []

    def plan(X, Y, Z, data=None, protect=frozenset()):
        seen.append(protect)
        yield tuple(z for z in Z if z in protect), None

    inner = _Table({(0, 2, (1,)): U, (0, 2, ()): (0.5, 0.0)})
    test = AbstainingCIT(ReducingCIT(inner, plan))
    _vote(_triple(), test)
    assert seen and all(p == frozenset({1}) for p in seen)
    assert test.inner.protect == frozenset()


def test_lag_verification_asks_the_reducer_to_keep_the_other_lags():
    from causalts.cdnots.skeleton_discovery import lag_verification_pass

    # var1 at lags 1 (3) and 2 (5) adjacent to 0, and var0 at lag 1 (2), a
    # weak other parent. Testing lag 1 (3) given {5, 2} has too few rows; the
    # reducer must keep 5 (the other lag) and may drop 2.
    cg = _complete(6)
    for e in list(cg.G.get_graph_edges()):
        cg.G.remove_edge(e)
    n = cg.G.nodes
    for a in (2, 3, 5):
        cg.G.add_edge(Edge(n[a], n[0], Endpoint.TAIL, Endpoint.TAIL))
    seen = []

    def plan(X, Y, Z, data=None, protect=frozenset()):
        seen.append((X, Y, tuple(sorted(Z)), protect))
        yield tuple(z for z in Z if z in protect), None

    table = {(3, 0, (2, 5)): U, (3, 0, (5,)): (0.9, 0.0), (5, 0, (2, 3)): (0.001, 0.5)}
    inner = _Table(table)
    test = AbstainingCIT(ReducingCIT(inner, plan))
    out, stats = lag_verification_pass(
        cg, test, alpha=0.05, num_lags=2, include_C=False, num_c_cols=0
    )
    assert seen == [(3, 0, (2, 5), frozenset({5}))]
    assert out.G.get_edge(out.G.nodes[3], out.G.nodes[0]) is None  # redundant
    assert test.inner.protect == frozenset()  # cleared afterwards


def test_reduction_plan_keeps_protected_nodes():
    rng = np.random.default_rng(0)
    data = rng.standard_normal((100, 12))
    data[:75, 3] = np.nan  # 3 is the gap
    strengths = {0: {3: 0.1, 6: 0.9}}
    plan = P3._reduction_plan("min_strength", 3, 2, lambda v: strengths.get(v))
    assert next(plan(4, 0, [3, 6], data))[0] == (6,)
    # 3 protected: dropping 6 cannot rescue the rows, so nothing to offer
    assert next(plan(4, 0, [3, 6], data, protect=frozenset({3})), None) is None


def test_batch_status_tested_is_offered_only_with_a_batch_test():
    assert not hasattr(ReducingCIT(_Table(), _plan({})), "batch_status_tested")


def test_full_queries_are_tracked_only_with_a_context():
    test = AbstainingCIT(_Table())
    test(0, 1, [3])
    assert test.outcome_counts()[None]["full"] == {"events": 1, "queries": 0}
    test.set_context("mci", 0.01)
    test(0, 1, [3])
    assert test.outcome_counts()["mci"]["full"] == {"events": 1, "queries": 1}


def test_tiered_order_x_tier_then_unranked_then_y_tier():
    # 3 variables + 1 C column per slice (n_inst=4, C at 3); window lags 0-2.
    # Y=0 at lag 0 has parents 5 (var1 lag1, 0.9) and 4 (var0 lag1, 0.5);
    # X = var1 at lag 1 (node 5) has parent 6 (var2 lag1) -> shifted 10.
    strengths = {0: {5: 0.9, 4: 0.5}, 1: {6: 0.7}}
    plan = P3._reduction_plan("tiered", 4, 3, lambda v: strengths.get(v))
    # Z: 2 (lag 0, kept), 3 (C, kept), 4 (Y-side), 10 (X-side), 8 (unranked)
    cands = [c for c, _i in plan(5, 0, [2, 3, 4, 10, 8])]
    assert cands == [(2, 3, 4, 8), (2, 3, 4), (2, 3)]  # drops 10, 8, 4


def test_tiered_order_maps_slices_to_lags_for_a_lag_list():
    from causalts.cdnots.phase3_utils import _deep_lags

    # lag_list [1, 3]: window slices are lags [0, 1, 3]; deep [0, 1, 3, 2, 4, 6].
    # 2 variables, no C. Y=0 has parents 5 (var1 lag3, 0.9) and 2 (var0 lag1,
    # 0.5); X = var1 at lag 1 (node 3) has parent 4 (var0 lag3), which shifted
    # by lag 1 is var0 at lag 4 = deep slice 4 -> node 8. Node 6 is var0 at
    # lag 2 (deep slice 3): neither ranks it. Read as slice 3, it would pass
    # for X's parent 4 and be dropped first.
    lags = [0, 1, 3]
    strengths = {0: {5: 0.9, 2: 0.5}, 1: {4: 0.7}}
    plan = P3._reduction_plan(
        "tiered", 2, 2, lambda v: strengths.get(v), _deep_lags(lags), lags
    )
    cands = [c for c, _i in plan(3, 0, [2, 5, 8, 6])]
    assert cands == [(2, 5, 6), (2, 5), (5,), ()]  # drops 8, 6, 2, 5


def test_cdnots_abstainer_without_reducer_counts_an_untestable_vote_as_before():
    # Plain CDNOTS on data with gaps: AbstainingCIT, no ReducingCIT. Its vote
    # rule is unchanged: an untestable query's p = 0 is a non-separating vote,
    # so {} separating without y and {y} untestable make a collider.
    test = AbstainingCIT(_Table({(0, 2, ()): (0.5, 0.0), (0, 2, (1,)): U}))
    out = uc_sepset(
        _triple(),
        priority=2,
        contemp_collider_rule="majority",
        ci_test=test,
        alpha=0.01,
        majority_mode="pc",
    )
    assert (0, 1, 2) in out.collider_triples
    assert not getattr(out, "undecided_by_unknown", None)


def test_cdnots_plus_without_reducer_still_reads_an_untestable_vote_as_unknown():
    # CDNOTS+ abstain-only (no ReducingCIT) sets an engine phase: the same
    # untestable {y} vote is unknown there, so the triple stays undecided.
    test = AbstainingCIT(_Table({(0, 2, ()): (0.5, 0.0), (0, 2, (1,)): U}))
    test.set_context("collider", 0.01)
    out = uc_sepset(
        _triple(),
        priority=2,
        contemp_collider_rule="majority",
        ci_test=test,
        alpha=0.01,
        majority_mode="pc",
    )
    assert (0, 1, 2) not in out.collider_triples
    assert getattr(out, "undecided_by_unknown", None)


def test_a_reduced_dependence_on_a_set_already_seen_is_not_a_new_unknown_vote():
    # {} separates without y; {y} and {w} are full dependences; {y, w} is
    # answered on {y} (already seen) and depends. Counted as an unknown y-vote
    # it would make the vote ambiguous; it is the same query, so: a collider.
    table = {
        (0, 2, ()): (0.5, 0.0),
        (0, 2, (1,)): (0.001, 0.5),
        (0, 2, (3,)): (0.001, 0.5),
        (0, 2, (1, 3)): U,
    }
    test, _ = _wrapped(table, {(0, 2, (1, 3)): [[1]]})
    out = _vote(_triple(extra=True), test)
    assert (0, 1, 2) in out.collider_triples


def test_c_condition_sepsets_hold_the_explicit_set_records_the_tested_one():
    # With c_condition="always" the proxy appends the lag-0 C column to every
    # observed-observed query. A reduced independence keeps C (it is never
    # dropped), so the set tested contains it. Convention: the sepset holds
    # the explicit separating variables only (the tested set inside the
    # engine's Z); the p-value record and ci_audit show the set as tested.
    state = run_cdnots_plus(
        _heavy(),
        _parcorr(),
        num_lags=2,
        include_C=True,
        c_condition="always",
        show_progress=False,
        return_pvals=True,
        return_prefix=True,
    )
    n_inst = state.data.shape[1] // (state.num_lags + 1)
    c0 = {c for c in range(n_inst - state.num_c_cols, n_inst)}
    pv = {(r[0], r[1], frozenset(int(v) for v in r[2])) for r in state.pvals}
    checked = 0
    for e in state.ci_audit:
        if e.kind != "reduced_indep" or e.phase not in ("phase1", "mci"):
            continue
        c = e.requested[-1]
        if c not in c0 or c in e.requested[:-1]:
            continue  # C not appended by the proxy
        assert c in e.tested  # ci_audit: as tested, C included
        explicit = tuple(v for v in e.requested[:-1] if v in e.tested)
        assert explicit in state.cg_sepset.sepset[e.x, e.y]
        assert explicit in state.cg_sepset.sepset[e.y, e.x]
        assert (e.y, e.x, frozenset(e.tested)) in pv  # record: C included
        checked += 1
    assert checked > 0
