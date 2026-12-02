# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""result.check_knowledge(kn): post-hoc audit of any result against CausalKnowledge."""

import importlib.util

import numpy as np
import pandas as pd
import pytest

from causalts.cdnots.ancestral import CausalKnowledge
from causalts.knowledge_check import KnowledgeCheck
from causalts.result import CausalResult

needs_tigramite = pytest.mark.skipif(
    importlib.util.find_spec("tigramite") is None, reason="needs tigramite"
)

NAMES = ["X0", "X1", "X2", "X3"]


class _Res(CausalResult):
    """A hand-built result: binary ``cg`` or full ``marks``; it searched its
    whole window unless a ``searched_mask`` says otherwise."""

    searches_full_window = True

    def __init__(self, cg, marks=None, names=NAMES):
        self.cg_tig = np.asarray(cg)
        self.var_names = list(names)
        self.graph_marks = marks

    def to_marks(self):
        if self.graph_marks is None:
            return super().to_marks()
        return np.array(self.graph_marks, copy=True)


def _graph(edges, d=4, max_lag=3):
    """``edges``: (cause, effect, lag) index triples; lag-0 one-way."""
    cg = np.zeros((d, d, max_lag + 1), dtype=int)
    for c, e, lag in edges:
        cg[c, e, lag] = 1
    return cg


@pytest.fixture
def res():
    # X0 -(2)-> X1, X1 -(0)-> X2, X2 -(1)-> X3, X3 o-o X0 at lag 0
    cg = _graph([(0, 1, 2), (1, 2, 0), (2, 3, 1), (3, 0, 0), (0, 3, 0)])
    return _Res(cg)


def _labels(entries):
    return [e.constraint for e in entries]


def test_empty_knowledge_is_ok(res):
    out = res.check_knowledge(CausalKnowledge())
    assert isinstance(out, KnowledgeCheck) and out.ok
    assert out.satisfied == out.violated == out.unresolved == []


def test_forbid_edge_lag_set(res):
    kn = (
        CausalKnowledge()
        .forbid_edge("X0", "X1", lags=[2])
        .forbid_edge("X0", "X1", lags=[1, 3])
        .forbid_edge("X1", "X0")
    )
    out = res.check_knowledge(kn)
    assert _labels(out.violated) == ["forbid_edge('X0', 'X1', lags=[2])"]
    assert out.violated[0].lags == (2,)
    assert _labels(out.satisfied) == [
        "forbid_edge('X0', 'X1', lags=[1, 3])",
        "forbid_edge('X1', 'X0', lags=None)",
    ]
    assert not out.ok


def test_forbid_edge_none_means_every_lag(res):
    out = res.check_knowledge(CausalKnowledge().forbid_edge("X2", "X3"))
    assert out.violated[0].lags == (1,)


def test_forbid_edge_lag0_direction(res):
    kn = CausalKnowledge().forbid_edge("X2", "X1", lags=0).forbid_edge("X1", "X2", 0)
    out = res.check_knowledge(kn)
    assert _labels(out.satisfied) == ["forbid_edge('X2', 'X1', lags=[0])"]
    assert _labels(out.violated) == ["forbid_edge('X1', 'X2', lags=[0])"]


def test_oo_link_is_unresolved_for_forbid_and_require(res):
    kn = (
        CausalKnowledge()
        .forbid_edge("X3", "X0", lags=0)
        .require_edge("X0", "X3", lags=0)
    )
    out = res.check_knowledge(kn)
    assert not out.violated and not out.satisfied
    assert [e.lags for e in out.unresolved] == [(0,), (0,)]
    assert not out.ok


def test_require_edge_any(res):
    kn = (
        CausalKnowledge()
        .require_edge("X0", "X1", lags=range(1, 4))
        .require_edge("X1", "X0", lags=range(1, 4))
    )
    out = res.check_knowledge(kn)
    assert _labels(out.satisfied) == [
        "require_edge('X0', 'X1', lags=[1, 2, 3], quantifier='any')"
    ]
    assert out.satisfied[0].lags == (2,)
    assert _labels(out.violated) == [
        "require_edge('X1', 'X0', lags=[1, 2, 3], quantifier='any')"
    ]
    assert out.violated[0].lags == (1, 2, 3)


def test_require_edge_all(res):
    kn = (
        CausalKnowledge()
        .require_edge("X0", "X1", lags=[2], quantifier="all")
        .require_edge("X0", "X1", lags=[1, 2], quantifier="all")
    )
    out = res.check_knowledge(kn)
    assert _labels(out.satisfied) == ["require_edge('X0', 'X1', lags=[2])"]
    assert out.violated[0].lags == (1,)


def test_require_all_none_skips_lag0():
    # every lag 1..3 present, lag 0 absent: lags=None "all" never needs lag 0
    r = _Res(_graph([(0, 1, 1), (0, 1, 2), (0, 1, 3)]))
    out = r.check_knowledge(
        CausalKnowledge().require_edge("X0", "X1", quantifier="all")
    )
    assert out.ok and out.satisfied[0].lags == (1, 2, 3)


def test_require_lag_beyond_window_is_unresolved(res):
    kn = (
        CausalKnowledge()
        .require_edge("X1", "X0", lags=[1, 5])
        .require_edge("X0", "X1", lags=[2, 5], quantifier="all")
        .require_edge("X0", "X1", lags=[7])
    )
    out = res.check_knowledge(kn)
    assert not out.violated and not out.satisfied
    # "any" may hold beyond the window; "all" holds at lag 2 but lag 5 is unseen
    assert [e.lags for e in out.unresolved] == [(5,), (5,)]
    # no lag of the range was searched: the graph says nothing
    assert [e.lags for e in out.not_evaluated] == [(7,)]
    assert not out.ok and out.no_violations


def test_require_any_holds_despite_lags_beyond_window(res):
    out = res.check_knowledge(CausalKnowledge().require_edge("X0", "X1", lags=[2, 5]))
    assert out.ok


def test_legacy_edges_use_relative_lag(res):
    # X0(t-3) -> X1(t-1): relative lag 2, present
    kn = CausalKnowledge().add_forbidden_edge("X0", "X1", cause_lag=3, effect_lag=1)
    out = res.check_knowledge(kn)
    assert _labels(out.violated) == ["add_forbidden_edge('X0', 'X1', 3, 1)"]
    assert out.violated[0].lags == (2,)
    kn = (
        CausalKnowledge()
        .add_required_edge("X0", "X1", cause_lag=3, effect_lag=1)
        .add_required_edge("X2", "X3", cause_lag=1)  # lag 1, present
        .add_required_edge("X3", "X2", cause_lag=1)  # absent
        # written backwards in time: forbids X1 -> X0 at lag 2, absent
        .add_forbidden_edge("X0", "X1", cause_lag=0, effect_lag=2)
    )
    out = res.check_knowledge(kn)
    assert _labels(out.violated) == ["add_required_edge('X3', 'X2', 1, 0)"]
    assert _labels(out.satisfied) == [
        "add_forbidden_edge('X0', 'X1', 0, 2)",
        "add_required_edge('X0', 'X1', 3, 1)",
        "add_required_edge('X2', 'X3', 1, 0)",
    ]


def test_malformed_knowledge_raises_as_in_the_algorithms(res):
    # the whole object is compiled as the algorithms compile it
    for kn, match in (
        (CausalKnowledge().add_required_edge("X0", "X1", 0, 1), "backwards"),
        (CausalKnowledge().require_edge("X0", "X0", lags=[0]), "self-loop"),
        (
            CausalKnowledge().require_edge("X0", "X0", lags=[0, 1], quantifier="all"),
            "self-loop",
        ),
        (CausalKnowledge().add_required_edge("X0", "X0"), "self-loop"),
        (
            CausalKnowledge().forbid_edge("X0", "X1", 2).require_edge("X0", "X1", 2),
            "also forbidden",
        ),
        (
            CausalKnowledge()
            .require_edge("X0", "X1", [1, 2])
            .require_edge("X0", "X1", [2, 3]),
            "given twice",
        ),
    ):
        with pytest.raises(ValueError, match=match):
            res.check_knowledge(kn)


def test_ancestors():
    # X0 -> X1 (lag 1) -> X2 (lag 0); X2 o-o X3 at lag 0; X3 -> X3 self-loop
    cg = _graph([(0, 1, 1), (1, 2, 0), (2, 3, 0), (3, 2, 0), (3, 3, 1)])
    r = _Res(cg)
    kn = (
        CausalKnowledge()
        .require_ancestor("X0", "X2")  # definite path
        .require_ancestor("X0", "X3")  # only through o-o
        .require_ancestor("X2", "X0")  # none
        .require_ancestor("X3", "X3")  # a variable is its own ancestor
        .forbid_ancestor("X0", "X2")
        .forbid_ancestor("X1", "X3")
        .forbid_ancestor("X2", "X1")
    )
    out = r.check_knowledge(kn)
    assert _labels(out.satisfied) == [
        "require_ancestor('X0', 'X2')",
        "require_ancestor('X3', 'X3')",
        "forbid_ancestor('X2', 'X1')",
    ]
    assert _labels(out.unresolved) == [
        "require_ancestor('X0', 'X3')",
        "forbid_ancestor('X1', 'X3')",
    ]
    assert _labels(out.violated) == [
        "require_ancestor('X2', 'X0')",
        "forbid_ancestor('X0', 'X2')",
    ]


def test_forbid_ancestor_on_one_variable_checks_cycles():
    # X3 -> X3 at lag 1 (autoregression); X0 -> X1 -> X0 across lags
    r = _Res(_graph([(3, 3, 1), (0, 1, 1), (1, 0, 2)]))
    kn = (
        CausalKnowledge()
        .forbid_ancestor("X3", "X3")
        .forbid_ancestor("X0", "X0")
        .forbid_ancestor("X2", "X2")
    )
    out = r.check_knowledge(kn)
    assert _labels(out.violated) == [
        "forbid_ancestor('X3', 'X3')",
        "forbid_ancestor('X0', 'X0')",
    ]
    assert _labels(out.satisfied) == ["forbid_ancestor('X2', 'X2')"]


def test_ancestor_path_crosses_lags_both_ways():
    # X0 -(2)-> X1 and X1 -(1)-> X0: each is an ancestor of the other
    r = _Res(_graph([(0, 1, 2), (1, 0, 1)]))
    kn = CausalKnowledge().require_ancestor("X0", "X1").require_ancestor("X1", "X0")
    assert r.check_knowledge(kn).ok


def test_pag_marks():
    # o-> at lag 1 is possible, <-> is not an edge either way
    marks = np.full((4, 4, 2), "", dtype="<U3")
    marks[0, 1, 1] = "o->"
    marks[2, 3, 0], marks[3, 2, 0] = "<->", "<->"
    marks[1, 2, 0], marks[2, 1, 0] = "x-x", "x-x"
    r = _Res(_graph([], max_lag=1), marks=marks)
    kn = (
        CausalKnowledge()
        .forbid_edge("X0", "X1")
        .forbid_edge("X2", "X3")
        .require_edge("X3", "X2", lags=0)
        .forbid_edge("X1", "X2", lags=0)
        .forbid_edge("X2", "X1", lags=0)
    )
    out = r.check_knowledge(kn)
    assert _labels(out.unresolved) == [
        "forbid_edge('X0', 'X1', lags=None)",
        "forbid_edge('X1', 'X2', lags=[0])",
        "forbid_edge('X2', 'X1', lags=[0])",
    ]
    assert _labels(out.satisfied) == ["forbid_edge('X2', 'X3', lags=None)"]
    assert _labels(out.violated) == ["require_edge('X3', 'X2', lags=[0])"]


def test_gapped_lag_list_reads_real_lags():
    # slots 0..3 hold lags [0, 1, 5, 10]; X0 -> X1 sits in slot 2 = lag 5
    r = _Res(_graph([(0, 1, 2)]))
    r.lag_list = [1, 5, 10]
    kn = (
        CausalKnowledge()
        .forbid_edge("X0", "X1", lags=[5])
        .forbid_edge("X0", "X1", lags=[2])
        .require_edge("X0", "X1", lags=[10])
    )
    out = r.check_knowledge(kn)
    assert _labels(out.violated) == [
        "forbid_edge('X0', 'X1', lags=[5])",
        "require_edge('X0', 'X1', lags=[10])",
    ]
    assert out.violated[0].lags == (5,)
    # lag 2 was never searched
    assert _labels(out.not_evaluated) == ["forbid_edge('X0', 'X1', lags=[2])"]
    assert not out.satisfied and not out.unresolved
    # the [2, 3] range (lags never searched) also forbids lag 5, where the edge is
    out = r.check_knowledge(CausalKnowledge().require_edge("X0", "X1", lags=[2, 3]))
    assert [(e.lags, e.detail) for e in out.violated] == [
        ((5,), "edge present outside the range")
    ]


def test_any_range_wholly_outside_the_window():
    r = _Res(_graph([(0, 1, 2)]))
    out = r.check_knowledge(CausalKnowledge().require_edge("X0", "X1", lags=[4, 5]))
    assert [(e.lags, e.detail) for e in out.violated] == [
        ((2,), "edge present outside the range")
    ]
    out = r.check_knowledge(CausalKnowledge().require_edge("X2", "X3", lags=[4, 5]))
    assert out.not_evaluated and out.no_violations


def test_gapped_lag_list_legacy_lags_are_window_slots():
    # CDNOTS reads add_*_edge lags as window slots under a gapped lag_list,
    # and the audit compiles them the same way.
    # slots [0, 1, 2] = lags [0, 2, 4]
    r = _Res(_graph([(0, 1, 1), (1, 2, 2)], max_lag=2))
    r.lag_list = [2, 4]
    kn = (
        CausalKnowledge()
        .add_forbidden_edge("X0", "X1", cause_lag=1)  # slot 1 = lag 2: present
        .add_forbidden_edge("X1", "X2", cause_lag=1)  # lag 2: absent
        .add_required_edge("X1", "X2", cause_lag=2)  # slot 2 = lag 4: present
    )
    out = r.check_knowledge(kn)
    assert [(e.constraint, e.lags) for e in out.violated] == [
        ("add_forbidden_edge('X0', 'X1', 1, 0)", (2,))
    ]
    assert [(e.constraint, e.lags) for e in out.satisfied] == [
        ("add_forbidden_edge('X1', 'X2', 1, 0)", ()),
        ("add_required_edge('X1', 'X2', 2, 0)", (4,)),
    ]
    # slot 5 is beyond the window, which CDNOTS itself rejects
    with pytest.raises(ValueError, match="window slots"):
        r.check_knowledge(CausalKnowledge().add_required_edge("X0", "X1", 5))


def test_gapped_legacy_unoriented_is_unresolved():
    # slots [0, 1, 2] = lags [0, 1, 3]
    marks = np.full((4, 4, 3), "", dtype="<U3")
    marks[0, 1, 2] = "o->"  # slot 2 = lag 3
    r = _Res(_graph([], max_lag=2), marks=marks)
    r.lag_list = [1, 3]
    out = r.check_knowledge(CausalKnowledge().add_required_edge("X0", "X1", 2))
    assert [(e.lags, e.detail) for e in out.unresolved] == [
        ((3,), "link present but not oriented")
    ]


def test_cdnots_gapped_lag_list_end_to_end(chain_df):
    from causalts import run_cdnots
    from causalts.ci_tests import ParCorrGPU

    ci = ParCorrGPU(np.zeros((2, 2)), device="cpu")
    res = run_cdnots(chain_df, ci, lag_list=[1, 2], include_C=False)
    assert res.cg_tig.shape[2] == 3
    out = res.check_knowledge(CausalKnowledge().forbid_edge("X0", "X1", lags=[2]))
    assert out.violated[0].lags == (2,)
    res = run_cdnots(chain_df, ci, lag_list=[2, 3], include_C=False)
    out = res.check_knowledge(
        CausalKnowledge()
        .forbid_edge("X0", "X1", lags=[2])
        .require_edge("X0", "X1", lags=[1])
    )
    assert out.violated[0].lags == (2,)  # slot 1 is lag 2
    assert out.not_evaluated[0].lags == (1,)  # lag 1 was not searched


def test_required_self_loop_lag0_raises(res):
    with pytest.raises(ValueError, match="self-loop"):
        res.check_knowledge(CausalKnowledge().require_edge("X0", "X0", lags=[0]))


def test_required_self_loop_any_ignores_lag0():
    r = _Res(_graph([(0, 0, 1)]))
    out = r.check_knowledge(CausalKnowledge().require_edge("X0", "X0", lags=[0, 1]))
    assert out.ok and out.satisfied[0].lags == (1,)


def test_extra_c_rows_are_ignored():
    cg = _graph([(0, 1, 1), (4, 0, 0)], d=5)  # row 4 is a C node
    out = _Res(cg).check_knowledge(CausalKnowledge().require_edge("X0", "X1", 1))
    assert out.ok


def test_unknown_name_raises(res):
    with pytest.raises(ValueError, match="unknown variable"):
        res.check_knowledge(CausalKnowledge().forbid_edge("X0", "nope"))
    with pytest.raises(ValueError, match="unknown variable"):
        res.check_knowledge(CausalKnowledge().require_ancestor("C", "X0"))


def test_not_knowledge_raises(res):
    with pytest.raises(TypeError):
        res.check_knowledge({"forbid": []})


def test_any_range_also_forbids_outside_lags():
    # the algorithms restrict an "any" pair to its range: lag 3 is forbidden
    r = _Res(_graph([(0, 1, 1), (0, 1, 3)]))
    for lags, status, lag_out in (
        ([1, 2], "violated", (3,)),
        ([1, 3], "satisfied", (1, 3)),
        ([1, 5], "violated", (3,)),  # clipped to lag 1 in the window
    ):
        out = r.check_knowledge(CausalKnowledge().require_edge("X0", "X1", lags))
        entries = getattr(out, status)
        assert len(entries) == 1 and entries[0].lags == lag_out, (lags, out)
        if status == "violated":
            assert entries[0].detail == "edge present outside the range"


def test_self_pair_any_range_restriction_keeps_written_range():
    # lags (0, 1) collapse to lag 1 for a self-pair, but the range still
    # forbids X0 -> X0 at lags 2 and 3
    r = _Res(_graph([(0, 0, 1), (0, 0, 2)]))
    out = r.check_knowledge(CausalKnowledge().require_edge("X0", "X0", lags=[0, 1]))
    assert out.violated[0].lags == (2,)
    assert out.violated[0].detail == "edge present outside the range"


def test_lags_none_on_lag0_only_result_is_not_evaluated():
    r = _Res(_graph([(0, 1, 0)], max_lag=0))
    kn = (
        CausalKnowledge()
        .require_edge("X0", "X1", quantifier="all")  # lags 1..max_lag: none
        .require_edge("X0", "X0")  # a self-pair has no lag-0 edge
        .require_edge("X0", "X1")  # "any" includes lag 0: decided
    )
    out = r.check_knowledge(kn)
    assert _labels(out.not_evaluated) == [
        "require_edge('X0', 'X1', lags=None, quantifier='all')",
        "require_edge('X0', 'X0', lags=None, quantifier='any')",
    ]
    assert _labels(out.satisfied) == [
        "require_edge('X0', 'X1', lags=None, quantifier='any')"
    ]


def test_pcmci_lag0_does_not_bound_any_range():
    # PCMCI leaves lag 0 unoriented and its knowledge never restricts it
    marks = np.full((4, 4, 4), "", dtype="<U3")
    marks[0, 1, 1] = "-->"
    marks[0, 1, 0], marks[1, 0, 0] = "o-o", "o-o"
    r = _Res(_graph([]), marks=marks)
    kn = CausalKnowledge().require_edge("X0", "X1", lags=[1, 2])
    assert r.check_knowledge(kn).unresolved  # PCMCI+ / others: lag 0 is bounded
    r.method = "pcmci"
    out = r.check_knowledge(kn)
    assert out.ok, out.summary()
    # as PCMCI compiles it, lag 0 in a range is rejected
    with pytest.raises(ValueError, match="lag 0 is outside the searched range"):
        r.check_knowledge(CausalKnowledge().require_edge("X0", "X1", lags=[0, 1]))


def test_any_range_without_lag0_search():
    # Cedar without include_lag0 / tau_min >= 1: lag 0 neither satisfies nor
    # bounds an "any" range, as those algorithms compile it
    r = _Res(_graph([(0, 1, 1)]))
    r.searched_mask = _full_mask([1, 2, 3])
    out = r.check_knowledge(CausalKnowledge().require_edge("X0", "X1", lags=[1, 2]))
    assert out.ok, out.summary()
    with pytest.raises(ValueError, match="lag 0 is outside the searched range"):
        r.check_knowledge(CausalKnowledge().require_edge("X0", "X1", lags=[0, 1]))
    # C rows searched at lag 0 only do not make lag 0 searched for the pairs
    m = _full_mask([1, 2, 3])
    m[3, :3, 0] = True
    m[3, :, 1:] = False
    r.searched_mask = m
    out = r.check_knowledge(CausalKnowledge().require_edge("X0", "X1", lags=[1, 2]))
    assert out.ok, out.summary()


def test_any_range_unoriented_outside_is_unresolved():
    marks = np.full((4, 4, 4), "", dtype="<U3")
    marks[0, 1, 1] = "-->"
    marks[0, 1, 3] = "o->"
    r = _Res(_graph([]), marks=marks)
    out = r.check_knowledge(CausalKnowledge().require_edge("X0", "X1", lags=[1, 2]))
    assert out.unresolved[0].lags == (3,)
    assert out.unresolved[0].detail.endswith("outside the range")


def test_out_of_window_constraints_are_not_evaluated(res):
    kn = (
        CausalKnowledge()
        .forbid_edge("X0", "X1", lags=5)
        .add_forbidden_edge("X0", "X1", cause_lag=5)
    )
    out = res.check_knowledge(kn)
    assert not out.satisfied and not out.violated and not out.unresolved
    assert [e.lags for e in out.not_evaluated] == [(5,), (5,)]
    assert not out.ok and out.no_violations
    assert "not_evaluated: forbid_edge('X0', 'X1', lags=[5])" in out.summary()
    out = res.check_knowledge(CausalKnowledge().add_required_edge("X0", "X1", 5))
    assert [e.lags for e in out.not_evaluated] == [(5,)]


def test_partly_out_of_window_forbid_is_unresolved(res):
    out = res.check_knowledge(CausalKnowledge().forbid_edge("X1", "X0", lags=[1, 5]))
    assert out.unresolved[0].lags == (5,)
    assert out.unresolved[0].detail == (
        "not searched at lags [5]; searched and absent elsewhere"
    )


def test_audit_calls_no_deprecated_method(res, monkeypatch):
    import warnings

    kn = (
        CausalKnowledge()
        .add_forbidden_edge("X0", "X1", cause_lag=2)
        .add_required_edge("X1", "X2")
    )

    def deprecated(*a, **k):
        warnings.warn("deprecated", DeprecationWarning, stacklevel=2)

    monkeypatch.setattr(CausalKnowledge, "add_forbidden_edge", deprecated)
    monkeypatch.setattr(CausalKnowledge, "add_required_edge", deprecated)
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        out = res.check_knowledge(kn)
    assert _labels(out.violated) == ["add_forbidden_edge('X0', 'X1', 2, 0)"]
    assert _labels(out.satisfied) == ["add_required_edge('X1', 'X2', 0, 0)"]


# mark -> (audit status, binary [0, 1] at lag 0, binary [0, 1] at lag 2)
MARK_TABLE = {
    "-->": ("present", 1, 1),
    "o->": ("possible", 1, 1),
    "x->": ("possible", 0, 0),
    "o-o": ("possible", 0, 1),
    "x-x": ("possible", 0, 1),
    "<--": ("absent", 0, 1),
    "<-o": ("absent", 0, 1),
    "<->": ("absent", 0, 0),
    "<-x": ("absent", 0, 0),
    "": ("absent", 0, 0),
}


@pytest.mark.parametrize("mark", list(MARK_TABLE))
def test_mark_table(mark):
    """How the audit reads each mark, against tigramite_graph_to_binary.

    They differ on purpose at a lag: the converter renders a lagged ``<--`` /
    ``<-o`` (an arrowhead back in time) and a lagged ``o-o`` / ``x-x`` as the
    forward edge; the audit reads the first two as absent and the last two as
    unresolved.
    """
    from causalts.knowledge_check import edge_status
    from causalts.tigramite_discovery import tigramite_graph_to_binary

    status, bin0, bin2 = MARK_TABLE[mark]
    assert edge_status(mark) == status
    outcome = {"present": "satisfied", "possible": "unresolved", "absent": "violated"}
    for lag, expect_bin in ((0, bin0), (2, bin2)):
        marks = np.full((2, 2, 3), "", dtype="<U3")
        marks[0, 1, lag] = mark
        if lag == 0 and mark:  # a lag-0 link is written from both ends
            marks[1, 0, 0] = mark[::-1].translate(str.maketrans("<>", "><"))
        assert tigramite_graph_to_binary(marks)[0, 1, lag] == expect_bin
        r = _Res(np.zeros((2, 2, 3), dtype=int), marks=marks, names=["X", "Y"])
        out = r.check_knowledge(CausalKnowledge().require_edge("X", "Y", lags=lag))
        got = [k for k in ("satisfied", "unresolved", "violated") if getattr(out, k)]
        assert got == [outcome[status]], (mark, lag)


def test_lag0_mark_read_from_mirror():
    marks = np.full((2, 2, 2), "", dtype="<U3")
    marks[1, 0, 0] = "<--"  # only the Y end written: X --> Y
    r = _Res(np.zeros((2, 2, 2), dtype=int), marks=marks, names=["X", "Y"])
    out = r.check_knowledge(CausalKnowledge().require_edge("X", "Y", lags=0))
    assert out.ok


@pytest.mark.skipif(
    not hasattr(CausalKnowledge, "exogenous"),
    reason="exogenous() / sink() / tiers() not on this branch",
)
def test_forbid_shorthand_is_audited():
    # X1 -(1)-> X0 and X2 -(1)-> X1
    r = _Res(_graph([(1, 0, 1), (2, 1, 1)]))
    kn = (
        CausalKnowledge()
        .exogenous("X0")
        .sink("X3")
        .tiers([["X0", "X1"], ["X2", "X3"]])
        .tiers([["X1"], ["X2"]], contemporaneous_only=True)
    )
    out = r.check_knowledge(kn)
    # one entry per call, labelled by the plan's source (ConstraintSource.label)
    violated = {e.constraint.split("(")[0]: e.detail for e in out.violated}
    assert set(violated) == {"exogenous", "tiers"}
    assert "X1->X0 at lag 1" in violated["exogenous"]
    assert "X2->X1 at lag 1" in violated["tiers"]
    assert sorted(e.constraint.split("(")[0] for e in out.satisfied) == [
        "sink",
        "tiers",
    ]
    with pytest.raises(ValueError, match="unknown variable"):
        r.check_knowledge(CausalKnowledge().exogenous("nope"))


def test_repr_and_summary(res):
    kn = CausalKnowledge().forbid_edge("X0", "X1", lags=[2]).require_edge("X2", "X3")
    out = res.check_knowledge(kn)
    assert repr(out) == (
        "KnowledgeCheck(ok=False, satisfied=1, violated=1, unresolved=0, "
        "not_evaluated=0)"
    )
    s = out.summary()
    assert "violated: forbid_edge('X0', 'X1', lags=[2]) at lags [2]: edge present" in s
    assert "satisfied: require_edge('X2', 'X3', lags=None, quantifier='any')" in s


# ---------------------------------------------------------------------------
# End to end
# ---------------------------------------------------------------------------


@pytest.fixture
def chain_df():
    """X0 -(2)-> X1 -(1)-> X2; X3 independent noise."""
    rng = np.random.default_rng(0)
    T = 500
    x = rng.standard_normal((T, 4))
    for t in range(2, T):
        x[t, 1] += 0.7 * x[t - 2, 0]
        x[t, 2] += 0.7 * x[t - 1, 1]
    return pd.DataFrame(x, columns=NAMES)


def _truth_knowledge():
    return (
        CausalKnowledge()
        .require_edge("X0", "X1", lags=range(1, 4))
        .forbid_edge("X1", "X0")
        .require_ancestor("X0", "X2")
        .forbid_ancestor("X2", "X0")
    )


@needs_tigramite
def test_end_to_end_pcmciplus(chain_df):
    from causalts.ci_tests import ParCorrGPU
    from causalts.tigramite_result import run_pcmciplus_result

    ci = ParCorrGPU(np.zeros((2, 2)), device="cpu")
    res = run_pcmciplus_result(chain_df, ci_test=ci, max_lag=3)
    out = res.check_knowledge(_truth_knowledge())
    assert out.ok, out.summary()
    bad = res.check_knowledge(CausalKnowledge().forbid_edge("X0", "X1"))
    assert bad.violated[0].lags == (2,)


def _mask(cells, d=4, max_lag=3):
    m = np.zeros((d, d, max_lag + 1), dtype=bool)
    for c, e, lag in cells:
        m[c, e, lag] = True
    return m


def _full_mask(lags, d=4, max_lag=3):
    m = np.zeros((d, d, max_lag + 1), dtype=bool)
    m[:, :, list(lags)] = True
    m[np.arange(d), np.arange(d), 0] = False
    return m


def test_unsearched_lag0_is_not_evaluated():
    r = _Res(_graph([(0, 1, 1)]))
    r.searched_mask = _full_mask([1, 2, 3])  # e.g. Cedar without include_lag0
    kn = (
        CausalKnowledge()
        .forbid_edge("X1", "X0", lags=0)
        .forbid_edge("X1", "X2")  # lags=None keeps lag 0, which was not searched
        .forbid_edge("X1", "X0", lags=[1, 2])
        .require_edge("X0", "X1")
    )
    out = r.check_knowledge(kn)
    assert [(e.constraint, e.detail) for e in out.not_evaluated] == [
        ("forbid_edge('X1', 'X0', lags=[0])", "not searched at lags [0]"),
    ]
    assert [(e.constraint, e.lags) for e in out.unresolved] == [
        ("forbid_edge('X1', 'X2', lags=None)", (0,))
    ]
    assert out.satisfied[0].detail == "searched and absent"
    assert _labels(out.satisfied) == [
        "forbid_edge('X1', 'X0', lags=[1, 2])",
        "require_edge('X0', 'X1', lags=None, quantifier='any')",
    ]
    lag0 = r.check_knowledge(CausalKnowledge().require_edge("X0", "X1", lags=0))
    assert [e.detail for e in lag0.not_evaluated] == ["not searched at lags [0]"]


def test_per_pair_domain_beats_global_lags():
    # only X0 -> X3 searched (a target-scoped run): nothing about X0 -> X1
    r = _Res(_graph([(0, 3, 1)]))
    r.searched_mask = _mask([(0, 3, lg) for lg in (1, 2, 3)])
    for kn, status, detail in (
        (CausalKnowledge().forbid_edge("X0", "X1", 1), "not_evaluated", None),
        (CausalKnowledge().require_edge("X0", "X1", 1), "not_evaluated", None),
        (CausalKnowledge().forbid_edge("X0", "X3", 2), "satisfied", None),
        (
            CausalKnowledge().require_edge("X0", "X3", 2),
            "violated",
            "searched and absent",
        ),
    ):
        out = r.check_knowledge(kn)
        entries = getattr(out, status)
        assert len(entries) == 1, (kn, out)
        if detail:
            assert entries[0].detail == detail


def test_c_node_lag0_does_not_cover_variable_pairs():
    # C (index 3) -> X searched at lag 0 only; X-X lags 1..3
    m = _full_mask([1, 2, 3])
    m[3, :3, 0] = True
    m[:, 3, :] = False  # C is never an effect
    r = _Res(_graph([]))
    r.searched_mask = m
    kn = CausalKnowledge().forbid_edge("X0", "X1", lags=0).forbid_edge("X3", "X0", 0)
    out = r.check_knowledge(kn)
    assert _labels(out.not_evaluated) == ["forbid_edge('X0', 'X1', lags=[0])"]
    assert _labels(out.satisfied) == ["forbid_edge('X3', 'X0', lags=[0])"]


def test_present_edge_in_unsearched_cell_still_counts():
    r = _Res(_graph([(0, 1, 0)]))  # a forced edge at an unsearched lag 0
    r.searched_mask = _full_mask([1, 2, 3])
    out = r.check_knowledge(CausalKnowledge().forbid_edge("X0", "X1", lags=0))
    assert out.violated[0].lags == (0,)


def test_ancestors_read_unsearched_lags_and_unknown_paths():
    # X0 -> X1 at unsearched lag 0 (forced), then X1 -> X2
    r = _Res(_graph([(0, 1, 0), (1, 2, 1)]))
    r.searched_mask = _full_mask([1, 2, 3])
    kn = (
        CausalKnowledge()
        .require_ancestor("X0", "X2")
        .forbid_ancestor("X0", "X2")
        .forbid_ancestor("X3", "X0")  # only via unsearched lag-0 cells
    )
    out = r.check_knowledge(kn)
    assert _labels(out.satisfied) == ["require_ancestor('X0', 'X2')"]
    assert _labels(out.violated) == ["forbid_ancestor('X0', 'X2')"]
    assert [e.detail for e in out.unresolved] == [
        "a path through unsearched cells is possible"
    ]


def test_require_ancestor_with_no_possible_path_is_violated():
    r = _Res(_graph([(0, 1, 1)]))
    r.searched_mask = _full_mask([0, 1, 2, 3])
    r.searched_mask[:, 2, :] = False  # nothing into X2 was searched
    kn = CausalKnowledge().require_ancestor("X2", "X0").require_ancestor("X0", "X2")
    out = r.check_knowledge(kn)
    assert _labels(out.violated) == ["require_ancestor('X2', 'X0')"]  # X2 -> X0 empty
    assert _labels(out.unresolved) == ["require_ancestor('X0', 'X2')"]


def test_contemporaneous_tiers_without_lag0_search_is_not_evaluated():
    if not hasattr(CausalKnowledge, "tiers"):
        pytest.skip("tiers() not on this branch")
    r = _Res(_graph([]))
    r.searched_mask = _full_mask([1, 2, 3])
    kn = CausalKnowledge().tiers([["X0"], ["X1"]], contemporaneous_only=True)
    out = r.check_knowledge(kn)
    assert [e.detail for e in out.not_evaluated] == ["not searched at lags [0]"]


def test_chained_tiers_derived_forbids_are_audited():
    if not hasattr(CausalKnowledge, "tiers"):
        pytest.skip("tiers() not on this branch")
    # tiers [[X0],[X1]] then [[X1],[X2]] imply X2 -> X0 forbidden
    r = _Res(_graph([(2, 0, 1)]))
    kn = CausalKnowledge().tiers([["X0"], ["X1"]]).tiers([["X1"], ["X2"]])
    lc = kn.resolve_lag_constraints(NAMES, range(4))
    if (2, 0, 1) not in lc.forbidden:
        pytest.skip("this branch does not chain tiers() calls")
    out = r.check_knowledge(kn)
    # the derived cell is attributed (plan provenance) to the tiers calls
    assert out.violated, out.summary()
    assert all(e.constraint.startswith("tiers(") for e in out.violated)
    assert any("X2->X0 at lag 1" in e.detail for e in out.violated)


def test_integer_labels_in_shorthand():
    if not hasattr(CausalKnowledge, "exogenous"):
        pytest.skip("exogenous() not on this branch")
    r = _Res(_graph([(1, 0, 1)]), names=[0, 1, 2, 3])
    out = r.check_knowledge(CausalKnowledge().exogenous(0))
    assert len(out.violated) == 1
    assert out.violated[0].constraint.startswith("exogenous(")


def test_duplicate_names_raise_for_every_kind():
    r = _Res(_graph([]), names=["X0", "X1", "X0", "X3"])
    for kn in (
        CausalKnowledge().forbid_edge("X0", "X1"),
        CausalKnowledge().require_edge("X0", "X1"),
        CausalKnowledge().require_ancestor("X1", "X3"),
        CausalKnowledge(),
    ):
        with pytest.raises(ValueError, match="duplicate"):
            r.check_knowledge(kn)


def test_legacy_none_lags_do_not_crash(res):
    # Cedar-style records: lag None means every lag (>= 1 for a required edge)
    kn = CausalKnowledge()._add_legacy_edge(False, "X1", "X0", None, None)
    kn._add_legacy_edge(False, "X0", "X1", None, 0)
    out = res.check_knowledge(kn)
    assert _labels(out.satisfied) == ["add_forbidden_edge('X1', 'X0', None, None)"]
    assert [(e.constraint, e.lags) for e in out.violated] == [
        ("add_forbidden_edge('X0', 'X1', None, 0)", (2,))
    ]
    # X0 -> X1 is only at lag 2, so "every lag >= 1" fails at lags 1 and 3
    kn = CausalKnowledge()._add_legacy_edge(True, "X0", "X1", None, None)
    out = res.check_knowledge(kn)
    assert [(e.constraint, e.lags) for e in out.violated] == [
        ("add_required_edge('X0', 'X1', None, None)", (1, 3))
    ]


def test_end_to_end_cedar(chain_df):
    from causalts.cedar import run_cedar
    from causalts.ci_tests import ParCorrGPU

    ci = ParCorrGPU(np.zeros((2, 2)), device="cpu")
    res = run_cedar(chain_df, ci, 3, include_lag0=True)
    out = res.check_knowledge(_truth_knowledge())
    assert out.ok, out.summary()
    bad = res.check_knowledge(CausalKnowledge().require_edge("X2", "X0", lags=[1]))
    assert _labels(bad.violated) == ["require_edge('X2', 'X0', lags=[1])"]
    # default: lag 0 is not searched, so summary constraints are not verified
    res = run_cedar(chain_df, ci, 3)
    assert not res.searched_mask[:, :, 0].any()
    out = res.check_knowledge(_truth_knowledge())
    assert out.no_violations and not out.ok
    lag0 = res.check_knowledge(CausalKnowledge().require_edge("X0", "X1", lags=0))
    assert lag0.not_evaluated


def test_cedar_search_domain(chain_df):
    from causalts.cedar import run_cedar
    from causalts.ci_tests import ParCorrGPU

    ci = ParCorrGPU(np.zeros((2, 2)), device="cpu")
    res = run_cedar(chain_df, ci, 3, include_C=True)
    m = res.searched_mask
    d = len(chain_df.columns)
    assert m[d:, :d, 0].all() and not m[d:, :, 1:].any()  # C rows: lag 0 only
    assert not m[:d, :d, 0].any()  # C lag 0 does not open X-X lag 0
    assert not m[:, d:, :].any()  # C is never an effect
    res = run_cedar(chain_df, ci, 3, target_var="X1")
    m = res.searched_mask
    assert m[:, 1, 1:].sum() == 3 * 3  # X0, X2, X3 -> X1 at lags 1..3
    assert not np.delete(m, 1, axis=1).any()
    out = res.check_knowledge(CausalKnowledge().forbid_edge("X0", "X2", lags=1))
    assert out.not_evaluated


@needs_tigramite
def test_end_to_end_pcmci(chain_df):
    from causalts.ci_tests import ParCorrGPU
    from causalts.tigramite_result import run_pcmci_result, run_pcmciplus_result

    ci = ParCorrGPU(np.zeros((2, 2)), device="cpu")
    res = run_pcmci_result(chain_df, ci_test=ci, max_lag=3)
    assert res.method == "pcmci" and res.searched_mask[0, 1].all()
    out = res.check_knowledge(_truth_knowledge())
    assert out.ok, out.summary()
    res = run_pcmciplus_result(chain_df, ci_test=ci, max_lag=3, tau_min=1)
    assert not res.searched_mask[:, :, 0].any()
    lag0 = res.check_knowledge(CausalKnowledge().forbid_edge("X1", "X0", lags=0))
    assert lag0.not_evaluated


@needs_tigramite
def test_pcmciplus_link_assumptions_bound_the_domain(chain_df):
    from causalts.ci_tests import ParCorrGPU
    from causalts.tigramite_result import run_pcmciplus_result

    # the user's own link_assumptions: X1 has only X0 at lags 1..2 as a parent
    la = {j: {} for j in range(4)}
    la[1] = {(0, -1): "-?>", (0, -2): "-?>"}
    ci = ParCorrGPU(np.zeros((2, 2)), device="cpu")
    res = run_pcmciplus_result(chain_df, ci_test=ci, max_lag=3, link_assumptions=la)
    assert res.searched_mask.sum() == 2
    kn = CausalKnowledge().forbid_edge("X2", "X1", lags=1).require_edge("X0", "X1", 2)
    out = res.check_knowledge(kn)
    assert _labels(out.not_evaluated) == ["forbid_edge('X2', 'X1', lags=[1])"]
    assert _labels(out.satisfied) == ["require_edge('X0', 'X1', lags=[2])"]


def test_one_way_lag0_link_assumption_excludes_the_other_direction():
    from causalts.tigramite_result import _search_domain

    # the user allows only X0 -> X1 at lag 0 (tigramite's one-way pattern)
    la = {0: {(1, 0): "<?-"}, 1: {(0, 0): "-?>"}}
    m = _search_domain((2, 2, 2), {"tau_min": 0, "search_link_assumptions": la})
    assert m[0, 1, 0] and not m[1, 0, 0]
    r = _Res(np.zeros((2, 2, 2), dtype=int), names=["X0", "X1"])
    r.searched_mask = m
    kn = CausalKnowledge().forbid_edge("X1", "X0", lags=0).forbid_edge("X0", "X1", 0)
    out = r.check_knowledge(kn)
    assert _labels(out.not_evaluated) == ["forbid_edge('X1', 'X0', lags=[0])"]
    assert _labels(out.satisfied) == ["forbid_edge('X0', 'X1', lags=[0])"]


def test_lag0_only_window_counts_lag0_as_searched():
    from causalts.tigramite_result import _search_domain

    # PCMCI+ with tau_max=0: every off-diagonal lag-0 cell was searched
    m = _search_domain((2, 2, 1), {"tau_min": 0})
    r = _Res(np.array([[[0], [1]], [[0], [0]]]), names=["X0", "X1"])
    r.searched_mask = m
    out = r.check_knowledge(CausalKnowledge().require_edge("X0", "X1"))
    assert out.ok, out.summary()


def test_recorded_searches_lag0_beats_the_mask_inference():
    # the user's link_assumptions allow X0 -> X1 at lag 0 only; the run did
    # search (and orient) lag 0, as the result records
    marks = np.full((2, 2, 3), "", dtype="<U3")
    marks[0, 1, 0], marks[1, 0, 0] = "-->", "<--"
    r = _Res(np.zeros((2, 2, 3), dtype=int), marks=marks, names=["X0", "X1"])
    r.searched_mask = _mask([(0, 1, 0)], d=2, max_lag=2)
    with pytest.raises(ValueError, match="lag 0 is outside the searched range"):
        r.check_knowledge(CausalKnowledge().require_edge("X0", "X1", lags=[0, 1, 2]))
    r.searches_lag0 = True
    out = r.check_knowledge(CausalKnowledge().require_edge("X0", "X1", lags=[0, 1, 2]))
    assert out.satisfied and out.satisfied[0].lags == (0,)


@needs_tigramite
def test_results_record_searches_lag0(chain_df):
    from causalts.cedar import run_cedar
    from causalts.ci_tests import ParCorrGPU
    from causalts.tigramite_result import run_pcmciplus_result

    ci = ParCorrGPU(np.zeros((2, 2)), device="cpu")
    assert run_cedar(chain_df, ci, 2).searches_lag0 is False
    assert run_cedar(chain_df, ci, 2, include_lag0=True).searches_lag0 is True
    assert run_pcmciplus_result(chain_df, ci_test=ci, max_lag=2).searches_lag0
    res = run_pcmciplus_result(chain_df, ci_test=ci, max_lag=2, tau_min=1)
    assert res.searches_lag0 is False


def test_any_range_overlapping_a_required_lag_is_judged_as_written():
    # X0 -> X1 at lag 1 only; [1, 2, 3] ("any") plus a fixed require at lag 2
    r = _Res(_graph([(0, 1, 1)]))
    kn = (
        CausalKnowledge()
        .require_edge("X0", "X1", lags=[1, 2, 3])
        .require_edge("X0", "X1", lags=[2])
    )
    out = r.check_knowledge(kn)
    assert _labels(out.satisfied) == [
        "require_edge('X0', 'X1', lags=[1, 2, 3], quantifier='any')"
    ]
    assert _labels(out.violated) == ["require_edge('X0', 'X1', lags=[2])"]


def test_any_range_lag0_dropped_for_reverse_requirement_is_not_outside():
    # X1 -> X0 required at lag 0 drops lag 0 from the X0 -> X1 range [0, 1]
    # an unoriented X0 o-o X1 at lag 0 is inside the range, not outside it
    r = _Res(_graph([(0, 1, 1), (1, 0, 0), (0, 1, 0)]))
    kn = (
        CausalKnowledge()
        .require_edge("X0", "X1", lags=[0, 1])
        .require_edge("X1", "X0", lags=0)
    )
    out = r.check_knowledge(kn)
    assert _labels(out.satisfied) == [
        "require_edge('X0', 'X1', lags=[0, 1], quantifier='any')"
    ]
    assert _labels(out.unresolved) == ["require_edge('X1', 'X0', lags=[0])"]


# ---------------------------------------------------------------------------
# Round 3 review: untestable cells, missing metadata, no clipping
# ---------------------------------------------------------------------------


def test_untestable_cells_are_unresolved():
    r = _Res(_graph([(0, 1, 2)]))
    r.untestable_mask = _mask([(0, 1, 1), (0, 1, 2)])
    for kn, lag in (
        (CausalKnowledge().forbid_edge("X0", "X1", lags=1), 1),  # absent
        (CausalKnowledge().require_edge("X0", "X1", lags=1), 1),
        (CausalKnowledge().forbid_edge("X0", "X1", lags=2), 2),  # kept by abstention
    ):
        out = r.check_knowledge(kn)
        assert not out.satisfied and not out.violated, out.summary()
        assert [e.detail for e in out.unresolved] == [f"untestable at lags [{lag}]"]


class _Undeclared(CausalResult):
    """A result that records no search domain (as older GRACE / REAP results)."""

    def __init__(self, cg, names=NAMES):
        self.cg_tig = np.asarray(cg)
        self.var_names = list(names)


def test_missing_search_metadata_is_not_evaluated():
    r = _Undeclared(_graph([(0, 1, 1)]))
    for kn in (
        CausalKnowledge().forbid_edge("X1", "X0", lags=0),
        CausalKnowledge().require_edge("X1", "X0", lags=0),
    ):
        out = r.check_knowledge(kn)
        assert [e.detail for e in out.not_evaluated] == ["not searched at lags [0]"]
    # a present edge still counts
    out = r.check_knowledge(CausalKnowledge().forbid_edge("X0", "X1", lags=1))
    assert _labels(out.violated) == ["forbid_edge('X0', 'X1', lags=[1])"]


def test_unknown_name_outside_the_window_raises(res):
    with pytest.raises(ValueError, match="unknown variable"):
        res.check_knowledge(CausalKnowledge().forbid_edge("X0", "nope", lags=99))


def test_contradiction_outside_the_window_raises(res):
    kn = CausalKnowledge().forbid_edge("X0", "X1", lags=9).require_edge("X0", "X1", 9)
    with pytest.raises(ValueError, match="also forbidden"):
        res.check_knowledge(kn)


def _gappy_df(frac, seed=0):
    rng = np.random.default_rng(seed)
    T = 400
    x = rng.standard_normal((T, 3))
    for t in range(1, T):
        x[t, 1] += 0.7 * x[t - 1, 0]
        x[t, 2] += 0.8 * x[t - 1, 1]
    df = pd.DataFrame(x, columns=["X0", "X1", "X2"])
    df.loc[rng.random(T) < frac, "X2"] = np.nan
    return df


def test_cedar_untestable_query_is_unresolved():
    import warnings

    from causalts.cedar import run_cedar
    from causalts.ci_tests import ParCorrGPU

    ci = ParCorrGPU(np.zeros((2, 2)), device="cpu")
    ci._min_samples = 60  # too few complete rows once X2 is involved
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = run_cedar(_gappy_df(0.6), ci, 2)
    assert ("X1", "X2", 1, "cond1", "insufficient_samples") in res.untested_queries
    assert res.untestable_mask[1, 2, 1] and not res.cg_tig[1, 2, 1]
    for kn in (
        CausalKnowledge().forbid_edge("X1", "X2", lags=1),
        CausalKnowledge().require_edge("X1", "X2", lags=1),
    ):
        out = res.check_knowledge(kn)
        assert [e.detail for e in out.unresolved] == ["untestable at lags [1]"]


@needs_tigramite
def test_pcmciplus_untested_links_are_unresolved():
    import warnings

    from causalts.ci_tests import ParCorrGPU
    from causalts.tigramite_result import run_pcmciplus_result

    ci = ParCorrGPU(np.zeros((2, 2)), device="cpu")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = run_pcmciplus_result(
            _gappy_df(0.93), ci_test=ci, max_lag=2, impute="pairwise_complete"
        )
    assert (1, 2, 0) in res.info["untested_links"]
    assert res.untestable_mask[1, 2, 0] and res.untestable_mask[2, 1, 0]
    out = res.check_knowledge(CausalKnowledge().forbid_edge("X1", "X2", lags=0))
    assert [e.detail for e in out.unresolved] == ["untestable at lags [0]"]


def test_cdnots_kept_untestable_adjacency_is_unresolved():
    import warnings

    from causalts import run_cdnots
    from causalts.ci_tests import ParCorrGPU

    ci = ParCorrGPU(np.zeros((2, 2)), device="cpu")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = run_cdnots(_gappy_df(0.93), ci, num_lags=2, include_C=False)
    assert res.untested_queries
    m = res.untestable_mask
    assert m is not None and m[2, 2, 1]
    out = res.check_knowledge(CausalKnowledge().forbid_edge("X2", "X2", lags=1))
    assert [e.detail for e in out.unresolved] == ["untestable at lags [1]"]


def test_every_lag_calls_stay_in_the_window():
    # The run (max_lag=3) accepts this: lag 5 is outside its window.
    r = _Res(_graph([(0, 1, 1), (0, 1, 2), (0, 1, 3)]))
    kn = (
        CausalKnowledge()
        .require_edge("X0", "X1", quantifier="all")
        .forbid_edge("X0", "X1", lags=[5])
    )
    out = r.check_knowledge(kn)
    assert _labels(out.satisfied) == [
        "require_edge('X0', 'X1', lags=None, quantifier='all')"
    ]
    assert [e.lags for e in out.not_evaluated] == [(5,)]
    kn = (
        CausalKnowledge()
        .add_required_edge("X0", "X1", None, None)
        .forbid_edge("X0", "X1", lags=[5])
    )
    assert r.check_knowledge(kn).no_violations
    # ...and raises where the run raises: no admissible lag left in the window.
    kn = (
        CausalKnowledge()
        .require_edge("X0", "X1")
        .forbid_edge("X0", "X1", lags=[0, 1, 2, 3, 7])
    )
    with pytest.raises(ValueError, match="no admissible lag"):
        r.check_knowledge(kn)


def test_legacy_forbid_beyond_a_lag_list_window_is_not_evaluated():
    r = _Res(_graph([(0, 1, 1)]))
    r.lag_list = [1, 2, 3]
    out = r.check_knowledge(CausalKnowledge().add_forbidden_edge("X0", "X1", 5, 0))
    assert not out.satisfied and not out.ok
    assert [(e.lags, e.detail) for e in out.not_evaluated] == [
        ((5,), "not searched at slot [5] (beyond the window)")
    ]
    out = r.check_knowledge(CausalKnowledge().add_forbidden_edge("X0", "X0", 0, 0))
    assert [e.detail for e in out.satisfied] == [
        "nothing to forbid (a lag-0 self-loop)"
    ]


class _CRes(_Res):
    """A result whose last name is a generated node, like Cedar's C_lin."""

    internal_var_names = ("C_lin",)

    def __init__(self, cg):
        super().__init__(cg, names=NAMES + ["C_lin"])


def test_internal_nodes_are_outside_the_knowledge():
    # C_lin -> X0 at lag 0, X0 -> X1 at lag 1
    r = _CRes(_graph([(4, 0, 0), (0, 1, 1)], d=5))
    out = r.check_knowledge(CausalKnowledge().forbid_edge("X1", "X0"))
    assert out.ok, out.summary()
    for kn in (
        CausalKnowledge().forbid_edge("C_lin", "X0"),
        CausalKnowledge().require_edge("X1", "C_lin", lags=1),
        CausalKnowledge().forbid_ancestor("C_lin", "X1"),
    ):
        with pytest.raises(ValueError, match=r"internal.*C_lin"):
            r.check_knowledge(kn)


def test_paths_through_internal_nodes_still_count():
    # X0 -> C -> X1 (an internal node that is an effect, for a generic hook)
    r = _CRes(_graph([(0, 4, 1), (4, 1, 1)], d=5))
    out = r.check_knowledge(CausalKnowledge().forbid_ancestor("X0", "X1"))
    assert _labels(out.violated) == ["forbid_ancestor('X0', 'X1')"]


def test_unsearched_internal_cells_open_no_path():
    """Cedar's mask leaves X -> C and the lag >= 1 C rows unsearched (C is never
    an effect, its lag-0 row stands for every lag); they used to open an
    X0 -> C_lin -> X1 route, so no ancestor constraint could be decided."""
    r = _CRes(_graph([(4, 0, 0), (0, 2, 1)], d=5))
    mask = np.ones((5, 5, 4), dtype=bool)
    mask[:, 4, :] = False  # nothing into C
    mask[4, :, 1:] = False  # C rows searched at lag 0 only
    r.searched_mask = mask
    out = r.check_knowledge(
        CausalKnowledge().forbid_ancestor("X0", "X1").require_ancestor("X1", "X3")
    )
    assert _labels(out.satisfied) == ["forbid_ancestor('X0', 'X1')"], out.summary()
    assert _labels(out.violated) == ["require_ancestor('X1', 'X3')"], out.summary()
    # an edge into the node (a generic hook) and a C -> X cell unsearched at
    # lag 0 still open a path
    r = _CRes(_graph([(0, 4, 1)], d=5))
    mask[4, 1, 0] = False
    r.searched_mask = mask
    out = r.check_knowledge(
        CausalKnowledge().forbid_ancestor("X0", "X1").forbid_ancestor("X0", "X2")
    )
    assert _labels(out.unresolved) == ["forbid_ancestor('X0', 'X1')"], out.summary()
    # C -> X2 was searched at lag 0 and is absent: no route to X2
    assert _labels(out.satisfied) == ["forbid_ancestor('X0', 'X2')"], out.summary()


@pytest.mark.skipif(
    not hasattr(CausalKnowledge, "exogenous"),
    reason="exogenous() / tiers() not on this branch",
)
def test_shorthand_does_not_reach_internal_nodes():
    # Cedar's C_lin -> X0 edge is not covered by exogenous("X0") in the run
    r = _CRes(_graph([(4, 0, 0), (0, 1, 1)], d=5))
    out = r.check_knowledge(CausalKnowledge().exogenous("X0"))
    assert out.ok, out.summary()
    out = r.check_knowledge(CausalKnowledge().tiers([["X0", "X1"], ["X2", "X3"]]))
    assert out.ok, out.summary()


@pytest.fixture
def trend_df(chain_df):
    df = chain_df.copy()
    df["X0"] += np.linspace(0, 6, len(df))  # Cedar's C_lin -> X0
    return df


def test_cedar_c_nodes_are_internal(trend_df):
    from causalts.cedar import run_cedar
    from causalts.ci_tests import ParCorrGPU

    ci = ParCorrGPU(np.zeros((2, 2)), device="cpu")
    kn = CausalKnowledge().forbid_edge("X1", "X0")
    res = run_cedar(trend_df, ci, 3, include_C=True, knowledge=kn)
    assert res.internal_var_names == ("C_lin",)
    assert res.var_names[-1] == "C_lin" and res.cg_tig[-1, 0].any()
    assert res.check_knowledge(kn).no_violations
    # Cedar rejects a constraint on a C node; so does the audit
    on_c = CausalKnowledge().forbid_edge("C_lin", "X0")
    with pytest.raises(ValueError, match="unknown variable"):
        run_cedar(trend_df, ci, 3, include_C=True, knowledge=on_c)
    with pytest.raises(ValueError, match=r"internal.*C_lin"):
        res.check_knowledge(on_c)
    if hasattr(CausalKnowledge, "exogenous"):
        kn = CausalKnowledge().exogenous("X0")
        res = run_cedar(trend_df, ci, 3, include_C=True, knowledge=kn)
        assert res.cg_tig[-1, 0].any()
        assert res.check_knowledge(kn).no_violations


@pytest.mark.parametrize("lag_list", [[1, 1], [0, 1]])
def test_a_lag_list_that_aliases_slots_raises(lag_list):
    # [1, 1]: an edge in the first lag-1 slot would go unseen
    r = _Res(_graph([(0, 1, 1)], max_lag=2))
    r.lag_list = lag_list
    with pytest.raises(ValueError, match="result.lag_list"):
        r.check_knowledge(CausalKnowledge().forbid_edge("X0", "X1", lags=1))


def test_a_tuple_column_label_is_one_name():
    # ("C_lin", 1) is an observed label, not a container holding "C_lin"
    names = ["X0", "X1", "X2", ("C_lin", 1), "C_lin"]
    r = _CRes.__new__(_CRes)
    _Res.__init__(r, _graph([(3, 0, 1)], d=5), names=names)
    kn = CausalKnowledge().forbid_edge(("C_lin", 1), "X0", lags=1)
    out = r.check_knowledge(kn)
    assert len(out.violated) == 1 and out.violated[0].lags == (1,)
    out = r.check_knowledge(CausalKnowledge().forbid_edge("X1", ("C_lin", 1)))
    assert out.ok, out.summary()
