# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""CausalKnowledge.exogenous / sink / tiers: shorthand for forbid_edge, expanded
once the variable list is known."""

import warnings

import numpy as np
import pandas as pd
import pytest

from causalts import run_cdnots, run_cdnots_plus
from causalts.cdnots.ancestral import CausalKnowledge
from causalts.cdnots.phase3_utils import make_background_knowledge
from causalts.cedar import run_cedar
from causalts.ci_tests import ParCorr
from causalts.lges import lges_discovery

L = 2
NAMES = ["X0", "X1", "X2", "X3"]


@pytest.fixture(scope="module")
def df():
    """X0 AR(1); X0 -(lag 1)-> X1 -(lag 0)-> X2; X1 -(lag 1)-> X3."""
    rng = np.random.default_rng(1)
    T = 500
    x = rng.standard_normal((T, 4))
    for t in range(1, T):
        x[t, 0] += 0.6 * x[t - 1, 0]
        x[t, 1] += 0.7 * x[t - 1, 0]
        x[t, 2] += 0.7 * x[t, 1]
        x[t, 3] += 0.6 * x[t - 1, 1]
    return pd.DataFrame(x, columns=NAMES)


def _ci():
    return ParCorr(np.zeros((2, 2)), device="cpu")


def _graph(alg, df, k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if alg == "cedar":
            return run_cedar(df, _ci(), L, include_lag0=True, knowledge=k).cg_tig
        if alg == "cdnots":
            return run_cdnots(
                df, _ci(), num_lags=L, include_C=False, knowledge=k
            ).cg_tig
        if alg == "cdnots+":
            return run_cdnots_plus(
                df, _ci(), num_lags=L, include_C=False, knowledge=k
            ).cg_tig
        if alg == "pcmciplus":
            from causalts.tigramite_discovery import run_pcmciplus

            return run_pcmciplus(df, L, knowledge=k)[0]
        if alg == "lges":
            return lges_discovery(df, L, knowledge=k)[0]
    raise AssertionError(alg)


def _explicit(pairs, lags=None):
    k = CausalKnowledge()
    for c, e in pairs:
        k.forbid_edge(c, e, lags=lags)
    return k


# Each shorthand with its hand-written forbid_edge equivalent.
CASES = {
    "exogenous": (
        lambda: CausalKnowledge().exogenous("X1"),
        lambda: _explicit([("X0", "X1"), ("X2", "X1"), ("X3", "X1")]),
    ),
    "sink": (
        lambda: CausalKnowledge().sink("X0"),
        lambda: _explicit([("X0", "X1"), ("X0", "X2"), ("X0", "X3")]),
    ),
    "tiers": (
        lambda: CausalKnowledge().tiers([["X2", "X3"], ["X1"], "X0"]),
        lambda: _explicit(
            [("X1", "X2"), ("X1", "X3"), ("X0", "X2"), ("X0", "X3"), ("X0", "X1")]
        ),
    ),
    "tiers_lag0": (
        lambda: CausalKnowledge().tiers([["X2"], ["X1"]], contemporaneous_only=True),
        lambda: _explicit([("X1", "X2")], lags=0),
    ),
}

ALGS = ["cedar", "cdnots", "cdnots+", "pcmciplus", "lges"]


@pytest.mark.parametrize("alg", ALGS)
@pytest.mark.parametrize("case", list(CASES))
def test_shorthand_matches_explicit_forbid_edge(df, alg, case):
    if alg == "pcmciplus":
        pytest.importorskip("tigramite")
    sugar, explicit = CASES[case]
    g = _graph(alg, df, sugar())
    assert np.array_equal(g, _graph(alg, df, explicit()))
    # the knowledge is enforced, not just ignored on both sides
    if case == "sink":
        assert g[0, 1:].sum() == 0
    elif case == "exogenous":
        assert g[[0, 2, 3], 1].sum() == 0
    elif case == "tiers_lag0":
        assert g[1, 2, 0] == 0


@pytest.mark.parametrize("alg", ["cedar", "cdnots", "pcmciplus", "lges"])
def test_self_lags_kept(df, alg):
    if alg == "pcmciplus":
        pytest.importorskip("tigramite")
    k = CausalKnowledge().exogenous("X0").sink("X0").tiers([["X0"], ["X1"]])
    g = _graph(alg, df, k)
    assert g[0, 0, 1] == 1  # X0's autoregression survives
    assert g[0, 1:].sum() == 0 and g[1:, 0].sum() == 0


def test_resolved_cells():
    lags = range(L + 1)
    lc = CausalKnowledge().exogenous("X0").resolve_lag_constraints(NAMES, lags)
    assert lc.forbidden == {(i, 0, lg) for i in (1, 2, 3) for lg in lags}
    lc = CausalKnowledge().sink("X0").resolve_lag_constraints(NAMES, lags)
    assert lc.forbidden == {(0, i, lg) for i in (1, 2, 3) for lg in lags}
    k = CausalKnowledge().tiers([["X0", "X1"], ["X2"]])
    assert k.resolve_lag_constraints(NAMES, lags).forbidden == {
        (2, i, lg) for i in (0, 1) for lg in lags
    }
    k = CausalKnowledge().tiers([["X0", "X1"], ["X2"]], contemporaneous_only=True)
    assert k.resolve_lag_constraints(NAMES, lags).forbidden == {(2, 0, 0), (2, 1, 0)}
    assert k.has_lag_constraints
    assert "tiers=" in repr(k) and "contemporaneous_only=True" in repr(k)


def test_exogenous_and_sink_on_same_variable_allowed():
    k = CausalKnowledge().exogenous("X3").sink("X3")
    lc = k.resolve_lag_constraints(NAMES, range(L + 1))
    assert {(3, i, 1) for i in (0, 1, 2)} | {(i, 3, 1) for i in (0, 1, 2)} <= (
        lc.forbidden
    )


def test_variable_in_two_tiers_raises():
    with pytest.raises(ValueError, match="'X1' is in tier 0 and in tier 1"):
        CausalKnowledge().tiers([["X0", "X1"], ["X1"]])


def test_repeated_tiers_combine_but_cannot_contradict():
    k = CausalKnowledge().tiers([["X0"], ["X1"]]).tiers([["X0"], ["X2"]])
    lc = k.resolve_lag_constraints(NAMES, range(L + 1))
    assert lc.forbidden == {(i, 0, lg) for i in (1, 2) for lg in range(L + 1)}
    with pytest.raises(ValueError, match="contradicts an earlier"):
        CausalKnowledge().tiers([["X0"], ["X1"]]).tiers([["X1", "X3"], ["X0"]])
    # a cycle spread over three calls: X0 < X1 < X2 < X0
    k = CausalKnowledge().tiers([["X0"], ["X1"]]).tiers([["X1"], ["X2"]])
    with pytest.raises(ValueError, match="'X0' < 'X1' < 'X2' < 'X0'"):
        k.tiers([["X2"], ["X0"]])
    k.tiers([["X0", "X3"], ["X2"]])  # consistent with the first two: fine


def test_repeated_tiers_chain_into_one_order():
    lags = range(L + 1)
    # X0 < X1 and X1 < X2 imply X0 < X2: X2 -> X0 is forbidden too
    k = CausalKnowledge().tiers([["X0"], ["X1"]]).tiers([["X1"], ["X2"]])
    assert k.resolve_lag_constraints(NAMES, lags).forbidden == {
        (b, a, lg) for a, b in [(0, 1), (1, 2), (0, 2)] for lg in lags
    }
    # the same as one call with three tiers
    one = CausalKnowledge().tiers([["X0"], ["X1"], ["X2"]])
    assert k.resolve_lag_constraints(NAMES, lags) == one.resolve_lag_constraints(
        NAMES, lags
    )
    # a chain through a contemporaneous_only call implies lag 0 only
    k = (
        CausalKnowledge()
        .tiers([["X0"], ["X1"]])
        .tiers([["X1"], ["X2"]], contemporaneous_only=True)
    )
    assert k.resolve_lag_constraints(NAMES, lags).forbidden == (
        {(1, 0, lg) for lg in lags} | {(2, 1, 0), (2, 0, 0)}
    )


def test_bad_arguments_raise():
    with pytest.raises(TypeError):
        CausalKnowledge().tiers("X0")
    for bad in (None, b"X0", ["X0"]):
        with pytest.raises(TypeError, match="column labels"):
            CausalKnowledge().exogenous(bad)
    with pytest.raises(TypeError, match="cannot be bytes"):
        CausalKnowledge().tiers([["X0"], b"X1"])
    with pytest.raises(ValueError):
        CausalKnowledge().sink()
    with pytest.raises(ValueError):
        CausalKnowledge().tiers([["X0"], []])


def test_integer_column_labels(df):
    # pd.DataFrame(array) has integer columns; forbid_edge takes them, so must
    # the shorthands (a bare label is a one-variable tier)
    dfi = df.set_axis(range(4), axis=1)
    k = CausalKnowledge().exogenous(1).sink(0).tiers([[2, 3], 1])
    explicit = _explicit([(0, 1), (2, 1), (3, 1), (0, 2), (0, 3), (1, 2), (1, 3)])
    lags = range(L + 1)
    assert k.resolve_lag_constraints(list(range(4)), lags) == (
        explicit.resolve_lag_constraints(list(range(4)), lags)
    )
    assert np.array_equal(_graph("cedar", dfi, k), _graph("cedar", dfi, explicit))


@pytest.mark.parametrize(
    "tiers",
    [{"X0", "X1"}, frozenset({("X0",), ("X1",)}), {"X0": 0, "X1": 1}, b"X0"],
)
def test_unordered_tiers_raise(tiers):
    # the tier order decides the forbidden edges; a set's order is not fixed
    with pytest.raises(TypeError, match="ordered list of tiers"):
        CausalKnowledge().tiers(tiers)


def test_a_set_is_fine_as_one_tier():
    k = CausalKnowledge().tiers([["X0"], {"X1", "X2"}])
    lc = k.resolve_lag_constraints(NAMES, range(L + 1))
    assert lc.forbidden == {(i, 0, lg) for i in (1, 2) for lg in range(L + 1)}


@pytest.mark.parametrize("tiers", [[], [["X0", "X1"]], ["X0"]])
def test_fewer_than_two_tiers_raise(tiers):
    # one tier constrains nothing, yet would turn on has_lag_constraints
    with pytest.raises(ValueError, match="at least two tiers"):
        CausalKnowledge().tiers(tiers)


@pytest.mark.parametrize(
    "k",
    [
        CausalKnowledge().exogenous("nope"),
        CausalKnowledge().sink("X0", "nope"),
        CausalKnowledge().tiers([["X0"], ["nope"]]),
    ],
)
def test_unknown_names_raise_at_expansion(df, k):
    # stored without the variable list ...
    assert k.has_lag_constraints
    # ... and rejected once it is known
    with pytest.raises(ValueError, match="unknown variable"):
        k.resolve_lag_constraints(NAMES, range(L + 1))
    with pytest.raises(ValueError, match="unknown variable"):
        run_cedar(df, _ci(), L, knowledge=k)


@pytest.mark.parametrize("alg", ["cedar", "cdnots", "lges"])
def test_conflict_with_required_edge_raises_like_forbid_edge(df, alg):
    def req(k):
        return k.require_edge("X0", "X1", lags=1)

    with pytest.raises(ValueError) as explicit:
        _graph(alg, df, req(CausalKnowledge().forbid_edge("X0", "X1")))
    with pytest.raises(ValueError) as sugar:
        _graph(alg, df, req(CausalKnowledge().exogenous("X1")))
    assert str(sugar.value) == str(explicit.value)
    with pytest.raises(ValueError):
        _graph(alg, df, req(CausalKnowledge().tiers([["X1"], ["X0"]])))


@pytest.mark.parametrize(
    "k",
    [
        CausalKnowledge().exogenous("X0"),
        CausalKnowledge().sink("X0"),
        CausalKnowledge().tiers([["X0"], ["X1"]], contemporaneous_only=True),
    ],
)
def test_kinds_reports_lag_edge(k):
    # the shorthands are forbid_edge, so the central capability check sees them
    assert k.kinds() == {"lag_edge"}
    assert k.kinds() == CausalKnowledge().forbid_edge("X1", "X0").kinds()


def test_unsupported_algorithms_refuse(df):
    k = CausalKnowledge().exogenous("X0")
    # an explicit background_knowledge would override the shorthand
    bk = make_background_knowledge(NAMES, L, include_C=False)
    with pytest.raises(ValueError, match="background_knowledge is also given"):
        run_cdnots(
            df, _ci(), num_lags=L, include_C=False, knowledge=k, background_knowledge=bk
        )
    pytest.importorskip("tigramite")
    from causalts.tigramite_discovery import run_jpcmciplus, run_lpcmci

    with pytest.raises(
        NotImplementedError, match=r"exogenous / sink / tiers.*not supported by LPCMCI"
    ):
        run_lpcmci(df, L, knowledge=k)
    with pytest.raises(NotImplementedError, match="not supported by J-PCMCI"):
        run_jpcmciplus(df, L, {i: "system" for i in range(4)}, knowledge=k)


@pytest.mark.parametrize("case", list(CASES))
def test_pcmci_raises_on_lag0_like_explicit_and_matches_at_tau_min_1(df, case):
    # PCMCI leaves lag-0 links unoriented, so the one-way lag-0 part of a
    # shorthand raises with tau_min=0, exactly as the explicit forbid_edge calls.
    pytest.importorskip("tigramite")
    from causalts.tigramite_discovery import run_pcmci

    sugar, explicit = CASES[case]
    with pytest.raises(
        ValueError,
        match=r"tiers\(\) also forbid lag 0 one way: use run_pcmciplus.*contemporaneous_only=True\) would then constrain nothing",
    ):
        run_pcmci(df, L, knowledge=sugar())
    with pytest.raises(ValueError, match="cannot forbid one direction at lag 0") as e:
        run_pcmci(df, L, knowledge=explicit())
    assert "exogenous()" not in str(e.value)  # hint only when shorthands are used
    g, _ = run_pcmci(df, L, tau_min=1, knowledge=sugar())
    g0, _ = run_pcmci(df, L, tau_min=1, knowledge=explicit())
    assert np.array_equal(g, g0)
    if case == "exogenous":
        assert g[[0, 2, 3], 1, 1:].sum() == 0


def test_plan_names_the_shorthand_calls():
    k = (
        CausalKnowledge()
        .exogenous("X0")
        .tiers([["X1"], ["X2"]])
        .tiers([["X2"], ["X3"]], contemporaneous_only=True)
    )
    assert [s.label() for s in k._forbid_sources()] == [
        "exogenous('X0')",
        "tiers([['X1'], ['X2']])",
        "tiers([['X2'], ['X3']], contemporaneous_only=True)",
    ]
    plan = k.compile(NAMES, range(L + 1))
    lab = [s.label() for s in plan.sources_of("forbidden", (3, 0, 1))]
    assert lab == ["exogenous('X0')"]
    # direct: one call
    lab = [s.label() for s in plan.sources_of("forbidden", (2, 1, 1))]
    assert lab == ["tiers([['X1'], ['X2']])"]
    # chained X1 < X2 < X3 (lag 0 only, through the contemporaneous call): both
    assert (3, 1, 0) in plan.forbidden and (3, 1, 1) not in plan.forbidden
    lab = [s.label() for s in plan.sources_of("forbidden", (3, 1, 0))]
    assert lab == [
        "tiers([['X1'], ['X2']])",
        "tiers([['X2'], ['X3']], contemporaneous_only=True)",
    ]
    assert k.kinds() == {"lag_edge"}


def test_plan_vacuous_and_sources_per_call():
    full = CausalKnowledge().tiers([["X0"], ["X1"]])
    k = full.tiers([["X1"], ["X2"]], contemporaneous_only=True)
    # lag 0 not searched: only the contemporaneous_only call has nothing to do
    plan = k.compile(NAMES, range(1, L + 1))
    labels = {i: s.label() for i, s in enumerate(plan.sources)}
    assert [labels[i] for i in plan.vacuous] == [
        "tiers([['X1'], ['X2']], contemporaneous_only=True)"
    ]
    # the same tiers given in full and lag-0 only: both calls are sources and
    # both are behind the lag-0 cell
    k = (
        CausalKnowledge()
        .tiers([["X0"], ["X1"]])
        .tiers([["X0"], ["X1"]], contemporaneous_only=True)
    )
    plan = k.compile(NAMES, range(L + 1))
    assert len(plan.sources) == 2 and plan.vacuous == ()
    assert len(plan.sources_of("forbidden", (1, 0, 0))) == 2
    assert len(plan.sources_of("forbidden", (1, 0, 1))) == 1
    # a call that expands to nothing is still a source, and vacuous
    plan = CausalKnowledge().exogenous("X0").compile(["X0"], range(L + 1))
    assert [s.label() for s in plan.sources] == ["exogenous('X0')"]
    assert plan.vacuous == (0,)


def test_large_tier_spec_compiles_fast():
    import time

    names = [f"V{i}" for i in range(60)]
    k = CausalKnowledge().tiers([names[i : i + 10] for i in range(0, 60, 10)])
    t0 = time.perf_counter()
    plan = k.compile(names, range(3))
    assert time.perf_counter() - t0 < 10
    assert len(plan.forbidden) == 3 * sum(10 * 10 * i for i in range(6))
    # a finely ordered single call, and two overlapping calls (chained)
    names = [f"V{i}" for i in range(200)]
    k = CausalKnowledge().tiers([[v] for v in names])
    t0 = time.perf_counter()
    assert len(k.compile(names, range(2)).forbidden) == 2 * 200 * 199 // 2
    names = names[:80]
    k = CausalKnowledge().tiers([[v] for v in names[:50]])
    k.tiers([[v] for v in names[30:]])
    assert len(k.compile(names, range(2)).forbidden) == 2 * 80 * 79 // 2
    assert time.perf_counter() - t0 < 10


def test_pcmci_hint_only_for_shorthand_cells(df):
    pytest.importorskip("tigramite")
    from causalts.tigramite_discovery import run_pcmci

    # exogenous + sink on X0 forbid both directions: no one-way cell from them
    k = CausalKnowledge().exogenous("X0").sink("X0").forbid_edge("X1", "X2", lags=0)
    with pytest.raises(ValueError, match="cannot forbid one direction") as e:
        run_pcmci(df, L, knowledge=k)
    assert "exogenous()" not in str(e.value)


def test_long_chained_order_has_no_recursion_limit():
    # two overlapping calls chain into a 1100-long order (past CPython's
    # default recursion limit); the expansion is iterative
    names = [f"V{i}" for i in range(1100)]
    k = CausalKnowledge().tiers([[v] for v in names[:600]])
    k.tiers([[v] for v in names[500:]])
    entries = k._forbid_entries(names)
    assert len(entries) == 1100 * 1099 // 2
    first_last = [e for e in entries if e[:2] == ("V1099", "V0")]
    assert [len(e[3]) for e in first_last] == [2]  # both calls on the chain


def test_cedar_plan_carries_shorthand_forbids(df):
    from causalts.cdnots.ancestral import check_plan_output

    k = CausalKnowledge().tiers([["X0"], ["X1", "X2", "X3"]])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = run_cedar(df, _ci(), L, include_lag0=True, knowledge=k)
    plan = res.knowledge_plan
    assert [s.label() for s in plan.sources_of("forbidden", (1, 0, 1))] == [
        "tiers([['X0'], ['X1', 'X2', 'X3']])"
    ]
    assert not any(res.cg_tig[c, e, lag] for c, e, lag in plan.forbidden)
    # the shared output invariant sees the shorthand's cells
    bad = np.array(res.cg_tig, copy=True)
    bad[1, 0, 1] = 1
    with pytest.raises(RuntimeError, match="forbidden X1 -> X0 at lag 1"):
        check_plan_output(bad, plan.forbidden, set(), [], NAMES, "Cedar")


def test_cedar_required_list_clashes_with_shorthand(df):
    k = CausalKnowledge().tiers([["X0"], ["X1"]])
    with pytest.raises(ValueError):
        run_cedar(df, _ci(), L, knowledge=k, required=[("X1", "X0", 1)])
