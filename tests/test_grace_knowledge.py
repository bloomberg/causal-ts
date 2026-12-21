# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""knowledge= in GRACE and REAP: forbidden cells never appear, required cells
always do, through the skeleton, gates, grow rounds, shrink, effect floors and
the lag-0 step; unsupported constraint kinds raise."""

import warnings

import numpy as np
import pandas as pd
import pytest

from causalts import CausalKnowledge
from causalts.grace import run_cdnots_gated, run_grace, run_reap

FAST = dict(verbose=False, device="cpu", max_epochs=5, model_seed=0)


@pytest.fixture(scope="module")
def df():
    """X0 -> X1 -> X2 at lag 1, X0 autoregressive, X0(t) -> X2(t) at lag 0."""
    rng = np.random.default_rng(0)
    T = 200
    x = rng.standard_normal((T, 3))
    for t in range(1, T):
        x[t, 0] += 0.6 * x[t - 1, 0]
        x[t, 1] += 0.7 * x[t - 1, 0]
        x[t, 2] += 0.5 * x[t - 1, 1]
    return pd.DataFrame(x, columns=["X0", "X1", "X2"])


@pytest.fixture(scope="module")
def df_lag0(df):
    out = df.copy()
    out["X2"] = out["X2"] + 0.8 * out["X0"]
    return out


def _g(res):
    return np.asarray(res.cg_tig) != 0


def _grace(df, kn=None, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return run_grace(df, 1, knowledge=kn, **dict(FAST, **kw))


def _reap(df, kn=None, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return run_reap(df, 1, knowledge=kn, verbose=False, **kw)


# GRACE's cases need torch and Lightning (skipped without them); REAP's do not.
_RUNS = [pytest.param(_grace, id="grace", marks=pytest.mark.grace), _reap]
_RUN_FNS = [pytest.param(run_grace, id="grace", marks=pytest.mark.grace), run_reap]


@pytest.mark.parametrize("run", _RUNS, ids=["grace", "reap"])
def test_forbid_removes_a_found_edge_and_require_adds_a_dropped_one(df, run):
    base = _g(run(df))
    assert base[0, 1, 1] and not base[2, 0, 1]
    kn = CausalKnowledge().forbid_edge("X0", "X1", lags=1).require_edge("X2", "X0", 1)
    res = run(df, kn)
    G = _g(res)
    assert not G[0, 1, 1] and G[2, 0, 1]
    assert G[1, 2, 1]  # the rest of the graph is still found
    cand = np.asarray(res.candidate_graph)[:3, :3] != 0
    assert not cand[0, 1, 1] and cand[2, 0, 1]


@pytest.mark.grace
def test_grace_pins_required_gates_open(df):
    kn = CausalKnowledge().require_edge("X2", "X0", 1)
    res = _grace(df, kn, ar_path=False, gate_threshold=0.99, effect_floor=0.0)
    assert res.gate_values[2, 0, 1] == 1.0
    assert _g(res)[2, 0, 1]


@pytest.mark.grace
def test_grace_forbidden_gate_closed_even_at_zero_cutoff(df):
    kn = CausalKnowledge().forbid_edge("X0", "X1", lags=1)
    res = _grace(df, kn, ar_path=False, gate_threshold=0.0, effect_floor=0.0)
    assert res.gate_values[0, 1, 1] == 0.0 and not _g(res)[0, 1, 1]


@pytest.mark.grace
def test_grace_self_loops_follow_knowledge_under_ar_path(df):
    base = _g(_grace(df))
    assert base[0, 0, 1] and not base[1, 1, 1]
    kn = CausalKnowledge().forbid_edge("X0", "X0", 1).require_edge("X1", "X1", 1)
    G = _g(_grace(df, kn))
    assert not G[0, 0, 1] and G[1, 1, 1]


@pytest.mark.parametrize("run", _RUNS, ids=["grace", "reap"])
def test_grow_rounds_skip_forbidden_cells(df, run):
    cand = np.zeros((3, 3, 2), dtype=np.int8)
    cand[1, 2, 1] = 1  # X0 -> X1 left out: the grow round finds it
    kw = dict(candidate_graph=cand, grow_rounds=1)
    base = run(df, **kw)
    assert _g(base)[0, 1, 1]
    kn = CausalKnowledge().forbid_edge("X0", "X1", 1)
    res = run(df, kn, **kw)
    assert not _g(res)[0, 1, 1]
    # the forbidden cell is not a test of the grow family
    assert res.grow_history[0]["n_tests"] == base.grow_history[0]["n_tests"] - 1


def test_reap_required_survives_effect_floor_and_has_pvalue(df):
    kn = CausalKnowledge().require_edge("X2", "X0", 1)
    res = _reap(df, kn, effect_floor="adaptive")
    assert _g(res)[2, 0, 1]
    assert not res.effect_pruned[2, 0, 1]
    assert res.edge_pvalue[2, 0, 1] > 0.001  # kept although not significant


def test_reap_lag0_knowledge_goes_to_cdnots_plus(df_lag0):
    base = _reap(df_lag0, contemporaneous=True)
    assert base.to_marks()[0, 2, 0] == "o-o"  # found, left unoriented
    # forbidding one direction orients the adjacency the other way
    one = _reap(
        df_lag0, CausalKnowledge().forbid_edge("X2", "X0", 0), contemporaneous=True
    )
    assert _g(one)[0, 2, 0] and not _g(one)[2, 0, 0]
    kn = (
        CausalKnowledge()
        .forbid_edge("X0", "X2", 0)
        .forbid_edge("X2", "X0", 0)
        .require_edge("X1", "X0", 0)
    )
    G = _g(_reap(df_lag0, kn, contemporaneous=True))
    assert not G[0, 2, 0] and not G[2, 0, 0] and G[1, 0, 0]
    assert G[0, 1, 1]  # lagged edges unchanged


@pytest.mark.grace
def test_required_lag0_needs_a_lag0_model(df):
    kn = CausalKnowledge().require_edge("X1", "X0", 0)
    with pytest.raises(ValueError, match="contemporaneous=True"):
        _reap(df, kn)
    with pytest.raises(ValueError, match="include_instantaneous=True"):
        _grace(df, kn)
    res = _grace(df, kn, include_instantaneous=True)
    assert _g(res)[1, 0, 0] and not _g(res)[0, 1, 0]  # oriented, no 2-cycle
    assert not np.asarray(res.candidate_graph)[0, 1, 0]  # reverse forbidden
    full = np.ones((3, 3, 2), dtype=np.int8)  # the reverse would be a candidate
    res = _grace(df, kn, include_instantaneous=True, candidate_graph=full)
    assert _g(res)[1, 0, 0] and not _g(res)[0, 1, 0]
    assert not np.asarray(res.candidate_graph)[0, 1, 0]


def test_legacy_edge_knowledge(df):
    kn = CausalKnowledge()._add_legacy_edge(False, "X0", "X1", 1, 0)
    kn._add_legacy_edge(True, "X2", "X0", 1, 0)
    G = _g(_reap(df, kn))
    assert not G[0, 1, 1] and G[2, 0, 1]


def test_empty_knowledge_changes_nothing(df):
    a, b = _reap(df), _reap(df, CausalKnowledge())
    np.testing.assert_array_equal(a.cg_tig, b.cg_tig)
    np.testing.assert_array_equal(a.edge_pvalue, b.edge_pvalue)


@pytest.mark.parametrize(
    "kn",
    [
        CausalKnowledge().require_edge("X0", "X1", lags=(1, 2)),
        CausalKnowledge().require_edge("X0", "X1"),
        CausalKnowledge().forbid_ancestor("X0", "X1"),
    ],
    ids=["any_range", "any_all_lags", "ancestor"],
)
@pytest.mark.parametrize("run", _RUN_FNS, ids=["grace", "reap"])
def test_unsupported_kinds_raise(df, run, kn):
    with pytest.raises(NotImplementedError, match="not supported by (GRACE|REAP)"):
        run(df, 2, knowledge=kn, verbose=False)


@pytest.mark.grace
def test_raw_background_knowledge_and_stability_selection_raise(df):
    from causalts.grace import run_stability_selection

    with pytest.raises(NotImplementedError, match="knowledge= instead"):
        run_cdnots_gated(df, 1, background_knowledge=object(), verbose=False)
    with pytest.raises(NotImplementedError, match="knowledge= instead"):
        run_grace(df, 1, background_knowledge=object(), verbose=False)
    with pytest.raises(TypeError, match="background_knowledge"):
        run_reap(df, 1, background_knowledge=object(), verbose=False)
    kn = CausalKnowledge().forbid_edge("X0", "X1", 1)
    with pytest.raises(NotImplementedError, match="run_grace or run_reap"):
        run_stability_selection(df, 1, knowledge=kn, verbose=False)


def test_contradictory_knowledge_raises(df):
    kn = CausalKnowledge().forbid_edge("X0", "X1", 1)
    kn._add_legacy_edge(True, "X0", "X1", 1, 0)
    with pytest.raises(ValueError):
        _reap(df, kn)


def test_final_guard_reports_broken_knowledge():
    from causalts.grace.gated_discovery import _check_knowledge_held

    forbid = np.zeros((2, 2, 2), dtype=bool)
    require = np.zeros_like(forbid)
    forbid[0, 1, 1] = require[1, 0, 1] = True
    G = np.zeros((2, 2, 2), dtype=np.int8)
    G[0, 1, 1] = 1
    with pytest.raises(
        RuntimeError, match=r"forbidden edges present: A -> B \(lag 1\)"
    ):
        _check_knowledge_held(G, forbid, require, ["A", "B"])
    G[0, 1, 1], G[1, 0, 1] = 0, 1
    _check_knowledge_held(G, forbid, require, ["A", "B"])
    _check_knowledge_held(G, None, None, ["A", "B"])


def test_shrink_and_effect_floor_protect():
    from causalts.grace.grow import prune_effect_floor
    from causalts.grace.shrink import shrink_parents

    rng = np.random.default_rng(1)
    X = rng.standard_normal((300, 2))
    cand = np.ones((2, 2, 2), dtype=bool)
    protect = np.zeros_like(cand)
    protect[1, 0, 1] = True
    G, _, _ = shrink_parents(X, cand, 1)
    assert not G[1, 0, 1]
    G, _, _ = shrink_parents(X, cand, 1, protect=protect)
    assert G[1, 0, 1]
    full = np.zeros((2, 2, 2), dtype=np.int8)
    full[1, 0, 1] = full[0, 1, 1] = 1
    assert prune_effect_floor(X, full, 1, 0.1).sum() == 0
    kept = prune_effect_floor(X, full, 1, 0.1, protect=protect)
    assert kept[1, 0, 1] and not kept[0, 1, 1]


def test_pinned_lag_knowledge_merges_lag0_cells():
    from causalts.grace.contemporaneous import pinned_lag_knowledge

    bk = pinned_lag_knowledge(
        np.zeros((2, 2, 2), dtype=bool),
        1,
        0,
        lag0_forbidden=[(0, 1)],
        lag0_required=[(1, 0)],
    )
    for s in (0, 1):  # every time slice
        assert (f"X{0 + 2 * s}", f"X{1 + 2 * s}") in bk.exact_forbidden
        assert (f"X{1 + 2 * s}", f"X{0 + 2 * s}") in bk.exact_required
        assert (f"X{1 + 2 * s}", f"X{0 + 2 * s}") not in bk.exact_forbidden


@pytest.mark.grace
def test_pinned_gates_do_not_move_the_cutoff():
    from causalts.grace.gated_discovery import li_threshold

    rng = np.random.default_rng(0)
    T, d = 300, 6
    x = rng.standard_normal((T, d))
    for t in range(1, T):
        x[t, 1:] += 0.7 * x[t - 1, :-1]  # chain X0 -> X1 -> ... -> X5
    chain = pd.DataFrame(x, columns=[f"X{i}" for i in range(d)])
    kn = CausalKnowledge()
    req = np.zeros((d, d, 2), dtype=bool)
    for c in (3, 4, 5):
        kn.require_edge(f"X{c}", "X0", 1)
        req[c, 0, 1] = True
    res = _grace(chain, kn, ar_path=False, gate_threshold="li", effect_floor=0.0)
    free = li_threshold(np.where(req, 0.0, res.gate_values))
    assert res.gate_threshold == (0.5 if free is None else free)
    # with the pinned gates counted, Li would pick another cutoff
    assert li_threshold(res.gate_values) != free


@pytest.mark.grace
def test_lambda_cv_models_pin_required_gates(df, monkeypatch):
    from causalts.grace import gated_discovery as gd

    seen = {}
    real = gd.compute_lambda_cv

    def spy(*args, **kw):
        seen["pinned"] = kw.get("pinned")
        return real(*args, **dict(kw, n_lambdas=1, max_epochs=1, warm_start_epochs=1))

    pins = []
    real_pin = gd.GatedCausalDiscovery.set_pinned_mask

    def pin_spy(self, pinned):
        pins.append(pinned)
        return real_pin(self, pinned)

    monkeypatch.setattr(gd, "compute_lambda_cv", spy)
    monkeypatch.setattr(gd.GatedCausalDiscovery, "set_pinned_mask", pin_spy)
    kn = CausalKnowledge().require_edge("X2", "X0", 1)
    _grace(df, kn, lambda_cv=True, grow_rounds=0)
    assert seen["pinned"][2, 0, 1] and seen["pinned"].sum() == 1
    assert len(pins) == 2  # the CV model and the final model


@pytest.mark.grace
def test_ar_head_drops_forbidden_self_lags():
    import torch

    from causalts.grace.gated_discovery import GatedCausalDiscovery

    torch.manual_seed(0)
    m = GatedCausalDiscovery(num_vars=2, max_lag=2, ar_path=True)
    with torch.no_grad():
        m.ar_lin.fill_(1.0)
        m.ar_W2.fill_(1.0)
    m.eval()
    x = torch.randn(16, 2, 3)  # [batch, var, lag L..0]
    x2 = x.clone()
    x2[:, 0, 1] += 5.0  # X0 at lag 1 (internal index L - 1)

    def mu(model, inp):
        with torch.no_grad():
            return model(inp)[0][:, 0]

    assert not torch.allclose(mu(m, x), mu(m, x2))  # the AR head uses it
    forbid = np.zeros((2, 2, 3), dtype=bool)
    forbid[0, 0, 1] = True
    m.set_ar_forbidden(forbid)
    torch.testing.assert_close(mu(m, x), mu(m, x2))  # ... and now does not
    x3 = x.clone()
    x3[:, 0, 0] += 5.0  # X0 at lag 2 is still an input
    assert not torch.allclose(mu(m, x), mu(m, x3))
    m.set_ar_forbidden(None)
    assert m._ar_keep is None


@pytest.mark.grace
def test_grace_forbidden_self_lag_is_no_model_input(df, monkeypatch):
    from causalts.grace import gated_discovery as gd
    from causalts.grace import grow

    calls, excl = [], []
    real_set = gd.GatedCausalDiscovery.set_ar_forbidden
    real_test = grow.self_loop_test

    def set_spy(self, forbidden):
        real_set(self, forbidden)
        calls.append(None if self._ar_keep is None else self._ar_keep.numpy())

    def test_spy(*args, **kw):
        excl.append(kw.get("exclude"))
        return real_test(*args, **kw)

    monkeypatch.setattr(gd.GatedCausalDiscovery, "set_ar_forbidden", set_spy)
    monkeypatch.setattr(grow, "self_loop_test", test_spy)
    kn = CausalKnowledge().forbid_edge("X0", "X0", 1)
    res = _grace(df, kn)
    assert not _g(res)[0, 0, 1]
    assert calls and all(k[0, -1] == 0 and k[1:].all() for k in calls)
    assert excl and all(e is not None and e[0, 0, 1] for e in excl)


_SHORTHAND = hasattr(CausalKnowledge(), "exogenous")


@pytest.mark.skipif(not _SHORTHAND, reason="needs exogenous / sink / tiers")
@pytest.mark.parametrize("run", _RUNS, ids=["grace", "reap"])
def test_shorthand_is_enforced(df, run):
    # exogenous / tiers expand to fixed-lag forbids, which GRACE and REAP enforce
    G = _g(run(df, CausalKnowledge().exogenous("X1")))
    assert not G[:, 1][[0, 2]].any() and _g(run(df))[0, 1, 1]
    G = _g(run(df, CausalKnowledge().tiers([["X2"], ["X0", "X1"]])))
    assert not G[[0, 1], 2].any()


@pytest.mark.parametrize("run", _RUNS, ids=["grace", "reap"])
def test_knowledge_compiled_once_and_kept_on_result(df, run, monkeypatch):
    from causalts.cdnots.ancestral import CausalKnowledge as CK

    n = []
    real = CK.compile

    def spy(self, *a, **kw):
        n.append(1)
        return real(self, *a, **kw)

    monkeypatch.setattr(CK, "compile", spy)
    kn = CausalKnowledge().forbid_edge("X0", "X1", 1).require_edge("X2", "X0", 1)
    res = run(df, kn)
    assert len(n) == 1  # the CDNOTS skeleton reads the plan, not the knowledge
    plan = res.knowledge_plan
    assert (0, 1, 1) in plan.forbidden and (2, 0, 1) in plan.required
    assert run(df).knowledge_plan is None


@pytest.mark.grace
def test_search_domain_metadata(df, df_lag0):
    res = _grace(df)  # default: lagged edges only, AR head
    m = res.searched_mask
    assert res.searches_lag0 is False and m.shape == res.cg_tig.shape
    assert not m[:, :, 0].any()
    assert m[0, 0, 1]  # the self-loop test decided X0's own lag
    assert (m | ~(_g(res))).all()  # every reported edge was searched

    # a supplied candidate graph, no grow round: cells outside it were not searched
    cand = np.zeros((3, 3, 2), dtype=np.int8)
    cand[0, 1, 1] = cand[1, 2, 1] = 1
    res = _grace(df, ar_path=False, grow_rounds=0, candidate_graph=cand)
    assert res.searched_mask[0, 1, 1] and res.searched_mask[1, 2, 1]
    assert res.searched_mask.sum() == 2  # e.g. X2 -> X0 was never considered
    res = _reap(df, grow_rounds=0, candidate_graph=cand)
    assert res.searched_mask.sum() == 2 and res.searches_lag0 is False
    # the grow round tests the pairs outside the candidates
    res = _reap(df, grow_rounds=1, candidate_graph=cand)
    assert res.searched_mask[2, 0, 1] and not res.searched_mask[:, :, 0].any()

    # lag 0 is searched only when modelled
    kn = CausalKnowledge().forbid_edge("X0", "X2", 0).forbid_edge("X1", "X0", 1)
    res = _reap(df_lag0, kn, contemporaneous=True)
    m = res.searched_mask
    assert res.searches_lag0 is True and m[2, 0, 0] and m[0, 1, 0]
    assert not np.diagonal(m[:, :, 0]).any()
    res = _grace(df, include_instantaneous=True, ar_path=False)
    assert res.searches_lag0 is True


@pytest.mark.parametrize("run", _RUNS, ids=["grace", "reap"])
def test_search_domain_is_before_knowledge(df, df_lag0, run):
    # A forbidden cell left the candidates only because of the knowledge, so it
    # counts as searched: knowledge never narrows the search domain.
    kn = CausalKnowledge().forbid_edge("X0", "X1", 1).forbid_edge("X2", "X2", 1)
    m = run(df, kn).searched_mask
    assert m[0, 1, 1] and m[2, 2, 1]  # X0 -> X1 is a true edge; forbidden here
    assert not m[:, :, 0].any()  # lag 0 is not modelled: an engine setting
    lag0 = dict(include_instantaneous=True) if run is _grace else {}
    lag0 = dict(lag0, contemporaneous=True) if run is _reap else lag0
    kn0 = CausalKnowledge().forbid_edge("X0", "X2", 0)
    m = run(df_lag0, kn0, **lag0).searched_mask
    assert m[0, 2, 0] and not np.diagonal(m[:, :, 0]).any()
    # a caller's candidate graph is the engine's domain: a forbidden cell in it
    # counts, one outside it (with no grow round) does not
    cand = np.zeros((3, 3, 2), dtype=np.int8)
    cand[0, 1, 1] = cand[1, 2, 1] = 1
    kn = CausalKnowledge().forbid_edge("X0", "X1", 1).forbid_edge("X2", "X0", 1)
    kw = dict(grow_rounds=0, candidate_graph=cand)
    if run is _grace:
        kw["ar_path"] = False
    m = run(df, kn, **kw).searched_mask
    assert m[0, 1, 1] and not m[2, 0, 1] and m.sum() == 2
    # ... unless a grow round would have tested it
    kw["grow_rounds"] = 1
    assert run(df, kn, **kw).searched_mask[2, 0, 1]


def _has_audit():
    from causalts.grace.result import GraceResult

    return hasattr(GraceResult, "check_knowledge")


@pytest.mark.skipif(not _has_audit(), reason="needs result.check_knowledge")
@pytest.mark.parametrize("run", _RUNS, ids=["grace", "reap"])
def test_audit_of_an_enforced_forbid_is_satisfied(df, df_lag0, run):
    kn = CausalKnowledge().forbid_edge("X0", "X1", 1)
    check = run(df, kn).check_knowledge(kn)
    assert len(check.satisfied) == 1 and check.ok
    lag0 = dict(include_instantaneous=True) if run is _grace else {}
    lag0 = dict(lag0, contemporaneous=True) if run is _reap else lag0
    kn0 = CausalKnowledge().forbid_edge("X0", "X2", 0)
    check = run(df_lag0, kn0, **lag0).check_knowledge(kn0)
    assert len(check.satisfied) == 1 and check.ok


def test_old_pickles_get_none_for_new_fields():
    from causalts.grace.result import GraceResult

    res = GraceResult.__new__(GraceResult)  # as unpickled before the fields
    assert res.knowledge_plan is None and res.searched_mask is None
    assert res.searches_lag0 is None and res.untestable_mask is None


@pytest.mark.skipif(not _has_audit(), reason="needs result.check_knowledge")
@pytest.mark.parametrize("run", _RUNS, ids=["grace", "reap"])
def test_a_forbid_whose_test_would_be_undefined_is_unresolved(df, run):
    # A constant cause has no feature block: had the cell not been forbidden its
    # test would have been undefined, so the forbid is not "searched and absent".
    dk = df.assign(K=1.0)
    kn = (
        CausalKnowledge()
        .forbid_edge("K", "X1", lags=1)
        .forbid_edge("K", "K", lags=1)  # its self-loop test: an exact fit
        .forbid_edge("X0", "X1", lags=1)
    )
    res = run(dk, kn)
    m, u = res.searched_mask, res.untestable_mask
    assert u[3, 1, 1] and not m[3, 1, 1]
    assert u[3, 3, 1] and not m[3, 3, 1]
    assert m[0, 1, 1] and not u[0, 1, 1]  # a defined test still counts
    check = res.check_knowledge(kn)
    assert [c.constraint for c in check.satisfied] == [
        "forbid_edge('X0', 'X1', lags=[1])"
    ]
    assert sorted(c.constraint for c in check.unresolved) == [
        "forbid_edge('K', 'K', lags=[1])",
        "forbid_edge('K', 'X1', lags=[1])",
    ]
    assert all("untestable" in c.detail for c in check.unresolved)
    assert not check.ok


def test_untestable_lag0_pairs_of_the_contemporaneous_step(df_lag0, monkeypatch):
    import causalts.grace.contemporaneous as cm

    real = cm.contemporaneous_edges

    def abstaining(*a, **kw):  # as if CDNOTS+ could not test X0 - X2 at lag 0
        r = real(*a, **kw)
        r.untested_queries = [(0, 2, (), "too few complete rows")]
        return r

    monkeypatch.setattr(cm, "contemporaneous_edges", abstaining)
    res = _reap(df_lag0, contemporaneous=True)
    u, m = res.untestable_mask, res.searched_mask
    assert u[0, 2, 0] and u[2, 0, 0] and u.sum() == 2
    assert not m[0, 2, 0] and not m[2, 0, 0] and m[0, 1, 0]
    if _has_audit():
        check = res.check_knowledge(CausalKnowledge().forbid_edge("X0", "X2", 0))
        assert len(check.unresolved) == 1 and not check.violated


@pytest.mark.grace
def test_runs_without_knowledge_have_no_untestable_cells(df):
    assert _grace(df).untestable_mask is None
    assert _reap(df, contemporaneous=True).untestable_mask is None
