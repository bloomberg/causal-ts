# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Lag-range background knowledge (forbid_edge / require_edge, quantifier any|all) in Cedar."""

import warnings

import numpy as np
import pandas as pd
import pytest

from causalts.cdnots.ancestral import CausalKnowledge
from causalts.cedar import run_cedar
from causalts.ci_tests import ParCorrGPU

MAX_LAG = 4


@pytest.fixture
def chain_df():
    """X0 -(lag 3)-> X1 -(lag 1)-> X2; X3 independent noise."""
    rng = np.random.default_rng(0)
    T = 600
    x = rng.standard_normal((T, 4))
    for t in range(3, T):
        x[t, 1] += 0.6 * x[t - 3, 0]
        x[t, 2] += 0.6 * x[t - 1, 1]
    return pd.DataFrame(x, columns=["X0", "X1", "X2", "X3"])


def _run(df, **kw):
    ci = ParCorrGPU(np.zeros((2, 2)), device="cpu")
    return run_cedar(df, ci, MAX_LAG, **kw)


def test_baseline_finds_chain(chain_df):
    g = _run(chain_df).cg_tig
    assert g[0, 1, 3] == 1 and g[1, 2, 1] == 1


def test_forbid_summary_removes_pair_at_every_lag(chain_df):
    k = CausalKnowledge().forbid_edge("X0", "X1")
    g = _run(chain_df, knowledge=k).cg_tig
    assert g[0, 1, :].sum() == 0
    assert g[1, 2, 1] == 1


def test_forbid_lag_range_only_removes_those_lags(chain_df):
    k = CausalKnowledge().forbid_edge("X0", "X1", lags=range(2, 5))
    res = _run(chain_df, knowledge=k)
    assert res.cg_tig[0, 1, 2:].sum() == 0
    assert {(0, 1, lg) for lg in (2, 3, 4)} <= set(res.forbidden)
    # lag 3 kept outside the range is not forbidden
    k2 = CausalKnowledge().forbid_edge("X0", "X1", lags=[1, 2])
    assert _run(chain_df, knowledge=k2).cg_tig[0, 1, 3] == 1


@pytest.mark.filterwarnings("ignore:.*is deprecated:DeprecationWarning")
def test_require_all_matches_legacy_required_none(chain_df):
    legacy = _run(chain_df, required=[("X0", "X2", None)])
    k = CausalKnowledge().require_edge("X0", "X2", quantifier="all")
    new = _run(chain_df, knowledge=k)
    np.testing.assert_array_equal(legacy.cg_tig, new.cg_tig)
    np.testing.assert_array_equal(legacy.val_matrix, new.val_matrix)
    assert legacy.cg_tig[0, 2, 1:].all()


@pytest.mark.filterwarnings("ignore:.*is deprecated:DeprecationWarning")
def test_required_none_backward_compatible(chain_df):
    """required=[(c, e, None)]: forced at every lag 1..L, untested, unpruned."""
    res = _run(chain_df, required=[("X3", "X2", None)])
    assert res.cg_tig[3, 2, 1:].all() and res.cg_tig[3, 2, 0] == 0
    assert np.isnan(res.pvalue_matrix[3, 2, 1:]).all()
    assert res.required == [(3, 2, None)]
    assert res.required_any == [] and res.knowledge_unsupported == []
    # the legacy path through CausalKnowledge edge lists is unchanged too
    k = CausalKnowledge().add_required_edge("X3", "X2", cause_lag=2)
    assert _run(chain_df, knowledge=k).cg_tig[3, 2, 2] == 1


def test_require_any_picks_true_lag(chain_df):
    k = CausalKnowledge().require_edge("X0", "X1", lags=range(1, MAX_LAG + 1))
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        res = _run(chain_df, knowledge=k)
    assert list(np.flatnonzero(res.cg_tig[0, 1, :])) == [3]
    assert res.required_any == [(0, 1, (1, 2, 3, 4))]
    assert res.knowledge_unsupported == []


def test_require_any_restricts_to_range(chain_df):
    # The true lag (3) is outside the range: one lag inside it is kept, with
    # a warning only if it is not significant.
    k = CausalKnowledge().require_edge("X0", "X1", lags=[1, 2])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        g = _run(chain_df, knowledge=k).cg_tig
    assert g[0, 1, 3:].sum() == 0 and g[0, 1, 1:3].sum() == 1


def test_require_any_no_signal_warns_and_keeps_one_lag(chain_df):
    k = CausalKnowledge().require_edge("X3", "X1", lags=range(1, 4))
    with pytest.warns(UserWarning, match="no significant lag") as rec:
        res = _run(chain_df, knowledge=k)
    assert res.cg_tig[3, 1, 1:4].sum() == 1
    (v,) = res.knowledge_unsupported
    assert v["cause"] == "X3" and v["effect"] == "X1"
    assert len(v["kept_lags"]) == 1
    # plain rounded floats in the message, never np.float64(...) reprs
    msg = next(str(w.message) for w in rec if "no significant lag" in str(w.message))
    assert "np." not in msg
    assert all(type(p) is float for p in v["max_pvalue"].values())


def test_require_single_lag_is_lag_specific(chain_df):
    k = CausalKnowledge().require_edge("X3", "X1", lags=2)
    res = _run(chain_df, knowledge=k)
    assert res.cg_tig[3, 1, 2] == 1 and (3, 1, 2) in res.required


def test_require_validation():
    k = CausalKnowledge()
    with pytest.raises(ValueError):
        k.require_edge("A", "B", quantifier="some")
    with pytest.raises(ValueError):
        k.forbid_edge("A", "B", lags=[])
    df = pd.DataFrame(np.random.default_rng(1).standard_normal((100, 2)))
    df.columns = ["A", "B"]
    both = CausalKnowledge().forbid_edge("A", "B").require_edge("A", "B")
    with pytest.raises(ValueError, match="no admissible lag"):
        _run(df, knowledge=both)


def test_cdnots_rejects_lag_constraints():
    k = CausalKnowledge().require_edge("A", "B")
    with pytest.raises(NotImplementedError):
        k.to_background_knowledge(["A", "B"], 2)


def test_require_any_lag_rejected_by_cond2_is_a_violation(chain_df, monkeypatch):
    # A lag that passes Cond1 but fails Cond2 was not accepted by Cedar: kept
    # by the fallback, it must be reported, not counted as significant.
    from causalts.cedar.discovery import Cedar

    orig = Cedar._test_at_lag

    def fake(self, cand_idx, target_idx, w_i, *a, **kw):
        res = orig(self, cand_idx, target_idx, w_i, *a, **kw)
        if (cand_idx, target_idx) == (3, 1) and res is not None:
            return (1e-4, 0.5, 0.0, res[3])  # Cond1 passes, Cond2 rejects
        return res

    monkeypatch.setattr(Cedar, "_test_at_lag", fake)
    k = CausalKnowledge().require_edge("X3", "X1", lags=range(1, 4))
    with pytest.warns(UserWarning, match="no significant lag"):
        res = _run(chain_df, knowledge=k, prune=False)
    assert res.cg_tig[3, 1, 1:4].sum() == 1
    assert [v["cause"] for v in res.knowledge_unsupported] == ["X3"]


def test_require_single_and_all_are_validated(chain_df):
    with pytest.raises(ValueError, match="exceeds max_lag"):
        _run(chain_df, knowledge=CausalKnowledge().require_edge("X3", "X1", lags=7))
    k = CausalKnowledge().require_edge("X3", "X1", lags=2).forbid_edge("X3", "X1")
    with pytest.raises(ValueError, match="also forbidden"):
        _run(chain_df, knowledge=k)
    k = (
        CausalKnowledge()
        .require_edge("X3", "X1", quantifier="all")
        .forbid_edge("X3", "X1", 2)
    )
    with pytest.raises(ValueError, match="also forbidden"):
        _run(chain_df, knowledge=k)
    with pytest.raises(ValueError, match="lag 0 is not searched"):
        _run(chain_df, knowledge=CausalKnowledge().require_edge("X3", "X1", lags=0))


def test_cdnots_rejects_lag_constraints_with_background_knowledge(chain_df):
    from causalts.cdnots.phase3_utils import make_background_knowledge, run_cdnots

    names = list(chain_df.columns)
    bk = make_background_knowledge(names, 2, include_C=False)
    k = CausalKnowledge().require_edge("X0", "X1", lags=range(1, 3))
    with pytest.raises(ValueError, match="background_knowledge"):
        run_cdnots(
            chain_df,
            ParCorrGPU(chain_df.to_numpy(), device="cpu"),
            num_lags=2,
            include_C=False,
            knowledge=k,
            background_knowledge=bk,
        )


def test_require_any_duplicate_detected_after_collapse(chain_df):
    # [2, 3] with lag 3 forbidden collapses to lag 2; a second group on the
    # pair must still raise
    k = (
        CausalKnowledge()
        .forbid_edge("X3", "X1", 3)
        .require_edge("X3", "X1", [2, 3])
        .require_edge("X3", "X1", [1, 2])
    )
    with pytest.raises(ValueError, match="given twice"):
        _run(chain_df, knowledge=k)


def test_require_any_mci_veto_keeps_one_lag(chain_df, monkeypatch):
    # Both lags of the group are accepted; MCI (alpha 0) would remove every
    # edge. The veto keeps exactly the lag with the smaller max(p_cond1,
    # p_mci) and prunes the other.
    from causalts.cedar.discovery import Cedar

    orig = Cedar._test_at_lag
    fake_p = {2: 1e-3, 3: 1e-6}

    def fake(self, cand_idx, target_idx, w_i, *a, **kw):
        res = orig(self, cand_idx, target_idx, w_i, *a, **kw)
        if (cand_idx, target_idx) == (0, 1) and res is not None:
            return (fake_p[w_i], 0.5, 0.9, res[3])
        return res

    monkeypatch.setattr(Cedar, "_test_at_lag", fake)
    k = CausalKnowledge().require_edge("X0", "X1", lags=[2, 3])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = _run(chain_df, knowledge=k, multi_lag_keep="all", alpha_mci=0.0)
    g = res.cg_tig
    assert g[0, 1, 3] == 1 and g[0, 1, 2] == 0
    assert g[1, 2, 1] == 0  # ordinary edges are pruned at alpha 0


def test_require_any_cond2_rejected_lag_is_a_violation_with_pruning(
    chain_df, monkeypatch
):
    from causalts.cedar.discovery import Cedar

    orig = Cedar._test_at_lag

    def fake(self, cand_idx, target_idx, w_i, *a, **kw):
        res = orig(self, cand_idx, target_idx, w_i, *a, **kw)
        if (cand_idx, target_idx) == (0, 1) and res is not None:
            return (1e-6, 0.5, 0.0, res[3])  # Cond1 passes, Cond2 rejects
        return res

    monkeypatch.setattr(Cedar, "_test_at_lag", fake)
    # X0 -> X1 at lag 3 is real, so MCI passes the fallback lag; it was still
    # not accepted by Cedar and must be reported
    k = CausalKnowledge().require_edge("X0", "X1", lags=[2, 3])
    with pytest.warns(UserWarning, match="no significant lag"):
        res = _run(chain_df, knowledge=k)
    assert [v["cause"] for v in res.knowledge_unsupported] == ["X0"]


def test_lags_must_be_integers():
    k = CausalKnowledge()
    for bad in ("12", True, [1.7], [1, True]):
        with pytest.raises(TypeError):
            k.require_edge("A", "B", lags=bad)
    assert k.require_edge("A", "B", lags=np.int64(2))._lag_required[-1][2] == (2,)


def test_require_any_range_outside_search_raises(chain_df):
    with pytest.raises(ValueError, match="outside the searched (range|lags)"):
        _run(
            chain_df, knowledge=CausalKnowledge().require_edge("X0", "X1", range(2, 9))
        )
    with pytest.raises(ValueError, match="outside the searched range"):
        _run(chain_df, knowledge=CausalKnowledge().require_edge("X0", "X1", [0, 1]))


def test_forbid_self_loop_raises(chain_df):
    with pytest.raises(ValueError, match="self-loop"):
        _run(chain_df, knowledge=CausalKnowledge().forbid_edge("X1", "X1", lags=2))


@pytest.mark.filterwarnings("ignore:.*is deprecated:DeprecationWarning")
def test_forbid_conflicting_with_legacy_required_raises(chain_df):
    k = CausalKnowledge().forbid_edge("X0", "X1", 3)
    with pytest.raises(ValueError, match="required and also forbidden"):
        _run(chain_df, required=[("X0", "X1", None)], knowledge=k)
    k = CausalKnowledge().forbid_edge("X0", "X1")
    k.add_required_edge("X0", "X1", cause_lag=2)
    with pytest.raises(ValueError, match="required and also forbidden"):
        _run(chain_df, knowledge=k)


@pytest.mark.parametrize("arg", ["forbidden", "required"])
def test_edge_lists_are_deprecated_but_still_work(chain_df, arg):
    with pytest.warns(DeprecationWarning, match=f"{arg}= is deprecated"):
        res = _run(chain_df, **{arg: [("X3", "X1", 2)]})
    assert res.cg_tig[3, 1, 2] == (1 if arg == "required" else 0)


def test_ancestor_constraints_raise_in_cedar(chain_df):
    k = CausalKnowledge().require_ancestor("X0", "X2")
    with pytest.raises(
        NotImplementedError, match="require_ancestor.*not supported by Cedar"
    ):
        _run(chain_df, knowledge=k)


def test_legacy_edges_use_relative_lag(chain_df):
    # cause_lag=4, effect_lag=1 is lag 3, as in CDNOTS / PCMCI / LGES
    kn = CausalKnowledge().add_forbidden_edge("X0", "X1", cause_lag=4, effect_lag=1)
    g = _run(chain_df, knowledge=kn).cg_tig
    assert g[0, 1, 3] == 0
    kn = CausalKnowledge().add_required_edge("X3", "X2", cause_lag=3, effect_lag=1)
    assert _run(chain_df, knowledge=kn).cg_tig[3, 2, 2] == 1


def test_legacy_edges_backwards_in_time(chain_df):
    # a backwards forbid removes the pair's one edge; a backwards require raises
    kn = CausalKnowledge().add_forbidden_edge("X1", "X0", cause_lag=0, effect_lag=3)
    assert _run(chain_df, knowledge=kn).cg_tig[0, 1, 3] == 0
    kn = CausalKnowledge().add_required_edge("X1", "X0", cause_lag=0, effect_lag=3)
    with pytest.raises(ValueError, match="backwards in time"):
        _run(chain_df, knowledge=kn)


def test_make_background_knowledge_uses_relative_lag():
    from causalts.cedar.result import CedarResult

    ns = CedarResult.make_background_knowledge(
        None, forbidden=[("A", "B", 3, 1), ("A", "B", 2)], required=[("C", "D", 2, 0)]
    )
    assert ns.forbidden == [("A", "B", 2), ("A", "B", 2)]
    assert ns.required == [("C", "D", 2)]


@pytest.mark.parametrize("cause", ["X0", "X1"])
def test_legacy_same_lag_required_edge_is_validated(chain_df, cause):
    # cause_lag == effect_lag > 0 is lag 0: not searched by default, and a
    # self-loop at lag 0 is not an edge
    kn = CausalKnowledge().add_required_edge(cause, "X1", cause_lag=2, effect_lag=2)
    with pytest.raises(ValueError, match="lag 0"):
        _run(chain_df, knowledge=kn)
    if cause == "X1":
        with pytest.raises(ValueError, match="self-loop"):
            _run(chain_df, knowledge=kn, include_lag0=True)
    else:  # a valid lag-0 edge once lag 0 is searched
        assert _run(chain_df, knowledge=kn, include_lag0=True).cg_tig[0, 1, 0] == 1


def test_legacy_required_edge_beyond_max_lag_raises(chain_df):
    kn = CausalKnowledge().add_required_edge("X0", "X1", cause_lag=MAX_LAG + 3)
    with pytest.raises(ValueError, match="exceeds max_lag"):
        _run(chain_df, knowledge=kn)
