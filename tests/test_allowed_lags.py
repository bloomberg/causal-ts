# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""``allowed_lags``: a contiguous window with a hard prior on cross-variable
lags, and graphs indexed by real lag (#272).

The contract tests run CDNOTS / CDNOTS+ on a d-separation oracle, so they
check the algorithm, not finite-sample recovery.
"""

import numpy as np
import pandas as pd
import pytest

from causalts.cdnots.ancestral import CausalKnowledge
from causalts.cdnots.phase3_utils import run_cdnots, run_cdnots_plus
from causalts.ci_tests.parcorr_gpu import ParCorrGPU
from causalts.utils.helpers import evaluate_graph
from tests._dsep_oracle import DSepOracle

RUNNERS = [run_cdnots, run_cdnots_plus]


def _df(d, T=200, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        rng.standard_normal((T, d)), columns=[f"X{i}" for i in range(d)]
    )


def _links(d, L, edges):
    g = np.zeros((d, d, L + 1), dtype=int)
    for c, e, lag in edges:
        g[c, e, lag] = 1
    return g


def _run(runner, links, num_lags, **kw):
    d = links.shape[0]
    return runner(
        _df(d),
        DSepOracle(links, links.shape[2] - 1),
        num_lags=num_lags,
        include_C=False,
        show_progress=False,
        **kw,
    )


def _cross(g):
    """Cross-variable cells of a (d, d, L+1) graph."""
    off = ~np.eye(g.shape[0], dtype=bool)
    return g & off[:, :, None]


# ---------------------------------------------------------------------------
# Real-lag indexing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("runner", RUNNERS)
@pytest.mark.parametrize("allowed", [[3], [1, 3]])
def test_a_lag3_edge_is_at_index_3(runner, allowed):
    # X0(t-3) -> X1(t), X2 independent
    links = _links(3, 3, [(0, 1, 3)])
    res = _run(runner, links, None, allowed_lags=allowed)
    assert res.num_lags == 3 and res.cg_tig.shape == (3, 3, 4)
    assert res.allowed_lags == allowed
    np.testing.assert_array_equal(_cross(res.cg_tig.astype(bool)), links.astype(bool))


@pytest.mark.parametrize("runner", RUNNERS)
def test_an_excluded_lag3_edge_does_not_move_to_another_lag(runner):
    # allowed_lags=[2, 4] excludes the true lag: nothing is found at 2 or 4,
    # and the axis is still the real lag 0..4 (the old slot window [0, 2, 4]
    # had three slots).
    links = _links(3, 4, [(0, 1, 3)])
    res = _run(runner, links, None, allowed_lags=[2, 4])
    assert res.cg_tig.shape == (3, 3, 5)
    assert not _cross(res.cg_tig.astype(bool)).any()


@pytest.mark.parametrize("runner", RUNNERS)
def test_all_lags_allowed_is_the_plain_run(runner):
    links = _links(3, 3, [(0, 1, 1), (1, 2, 2), (2, 2, 1), (0, 2, 0)])
    plain = _run(runner, links, 3, return_pvals=True)
    full = _run(runner, links, 3, allowed_lags=[1, 2, 3], return_pvals=True)
    np.testing.assert_array_equal(plain.to_marks(), full.to_marks())
    np.testing.assert_array_equal(plain.pvalue_matrix, full.pvalue_matrix)
    assert plain.search_domain_mask.all() == full.search_domain_mask.all()


# ---------------------------------------------------------------------------
# Removals and self-lags
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("runner", RUNNERS)
def test_lag1_removals_never_touch_a_lag2_pair(runner):
    # X0(t-2) -> X1(t) and X0's own lag-1 autoregression: X0(t-1) - X1(t) is
    # removed by a test (given X0(t-2)); the lag-2 edge stays at index 2. The
    # sparse window [1, 3] read slot shifts as lag shifts and removed it.
    links = _links(2, 3, [(0, 1, 2), (0, 0, 1)])
    res = _run(runner, links, 3, allowed_lags=[1, 2, 3])
    assert res.cg_tig[0, 1, 2] == 1 and res.cg_tig[0, 1, 1] == 0
    res = _run(runner, links, 3, allowed_lags=[1, 2])
    assert res.cg_tig[0, 1, 2] == 1


@pytest.mark.parametrize("runner", RUNNERS)
def test_self_lags_stay_allowed_at_every_lag(runner):
    # X1(t-2) -> X1(t) is autoregression: allowed_lags=[1, 3] does not touch it
    links = _links(2, 3, [(0, 1, 1), (1, 1, 2)])
    res = _run(runner, links, 3, allowed_lags=[1, 3])
    assert res.cg_tig[1, 1, 2] == 1 and res.cg_tig[0, 1, 1] == 1
    assert res.search_domain_mask[1, 1, 2]


# ---------------------------------------------------------------------------
# Search domain: mask and p-values
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("runner", RUNNERS)
def test_excluded_cells_are_out_of_the_domain_with_nan_pvalues(runner):
    links = _links(3, 3, [(0, 1, 3), (1, 2, 1)])
    res = _run(runner, links, None, allowed_lags=[1, 3], return_pvals=True)
    mask = res.search_domain_mask
    assert mask.shape == res.cg_tig.shape == res.pvalue_matrix.shape
    for c in range(3):
        for e in range(3):
            assert mask[c, e, 2] == (c == e)  # lag 2: self-lags only
            assert mask[c, e, 0] == (c != e)  # lag 0: no self-loop
            assert mask[c, e, 1] and mask[c, e, 3]
    assert np.isnan(res.pvalue_matrix[~mask]).all()
    # cells in the domain that were tested carry their p-value
    assert not np.isnan(res.pvalue_matrix[0, 1, 3])


def test_no_allowed_lags_keeps_the_full_domain():
    links = _links(2, 2, [(0, 1, 1)])
    res = _run(run_cdnots, links, 2)
    assert res.allowed_lags is None
    expect = np.ones((2, 2, 3), dtype=bool)
    expect[[0, 1], [0, 1], 0] = False
    np.testing.assert_array_equal(res.search_domain_mask, expect)


# ---------------------------------------------------------------------------
# Knowledge
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("runner", RUNNERS)
def test_knowledge_acts_at_the_real_lag(runner):
    links = _links(3, 3, [(0, 1, 3), (2, 1, 1)])
    kn = CausalKnowledge().forbid_edge("X0", "X1", lags=3)
    res = _run(runner, links, 3, allowed_lags=[1, 3], knowledge=kn)
    assert res.cg_tig[0, 1].sum() == 0  # the forbid hit lag 3, nothing else moved
    assert res.cg_tig[2, 1, 1] == 1
    assert kn.get_allowed_lags() is None  # the caller's knowledge is not changed
    kn = CausalKnowledge().require_edge("X2", "X0", lags=1)
    res = _run(runner, links, 3, allowed_lags=[1, 3], knowledge=kn)
    assert res.cg_tig[2, 0, 1] == 1 and res.cg_tig[0, 1, 3] == 1


@pytest.mark.parametrize("runner", RUNNERS)
def test_a_required_edge_at_an_excluded_lag_raises(runner):
    links = _links(2, 3, [(0, 1, 3)])
    kn = CausalKnowledge().require_edge("X0", "X1", lags=2)
    with pytest.raises(ValueError, match="lag 2 is also forbidden"):
        _run(runner, links, 3, allowed_lags=[1, 3], knowledge=kn)
    kn = CausalKnowledge().require_edge("X0", "X1", lags=[2])
    with pytest.raises(ValueError, match="forbidden"):
        _run(runner, links, None, knowledge=kn.allowed_lags([1, 3]))


def test_allowed_lags_in_knowledge_sets_the_default_window():
    links = _links(2, 4, [(0, 1, 4)])
    res = _run(run_cdnots, links, None, knowledge=CausalKnowledge().allowed_lags([4]))
    assert res.num_lags == 4 and res.cg_tig[0, 1, 4] == 1


def test_knowledge_sugar_round_trips_and_compiles():
    kn = CausalKnowledge().allowed_lags([5, 1, 10])
    assert kn.get_allowed_lags() == [1, 5, 10]
    assert CausalKnowledge.from_dict(kn.to_dict()).get_allowed_lags() == [1, 5, 10]
    assert kn.variable_names() == []
    plan = kn.compile(["A", "B"], range(11))
    want = {(c, e, lg) for c, e in ((0, 1), (1, 0)) for lg in range(2, 10) if lg != 5}
    assert set(plan.forbidden) == want
    # repeated calls keep the lags both allow
    assert kn.allowed_lags([1, 2, 5]).get_allowed_lags() == [1, 5]
    with pytest.raises(ValueError, match="leaves no lag"):
        kn.allowed_lags([3])
    with pytest.raises(ValueError, match="exceed max_lag"):
        CausalKnowledge().allowed_lags([4]).compile(["A", "B"], range(3))


def test_unsupported_algorithms_refuse_allowed_lags():
    from causalts.knowledge_support import check_supported

    kn = CausalKnowledge().allowed_lags([1])
    assert kn.kinds() == {"lag_edge"}
    with pytest.raises(NotImplementedError):
        check_supported(kn, "LPCMCI")


# ---------------------------------------------------------------------------
# Effects
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def lag3_result():
    rng = np.random.default_rng(3)
    T = 1500
    x = rng.standard_normal(T)
    y = 0.3 * rng.standard_normal(T)
    y[3:] += 0.8 * x[:-3]
    df = pd.DataFrame({"X": x, "Y": y})
    res = run_cdnots(
        df,
        ParCorrGPU(np.zeros((2, 2)), device="cpu"),
        allowed_lags=[3],
        include_C=False,
        show_progress=False,
    )
    assert res.cg_tig[0, 1, 3] == 1
    return res


def test_effect_at_lag3_is_recovered(lag3_result):
    pytest.importorskip("dowhy")
    est = lag3_result.estimate_effect("X", "Y", treatment_lag=3)
    assert abs(est.value - 0.8) < 0.05


def test_effect_at_an_excluded_lag_warns_and_estimates(lag3_result):
    pytest.importorskip("dowhy")
    # a total effect: the excluded direct edge only narrows it to indirect
    # paths, so the estimate is returned with a warning (here X is white
    # noise, so there are none and the estimate is near zero)
    with pytest.warns(
        UserWarning, match=r"direct edge X\(t-1\) -> Y\(t\).*allowed_lags"
    ):
        est = lag3_result.estimate_effect("X", "Y", treatment_lag=1)
    assert np.isfinite(est.value) and abs(est.value) < 0.1
    with pytest.warns(UserWarning, match="covers only indirect paths"):
        lag3_result.to_dowhy_identification("X", "Y", treatment_lag=2)


def test_excluded_lag_effect_is_carried_by_a_mediated_path():
    pytest.importorskip("dowhy")
    # X(t-2) -> X(t-1) -> Y(t): allowed_lags=[1] forbids X(t-2) -> Y(t), but
    # the self-lag is unrestricted, so the lag-2 total effect is 0.6 * 0.8
    rng = np.random.default_rng(5)
    T = 3000
    x = rng.standard_normal(T)
    y = 0.3 * rng.standard_normal(T)
    for t in range(1, T):
        x[t] += 0.6 * x[t - 1]
        y[t] += 0.8 * x[t - 1]
    res = run_cdnots(
        pd.DataFrame({"X": x, "Y": y}),
        ParCorrGPU(np.zeros((2, 2)), device="cpu"),
        num_lags=2,
        allowed_lags=[1],
        include_C=False,
        show_progress=False,
    )
    assert res.cg_tig[0, 0, 1] == 1 and res.cg_tig[0, 1, 1] == 1
    assert not res.search_domain_mask[0, 1, 2]
    with pytest.warns(UserWarning, match="covers only indirect paths"):
        est = res.estimate_effect("X", "Y", treatment_lag=2)
    assert abs(est.value - 0.48) < 0.08


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def test_evaluate_graph_full_axis_and_search_domain_views():
    truth = _links(2, 3, [(0, 1, 2)])
    est = np.zeros_like(truth)
    domain = np.ones(truth.shape, dtype=bool)
    domain[0, 1, 2] = domain[1, 0, 2] = False  # allowed_lags=[1, 3]
    full = evaluate_graph(est, truth)
    dom = evaluate_graph(est, truth, search_domain_mask=domain)
    assert full["FN"] == 1 and full["TP"] == 0
    assert dom["FN"] == 0 and dom["FP"] == 0 and dom["SHD"] == 0
    with pytest.raises(ValueError, match="search_domain_mask"):
        evaluate_graph(est, truth, search_domain_mask=domain[:, :, :2])
