# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for REAP's ``basis="linear"`` (linear prune and grow blocks)."""

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.stats import f as f_dist

from causalts.grace.gated_discovery import run_cdnots_gated
from causalts.grace.grow import (
    _level_indicators,
    _nuisance_block,
    _nuisance_features,
    _parent_block,
    feature_block,
    grow_candidates,
    linear_basis,
    spline_basis,
)
from causalts.grace.runners import run_reap
from causalts.grace.shrink import _lagged, block_test, shrink_parents


def _linear_var(T=400, seed=0):
    """Linear-Gaussian VAR(1): x0 -> x1, x1 -> x2, x0 -> x3, all with own lag."""
    rng = np.random.default_rng(seed)
    d = 4
    X = np.zeros((T, d))
    e = rng.standard_normal((T, d))
    for t in range(1, T):
        X[t, 0] = 0.5 * X[t - 1, 0] + e[t, 0]
        X[t, 1] = 0.3 * X[t - 1, 1] + 0.6 * X[t - 1, 0] + e[t, 1]
        X[t, 2] = 0.3 * X[t - 1, 2] + 0.5 * X[t - 1, 1] + e[t, 2]
        X[t, 3] = 0.4 * X[t - 1, 3] - 0.5 * X[t - 1, 0] + e[t, 3]
    truth = np.zeros((d, d, 3), bool)
    for j in range(d):
        truth[j, j, 1] = True
    truth[0, 1, 1] = truth[1, 2, 1] = truth[0, 3, 1] = True
    return X, truth


def _all_lagged(d, L):
    cand = np.ones((d, d, L + 1), bool)
    cand[:, :, 0] = False
    return cand


# ---- blocks ----


def test_linear_basis_continuous_is_x_itself():
    x = np.random.default_rng(0).standard_normal(200)
    B = linear_basis(x)
    assert B.shape == (200, 1)
    np.testing.assert_array_equal(B[:, 0], x)
    np.testing.assert_array_equal(feature_block(x, "linear"), B)


def test_linear_basis_discrete_constant_and_merged_as_spline():
    rng = np.random.default_rng(1)
    binary = (rng.random(300) < 0.4).astype(float)
    three = rng.integers(0, 3, 300).astype(float)
    for x in (binary, three):
        np.testing.assert_array_equal(linear_basis(x), spline_basis(x))
        assert linear_basis(x).shape[1] == len(np.unique(x)) - 1
    assert linear_basis(np.ones(50)).shape == (50, 0)
    rare = np.zeros(100)
    rare[:3] = 1.0  # rare level seen in 3 rows: merged, so no columns
    assert linear_basis(rare).shape == (100, 0)
    Z = rare[:, None, None] * np.ones((1, 1, 2))
    with pytest.warns(UserWarning, match="no linear feature columns"):
        assert _parent_block(Z, 0, 1, "linear").shape == (100, 0)


def test_linear_nuisance_block_is_linear_not_spline():
    x = np.random.default_rng(2).standard_normal(300)
    B = _nuisance_block(x, "linear", "spline")
    assert B.shape == (300, 1)
    np.testing.assert_array_equal(B[:, 0], x)
    # discrete: every level, rare ones not merged (as under "spline")
    disc = np.zeros(300)
    disc[:3] = 1.0
    disc[3:150] = 2.0
    np.testing.assert_array_equal(
        _nuisance_block(disc, "linear", "rff"), _level_indicators(disc)
    )
    assert _nuisance_block(np.ones(30), "linear", "linear").shape == (30, 0)
    with pytest.raises(ValueError, match="nuisance_basis"):
        _nuisance_block(x, "poly", "spline")


def test_nuisance_features_same_linear_basis_unmerges_discrete():
    rng = np.random.default_rng(3)
    n = 200
    Z = rng.standard_normal((n, 2, 2))
    Z[:, 1, 1] = 0.0
    Z[:4, 1, 1] = 1.0  # rare level: merged into a neighbour as a tested block
    Z[100:, 1, 1] = 2.0
    feats = {(c, 1): _parent_block(Z, c, 1, "linear") for c in range(2)}
    nf = _nuisance_features(Z, feats, "linear", "linear")
    assert nf[(0, 1)] is feats[(0, 1)]
    assert feats[(1, 1)].shape[1] == 1 and nf[(1, 1)].shape[1] == 2
    assert _nuisance_features(Z, feats, None, "linear") is feats


# ---- plumbing ----


def test_grow_candidates_linear_finds_linear_edges():
    X, truth = _linear_var()
    empty = np.zeros_like(truth)
    added, n = grow_candidates(X, empty, empty, 2, basis="linear")
    assert n == 32
    assert added[truth].all()
    added2, _ = grow_candidates(
        X, empty, empty, 2, basis="spline", nuisance_basis="linear"
    )
    assert added2[truth].all()
    with pytest.raises(ValueError, match="basis"):
        grow_candidates(X, empty, empty, 2, basis="poly")
    with pytest.raises(ValueError, match="nuisance_basis"):
        grow_candidates(X, empty, empty, 2, nuisance_basis="poly")


def test_runners_accept_linear_and_reject_unknown():
    X, truth = _linear_var(T=300)
    df = pd.DataFrame(X, columns=list("abcd"))
    cand = _all_lagged(4, 2)
    common = dict(robust=False, data_transform=None, grow_transform=None, verbose=False)
    res = run_reap(
        df, 2, candidate_graph=cand, basis="linear", grow_nuisance_basis=None, **common
    )
    assert res.cg_tig.astype(bool)[truth].all()
    res2 = run_cdnots_gated(
        df,
        2,
        skeleton=cand,
        refine="shrink",
        shrink_basis="linear",
        shrink_robust=False,
        grow_nuisance_basis="linear",
        data_transform=None,
        grow_transform=None,
        verbose=False,
    )
    np.testing.assert_array_equal(res2.cg_tig, res.cg_tig)
    with pytest.raises(ValueError, match="basis"):
        run_reap(df, 2, candidate_graph=cand, basis="poly", verbose=False)
    with pytest.raises(ValueError, match="shrink_basis"):
        run_cdnots_gated(
            df, 2, skeleton=cand, refine="shrink", shrink_basis="poly", verbose=False
        )
    with pytest.raises(ValueError, match="grow_nuisance_basis"):
        run_reap(df, 2, candidate_graph=cand, grow_nuisance_basis="poly", verbose=False)


def test_linear_on_raw_data_does_not_warn_about_spline_knots():
    X, _ = _linear_var(T=200)
    df = pd.DataFrame(X, columns=list("abcd"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        run_reap(
            df,
            2,
            candidate_graph=_all_lagged(4, 2),
            basis="linear",
            data_transform=None,
            grow_rounds=0,
            verbose=False,
        )


def test_linear_raw_data_keeps_lag0_spline_warning():
    # basis="linear" needs no knot warning, but the lag-0 spline test still does.
    X, _ = _linear_var(T=200)
    df = pd.DataFrame(X, columns=list("abcd"))
    with pytest.warns(UserWarning, match="contemporaneous_test='spline'"):
        run_reap(
            df,
            2,
            candidate_graph=_all_lagged(4, 2),
            basis="linear",
            data_transform=None,
            grow_rounds=0,
            contemporaneous=True,
            verbose=False,
        )


# ---- OLS agreement ----


def _ols_backward(X, cand, L, alpha):
    """Plain OLS backward elimination: intercept, one column per lagged parent,
    partial F-test of each, p = 1 below 10 residual degrees of freedom; ties on the
    largest p-value drop the weakest marginal correlation first."""
    Z = _lagged(X, L)
    n, d = Z.shape[0], X.shape[1]
    graph = np.zeros_like(cand)
    pvalue = np.ones(cand.shape)

    def rss(cols, y):
        A = np.column_stack([np.ones(n)] + cols)
        r = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
        return float(r @ r)

    for e in range(d):
        y = Z[:, e, 0]
        kept = [
            (c, lag) for c in range(d) for lag in range(1, L + 1) if cand[c, e, lag]
        ]
        scores = {}
        while kept:
            cols = {p: Z[:, p[0], p[1]] for p in kept}
            full = rss(list(cols.values()), y)
            df2 = n - 1 - len(kept)
            ps = {}
            for p in kept:
                red = rss([v for q, v in cols.items() if q != p], y)
                stat = (red - full) / (full / df2)
                ps[p] = 1.0 if df2 < 10 else float(f_dist.sf(stat, 1, df2))
            top = max(ps.values())
            tied = [p for p in kept if ps[p] == top]
            weakest = min(tied, key=lambda p: np.corrcoef(cols[p], y)[0, 1] ** 2)
            if ps[weakest] <= alpha:
                scores.update(ps)
                break
            scores[weakest] = ps[weakest]
            kept.remove(weakest)
        for (c, lag), pv in scores.items():
            pvalue[c, e, lag] = pv
        for c, lag in kept:
            graph[c, e, lag] = True
    return graph, pvalue


@pytest.mark.parametrize("T", [150, 400])
def test_linear_prune_matches_ols_backward_elimination(T):
    X, _ = _linear_var(T=T, seed=5)
    L, alpha = 2, 0.01
    cand = _all_lagged(4, L)
    g_ref, p_ref = _ols_backward(X, cand, L, alpha)
    g, p, _ = shrink_parents(X, cand, L, alpha=alpha, robust=False, basis="linear")
    np.testing.assert_array_equal(g, g_ref)
    np.testing.assert_allclose(p, p_ref, rtol=1e-6, atol=1e-12)
    # the same through run_reap, prune only, no transforms, no C
    res = run_reap(
        pd.DataFrame(X),
        L,
        candidate_graph=cand,
        prune_alpha=alpha,
        basis="linear",
        robust=False,
        interactions=False,
        effect_floor=None,
        grow_rounds=0,
        data_transform=None,
        grow_transform=None,
        verbose=False,
    )
    np.testing.assert_array_equal(res.cg_tig.astype(bool), g_ref)
    np.testing.assert_allclose(res.edge_pvalue, p_ref, rtol=1e-6, atol=1e-12)


def test_linear_prune_df_guard_matches_ols():
    # 12 candidates for 21 rows: the first eliminations have fewer than 10
    # residual df, so p = 1 and the marginal tie-break decides, in both.
    X, _ = _linear_var(T=24, seed=6)
    L = 3
    cand = _all_lagged(4, L)
    g_ref, p_ref = _ols_backward(X, cand, L, 0.01)
    g, p, _ = shrink_parents(X, cand, L, alpha=0.01, robust=False, basis="linear")
    np.testing.assert_allclose(p, p_ref, rtol=1e-6, atol=1e-12)
    np.testing.assert_array_equal(g, g_ref)


def test_linear_block_test_null_rejection_rate():
    # Fixed model, true null: the linear partial F-test is exact under Gaussian
    # noise, so the rejection rate at 0.05 stays near 0.05.
    rng = np.random.default_rng(8)
    n, reps = 120, 2000
    rej = 0
    for _ in range(reps):
        W = rng.standard_normal((n, 3))
        x = rng.standard_normal(n)
        y = W @ np.array([0.5, -0.3, 0.2]) + rng.standard_normal(n)
        Q, _ = np.linalg.qr(np.column_stack([np.ones(n), W]))
        rej += block_test(y, x[:, None], Q, robust=False)[0] <= 0.05
    rate = rej / reps
    assert abs(rate - 0.05) < 3 * np.sqrt(0.05 * 0.95 / reps)


# ---- defaults unchanged ----


def _pin_fixture():
    rng = np.random.default_rng(11)
    T, d = 240, 5
    X = rng.standard_normal((T, d))
    X[:, 3] = (rng.random(T) < 0.4).astype(float)  # binary
    X[:, 4] = rng.integers(0, 3, T).astype(float)  # 3 levels
    X[:3, 4] = 7.0  # a rare level, merged on the spline path
    for t in range(1, T):
        X[t, 1] += 0.6 * X[t - 1, 0] + 0.8 * X[t - 1, 3]
        X[t, 2] += 0.5 * np.tanh(X[t - 1, 1]) + 0.3 * X[t - 1, 2] - 0.4 * X[t - 1, 4]
    return X


# Outputs of the spline defaults before basis="linear" existed.
_PIN_SHRINK_G = [(0, 1, 1), (1, 2, 1), (2, 2, 1), (3, 1, 1), (4, 2, 1)]
_PIN_SHRINK_P = [0.0, 0.000341610603, 3.59953e-07, 1.536e-08, 3.56819e-06]
_PIN_REAP_P = [0.0, 0.000164549229, 3.26225e-07, 1.0022e-08, 1.843741e-06]


def test_spline_defaults_unchanged():
    X = _pin_fixture()
    L = 2
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g, p, _ = shrink_parents(X, _all_lagged(5, L), L)
        sk = np.zeros((5, 5, L + 1), bool)
        sk[0, 1, 1] = sk[1, 2, 1] = sk[2, 2, 1] = sk[4, 0, 2] = True
        res = run_reap(
            pd.DataFrame(X, columns=list("abcde")),
            L,
            candidate_graph=sk,
            grow_rounds=2,
            verbose=False,
        )
    assert sorted(map(tuple, np.argwhere(g).tolist())) == _PIN_SHRINK_G
    np.testing.assert_allclose(p[g], _PIN_SHRINK_P, rtol=1e-6, atol=1e-12)
    G = res.cg_tig.astype(bool)
    assert sorted(map(tuple, np.argwhere(G).tolist())) == _PIN_SHRINK_G
    np.testing.assert_allclose(res.edge_pvalue[G], _PIN_REAP_P, rtol=1e-6, atol=1e-12)
