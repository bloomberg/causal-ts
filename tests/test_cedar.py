# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for CEDAR causal discovery algorithm."""

import numpy as np
import pandas as pd
import pytest

from causalts.cedar import Cedar, CedarResult, run_cedar
from causalts.cedar.lag_selection import (
    compute_lag_importance,
    compute_lag_pvalues,
    select_all_significant_lags,
    select_lags,
)
from causalts.ci_tests import ParCorr
from causalts.result import CausalResult

DEVICE = "cpu"


@pytest.fixture
def small_df():
    """Small 3-variable DataFrame: X0 -> X1 -> X2 at lag 1."""
    rng = np.random.default_rng(42)
    T = 80
    x0 = rng.standard_normal(T)
    x1 = np.zeros(T)
    x2 = np.zeros(T)
    for t in range(1, T):
        x1[t] = 0.7 * x0[t - 1] + 0.3 * rng.standard_normal()
        x2[t] = 0.5 * x1[t - 1] + 0.3 * rng.standard_normal()
    return pd.DataFrame({"X0": x0, "X1": x1, "X2": x2})


@pytest.fixture
def ci_test():
    return ParCorr(np.zeros((2, 2)), device=DEVICE)


@pytest.fixture
def ar_df():
    """3-variable AR data: X0->X1->X2 at lag 1, all autocorrelated."""
    rng = np.random.default_rng(42)
    T = 200
    x0 = np.zeros(T)
    x1 = np.zeros(T)
    x2 = np.zeros(T)
    for t in range(1, T):
        x0[t] = 0.6 * x0[t - 1] + 0.5 * rng.standard_normal()
        x1[t] = 0.5 * x0[t - 1] + 0.3 * x1[t - 1] + 0.3 * rng.standard_normal()
        x2[t] = 0.5 * x1[t - 1] + 0.3 * x2[t - 1] + 0.3 * rng.standard_normal()
    return pd.DataFrame({"X0": x0, "X1": x1, "X2": x2})


# --- Lag selection tests ---


def test_compute_lag_importance_shape(small_df):
    data = small_df.values.astype(np.float64)
    result = compute_lag_importance(data, max_lag=2, method="dcor")
    assert result.shape == (3, 3, 3)
    assert result.dtype == np.float64
    assert np.all(result >= -1) and np.all(result <= 1)


def test_compute_lag_importance_lag0_excluded_by_default(small_df):
    data = small_df.values.astype(np.float64)
    result = compute_lag_importance(data, max_lag=2, method="dcor", include_lag0=False)
    # Off-diagonal should be 0 when include_lag0=False; diagonal is always 1
    off_diag = result[:, :, 0].copy()
    np.fill_diagonal(off_diag, 0.0)
    np.testing.assert_array_equal(off_diag, 0.0)
    assert np.all(np.diag(result[:, :, 0]) == 1.0)


def test_compute_lag_importance_pearson(small_df):
    data = small_df.values.astype(np.float64)
    result = compute_lag_importance(data, max_lag=2, method="pearson")
    assert result.shape == (3, 3, 3)
    assert np.all(result >= 0)


def test_compute_lag_pvalues_range(small_df):
    data = small_df.values.astype(np.float64)
    imp = compute_lag_importance(data, max_lag=2, method="dcor")
    pvals = compute_lag_pvalues(data, imp, max_lag=2, n_permutations=50)
    assert pvals.shape == imp.shape
    assert np.all(pvals >= 0) and np.all(pvals <= 1)


def test_select_lags_returns_valid(small_df):
    data = small_df.values.astype(np.float64)
    imp = compute_lag_importance(data, max_lag=2, method="dcor")
    pvals = compute_lag_pvalues(data, imp, max_lag=2, n_permutations=50)
    sel = select_lags(imp, pvals, alpha=0.05)
    assert sel.shape == (3, 3)
    assert np.all(np.isnan(np.diag(sel)))


# --- Core algorithm tests ---


def test_run_cedar_returns_result(ar_df, ci_test):
    result = run_cedar(ar_df, ci_test, max_lag=1, n_permutations=50)
    assert isinstance(result, CedarResult)
    assert isinstance(result, CausalResult)
    assert result.cg_tig.shape == (3, 3, 2)
    assert result.var_names == ["X0", "X1", "X2"]
    assert result.max_lag == 1
    assert result.n_tests > 0


def test_cedar_class_api_matches_functional(small_df, ci_test):
    algo = Cedar(df=small_df, ci_test=ci_test, max_lag=1, n_permutations=50)
    result = algo.run()
    assert isinstance(result, CedarResult)
    assert result.cg_tig.shape[0] == small_df.shape[1]


def test_cedar_no_prune(small_df, ci_test):
    result = run_cedar(small_df, ci_test, max_lag=1, prune=False, n_permutations=50)
    assert result.pruned is False


def test_cedar_with_prune(small_df, ci_test):
    result = run_cedar(small_df, ci_test, max_lag=1, prune=True, n_permutations=50)
    assert result.pruned is True


def test_cedar_lag2(small_df, ci_test):
    result = run_cedar(small_df, ci_test, max_lag=2, n_permutations=50)
    assert result.cg_tig.shape == (3, 3, 3)


def test_cedar_result_repr(small_df, ci_test):
    result = run_cedar(small_df, ci_test, max_lag=1, n_permutations=50)
    r = repr(result)
    assert "CedarResult" in r
    assert "vars=3" in r


def test_cedar_result_has_lag_info(small_df, ci_test):
    result = run_cedar(small_df, ci_test, max_lag=1, n_permutations=50)
    assert result.lag_importance.shape == (3, 3, 2)
    assert result.lag_pvalues.shape == (3, 3, 2)
    assert result.selected_lags.shape == (3, 3)


# --- partial_dcor regression tests ---
# These guard against silent degradation of the partial_dcor implementation.
# History: ae859ff accidentally dropped _residualize_targets and
# _compute_one_pair_partial_dcor from lag_selection.py, causing partial_dcor
# to silently fall back to Pearson. The tests below would have caught that.


def test_max_prune_path_is_deprecated(small_df, ci_test):
    """max_prune_path was stored but never read."""
    import warnings

    with pytest.warns(DeprecationWarning, match="max_prune_path") as rec:
        Cedar(df=small_df, ci_test=ci_test, max_lag=1, max_prune_path=2)
    hits = [w for w in rec if "max_prune_path" in str(w.message)]
    assert len(hits) == 1 and hits[0].filename == __file__  # points at the caller
    with pytest.warns(DeprecationWarning, match="max_prune_path") as rec:
        run_cedar(small_df, ci_test, max_lag=1, n_permutations=20, max_prune_path=2)
    hits = [w for w in rec if "max_prune_path" in str(w.message)]
    assert len(hits) == 1 and hits[0].filename == __file__
    from causalts.algorithms import run_algorithm

    with pytest.warns(DeprecationWarning, match="max_prune_path") as rec:
        run_algorithm(
            "cedar", small_df, ci_test, max_lag=1, n_permutations=20, max_prune_path=4
        )
    hits = [w for w in rec if "max_prune_path" in str(w.message)]
    assert len(hits) == 1 and hits[0].filename == __file__
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "error", message="max_prune_path", category=DeprecationWarning
        )
        Cedar(df=small_df, ci_test=ci_test, max_lag=1)
        run_cedar(small_df, ci_test, max_lag=1, n_permutations=20)


def test_impute_kwargs_docstring_example_runs(small_df, ci_test):
    """the run_cedar docstring example used n_iter, which var_em rejects."""
    import ast
    import re

    example = re.search(r"``(\{\"p\".*?\})``", " ".join(run_cedar.__doc__.split()))
    kwargs = ast.literal_eval(example.group(1))
    df = small_df.copy()
    df.iloc[5:8, 1] = np.nan
    result = run_cedar(
        df,
        ci_test,
        max_lag=1,
        n_permutations=20,
        impute="var_em",
        impute_kwargs=kwargs,
    )
    assert result.cg_tig.shape == (3, 3, 2)


def test_partial_dcor_unknown_method_raises():
    """_compute_one_pair must reject unknown method names, not silently fall back."""
    data = np.random.default_rng(0).standard_normal((50, 2))
    with pytest.raises(ValueError, match="Unknown lag importance method"):
        compute_lag_importance(data, max_lag=2, method="typo_method")


def test_partial_dcor_scores_differ_from_dcor(ar_df):
    """partial_dcor must produce different scores from plain dcor on AR data.

    If they're identical, partial_dcor is silently running dcor (or Pearson),
    meaning the residualization step is not executing.
    """
    data = ar_df.values.astype(np.float64)
    imp_dcor = compute_lag_importance(data, max_lag=2, method="dcor")
    imp_pdcor = compute_lag_importance(data, max_lag=2, method="partial_dcor")
    # Scores should differ because partial_dcor residualises the target first
    assert not np.allclose(imp_dcor, imp_pdcor, atol=1e-6), (
        "partial_dcor scores are identical to dcor — " "residualization is not running"
    )


def _shared_shock_trend(seed, T=400):
    """X(t-1) -> Y plus a shared contemporaneous shock and a linear trend."""
    rng = np.random.default_rng(seed)
    shock = rng.standard_normal(T)
    x = np.zeros(T)
    y = np.zeros(T)
    for t in range(1, T):
        x[t] = 0.5 * x[t - 1] + shock[t] + rng.standard_normal()
        y[t] = 0.8 * x[t - 1] + shock[t] + rng.standard_normal()
    trend = np.linspace(0, 3, T)
    return pd.DataFrame({"X": x + trend, "Y": y + trend})


@pytest.mark.parametrize(
    "multi_lag, sweep_all_lags", [(False, False), (True, False), (True, True)]
)
def test_include_c_keeps_lagged_edge_whose_strongest_lag_is_0(
    multi_lag, sweep_all_lags
):
    """include_C blanked an X-X pair whose top lag was 0 instead of
    falling back to its significant lag 1, dropping the true edge."""
    df = _shared_shock_trend(0)
    ci = ParCorr(np.zeros((2, 2)), device=DEVICE)
    for include_C in (False, True):
        res = run_cedar(
            df,
            ci,
            max_lag=2,
            include_C=include_C,
            multi_lag=multi_lag,
            sweep_all_lags=sweep_all_lags,
            n_permutations=50,
        )
        assert res.cg_tig[0, 1, 1], include_C
        assert not res.cg_tig[:2, :2, 0].any()  # still no X-X lag-0 edge


def test_mci_pruning_never_conditions_on_the_target_itself():
    """pruning X -> Y at lag 0 conditioned on Y(t) via Y -> X and
    removed the true contemporaneous adjacency."""
    rng = np.random.default_rng(0)
    T = 500
    x = rng.standard_normal(T)
    y = 0.8 * x + rng.standard_normal(T)
    z = rng.standard_normal(T)
    z[1:] += 0.6 * y[:-1]
    df = pd.DataFrame({"X": x, "Y": y, "Z": z})
    ci = ParCorr(np.zeros((2, 2)), device=DEVICE)
    kw = dict(max_lag=1, include_lag0=True, include_C=False, n_permutations=50)
    unpruned = run_cedar(df, ci, prune=False, **kw).cg_tig
    assert unpruned[0, 1, 0] and unpruned[1, 0, 0]  # the setting of the issue
    res = run_cedar(df, ci, prune=True, **kw)
    pruned = res.cg_tig
    assert pruned[0, 1, 0] or pruned[1, 0, 0]
    assert pruned[1, 2, 1]
    # Kept lag-0 pairs carry one statistic per direction; plotting needs
    # lag-0 symmetry and must not raise.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    res.plot()
    plt.close("all")


@pytest.mark.parametrize("multi_lag", [False, True])
def test_include_c_lag_selection_uses_the_same_fdr_family(monkeypatch, multi_lag):
    """C cells and the forced X-X lag 0 must not enlarge the BH family.

    Only X0(t-1) -> X1 has a small lag p-value (0.01). Over the four lagged X-X
    hypotheses BH accepts it (0.01 * 4 < 0.05); padding the family with the
    C cells and X-X lag 0 at p = 1 (18 cells) rejected it, so a lag found
    without C was lost with C.
    """
    import causalts.cedar.discovery as cd

    def fake_pvalues(data, lag_importance, max_lag, **kw):
        p = np.ones_like(lag_importance)
        p[0, 1, 1] = 0.01
        return p

    monkeypatch.setattr(cd, "compute_lag_pvalues", fake_pvalues)
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.standard_normal((200, 2)), columns=["X0", "X1"])
    ci = ParCorr(np.zeros((2, 2)), device=DEVICE)
    for include_C in (False, True):
        res = run_cedar(
            df,
            ci,
            max_lag=2,
            include_C=include_C,
            multi_lag=multi_lag,
            prune=False,
            n_permutations=50,
        )
        assert res.selected_lags[0, 1] == 1, include_C
        assert np.isnan(res.selected_lags[1, 0]), include_C


def test_select_lags_exclude_mask_leaves_cells_out_of_the_family():
    imp = np.ones((2, 2, 3))
    p = np.ones((2, 2, 3))
    p[0, 1, 1] = 0.01
    p[:, :, 0] = 0.001  # lag 0: strongest, but not a hypothesis here
    excl = np.zeros(p.shape, dtype=bool)
    excl[:, :, 0] = True
    without = select_lags(imp, p, alpha=0.05, include_lag0=False)
    with_excl = select_lags(imp, p, alpha=0.05, include_lag0=True, exclude_mask=excl)
    np.testing.assert_array_equal(without, with_excl)
    assert with_excl[0, 1] == 1
    np.testing.assert_array_equal(
        select_all_significant_lags(imp, p, include_lag0=False),
        select_all_significant_lags(imp, p, include_lag0=True, exclude_mask=excl),
    )


def test_partial_dcor_regression_f1(ci_test):
    """Frozen regression: partial_dcor default must reproduce known F1.

    This is the canary. If partial_dcor is silently replaced by another
    method, F1 on this fixed benchmark will drop noticeably (from ~0.95 to
    ~0.90 on d=5, or from ~0.82 to ~0.76 on d=10 as observed historically).
    """
    from causalts.synthetic_data.synthetic_datasets import SCPGraphGenerator
    from causalts.utils.helpers import precision_recall_3d

    def _eval(est, gt):
        gt = gt.copy()
        for lag in range(gt.shape[2]):
            np.fill_diagonal(gt[:, :, lag], 0)
        d = gt.shape[0]
        est = est[:d, :d, : gt.shape[2]]
        for lag in range(est.shape[2]):
            np.fill_diagonal(est[:, :, lag], 0)
        prec, rec = precision_recall_3d(gt, est)
        return 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

    f1_values = []
    for seed in [42, 56, 45, 123]:
        gen = SCPGraphGenerator(
            n_vars=10,
            max_lag=2,
            density="sparse",
            dependency_funcs=("lin", "lin", "nl1", "nl2"),
        )
        res = gen.sample(seed=seed, T=300, max_tries=10000)
        df, gt = res["df"], res["ground_truth"]
        ci = ParCorr(df.values, device="cpu")
        r = run_cedar(df, ci, alpha_cond1=0.01, alpha_cond2=0.01, max_lag=2)
        f1_values.append(_eval(r.cg_tig, gt))

    mean_f1 = np.mean(f1_values)
    # Known good value with partial_dcor: ~0.824 (notebook benchmark, d=10)
    # Threshold set conservatively at 0.75 to allow seed variance while
    # still catching a silent regression to Pearson (which yields ~0.63).
    assert mean_f1 >= 0.75, (
        f"partial_dcor F1={mean_f1:.3f} is below threshold 0.75 — "
        "likely a silent regression in lag_selection.py"
    )


def test_autoreg_self_loops_have_no_pvalue(ar_df, ci_test):
    """self-loops added without a test reported p = 1.0 ("no evidence")."""
    from causalts.inspection import edges_from_graph

    result = run_cedar(ar_df, ci_test, max_lag=1, n_permutations=50)
    g, pv = result.cg_tig, result.pvalue_matrix
    loops = [(i, j, k) for i, j, k in zip(*np.nonzero(g)) if i == j]
    assert loops
    for i, j, k in loops:
        assert np.isnan(pv[i, j, k])
    # Edges found by the Cond1 test keep their p-value.
    cross = g.astype(bool) & ~np.eye(3, dtype=bool)[:, :, None]
    assert cross.any() and np.isfinite(pv[cross]).all()
    for e in edges_from_graph(g, result.var_names, pv):
        if e["source"] == e["target"]:
            assert e["pvalue"] is None
        else:
            assert e["pvalue"] is not None and e["pvalue"] < 0.05


@pytest.mark.parametrize(
    ("kw", "name"),
    [
        ({"lag_pvalue_method": "circular-shift"}, "lag_pvalue_method"),
        ({"normalize": "z-score"}, "normalize"),
        ({"multi_lag_keep": "middle"}, "multi_lag_keep"),
        ({"direction_method": "crosslag"}, "direction_method"),
        ({"target_var": "w"}, "target_var"),
    ],
)
def test_run_cedar_rejects_unknown_option(small_df, ci_test, kw, name):
    with pytest.raises(ValueError, match=name):
        run_cedar(small_df, ci_test, max_lag=2, **kw)


@pytest.mark.parametrize(
    "kw",
    [
        {"lag_pvalue_method": "t_test"},
        {"lag_pvalue_method": "circular_shift", "n_permutations": 20},
        {"lag_pvalue_method": "permutation", "n_permutations": 20},
        {"normalize": "minmax"},
        {"normalize": "zscore"},
        {"normalize": None},
        {"normalize": False},
        {"multi_lag_keep": "first"},
        {"multi_lag_keep": "all"},
        {"direction_method": "dcor", "filter_children": True},
        {"direction_method": "cross_lag", "filter_children": True},
        {"target_var": "X1"},
    ],
)
def test_run_cedar_accepts_documented_options(small_df, ci_test, kw):
    assert isinstance(run_cedar(small_df, ci_test, max_lag=2, **kw), CedarResult)


def test_compute_lag_pvalues_rejects_unknown_method(small_df):
    data = small_df.values
    importance = compute_lag_importance(data, max_lag=2)
    with pytest.raises(ValueError, match="circular-shift"):
        compute_lag_pvalues(data, importance, max_lag=2, method="circular-shift")


def _trend_df(seed=0, T=300):
    """X0 and X2 trend (driven by C), X0 -> X1 at lag 1, all AR(1)."""
    rng = np.random.default_rng(seed)
    t = np.arange(T) / T
    x = np.zeros((T, 3))
    for i in range(1, T):
        x[i, 0] = 0.5 * x[i - 1, 0] + 0.3 * rng.standard_normal()
        x[i, 1] = 0.4 * x[i - 1, 1] + 0.6 * x[i - 1, 0] + 0.3 * rng.standard_normal()
        x[i, 2] = 0.5 * x[i - 1, 2] + 0.3 * rng.standard_normal()
    x[:, 0] += 3 * t
    x[:, 2] += 3 * t
    return pd.DataFrame(x, columns=["X0", "X1", "X2"])


def test_filter_children_keeps_c_to_x(ci_test):
    """filter_children flagged the C node as a "child" of the trending
    variables it drives (X -> C scores high, C -> X near 0 under partial_dcor),
    so filter_children=True with include_C=True dropped C -> X0."""
    df = _trend_df()
    kw = dict(max_lag=3, include_C=True, lag_method="partial_dcor")
    without = run_cedar(df, ci_test, filter_children=False, **kw).cg_tig
    with_filter = run_cedar(df, ci_test, filter_children=True, **kw).cg_tig
    assert without[3, 0, 0] and without[3, 2, 0]
    assert with_filter[3, 0, 0] and with_filter[3, 2, 0]


def test_children_mask_never_flags_c():
    """C columns are exogenous, so the children mask has no C rows."""
    from causalts.cedar.discovery import _compute_children_mask

    imp = np.zeros((3, 3, 2))
    imp[0, 2, 1] = 0.8  # X0 -> C strong
    imp[2, 0, 1] = 0.03  # C -> X0 weak
    imp[0, 1, 1] = 0.8  # X0 -> X1 strong
    imp[1, 0, 1] = 0.03  # X1 -> X0 weak
    plain = _compute_children_mask(imp, 2.0, False)
    assert plain[2, 0] and plain[1, 0]  # without c_start, C looks like a child
    mask = _compute_children_mask(imp, 2.0, False, c_start=2)
    assert not mask[2:].any()
    assert mask[1, 0]  # X-X children are still flagged


def _ar1_pair_df(seed, T=300):
    """Two independent AR(1) series (coefficient 0.5)."""
    rng = np.random.default_rng(seed)
    x = np.zeros((T, 2))
    for i in range(1, T):
        x[i] = 0.5 * x[i - 1] + rng.standard_normal(2)
    return pd.DataFrame(x, columns=["A", "B"])


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_ar_order_minmax(ci_test, seed):
    """under min-max scaling (mean ~0.5) the AR(k) fits had no intercept,
    so true AR(1) series came out AR(0), AR(2) or AR(3) (all five seeds were
    wrong before; seed 3 gave AR(0) and AR(3))."""
    res = run_cedar(
        _ar1_pair_df(seed), ci_test, max_lag=3, assume_ar1=False, normalize="minmax"
    )
    assert res.ar_order == {0: 1, 1: 1}


def test_ar_order_shift_invariant(ci_test):
    """the AR order of a series does not depend on its level (every
    AR(k) fit has an intercept)."""
    df = _ar1_pair_df(3)
    cedar = Cedar(df, ci_test, max_lag=3, assume_ar1=False)
    x = df.to_numpy(dtype=float)
    st, end = 4, len(x) - 4
    for col in range(2):
        order = cedar._estimate_ar_order(x, col, st, end)
        assert order == 1
        for shift in (5.0, -5.0, 1e3):
            assert cedar._estimate_ar_order(x + shift, col, st, end) == order


def test_ar_order_bic_searches_all_orders(ci_test):
    """BIC is minimised over every order; stopping at the first increase
    read x(t) = 0.6 x(t-2) + e (no lag-1 term) as AR(0)."""
    rng = np.random.default_rng(0)
    T = 400
    x = np.zeros(T)
    for i in range(2, T):
        x[i] = 0.6 * x[i - 2] + rng.standard_normal()
    df = pd.DataFrame({"S": x, "N": rng.standard_normal(T)})
    res = run_cedar(df, ci_test, max_lag=3, assume_ar1=False)
    assert res.ar_order == {0: 2, 1: 0}


@pytest.mark.parametrize("test", ["t_test", "circular_shift", "permutation"])
@pytest.mark.parametrize("lag_method", ["dcor", "partial_dcor", "pearson"])
def test_lag_pvalues_null_calibration(lag_method, test):
    """on independent white noise the lag p-values reject at about the
    nominal 5%, from above and below. (Before the fix the t-test passed 92% of
    independent pearson cells.) 10 seeds x 12 pairs x 3 lags = 360 cells;
    the band is the central 99.9% of Binomial(360, 0.05), approximate because
    cells within a seed share the series (and the shuffles). With 99
    permutations, p <= 0.05 has size exactly 5% under exchangeability."""
    from scipy.stats import binom

    off = ~np.eye(4, dtype=bool)
    n_cells = 10 * 12 * 3
    rejections = 0
    for seed in range(10):
        x = np.random.default_rng(seed).standard_normal((300, 4))
        imp = compute_lag_importance(x, 3, method=lag_method)
        p = compute_lag_pvalues(
            x, imp, 3, method=test, n_permutations=99, lag_method=lag_method
        )
        rejections += int((p[:, :, 1:][off] <= 0.05).sum())
    lo = binom.ppf(0.0005, n_cells, 0.05)
    hi = binom.isf(0.0005, n_cells, 0.05)
    assert lo <= rejections <= hi, (rejections, lo, hi)


@pytest.mark.parametrize("lag_method", ["pearson", "partial_dcor"])
def test_cedar_lag_pvalues_test_lag_method(ci_test, lag_method):
    """Cedar tests its lag scores with their own null (it passes
    lag_method to compute_lag_pvalues)."""
    from causalts.cedar.discovery import _normalize

    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.standard_normal((300, 4)), columns=list("ABCD"))
    res = run_cedar(df, ci_test, max_lag=3, lag_method=lag_method)
    data = _normalize(df.to_numpy(dtype=float), "minmax")
    np.testing.assert_array_equal(
        res.lag_pvalues,
        compute_lag_pvalues(data, res.lag_importance, 3, lag_method=lag_method),
    )


@pytest.mark.parametrize("test", ["circular_shift", "permutation"])
def test_lag_permutation_tests_lag_method_score(test):
    """the permutation paths always ranked raw dcor. y(t) = x(t-1)^2 is
    strongly dependent but uncorrelated, so its Pearson score must not test
    significant, while its dcor score must."""
    rng = np.random.default_rng(0)
    T = 300
    x = rng.standard_normal(T)
    y = np.zeros(T)
    y[1:] = x[:-1] ** 2 + 0.1 * rng.standard_normal(T - 1)
    data = np.column_stack([x, y])
    kw = dict(method=test, n_permutations=99)
    p = {}
    for lm in ("pearson", "dcor"):
        imp = compute_lag_importance(data, 1, method=lm)
        imp[0, 1, 1] = max(imp[0, 1, 1], 1e-6)  # keep the cell tested
        p[lm] = compute_lag_pvalues(data, imp, 1, lag_method=lm, **kw)[0, 1, 1]
    assert p["pearson"] > 0.05
    assert p["dcor"] == pytest.approx(0.01)


@pytest.mark.parametrize("lag_method", ["dcor_biased", "lasso"])
def test_lag_t_test_rejects_scores_without_null(small_df, ci_test, lag_method):
    """t_test has no null for the biased dcor or a Lasso
    coefficient, so it raises (as for a callable) instead of testing a
    different statistic; Cedar refuses the combination at construction."""
    data = small_df.values
    imp = compute_lag_importance(data, 2, method=lag_method)
    with pytest.raises(ValueError, match="no null distribution"):
        compute_lag_pvalues(data, imp, 2, lag_method=lag_method)
    with pytest.raises(ValueError, match="no null distribution"):
        Cedar(small_df, ci_test, max_lag=2, lag_method=lag_method)
    p = compute_lag_pvalues(
        data, imp, 2, method="circular_shift", n_permutations=9, lag_method=lag_method
    )
    assert ((p > 0) & (p <= 1)).all()


def test_lag_t_test_rejects_callable(small_df):
    """a callable score has no known null; t_test refuses it."""
    data = small_df.values

    def metric(a, b):
        return abs(np.corrcoef(a, b)[0, 1])

    imp = compute_lag_importance(data, 2, method=metric)
    with pytest.raises(ValueError, match="circular_shift"):
        compute_lag_pvalues(data, imp, 2, lag_method=metric)
    p = compute_lag_pvalues(
        data, imp, 2, method="circular_shift", n_permutations=19, lag_method=metric
    )
    assert ((p > 0) & (p <= 1)).all()


@pytest.mark.parametrize("test", ["circular_shift", "permutation"])
def test_lag_permutation_n_jobs_same_pvalues(small_df, test):
    """the permutation pair loop honours n_jobs; same p-values."""
    data = small_df.values
    imp = compute_lag_importance(data, 2, method="dcor")
    kw = dict(method=test, n_permutations=19, lag_method="dcor")
    serial = compute_lag_pvalues(data, imp, 2, n_jobs=1, **kw)
    np.testing.assert_array_equal(
        compute_lag_pvalues(data, imp, 2, n_jobs=2, **kw), serial
    )


def test_lasso_permutation_reruns_lasso_cv_per_shuffle(small_df, monkeypatch):
    """the lasso resampling null reruns the full LassoCV on
    every shuffled target (a penalty frozen from the observed data is a
    different statistic), one fit per shuffle for all lags of a pair."""
    import causalts.cedar.lag_selection as ls

    data = small_df.values
    imp = compute_lag_importance(data, 2, method="lasso")
    calls = []
    real = ls._lasso_pair

    def counting(sources, target, n_lags, *rest):
        calls.append(n_lags)
        return real(sources, target, n_lags, *rest)

    monkeypatch.setattr(ls, "_lasso_pair", counting)
    p = compute_lag_pvalues(
        data, imp, 2, method="circular_shift", n_permutations=9, lag_method="lasso"
    )
    tested = sum(
        (imp[c, e, 1:] > 0).any() for c in range(3) for e in range(3) if c != e
    )
    assert tested > 0
    assert calls == [2] * (9 * tested)  # one all-lags LassoCV per shuffle
    assert p[0, 1, 1] == pytest.approx(0.1)  # X0(t-1) -> X1 beats every shuffle


def test_lag_pvalues_without_lag_method_keep_legacy():
    """without lag_method, compute_lag_pvalues keeps its
    legacy behaviour and warns: the permutation tests rank the biased dcor
    of the raw columns (lag_importance only selects the lags to test)."""
    from causalts.utils import _dcor as dcor

    rng = np.random.default_rng(0)
    T = 300
    x = rng.standard_normal(T)
    y = np.zeros(T)
    y[1:] = x[:-1] ** 2 + 0.1 * rng.standard_normal(T - 1)
    data = np.column_stack([x, y])
    imp = compute_lag_importance(data, 1, method="pearson")
    imp[0, 1, 1] = max(imp[0, 1, 1], 1e-6)  # keep the cell tested
    with pytest.warns(DeprecationWarning, match="lag_method"):
        p = compute_lag_pvalues(data, imp, 1, method="permutation", n_permutations=49)

    # The legacy random permutation test, written out.
    src, tgt = x[:-1], y[1:]
    perm_rng = np.random.default_rng(42)
    perms = [perm_rng.permutation(T - 1) for _ in range(49)]
    observed = dcor.distance_correlation(src, tgt)
    count = sum(dcor.distance_correlation(src, tgt[idx]) >= observed for idx in perms)
    assert p[0, 1, 1] == (count + 1) / 50
    assert p[0, 1, 1] == pytest.approx(0.02)  # dcor sees y = x(t-1)^2
    for method in ("circular_shift", "t_test"):
        with pytest.warns(DeprecationWarning, match="lag_method"):
            compute_lag_pvalues(data, imp, 1, method=method, n_permutations=9)


@pytest.mark.parametrize("seed", [0, 12])
def test_permutation_pvalues_ignore_binary_coding(seed):
    """A binary panel coded {0, 1} or {0.1, 0.2} has the same dcor scores in
    exact arithmetic, so the circular-shift p-values must match; rounding once
    broke the ties between shifted and observed scores differently (p moved
    by up to 0.11)."""
    rng = np.random.default_rng(seed)
    b = (rng.random((120, 2)) < 0.5).astype(float)
    out = []
    for coded in (b, 0.1 + 0.1 * b):
        imp = compute_lag_importance(coded, 2, method="dcor")
        out.append(
            compute_lag_pvalues(
                coded,
                imp,
                2,
                method="circular_shift",
                n_permutations=199,
                lag_method="dcor",
                seed=seed,
            )
        )
    np.testing.assert_array_equal(out[0], out[1])


@pytest.mark.parametrize("method", ["permutation", "circular_shift", "t_test"])
@pytest.mark.parametrize("legacy", [False, True])
def test_unresolved_dcor_abstains(monkeypatch, method, legacy):
    """An unresolved (nan) distance correlation, which finite data can give,
    must never read as evidence: the lag gets importance 0 and p = 1 on every
    p-value path. The legacy permutation tests once gave it the smallest p."""
    from causalts.cedar import lag_selection as ls

    monkeypatch.setattr(ls.dcor, "u_distance_correlation_sqr", lambda x, y: np.nan)
    monkeypatch.setattr(ls.dcor, "distance_correlation", lambda x, y: np.nan)
    rng = np.random.default_rng(0)
    x = rng.standard_normal(200)
    data = np.column_stack([x, np.r_[0.0, x[:-1]] + 0.1 * rng.standard_normal(200)])
    imp = compute_lag_importance(data, 2, method="dcor")
    assert np.all(imp[:, :, 1:] == 0)  # lag 0 diagonal is a fixed 1
    if legacy:  # lag_method=None keeps the earlier tests; force a tested cell
        if method == "t_test":
            pytest.skip("t_test has no legacy variant to reach here")
        imp[0, 1, 1] = np.nan
        with pytest.warns(DeprecationWarning, match="lag_method"):
            p = compute_lag_pvalues(data, imp, 2, method=method, n_permutations=19)
    else:
        p = compute_lag_pvalues(
            data, imp, 2, method=method, n_permutations=19, lag_method="dcor"
        )
    assert np.all(p == 1.0)
    # the legacy observed score itself resolved but the biased one unresolved
    if legacy:
        imp[0, 1, 1] = 0.3
        with pytest.warns(DeprecationWarning, match="lag_method"):
            p = compute_lag_pvalues(data, imp, 2, method=method, n_permutations=19)
        assert p[0, 1, 1] == 1.0


@pytest.mark.parametrize("lag_method", ["dcor", "partial_dcor"])
def test_unresolved_null_draws_count_against_the_observed(monkeypatch, lag_method):
    """A finite observed score whose permutation draws are all unresolved
    (nan) gets p = 1: a failed null evaluation is not evidence against the
    null. It once gave the smallest p, 0.01."""
    from causalts.cedar import lag_selection as ls

    rng = np.random.default_rng(1)
    x = rng.standard_normal(200)
    data = np.column_stack([x, np.r_[0.0, x[:-1]] + 0.5 * rng.standard_normal(200)])
    imp = compute_lag_importance(data, 2, method=lag_method)
    assert imp[0, 1, 1] > 0.1
    monkeypatch.setattr(ls.dcor, "u_distance_correlation_sqr", lambda a, b: np.nan)
    p = compute_lag_pvalues(
        data, imp, 2, method="circular_shift", n_permutations=99, lag_method=lag_method
    )
    assert p[0, 1, 1] == 1.0


@pytest.mark.parametrize("lag_method", ["dcor", "lasso"])
def test_null_draws_with_too_few_rows_abstain(lag_method):
    """Every circular shift of this pair leaves at most 9 complete rows, so no
    permutation draw can be scored: each must count as unresolved, giving
    p = 1. Skipped draws once scored 0 and gave the smallest p, 0.01."""
    data = np.full((21, 2), np.nan)
    data[:10, 0] = np.arange(10.0)
    data[1:11, 1] = np.arange(10.0)
    imp = compute_lag_importance(data, max_lag=1, method=lag_method)
    assert imp[0, 1, 1] > 0  # the observed score itself is computed
    p = compute_lag_pvalues(
        data,
        imp,
        max_lag=1,
        method="circular_shift",
        n_permutations=99,
        lag_method=lag_method,
    )
    assert p[0, 1, 1] == 1.0


def test_tie_floor_scale_free_for_callable_scores():
    """A callable (or lasso) score can live on any scale: scaling it by 1e-15
    must not change its permutation p-values (an absolute tie margin once made
    every shuffle count, p = 1)."""
    rng = np.random.default_rng(3)
    x = rng.standard_normal(300)
    data = np.column_stack([x, np.r_[0.0, x[:-1]] + rng.standard_normal(300)])
    out = []
    for scale in (1.0, 1e-15):

        def metric(a, b, scale=scale):
            return scale * abs(np.corrcoef(a, b)[0, 1])

        imp = compute_lag_importance(data, 2, method=metric)
        out.append(
            compute_lag_pvalues(
                data,
                imp,
                2,
                method="circular_shift",
                n_permutations=99,
                lag_method=metric,
            )
        )
    np.testing.assert_array_equal(out[0], out[1])
    assert out[0][0, 1, 1] < 0.05


def test_cedar_rejects_callable_t_test_at_construction(small_df, ci_test):
    """a callable lag_method with t_test fails in __init__, before
    any lag scoring; an unknown lag_method name is rejected too."""

    def metric(a, b):
        return abs(np.corrcoef(a, b)[0, 1])

    with pytest.raises(ValueError, match="circular_shift"):
        Cedar(small_df, ci_test, max_lag=2, lag_method=metric)
    with pytest.raises(ValueError, match="lag_method must be one of"):
        Cedar(small_df, ci_test, max_lag=2, lag_method="pearsn")
    res = run_cedar(
        small_df,
        ci_test,
        max_lag=2,
        lag_method=metric,
        lag_pvalue_method="circular_shift",
        n_permutations=19,
    )
    assert isinstance(res, CedarResult)


def test_lag_t_test_uses_observed_row_count():
    """with missing values (in the source and the target) each
    score is computed on the rows where its source lag and target are both
    observed; its t-test uses that count, not T - max_lag (which made the
    p-values too small)."""
    from scipy.stats import pearsonr

    from causalts.cedar.lag_selection import (
        _dcor_t_pvalue,
        _residualize_targets,
    )

    rng = np.random.default_rng(0)
    T = 200
    x = rng.standard_normal(T)
    y = np.zeros(T)
    y[1:] = 0.2 * x[:-1] + rng.standard_normal(T - 1)
    y[rng.random(T) < 0.3] = np.nan
    x[rng.random(T) < 0.2] = np.nan
    data = np.column_stack([x, y])

    imp = compute_lag_importance(data, 1, method="pearson")
    p = compute_lag_pvalues(data, imp, 1, lag_method="pearson")[0, 1, 1]
    ok = ~np.isnan(x[:-1]) & ~np.isnan(y[1:])
    assert ok.sum() < T - 1 - 40  # gaps in both columns
    assert p == pytest.approx(pearsonr(x[:-1][ok], y[1:][ok]).pvalue, rel=1e-8)

    imp = compute_lag_importance(data, 1, method="partial_dcor")
    p = compute_lag_pvalues(data, imp, 1, lag_method="partial_dcor")[0, 1, 1]
    resid = _residualize_targets(data, 1)[1:, 1]
    n = int((~np.isnan(x[:-1]) & ~np.isnan(resid)).sum())
    assert p == pytest.approx(_dcor_t_pvalue(imp[0, 1, 1], n), rel=1e-12)


def test_lag_method_lists(small_df, ci_test, monkeypatch):
    """valid lag_method names and the t_test-capable ones are
    separate lists. A named method without an asymptotic null is accepted by
    Cedar but refused under t_test (not sent to the dcor formula)."""
    import causalts.cedar.discovery as cd
    from causalts.cedar.lag_selection import LAG_METHODS, T_TEST_LAG_METHODS
    from causalts.cli import LAG_SEL_CHOICES

    assert set(T_TEST_LAG_METHODS) <= set(LAG_METHODS)
    assert set(LAG_SEL_CHOICES) == set(LAG_METHODS)
    monkeypatch.setattr(cd, "LAG_METHODS", LAG_METHODS + ("no_null",))
    with pytest.raises(ValueError, match="no null distribution"):
        Cedar(small_df, ci_test, max_lag=2, lag_method="no_null")
    Cedar(
        small_df,
        ci_test,
        max_lag=2,
        lag_method="no_null",
        lag_pvalue_method="circular_shift",
    )


def test_lag_permutation_scores_only_tested_lags(small_df, monkeypatch):
    """per-lag scores are recomputed only for the lags with a
    positive importance (the rest keep p = 1 without being scored)."""
    import causalts.cedar.lag_selection as ls

    data = small_df.values
    imp = np.zeros((3, 3, 3))
    imp[0, 1, 2] = 0.5  # one tested lag in one pair
    sizes = []
    real = ls._compute_one_pair

    def counting(sources, target, n_lags, method, *rest):
        sizes.append(n_lags)
        return real(sources, target, n_lags, method, *rest)

    monkeypatch.setattr(ls, "_compute_one_pair", counting)
    p = compute_lag_pvalues(
        data, imp, 2, method="circular_shift", n_permutations=9, lag_method="dcor"
    )
    assert sizes == [1] * 9
    assert (np.delete(p.ravel(), np.ravel_multi_index((0, 1, 2), p.shape)) == 1).all()


def test_resampling_skips_c_cells(ci_test, monkeypatch):
    """with include_C the resampling lag tests skip the cells
    outside the lag-selection family (C rows/columns, forced X-X lag 0), which
    no decision reads; they rerun the lag score per shuffle, so this is not
    free. Those cells are reported as NaN, and C stays a lag-0 cause only.

    Whether C -> X0 is kept is not asserted: with a linear C basis, Cond2 for a
    C cause conditions C(t) on another C value, an exact affine function of
    it, so that test's p-value is rounding noise."""
    import causalts.cedar.discovery as cd

    seen = {}
    real = cd.compute_lag_pvalues

    def spy(data, lag_importance, max_lag, **kw):
        seen["imp"] = lag_importance.copy()
        return real(data, lag_importance, max_lag, **kw)

    monkeypatch.setattr(cd, "compute_lag_pvalues", spy)
    res = run_cedar(
        _trend_df(),
        ci_test,
        max_lag=3,
        include_C=True,
        filter_children=True,
        lag_pvalue_method="circular_shift",
        n_permutations=19,
    )
    imp, p = seen["imp"], res.lag_pvalues
    assert not imp[3].any() and not imp[:, 3].any() and not imp[:3, :3, 0].any()
    assert np.isnan(p[3]).all() and np.isnan(p[:, 3]).all()
    assert np.isnan(p[:3, :3, 0]).all()
    assert np.isfinite(p[:3, :3, 1:]).all()
    assert not res.cg_tig[:, 3].any() and not res.cg_tig[3, :, 1:].any()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
