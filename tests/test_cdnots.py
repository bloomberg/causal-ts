# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for CDNOTS causal discovery algorithm."""

import numpy as np
import pandas as pd
import pytest

from causalts.cdnots.phase3_utils import (
    build_pvalue_matrix,
    run_cdnots,
    run_cdnots_plus,
)
from causalts.cdnots.result import CdnotsResult
from causalts.ci_tests import ParCorrGPU

DEVICE = "cpu"


def test_cdnots_basic_no_C(small_df):
    ci = ParCorrGPU(np.zeros((2, 2)), device=DEVICE)
    res = run_cdnots(
        df=small_df,
        indep_test=ci,
        num_lags=1,
        include_C=False,
        alpha=0.05,
        show_progress=False,
        verbose=False,
    )
    assert isinstance(res, CdnotsResult)
    K = small_df.shape[1]
    assert res.cg_tig.shape == (K, K, 2)
    assert not np.isnan(res.cg_tig).any()
    assert not np.isinf(res.cg_tig).any()
    assert set(np.unique(res.cg_tig)).issubset({0, 1})


def test_cdnots_with_C(small_df):
    ci = ParCorrGPU(np.zeros((2, 2)), device=DEVICE)
    res = run_cdnots(
        df=small_df,
        indep_test=ci,
        num_lags=1,
        include_C=True,
        alpha=0.05,
        show_progress=False,
        verbose=False,
    )
    K = small_df.shape[1] + 1  # +1 for C
    assert res.cg_tig.shape == (K, K, 2)
    assert not np.isnan(res.cg_tig).any()


def test_cdnots_returns_pvals(small_df):
    ci = ParCorrGPU(np.zeros((2, 2)), device=DEVICE)
    res = run_cdnots(
        df=small_df,
        indep_test=ci,
        num_lags=1,
        include_C=False,
        alpha=0.05,
        show_progress=False,
        verbose=False,
    )
    assert res.pvals is not None


def test_cdnots_lag_2(small_df):
    ci = ParCorrGPU(np.zeros((2, 2)), device=DEVICE)
    res = run_cdnots(
        df=small_df,
        indep_test=ci,
        num_lags=2,
        include_C=False,
        alpha=0.05,
        show_progress=False,
        verbose=False,
    )
    K = small_df.shape[1]
    assert res.cg_tig.shape == (K, K, 3)


def test_cdnots_stable_mode(small_df):
    ci = ParCorrGPU(np.zeros((2, 2)), device=DEVICE)
    res = run_cdnots(
        df=small_df,
        indep_test=ci,
        num_lags=1,
        include_C=False,
        alpha=0.05,
        stable=True,
        show_progress=False,
        verbose=False,
    )
    assert res.cg_tig is not None
    assert not np.isnan(res.cg_tig).any()


def test_build_pvalue_matrix_cause_effect_order():
    """pvals tuples are (effect_node, cause_node, cond_set, p); a candidate parent
    at lag tau (node = var + tau*num_vars) must land at M[cause_var, effect_var,
    tau], not be silently dropped by the e_lag!=0 filter.

    Regression test for a bug where skeleton_discovery_pervar/mci_skeleton
    appended (cause, effect, ...) -- the opposite order -- which caused the
    e_lag check to filter on the CAUSE's lag instead of the effect's, discarding
    every lagged (tau>=1) test and corrupting downstream AUROC scoring.
    """
    num_vars, max_lag = 3, 2
    # effect = var1 at lag0 -> node = 1 + 0*3 = 1
    # cause  = var0 at lag2 -> node = 0 + 2*3 = 6
    pvals = [(1, 6, (), 0.01)]
    M = build_pvalue_matrix(pvals, num_vars, max_lag)
    assert M[0, 1, 2] == 0.01
    assert np.isnan(M[1, 0, 2])  # not written to the transposed cell
    assert np.all(np.isnan(M[:, :, 0])) or M[0, 1, 0] != 0.01


def test_cdnots_plus_pvalue_matrix_has_lagged_entries(small_df):
    """small_df has genuine lag-1 dependencies (X0->X1, X1->X2); the CDNOTS+
    pvalue_matrix must have non-NaN entries at lag>=1, not just lag 0 (the
    symptom of the cause/effect argument-order bug above).
    """
    ci = ParCorrGPU(np.zeros((2, 2)), device=DEVICE)
    res = run_cdnots_plus(
        df=small_df,
        indep_test=ci,
        num_lags=1,
        include_C=False,
        alpha=0.05,
        show_progress=False,
        verbose=False,
        return_pvals=True,
    )
    assert res.pvalue_matrix is not None
    assert not np.all(np.isnan(res.pvalue_matrix[:, :, 1:]))


def test_cdnots_entry_points_keep_released_positional_order():
    """Pin which parameters stay positional; everything after is keyword-only.

    A positional call that reaches the keyword-only options fails loudly
    instead of binding its value to a different option.
    """
    import importlib
    import inspect

    cases = [
        ("phase3_utils", "cdnots_discovery", ["df", "indep_test", "num_lags", "lag_list", "include_C", "c_array", "c_preset", "alpha", "stable", "return_pvals", "max_degree", "max_combinations", "priority", "verbose", "show_progress", "impute", "impute_kwargs", "discrete_cols", "background_knowledge", "knowledge", "lag_verify", "alpha_lv"], ["contemp_collider_rule", "orient_margin", "collider_search", "majority_gamma", "skeleton_early_stop", "_skeleton_only"]),
        ("phase3_utils", "run_cdnots", ["df", "indep_test", "num_lags", "lag_list", "include_C", "c_array", "c_preset", "alpha", "stable", "max_degree", "max_combinations", "priority", "verbose", "show_progress", "impute", "impute_kwargs", "discrete_cols", "background_knowledge", "knowledge", "lag_verify", "alpha_lv", "return_pvals"], ["orient_margin", "collider_search", "majority_gamma", "skeleton_early_stop"]),
        ("phase3_utils", "run_cdnots_plus", ["df", "indep_test", "num_lags", "lag_list", "include_C", "c_array", "c_preset", "alpha", "max_degree", "max_conds_py", "max_conds_px", "priority", "verbose", "show_progress", "impute", "impute_kwargs", "discrete_cols", "background_knowledge", "knowledge", "lag_verify", "alpha_lv", "return_pvals"], ["legacy_mci_conds", "orient_margin", "return_prefix", "majority_gamma", "lag0_orient", "alpha_mci", "addback_alpha", "veto_alpha"]),
        ("skeleton_discovery", "skeleton_discovery_pervar", ["cg", "alpha", "ci_test", "max_combinations", "background_knowledge", "verbose", "show_progress", "return_pvals", "max_degree", "num_lags"], ["include_C", "num_c_cols", "rank_hook", "any_groups"]),
        ("skeleton_discovery", "mci_skeleton", ["cg", "ci_test", "alpha", "lagged_parents", "num_lags", "include_C", "num_c_cols", "max_conds_py", "max_conds_px", "verbose", "show_progress", "return_pvals", "no_of_var_ext", "background_knowledge"], ["legacy_mci_conds", "lags", "any_groups"]),
    ]  # fmt: skip
    for module, name, positional, keyword_only in cases:
        fn = getattr(importlib.import_module(f"causalts.cdnots.{module}"), name)
        params = inspect.signature(fn).parameters.values()
        assert [p.name for p in params if p.kind is p.POSITIONAL_OR_KEYWORD] == (
            positional
        ), name
        assert [
            p.name for p in params if p.kind is p.KEYWORD_ONLY
        ] == keyword_only, name


def test_cdnots_discovery_rejects_an_unknown_collider_rule():
    import pandas as pd
    import pytest

    from causalts.cdnots.phase3_utils import cdnots_discovery

    df = pd.DataFrame(np.random.default_rng(0).standard_normal((50, 2)))
    with pytest.raises(ValueError, match="contemp_collider_rule"):
        cdnots_discovery(
            df,
            ParCorrGPU(np.zeros((2, 2)), device="cpu"),
            contemp_collider_rule="majorit",
        )


def test_phase2_parent_lists_are_ranked_strongest_first_under_a_cap(monkeypatch):
    """max_conds_py / max_conds_px truncate these lists, so under a cap the order
    matters: phase 1 ranks parents by strength (as PCMCI does), not by node
    index. Uncapped lists keep node order, so result.pvals is unchanged."""
    import pandas as pd

    import causalts.cdnots.phase3_utils as p3
    from causalts.cdnots.phase3_utils import run_cdnots_plus

    rng = np.random.default_rng(0)
    T = 2000
    x = rng.normal(size=(T, 3))
    for t in range(1, T):
        # X2 has a weak lag-1 parent X0 and a strong lag-1 parent X1
        x[t, 2] = 0.15 * x[t - 1, 0] + 0.9 * x[t - 1, 1] + rng.normal()
    df = pd.DataFrame(x, columns=["X0", "X1", "X2"])

    seen = {}
    real = p3.mci_skeleton

    def spy(*args, **kwargs):
        seen.update(kwargs["lagged_parents"])
        return real(*args, **kwargs)

    monkeypatch.setattr(p3, "mci_skeleton", spy)
    n = 3  # node = var + lag * n
    for cap, expected in ((None, [0 + n, 1 + n]), (5, [1 + n, 0 + n])):
        seen.clear()
        run_cdnots_plus(
            df,
            ParCorrGPU(df.values, device=DEVICE),
            num_lags=1,
            include_C=False,
            alpha=0.01,
            max_conds_py=cap,
        )
        assert seen[2][:2] == expected


@pytest.mark.parametrize("num_lags", [1, 2])
def test_cdnots_with_a_duplicated_column_completes(num_lags):
    """Issue #74: the batched ParCorrGPU inverse raised LinAlgError on singular Z."""
    rng = np.random.default_rng(0)
    T, d = 1000, 6
    x = np.zeros((T, d))
    e = rng.standard_normal((T, d))
    for t in range(1, T):
        x[t] = 0.5 * x[t - 1] + e[t]
        x[t, 1] += 0.6 * x[t, 0]
        x[t, 2] += 0.6 * x[t, 1]
        x[t, 3] += 0.5 * x[t - 1, 2]
        x[t, 4] += 0.5 * x[t, 0]
    df = pd.DataFrame(x, columns=list("abcdef"))
    ci = ParCorrGPU(np.zeros((2, 2)), device=DEVICE)
    res = run_cdnots(df.assign(g=df["a"]), ci, num_lags=num_lags)
    assert res.cg_tig.shape == (8, 8, num_lags + 1)  # 7 variables + the C node


def _lag_panel(seed, d=6, T=400):
    rng = np.random.default_rng(seed)
    x = np.zeros((T, d))
    f = np.zeros(T)
    for t in range(1, T):
        f[t] = 0.8 * f[t - 1] + rng.standard_normal()
        x[t] = 0.3 * x[t - 1] + f[t] + 0.6 * rng.standard_normal(d)
        x[t, 1] += 0.5 * x[t - 1, 0]
        x[t, 3] += 0.4 * x[t, 2]
    import pandas as pd

    return pd.DataFrame(x, columns=[f"X{i}" for i in range(d)])


def test_skeleton_only_keeps_the_lagged_slices():
    """The orientation steps never change lagged adjacencies, and the binary graph
    renders every lagged adjacency as its forward link, so stopping after the
    skeleton must give the same lagged slices."""
    from causalts.cdnots.phase3_utils import cdnots_discovery

    for seed in range(3):
        df = _lag_panel(seed)
        kw = dict(num_lags=2, include_C=True, alpha=0.05, return_pvals=False)
        full, _ = cdnots_discovery(df, ParCorrGPU(np.zeros((2, 2)), device="cpu"), **kw)
        fast, _ = cdnots_discovery(
            df, ParCorrGPU(np.zeros((2, 2)), device="cpu"), _skeleton_only=True, **kw
        )
        d = df.shape[1]
        np.testing.assert_array_equal(
            full.to_binary()[:d, :d, 1:], fast.to_binary()[:d, :d, 1:]
        )


def test_skeleton_only_rejects_path_knowledge():
    import pytest

    from causalts.cdnots.ancestral import CausalKnowledge
    from causalts.cdnots.phase3_utils import cdnots_discovery

    knowledge = CausalKnowledge().add_required_ancestor("X0", "X1")
    with pytest.raises(ValueError, match="path-level knowledge"):
        cdnots_discovery(
            _lag_panel(0),
            ParCorrGPU(np.zeros((2, 2)), device="cpu"),
            num_lags=1,
            knowledge=knowledge,
            _skeleton_only=True,
        )
