# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Input checks, warnings and bit-identical refactors across engines.

Each test pins a clearer error for a call that already failed, a warning that
leaves results unchanged, or an output that must not move.
"""

import warnings

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def df():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((150, 3))
    X[1:, 1] += 0.8 * X[:-1, 0]
    return pd.DataFrame(X, columns=list("abc"))


# --------------------------------------------------------------------------
# CDNOTS
# --------------------------------------------------------------------------


def test_cdnots_entry_points_report_public_names():
    from causalts.cdnots.phase3_utils import (
        cdnots_discovery,
        run_cdnots,
        run_cdnots_plus,
    )

    for fn, name in (
        (run_cdnots, "run_cdnots"),
        (run_cdnots_plus, "run_cdnots_plus"),
        (cdnots_discovery, "cdnots_discovery"),
    ):
        assert fn.__name__ == name
        assert fn.__qualname__ == name


@pytest.mark.parametrize("n_rows", [140, 160])
def test_local_pc_skeleton_rejects_c_array_length(df, n_rows):
    from causalts.cdnots.local_skeleton import local_pc_skeleton
    from causalts.ci_tests.parcorr import ParCorr

    with pytest.raises(ValueError, match=f"c_array has {n_rows} rows but df has 150"):
        local_pc_skeleton(
            df,
            "b",
            ParCorr(np.zeros((10, 2))),
            num_lags=1,
            c_array=np.arange(n_rows, dtype=float),
        )


def test_local_pc_skeleton_accepts_matching_c_array(df):
    from causalts.cdnots.local_skeleton import _prepare_embedded_data

    data, _, n_c, _ = _prepare_embedded_data(
        df, 1, True, None, np.arange(150, dtype=float)
    )
    assert n_c == 1
    assert not np.isnan(data).any()


# --------------------------------------------------------------------------
# Cedar
# --------------------------------------------------------------------------


def _parcorr(df):
    from causalts.ci_tests.parcorr import ParCorr

    return ParCorr(df.to_numpy(dtype=float, na_value=np.nan))


@pytest.mark.parametrize("n_rows", [140, 160])
def test_cedar_rejects_c_array_length(df, n_rows):
    from causalts.cedar.discovery import Cedar

    algo = Cedar(df, _parcorr(df), max_lag=1, include_C=True, c_array=np.arange(n_rows))
    with pytest.raises(ValueError, match=f"c_array has {n_rows} rows but df has 150"):
        algo.run()


def test_cedar_accepts_matching_c_array(df):
    from causalts.cedar.discovery import Cedar

    algo = Cedar(df, _parcorr(df), max_lag=1, include_C=True, c_array=np.arange(150))
    algo.run()


def test_cedar_ar_relative_with_partial_dcor_warns(df):
    from causalts.cedar.discovery import Cedar

    with pytest.warns(UserWarning, match="removes almost nothing"):
        Cedar(df, _parcorr(df), max_lag=1, lag_filter="ar_relative")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Cedar(df, _parcorr(df), max_lag=1, lag_filter="ar_relative", lag_method="dcor")


@pytest.mark.parametrize("max_lag", [1.0, 1.5, "2"])
def test_cedar_rejects_non_integer_max_lag(df, max_lag):
    from causalts.cedar.discovery import Cedar

    with pytest.raises(TypeError, match="max_lag must be an integer"):
        Cedar(df, _parcorr(df), max_lag=max_lag)


def test_cedar_rejects_non_integer_n_permutations(df):
    from causalts.cedar.discovery import Cedar

    with pytest.raises(TypeError, match="n_permutations must be an integer"):
        Cedar(
            df,
            _parcorr(df),
            max_lag=1,
            lag_pvalue_method="permutation",
            n_permutations=2.5,
        )


def test_cedar_reads_nullable_columns_with_na_like_run_cedar(df):
    from causalts.cedar.discovery import Cedar, run_cedar

    dfn = df.astype("Float64")
    dfn.iloc[5, 1] = pd.NA
    got = Cedar(dfn, _parcorr(dfn), max_lag=1).run()
    want = run_cedar(dfn, _parcorr(dfn), max_lag=1)
    np.testing.assert_array_equal(got.cg_tig, want.cg_tig)


def test_partial_dcor_scores_do_not_depend_on_n_jobs(df):
    pytest.importorskip("joblib")
    from causalts.cedar.lag_selection import compute_lag_importance

    X = df.to_numpy()
    for target_col in (None, 1):
        one = compute_lag_importance(
            X, 3, method="partial_dcor", n_jobs=1, target_col=target_col
        )
        two = compute_lag_importance(
            X, 3, method="partial_dcor", n_jobs=2, target_col=target_col
        )
        np.testing.assert_array_equal(one, two)


# --------------------------------------------------------------------------
# Plotting
# --------------------------------------------------------------------------


@pytest.mark.parametrize("col_lim", [(0.2, 1.0), (0.0, 1.0), (-1.0, -0.1)])
def test_corrplot_colour_limits_without_centre_raise_clearly(df, col_lim):
    import matplotlib

    matplotlib.use("Agg")
    from causalts.plotting.corrplot import corrplot

    with pytest.raises(ValueError, match="strictly between vmin"):
        corrplot(df, col_lim=col_lim)


def test_corrplot_all_nan_matrix_still_plots():
    # All-constant columns give an all-NaN correlation matrix; the colour-limit
    # check must let the NaN limits through, as before it existed.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from causalts.plotting.corrplot import corrplot

    const = pd.DataFrame({"a": [1.0] * 20, "b": [2.0] * 20, "c": [3.0] * 20})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        corrplot(const)
        corrplot(np.full((3, 3), np.nan))
    plt.close("all")


def test_plot_metrics_summary_warns_on_unknown_level():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from causalts.plotting.compare import plot_metrics_summary

    g_true = np.zeros((2, 2, 2), dtype=int)
    g_true[0, 1, 1] = 1
    with pytest.warns(UserWarning, match="level='pairs'"):
        fig, _ = plot_metrics_summary(g_true, g_true, level="pairs")
    plt.close(fig)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fig, _ = plot_metrics_summary(g_true, g_true, level="pair")
    plt.close(fig)


# --------------------------------------------------------------------------
# LUCID
# --------------------------------------------------------------------------


def test_lucid_rejects_ndarray(df):
    from causalts.confounders.routed_deconf import run_lucid

    with pytest.raises(TypeError, match="df_obs must be a pandas DataFrame"):
        run_lucid(df.to_numpy(), 1)


def test_lucid_rejects_float_max_lag(df):
    from causalts.confounders.routed_deconf import run_lucid

    with pytest.raises(TypeError, match="max_lag must be an integer"):
        run_lucid(df, 1.5)


@pytest.mark.parametrize("alpha_ci", [0.0, 1.0, 2.0, "a"])
def test_lucid_rejects_alpha_ci_out_of_range(df, alpha_ci):
    from causalts.confounders.routed_deconf import run_lucid

    with pytest.raises(ValueError, match="alpha_ci must be in"):
        run_lucid(df, 1, alpha_ci=alpha_ci)


def test_lucid_checks_profile_before_discovery(df, monkeypatch):
    from causalts.confounders import routed_deconf

    def _no_discovery(*a, **k):
        raise AssertionError("discovery ran before the profile check")

    monkeypatch.setattr(routed_deconf, "_discover", _no_discovery)
    with pytest.raises(ValueError, match="unknown profile 'adaptve'"):
        routed_deconf.run_lucid(df, 1, profile="adaptve")


def test_lucid_router_message_lists_auto(df):
    from causalts.confounders.routed_deconf import run_lucid

    with pytest.raises(ValueError, match="use 'auto', 'spectral' or 'mp'"):
        run_lucid(df, 1, router="sepctral")


def test_lucid_warns_on_unknown_filter_option(df):
    from causalts.confounders.routed_deconf import run_lucid

    with pytest.warns(UserWarning, match="alpha_pds_sparce"):
        typo = run_lucid(df, 1, alpha_pds_sparce=0.5)
    plain = run_lucid(df, 1)
    np.testing.assert_array_equal(typo.cg_tig, plain.cg_tig)


# --------------------------------------------------------------------------
# GRACE / REAP
# --------------------------------------------------------------------------

_FAST = dict(max_epochs=1, verbose=False, grow_rounds=0)


def test_grace_rejects_ndarray(df):
    from causalts.grace.runners import run_reap

    with pytest.raises(TypeError, match="df must be a pandas DataFrame"):
        run_reap(df.to_numpy(), 1, verbose=False)


@pytest.mark.parametrize("max_lag", [1.0, 1.5])
def test_grace_rejects_non_integer_max_lag(df, max_lag):
    from causalts.grace.runners import run_reap

    with pytest.raises(TypeError, match="max_lag must be an integer"):
        run_reap(df, max_lag, verbose=False)


@pytest.mark.parametrize("alpha", [0.0, 1.0, 2.0])
def test_grace_rejects_alpha_out_of_range(df, alpha):
    from causalts.grace.runners import run_reap

    with pytest.raises(ValueError, match="alpha must be in"):
        run_reap(df, 1, alpha=alpha, verbose=False)


def test_grace_alpha_unused_with_candidate_graph_still_accepted(df):
    from causalts.grace.runners import run_reap

    res = run_reap(df, 1, alpha=2.0, candidate_graph=np.ones((3, 3, 2)), verbose=False)
    assert res.cg_tig.shape == (3, 3, 2)


@pytest.mark.grace
@pytest.mark.parametrize("cut", [-0.1, 1.5])
def test_grace_warns_on_gate_threshold_outside_unit_interval(df, cut):
    from causalts.grace.runners import run_grace

    with pytest.warns(UserWarning, match="outside \\[0, 1\\]"):
        run_grace(
            df, 1, candidate_graph=np.ones((3, 3, 2)), gate_threshold=cut, **_FAST
        )


def test_grace_warns_on_unknown_discrete_cols(df):
    from causalts.grace.runners import run_reap

    with pytest.warns(UserWarning, match="discrete_cols \\['zz'\\]"):
        run_reap(
            df,
            1,
            candidate_graph=np.ones((3, 3, 2)),
            discrete_cols=["zz"],
            verbose=False,
            grow_rounds=0,
        )


def test_grace_warns_discrete_cols_unused(df):
    from causalts.grace.runners import run_reap

    with pytest.warns(UserWarning, match="discrete_cols is not used"):
        run_reap(
            df,
            1,
            candidate_graph=np.ones((3, 3, 2)),
            discrete_cols=["a"],
            data_transform=None,
            verbose=False,
            grow_rounds=0,
        )


@pytest.mark.parametrize(
    "selector", [pd.Index(["a", "b"]), np.array(["a", "b"]), np.array([0, 1])]
)
def test_grace_unused_discrete_cols_accepts_array_like_selectors(df, selector):
    from causalts.grace.runners import run_reap

    with pytest.warns(UserWarning, match="discrete_cols is not used"):
        run_reap(
            df,
            1,
            candidate_graph=np.ones((3, 3, 2)),
            discrete_cols=selector,
            data_transform=None,
            verbose=False,
            grow_rounds=0,
        )


@pytest.mark.parametrize("lag0_test, warns", [("parcorr", False), ("spline", True)])
def test_grace_discrete_cols_warning_follows_the_lag0_test(df, lag0_test, warns):
    # With contemporaneous=True, CDNOTS+ wraps a test that does not handle
    # discrete columns (parcorr) in StratifiedCIT, which reads discrete_cols;
    # the default spline test finds discrete columns itself and ignores them.
    import warnings

    from causalts.grace.runners import run_reap

    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        run_reap(
            df,
            1,
            candidate_graph=np.ones((3, 3, 2)),
            discrete_cols=["a"],
            data_transform=None,
            contemporaneous=True,
            contemporaneous_test=lag0_test,
            verbose=False,
            grow_rounds=0,
        )
    hits = [w for w in rec if "discrete_cols is not used" in str(w.message)]
    assert bool(hits) == warns


def test_lag0_test_reads_discrete():
    from causalts.ci_tests import ParCorr
    from causalts.grace.gated_discovery import _lag0_test_reads_discrete

    assert not _lag0_test_reads_discrete("spline")
    assert _lag0_test_reads_discrete("parcorr")
    assert _lag0_test_reads_discrete("cmiknn-mixed")
    assert _lag0_test_reads_discrete(ParCorr(np.zeros((10, 2))))
