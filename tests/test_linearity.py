# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for check_linearity's polynomial test and inspect's nonlinearity rule."""

import numpy as np
import pandas as pd
import pytest

from causalts.inspection import inspect_df
from causalts.utils.linearity import _reset_pvalue, check_linearity


def _six_var(seed, T=500, link="cos", link_lag=2):
    """Six-variable system with one nonlinear link X2(t-link_lag) -> X3.

    Everything else is a linear AR/VAR, plus a linear trend in X4. ``link`` is
    ``"cos"`` (1.2*cos, no linear part) or ``"lin"`` (0.6*X2: fully linear).
    """
    rng = np.random.default_rng(seed)
    burn = 100
    n = T + burn
    e = rng.standard_normal((n, 6))
    x = np.zeros((n, 6))
    for t in range(2, n):
        s = max(t - burn, 0) / T
        v = x[t - link_lag, 2]
        x[t, 0] = 0.5 * x[t - 1, 0] + e[t, 0]
        x[t, 1] = 0.4 * x[t - 1, 1] + 0.6 * x[t - 1, 0] + e[t, 1]
        x[t, 2] = 0.5 * x[t - 1, 2] + 0.5 * x[t, 1] + e[t, 2]
        x[t, 3] = (
            0.4 * x[t - 1, 3]
            + (1.2 * np.cos(v) if link == "cos" else 0.6 * v)
            + e[t, 3]
        )
        x[t, 4] = 0.5 * x[t - 1, 4] + 0.4 * x[t - 1, 3] + 3.0 * s + e[t, 4]
        x[t, 5] = 0.4 * x[t - 1, 5] + 0.5 * x[t - 1, 4] - 0.4 * x[t - 2, 0] + e[t, 5]
    return pd.DataFrame(x[burn:], columns=[f"X{i}" for i in range(6)])


def _linear_var(seed, T=1000, d=5):
    """Linear VAR(2) chain with AR self-links and one contemporaneous link."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((T, d))
    for t in range(2, T):
        x[t, 0] += 0.5 * x[t - 1, 0]
        for j in range(1, d):
            x[t, j] += 0.4 * x[t - 1, j] + 0.5 * x[t - 1 - j % 2, j - 1]
            if j == 2:
                x[t, j] += 0.4 * x[t, 0]
    return x


@pytest.mark.parametrize("max_lag", [0, 1, 3])
def test_lag_range_is_honoured(max_lag):
    res = check_linearity(_linear_var(0, T=300, d=3), max_lag=max_lag)
    lags = {r["lag"] for r in res["results"]}
    assert lags == set(range(max_lag + 1))
    assert len(res["results"]) == 3 * 2 * (max_lag + 1)
    # The polynomial test covers lagged pairs only; lag 0 gets RESET alone.
    assert all(np.isfinite(r["poly_pvalue"]) == (r["lag"] >= 1) for r in res["results"])
    assert all(np.isfinite(r["reset_pvalue"]) for r in res["results"])
    if max_lag == 0:  # nothing for the global test: fall back to the RESET share
        assert np.isnan(res["global_pvalue"])
        assert res["is_nonlinear"] == (res["fraction_nonlinear"] > 0.2)


@pytest.mark.parametrize("seed", [2, 7, 9])
def test_linear_lag0_links_with_laplace_noise_are_not_flagged(seed):
    """Linear contemporaneous links with non-Gaussian noise make the reverse
    regression curved (the LiNGAM asymmetry); that must not read as nonlinear.
    With lag 0 in the polynomial test these seeds gave global p below 2e-4."""
    from causalts.synthetic_data.synthetic_datasets import generate_scp

    df = generate_scp(10, 2000, seed, noise_regime="laplace", contemp_fraction=0.3)[
        "df"
    ]
    res = check_linearity(df, max_lag=3)
    assert res["global_pvalue"] > 0.01 and not res["is_nonlinear"]


@pytest.mark.statsmodels
def test_reset_pvalue_matches_statsmodels():
    import statsmodels.api as sm
    from statsmodels.stats.diagnostic import linear_reset

    rng = np.random.default_rng(3)
    x = 20 * rng.standard_normal(200)
    yl = rng.standard_normal(200)
    y = 0.3 * x + 0.5 * yl + 0.01 * x**2 + rng.standard_normal(200)
    model = sm.OLS(y, sm.add_constant(np.column_stack([x, yl]))).fit()
    expected = float(linear_reset(model, power=3, use_f=True).pvalue)
    assert _reset_pvalue(x, y, yl) == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("seed", range(5))
def test_single_cosine_link_at_lag_2_is_flagged(seed):
    df = _six_var(seed)
    res = check_linearity(df, max_lag=3)
    assert res["global_pvalue"] < 1e-4
    assert res["is_nonlinear"] and res["any_nonlinear"]
    s = res["strongest"]
    assert (s["x"], s["y"], s["lag"]) == (2, 3, 2)
    # Only a faint echo of it reaches lags 0..1 (through the AR in X2).
    assert check_linearity(df, max_lag=1)["global_pvalue"] > 1e-4


@pytest.mark.parametrize("seed", range(5))
def test_linear_var_is_not_flagged(seed):
    res = check_linearity(_linear_var(seed), max_lag=3)
    assert res["global_pvalue"] > 0.01  # global_alpha
    assert not res["is_nonlinear"]
    assert res["strongest"] is None


def test_wide_data_tests_only_lags_its_controls_cover():
    # 50 columns, 200 rows: only one control lag fits, so lags 2..3 are not
    # tested rather than tested with too few controls.
    x = np.random.default_rng(0).standard_normal((200, 50))
    res = check_linearity(x, max_lag=3)
    assert res["control_lag"] == 1
    assert all(np.isnan(r["poly_pvalue"]) for r in res["results"] if r["lag"] > 1)
    assert np.isfinite(res["global_pvalue"])
    lin = inspect_df(pd.DataFrame(x), max_lag=3)["facts"]["linearity"]
    assert lin["control_lag"] == 1


def test_polynomial_test_uses_fewer_control_lags_after_dropping_rows():
    # 20 columns, 200 rows: three control lags fit before rows with gaps are
    # dropped, but not after (about half the rows go); two still fit.
    x = np.random.default_rng(0).standard_normal((200, 20))
    x[::8, 0] = np.nan
    res = check_linearity(x, max_lag=3)
    assert np.isfinite(res["global_pvalue"])


def test_linear_trending_system_is_not_flagged():
    for seed in range(3):
        res = check_linearity(_six_var(seed, T=2000, link="lin"), max_lag=3)
        assert res["global_pvalue"] > 0.01 and not res["is_nonlinear"], seed


def test_binary_column_does_not_break_the_polynomial_test():
    x = _linear_var(1, T=400, d=3)
    x[:, 0] = (x[:, 0] > 0).astype(float)  # x**2 == x: nothing to add
    res = check_linearity(x, max_lag=1)
    from_binary = [r for r in res["results"] if r["x"] == 0 and r["lag"] == 1]
    assert all(np.isnan(r["poly_pvalue"]) for r in from_binary)
    assert np.isfinite(res["global_pvalue"])


def test_falls_back_to_reset_fraction_when_rows_are_too_few():
    # 30 columns, 40 rows: the full-past design does not fit.
    x = np.random.default_rng(0).standard_normal((40, 30))
    res = check_linearity(x, max_lag=1)
    assert np.isnan(res["global_pvalue"]) and res["strongest"] is None
    assert res["n_tested"] > 0
    assert res["is_nonlinear"] == (res["fraction_nonlinear"] > 0.2)


def test_inspect_recommends_raft_for_single_nonlinear_link():
    report = inspect_df(_six_var(7))
    lin = report["facts"]["linearity"]
    assert lin["is_nonlinear"]
    assert lin["strongest"] == "X2 (t-2) -> X3"
    assert lin["max_lag"] == min(report["facts"]["suggested_max_lag"], 3)
    assert report["recommendation"]["ci_test"] == "raft"
    assert "X2 (t-2) -> X3" in report["recommendation"]["rationale"]


def test_inspect_linearity_lags_follow_max_lag_override():
    report = inspect_df(_six_var(7), max_lag=1)
    lin = report["facts"]["linearity"]
    assert lin["max_lag"] == 1


def test_inspect_warns_when_falling_back_to_reset_share():
    fallback = inspect_df(_six_var(7), max_lag=0)
    assert fallback["facts"]["linearity"]["global_pvalue"] is None
    assert any("RESET share" in w for w in fallback["warnings"])
    normal = inspect_df(_six_var(7))
    assert not any("RESET share" in w for w in normal["warnings"])


def test_inspect_keeps_parcorr_for_linear_var():
    df = pd.DataFrame(_linear_var(0))
    report = inspect_df(df)
    assert not report["facts"]["linearity"]["is_nonlinear"]
    assert report["recommendation"]["ci_test"] == "parcorr"


def test_inspect_runs_polynomial_test_on_gap_filled_data():
    df = _six_var(7)
    rng = np.random.default_rng(0)
    for c in df.columns:
        df.loc[rng.choice(len(df), 40, replace=False), c] = np.nan
    report = inspect_df(df)
    lin = report["facts"]["linearity"]
    assert lin["is_nonlinear"] and lin["global_pvalue"] < 1e-4
    (note,) = [w for w in report["warnings"] if "interpolated" in w]
    assert "linearity" in note


def test_duplicated_and_constant_columns_keep_the_test_calibrated():
    x = _linear_var(2, T=600, d=4)
    x = np.column_stack([x, x[:, 0], np.full(len(x), 3.0)])  # copy + constant
    res = check_linearity(x, max_lag=2)
    assert res["global_pvalue"] > 0.01 and not res["is_nonlinear"]
    from_const = [r for r in res["results"] if r["x"] == 5]
    assert all(np.isnan(r["poly_pvalue"]) for r in from_const)


def _garch_chain(seed, T=2000, d=5, ga=0.2, gb=0.75):
    """Linear VAR chain with GARCH(1,1) noise (unit-variance t(5) innovations)."""
    rng = np.random.default_rng(seed)
    n = T + 500
    z = rng.standard_t(5, size=(n, d)) * np.sqrt(3.0 / 5.0)
    h = np.ones(d)
    e_prev = np.zeros(d)
    x = np.zeros((n, d))
    for t in range(2, n):
        h = (1 - ga - gb) + ga * e_prev**2 + gb * h
        e = np.sqrt(h) * z[t]
        x[t, 0] = 0.5 * x[t - 1, 0] + e[0]
        for j in range(1, d):
            x[t, j] = 0.4 * x[t - 1, j] + 0.5 * x[t - 1 - j % 2, j - 1] + e[j]
        e_prev = e
    return x[500:]


@pytest.mark.parametrize("seed", [2, 5, 11])
def test_linear_var_with_garch_noise_is_not_flagged(seed):
    """The noise variance moves with the lagged regressors; with the classical
    F-test alone these seeds gave global p below 2e-4."""
    res = check_linearity(_garch_chain(seed), max_lag=3)
    assert res["global_pvalue"] > 0.01 and not res["is_nonlinear"]


@pytest.mark.parametrize("seed", [3, 9])
def test_var5_with_skewed_noise_needs_five_control_lags(seed):
    """With exponential noise the mean of X(t-4..t-5) given three controlled
    lags is curved, so the controls must cover the process order."""
    from causalts.synthetic_data.synthetic_datasets import generate_scp

    df = generate_scp(10, 2000, seed, max_lag=5, noise_regime="exponential")["df"]
    assert check_linearity(df, max_lag=3, control_lag=3)["global_pvalue"] < 1e-6
    res = check_linearity(df, max_lag=3)  # default control_lag=5
    assert res["global_pvalue"] > 0.1 and not res["is_nonlinear"]
    lin = inspect_df(df)["facts"]["linearity"]
    assert lin["max_lag"] <= 3 and not lin["is_nonlinear"]
