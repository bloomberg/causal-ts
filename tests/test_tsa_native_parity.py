# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""causalts.utils._tsa against the statsmodels routines it replaces (the
always-run checks are in test_tsa_native.py)."""

import warnings

import numpy as np
import pytest

from causalts.utils import _tsa

sm = pytest.importorskip("statsmodels.api")
from statsmodels.stats.diagnostic import acorr_ljungbox  # noqa: E402
from statsmodels.tsa import stattools  # noqa: E402
from statsmodels.tsa.api import VAR  # noqa: E402
from statsmodels.tsa.ar_model import AutoReg  # noqa: E402


def _series(kind, T, seed):
    rng = np.random.default_rng(seed)
    e = rng.standard_normal(T)
    if kind == "white":
        return e
    if kind == "ar":
        x = np.zeros(T)
        for t in range(1, T):
            x[t] = 0.7 * x[t - 1] + e[t]
        return x
    if kind == "walk":
        return np.cumsum(e)
    if kind == "trend":
        return 0.05 * np.arange(T) + e
    if kind == "heavy":
        return rng.standard_t(2, T)
    raise ValueError(kind)


KINDS = ["white", "ar", "walk", "trend", "heavy"]
SIZES = [12, 13, 25, 60, 200, 1000]
CASES = [(k, T, s) for k in KINDS for T in SIZES for s in range(3)]


def _quiet(fn, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*a, **k)


@pytest.mark.parametrize("kind,T,seed", CASES)
def test_adf_pvalue_matches(kind, T, seed):
    x = _series(kind, T, seed)
    ref = _quiet(stattools.adfuller, x, autolag="AIC")[1]
    assert _tsa.adfuller_pvalue(x) == pytest.approx(ref, rel=1e-9, abs=1e-12)


@pytest.mark.parametrize("kind,T,seed", CASES)
def test_kpss_pvalue_matches(kind, T, seed):
    x = _series(kind, T, seed)
    ref = _quiet(stattools.kpss, x, regression="c", nlags="auto")[1]
    assert _tsa.kpss_pvalue(x) == pytest.approx(ref, rel=1e-12, abs=1e-15)


def test_mackinnon_surface_matches():
    from statsmodels.tsa.adfvalues import mackinnonp

    for s in np.linspace(-18.8, 2.7, 97):
        assert _tsa._mackinnonp_c(s) == pytest.approx(mackinnonp(s, "c", 1), rel=1e-13)


@pytest.mark.parametrize("kind,T,seed", [c for c in CASES if c[1] >= 25])
def test_pacf_matches(kind, T, seed):
    x = _series(kind, T, seed)
    nlags = min(5, T // 2 - 1)
    ref = stattools.pacf(x, nlags=nlags)
    np.testing.assert_allclose(_tsa.pacf(x, nlags), ref, rtol=1e-10, atol=1e-13)


@pytest.mark.parametrize("kind,T,seed", [c for c in CASES if c[1] >= 25])
def test_acf_and_ljung_box_match(kind, T, seed):
    x = _series(kind, T, seed)
    nlags = min(10, T // 2)
    np.testing.assert_allclose(
        _tsa.acf(x, nlags), stattools.acf(x, nlags=nlags, fft=True), atol=1e-12
    )
    lags = min(10, T // 5)
    lb = acorr_ljungbox(x, lags=[lags], return_df=True)
    q, p = _tsa.ljung_box(x, lags)
    assert q == pytest.approx(float(lb["lb_stat"].iloc[0]), rel=1e-12)
    assert p == pytest.approx(float(lb["lb_pvalue"].iloc[0]), rel=1e-9, abs=1e-15)


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("k", [1, 3])
def test_ols_hac_pvalues_match(seed, k):
    rng = np.random.default_rng(seed)
    T = 80 + 40 * seed
    X = rng.standard_normal((T, k))
    u = np.convolve(rng.standard_normal(T + 3), [1, 0.6, 0.3, 0.1], "valid")[:T]
    y = X @ rng.standard_normal(k) * (seed % 2) + u
    design = sm.add_constant(X)
    ref = sm.OLS(y, design).fit(cov_type="HAC", cov_kwds={"maxlags": 2}).pvalues
    np.testing.assert_allclose(
        _tsa.ols_hac_pvalues(y, _tsa.add_constant(X), 2), ref, rtol=1e-9, atol=1e-14
    )


def test_add_constant_skip_rule():
    X = np.column_stack([np.ones(5), np.arange(5.0)])
    np.testing.assert_array_equal(_tsa.add_constant(X), sm.add_constant(X))
    Z = np.column_stack([np.zeros(5), np.arange(5.0)])  # a zero column is no constant
    np.testing.assert_array_equal(_tsa.add_constant(Z), sm.add_constant(Z))
    v = np.arange(4.0)
    np.testing.assert_array_equal(_tsa.add_constant(v), sm.add_constant(v))


def test_ols_matches():
    rng = np.random.default_rng(0)
    X = sm.add_constant(rng.standard_normal((50, 3)))
    y = X @ [1.0, 2.0, 0.0, -1.0] + rng.standard_normal(50)
    ref = sm.OLS(y, X).fit()
    fit = _tsa.ols(y, X)
    np.testing.assert_allclose(fit.params, ref.params, rtol=1e-12)
    np.testing.assert_allclose(fit.tvalues, ref.tvalues, rtol=1e-10)
    assert fit.aic == pytest.approx(ref.aic, rel=1e-12)
    assert fit.rank == ref.model.rank


@pytest.mark.parametrize("p", [1, 2, 3])
def test_var_matches(p):
    rng = np.random.default_rng(p)
    Y = np.cumsum(rng.standard_normal((150, 3)), axis=0) * 0.1 + rng.standard_normal(
        (150, 3)
    )
    ref = VAR(Y).fit(maxlags=p, ic=None, trend="c")
    fit = _tsa.var_fit(Y, p)
    np.testing.assert_allclose(fit.params, ref.params, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(fit.resid, ref.resid, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(
        fit.forecast(5), ref.forecast(Y[-p:], 5), rtol=1e-10, atol=1e-12
    )


@pytest.mark.parametrize("p", [1, 2, 3])
def test_ar_matches(p):
    y = _series("ar", 120, p)
    ref = AutoReg(y, lags=p).fit()
    fit = _tsa.ar_fit(y, p)
    np.testing.assert_allclose(fit.params, ref.params, rtol=1e-10)
    np.testing.assert_allclose(fit.fittedvalues, ref.fittedvalues, rtol=1e-10)
    np.testing.assert_allclose(fit.forecast(7), ref.forecast(7), rtol=1e-10)
    assert fit.aic == pytest.approx(ref.aic, rel=1e-10)


# ---- edge cases --------------------------------------------------------------

EDGE_SERIES = [
    np.arange(-2.0, 40.0, 3.0),  # constant differences: no intercept added
    np.arange(3.0, -12.0, -1.0),
    np.r_[np.random.default_rng(0).standard_normal(20), 5.0 + 0.5 * np.arange(25)],
    np.r_[np.random.default_rng(1).standard_normal(30), np.arange(30.0)],
    # ADF AIC candidates at lags 3 and 4 tie to the last bit or two.
    np.array([0.0, 0, 0, 0, 0, 0, 0, -2, -6, -6, -6, -6]),
] + [np.random.default_rng(T).standard_normal(T) for T in range(4, 14)]


@pytest.mark.parametrize("i", range(len(EDGE_SERIES)))
def test_adf_edge_series_match(i):
    x = EDGE_SERIES[i]
    try:
        ref = _quiet(stattools.adfuller, x, autolag="AIC")[1]
    except ValueError:
        with pytest.raises(ValueError):
            _tsa.adfuller_pvalue(x)
        return
    got = _quiet(_tsa.adfuller_pvalue, x)
    if np.isnan(ref):
        assert np.isnan(got)
    else:
        assert got == pytest.approx(ref, rel=1e-7, abs=1e-10)


@pytest.mark.parametrize("i", range(len(EDGE_SERIES)))
def test_ols_llf_bitwise_on_adf_candidates(i):
    # The AIC lag choice breaks exact ties, so the likelihood must match
    # statsmodels to the bit, not only to a tolerance.
    x = EDGE_SERIES[i]
    xdiff = np.diff(x)
    maxlag = min(len(x) // 2 - 2, int(np.ceil(12.0 * (len(x) / 100.0) ** 0.25)))
    if maxlag < 0:
        return
    xdall, xdshort = _tsa._adf_design(x, xdiff, maxlag)
    full = sm.add_constant(xdall, has_constant="skip", prepend=True)
    for k in range(1, full.shape[1] + 1):
        ref = _quiet(sm.OLS(xdshort, full[:, :k]).fit)
        with np.errstate(divide="ignore"):
            assert _tsa.ols(xdshort, full[:, :k]).llf == ref.llf


def test_adf_near_tie_classification_matches():
    from causalts.utils.stationarity import check_stationarity_observed

    x = np.array([0.0, 0, 0, 0, 0, 0, 0, -2, -6, -6, -6, -6])
    adf = _quiet(stattools.adfuller, x, autolag="AIC")[1]
    kpss = _quiet(stattools.kpss, x, regression="c", nlags="auto")[1]
    res = _quiet(check_stationarity_observed, x[:, None])["results"][0]
    assert res["adf_pvalue"] == pytest.approx(adf, rel=1e-9)
    assert res["is_nonstationary"] is bool(adf >= 0.05 and kpss < 0.05)


@pytest.mark.parametrize("n", [5, 8, 30])
def test_ljung_box_largest_lag_matches(n):
    x = np.random.default_rng(n).standard_normal(n)
    lb = acorr_ljungbox(x, lags=[n - 1], return_df=True)
    q, p = _tsa.ljung_box(x, n - 1)
    assert q == pytest.approx(float(lb["lb_stat"].iloc[0]), rel=1e-12)
    assert p == pytest.approx(float(lb["lb_pvalue"].iloc[0]), rel=1e-9, abs=1e-15)


def test_ljung_box_zero_lags_raises_like_statsmodels():
    x = np.random.default_rng(0).standard_normal(20)
    with pytest.raises(Exception):
        acorr_ljungbox(x, lags=[0], return_df=True)
    with pytest.raises(ValueError):
        _tsa.ljung_box(x, 0)


def test_ols_rank_deficient_matches():
    rng = np.random.default_rng(5)
    x = rng.standard_normal(60)
    X = sm.add_constant(np.column_stack([x, x, rng.standard_normal(60)]))
    y = 2 * x + rng.standard_normal(60)
    ref = _quiet(sm.OLS(y, X).fit)
    fit = _tsa.ols(y, X)
    assert fit.rank == ref.model.rank == 3
    np.testing.assert_allclose(fit.params, ref.params, rtol=1e-9, atol=1e-12)
    assert fit.aic == pytest.approx(ref.aic, rel=1e-12)
    hac = _quiet(sm.OLS(y, X).fit, cov_type="HAC", cov_kwds={"maxlags": 0})
    np.testing.assert_allclose(
        _tsa.ols_hac_pvalues(y, X, 0), hac.pvalues, rtol=1e-8, atol=1e-14
    )


def test_one_variable_var_refused_by_both():
    y = np.random.default_rng(0).standard_normal((30, 1))
    with pytest.raises(ValueError):
        VAR(y)
    with pytest.raises(ValueError):
        _tsa.var_fit(y, 1)


@pytest.mark.parametrize(
    "y",
    [
        np.full(20, 2.0) + np.r_[0.0, np.zeros(19)],
        np.tile([1.0, -1.0], 10),  # alternating: an exact AR(1) fit
        np.arange(20.0),
    ],
)
def test_ar_deterministic_series_match(y):
    ref = _quiet(AutoReg(y, lags=1).fit)
    fit = _tsa.ar_fit(y, 1)
    np.testing.assert_allclose(fit.params, ref.params, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(fit.forecast(3), ref.forecast(3), rtol=1e-8, atol=1e-10)
    assert fit.aic == pytest.approx(ref.aic, rel=1e-9)  # finite: pinv, not lstsq


@pytest.mark.parametrize("nlags", [-5, -1, 0, 1])
def test_pacf_small_and_negative_nlags_match(nlags):
    x = np.random.default_rng(0).standard_normal(30)
    np.testing.assert_allclose(_tsa.pacf(x, nlags), stattools.pacf(x, nlags=nlags))
