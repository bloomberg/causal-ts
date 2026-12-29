# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""causalts.utils._tsa without statsmodels: fixed reference values (computed
with statsmodels 0.15), input checks and the fallbacks callers rely on.
tests/test_tsa_native_parity.py compares against statsmodels when installed."""

import numpy as np
import pytest

from causalts.utils import _tsa


@pytest.fixture
def ar_series():
    rng = np.random.default_rng(2026)
    e = rng.standard_normal(120)
    x = np.zeros(120)
    for t in range(1, 120):
        x[t] = 0.6 * x[t - 1] + e[t]
    return x, e


def test_reference_values(ar_series):
    x, e = ar_series
    assert _tsa.adfuller_pvalue(x) == pytest.approx(6.278106380882604e-05, rel=1e-9)
    assert _tsa.kpss_pvalue(x) == 0.1  # clipped at the table's edge
    assert _tsa.kpss_pvalue(e + 0.01 * np.arange(120)) == pytest.approx(
        0.019319552172983968, rel=1e-12
    )
    np.testing.assert_allclose(
        _tsa.pacf(x, 3),
        [1.0, 0.6739949277781478, 0.006097155907903862, -0.05924403594951478],
        rtol=1e-10,
    )
    q, p = _tsa.ljung_box(x, 5)
    assert q == pytest.approx(96.20899300120307, rel=1e-12)
    assert p == pytest.approx(3.3234978486928066e-19, rel=1e-9)
    X = np.column_stack([np.ones(120), np.arange(120) % 7, e])
    np.testing.assert_allclose(
        _tsa.ols_hac_pvalues(0.3 * X[:, 1] + x, X, 2),
        [0.8512276233267865, 1.8787425592544577e-16, 7.352738877673754e-24],
        rtol=1e-8,
    )


def test_mackinnon_tails():
    assert _tsa._mackinnonp_c(5.0) == 1.0
    assert _tsa._mackinnonp_c(-30.0) == 0.0


def test_adf_refuses_bad_input():
    with pytest.raises(ValueError, match="constant"):
        _tsa.adfuller_pvalue(np.ones(50))
    with pytest.raises(ValueError):
        _tsa.adfuller_pvalue(np.array([1.0, 2.0]))
    with pytest.raises(ValueError, match="NaN"):
        _tsa.adfuller_pvalue(np.r_[np.arange(20.0), np.nan])


@pytest.mark.parametrize("x", [np.arange(-2.0, 40.0, 3.0), np.arange(3.0, -12.0, -1.0)])
def test_adf_arithmetic_progression_runs(x):
    # A constant lagged difference replaces the intercept (statsmodels' skip
    # rule); exact values are checked against statsmodels in the parity file.
    assert 0.0 <= _tsa.adfuller_pvalue(x) <= 1.0


# AIC candidates at ADF lags 3 and 4 agree to the last bit or two; which lag
# statsmodels picks depends on the platform's floating-point reductions.
ADF_NEAR_TIE = np.array([0.0, 0, 0, 0, 0, 0, 0, -2, -6, -6, -6, -6])
# statsmodels 0.14.6 adfuller(x, maxlag=L, autolag=None) p-values.
ADF_NEAR_TIE_P = {3: 0.027438768292295336, 4: 0.08390517730599434}


def test_ols_llf_uses_the_statsmodels_reduction():
    # statsmodels' OLS.loglike sums resid**2 with np.sum, not a dot product.
    rng = np.random.default_rng(3)
    x = ADF_NEAR_TIE
    xdall, xdshort = _tsa._adf_design(x, np.diff(x), 4)
    designs = [(xdshort, np.column_stack([np.ones(len(xdshort)), xdall]))]
    designs += [
        (rng.standard_normal(n), rng.standard_normal((n, 3)))
        for n in (9, 20, 50, 120, 333)
        for _ in range(4)
    ]
    for y, X in designs:
        fit = _tsa.ols(y, X)
        n2 = fit.nobs / 2.0
        ssr = np.sum(fit.resid**2)
        llf = -n2 * np.log(2 * np.pi) - n2 * np.log(ssr / fit.nobs) - n2
        assert fit.llf == llf


def test_adf_near_tied_aic_lags():
    # Regression for an ADF lag flip: the AIC used resid @ resid while
    # statsmodels uses np.sum(resid**2), and on some platforms that last-bit
    # difference made the native code pick lag 3 where statsmodels picked lag 4
    # (p 0.027 vs 0.084), flipping the ADF+KPSS classification. The expected
    # lag is computed here from the residuals with statsmodels' reduction.
    from causalts.utils.stationarity import check_stationarity_observed

    x = ADF_NEAR_TIE
    xdiff = np.diff(x)
    xdall, xdshort = _tsa._adf_design(x, xdiff, 4)
    full = np.column_stack([np.ones(len(xdshort)), xdall])
    aics = []
    with np.errstate(divide="ignore"):
        for lag in range(5):
            fit = _tsa.ols(xdshort, full[:, : lag + 2])
            n2 = fit.nobs / 2.0
            ssr = np.sum(fit.resid**2)
            llf = -n2 * np.log(2 * np.pi) - n2 * np.log(ssr / fit.nobs) - n2
            aics.append((-2.0 * llf + 2.0 * fit.rank, lag))
    lag = min(aics)[1]
    assert lag in ADF_NEAR_TIE_P
    p = _tsa.adfuller_pvalue(x)
    assert p == pytest.approx(ADF_NEAR_TIE_P[lag], rel=1e-9)
    res = check_stationarity_observed(x[:, None])["results"][0]
    assert res["kpss_pvalue"] < 0.05
    assert res["is_nonstationary"] is (lag == 4)


def test_acf_clips_lags_and_refuses_negative():
    x = np.array([1.0, 3.0, 2.0, 5.0, 4.0])
    assert len(_tsa.acf(x, 4)) == 5
    assert len(_tsa.acf(x, 10)) == 5  # lags past n - 1 are not returned
    with pytest.raises(ValueError):
        _tsa.acf(x, -1)


def test_pacf_raises_nlags_to_one():
    x = np.random.default_rng(0).standard_normal(30)
    np.testing.assert_allclose(_tsa.pacf(x, 0), _tsa.pacf(x, 1))
    np.testing.assert_allclose(_tsa.pacf(x, -3), _tsa.pacf(x, 1))  # as statsmodels
    with pytest.raises(ValueError, match="half"):
        _tsa.pacf(x, 16)


@pytest.mark.parametrize("lags", [0, 10, 11, -1])
def test_ljung_box_refuses_lags_outside_its_domain(lags):
    with pytest.raises(ValueError):
        _tsa.ljung_box(np.random.default_rng(0).standard_normal(10), lags)


def test_ljung_box_largest_lag():
    q, p = _tsa.ljung_box(np.random.default_rng(0).standard_normal(10), 9)
    assert np.isfinite(q) and 0.0 <= p <= 1.0


def test_lucid_vol_clustering_falls_back_on_short_series():
    from causalts.confounders.routed_deconf import _vol_clustering_pvalue

    # Four VAR residual rows give lag min(10, 4 // 5) = 0: no test, so None.
    X = np.random.default_rng(0).standard_normal((5, 3))
    assert _vol_clustering_pvalue(X) is None


@pytest.mark.parametrize(
    "Y,p",
    [
        (np.arange(10.0), 1),  # one variable
        (np.arange(10.0)[:, None], 1),  # one column
        (np.ones((5, 2)).cumsum(0) + np.eye(5, 2), 5),  # p == T
        (np.ones((5, 2)).cumsum(0) + np.eye(5, 2), 7),  # p > T
        (np.random.default_rng(0).standard_normal((20, 2)), -1),
        (np.random.default_rng(0).standard_normal((20, 2)), 1.5),
    ],
)
def test_var_refuses_bad_input(Y, p):
    with pytest.raises(ValueError):
        _tsa.var_fit(Y, p)


def test_var_refuses_constant_lagged_column():
    Y = np.column_stack([np.r_[np.full(9, 3.0), 4.0], np.arange(10.0) ** 2])
    with pytest.raises(ValueError, match="constant lagged column"):
        _tsa.var_fit(Y, 1)  # lag 1 of column 0 is 3 on every sample row
    # A zero column is not a constant regressor (statsmodels agrees).
    Z = np.column_stack([np.zeros(10), np.random.default_rng(1).standard_normal(10)])
    _tsa.var_fit(Z, 1)


def test_tetrad_falls_back_when_the_var_cannot_be_fitted():
    from causalts.utils.tetrad import check_tetrads, detect_confounded_clusters

    X = np.random.default_rng(3).standard_normal(
        (4, 4)
    )  # VAR(4) (var_order 4) needs > 4 rows
    res = check_tetrads(X, alpha=0.2, graph=np.zeros((4, 4, 5)))  # var_order 4
    direct = detect_confounded_clusters(X, alpha=0.2)
    assert res["vanishing_quartets"] == direct["vanishing_quartets"]


def test_var_forecast_matches_the_recursion():
    rng = np.random.default_rng(4)
    Y = rng.standard_normal((60, 2)).cumsum(0)
    fit = _tsa.var_fit(Y, 2)
    c, A1, A2 = fit.params[0], fit.params[1:3].T, fit.params[3:5].T
    y1 = c + A1 @ Y[-1] + A2 @ Y[-2]
    y2 = c + A1 @ y1 + A2 @ Y[-1]
    np.testing.assert_allclose(fit.forecast(2), [y1, y2], rtol=1e-12)


@pytest.mark.parametrize("y,p", [(np.array([1.0, 2.0]), 1), (np.arange(4.0), 2)])
def test_ar_refuses_fewer_rows_than_regressors(y, p):
    with pytest.raises(ValueError, match="observations"):
        _tsa.ar_fit(y, p)


def test_ar_fits_a_flat_series():
    fit = _tsa.ar_fit(np.full(20, 2.0), 1)  # AutoReg accepts it; VAR would not
    np.testing.assert_allclose(fit.forecast(3), 2.0)


def test_add_constant_skip_rule():
    X = np.column_stack([np.ones(5), np.arange(5.0)])
    np.testing.assert_array_equal(_tsa.add_constant(X), X)
    Z = np.column_stack([np.zeros(5), np.arange(5.0)])
    assert _tsa.add_constant(Z).shape == (5, 3)  # a zero column is no constant
