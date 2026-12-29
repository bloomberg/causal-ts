# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Small time-series and regression routines, in NumPy/SciPy.

They replace the handful of statsmodels calls the core library made, so
statsmodels is no longer a core dependency. On finite, valid input each
function reproduces the statsmodels routine it replaces (named in its
docstring) with that routine's defaults; ``tests/test_tsa_native_parity.py`` checks
them against statsmodels when it is installed. Outside that domain (too few
rows, out-of-range lags, a one-column VAR) they raise ``ValueError``, which
callers use to fall back, rather than copying statsmodels' assorted failures.
Only the options the library uses are implemented.

The MacKinnon (1994, 2010) response-surface coefficients for the ADF p-value
and the Kwiatkowski et al. (1992) KPSS critical values are published numbers,
taken as statsmodels tabulates them (BSD-3-Clause; see ``NOTICE``).
"""

import numpy as np
from scipy import stats

__all__ = [
    "add_constant",
    "ols",
    "ols_hac_pvalues",
    "acf",
    "pacf",
    "ljung_box",
    "var_fit",
    "ar_fit",
    "adfuller_pvalue",
    "kpss_pvalue",
]


# --------------------------------------------------------------------------
# OLS
# --------------------------------------------------------------------------


def add_constant(X):
    """``statsmodels.api.add_constant(X)``: prepend a column of ones, unless a
    column is already a nonzero constant (statsmodels' ``has_constant="skip"``)."""
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    if X.shape[0] and X.shape[1]:
        const = (np.ptp(X, axis=0) == 0) & np.any(X != 0, axis=0)
        if const.any():
            return X
    return np.column_stack([np.ones(X.shape[0]), X])


def _pinv_extended(X, rcond=1e-15):
    """Pseudo-inverse and singular values, as statsmodels' ``pinv_extended``."""
    u, s, vt = np.linalg.svd(X, full_matrices=False)
    s_orig = s.copy()
    cutoff = rcond * np.max(s) if s.size else 0.0
    s_inv = np.where(s > cutoff, 1.0 / np.where(s > cutoff, s, 1.0), 0.0)
    return vt.T @ (s_inv[:, None] * u.T), s_orig


class OLSFit:
    """The parts of a statsmodels ``OLS(y, X).fit()`` result the library uses."""

    def __init__(self, y, X):
        y = np.asarray(y, dtype=float)
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X[:, None]
        pinv, s = _pinv_extended(X)
        self.exog = X
        self.params = pinv @ y
        self.normalized_cov_params = pinv @ pinv.T
        # np.linalg.matrix_rank(np.diag(s)), as statsmodels computes it.
        tol = (s.max() * len(s) * np.finfo(float).eps) if s.size else 0.0
        self.rank = int(np.sum(s > tol))
        self.nobs = X.shape[0]
        self.df_resid = self.nobs - self.rank
        self.resid = y - X @ self.params
        self.fittedvalues = X @ self.params
        self.ssr = float(self.resid @ self.resid)

    @property
    def scale(self):
        return self.ssr / self.df_resid

    @property
    def bse(self):
        return np.sqrt(np.diag(self.normalized_cov_params) * self.scale)

    @property
    def tvalues(self):
        return self.params / self.bse

    @property
    def llf(self):
        # statsmodels' OLS.loglike reduces the squared residuals with
        # np.sum(resid**2), not the dot product behind ``ssr``/``scale``. The
        # two can differ in the last bit, and ADF's AIC lag choice breaks exact
        # ties by the smaller lag, so a last-bit difference can change the lag
        # and the p-value. Use the same reduction here.
        ssr = float(np.sum(self.resid**2))
        n2 = self.nobs / 2.0
        return -n2 * np.log(2 * np.pi) - n2 * np.log(ssr / self.nobs) - n2

    @property
    def aic(self):
        """statsmodels' OLS AIC when the design has a constant column (the
        number of parameters is then the rank)."""
        return -2.0 * self.llf + 2.0 * self.rank

    def hac_cov(self, maxlags):
        """``fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})``'s covariance:
        Newey-West with Bartlett weights and no small-sample factor (statsmodels'
        ``use_correction=False`` default for ``cov_type="HAC"``)."""
        xu = self.exog * self.resid[:, None]
        S = xu.T @ xu
        for lag in range(1, maxlags + 1):
            w = 1.0 - lag / (maxlags + 1.0)
            g = xu[lag:].T @ xu[:-lag]
            S += w * (g + g.T)
        H = self.normalized_cov_params
        return H @ S @ H.T


def ols(y, X):
    """``statsmodels.api.OLS(y, X).fit()`` (pinv method)."""
    return OLSFit(y, X)


def ols_hac_pvalues(y, X, maxlags):
    """Two-sided p-values of ``OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags":
    maxlags})``: Newey-West standard errors with statsmodels' defaults (Bartlett
    kernel, no small-sample correction) and the normal reference distribution."""
    fit = OLSFit(y, X)
    bse = np.sqrt(np.diag(fit.hac_cov(maxlags)))
    with np.errstate(divide="ignore", invalid="ignore"):
        z = fit.params / bse
    return 2.0 * stats.norm.sf(np.abs(z))


# --------------------------------------------------------------------------
# Autocorrelation
# --------------------------------------------------------------------------


def _int_value(value, name):
    if isinstance(value, bool) or int(value) != value:
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return int(value)


def _nonneg_int(value, name):
    value = _int_value(value, name)
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}")
    return value


def acf(x, nlags):
    """``statsmodels.tsa.stattools.acf(x, nlags=nlags)``: the sample
    autocorrelation at lags ``0..nlags`` (demeaned, divisor ``n``). Like
    statsmodels, lags past ``n - 1`` are not returned."""
    x = np.asarray(x, dtype=float)
    xo = x - x.mean()
    n = len(xo)
    nlags = min(_nonneg_int(nlags, "nlags"), n - 1)
    acov = np.array([xo[k:] @ xo[: n - k] for k in range(nlags + 1)]) / n
    return acov / acov[0]


def pacf(x, nlags):
    """``statsmodels.tsa.stattools.pacf(x, nlags=nlags)`` (its default
    ``method="ywadjusted"``): the last Yule-Walker coefficient of an AR(k) fit
    on autocovariances with divisor ``n - k``, for k = 1..nlags. ``nlags`` is
    raised to at least 1, as statsmodels does.

    A singular Yule-Walker system (e.g. a constant series) is solved with the
    pseudoinverse, as statsmodels does, but silently: statsmodels also warns
    ("Matrix is singular. Using pinv."; ``ValueWarning`` in 0.14,
    ``SingularMatrixWarning`` in 0.15). The values are the same; the callers
    (lag suggestions) need no warning."""
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    n = len(x)
    nlags = max(_int_value(nlags, "nlags"), 1)
    if nlags > n // 2:
        raise ValueError(
            f"pacf: nlags={nlags} must be <= {n // 2} (half the sample size)"
        )
    r = np.empty(nlags + 1)
    r[0] = (x**2).sum() / n
    for k in range(1, nlags + 1):
        r[k] = (x[:-k] * x[k:]).sum() / (n - k)
    out = [1.0]
    for k in range(1, nlags + 1):
        R = r[np.abs(np.subtract.outer(np.arange(k), np.arange(k)))]
        try:
            rho = np.linalg.solve(R, r[1 : k + 1])
        except np.linalg.LinAlgError:
            rho = np.linalg.pinv(R) @ r[1 : k + 1]
        out.append(rho[-1])
    return np.array(out)


def ljung_box(x, lags):
    """``acorr_ljungbox(x, lags=[lags])``: the Ljung-Box Q statistic over lags
    ``1..lags`` and its chi-squared(``lags``) p-value.

    Defined for ``1 <= lags < len(x)``; anything else raises ``ValueError``
    (callers fall back on it). statsmodels raises for ``lags=0`` and gives
    inconsistent results for ``lags >= len(x)``."""
    x = np.asarray(x, dtype=float)
    nobs = x.shape[0]
    lags = _nonneg_int(lags, "lags")
    if not 1 <= lags < nobs:
        raise ValueError(f"ljung_box: lags must be in [1, {nobs - 1}], got {lags}")
    sacf = acf(x, lags)
    q = nobs * (nobs + 2) * np.sum(sacf[1:] ** 2 / (nobs - np.arange(1, lags + 1)))
    return float(q), float(stats.chi2.sf(q, lags))


# --------------------------------------------------------------------------
# AR / VAR by least squares
# --------------------------------------------------------------------------


def _lagged(Y, p):
    """``[1, Y_{t-1}, ..., Y_{t-p}]`` for t = p..T-1 (statsmodels' VAR layout)."""
    T = Y.shape[0]
    blocks = [np.ones((T - p, 1))]
    blocks += [Y[p - k : T - k] for k in range(1, p + 1)]
    return np.hstack(blocks)


class VARFit:
    """A VAR(p) with a constant fitted by least squares, as
    ``statsmodels.tsa.api.VAR(Y).fit(maxlags=p, ic=None, trend="c")``."""

    def __init__(self, Y, p):
        Y = np.asarray(Y, dtype=float)
        if Y.ndim != 2 or Y.shape[1] < 2:
            # statsmodels: "Only gave one variable to VAR".
            raise ValueError(
                f"a VAR needs a 2-D array with at least two columns, got shape "
                f"{Y.shape}"
            )
        p = _nonneg_int(p, "p")
        if p >= Y.shape[0]:
            raise ValueError(f"VAR order p={p} must be < the {Y.shape[0]} rows")
        self.k_ar = p
        self.endog = Y
        Z = _lagged(Y, self.k_ar)
        # As statsmodels (has_constant="raise"): a lagged column that is a
        # nonzero constant over the sample duplicates the intercept, leaving
        # the coefficients unidentified; refuse rather than return the
        # minimum-norm solution. Callers fall back on this ValueError.
        lags = Z[:, 1:]
        if lags.size:
            const = (np.ptp(lags, axis=0) == 0) & np.any(lags != 0, axis=0)
            if const.any():
                raise ValueError(
                    "VAR design has a constant lagged column (columns "
                    f"{sorted(set(np.flatnonzero(const) % Y.shape[1]))}); a "
                    "constant term cannot be added"
                )
        # statsmodels' VAR._estimate_var solves with this rcond.
        self.params = np.linalg.lstsq(Z, Y[self.k_ar :], rcond=1e-15)[0]
        self.fittedvalues = Z @ self.params
        self.resid = Y[self.k_ar :] - self.fittedvalues

    def forecast(self, steps):
        """Recursive ``steps``-ahead point forecast from the end of the data."""
        p = self.k_ar
        hist = list(self.endog[len(self.endog) - p :]) if p else []
        out = []
        for _ in range(int(steps)):
            z = np.concatenate([[1.0]] + [hist[-k] for k in range(1, p + 1)])
            y_next = z @ self.params
            out.append(y_next)
            hist.append(y_next)
        return np.array(out).reshape(int(steps), self.endog.shape[1])


def var_fit(Y, p):
    """Least-squares VAR(p) with a constant; see :class:`VARFit`."""
    return VARFit(Y, p)


class ARFit:
    """``statsmodels.tsa.ar_model.AutoReg(y, lags=p).fit()`` (constant trend,
    conditional least squares): ``fittedvalues`` (length ``T - p``),
    ``forecast(steps)`` and ``aic`` as statsmodels defines them."""

    def __init__(self, y, p):
        y = np.asarray(y, dtype=float)
        if y.ndim != 1:
            raise ValueError(f"an AR fit needs a 1-D series, got shape {y.shape}")
        p = _nonneg_int(p, "p")
        if len(y) - p < p + 1:
            # statsmodels 0.15 refuses fewer rows than regressors.
            raise ValueError(
                f"AR({p}) needs at least {2 * p + 1} observations, got {len(y)}"
            )
        self.k_ar = p
        self._y = y
        # AutoReg fits by OLS (pinv); unlike VAR it accepts a flat series.
        fit = OLSFit(y[p:], _lagged(y[:, None], p))
        self.params = fit.params
        self.fittedvalues = fit.fittedvalues
        self.resid = fit.resid

    def forecast(self, steps):
        p = self.k_ar
        hist = list(self._y[len(self._y) - p :]) if p else []
        out = []
        for _ in range(int(steps)):
            z = np.array([1.0] + [hist[-k] for k in range(1, p + 1)])
            out.append(float(z @ self.params))
            hist.append(out[-1])
        return np.array(out)

    @property
    def aic(self):
        # AutoReg: llf of the conditional Gaussian likelihood with
        # sigma2 = ssr / nobs, and k = p + 2 (the lags, constant and sigma2).
        nobs = self.resid.shape[0]
        sigma2 = float(self.resid @ self.resid) / nobs
        llf = -nobs / 2.0 * (np.log(2 * np.pi) + np.log(sigma2) + 1.0)
        return -2.0 * llf + 2.0 * (self.k_ar + 2)


def ar_fit(y, p):
    """AR(p) with a constant by conditional least squares; see :class:`ARFit`."""
    return ARFit(y, p)


# --------------------------------------------------------------------------
# Unit-root / stationarity tests
# --------------------------------------------------------------------------

# MacKinnon (1994) response-surface coefficients for the tau statistic of a
# Dickey-Fuller regression with a constant ("c"), one series (N=1), as
# tabulated in statsmodels.tsa.adfvalues.
_TAU_MAX_C = 2.74
_TAU_MIN_C = -18.83
_TAU_STAR_C = -1.61
_TAU_SMALLP_C = (2.1659, 1.4412, 0.038269)
_TAU_LARGEP_C = (1.7339, 0.93202, -0.12745, -0.010368)


def _mackinnonp_c(teststat):
    """``mackinnonp(teststat, regression="c", N=1)``."""
    if teststat > _TAU_MAX_C:
        return 1.0
    if teststat < _TAU_MIN_C:
        return 0.0
    coef = _TAU_SMALLP_C if teststat <= _TAU_STAR_C else _TAU_LARGEP_C
    return float(stats.norm.cdf(np.polynomial.polynomial.polyval(teststat, coef)))


def _adf_design(x, xdiff, lag):
    """Level x_{t-1} then the lagged differences, rows aligned to xdiff's tail."""
    nobs = len(xdiff) - lag
    cols = [x[-nobs - 1 : -1]]
    cols += [xdiff[lag - k : len(xdiff) - k] for k in range(1, lag + 1)]
    return np.column_stack(cols), xdiff[-nobs:]


def adfuller_pvalue(x):
    """p-value of ``adfuller(x, autolag="AIC")`` (constant, Schwert maximum
    lag, lag chosen by AIC on a common sample, MacKinnon p-value)."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 1:
        raise ValueError(f"adfuller_pvalue needs a 1-D series, got shape {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError("adfuller_pvalue: x has NaN or infinite values")
    if x.max() == x.min():
        raise ValueError("Invalid input, x is constant")
    nobs = x.shape[0]
    maxlag = int(np.ceil(12.0 * np.power(nobs / 100.0, 1 / 4.0)))
    maxlag = min(nobs // 2 - 1 - 1, maxlag)
    if maxlag < 0:
        raise ValueError("sample size is too short for the ADF regression")
    xdiff = np.diff(x)
    xdall, xdshort = _adf_design(x, xdiff, maxlag)
    # add_trend(..., prepend=True, has_constant="skip"): no intercept when a
    # column (a lagged difference of an arithmetic progression) is already a
    # nonzero constant; the first candidate model then has one column fewer.
    if _has_nonzero_constant(xdall):
        full = xdall
    else:
        full = np.column_stack([np.ones(len(xdshort)), xdall])
    startlag = full.shape[1] - xdall.shape[1] + 1
    best = None
    with np.errstate(divide="ignore", invalid="ignore"):
        for k in range(startlag, startlag + maxlag + 1):
            ic = OLSFit(xdshort, full[:, :k]).aic
            if best is None or (ic, k) < best:  # ties: the smaller lag
                best = (ic, k)
        usedlag = best[1] - startlag
        xdall, xdshort = _adf_design(x, xdiff, usedlag)
        design = xdall[:, : usedlag + 1]
        if not _has_nonzero_constant(design):
            design = np.column_stack([design, np.ones(len(xdshort))])
        adfstat = float(OLSFit(xdshort, design).tvalues[0])
    return _mackinnonp_c(adfstat)


def _has_nonzero_constant(X):
    """A column of ``X`` is a nonzero constant (statsmodels' skip rule)."""
    return bool(np.any((np.ptp(X, axis=0) == 0) & (X[0] != 0))) if len(X) else False


_KPSS_CRIT_C = (0.347, 0.463, 0.574, 0.739)
_KPSS_PVALS = (0.1, 0.05, 0.025, 0.01)


def kpss_pvalue(x):
    """p-value of ``kpss(x, regression="c", nlags="auto")``: level
    stationarity, Hobijn et al. (1998) automatic bandwidth, the p-value
    interpolated in the Kwiatkowski et al. (1992) table and clipped to
    [0.01, 0.1] outside it."""
    x = np.asarray(x, dtype=float)
    nobs = x.shape[0]
    resids = x - x.mean()
    # _kpss_autolag
    covlags = int(np.power(nobs, 2.0 / 9.0))
    s0 = np.sum(resids**2) / nobs
    s1 = 0.0
    for i in range(1, covlags + 1):
        prod = np.dot(resids[i:], resids[: nobs - i]) / (nobs / 2.0)
        s0 += prod
        s1 += i * prod
    s_hat = s1 / s0
    pwr = 1.0 / 3.0
    nlags = int(1.1447 * np.power(s_hat * s_hat, pwr) * np.power(nobs, pwr))
    nlags = min(nlags, nobs - 1)
    # _sigma_est_kpss
    sig = np.sum(resids**2)
    for i in range(1, nlags + 1):
        sig += 2 * np.dot(resids[i:], resids[: nobs - i]) * (1.0 - i / (nlags + 1.0))
    sig /= nobs
    eta = np.sum(resids.cumsum() ** 2) / nobs**2
    return float(np.interp(eta / sig, _KPSS_CRIT_C, _KPSS_PVALS))
