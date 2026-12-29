# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Additive Holt-Winters exponential smoothing, fitted by least squares.

The forecaster's univariate fallback (:func:`causalts.effects.forecast._fit_auto_ets`)
compares four exponential-smoothing models: simple (level only), additive
trend, additive damped trend, and additive trend with additive seasonality.
This module fits exactly those, without statsmodels.

The model, in the error-correction form of Hyndman et al. (2008), with level
``l``, trend ``b``, seasonal ``s`` of period ``m`` and damping ``phi``::

    yhat[t] = l[t-1] + phi * b[t-1] + s[t-m]
    l[t] = alpha * (y[t] - s[t-m]) + (1 - alpha) * (l[t-1] + phi * b[t-1])
    b[t] = beta * (l[t] - l[t-1]) + (1 - beta) * phi * b[t-1]
    s[t] = gamma * (y[t] - l[t-1] - phi * b[t-1]) + (1 - gamma) * s[t-m]

(no trend: ``b = 0``; undamped trend: ``phi = 1``; no season: ``s = 0``).
These are the recursions statsmodels' ``ExponentialSmoothing`` runs.

Fitting follows the usual practice of ETS software (R's ``forecast::ets``,
statsmodels): initial states from the heuristic of Hyndman et al. (2008,
section 2.6.1), smoothing parameters started small (``alpha = 0.5 / m``,
``beta = 0.1 alpha``, ``gamma = 0.05 (1 - alpha)``, ``phi = 0.99``), then
one local L-BFGS-B minimisation of the in-sample sum of squared one-step
errors over the smoothing parameters and the initial states jointly. The
local search from a smooth start is deliberate: the global SSE minimum is
often a degenerate, over-reactive fit (e.g. ``alpha = beta = 1``, which
extrapolates the last difference) that forecasts far worse. A held-out
comparison of the forecaster's fallback showed this happening on seasonal
series.

Parameter bounds follow statsmodels: ``0 <= alpha <= 1``,
``0 <= beta <= alpha``, ``0 <= gamma <= 1 - alpha`` (optimised as ``a``,
``beta / a``, ``gamma / (1 - a)`` in ``[0, 1]``) and ``0.8 <= phi <= 0.995``.
Hyndman et al. (2008) suggest capping ``phi`` at 0.98 instead, to keep the
damped model distinct from the undamped one; in the forecaster's held-out
comparison that cap lost about 5% on a random walk with drift and gained
nothing elsewhere, so the statsmodels bound is kept.

References
----------
Hyndman, R. J., Koehler, A. B., Ord, J. K. and Snyder, R. D. (2008).
*Forecasting with Exponential Smoothing: The State Space Approach*. Springer.
"""

from __future__ import annotations

import numbers
import operator
from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.optimize import minimize

__all__ = [
    "HoltWintersResult",
    "fit_holt_winters",
    "PHI_BOUNDS",
    "SeriesTooShortError",
    "ETSConvergenceError",
    "ETSNumericalError",
]


def _cached_njit(**options):
    """``njit(cache=True)``, or without the disk cache if none is writable."""

    def decorate(func):
        try:
            return njit(cache=True, **options)(func)
        except RuntimeError:
            return njit(**options)(func)

    return decorate


class SeriesTooShortError(ValueError):
    """The series has too few observations for the requested model."""


class ETSConvergenceError(RuntimeError):
    """The least-squares fit stopped without the optimiser reporting convergence."""


class ETSNumericalError(FloatingPointError):
    """A quantity of the fit or its forecasts is outside the floating-point range."""


def check_steps(steps, name: str = "steps") -> int:
    """``steps`` as a positive ``int``; a bool, float, string or ``steps < 1``
    raises (as statsmodels' forecasts did, instead of being truncated or
    emptied). ``name`` is the argument name used in the error message."""
    if isinstance(steps, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer, got {steps!r}")
    try:
        steps = operator.index(steps)
    except TypeError:
        raise TypeError(f"{name} must be an integer, got {steps!r}") from None
    if steps < 1:
        raise ValueError(f"{name} must be at least 1, got {steps}")
    return steps


def _require_finite(x, what: str) -> None:
    if not np.all(np.isfinite(x)):
        raise ETSNumericalError(
            f"the Holt-Winters {what} are not representable in floating point"
        )


#: A fit whose root-mean-square one-step error (on the standardised series) is
#: below this is exact: the optimiser may report a failed line search there,
#: because there is nothing left to reduce, and the fit is accepted.
_EXACT_FIT_RMS = 1e-10

#: L-BFGS-B's status for an abnormal stop (a failed line search), and the line
#: search length of the one retry after it (SciPy's default ``maxls`` is 20).
_LNSRCH_STATUS = 2
_RETRY_MAXLS = 100


#: Bounds on the damping parameter ``phi`` of the damped-trend model.
PHI_BOUNDS = (0.8, 0.995)
#: Starting value of ``phi`` for the optimiser (statsmodels' choice: inside
#: the bounds, so the first gradient step can move either way).
PHI_START = 0.99


@_cached_njit()
def _run(y, alpha, beta, gamma, phi, l0, b0, s0, m):
    """One-step forecasts and the final level, trend and seasonal buffer.

    ``s0[j]`` is the seasonal state used at time ``j`` (``0 <= j < m``); the
    returned buffer is indexed the same way, by time modulo ``m``.
    """
    n = y.shape[0]
    fitted = np.empty(n)
    level = l0
    trend = b0
    seas = s0.copy()
    for t in range(n):
        si = t % m if m > 0 else 0
        damped = phi * trend
        s_old = seas[si] if m > 0 else 0.0
        base = level + damped
        fitted[t] = base + s_old
        new_level = alpha * (y[t] - s_old) + (1.0 - alpha) * base
        trend = beta * (new_level - level) + (1.0 - beta) * damped
        if m > 0:
            seas[si] = gamma * (y[t] - base) + (1.0 - gamma) * s_old
        level = new_level
    return fitted, level, trend, seas


def _centred_ma(x: np.ndarray, m: int) -> np.ndarray:
    """Centred moving average of order ``m`` (2 x m for even ``m``); NaN at ends."""
    n = len(x)
    out = np.full(n, np.nan)
    h = m // 2
    if m % 2:
        w = np.full(m, 1.0 / m)
    else:
        w = np.full(m + 1, 1.0 / m)
        w[0] = w[-1] = 0.5 / m
    if n >= len(w):
        out[h : n - h] = np.convolve(x, w, mode="valid")
    return out


def _initial_states(y: np.ndarray, trend: bool, m: int):
    """Heuristic initial level, trend and seasonals (Hyndman et al. 2008, 2.6.1).

    Seasonals: average deviation from a centred moving average over the first
    few cycles, normalised to sum to zero. Level and trend: a straight line
    through the first ten (seasonally adjusted) values against ``1, ..., 10``,
    evaluated at 0. With a season the first moving-average value is at time
    ``m // 2``, not 0, so the start is that of time ``m // 2 - 1``; this is
    what statsmodels does, and is kept for parity with it (the held-out
    benchmark showed no difference beyond noise). Short series get the simpler
    start of Hyndman and Athanasopoulos (*Forecasting: Principles and
    Practice*): first value (or first-cycle mean) and first difference (or
    mean cycle-on-cycle change).
    """
    n = len(y)
    s0 = np.zeros(max(m, 1))
    min_obs = 10 + 2 * (m // 2)
    if n < min_obs:
        if m:
            l0 = float(np.mean(y[:m]))
            b0 = float(np.mean((y[m : 2 * m] - y[:m]) / m)) if trend else 0.0
            s0 = y[:m] - l0
        else:
            l0 = float(y[0])
            b0 = float(y[1] - y[0]) if trend else 0.0
        return l0, b0, s0
    if m:
        cycles = max(min(5, n // m), int(np.ceil(min_obs / m)))
        head = y[: cycles * m]
        ma = _centred_ma(head, m)
        dev = head - ma
        s0 = np.array([np.nanmean(dev[j::m]) for j in range(m)])
        s0 -= s0.mean()
        level_series = ma[np.isfinite(ma)][:10]
    else:
        level_series = y[:10]
    slope, intercept = np.polyfit(np.arange(1.0, 11.0), level_series, 1)
    return float(intercept), float(slope) if trend else 0.0, s0


@dataclass
class HoltWintersResult:
    """A fitted additive Holt-Winters model.

    Attributes
    ----------
    params : dict
        ``alpha``, ``beta``, ``gamma``, ``phi`` and the fitted initial states
        ``initial_level``, ``initial_trend``, ``initial_seasonal`` (``beta``
        and ``initial_trend`` are 0 without a trend, ``gamma`` is 0 and
        ``initial_seasonal`` empty without a season, ``phi`` is 1 unless
        damped).
    fittedvalues : np.ndarray
        In-sample one-step-ahead forecasts, one per observation.
    sse : float
        Sum of squared one-step errors. On series near the limits of the
        floating-point range the squared errors themselves may overflow to
        ``inf`` (or underflow to 0); the fit and its forecasts are unaffected.
    has_trend, damped : bool
        The model's trend and damping (``has_trend``, not ``trend``: the
        statsmodels results this replaces had a ``trend`` array of states).
    seasonal_period : int or None
        The seasonal period, or None.
    """

    params: dict
    fittedvalues: np.ndarray
    sse: float
    has_trend: bool
    damped: bool
    seasonal_period: int | None
    # Final states of the standardised series z = (y - _center) / _scale.
    _zlevel: float
    _ztrend: float
    _zseasonal: np.ndarray
    _center: float
    _scale: float
    _nobs: int

    @property
    def _level(self) -> float:
        return self._center + self._scale * self._zlevel

    @property
    def _trend(self) -> float:
        return self._scale * self._ztrend

    @property
    def _seasonal(self) -> np.ndarray:
        with np.errstate(over="ignore", invalid="ignore"):
            return self._scale * self._zseasonal

    def forecast(self, steps: int) -> np.ndarray:
        """Forecasts for the ``steps`` periods after the sample.

        ``steps`` must be a positive integer. Raises :class:`ETSNumericalError`
        if a forecast is outside the floating-point range.
        """
        h = np.arange(1, check_steps(steps) + 1)
        phi = self.params["phi"]
        if not self.has_trend:
            damp = np.zeros(len(h))
        elif phi == 1.0:
            damp = h.astype(float)
        else:
            damp = np.cumsum(phi**h)
        out = self._zlevel + damp * self._ztrend
        m = self.seasonal_period
        if m:
            out = out + self._zseasonal[(self._nobs + h - 1) % m]
        with np.errstate(over="ignore", invalid="ignore"):
            out = self._center + self._scale * out
        _require_finite(out, "forecasts")
        return out


def _unpack(theta, trend, damped, m):
    """Smoothing parameters and initial states from the optimiser's vector."""
    a = theta[0]
    i = 1
    beta = gamma = 0.0
    phi = 1.0
    if trend:
        beta = a * theta[i]
        i += 1
    if m:
        gamma = (1.0 - a) * theta[i]
        i += 1
    if damped:
        phi = theta[i]
        i += 1
    l0 = theta[i]
    i += 1
    b0 = 0.0
    if trend:
        b0 = theta[i]
        i += 1
    s0 = np.ascontiguousarray(theta[i:]) if m else np.zeros(1)
    return a, beta, gamma, phi, l0, b0, s0


def fit_holt_winters(
    y,
    trend: bool = False,
    damped: bool = False,
    seasonal_period: int | None = None,
) -> HoltWintersResult:
    """Fit an additive Holt-Winters model by least squares.

    Parameters
    ----------
    y : array_like
        A finite 1-D series.
    trend : bool
        Include an additive trend.
    damped : bool
        Damp the trend (requires ``trend``).
    seasonal_period : int or None
        Period of an additive seasonal component, or None for none. Needs at
        least two full periods of data. A non-integral value is refused (an
        integral float such as ``12.0`` is accepted).

    Returns
    -------
    HoltWintersResult

    Raises
    ------
    ValueError
        On non-finite input, an invalid configuration, or fewer than two
        observations (two seasonal periods with a season)
        (:class:`SeriesTooShortError`).
    ETSConvergenceError
        If the optimiser stops without reporting convergence (an exact fit,
        where it has nothing left to reduce, is accepted; a failed line search
        is retried once with a longer one first). The fit is refused
        rather than returned with a warning: an iterate that merely improved on
        the start is not a least-squares fit, and the forecaster, the one
        caller, skips the candidate and counts the failure.
    ETSNumericalError
        If the series' location or spread, or the fitted values, states or
        sum of squared errors of the standardised fit, are not representable
        in floating point (e.g. a series with values near +-1e308 whose
        fitted values overflow).
    """
    y = np.ascontiguousarray(y, dtype=float)
    if y.ndim != 1:
        raise ValueError("y must be one-dimensional")
    if not np.isfinite(y).all():
        raise ValueError("y must be finite")
    if damped and not trend:
        raise ValueError("a damped model needs trend=True")
    if seasonal_period is not None and not (
        isinstance(seasonal_period, numbers.Real)
        and not isinstance(seasonal_period, (bool, np.bool_))
        and float(seasonal_period).is_integer()
    ):
        raise ValueError(f"seasonal_period must be an integer, got {seasonal_period!r}")
    m = 0 if seasonal_period is None else int(seasonal_period)
    if seasonal_period is not None and m < 2:
        raise ValueError("seasonal_period must be at least 2")
    n = len(y)
    # statsmodels' minimum lengths: two observations, or two full seasonal
    # periods. Fewer observations than parameters is allowed (the forecaster
    # fits its candidates on short training splits, and statsmodels did too);
    # such a fit is typically exact and is accepted as one.
    if n < max(2, 2 * m):
        raise SeriesTooShortError(
            f"{n} observations are too few for this model (it needs at least "
            + (f"two periods of {m}" if m else "2")
            + ")"
        )

    # Fit on a standardised copy: the additive model is affine-equivariant, and
    # L-BFGS-B's absolute gradient tolerance would otherwise stop at the start on
    # small-scale series (returns, spreads) before fitting anything. Location and
    # spread are taken after dividing by max |y|, so neither overflows (|y| near
    # 1e308) nor underflows (a variance below 1e-308) on extreme scales.
    amax = float(np.max(np.abs(y)))
    if amax == 0.0:
        center, scale, z = 0.0, 1.0, y.copy()
    else:
        u = y / amax
        u_center = float(u.mean())
        u_spread = float(u.std())
        center = amax * u_center
        if u_spread > 0.0:
            scale = amax * u_spread
            z = (u - u_center) / u_spread
        else:  # constant series
            scale = amax
            z = u - u_center
    _require_finite([center], "location")
    if not (np.isfinite(scale) and scale > 0.0):
        raise ETSNumericalError(
            "the spread of y is not representable in floating point"
        )
    _require_finite(z, "standardised data")

    l0, b0, s0 = _initial_states(z, trend, m)
    a0 = 0.5 / max(m, 1)
    start = [a0] + [0.1] * int(trend) + [0.05] * int(m > 0)
    bounds = [(0.0, 1.0)] * len(start)
    if damped:
        start.append(PHI_START)
        bounds.append(PHI_BOUNDS)
    start += [l0] + [b0] * int(trend) + (list(s0) if m else [])
    bounds += [(None, None)] * (len(start) - len(bounds))

    def sse(theta):
        alpha, beta, gamma, phi, lv, tr, se = _unpack(theta, trend, damped, m)
        fitted = _run(z, alpha, beta, gamma, phi, lv, tr, se, m)[0]
        val = float(np.sum((z - fitted) ** 2))
        return val if np.isfinite(val) else np.inf

    start = np.array(start, dtype=float)
    _require_finite(start, "initial states")
    # The gradient is by finite differences, which SciPy counts against maxfun
    # (len(start) + 1 evaluations a step): scale the budget so long seasonal
    # periods (m up to 200, over 200 parameters) are not cut off at the default
    # 15000 and then refused as unconverged.
    maxfun = max(15000, 500 * (len(start) + 1))
    res = minimize(
        sse, start, method="L-BFGS-B", bounds=bounds, options={"maxfun": maxfun}
    )
    if res.status == _LNSRCH_STATUS and np.isfinite(res.x).all():
        # A failed line search, typically with a parameter on its bound: restart
        # from where it stopped with a longer line search, which then usually
        # reports convergence at the same objective.
        res = minimize(
            sse,
            res.x,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxfun": maxfun, "maxls": _RETRY_MAXLS},
        )
    exact = np.isfinite(res.fun) and res.fun <= n * _EXACT_FIT_RMS**2
    if not (res.success or exact):
        raise ETSConvergenceError(
            f"the Holt-Winters fit did not converge (status {res.status}: "
            f"{res.message})"
        )
    ok = np.isfinite(res.fun) and np.isfinite(res.x).all()
    theta = res.x if ok and res.fun <= sse(start) else start
    alpha, beta, gamma, phi, l0, b0, s0 = _unpack(theta, trend, damped, m)
    fz, level, last_trend, seas = _run(z, alpha, beta, gamma, phi, l0, b0, s0, m)
    sse_z = float(np.sum((z - fz) ** 2))
    _require_finite([sse_z], "sum of squared errors")
    _require_finite(fz, "fitted values")
    _require_finite([level, last_trend, *seas], "final states")
    # Back to the data's units (states only; the smoothing parameters and phi
    # are scale-free).
    with np.errstate(over="ignore", invalid="ignore"):
        fitted = center + scale * fz
        init = np.array([center + scale * l0, scale * b0, *(scale * s0)])
        sse_y = (scale * np.sqrt(sse_z)) ** 2  # no inf * 0 for an exact fit
    _require_finite(fitted, "fitted values")
    _require_finite(init, "initial states")
    params = {
        "alpha": float(alpha),
        "beta": float(beta),
        "gamma": float(gamma),
        "phi": float(phi),
        "initial_level": float(init[0]),
        "initial_trend": float(init[1]),
        "initial_seasonal": init[2:].copy() if m else np.zeros(0),
    }
    result = HoltWintersResult(
        params=params,
        fittedvalues=fitted,
        sse=float(sse_y),
        has_trend=bool(trend),
        damped=bool(damped),
        seasonal_period=m or None,
        _zlevel=float(level),
        _ztrend=float(last_trend),
        _zseasonal=seas if m else np.zeros(0),
        _center=center,
        _scale=scale,
        _nobs=n,
    )
    _require_finite([result._level, result._trend, *result._seasonal], "final states")
    return result
