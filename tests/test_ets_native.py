# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for the in-house additive Holt-Winters fit (``causalts.utils._ets``)."""

import warnings

import numpy as np
import pytest

from causalts.utils import _ets
from causalts.utils._ets import (
    PHI_BOUNDS,
    ETSConvergenceError,
    ETSNumericalError,
    _run,
    fit_holt_winters,
)

CONFIGS = {
    "ses": {},
    "trend": {"trend": True},
    "damped": {"trend": True, "damped": True},
    "seasonal": {"trend": True, "seasonal_period": 4},
}


def _reference(y, alpha, beta, gamma, phi, l0, b0, s0):
    """The textbook recursion, written out longhand."""
    level, trend, seas = l0, b0, list(s0)
    m = len(seas)
    fitted = []
    for t, yt in enumerate(y):
        s = seas[t % m] if m else 0.0
        fitted.append(level + phi * trend + s)
        new_level = alpha * (yt - s) + (1 - alpha) * (level + phi * trend)
        new_trend = beta * (new_level - level) + (1 - beta) * phi * trend
        if m:
            seas[t % m] = gamma * (yt - level - phi * trend) + (1 - gamma) * s
        level, trend = new_level, new_trend
    return np.array(fitted), level, trend, np.array(seas)


Y = np.array([3.0, 5.0, 4.0, 6.0, 7.0, 6.5])


def test_ses_recursion_by_hand():
    # alpha = 0.5, l0 = 2: yhat = 2, 2.5, 3.75, 3.875, 4.9375, 5.96875
    fitted, level, _, _ = _run(Y, 0.5, 0.0, 0.0, 1.0, 2.0, 0.0, np.zeros(1), 0)
    np.testing.assert_allclose(fitted, [2, 2.5, 3.75, 3.875, 4.9375, 5.96875])
    assert level == pytest.approx(0.5 * 6.5 + 0.5 * 5.96875)


def test_trend_recursion_by_hand():
    # alpha = 0.5, beta = 0.5, l0 = 2, b0 = 1:
    # t=0: yhat = 3, l = 3, b = 1;  t=1: yhat = 4, l = 4.5, b = 1.25
    # t=2: yhat = 5.75, l = 4.875, b = 0.8125
    fitted, _, _, _ = _run(Y[:3], 0.5, 0.5, 0.0, 1.0, 2.0, 1.0, np.zeros(1), 0)
    np.testing.assert_allclose(fitted, [3.0, 4.0, 5.75])


def test_damped_recursion_by_hand():
    # alpha = 0.5, beta = 0.5, phi = 0.9, l0 = 2, b0 = 1:
    # t=0: yhat = 2.9, l = 2.95, b = 0.5 * 0.95 + 0.5 * 0.9 = 0.925
    # t=1: yhat = 2.95 + 0.8325 = 3.7825, l = 0.5 * 5 + 0.5 * 3.7825 = 4.39125
    fitted, level, trend, _ = _run(Y[:2], 0.5, 0.5, 0.0, 0.9, 2.0, 1.0, np.zeros(1), 0)
    np.testing.assert_allclose(fitted, [2.9, 3.7825])
    assert level == pytest.approx(4.39125)
    assert trend == pytest.approx(0.5 * (4.39125 - 2.95) + 0.5 * 0.9 * 0.925)


def test_seasonal_recursion_by_hand():
    # alpha = beta = gamma = 0.5, l0 = 2, b0 = 0, s0 = (1, -1):
    # t=0: yhat = 3, l = 0.5 * 2 + 0.5 * 2 = 2, b = 0, s[0] = 0.5 * 1 + 0.5 = 1
    # t=1: yhat = 1, l = 0.5 * 6 + 0.5 * 2 = 4, b = 1, s[1] = 0.5 * 3 - 0.5 = 1
    # t=2: yhat = 4 + 1 + 1 = 6
    s0 = np.array([1.0, -1.0])
    fitted, _, _, seas = _run(Y[:3], 0.5, 0.5, 0.5, 1.0, 2.0, 0.0, s0, 2)
    np.testing.assert_allclose(fitted, [3.0, 1.0, 6.0])
    assert s0.tolist() == [1.0, -1.0]  # the caller's array is not modified


@pytest.mark.parametrize("name", list(CONFIGS))
def test_kernels_match_the_reference_recursion(name):
    cfg = CONFIGS[name]
    rng = np.random.default_rng(1)
    y = rng.normal(size=20).cumsum()
    m = cfg.get("seasonal_period", 0)
    trend = cfg.get("trend", False)
    alpha, beta = 0.4, (0.2 if trend else 0.0)
    gamma = 0.3 if m else 0.0
    phi = 0.9 if cfg.get("damped") else 1.0
    x0 = rng.normal(size=1 + int(trend) + m)
    l0, b0 = x0[0], (x0[1] if trend else 0.0)
    s0 = x0[1 + int(trend) :] if m else np.zeros(1)
    ref = _reference(y, alpha, beta, gamma, phi, l0, b0, s0 if m else [])
    got = _run(y, alpha, beta, gamma, phi, l0, b0, s0, m)
    np.testing.assert_allclose(got[0], ref[0])
    assert got[1] == pytest.approx(ref[1]) and got[2] == pytest.approx(ref[2])


def test_noiseless_linear_trend_is_recovered():
    y = 2.0 + 0.5 * np.arange(60.0)
    res = fit_holt_winters(y, trend=True)
    np.testing.assert_allclose(res.forecast(10), 2.0 + 0.5 * np.arange(60, 70))
    np.testing.assert_allclose(res.fittedvalues, y, atol=1e-8)
    assert res.sse < 1e-12


def test_noiseless_seasonal_series_is_recovered():
    pattern = np.array([1.0, 4.0, -2.0, 0.5, 3.0, -6.5])
    t = np.arange(72)
    y = 10.0 + 0.2 * t + pattern[t % 6]
    res = fit_holt_winters(y, trend=True, seasonal_period=6)
    t_new = np.arange(72, 90)
    # The heuristic start is off by the moving average's offset (as in
    # statsmodels), so L-BFGS-B ends near, not at, the exact fit.
    np.testing.assert_allclose(
        res.forecast(18), 10.0 + 0.2 * t_new + pattern[t_new % 6], rtol=1e-5
    )
    # The heuristic seasonals sum to zero; the fitted ones are free (the level
    # absorbs any offset), as in statsmodels.
    assert _ets._initial_states(y, True, 6)[2].sum() == pytest.approx(0.0, abs=1e-9)


def test_constant_series_forecasts_the_constant():
    res = fit_holt_winters(np.full(30, 4.2))
    np.testing.assert_allclose(res.forecast(5), 4.2)


def test_damped_forecast_converges():
    rng = np.random.default_rng(3)
    y = np.cumsum(1.0 + rng.normal(size=80))
    res = fit_holt_winters(y, trend=True, damped=True)
    p = res.params
    fc = res.forecast(10000)
    limit = res._level + res._trend * p["phi"] / (1 - p["phi"])
    assert fc[-1] == pytest.approx(limit, rel=1e-6)


@pytest.mark.parametrize("name", list(CONFIGS))
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_fitted_parameters_respect_bounds(name, seed):
    cfg = dict(CONFIGS[name])
    if "seasonal_period" in cfg:
        cfg["seasonal_period"] = 12
    rng = np.random.default_rng(seed)
    t = np.arange(120)
    y = 0.05 * t + np.sin(2 * np.pi * t / 12) + rng.normal(size=120).cumsum() * 0.3
    res = fit_holt_winters(y, **cfg)
    p = res.params
    assert 0.0 <= p["alpha"] <= 1.0
    assert 0.0 <= p["beta"] <= p["alpha"] + 1e-12
    assert 0.0 <= p["gamma"] <= 1.0 - p["alpha"] + 1e-12
    if cfg.get("damped"):
        assert PHI_BOUNDS[0] <= p["phi"] <= PHI_BOUNDS[1]
    else:
        assert p["phi"] == 1.0
    if not cfg.get("trend"):
        assert p["beta"] == 0.0 and p["initial_trend"] == 0.0
    assert res.fittedvalues.shape == (120,)
    assert res.sse == pytest.approx(np.sum((y - res.fittedvalues) ** 2))
    assert np.isfinite(res.forecast(24)).all()


def test_invalid_input_raises():
    with pytest.raises(ValueError, match="finite"):
        fit_holt_winters(np.array([1.0, np.nan, 2.0, 3.0]))
    with pytest.raises(ValueError, match="damped"):
        fit_holt_winters(np.arange(20.0), damped=True)
    with pytest.raises(ValueError, match="too few"):
        fit_holt_winters(np.arange(20.0), trend=True, seasonal_period=12)
    with pytest.raises(ValueError, match="too few"):
        fit_holt_winters(np.array([1.0]))
    with pytest.raises(ValueError, match="too few"):
        fit_holt_winters(np.arange(7.0), trend=True, seasonal_period=4)
    with pytest.raises(ValueError, match="at least 2"):
        fit_holt_winters(np.arange(20.0), seasonal_period=1)


def _series():
    rng = np.random.default_rng(7)
    t = np.arange(150)
    return {
        "random_walk": np.cumsum(rng.normal(size=150)),
        "trend_ar": 0.1 * t + rng.normal(size=150),
        "seasonal": 0.05 * t + 3 * np.sin(2 * np.pi * t / 12) + rng.normal(size=150),
    }


@pytest.mark.parametrize("name", list(CONFIGS))
def test_sse_no_worse_than_statsmodels(name):
    sm = pytest.importorskip("statsmodels.tsa.holtwinters")
    cfg = dict(CONFIGS[name])
    sm_cfg = {"trend": "add" if cfg.get("trend") else None}
    if cfg.get("trend"):
        sm_cfg["damped_trend"] = bool(cfg.get("damped"))
    if "seasonal_period" in cfg:
        cfg["seasonal_period"] = 12
        sm_cfg.update(seasonal="add", seasonal_periods=12)
    if cfg.get("damped"):
        # Same damping range as ours, so the two optimise the same model.
        sm_cfg["bounds"] = {"damping_trend": PHI_BOUNDS}
    for y in _series().values():
        ours = fit_holt_winters(y, **cfg).sse
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            theirs = sm.ExponentialSmoothing(y, **sm_cfg).fit(
                optimized=True, use_brute=False
            )
        assert ours <= theirs.sse * 1.01 + 1e-8


@pytest.mark.parametrize(
    "cfg",
    [
        {},
        {"trend": True},
        {"trend": True, "damped": True},
        {"trend": True, "seasonal_period": 12},
    ],
)
def test_fit_is_scale_invariant(cfg):
    """Small-scale series (returns, spreads) are fitted like large ones: same
    smoothing parameters, forecasts scaled by the same affine map."""
    rng = np.random.default_rng(3)
    n = 120
    y = np.cumsum(0.3 + rng.normal(size=n)) + 3 * np.sin(np.arange(n) * 2 * np.pi / 12)
    ref = fit_holt_winters(y, **cfg)
    for s in (1e-5, 1e4):
        r = fit_holt_winters(s * y + 2.0, **cfg)
        for k in ("alpha", "beta", "gamma", "phi"):
            assert r.params[k] == pytest.approx(ref.params[k], abs=1e-6), (s, k)
        np.testing.assert_allclose(
            (r.forecast(6) - 2.0) / s, ref.forecast(6), rtol=1e-6, atol=1e-6
        )


def _failing_minimize(monkeypatch):
    """L-BFGS-B stand-in that improves on the start but reports failure."""
    real = _ets.minimize

    def fake(fun, x0, **kw):
        res = real(fun, x0, **kw)
        if "maxls" not in kw["options"]:  # not the retry, which starts at the end
            assert np.isfinite(res.fun) and res.fun < fun(x0)
        assert np.isfinite(res.x).all()
        res.success, res.status = False, 2
        res.message = "ABNORMAL_TERMINATION_IN_LNSRCH"
        return res

    monkeypatch.setattr(_ets, "minimize", fake)


@pytest.mark.parametrize("name", list(CONFIGS))
def test_unconverged_fit_raises(monkeypatch, name):
    _failing_minimize(monkeypatch)
    rng = np.random.default_rng(0)
    y = np.cumsum(rng.normal(size=80)) + np.sin(np.arange(80) * np.pi / 2)
    with pytest.raises(ETSConvergenceError, match="did not converge"):
        fit_holt_winters(y, **CONFIGS[name])


def test_long_seasonal_period_converges():
    """m=200 with trend (204 parameters) ran out of L-BFGS-B's default 15000
    evaluations, finite-difference gradients included, and was refused."""
    rng = np.random.default_rng(0)
    m, t = 200, np.arange(600)
    y = 0.01 * t + np.sin(2 * np.pi * t / m) + 0.3 * rng.standard_normal(600)
    res = fit_holt_winters(y, trend=True, seasonal_period=m)
    assert np.isfinite(res.forecast(m)).all()


def test_exact_fit_is_accepted_without_reported_convergence(monkeypatch):
    # A noiseless series is fitted exactly from the start; L-BFGS-B then reports
    # a failed line search, which is not a convergence failure.
    real = _ets.minimize

    def fake(fun, x0, **kw):
        res = real(fun, x0, **kw)
        res.success, res.status = False, 2
        return res

    monkeypatch.setattr(_ets, "minimize", fake)
    t = np.arange(48)
    y = 1.0 + np.array([2.0, -1.0, 0.5, -1.5])[t % 4]  # flat: the start is exact
    res = fit_holt_winters(y, trend=True, seasonal_period=4)
    assert res.sse < 1e-12


def _scaled_series():
    rng = np.random.default_rng(3)
    n = 60
    return np.cumsum(0.3 + rng.normal(size=n)) + 3 * np.sin(np.arange(n) * np.pi / 2)


@pytest.mark.parametrize("name", list(CONFIGS))
@pytest.mark.parametrize("s", [1e200, 1e-200, 1.7e308])
def test_extreme_scales_are_fitted_scale_equivariantly(name, s):
    """Location and spread are computed without overflow (|y| near 1e308) or
    underflow (variance below the float range); the fit is that of the series
    at unit scale, multiplied by ``s``."""
    cfg = CONFIGS[name]
    y = _scaled_series()
    y = y / np.abs(y).max()
    ref = fit_holt_winters(y, **cfg)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r = fit_holt_winters(s * y, **cfg)
        fc = r.forecast(4)
    assert np.isfinite(fc).all() and np.isfinite(r.fittedvalues).all()
    for k in ("alpha", "beta", "gamma", "phi"):
        assert r.params[k] == pytest.approx(ref.params[k], abs=1e-6), k
    np.testing.assert_allclose(fc / s, ref.forecast(4), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(
        r.fittedvalues / s, ref.fittedvalues, rtol=1e-6, atol=1e-6
    )


@pytest.mark.parametrize("name", list(CONFIGS))
def test_alternating_max_magnitude_series(name):
    # y = +-1e308: y.mean() is fine but y.std() overflowed, giving NaN states.
    cfg = CONFIGS[name]
    y = np.array([1e308, -1e308] * 10)
    ref = fit_holt_winters(y / 1e308, **cfg)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r = fit_holt_winters(y, **cfg)
    assert np.isfinite(r.fittedvalues).all()
    assert np.isfinite([r._level, r._trend, *r._seasonal]).all()
    np.testing.assert_allclose(
        r.forecast(4) / 1e308, ref.forecast(4), rtol=1e-6, atol=1e-6
    )


def test_tiny_scale_is_not_treated_as_constant():
    # y = 1e-200 * x: the variance (1e-400) underflowed to 0 and the fit ran on
    # the raw series with scale 1, where L-BFGS-B stops at the start.
    y = 1e-200 * (2.0 + 0.5 * np.arange(60.0))
    res = fit_holt_winters(y, trend=True)
    np.testing.assert_allclose(
        res.forecast(3) / 1e-200, 2.0 + 0.5 * np.arange(60, 63), rtol=1e-8
    )


def test_unrepresentable_results_raise():
    # Forecasts of a trend ending at the top of the float range overflow.
    res = fit_holt_winters(np.linspace(0.0, 1.7e308, 60), trend=True)
    with pytest.raises(ETSNumericalError, match="forecasts"):
        res.forecast(12)
    # So do the fitted values of a seasonal fit to a step from -max to +max.
    y = np.r_[[-1.7e308] * 30, [1.7e308] * 30]
    with pytest.raises(ETSNumericalError, match="fitted values"):
        fit_holt_winters(y, trend=True, seasonal_period=4)


@pytest.mark.parametrize("m", [4, 5, 7, 12])
@pytest.mark.parametrize("trend", [False, True])
def test_initial_states_match_statsmodels_heuristic(m, trend):
    init = pytest.importorskip("statsmodels.tsa.exponential_smoothing.initialization")
    rng = np.random.default_rng(m)
    t = np.arange(10 * m)
    y = 0.7 * t + 3.0 * np.sin(2 * np.pi * t / m) + rng.normal(size=t.size)
    l0, b0, s0 = _ets._initial_states(y, trend, m)
    ref = init._initialization_heuristic(y, "add" if trend else None, "add", m)
    assert l0 == pytest.approx(ref[0], rel=1e-12)
    assert b0 == pytest.approx(ref[1] if trend else 0.0, rel=1e-12, abs=1e-12)
    np.testing.assert_allclose(s0, ref[2], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("m", [5, 6, 7, 12])
def test_sloped_seasonal_series_is_recovered(m):
    """A steep trend plus a season, odd and even periods: the heuristic start
    is off by the moving average's offset times the slope (as in statsmodels),
    and the fit still recovers the noiseless series."""
    rng = np.random.default_rng(m)
    pattern = rng.normal(size=m)
    pattern -= pattern.mean()
    t = np.arange(8 * m)
    y = 5.0 + 1.5 * t + pattern[t % m]
    res = fit_holt_winters(y, trend=True, seasonal_period=m)
    t_new = np.arange(t.size, t.size + 2 * m)
    np.testing.assert_allclose(
        res.forecast(2 * m), 5.0 + 1.5 * t_new + pattern[t_new % m], rtol=1e-5
    )
    assert res.sse < 1e-9 * np.sum((y - y.mean()) ** 2)


def test_damped_fit_starts_inside_the_phi_bounds(monkeypatch):
    starts = []
    real = _ets.minimize

    def spy(fun, x0, **kw):
        starts.append(np.array(x0))
        return real(fun, x0, **kw)

    monkeypatch.setattr(_ets, "minimize", spy)
    fit_holt_winters(np.cumsum(np.ones(40)) + np.sin(np.arange(40)), True, True)
    assert starts[0][2] == _ets.PHI_START == 0.99
    assert PHI_BOUNDS[0] < starts[0][2] < PHI_BOUNDS[1]


@pytest.mark.parametrize("period", [12.5, 4.0001, True, "12"])
def test_non_integral_seasonal_period_is_refused(period):
    with pytest.raises(ValueError, match="must be an integer"):
        fit_holt_winters(np.arange(60.0), trend=True, seasonal_period=period)


@pytest.mark.parametrize("period", [12.0, np.int64(12), np.float32(12.0)])
def test_integral_seasonal_period_types_are_accepted(period):
    y = np.sin(np.arange(60.0) * np.pi / 6) + 0.1 * np.arange(60.0)
    res = fit_holt_winters(y, trend=True, seasonal_period=period)
    assert res.seasonal_period == 12 and type(res.seasonal_period) is int


@pytest.mark.parametrize("name", list(CONFIGS))
def test_statsmodels_minimum_lengths_are_fitted(name):
    """statsmodels fitted every candidate on two observations (two seasonal
    periods with a season); the forecaster fits its candidates on training
    splits that short, and lost them all when more were required."""
    cfg = CONFIGS[name]
    n = 2 * cfg.get("seasonal_period", 1)
    y = np.array([3.0, 5.0, 4.0, 6.5, 6.0, 7.5, 7.0, 8.0])[:n]
    res = fit_holt_winters(y, **cfg)
    assert res.fittedvalues.shape == (n,)
    assert np.isfinite(res.forecast(5)).all()


def test_failed_line_search_is_retried(monkeypatch):
    """A failed line search (status 2) is retried from where it stopped with a
    longer line search before the fit is refused."""
    real = _ets.minimize
    calls = []

    def first_fails(fun, x0, **kw):
        res = real(fun, x0, **kw)
        calls.append(kw["options"].get("maxls"))
        if len(calls) == 1:
            res.success, res.status = False, 2
            res.message = "ABNORMAL"
        return res

    monkeypatch.setattr(_ets, "minimize", first_fails)
    rng = np.random.default_rng(0)
    y = np.cumsum(rng.normal(size=80)) + np.sin(np.arange(80) * np.pi / 2)
    res = fit_holt_winters(y, trend=True, seasonal_period=4)
    assert calls == [None, _ets._RETRY_MAXLS]
    assert np.isfinite(res.forecast(8)).all()


def test_natural_failed_line_search_converges_on_retry(monkeypatch):
    """This seasonal series stopped with L-BFGS-B status 2 (alpha on its bound)
    at the default line search length (SciPy 1.17.1 on macOS arm64), and was
    refused although a longer line search converges at the same objective.

    Whether the first search fails depends on the SciPy/BLAS build, so the test
    skips where it converges directly; the retry itself is pinned on every
    platform by test_failed_line_search_is_retried."""
    real = _ets.minimize
    statuses = []

    def spy(fun, x0, **kw):
        res = real(fun, x0, **kw)
        statuses.append((kw["options"].get("maxls"), res.status))
        return res

    monkeypatch.setattr(_ets, "minimize", spy)
    t = np.arange(120)
    rng = np.random.default_rng(924)
    y = 2 * np.sin(2 * np.pi * t / 12) + 0.03 * t + 0.5 * rng.normal(size=120)
    res = fit_holt_winters(y, trend=True, seasonal_period=12)
    if statuses[0][1] != 2:
        pytest.skip("the first line search converges on this SciPy build")
    assert statuses == [(None, 2), (_ets._RETRY_MAXLS, 0)]
    assert np.isfinite(res.forecast(12)).all()


@pytest.mark.parametrize("name", ["seasonal", "damped"])
def test_forecasts_continue_the_recursion_beyond_one_period(name):
    """An h-step forecast is the recursion run on with zero errors. With an
    adaptive season (gamma near 1) this checks horizons m and 2m, where
    statsmodels 0.14 used a stale seasonal value; the in-house forecast is the
    textbook one and differs from statsmodels' there."""
    cfg = CONFIGS[name]
    m = 4
    rng = np.random.default_rng(0)
    phase = np.cumsum(rng.normal(0, 0.8, size=(20, m)), axis=0).ravel()
    y = phase + 0.1 * rng.normal(size=20 * m) + 0.05 * np.arange(20 * m)
    res = fit_holt_winters(y, **cfg)
    p = res.params
    if name == "seasonal":
        assert p["gamma"] > 0.5
    fc = res.forecast(2 * m + 1)
    s0 = p["initial_seasonal"]
    fitted = _reference(
        np.concatenate([y, fc]),
        p["alpha"],
        p["beta"],
        p["gamma"],
        p["phi"],
        p["initial_level"],
        p["initial_trend"],
        s0,
    )[0]
    np.testing.assert_allclose(fitted[len(y) :], fc, rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize("steps", [0, -1, 1.5, "3", True, np.True_])
def test_forecast_steps_must_be_a_positive_integer(steps):
    res = fit_holt_winters(Y)
    with pytest.raises((TypeError, ValueError), match="steps must"):
        res.forecast(steps)


def test_result_has_trend_not_trend():
    # statsmodels' results had `trend` as the array of trend states; a bool
    # under that name would read as one without an error.
    res = fit_holt_winters(Y, trend=True)
    assert res.has_trend is True
    assert not hasattr(res, "trend")
    assert res.forecast(np.int64(2)).shape == (2,)
