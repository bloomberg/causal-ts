# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Likelihood-based baselines for a time-varying lag (experimental).

Two models that treat the lag as part of a probabilistic model instead of a score:

* :func:`tv_distributed_lag`: the effect is regressed on *all* candidate lags of the
  cause and on its own recent history, with coefficients that follow random walks
  (Kalman filter and RTS smoother). The result is a lag-response surface with
  standard errors conditional on the fitted hyperparameters; peak and centroid lags and
  the peak frequency of each lag follow from it.
* :func:`sticky_hmm_lags`: a hidden Markov model whose states are lags (plus an optional
  "no dependence" state), with a sticky transition matrix and Gaussian emissions fitted
  by EM. It returns conditional state probabilities.

Both standardize the series and are invariant to the scale of either input. They are
comparison baselines, not tests.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import chi2

from .core import _as_1d, _prepare, _unit, _warmup

__all__ = [
    "DistributedLagResult",
    "LagHMMResult",
    "sticky_hmm_lags",
    "tv_distributed_lag",
]

UNDEFINED = -2  # path value of samples without a full lag set (warm-up rows)


@dataclass
class DistributedLagResult:
    """Output of :func:`tv_distributed_lag`.

    Attributes
    ----------
    lags : ndarray, shape (K,)
    coef, se : ndarray, shape (T, K)
        Smoothed lag coefficients and their standard errors, conditional on the fitted
        ``q`` and noise variance. The first ``warmup`` rows (no full lag set yet) are
        NaN.
    peak_path : ndarray, shape (T,)
        Lag with the largest ``|coef|`` at each time (``-2`` in the warm-up rows).
    centroid : ndarray, shape (T,)
        ``sum(lag * |coef|) / sum(|coef|)`` (NaN in the warm-up rows). With
        sign-changing responses read it together with ``coef``.
    peak_prob : ndarray, shape (T, K) or None
        Share of draws from the smoothed coefficient distribution (full covariance of
        the lag block at each time, hyperparameters fixed) in which each lag holds the
        largest ``|coef|``. It always sums to one, so it is a lag-ranking frequency,
        not evidence that an effect exists; use ``wald_p`` for that. ``None`` when
        ``n_draws=0``.
    wald_p : ndarray, shape (T,)
        Pointwise chi-square p-value of "all lag coefficients are zero at this time"
        (descriptive: smoothed, conditional on the hyperparameters).
    q, q_other, sigma2, loglik : float
        State-noise variance of the cause-lag coefficients and of the others
        (``q_other`` is 0 when the target-history and control coefficients are static),
        the noise variance, and the log-likelihood at them.
    warmup : int
    """

    lags: np.ndarray
    coef: np.ndarray
    se: np.ndarray
    peak_path: np.ndarray
    centroid: np.ndarray
    peak_prob: np.ndarray | None
    wald_p: np.ndarray
    q: float
    q_other: float
    sigma2: float
    loglik: float
    warmup: int


@dataclass
class LagHMMResult:
    """Output of :func:`sticky_hmm_lags`.

    Attributes
    ----------
    lags : ndarray, shape (K,)
    posterior : ndarray, shape (T, S)
        State probabilities given the fitted model; the columns are the lags, followed
        by a "no dependence" column when ``null_state=True``. NaN in the warm-up rows.
    viterbi_path : ndarray, shape (T,)
        Most probable state sequence (Viterbi): the lag, ``-1`` for the no-dependence
        state, ``-2`` in the warm-up rows.
    thresholded_path : ndarray, shape (T,)
        ``viterbi_path`` with every lag segment relabelled ``-1`` whose
        log-likelihood gain over the no-dependence state is below ``min_gain``. This is
        a post-hoc screen, not a calibrated test, and ``posterior`` is not updated by
        it. Equal to ``viterbi_path`` when ``null_state=False``.
    gain, sigma2 : ndarray
        Per-state coefficient and the (shared) noise variance.
    stay, loglik : float
    n_iter, n_starts : int
    warmup : int
    """

    lags: np.ndarray
    posterior: np.ndarray
    viterbi_path: np.ndarray
    thresholded_path: np.ndarray
    gain: np.ndarray
    sigma2: np.ndarray
    stay: float
    loglik: float
    n_iter: int
    n_starts: int
    warmup: int


# --------------------------------------------------------------------------- DLR


def _kalman(design: np.ndarray, y: np.ndarray, q_diag: np.ndarray, p0: float):
    """Kalman filter for a random-walk-coefficient regression, unit noise variance.

    The state-noise diagonal ``q_diag`` is relative to the observation noise, so the
    noise variance can be profiled out in closed form (every covariance scales with
    it). Returns filtered means, filtered covariances, predicted covariances, and the
    one-step residuals and variances.
    """
    n, m = design.shape
    mean = np.zeros(m)
    cov = p0 * np.eye(m)
    means = np.zeros((n, m))
    covs = np.zeros((n, m, m))
    pred = np.zeros((n, m, m))
    resid = np.zeros(n)
    svar = np.zeros(n)
    qm = np.diag(q_diag)
    for t in range(n):
        cov = cov + qm
        pred[t] = cov
        h = design[t]
        ph = cov @ h
        s = h @ ph + 1.0
        gain = ph / s
        r = y[t] - h @ mean
        mean = mean + gain * r
        cov = cov - np.outer(gain, ph)
        cov = 0.5 * (cov + cov.T)
        means[t] = mean
        covs[t] = cov
        resid[t] = r
        svar[t] = s
    return means, covs, pred, resid, svar


def _concentrated_loglik(resid: np.ndarray, svar: np.ndarray) -> tuple[float, float]:
    """Log-likelihood with the noise variance profiled out, and that variance."""
    n = len(resid)
    sigma2 = max(float(np.mean(resid**2 / svar)), 1e-12)
    ll = -0.5 * (n * np.log(2.0 * np.pi * sigma2) + np.log(svar).sum() + n)
    return float(ll), sigma2


def _horizon_score(design, y, fit, q_diag, horizon: int, k: int, n_ar: int) -> float:
    """Score of ``horizon``-step-ahead predictions made without updating the state.

    From the filtered state at every ``horizon``-th origin, the next ``horizon``
    observations are predicted with the state variance growing by ``q_diag`` per step.
    Own-lag regressors (columns ``k`` to ``k + n_ar``) that refer to times after the
    origin are replaced by the earlier forecasts, so no realized outcome after the
    origin is used; the uncertainty of those forecasts is not propagated, which
    understates the variance a little when ``n_ar > 0`` and ``horizon > 1``. The noise
    variance is profiled out, so the score is comparable across ``q``. Unlike the
    one-step marginal likelihood it rewards a ``q`` that stays honest over the stretch
    between re-estimations.
    """
    means, covs = fit[0], fit[1]
    n = len(y)
    logv, sq, count = 0.0, 0.0, 0
    for o in range(0, n - 1, horizon):
        h = min(horizon, n - 1 - o)
        m, cov = means[o], covs[o]
        preds = {}
        for step in range(1, h + 1):
            t = o + step
            x = design[t].copy()
            for j in range(1, n_ar + 1):
                if t - j > o:  # lag falls after the origin: use the forecast
                    x[k + j - 1] = preds[t - j]
            yhat = float(x @ m)
            preds[t] = yhat
            var = float(x @ cov @ x + step * (x**2 @ q_diag) + 1.0)
            logv += float(np.log(var))
            sq += (y[t] - yhat) ** 2 / var
            count += 1
    sigma2 = max(sq / count, 1e-12)
    return -0.5 * (count * np.log(2.0 * np.pi * sigma2) + logv + count)


def _rts_smoother(
    means: np.ndarray, covs: np.ndarray, pred: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Rauch-Tung-Striebel smoother for the random-walk state."""
    n, m = means.shape
    sm = means.copy()
    sc = covs.copy()
    for t in range(n - 2, -1, -1):
        gain = np.linalg.solve(pred[t + 1].T, covs[t].T).T  # P_t P_pred[t+1]^-1
        sm[t] = means[t] + gain @ (sm[t + 1] - means[t])
        sc[t] = covs[t] + gain @ (sc[t + 1] - pred[t + 1]) @ gain.T
        sc[t] = 0.5 * (sc[t] + sc[t].T)
    return sm, sc


def tv_distributed_lag(
    cause,
    effect,
    max_lag: int = 8,
    n_ar: int = 2,
    controls=None,
    q: float | None = None,
    q_grid=(0.0, 1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2),
    n_draws: int = 200,
    seed: int = 0,
    p0: float = 1.0,
    tune: str = "marginal",
    horizon: int = 50,
) -> DistributedLagResult:
    """Time-varying distributed-lag regression with a Kalman smoother.

    Models ``effect(t) = sum_k beta_k(t) cause(t-k) + sum_j a_j effect(t-j) +
    sum_c g_c controls_c(t) + noise``. The cause-lag coefficients follow random walks;
    the target-history and control coefficients follow random walks with their own
    variance, which the fit may set to zero (static). Everything is standardized first,
    so the output does not depend on the units of either series.

    Parameters
    ----------
    cause, effect : array-like, shape (T,)
    max_lag : int
        Lags ``1..max_lag`` of the cause are in the model.
    n_ar : int
        Number of own lags of the effect in the model (its history). Set 0 to omit.
    controls : array-like, shape (T, c), optional
        Already-lagged regressors (for example other discovered parents).
    q : float, optional
        State-noise variance of the cause-lag coefficients, relative to the noise
        variance. By default ``q`` is chosen from ``q_grid`` (including 0) together with
        ``q_other`` in ``{0, q}`` by the marginal likelihood of the one-step-ahead
        predictions (an empirical-Bayes criterion, not held-out prediction). The noise
        variance is profiled out exactly.
    n_draws : int
        Draws per time point for ``peak_prob``; 0 skips it (saves memory and time).
    p0 : float
        Prior variance of the initial coefficients (relative to the noise variance).
    tune : {'marginal', 'horizon'}
        How ``q`` is chosen: the one-step marginal likelihood (default), or the score
        of ``horizon``-step-ahead predictions made without updating the state, which
        penalizes a ``q`` that fits well one step ahead but drifts over a longer gap.
    horizon : int
        Prediction horizon in samples for ``tune='horizon'``.

    Returns
    -------
    DistributedLagResult

    Notes
    -----
    Memory is ``O(T m^2)`` for the filtered, predicted and smoothed covariances, with
    ``m = max_lag + n_ar + c``; for ``T = 43000`` and ``m = 34`` that is several GiB.
    Subsample or aggregate long series first.
    """
    c = _unit(_as_1d(cause, "cause") - np.mean(_as_1d(cause, "cause")))
    e = _unit(_as_1d(effect, "effect") - np.mean(_as_1d(effect, "effect")))
    n = len(c)
    if len(e) != n:
        raise ValueError("cause and effect must have the same length")
    if not 1 <= max_lag < n // 2:
        raise ValueError("need 1 <= max_lag < T / 2")
    if n_ar < 0 or n_ar >= n // 4:
        raise ValueError("n_ar must be in [0, T / 4)")
    if n_draws < 0:
        raise ValueError("n_draws must be >= 0")
    if tune not in ("marginal", "horizon"):
        raise ValueError("tune must be 'marginal' or 'horizon'")
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    if not np.isfinite(p0) or p0 <= 0:
        raise ValueError("p0 must be positive")
    grid = (q,) if q is not None else tuple(q_grid)
    if len(grid) == 0 or any((not np.isfinite(v)) or v < 0 for v in grid):
        raise ValueError("q and q_grid must be finite and non-negative")
    warm = max(max_lag, n_ar)
    cols = [c[warm - k : n - k] for k in range(1, max_lag + 1)]
    cols += [e[warm - j : n - j] for j in range(1, n_ar + 1)]
    if controls is not None:
        ctl = np.asarray(controls, dtype=float)
        ctl = ctl[:, None] if ctl.ndim == 1 else ctl
        if ctl.shape[0] != n:
            raise ValueError("controls must have one row per sample")
        if not np.isfinite(ctl).all():
            raise ValueError("controls must be finite")
        ctl = np.column_stack(
            [_unit(ctl[:, i] - ctl[:, i].mean()) for i in range(ctl.shape[1])]
        )
        cols += [ctl[warm:, i] for i in range(ctl.shape[1])]
    design = np.column_stack(cols)
    y = e[warm:]
    m, k = design.shape[1], max_lag
    if len(y) <= m:
        raise ValueError("too few samples for this many regressors")
    best = None
    for qq in grid:
        for q_other in {0.0, float(qq)}:
            q_diag = np.r_[np.full(k, float(qq)), np.full(m - k, q_other)]
            fit = _kalman(design, y, q_diag, p0)
            ll, s2 = _concentrated_loglik(fit[3], fit[4])
            crit = (
                ll
                if tune == "marginal"
                else _horizon_score(design, y, fit, q_diag, horizon, k, n_ar)
            )
            if best is None or crit > best[0]:
                best = (crit, ll, s2, float(qq), q_other, fit)
    _, ll, s2, q_used, q_other_used, (means, covs, pred, _, _) = best
    sm, sc = _rts_smoother(means, covs, pred)
    sc = sc * s2  # covariances were computed for unit noise variance
    nn = len(y)
    block = sc[:, :k, :k]
    coef = np.full((n, k), np.nan)
    se = np.full((n, k), np.nan)
    coef[warm:] = sm[:, :k]
    se[warm:] = np.sqrt(np.maximum(np.diagonal(block, axis1=1, axis2=2), 0.0))
    lags = np.arange(1, k + 1)
    mag = np.abs(sm[:, :k])
    peak = np.full(n, UNDEFINED)
    peak[warm:] = lags[mag.argmax(axis=1)]
    centroid = np.full(n, np.nan)
    centroid[warm:] = (mag * lags).sum(axis=1) / np.maximum(mag.sum(axis=1), 1e-12)
    wald = np.full(n, np.nan)
    stat = np.empty(nn)
    for t in range(nn):
        stat[t] = sm[t, :k] @ np.linalg.solve(block[t] + 1e-12 * np.eye(k), sm[t, :k])
    wald[warm:] = chi2.sf(stat, df=k)
    peak_prob = None
    if n_draws:
        rng = np.random.default_rng(seed)
        peak_prob = np.full((n, k), np.nan)
        step = max(1, int(2e6 // (n_draws * k)))  # chunk the Monte Carlo draws
        for a in range(0, nn, step):
            b = min(a + step, nn)
            cov_b = block[a:b] + 1e-10 * np.eye(k)
            chol = np.linalg.cholesky(cov_b)
            z = rng.normal(size=(b - a, n_draws, k))
            draws = sm[a:b, None, :k] + np.einsum("tij,tdj->tdi", chol, z)
            np.abs(draws, out=draws)
            top = draws.argmax(axis=2)
            for i in range(k):
                peak_prob[warm + a : warm + b, i] = (top == i).mean(axis=1)
    return DistributedLagResult(
        lags,
        coef,
        se,
        peak,
        centroid,
        peak_prob,
        wald,
        q_used,
        q_other_used,
        s2,
        ll,
        warm,
    )


# --------------------------------------------------------------------------- HMM


def _emission_loglik(
    y: np.ndarray, x: np.ndarray, gain: np.ndarray, sig2: float, null: bool
) -> np.ndarray:
    """Log N(y | gain_s * x_s, sig2) for every state; the null state has mean 0."""
    n, k = x.shape
    out = np.zeros((n, k + int(null)))
    out[:, :k] = -0.5 * (
        np.log(2 * np.pi * sig2) + (y[:, None] - x * gain[:k]) ** 2 / sig2
    )
    if null:
        out[:, k] = -0.5 * (np.log(2 * np.pi * sig2) + y**2 / sig2)
    return out


def _transition(s: int, stay: float) -> np.ndarray:
    if s == 1:
        return np.ones((1, 1))
    trans = np.full((s, s), (1.0 - stay) / (s - 1))
    np.fill_diagonal(trans, stay)
    return trans


def _forward_backward(log_b: np.ndarray, trans: np.ndarray):
    """Scaled forward-backward. Returns gamma, xi summed over time, loglik."""
    n, s = log_b.shape
    shift = log_b.max(axis=1, keepdims=True)
    b = np.exp(log_b - shift)
    alpha = np.zeros((n, s))
    scale = np.zeros(n)
    a = b[0] / s
    scale[0] = a.sum()
    alpha[0] = a / scale[0]
    for t in range(1, n):
        a = (alpha[t - 1] @ trans) * b[t]
        scale[t] = a.sum()
        alpha[t] = a / scale[t]
    beta = np.ones((n, s))
    for t in range(n - 2, -1, -1):
        beta[t] = trans @ (b[t + 1] * beta[t + 1]) / scale[t + 1]
    gamma = alpha * beta
    gamma /= gamma.sum(axis=1, keepdims=True)
    xi_sum = np.zeros((s, s))
    for t in range(n - 1):
        m = alpha[t][:, None] * trans * (b[t + 1] * beta[t + 1])[None, :] / scale[t + 1]
        xi_sum += m
    loglik = float(np.sum(np.log(scale)) + shift.sum())
    return gamma, xi_sum, loglik


def _viterbi_states(log_b: np.ndarray, trans: np.ndarray) -> np.ndarray:
    n, s = log_b.shape
    log_a = np.log(np.maximum(trans, 1e-300))
    score = log_b[0].copy()
    back = np.zeros((n, s), dtype=int)
    for t in range(1, n):
        cand = score[:, None] + log_a
        back[t] = cand.argmax(axis=0)
        score = cand.max(axis=0) + log_b[t]
    path = np.zeros(n, dtype=int)
    path[-1] = int(score.argmax())
    for t in range(n - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path


def _em(y, x, gain0, stay, learn_stay, null, n_iter, tol):
    """One EM run from the starting gains ``gain0``; returns the fitted parameters."""
    k = x.shape[1]
    s = k + int(null)
    gain = np.append(gain0, 0.0) if null else gain0.copy()
    sig2 = max(float(np.var(y)), 1e-6)
    st, prev, n_done = float(stay), -np.inf, 0
    for n_done in range(1, n_iter + 1):
        trans = _transition(s, st)
        gamma, xi_sum, loglik = _forward_backward(
            _emission_loglik(y, x, gain, sig2, null), trans
        )
        w = gamma[:, :k]
        gain[:k] = (w * x * y[:, None]).sum(axis=0) / np.maximum(
            (w * x**2).sum(axis=0), 1e-12
        )
        # one noise variance shared by all states: free per-state variances let a lag
        # state absorb a noise stretch and beat the null state on pure noise
        tot = float((w * (y[:, None] - x * gain[:k]) ** 2).sum())
        if null:
            tot += float((gamma[:, k] * y**2).sum())
        sig2 = max(tot / len(y), 1e-6)
        if learn_stay and s > 1:
            st = float(
                np.clip(np.trace(xi_sum) / max(xi_sum.sum(), 1e-12), 0.5, 0.999999)
            )
        if abs(loglik - prev) < tol * max(1.0, abs(loglik)):
            break
        prev = loglik
    return gain, sig2, st, n_done


def sticky_hmm_lags(
    cause,
    effect,
    max_lag: int = 8,
    min_lag: int = 1,
    stay: float = 0.98,
    learn_stay: bool = True,
    null_state: bool = True,
    n_iter: int = 30,
    tol: float = 1e-6,
    prewhiten: bool = True,
    min_gain: float | None = None,
    n_starts: int = 3,
    seed: int = 0,
) -> LagHMMResult:
    """Sticky hidden Markov model over lags, fitted by EM.

    State ``k`` means ``effect(t) = gain_k * cause(t - k) + noise``; with
    ``null_state=True`` one extra state says the effect does not depend on the cause at
    that time. The transition matrix keeps the current state with probability ``stay``
    and otherwise moves uniformly; ``stay`` is re-estimated when ``learn_stay`` is
    true. The gain of a lag is the same every time the lag is visited, and there are no
    target-history terms.

    The series are prewhitened with one common filter and standardized (as in
    :func:`causalts.experimental.leadlag.lag_instability`). Time points before ``max_lag`` (plus the two
    start-up samples of the prewhitening filter) have no full lag set and are not
    modelled (NaN posterior, path ``-2``).

    ``n_starts`` EM runs (the first from the per-lag least-squares gains, the others
    from randomly scaled gains) are made and the one with the highest likelihood is
    kept. ``min_gain`` (default ``3 ln T``) only defines ``thresholded_path``; see
    :class:`LagHMMResult`.
    """
    c, e, _ = _prepare(cause, effect, prewhiten)
    n = len(c)
    if not 1 <= min_lag <= max_lag < n // 2:
        raise ValueError("need 1 <= min_lag <= max_lag < T / 2")
    if not 0.5 < stay < 1.0:
        raise ValueError("stay must be in (0.5, 1)")
    if n_iter < 1 or n_starts < 1 or tol < 0:
        raise ValueError("need n_iter >= 1, n_starts >= 1 and tol >= 0")
    if min_gain is not None and (not np.isfinite(min_gain) or min_gain < 0):
        raise ValueError("min_gain must be finite and non-negative")
    lags = np.arange(min_lag, max_lag + 1)
    k = len(lags)
    s = k + int(null_state)
    warm = max_lag + _warmup(prewhiten, "pearson")  # filter start-up rows are not data
    y = e[warm:]
    x = np.column_stack([c[warm - lag : n - lag] for lag in lags])
    gain_ls = (x * y[:, None]).sum(axis=0) / np.maximum((x**2).sum(axis=0), 1e-12)
    rng = np.random.default_rng(seed)
    best = None
    for i in range(n_starts):
        g0 = gain_ls if i == 0 else gain_ls * rng.normal(1.0, 0.7, size=k)
        gain, sig2, st, n_done = _em(
            y, x, g0, stay, learn_stay, null_state, n_iter, tol
        )
        log_b = _emission_loglik(y, x, gain, sig2, null_state)
        gamma, _, loglik = _forward_backward(log_b, _transition(s, st))
        if best is None or loglik > best[0]:
            best = (loglik, gain, sig2, st, n_done, log_b, gamma)
    loglik, gain, sig2, st, n_done, log_b, gamma = best
    states = _viterbi_states(log_b, _transition(s, st))
    thr_states = states.copy()
    if null_state:
        # a free gain always beats "no dependence" by a little; relabel every
        # lag segment whose log-likelihood gain over the null is below the threshold
        thr = 3.0 * np.log(len(y)) if min_gain is None else float(min_gain)
        start = 0
        for t in range(1, len(y) + 1):
            if t == len(y) or states[t] != states[start]:
                if states[start] < k:
                    seg = slice(start, t)
                    gain_ll = log_b[seg, states[start]].sum() - log_b[seg, k].sum()
                    if gain_ll < thr:
                        thr_states[seg] = k
                start = t

    def to_lags(st_arr):
        out = np.full(n, UNDEFINED)
        out[warm:] = np.where(st_arr < k, lags[np.minimum(st_arr, k - 1)], -1)
        return out

    posterior = np.full((n, s), np.nan)
    posterior[warm:] = gamma
    return LagHMMResult(
        lags,
        posterior,
        to_lags(states),
        to_lags(thr_states),
        gain,
        np.full(s, sig2),
        st,
        loglik,
        n_done,
        n_starts,
        warm,
    )
