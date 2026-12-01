# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Lag-evidence primitives for per-edge delay estimation.

Given a (cause, effect) pair, estimate the best constant lag and test whether the
delay is constant. All statistics are correlation based, so they are invariant to the
scale of either series.

The drift test compares the evidence of a switching-delay path (Viterbi over lags with
a switching penalty) against the best constant lag. Its null keeps a *time-varying*
gain at the constant lag and flips the signs of residual blocks (dependent wild
bootstrap). Plain residual shifts or block resampling are miscalibrated when the
coupling strength changes over time, because low-signal stretches make the path hop
between lags.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "prewhiten_same",
    "lag_evidence",
    "viterbi_path",
    "switching_gain",
    "best_lag",
    "lag_instability",
    "LagInstabilityResult",
]


def _as_1d(x, name: str) -> np.ndarray:
    a = np.asarray(x, dtype=float)
    if a.ndim > 2 or (a.ndim == 2 and min(a.shape) != 1):
        raise ValueError(
            f"{name} must be a single series (1-D, or one column); got shape {a.shape}"
        )
    a = a.ravel()
    if a.size < 20:
        raise ValueError(f"{name} must be a 1-D series with at least 20 samples")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} contains NaN or Inf; impute or drop them first")
    return a


def _int_arg(name: str, value, low: int = 0) -> int:
    """An integer option >= ``low``; floats such as 1.9 are rejected, not truncated."""
    if isinstance(value, bool) or not float(value).is_integer() or int(value) < low:
        raise ValueError(f"{name} must be an integer >= {low}, got {value!r}")
    return int(value)


def _min_window(evidence: str, degree: int, filtered: bool = False) -> int:
    """Smallest effective window that leaves 4 residual degrees of freedom in the
    largest local model of ``evidence`` (smaller windows saturate the fit)."""
    n_own = 0 if filtered else degree
    return {
        "pearson": 6,  # slope + intercept
        "poly": degree + 5,  # degree terms + intercept
        "partial": degree + 6,  # own lags + intercept + slope
        "partial_poly": n_own + 8,  # own lags + intercept + 3 Hermite terms
        "auto": n_own + 8,
    }.get(evidence, 6)


def _warmup(prewhiten: bool, evidence: str, order: int = 2) -> int:
    """Leading samples that :func:`prewhiten_same` sets to zero (not data)."""
    return int(order) if prewhiten and evidence not in _POLY_KINDS else 0


def _unit(a: np.ndarray) -> np.ndarray:
    """Centre and divide by the standard deviation, so numerical floors and rank
    cut-offs see neither the units nor the level (every local model has an intercept,
    so centring does not change a fit)."""
    a = a - a.mean()
    sd = a.std()
    return a / sd if sd > 0 else a


def _ar_design(c: np.ndarray, p: int) -> tuple[np.ndarray, np.ndarray]:
    n = c.size
    lagged = np.column_stack([c[p - k - 1 : n - k - 1] for k in range(p)])
    return lagged, c[p:]


def fit_ar(blocks, order: int = 2) -> np.ndarray:
    """AR(``order``) coefficients pooled over blocks, each centred, none spanning a seam."""
    designs = []
    for b in blocks:
        b = _as_1d(b, "cause")
        designs.append(_ar_design(b - b.mean(), order))
    lagged = np.vstack([d[0] for d in designs])
    target = np.concatenate([d[1] for d in designs])
    return np.linalg.lstsq(lagged, target, rcond=None)[0]


_POLY_KINDS = ("poly", "partial_poly", "auto")


def _ar_filter(s: np.ndarray, coef: np.ndarray) -> np.ndarray:
    """Apply the AR filter ``1 - sum_k coef[k] L^(k+1)``; the first samples are 0."""
    p, n = len(coef), len(s)
    out = np.zeros(n)
    out[p:] = s[p:] - sum(coef[k] * s[p - k - 1 : n - k - 1] for k in range(p))
    return out


def prewhiten_same(
    cause, effect, order: int = 2, coef: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Fit an AR(``order``) model to ``cause`` and apply the same filter to both.

    Transfer-function style prewhitening: using one filter keeps the relative phase of
    the two series, so the estimated delay is not shifted by the filtering. The first
    ``order`` samples of both outputs are zero. Pass ``coef`` (see :func:`fit_ar`) to use
    a filter fitted elsewhere, for example on training data only.
    """
    c = _as_1d(cause, "cause")
    e = _as_1d(effect, "effect")
    if c.size != e.size:
        raise ValueError("cause and effect must have the same length")
    p, n = _int_arg("order", order), c.size
    c = c - c.mean()
    e = e - e.mean()
    if p == 0:
        return c, e
    if coef is None:
        lagged, target = _ar_design(c, p)
        coef = np.linalg.lstsq(lagged, target, rcond=None)[0]
    elif len(coef) != p:
        raise ValueError("coef must have one entry per AR order")

    def _filt(s: np.ndarray) -> np.ndarray:
        out = np.zeros(n)
        out[p:] = s[p:] - sum(coef[k] * s[p - k - 1 : n - k - 1] for k in range(p))
        return out

    return _filt(c), _filt(e)


def _partial_evidence(
    cause: np.ndarray,
    effect: np.ndarray,
    lags: np.ndarray,
    window: int,
    n_own: int,
    history: np.ndarray | None = None,
    kernel: str = "boxcar",
    sample_weight: np.ndarray | None = None,
    start: int = 0,
    need: int = 0,
) -> np.ndarray:
    """Windowed ``-0.5 n log(RSS_with_cause / RSS_own_lags_only)`` per time and lag.

    Every lag uses the rows ``t >= start``; windows with fewer than ``need``
    effective rows carry no evidence (0 before any penalty).

    In every window the effect is regressed on its own ``n_own`` lags with and without
    ``cause(t - lag)``, so a change in the effect's own persistence is absorbed by the
    reference model instead of moving the best lag.
    """
    n = len(cause)
    win_ = _Win(n, window, kernel, sample_weight)
    src = effect if history is None else history  # own-lag regressors come from here
    own = np.zeros((n, n_own + 1))
    for j in range(n_own):
        own[j + 1 :, j] = src[: n - j - 1]
    own[:, n_own] = 1.0  # local intercept, in the reduced and the full model
    ev = np.zeros((n, len(lags)))
    added = np.zeros((n, len(lags)), int)
    p = n_own + 1
    cnt = win_.size(_valid_from(n, start))
    for col, k in enumerate(lags):
        x = np.zeros(n)
        x[k:] = cause[: n - k] if k else cause
        f = np.column_stack([own, x, effect])
        f[:start] = 0.0  # samples without full lag sets carry no evidence
        m = f.shape[1]
        g = win_.sum(f[:, :, None] * f[:, None, :])
        b_full = g[:, : p + 1, m - 1]
        yy = g[:, m - 1, m - 1]
        beta_f, rank_f = _lsq(g[:, : p + 1, : p + 1], b_full)
        rss_full = yy - np.einsum("ti,ti->t", b_full, beta_f)
        if p:
            b_small = g[:, :p, m - 1]
            beta_s, rank_s = _lsq(g[:, :p, :p], b_small)
            rss_small = yy - np.einsum("ti,ti->t", b_small, beta_s)
        else:
            rss_small, rank_s = yy, np.zeros(n, int)
        # the full model nests the reduced one, so it cannot lose a column
        added[:, col] = np.clip(rank_f - rank_s, 0, 1)
        # a constant effect has nothing to explain; a saturated window proves nothing
        ok = (rss_small > 1e-10) & (cnt >= need)
        ratio = np.where(ok, rss_full / np.maximum(rss_small, 1e-12), 1.0)
        ratio = np.clip(ratio, 1e-9, 1.0)
        ev[:, col] = -0.5 * cnt * np.log(ratio)
    return ev, added


def lag_evidence(
    cause: np.ndarray,
    effect: np.ndarray,
    max_lag: int,
    window: int,
    min_lag: int = 1,
    evidence: str = "pearson",
    degree: int = 3,
    history: np.ndarray | None = None,
    penalized: bool = False,
    basis_filter: np.ndarray | None = None,
    kernel: str = "boxcar",
    sample_weight: np.ndarray | None = None,
    warmup: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Windowed penalized local lag score that ``effect(t)`` follows ``cause(t - lag)``.

    Parameters
    ----------
    cause, effect : ndarray, shape (T,)
        Already prewhitened series (see :func:`prewhiten_same`).
    max_lag, window, min_lag : int
        Lags ``min_lag..max_lag`` are scored in a centered window of ``window``
        samples, using cumulative sums (O(T * n_lags)).
    evidence : {'pearson', 'poly', 'partial'}
        ``'partial'`` scores the gain from adding ``cause(t - lag)`` to a model of the
        effect on its own ``degree`` lags in each window, so changing target
        persistence does not move the best lag (see ``lag_instability``). ``'pearson'``
        sees linear dependence only. ``'poly'`` regresses the effect on
        a Hermite polynomial basis of the lagged cause (``degree`` terms), so it also
        sees even or non-monotone mechanisms (for example ``effect = cause**2``) at
        almost no cost on linear ones. ``'partial_poly'`` is the polynomial analogue
        of ``'partial'``: the effect's own ``degree`` lags and an intercept are in
        both the reduced and the full local model, and the full model adds the
        Hermite terms ``z, z^2 - 1, z^3 - 3z`` of ``cause(t - lag)``. ``'auto'``
        averages the linear and the polynomial nested models in every window and
        lag, with BIC weights: ``log((e^S1 + e^S3) / 2)`` where
        ``S_q = 0.5 * (n log(RSS_0 / RSS_q) - q log n)``. Changing coefficients are
        absorbed by the local fit, so a time-varying linear gain does not read as
        nonlinearity. The nested kinds use a common support (samples with every
        lag available), so all lags are scored on the same rows.
    penalized : bool
        Subtract the BIC penalty ``0.5 * q * log(n)`` (``q`` the number of cause
        terms the window can identify, ``n`` the valid samples in the window), so a positive value means the
        penalized model beat its reference (scores of different evidence kinds,
        ``robust`` settings or kernels are not directly comparable). ``'auto'`` is always penalized internally; unpenalized it is
        reported on the one-term scale (``S + 0.5 log n``; no add-back where the
        lagged cause is constant in the window).
    sample_weight : ndarray, optional
        Nonnegative weight per sample (weighted least squares in every window; the
        effective size uses the weights). ``lead_lag_profile(huber=True)`` passes
        Huber weights here.
    warmup : int
        Leading samples that carry no data, for example the ``order`` zeros
        :func:`prewhiten_same` leaves at the start; they are excluded from every fit.

    Every lag is scored on the same rows (those with every lag, and the filter
    warm-up, available), so short lags get no extra samples. A window needs a few
    residual degrees of freedom in its largest model (6 effective rows for
    ``'pearson'``; ``degree + 5`` for ``'poly'``; ``degree + 6`` for ``'partial'``;
    own lags + 8 for the nested kinds): a smaller ``window`` raises, and edge or
    down-weighted windows below it carry no evidence (0 unpenalized; with
    ``penalized=True`` the penalty still applies, so they cannot score above 0).
    basis_filter : ndarray, optional
        AR coefficients (see :func:`fit_ar`) for basis-first prewhitening of the
        polynomial kinds: the Hermite basis is built on the raw cause, then the effect
        (and its history) and every basis column are filtered with the same linear
        filter. Unlike filtering the cause before building the basis, this keeps a
        constant nonlinear mechanism intact, because a linear filter commutes with
        lagging but not with squaring. Pass raw (unfiltered) series with it. With a
        filter, ``'partial_poly'`` and ``'auto'`` drop the effect's own lags from the
        local models (the filtered effect has moving-average noise, which made the
        cause at lag ``k + 1`` beat the true lag ``k``).

    Returns
    -------
    lags : ndarray, shape (K,)
    evidence : ndarray, shape (T, K)
        ``-0.5 * n * log(1 - R^2)`` per time and lag. Windows overlap and the
        rows are serially dependent, so this is a penalized pseudo-score for
        ranking lags and paths, not a likelihood or a likelihood ratio.
    """
    if evidence not in ("pearson", "poly", "partial", "partial_poly", "auto"):
        raise ValueError(
            "evidence must be 'pearson', 'poly', 'partial', 'partial_poly' or 'auto'"
        )
    cause, effect = _as_1d(cause, "cause"), _as_1d(effect, "effect")
    if cause.size != effect.size:
        raise ValueError("cause and effect must have the same length")
    cause, effect = _unit(cause), _unit(effect)
    n = len(cause)
    min_lag, max_lag = _int_arg("min_lag", min_lag), _int_arg("max_lag", max_lag)
    window, degree = _int_arg("window", window, 2), _int_arg("degree", degree, 1)
    warmup = _int_arg("warmup", warmup)
    _check_lags(n, min_lag, max_lag, window)
    lags = np.arange(min_lag, max_lag + 1)
    win_ = _Win(n, window, kernel, sample_weight)
    ev = np.zeros((n, len(lags)))
    hist = None
    if history is not None:
        hist = _as_1d(history, "history")
        if hist.size != n:
            raise ValueError("history must have the same length as effect")
        hist = _unit(hist)
    if basis_filter is not None and evidence not in _POLY_KINDS:
        raise ValueError("basis_filter applies to the polynomial evidence kinds only")
    coef = None if basis_filter is None else np.asarray(basis_filter, float)
    need = _min_window(evidence, degree, filtered=coef is not None)
    if window < need:
        raise ValueError(
            f"window={window} is too small for evidence={evidence!r}: its largest "
            f"local model needs at least {need} samples per window"
        )
    if evidence in ("partial_poly", "auto"):
        ev1, ev3, cnt, q1, q3 = _nested_evidence(
            cause,
            effect,
            lags,
            window,
            degree,
            hist,
            coef,
            kernel,
            sample_weight,
            warmup,
            need,
        )
        # penalty on the identifiable added columns of each window (1 and 3
        # unless the lagged cause is binary, tied or locally constant)
        logn = 0.5 * np.log(np.maximum(cnt, 1))[:, None]
        if evidence == "partial_poly":
            return lags, ev3 - q3 * logn if penalized else ev3
        s = np.logaddexp(ev1 - q1 * logn, ev3 - q3 * logn) - np.log(2.0)
        # unpenalized: add back the one linear term where the window identifies it
        return lags, s if penalized else s + q1 * logn
    if evidence == "poly":
        feats = _features(cause, degree)
        p_f = 0
        if coef is not None:
            feats = [_ar_filter(f, coef) for f in feats]
            effect = _ar_filter(effect, coef)
            p_f = len(coef)
        # common support: every lag on the rows with the longest lag (and filter
        # and warm-up) available
        valid = _valid_from(n, int(lags.max()) + p_f + warmup)
        cnt = win_.size(valid)  # valid pairs only
        ok = cnt >= need
        matched = effect * valid  # samples without a lagged partner carry no evidence
        for j, k in enumerate(lags):
            _, r2, rank = _local_fit(
                [f * valid for f in _lag_features(feats, k)] + [valid],
                matched,
                win_,
                intercept=True,
                return_rank=True,
            )
            r2 = np.where(ok, np.clip(r2, 0.0, 0.999), 0.0)
            ev[:, j] = -0.5 * cnt * np.log1p(-r2)
            if penalized:  # identifiable basis columns beyond the local intercept
                q = np.clip(rank - 1, 0, degree)
                ev[:, j] -= 0.5 * q * np.log(np.maximum(cnt, 1))
        return lags, ev
    if evidence == "partial":
        start = max(int(lags.max()), degree) + warmup
        ev, added = _partial_evidence(
            cause,
            effect,
            lags,
            window,
            degree,
            hist,
            kernel,
            sample_weight,
            start,
            need,
        )
        if penalized:
            cnt = win_.size(_valid_from(n, start))
            ev -= 0.5 * added * np.log(np.maximum(cnt, 1))[:, None]
        return lags, ev
    # pearson: common support (rows with the longest lag and the warm-up available)
    valid = _valid_from(n, int(lags.max()) + warmup)
    cnt = win_.size(valid)  # valid pairs only (effective size for the kernel)
    ok = cnt >= need
    y = effect * valid
    for j, k in enumerate(lags):
        x = np.zeros(n)
        x[k:] = cause[: n - k] if k else cause
        x *= valid
        sums = win_.sum(np.column_stack([x * y, x * x, y * y, x, y, valid]))
        sxy, sxx_raw, syy, ssx, ssy, wsum = sums.T
        nn = np.maximum(wsum, 1e-12)
        # local centering: a shared level inside a window is not lag dependence
        sxy, sxx, syy = sxy - ssx * ssy / nn, sxx_raw - ssx**2 / nn, syy - ssy**2 / nn
        # a cause that is constant inside the window adds no identifiable term; the
        # cause has unit global scale, so compare its local variance with the window
        # mass (offset-invariant, and above the Gaussian kernel's FFT round-off)
        live = sxx > _RANK_TOL * nn
        r2 = np.where(ok & live, sxy**2 / np.maximum(sxx * syy, 1e-12), 0.0)
        ev[:, j] = -0.5 * cnt * np.log1p(-np.clip(r2, 0.0, 0.999))
        if penalized:
            ev[:, j] -= 0.5 * live * np.log(np.maximum(cnt, 1))
    return lags, ev


def _nested_evidence(
    cause: np.ndarray,
    effect: np.ndarray,
    lags: np.ndarray,
    window: int,
    n_own: int,
    history: np.ndarray | None = None,
    coef: np.ndarray | None = None,
    kernel: str = "boxcar",
    sample_weight: np.ndarray | None = None,
    warmup: int = 0,
    need: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Windowed RSS-based pseudo-scores of the nested local models.

    ``M0``: intercept and the effect's own ``n_own`` lags (none with ``coef``); ``M1``: ``M0`` plus
    ``z(t - lag)``; ``M3``: ``M1`` plus ``z^2 - 1`` and ``z^3 - 3z``. All lags use the
    same rows (``t >= max(max lag, n_own)``). Returns ``(ev1, ev3, cnt, q1, q3)`` with
    ``ev_q = -0.5 n log(RSS_q / RSS_0)`` and ``cnt`` the rows in each window.
    """
    n = len(cause)
    win_ = _Win(n, window, kernel, sample_weight)
    src = effect if history is None else history
    basis = _features(cause, 3)
    p_f = 0
    if coef is not None:  # basis-first: filter the effect and each basis column
        basis = [_ar_filter(b, coef) for b in basis]
        effect, src = _ar_filter(effect, coef), _ar_filter(src, coef)
        p_f = len(coef)
        # no own lags of a filtered effect: its noise is a moving average, and the
        # cause at lag k + 1 then "denoises" the own lags and beats the true lag k
        # (seen on an oscillating AR(2) cause); the filter already takes out the
        # persistence the own lags would absorb
        n_own = 0
    start = max(int(lags.max()), n_own) + p_f + warmup
    own = [np.concatenate([np.zeros(j + 1), src[: n - j - 1]]) for j in range(n_own)]
    valid = _valid_from(n, start)
    cnt = win_.size(valid)
    p0 = n_own + 1
    # 4 residual degrees of freedom in the full model, or the fit saturates
    enough = cnt >= max(need, p0 + 7)
    ev1, ev3 = np.zeros((n, len(lags))), np.zeros((n, len(lags)))

    q1, q3 = np.zeros((n, len(lags)), int), np.zeros((n, len(lags)), int)

    def rss(g: np.ndarray, p: int) -> tuple[np.ndarray, np.ndarray]:
        b = g[:, :p, -1]
        beta, rank = _lsq(g[:, :p, :p], b)
        return g[:, -1, -1] - np.einsum("ti,ti->t", b, beta), rank

    for col, k in enumerate(lags):
        f = np.column_stack(
            own + [np.ones(n)] + _lag_features(basis, int(k)) + [effect]
        )
        f *= valid[:, None]
        g = win_.sum(f[:, :, None] * f[:, None, :])
        r0, rank0 = rss(g, p0)
        ok = enough & (r0 > 1e-10)
        for ev, q, p in ((ev1, q1, p0 + 1), (ev3, q3, p0 + 3)):
            rp, rank_p = rss(g, p)
            ratio = np.clip(np.where(ok, rp / np.maximum(r0, 1e-12), 1.0), 1e-9, 1.0)
            ev[:, col] = -0.5 * cnt * np.log(ratio)
            q[:, col] = np.clip(rank_p - rank0, 0, p - p0)
    return ev1, ev3, cnt, q1, q3


def _window_bounds(n: int, window: int) -> tuple[np.ndarray, np.ndarray]:
    """Start and end (exclusive) of the window of ``window`` samples around each t.

    Interior windows hold exactly ``window`` samples; they shrink at the series edges.
    """
    start = np.arange(n) - window // 2
    return np.clip(start, 0, n), np.clip(start + window, 0, n)


_KERNELS = ("boxcar", "gaussian")


def _gaussian_weights(window: int) -> np.ndarray:
    """Truncated (4 h) Gaussian weights whose effective size matches ``window``.

    The bandwidth ``h`` (about ``0.28 * window``) is the one whose interior Kish
    effective size ``(sum w)^2 / sum w^2`` is closest to ``window``, so the kernel
    carries about the same local information as the boxcar it replaces.
    """
    best = None
    for h in np.linspace(0.2, 0.4, 161) * window:
        half = int(np.ceil(4 * h))
        w = np.exp(-(np.arange(-half, half + 1) ** 2) / (2.0 * h * h))
        err = abs(w.sum() ** 2 / (w**2).sum() - window)
        if best is None or err < best[0]:
            best = (err, w)
    return best[1]


_RANK_TOL = 1e-8  # eigenvalue cut-off of the scaled Gram matrix (relative to 1)


def _lsq(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Batched least squares from Gram matrices ``a`` (..., p, p) and ``b`` (..., p).

    Returns ``(beta, rank)``. Each window's Gram matrix is scaled to unit diagonal.
    Well-conditioned windows are solved by a Cholesky factorization; nearly singular
    ones are eigendecomposed and directions with eigenvalue below ``_RANK_TOL``
    dropped (a minimum-norm solution). ``rank`` counts the identifiable columns, so
    a binary, tied or locally constant column is not counted as a fitted term.
    """
    p = a.shape[-1]
    diag = np.clip(np.diagonal(a, axis1=-2, axis2=-1), 0.0, None)
    # a column that vanishes in the window, relative to the window's largest column
    # (an absolute floor does not see the Gaussian kernel's FFT round-off)
    live = diag > 1e-12 * np.maximum(diag.max(axis=-1, keepdims=True), 1e-300)
    d = np.sqrt(diag)
    inv = np.where(live, 1.0 / np.where(live, d, 1.0), 0.0)
    sa = a * inv[..., :, None] * inv[..., None, :]
    sa = sa + np.eye(p) * (~live)[..., None, :]  # dead columns: identity rows
    sb = b * inv
    coef = np.zeros_like(sb)
    rank = np.full(sb.shape[:-1], p) - (~live).sum(axis=-1)
    try:
        chol = np.linalg.cholesky(sa)
        piv = np.diagonal(chol, axis1=-2, axis2=-1) ** 2
        hard = piv.min(axis=-1) < 1e3 * _RANK_TOL
    except np.linalg.LinAlgError:
        chol, hard = None, np.ones(sb.shape[:-1], bool)
    if chol is not None and not hard.all():
        # forward and back substitution, vectorized over windows (p is small)
        z = np.zeros_like(sb)
        for i in range(p):
            z[..., i] = (
                sb[..., i] - np.einsum("...j,...j->...", chol[..., i, :i], z[..., :i])
            ) / chol[..., i, i]
        x = np.zeros_like(sb)
        for i in range(p - 1, -1, -1):
            x[..., i] = (
                z[..., i]
                - np.einsum("...j,...j->...", chol[..., i + 1 :, i], x[..., i + 1 :])
            ) / chol[..., i, i]
        coef = np.where(hard[..., None], 0.0, x)
    if hard.any():
        vals, vecs = np.linalg.eigh(sa[hard])
        keep = vals > _RANK_TOL * np.maximum(vals[..., -1:], 1e-300)
        proj = np.einsum("...ji,...j->...i", vecs, sb[hard])
        c = np.where(keep, proj / np.where(keep, vals, 1.0), 0.0)
        coef[hard] = np.einsum("...ij,...j->...i", vecs, c)
        rank[hard] = keep.sum(axis=-1) - (~live[hard]).sum(axis=-1)
    return coef * inv, rank


class _Win:
    """Windowed sums along time: boxcar (cumulative sums) or Gaussian kernel."""

    def __init__(self, n: int, window: int, kernel: str = "boxcar", row_weight=None):
        if kernel not in _KERNELS:
            raise ValueError(f"kernel must be 'boxcar' or 'gaussian', got {kernel!r}")
        self.n, self.kernel = n, kernel
        self.rw = None
        if row_weight is not None:
            rw = np.asarray(row_weight, dtype=float)
            if rw.shape != (n,) or not np.all(np.isfinite(rw)) or np.any(rw < 0):
                raise ValueError("sample_weight must be finite, >= 0, one per sample")
            # weighted least squares does not change when every weight is rescaled;
            # dividing by the median positive weight keeps the arithmetic at unit
            # scale, so absolute numerical floors never depend on the weight scale
            pos = rw[rw > 0]
            self.rw = rw / np.median(pos) if pos.size else rw
        # running sums (and FFT) lose precision in every window when one weight
        # dwarfs the rest; then sum each window exactly instead
        self.exact = self.rw is not None and float(np.max(self.rw)) > 1e6
        if kernel == "boxcar":
            self.lo, self.hi = _window_bounds(n, window)
        else:
            self.w = _gaussian_weights(window)

    def _conv(self, a: np.ndarray, w: np.ndarray) -> np.ndarray:
        from scipy.signal import fftconvolve

        if self.exact:  # direct sums: no global round-off from one huge weight
            from scipy.ndimage import correlate1d

            return correlate1d(a, w[::-1], axis=0, mode="constant", cval=0.0)
        return fftconvolve(a, w.reshape((-1,) + (1,) * (a.ndim - 1)), "same", axes=0)

    def _box(self, a: np.ndarray) -> np.ndarray:
        """Boxcar window sums; exact per-window sums when the weights are extreme."""
        if self.exact:
            idx = np.empty(2 * self.n, dtype=int)
            idx[0::2], idx[1::2] = self.lo, self.hi
            pad = np.concatenate([a, np.zeros((1,) + a.shape[1:])])
            out = np.add.reduceat(pad, idx, axis=0)[0::2]
            return np.where(
                (self.hi > self.lo).reshape((-1,) + (1,) * (a.ndim - 1)), out, 0.0
            )
        cs = np.concatenate([np.zeros((1,) + a.shape[1:]), np.cumsum(a, axis=0)])
        return cs[self.hi] - cs[self.lo]

    def sum(self, a: np.ndarray) -> np.ndarray:
        """Weighted sum over the window around each t (axis 0); row weights, when
        given, multiply each sample (weighted least squares)."""
        if self.rw is not None:
            a = a * self.rw.reshape((-1,) + (1,) * (a.ndim - 1))
        if self.kernel == "boxcar":
            return self._box(a)
        return self._conv(a, self.w)

    def size(self, valid: np.ndarray) -> np.ndarray:
        """Effective sample size of the valid rows: the count for the boxcar, the
        Kish size ``(sum w)^2 / sum w^2`` for the kernel. With row weights the Kish
        size uses the product of kernel and row weights; it depends only on the
        weights inside each window."""
        if self.rw is None:
            if self.kernel == "boxcar":
                return self.sum(valid)
            w1 = np.maximum(self._conv(valid, self.w), 0.0)
            w2 = np.maximum(self._conv(valid, self.w**2), 1e-12)
            return np.where(w1 > 1e-9, w1**2 / w2, 0.0)
        v1, v2 = valid * self.rw, valid * self.rw**2
        if self.kernel == "boxcar":
            w1 = np.maximum(self._box(v1), 0.0)
            w2 = np.maximum(self._box(v2), 0.0)
            ok = self._box(valid) > 0.5  # at least one valid row in the window
        else:
            w1 = np.maximum(self._conv(v1, self.w), 0.0)
            w2 = np.maximum(self._conv(v2, self.w**2), 0.0)
            # a window with valid rows has kernel mass of order 1; FFT round-off is
            # far below that
            ok = np.maximum(self._conv(valid, self.w), 0.0) > 1e-9
        ok &= w2 > 0
        return np.where(ok, w1**2 / np.where(ok, w2, 1.0), 0.0)


HUBER_C = 1.345  # textbook Huber constant (95% efficiency under Gaussian errors)


def huber_weights(
    cause,
    effect,
    lag,
    window: int,
    evidence: str = "auto",
    basis_filter: np.ndarray | None = None,
    kernel: str = "boxcar",
    c: float = HUBER_C,
    n_own: int = 3,
    warmup: int = 0,
) -> np.ndarray:
    """One-step Huber weights from the local fit at ``lag`` (one lag, or one per
    time step, so a genuine lag change is explained rather than down-weighted), or
    from the reduced model without the cause when ``lag`` is None.

    The effect is fitted in every window on the evidence's own basis of
    ``cause(t - lag)`` (linear, or the Hermite terms for the polynomial kinds,
    basis-first filtered with ``basis_filter``). A sample keeps weight 1 unless its
    residual exceeds ``c`` robust standard deviations (1.4826 MAD), and is then
    down-weighted to ``c * sigma / |r|``. So an outlier no lag explains loses
    influence, while a large value the model explains (for example from an ``x**2``
    mechanism) keeps full weight. Samples before the first valid pair get weight 1.
    Where the evidence conditions on the effect's own lags (``'partial'``, and
    ``'partial_poly'`` / ``'auto'`` without ``basis_filter``) the local fit includes
    its ``n_own`` own lags too, so persistence the evidence explains is not treated as
    an outlier.
    """
    c0 = _unit(np.asarray(cause, float))
    e0 = _unit(np.asarray(effect, float))
    n = len(c0)
    poly = evidence in _POLY_KINDS
    feats = _features(c0, 3) if poly else [c0]
    p_f = 0
    if basis_filter is not None and poly:
        coef = np.asarray(basis_filter, float)
        feats = [_ar_filter(f, coef) for f in feats]
        e0 = _ar_filter(e0, coef)
        p_f = len(coef)
    own_lags = evidence == "partial" or (
        evidence in ("partial_poly", "auto") and basis_filter is None
    )
    k_own = int(n_own) if own_lags else 0
    own = [np.concatenate([np.zeros(j), e0[: n - j]]) for j in range(1, k_own + 1)]
    win_ = _Win(n, window, kernel)
    if lag is None:  # reduced model: no cause terms, so no lag is favoured
        first = k_own + p_f + int(warmup)
        valid = _valid_from(n, first)
        fitted, _ = _local_fit(
            [f * valid for f in own] + [valid], e0 * valid, win_, True
        )
    else:
        lag_t = np.broadcast_to(np.asarray(lag, dtype=int), (n,))
        # common support for every lag used, after the filter warm-up
        first = max(int(lag_t.max()), k_own) + p_f + int(warmup)
        fitted = np.zeros(n)
        for k in np.unique(lag_t):
            valid = _valid_from(n, first)
            lagged = [f * valid for f in _lag_features(feats, int(k)) + own]
            fk, _ = _local_fit(lagged + [valid], e0 * valid, win_, True)
            fitted = np.where(lag_t == k, fk, fitted)
    r = (e0 - fitted)[first:]
    dev = np.abs(r - np.median(r))
    sigma = 1.4826 * np.median(dev)
    if sigma <= 1e-12 and dev.max() > 1e-12:
        # most residuals equal: fall back to the mean absolute deviation, so a few
        # huge residuals still lose weight instead of disabling the weighting
        sigma = 1.2533 * dev.mean()
    w = np.ones(n)
    if sigma > 0:
        w[first:] = np.minimum(1.0, c * sigma / np.maximum(np.abs(r), 1e-12))
    return w


def _valid_from(n: int, start: int) -> np.ndarray:
    v = np.ones(n)
    v[: max(int(start), 0)] = 0.0
    return v


def _check_lags(n: int, min_lag: int, max_lag: int, window: int) -> None:
    if not 0 <= min_lag <= max_lag:
        raise ValueError("need 0 <= min_lag <= max_lag")
    if max_lag >= n:
        raise ValueError(f"max_lag ({max_lag}) must be smaller than the series length")
    if not 2 <= window <= n:
        raise ValueError(f"window must be between 2 and the series length ({n})")


def _features(cause: np.ndarray, degree: int) -> list[np.ndarray]:
    """Hermite-type polynomial features of the standardized cause."""
    if not 1 <= degree <= 3:
        raise ValueError("degree must be 1, 2 or 3")
    if cause.std() == 0:  # a constant cause carries no information; no constant column
        return [np.zeros_like(cause) for _ in range(degree)]
    z = (cause - cause.mean()) / cause.std()
    basis = [z, z**2 - 1.0, z**3 - 3.0 * z]
    return basis[:degree]


def _lag_features(feats: list[np.ndarray], k: int) -> list[np.ndarray]:
    """Features of ``cause(t - k)``; zero before the first valid sample."""
    if k == 0:
        return feats
    return [np.concatenate([np.zeros(k), f[:-k]]) for f in feats]


def _local_fit(
    feats: list[np.ndarray],
    effect: np.ndarray,
    win_: "_Win",
    intercept: bool = False,
    return_rank: bool = False,
):
    """Windowed OLS of ``effect`` on ``feats``.

    With ``intercept=True`` the last feature is the validity indicator (1 on rows
    with a valid pair, else 0), which acts as a local intercept, and the returned
    R^2 is centered on the local mean of the valid rows. Otherwise there is no
    intercept and R^2 is uncentered (the caller supplies centered series).

    Returns the fitted value at each t (from the window centered on t) and the
    windowed R^2.
    """
    m, n = len(feats), len(effect)

    win = win_.sum

    gram = np.zeros((n, m, m))
    for a in range(m):
        for b in range(a, m):
            gram[:, a, b] = gram[:, b, a] = win(feats[a] * feats[b])
    rhs = np.stack([win(f * effect) for f in feats], axis=1)
    ee = win(effect * effect)
    beta, rank = _lsq(gram, rhs)
    fitted = np.sum(np.stack(feats, axis=1) * beta, axis=1)
    explained = (beta * rhs).sum(axis=1)
    if intercept:  # center on the local mean over valid rows
        cnt = gram[:, -1, -1]
        mean_part = np.where(
            cnt > 0, rhs[:, -1] ** 2 / np.where(cnt > 0, cnt, 1.0), 0.0
        )
        explained, ee = explained - mean_part, ee - mean_part
    r2 = np.where(ee > 0, explained / np.where(ee > 0, ee, 1.0), 0.0)
    if return_rank:
        return fitted, np.clip(r2, 0.0, 0.999), rank
    return fitted, np.clip(r2, 0.0, 0.999)


def _local_ols(cols, y, win_):
    """Windowed OLS of ``y`` on ``cols``: fitted value at each t (from the window
    centred on t), the window's residual sum of squares and the rank of the fit."""
    f = np.column_stack(cols + [y])
    g = win_.sum(f[:, :, None] * f[:, None, :])
    p = len(cols)
    b = g[:, :p, p]
    beta, rank = _lsq(g[:, :p, :p], b)
    rss = np.maximum(g[:, p, p] - np.einsum("ti,ti->t", b, beta), 1e-12)
    return np.einsum("ti,ti->t", f[:, :p], beta), rss, rank


def step_emissions(
    cause,
    effect,
    max_lag: int,
    window: int,
    min_lag: int = 1,
    evidence: str = "auto",
    degree: int = 3,
    basis_filter: np.ndarray | None = None,
    kernel: str = "boxcar",
    sample_weight: np.ndarray | None = None,
    warmup: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-step penalized score of each lag against no dependence.

    A first-order local-centre score derived from the windowed penalized criterion
    of :func:`lag_evidence`: with local fits (window centred on t) of the reduced
    model (residual ``r0``, window variance ``s0``) and of the model with the cause at
    lag ``k`` (``rk``), ``l_k(t) = k0 w_t (r0^2 - rk^2) / (2 s0) - a_t q log(n) / 2``,
    with ``k0`` the kernel weight at the centre, ``w_t`` the row weight and ``a_t``
    the step's normalized share of its window's fit weight (``1 / n`` for an
    unweighted boxcar). Summed over a window it is close to the window's BIC
    evidence for weak dependence, but neighbouring steps use different windows, so
    it is not an exact decomposition. A path over these terms resolves
    lag changes at the step, not the window, scale. ``'auto'`` mixes the linear and
    cubic terms with the window's BIC weights.
    """
    if evidence not in ("pearson", "poly", "partial", "partial_poly", "auto"):
        raise ValueError(
            "evidence must be 'pearson', 'poly', 'partial', 'partial_poly' or 'auto'"
        )
    cause, effect = _as_1d(cause, "cause"), _as_1d(effect, "effect")
    if cause.size != effect.size:
        raise ValueError("cause and effect must have the same length")
    cause, effect = _unit(cause), _unit(effect)
    n = len(cause)
    _check_lags(n, min_lag, max_lag, window)
    lags = np.arange(min_lag, max_lag + 1)
    win_ = _Win(n, window, kernel, sample_weight)
    coef = None if basis_filter is None else np.asarray(basis_filter, float)
    poly = evidence in _POLY_KINDS
    basis = _features(cause, degree if evidence == "poly" else 3) if poly else [cause]
    p_f = 0
    if coef is not None:
        basis = [_ar_filter(b, coef) for b in basis]
        effect = _ar_filter(effect, coef)
        p_f = len(coef)
    n_own = (
        degree
        if (
            evidence == "partial"
            or (evidence in ("auto", "partial_poly") and coef is None)
        )
        else 0
    )
    start = max(int(lags.max()), n_own) + p_f + int(warmup)
    valid = _valid_from(n, start)
    cnt = win_.size(valid)
    need = _min_window(evidence, degree, filtered=coef is not None)
    ok = (cnt >= need) & (valid > 0)
    y = effect * valid
    own = [
        np.concatenate([np.zeros(j + 1), effect[: n - j - 1]]) * valid
        for j in range(n_own)
    ]
    base = own + [valid]
    f0, rss0, rank0 = _local_ols(base, y, win_)
    nn = np.maximum(cnt, 1.0)
    s0 = rss0 / nn
    r0 = y - f0
    logn = np.log(nn)
    # each step's normalized share of its window's fit weight (kernel weight at the
    # centre times its row weight, over the window's total), which sums to one over
    # a window and does not change when every weight is rescaled; the penalty and the
    # auto entropy term are spread with it
    rw = np.ones(n) if win_.rw is None else win_.rw  # normalized, as in every fit
    k0 = 1.0 if kernel == "boxcar" else float(win_.w.max())
    mass = win_.sum((valid > 0).astype(float))
    share = np.where(
        mass > 0, k0 * rw * (valid > 0) / np.where(mass > 0, mass, 1.0), 0.0
    )

    def term(cols):
        fk, rssk, rankk = _local_ols(base + cols, y, win_)
        # identifiable added columns of each window (nested, so never negative)
        q = np.clip(rankk - rank0, 0, len(cols))
        rk = y - fk
        # first-order share of the penalized window score at the centre step, with
        # the reduced model's (weighted) variance for every lag: the window score is
        # about nn * sum(w (r0^2 - rk^2)) / (2 RSS0), so the step keeps its row weight
        ell = k0 * rw * (r0**2 - rk**2) / (2 * s0)
        return (
            ell - share * q * logn / 2,
            -0.5 * nn * np.log(rssk / rss0) - 0.5 * q * logn,
        )

    em = np.zeros((n, len(lags)))
    for j, k in enumerate(lags):
        lagged = [b * valid for b in _lag_features(basis, int(k))]
        if evidence == "auto":
            l1, w1 = term(lagged[:1])
            l3, w3 = term(lagged)
            m = np.maximum(w1, w3)
            p1 = np.exp(w1 - m) / (np.exp(w1 - m) + np.exp(w3 - m))
            # log((e^W1 + e^W3) / 2) = p1 W1 + p3 W3 + H(p1) - log 2: spread the
            # entropy and prior term over the window's steps so the terms match
            # the auto window score (to first order)
            pc = np.clip(p1, 1e-300, 1.0)
            qc = np.clip(1.0 - p1, 1e-300, 1.0)
            ent = -(p1 * np.log(pc) + (1.0 - p1) * np.log(qc))
            ell = p1 * l1 + (1 - p1) * l3 + share * (ent - np.log(2.0))
        else:
            ell, _ = term(lagged)
        em[:, j] = np.where(ok, ell, 0.0)
    return lags, em


def viterbi_path(evidence: np.ndarray, penalty: float) -> np.ndarray:
    """Lag-index path maximizing total evidence minus ``penalty`` per switch."""
    n, k = evidence.shape
    score = evidence[0].copy()
    back = np.zeros((n, k), dtype=int)
    idx = np.arange(k)
    for t in range(1, n):
        best = int(score.argmax())
        stay = score >= score[best] - penalty
        back[t] = np.where(stay, idx, best)
        score = np.where(stay, score, score[best] - penalty) + evidence[t]
    path = np.zeros(n, dtype=int)
    path[-1] = int(score.argmax())
    for t in range(n - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path


def switching_gain(
    cause: np.ndarray,
    effect: np.ndarray,
    max_lag: int,
    window: int,
    penalty: float,
    min_lag: int = 1,
    evidence: str = "pearson",
    degree: int = 3,
    history: np.ndarray | None = None,
    basis_filter: np.ndarray | None = None,
    kernel: str = "boxcar",
    sample_weight: np.ndarray | None = None,
    warmup: int = 0,
) -> tuple[float, int, np.ndarray]:
    """Evidence gain of a switching path over the best constant lag.

    Returns ``(gain, best_constant_lag, path_lags)``; ``gain >= 0``. ``history``
    (``evidence='partial'`` only) supplies the effect's own-lag regressors, so a
    bootstrap sample is scored against the fitted history, not against its own.
    """
    lags, ev = lag_evidence(
        cause,
        effect,
        max_lag,
        window,
        min_lag,
        evidence,
        degree,
        history,
        basis_filter=basis_filter,
        kernel=kernel,
        sample_weight=sample_weight,
        warmup=warmup,
    )
    path = viterbi_path(ev, penalty)
    total = ev[np.arange(len(ev)), path].sum() - penalty * np.count_nonzero(
        np.diff(path)
    )
    const = ev.sum(axis=0)
    if np.all(path == path[0]):
        gain = 0.0  # a constant path has no gain; avoid roundoff-sized positives
    else:
        gain = float(max(total - const.max(), 0.0))
    return gain, int(lags[const.argmax()]), lags[path]


def _default_window(
    n: int, max_lag: int, evidence: str = "pearson", degree: int = 3
) -> int:
    """``max(8 max_lag, n / 10)``, capped at ``n / 2``, but never below the evidence
    model's minimum window (which wins on very short series)."""
    need = _min_window(evidence, degree)
    return int(min(max(8 * max_lag, n // 10, need), max(n // 2, need)))


def best_lag(
    cause,
    effect,
    max_lag: int = 6,
    window: int | None = None,
    min_lag: int = 1,
    prewhiten: bool = True,
    evidence: str = "pearson",
    degree: int = 3,
    kernel: str = "boxcar",
) -> tuple[int, float]:
    """Best constant lag and its summed evidence (descriptive, not a test)."""
    c, e, coef = _prepare(cause, effect, prewhiten, evidence)
    win = (
        _default_window(len(c), max_lag, evidence, degree) if window is None else window
    )
    lags, ev = lag_evidence(
        c,
        e,
        max_lag,
        win,
        min_lag,
        evidence,
        degree,
        basis_filter=coef,
        kernel=kernel,
        warmup=_warmup(prewhiten, evidence),
    )
    tot = ev.sum(axis=0)
    return int(lags[tot.argmax()]), float(tot.max())


def _prepare(cause, effect, prewhiten: bool, evidence: str = "pearson"):
    """Centered, unit-scaled series and the basis filter for :func:`lag_evidence`.

    Linear kinds are prewhitened here (filter applied to both series). Polynomial
    kinds get basis-first prewhitening instead: the raw series are returned with the
    cause's AR coefficients, applied inside :func:`lag_evidence` after the basis is
    built.
    """
    if prewhiten and evidence in _POLY_KINDS:
        c, e = _as_1d(cause, "cause"), _as_1d(effect, "effect")
        if c.size != e.size:
            raise ValueError("cause and effect must have the same length")
        return _unit(c - c.mean()), _unit(e - e.mean()), fit_ar([c])
    if prewhiten:
        c, e = prewhiten_same(cause, effect)
    else:
        c, e = _as_1d(cause, "cause"), _as_1d(effect, "effect")
        c, e = c - c.mean(), e - e.mean()
    return _unit(c), _unit(e), None


@dataclass
class LagInstabilityResult:
    """Outcome of :func:`lag_instability`.

    ``instability_per_n`` is the evidence gain per sample. Windows overlap, so each sample is
    counted about ``window`` times: the value scales with ``window`` and is only
    comparable between runs that use the same window (recorded in ``window``). Report
    it next to ``tail_probability``: power to detect small departures grows with the
    record length, so read the size of the change, not only the tail score.
    """

    instability_statistic: float
    instability_per_n: float
    tail_probability: float
    best_lag: int
    lag_path: np.ndarray
    null: str
    n_boot: int
    window: int = 0


def lag_instability(
    cause,
    effect,
    max_lag: int = 6,
    window: int | None = None,
    penalty: float | None = None,
    n_boot: int = 200,
    null: str = "tv_wild",
    block: int | None = None,
    min_lag: int = 1,
    prewhiten: bool = True,
    evidence: str = "pearson",
    degree: int = 3,
    seed: int = 0,
    kernel: str = "boxcar",
    sample_weight: np.ndarray | None = None,
) -> LagInstabilityResult:
    """Test whether the predictive lag between two series is constant (experimental).

    ``null='tv_wild'`` (default) keeps a time-varying gain at the best constant lag and
    flips signs of residual blocks of length ``block``. ``'wild'`` (constant gain) and
    ``'circ'`` (circular residual shift) are provided for comparison only; both reject
    far too often when the coupling strength changes.

    A rejection indicates that the lag-score surface is unstable under this fitted
    null. It is not verified evidence of a physical delay change: changing target
    dynamics, distributed-lag weights or confounding can also cause it (see the
    ``changing_persistence`` stress generator). The estimated path is not validated as
    a delay trajectory. ``tail_probability`` is a bootstrap tail score conditional on
    the fitted null, not a calibrated p-value, and it does not account for how the
    edge or the lag range was chosen. ``sample_weight`` (for example the
    ``huber=True`` Huber weights) is held fixed in every replicate: the uncertainty
    of estimating the weights is not part of the null.

    ``block`` defaults to 50 samples for the linear kinds and 100 for the polynomial
    ones (the polynomial fit is more flexible, and longer blocks keep the null
    calibrated when the coupling strength changes), capped at ``T // 10`` so there are
    at least about 10 sign blocks.

    ``evidence='poly'`` uses the polynomial-basis evidence (see
    :func:`lag_evidence`); the null mean is a windowed polynomial fit in the raw
    domain, which only approximates the scored model when the evidence is
    prewhitened basis-first.
    """
    if null not in {"tv_wild", "wild", "circ"}:
        raise ValueError("null must be 'tv_wild', 'wild' or 'circ'")
    c, e, bfilt = _prepare(cause, effect, prewhiten, evidence)
    warm = _warmup(prewhiten, evidence)
    n = len(c)
    n_boot = _int_arg("n_boot", n_boot)
    if block is None:
        # at least ~10 sign blocks, or the wild bootstrap has too few draws to vary
        poly_like = evidence in ("poly", "partial_poly", "auto")
        block = max(min(100 if poly_like else 50, n // 10), 5)
    win = _default_window(n, max_lag, evidence, degree) if window is None else window
    pen = 3.0 * np.log(n) if penalty is None else float(penalty)
    _check_lags(n, min_lag, max_lag, win)
    if block < 1 or n_boot < 0 or pen < 0:
        raise ValueError("block must be >= 1, n_boot >= 0 and penalty >= 0")
    rng = np.random.default_rng(seed)
    gain, kstar, path = switching_gain(
        c,
        e,
        max_lag,
        win,
        pen,
        min_lag,
        evidence,
        degree,
        basis_filter=bfilt,
        kernel=kernel,
        sample_weight=sample_weight,
        warmup=warm,
    )

    nested = evidence in ("partial", "partial_poly", "auto")
    if evidence == "poly":
        feats = _features(c, degree)
    elif evidence in ("partial_poly", "auto"):
        feats = _features(c, 3)
    else:
        feats = [c]
    feats = _lag_features(feats, kstar)
    # the null mean includes the effect own lags, also for the basis-filtered kinds
    # whose evidence has none: without them a change in target persistence is
    # flagged (0.45 at T=2000 on changing_persistence); with them a change in the
    # spread of lag weights (dispersion) is no longer detected
    if nested:
        feats = feats + [
            np.concatenate([np.zeros(j), e[:-j]]) for j in range(1, degree + 1)
        ]
    if null == "tv_wild":
        ones = np.ones(n)
        ones[: kstar + warm] = 0.0  # no lagged partner (or filter warm-up) yet
        mean, _ = _local_fit(
            feats + [ones], e, _Win(n, win, kernel, sample_weight), intercept=True
        )
    else:
        design = np.column_stack(feats)
        coef, *_ = np.linalg.lstsq(design, e, rcond=None)
        mean = design @ coef
    resid = e - mean

    n_blocks = int(np.ceil(n / block))
    exceed = 0
    for _ in range(n_boot):
        if null == "circ":
            r = np.roll(resid, rng.integers(n // 10, n - n // 10))
        else:
            signs = np.repeat(rng.choice([-1.0, 1.0], n_blocks), block)[:n]
            r = resid * signs
        g, _, _ = switching_gain(
            c,
            mean + r,
            max_lag,
            win,
            pen,
            min_lag,
            evidence,
            degree,
            history=e if nested else None,
            basis_filter=bfilt,
            kernel=kernel,
            sample_weight=sample_weight,
            warmup=warm,
        )
        exceed += g >= gain - 1e-9 * max(1.0, abs(gain))  # roundoff ties count
    return LagInstabilityResult(
        instability_statistic=gain,
        instability_per_n=gain / n,
        tail_probability=(1 + exceed) / (n_boot + 1),
        best_lag=kstar,
        lag_path=path,
        null=null,
        n_boot=n_boot,
        window=win,
    )


def blocked_lag_selection(
    cause,
    effect,
    max_lag: int = 6,
    window: int | None = None,
    min_lag: int = 1,
    prewhiten: bool = True,
    evidence: str = "pearson",
    degree: int = 3,
    n_folds: int = 2,
    purge: int | None = None,
    controls=None,
    penalized: bool = False,
    kernel: str = "boxcar",
    sample_weight=None,
) -> tuple[list[int], np.ndarray]:
    """Select the lag on the other blocks and score that lag on the held-out block.

    The series is cut into ``n_folds`` contiguous blocks. For each block the lag is the
    one with the largest summed evidence on the remaining blocks; the block is then
    scored at that lag with the average local score of ``lag_score`` (evidence divided
    by samples times window), using only positions whose window is complete. With
    ``prewhiten=True`` the AR filter is fitted on the other blocks only and applied to
    the held-out block.

    This removes the advantage of picking the best of several lags on the same data. It
    is *not* a predictive score or a test: the held-out score fits its local
    association on the held-out outcomes (so it keeps a positive finite-sample
    baseline, larger for ``evidence='poly'``). Training samples within ``purge`` of the
    held-out block (default ``max_lag + window // 2``, less when the folds are short)
    are dropped so serial dependence
    and lagged windows do not link the two. Any conditioning done before the call (as in
    :func:`lead_lag_profile`) used all the data.

    ``controls`` (shape ``(T, c)``, for example the other discovered parents) are
    regressed out of the effect with coefficients fitted on the training blocks only.
    ``penalized=True`` scores with the BIC-penalized evidence (see
    :func:`lag_evidence`), so 0 means no dependence, as for ``lag_score``.
    ``sample_weight`` (one per sample, for example Huber weights) weighs every local
    fit, in training and held-out blocks alike; weights computed on all the data are
    used as given.

    Returns
    -------
    lags : list of int
        The lag chosen for each block.
    scores : ndarray, shape (n_folds,)
        Held-out score of each block.
    """
    c0, e0 = _as_1d(cause, "cause"), _as_1d(effect, "effect")
    if c0.size != e0.size:
        raise ValueError("cause and effect must have the same length")
    n = len(c0)
    ctl = None
    if controls is not None:
        ctl = np.asarray(controls, dtype=float)
        ctl = ctl[:, None] if ctl.ndim == 1 else ctl
        if ctl.shape[0] != n:
            raise ValueError("controls must have one row per sample")
    sw = None
    if sample_weight is not None:
        sw = np.asarray(sample_weight, dtype=float)
        if sw.shape != (n,):
            raise ValueError("sample_weight must have one value per sample")
    if n_folds < 2:
        raise ValueError("n_folds must be >= 2")
    edges = np.linspace(0, n, n_folds + 1).astype(int)
    size = int(np.diff(edges).min())
    win = _default_window(size, max_lag, evidence, degree) if window is None else window
    if size - 2 * (win // 2) < 1 or size <= max_lag:
        raise ValueError(
            f"each of the {n_folds} folds has {size} samples, too few for "
            f"max_lag={max_lag} and window={win}; use fewer folds or a smaller window"
        )
    # shortest usable span: the filter start-up and the largest lag come before the
    # first scored sample, and a full window (or 20 samples to fit the filter) after it
    warm = _warmup(prewhiten, evidence)
    need = warm + max_lag + max(win, 20 if prewhiten else 1)
    if purge is None:  # as much as fits: a short series trades purge for training data
        gap = min(max_lag + win // 2, max(size - need, 0))
    else:
        gap = int(purge)
    if gap < 0:
        raise ValueError("purge must be >= 0")
    if size - gap < need:
        raise ValueError(
            f"each fold needs at least {need} samples after purging (filter "
            f"start-up + max_lag + max(window, 20)); a {size}-sample fold purged "
            f"by {gap} leaves {size - gap}. Use fewer folds, a smaller max_lag or "
            "window, or a smaller purge"
        )
    spans = list(zip(edges[:-1], edges[1:]))
    chosen, scores = [], []
    for f in range(n_folds):
        # training spans, trimmed next to the held-out block
        train = []
        for g, (a, b) in enumerate(spans):
            if g == f - 1:
                b = b - gap
            elif g == f + 1:
                a = a + gap
            if g != f:
                train.append((g, a, b))
        coef = None
        if prewhiten:
            coef = fit_ar([c0[a:b] for _, a, b in train])
        e_f = e0
        if ctl is not None:
            tr = np.concatenate([np.arange(a, b) for _, a, b in train])
            y_tr = e0[tr] - e0[tr].mean()
            beta = np.linalg.lstsq(ctl[tr] - ctl[tr].mean(axis=0), y_tr, rcond=None)[0]
            e_f = (e0 - e0[tr].mean()) - (ctl - ctl[tr].mean(axis=0)) @ beta
        totals, held = [], None
        for g, (a, b) in enumerate(spans):
            if g != f:
                a, b = next((ta, tb) for tg, ta, tb in train if tg == g)
            basis = coef if evidence in _POLY_KINDS else None
            if prewhiten and basis is None:
                c, e = prewhiten_same(c0[a:b], e_f[a:b], coef=coef)
            else:  # polynomial kinds filter after building the basis
                c, e = c0[a:b] - c0[a:b].mean(), e_f[a:b] - e_f[a:b].mean()
            lags, ev = lag_evidence(
                c,
                e,
                max_lag,
                win,
                min_lag,
                evidence,
                degree,
                penalized=penalized,
                basis_filter=basis,
                kernel=kernel,
                sample_weight=None if sw is None else sw[a:b],
                warmup=len(coef) if prewhiten and basis is None else 0,
            )
            if g == f:
                held = ev
            else:
                totals.append(ev.sum(axis=0))
        k = int(np.argmax(np.sum(totals, axis=0)))
        chosen.append(int(lags[k]))
        # complete windows only: boxcar t in [h, n - (win - 1) // 2), Gaussian
        # truncated at its full support
        if kernel == "boxcar":
            lo, hi = win // 2, len(held) - (win - 1) // 2
        else:
            half = len(_gaussian_weights(win)) // 2
            lo, hi = half, len(held) - half
            if hi <= lo:  # fold shorter than the kernel support: boxcar trim
                lo, hi = win // 2, len(held) - (win - 1) // 2
        scores.append(float(held[lo:hi, k].mean() / win))
    return chosen, np.asarray(scores)
