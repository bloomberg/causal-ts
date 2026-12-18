# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Bayesian VAR data-augmentation imputer behind :func:`mi_impute`."""

import warnings

import numpy as np
import pandas as pd

from ..utils.helpers import normalize_nullable_numeric


def _interpolate_fill(X: np.ndarray) -> np.ndarray:
    """Linear interpolation in time per column, nearest value at the edges."""
    out = X.copy()
    t = np.arange(X.shape[0])
    for j in range(X.shape[1]):
        miss = np.isnan(X[:, j])
        if miss.any():
            out[miss, j] = np.interp(t[miss], t[~miss], X[~miss, j])
    return out


def _initial_state(X: np.ndarray, exog) -> np.ndarray:
    """Starting fill for a chain: interpolation, then a regression pass.

    Each column with gaps is regressed (least squares, on its observed rows)
    on the interpolated other columns and ``exog`` at the same time step, and
    its gaps are set to the fitted values. Starting from interpolation alone,
    a variable that is mostly missing begins nearly unrelated to the others,
    and the chain then needs many sweeps to recover the relation.
    """
    base = _interpolate_fill(X)
    out = base.copy()
    for j in range(X.shape[1]):
        m = np.isnan(X[:, j])
        if not m.any():
            continue
        cols = [np.ones((len(X), 1)), np.delete(base, j, axis=1)]
        if exog is not None:
            cols.append(exog)
        F = np.hstack(cols)
        if F.shape[1] == 1 or (~m).sum() <= F.shape[1]:
            continue
        coef = np.linalg.lstsq(F[~m], X[~m, j], rcond=None)[0]
        out[m, j] = F[m] @ coef
    return out


def _var_design(Xc, p, exog):
    """Regressors ``[1, exog_t, x_{t-1}, ..., x_{t-p}]`` for ``t = p .. T-1``."""
    T = Xc.shape[0]
    cols = [np.ones((T - p, 1))]
    if exog is not None:
        cols.append(exog[p:])
    for k in range(1, p + 1):
        cols.append(Xc[p - k : T - k])
    return np.hstack(cols)


#: Inverse-Wishart prior on the innovation covariance: ``nu0 = d +
#: _IW_EXTRA_DF`` degrees of freedom (the smallest integer with a finite prior
#: mean) and scale ``(nu0 - d - 1) * Sigma0``, so the prior mean is
#: ``Sigma0`` and the prior weighs about as much as one observed equation.
_IW_EXTRA_DF = 2

#: Prior variance of the VAR intercept, in standardised units and in units of
#: the innovation variance: given ``Sigma``, intercept ``j`` is ``N(0, 100
#: Sigma_jj)``, a standard deviation of 10 innovation SDs. Weak, but proper:
#: under a flat intercept some gap patterns give an improper posterior (an
#: AR(1) observed only on odd rows: there the intercept's weight in every
#: observed row vanishes like ``1 + phi``, and integrating a flat intercept
#: leaves a nonintegrable ``1 / (1 + phi)`` at the stationary boundary).
_INTERCEPT_PRIOR_VAR = 100.0


def _coef_precision(k, ridge):
    """Prior precisions of the rows of ``B``: intercept, then ``ridge`` for the rest."""
    lam = np.full(k, float(ridge))
    lam[0] = 1.0 / _INTERCEPT_PRIOR_VAR
    return lam


def _prior_covariance(X, miss, p, exog, ridge):
    """Centre ``Sigma0`` of the inverse-Wishart prior, from observed cells only.

    Each variable's VAR(p) equation is fitted (ridge, as in the model) on the
    rows where that variable is observed, with the lagged regressors taken
    from the regression fill ``X``. Covariances are then averaged over the
    rows where both residuals are observed, and set to 0 for pairs observed
    together on fewer than ``d + 2`` rows; a variable with fewer than ``d +
    2`` observed residual rows gets its observed marginal variance (1 in
    standardised units) instead. The result is a regularized pairwise
    residual covariance: the eigenvalue floor below can make an entry set to
    0 nonzero again, so the final centre need not have zeros for pairs never
    observed together. Computed once per call: a fixed empirical-Bayes
    choice. A full matrix rather than a multiple of ``I``,
    because a diagonal centre shrinks contemporaneous correlations towards
    0, which attenuates an imputed variable's relation to the others and
    leaves residual confounding in a test that conditions on it (the
    gaps-in-``z`` null at 60% missing rejected 6-8% at 5%). Only observed
    cells are used, because filled cells carry no noise and would invent
    correlations the data do not show. Eigenvalues are floored at ``1e-3``
    times their mean so the prior stays proper.
    """
    F = _var_design(X, p, exog)
    Y = X[p:]
    obs = ~miss[p:]
    d = Y.shape[1]
    lam = _coef_precision(F.shape[1], ridge)
    E = np.zeros_like(Y)
    for j in range(d):
        o = obs[:, j]
        F_obs = F[o]
        b = np.linalg.solve(F_obs.T @ F_obs + np.diag(lam), F_obs.T @ Y[o, j])
        E[o, j] = Y[o, j] - F_obs @ b
    both = obs.T.astype(float) @ obs.astype(float)
    S = (E.T @ E) / np.maximum(both, 1.0)
    few = both < d + 2
    S[few & ~np.eye(d, dtype=bool)] = 0.0
    # Too few observed residual rows for a variable's own variance (say, all
    # its observations in the first p rows): fall back to its observed
    # marginal variance, 1 in standardised units.
    S[np.diag_indices(d)] = np.where(np.diag(few), 1.0, np.diag(S))
    w, U = np.linalg.eigh((S + S.T) / 2.0)
    w = np.maximum(w, 1e-3 * max(w.mean(), 1e-12))
    return (U * w) @ U.T


#: Draws of ``(B, Sigma)`` tried per sweep before the stationarity-restricted
#: parameter step keeps the previous draw.
_MAX_STATIONARY_TRIES = 50


def _spectral_radius(B, p, q):
    """Largest modulus of the eigenvalues of the VAR companion matrix."""
    if p == 0:
        return 0.0
    d = B.shape[1]
    A = B[1 + q : 1 + q + p * d].T  # (d, p d): [A_1, ..., A_p]
    comp = np.zeros((p * d, p * d))
    comp[:d] = A
    comp[d:, :-d] = np.eye((p - 1) * d)
    return float(np.max(np.abs(np.linalg.eigvals(comp))))


def _draw_var(
    Xc, p, exog, rng, ridge, prev=None, max_tries=_MAX_STATIONARY_TRIES, Sigma0=None
):
    """One posterior draw ``(B, Sigma)`` of a stationary Gaussian VAR(p).

    ``x_t = B' [1, exog_t, x_{t-1}, ..., x_{t-p}] + u_t``, ``u_t ~ N(0, Sigma)``
    on a complete standardised series, conditional on its first ``p`` rows.
    Prior: ``Sigma`` inverse-Wishart with ``nu0 = d + 2`` and scale
    ``(nu0 - d - 1) Sigma0`` (proper, prior mean ``Sigma0``, default ``I``;
    see ``_IW_EXTRA_DF``); given ``Sigma``,
    independent normal rows of ``B`` with precision ``ridge`` on every
    coefficient except the intercept, which has precision
    ``1 / _INTERCEPT_PRIOR_VAR`` (weak but proper); the whole prior truncated to
    stationary lag matrices (companion spectral radius below 1). Untruncated,
    the posterior is the conjugate inverse-Wishart / matrix-normal pair, with
    ``n + nu0`` degrees of freedom. The truncated posterior is sampled by
    rejection: up to ``max_tries`` draws, the first stationary one returned.
    If none is, ``prev`` is kept: the acceptance rate depends only on
    ``Xc``, so "keep with that probability, else draw exactly" still leaves
    the truncated posterior invariant within the Gibbs sweep. With no
    ``prev`` (the chain's start) the last draw's lag matrices are shrunk to
    spectral radius 0.95 instead. Returns ``(B, Sigma, n_rejected, kept)``.
    """
    from scipy import stats

    F = _var_design(Xc, p, exog)
    Y = Xc[p:]
    n, k = F.shape
    d = Y.shape[1]
    q = k - 1 - p * d
    lam = _coef_precision(k, ridge)
    V = np.linalg.inv(F.T @ F + np.diag(lam))
    V = (V + V.T) / 2.0
    B_hat = V @ (F.T @ Y)
    E = Y - F @ B_hat
    nu0 = d + _IW_EXTRA_DF
    S = E.T @ E + B_hat.T @ (lam[:, None] * B_hat)
    S0 = np.eye(d) if Sigma0 is None else Sigma0
    S = (S + S.T) / 2.0 + (nu0 - d - 1) * S0
    iw = stats.invwishart(df=n + nu0, scale=S)
    LV = np.linalg.cholesky(V + 1e-12 * np.eye(k))
    for tries in range(1, int(max_tries) + 1):
        Sigma = np.atleast_2d(iw.rvs(random_state=rng))
        LS = np.linalg.cholesky(Sigma)
        B = B_hat + LV @ rng.standard_normal((k, d)) @ LS.T
        if _spectral_radius(B, p, q) < 1.0:
            return B, Sigma, tries - 1, False
    if prev is not None:
        return prev[0], prev[1], int(max_tries), True
    r = _spectral_radius(B, p, q)
    for lag in range(1, p + 1):
        rows = slice(1 + q + (lag - 1) * d, 1 + q + lag * d)
        B[rows] *= (0.95 / r) ** lag
    return B, Sigma, int(max_tries), True


#: Prior variance of the latent pre-sample rows, in standardised units (the
#: series' own marginal variance).
_PRESAMPLE_VAR = 1.0


def _precision_bands(B, Sigma, p, q, exog, n_rows, kappa, mu0=None):
    """Block bands of the Gaussian precision of a VAR(p) series, and its shift.

    The series has ``n_rows = p + T`` rows: ``p`` latent pre-sample rows, each
    ``N(mu0, kappa I)`` a priori and independent, then the ``T`` data rows, each
    following ``x_s = c + G e_s + sum_k A_k x_{s-k} + u_s``. Its log density
    is ``-x'Qx / 2 + h'x + const`` with ``Q`` block-banded: ``Qb[t, k]`` is the
    ``(d, d)`` block between rows ``t`` and ``t + k`` (``k = 0 .. p``) and
    ``h[t]`` the linear term of row ``t``.
    """
    d = Sigma.shape[0]
    P = np.linalg.inv(Sigma)
    P = (P + P.T) / 2.0
    # Residual u_s = sum_i M_i x_{s-p+i} - m_s, M_p = I, M_i = -A_{p-i}.
    M = [-B[1 + q + (p - i - 1) * d : 1 + q + (p - i) * d].T for i in range(p)]
    M.append(np.eye(d))
    T = n_rows - p
    mvec = np.tile(B[0], (T, 1))
    if q:
        mvec = mvec + exog @ B[1 : 1 + q]
    Qb = np.zeros((n_rows, p + 1, d, d))
    h = np.zeros((n_rows, d))
    for i in range(p + 1):
        PM = P @ M[i]
        h[i : i + T] += mvec @ PM
        for k in range(p + 1 - i):
            Qb[i : i + T, k] += M[i].T @ P @ M[i + k]
    if p:
        Qb[:p, 0] += np.eye(d) / kappa
        if mu0 is not None:
            h[:p] += np.asarray(mu0, dtype=float) / kappa
    return Qb, h


def _band_matvec(Qb, x):
    """``Q @ x`` for the block-banded symmetric ``Q`` of :func:`_precision_bands`."""
    n, p1 = Qb.shape[:2]
    y = np.einsum("tij,tj->ti", Qb[:, 0], x)
    for k in range(1, p1):
        y[: n - k] += np.einsum("tij,tj->ti", Qb[: n - k, k], x[k:])
        y[k:] += np.einsum("tji,tj->ti", Qb[: n - k, k], x[: n - k])
    return y


def _draw_unknowns(W, unknown, Qb, h, rng):
    """Draw every unknown cell of ``W`` jointly from its Gaussian conditional.

    ``W`` is ``(n_rows, d)``; ``unknown`` marks the cells to draw. The
    conditional precision is the submatrix of the block-banded ``Q`` on the
    unknown cells; taken in time order it is banded (cells more than ``p``
    rows apart do not interact), so one banded Cholesky factorisation gives
    the mean and an exact draw. This is a simulation smoother: equivalent to
    forward filtering, backward sampling on the VAR's state-space form.
    Modifies ``W`` in place.
    """
    from scipy.linalg import cho_solve_banded, cholesky_banded, solve_banded

    n, p1, d, _ = Qb.shape
    p = p1 - 1
    idx = np.flatnonzero(unknown.ravel())
    if idx.size == 0:
        return W
    known = np.where(unknown, 0.0, W)
    rhs = (h - _band_matvec(Qb, known)).ravel()[idx]
    t_of, j_of = np.divmod(idx, d)
    # Bandwidth: unknown cells within p rows of each other.
    reach = np.searchsorted(idx, (t_of + p + 1) * d) - np.arange(idx.size) - 1
    bw = int(reach.max())
    ab = np.zeros((bw + 1, idx.size))
    for o in range(bw + 1):
        a = np.arange(idx.size - o)
        lag = t_of[a + o] - t_of[a]
        ok = lag <= p
        val = Qb[t_of[a], np.minimum(lag, p), j_of[a], j_of[a + o]]
        ab[bw - o, o:] = np.where(ok, val, 0.0)
    U = cholesky_banded(ab, lower=False)
    mean = cho_solve_banded((U, False), rhs)
    z = rng.standard_normal(idx.size)
    if idx.size == 1:
        # What recent SciPy does for a 1x1 system (gh-8906); SciPy 1.14 and
        # older read the diagonal from row 1 of ``U`` and raise IndexError.
        noise = z / U[bw, 0]
    else:
        noise = solve_banded((0, bw), U, z)
    W.ravel()[idx] = mean + noise
    return W


def _var_gibbs_chain(
    Z, miss, p, n_sweeps, rng, exog, ridge, trace=None, chain_stats=None
):
    """One block-Gibbs chain for a Bayesian VAR(p); returns the last state.

    The model adds ``p`` latent pre-sample rows so that every data row, the
    first ``p`` included, has a VAR equation with its own ``exog`` term. Their
    prior is fixed before sampling: independent ``N(mu0, kappa I)`` with
    ``mu0`` the regression fill of the first data row (observed values where
    there are any; :func:`_initial_state`) and ``kappa = _PRESAMPLE_VAR``, a
    fixed empirical-Bayes choice. Rows after the last one with any observed
    cell (the "suffix") are integrated out of the first two steps of a sweep:
    the parameters from their stationary-truncated posterior given the
    completed head (:func:`_draw_var`), then the head's missing cells and the
    pre-sample rows jointly from their Gaussian conditional given the
    parameters (:func:`_draw_unknowns`), then the suffix by forward
    simulation (:func:`_simulate_forward`). The suffix is never an input to a
    step, so this partially collapsed Gibbs sampler keeps the joint posterior
    invariant, and the parameter step does not have to mix through a long
    imputed suffix. The chain starts from a dispersed fill (the
    regression fill of :func:`_initial_state` plus standard-normal noise on
    the missing cells) and parameters drawn from it; the state after
    ``n_sweeps`` joint draws is returned. ``trace``, if a list, receives the
    mean of the imputed cells after every sweep (for convergence checks);
    ``chain_stats``, if a list, receives the stationarity counts.
    """
    T, d = Z.shape
    q = 0 if exog is None else exog.shape[1]
    X0 = _initial_state(Z, exog)
    mu0 = X0[0].copy()
    Sigma0 = _prior_covariance(X0, miss, p, exog, ridge)
    X0[miss] += rng.standard_normal(int(miss.sum()))
    W = np.vstack([np.tile(mu0, (p, 1)), X0])
    unknown = np.vstack([np.ones((p, d), dtype=bool), miss])
    E_ext = None if exog is None else np.vstack([np.zeros((p, q)), exog])
    # The "head" ends at the last row with any observed cell. The rows after
    # it (an entirely missing suffix) carry no information about anything
    # else, so they are integrated out of the other two steps and drawn last,
    # by forward simulation from their exact conditional given the head.
    observed_rows = np.flatnonzero(~miss.all(axis=1))
    nh = p + int(observed_rows[-1]) + 1  # head rows of W, pre-sample included
    exog_head = None if exog is None else exog[: nh - p]
    E_head = None if E_ext is None else E_ext[:nh]
    stats = {"rejected": 0, "kept": 0, "sweeps": int(n_sweeps)}
    # Start: parameters from the dispersed fill.
    B, Sigma, rej, _kept = _draw_var(W[:nh], p, E_head, rng, ridge, Sigma0=Sigma0)
    stats["rejected"] += rej
    for it in range(int(n_sweeps)):
        if it:
            B, Sigma, rej, kept = _draw_var(
                W[:nh], p, E_head, rng, ridge, (B, Sigma), Sigma0=Sigma0
            )
            stats["rejected"] += rej
            stats["kept"] += int(kept)
        Qb, h = _precision_bands(B, Sigma, p, q, exog_head, nh, _PRESAMPLE_VAR, mu0)
        _draw_unknowns(W[:nh], unknown[:nh], Qb, h, rng)
        if nh < T + p:
            _simulate_forward(W, B, Sigma, p, q, E_ext, nh, rng)
        if trace is not None:
            trace.append(float(W[p:][miss].mean()))
    if chain_stats is not None:
        chain_stats.append(stats)
    return W[p:]


def _simulate_forward(W, B, Sigma, p, q, exog, start, rng):
    """Overwrite rows ``start ..`` of ``W`` by simulating the VAR forward."""
    L = np.linalg.cholesky(Sigma)
    d = W.shape[1]
    lagB = B[1 + q :]
    for s in range(start, W.shape[0]):
        mean = B[0].copy()
        if q:
            mean += exog[s] @ B[1 : 1 + q]
        if p:
            mean += W[s - p : s][::-1].ravel() @ lagB
        W[s] = mean + L @ rng.standard_normal(d)


def _is_int(v):
    return isinstance(v, (int, np.integer)) and not isinstance(v, bool)


def _check_and_standardise(df, m, seed, n_lags, n_sweeps, exog, ridge):
    """Validate :func:`mi_impute`'s arguments and standardise ``df``.

    Returns ``None`` when ``df`` has no NaN, else ``(X, miss, Z, mu, sd, E, p,
    seed)``: the raw array, its NaN mask, the standardised array, the column
    means and SDs, the standardised ``exog`` (or ``None``), the VAR order and
    the integer seed. Shared by every imputation model.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"mi_impute: df must be a pandas DataFrame, got {type(df)}")
    for name, v, low in (
        ("m", m, 2),
        ("seed", seed, None),
        ("n_lags", n_lags, 0),
        ("n_sweeps", n_sweeps, 1),
    ):
        if not _is_int(v) or (low is not None and v < low):
            bound = "" if low is None else f" >= {low}"
            raise ValueError(f"mi_impute: {name} must be an integer{bound}, got {v!r}")
    # stable_seed hashes repr(seed): np.int64(5) and 5 must draw the same copies.
    seed = int(seed)
    if (
        isinstance(ridge, bool)
        or not isinstance(ridge, (int, float, np.integer, np.floating))
        or not np.isfinite(ridge)
        or ridge <= 0
    ):
        raise ValueError(f"mi_impute: ridge must be a finite number > 0, got {ridge!r}")
    bad = [
        c
        for c in df.columns
        if not pd.api.types.is_numeric_dtype(df[c])
        or pd.api.types.is_bool_dtype(df[c])
        or pd.api.types.is_complex_dtype(df[c])
    ]
    if bad:
        raise ValueError(
            f"mi_impute: column(s) {bad} are not continuous numeric data; multiple "
            "imputation here draws from a linear-Gaussian VAR and would treat "
            "category codes as quantities. Encode or drop them, or use per-test "
            "complete case (impute=None)."
        )
    # nullable Float64/Int64 with pd.NA: older pandas cannot cast them directly
    X = normalize_nullable_numeric(df).to_numpy(dtype=float, copy=True)
    T, d = X.shape
    p = int(n_lags)
    E = None
    if exog is not None:
        E = np.asarray(exog, dtype=float)
        if E.ndim == 1:
            E = E.reshape(-1, 1)
        if E.ndim != 2 or E.shape[0] != T:
            raise ValueError(
                f"mi_impute: exog must have {T} rows (one per row of df), got "
                f"shape {E.shape}"
            )
        if not np.isfinite(E).all():
            raise ValueError("mi_impute: exog must be fully observed and finite")
    miss = np.isnan(X)
    if np.isinf(X).any():
        cols = [c for c, b in zip(df.columns, np.isinf(X).any(axis=0)) if b]
        raise ValueError(
            f"mi_impute: column(s) {cols} hold infinite values; only NaN marks a "
            "missing value"
        )
    if not miss.any():
        return None
    empty = [c for c, e in zip(df.columns, miss.all(axis=0)) if e]
    if empty:
        raise ValueError(f"mi_impute: column(s) {empty} have no observed value")

    # Standardise so that ``ridge`` and the covariance prior have the same
    # meaning in any units.
    mu = np.nanmean(X, axis=0)
    sd = np.nanstd(X, axis=0)
    # Constant up to rounding: the observed range is within a few units in
    # the last place of the largest magnitude. Translation-invariant, unlike
    # a threshold on the SD relative to the values' size.
    spread = np.nanmax(X, axis=0) - np.nanmin(X, axis=0)
    ulp = 4.0 * np.finfo(float).eps * np.nanmax(np.abs(X), axis=0)
    flat = [
        c for c, r, u, s in zip(df.columns, spread, ulp, sd) if not (r > u and s > 0)
    ]
    if flat:
        raise ValueError(
            f"mi_impute: column(s) {flat} have constant observed values (zero "
            "variance), so the imputation model has no scale for them. Drop the "
            "column, or fill it with its constant before imputing."
        )
    Z = (X - mu) / sd
    if E is not None:
        # A constant column duplicates the intercept. Same translation- and
        # scale-aware test as for df (range within a few ULPs of the largest
        # magnitude), so a covariate's units cannot decide whether it is
        # used; every nonconstant column is standardised.
        e_range = E.max(axis=0) - E.min(axis=0)
        e_ulp = 4.0 * np.finfo(float).eps * np.abs(E).max(axis=0)
        e_sd = E.std(axis=0)
        keep = (e_range > e_ulp) & (e_sd > 0)
        E = (E[:, keep] - E[:, keep].mean(axis=0)) / e_sd[keep]
        if E.shape[1] == 0:
            E = None
    if T - p < d + 2 or T - p < 3:
        raise ValueError(
            f"mi_impute: {T} rows are too few for a VAR({p}) on {d} variables"
        )
    return X, miss, Z, mu, sd, E, p, seed


def _bvar_impute(df, m, seed, n_lags, n_sweeps, exog, ridge):
    """``mi_impute(model="var")``; arguments as there, ``n_sweeps`` resolved."""
    from ..ci_tests.cit_test import stable_seed

    prep = _check_and_standardise(df, m, seed, n_lags, n_sweeps, exog, ridge)
    if prep is None:
        return [df.copy() for _ in range(int(m))]
    X, miss, Z, mu, sd, E, p, seed = prep
    out = []
    chain_stats = []
    for k in range(int(m)):
        rng = np.random.default_rng(stable_seed(seed, "mi", k))
        full = _var_gibbs_chain(
            Z, miss, p, int(n_sweeps), rng, E, ridge, chain_stats=chain_stats
        )
        full = full * sd + mu
        full[~miss] = X[~miss]
        frame = pd.DataFrame(full, index=df.index, columns=df.columns)
        frame.attrs["mi_stationarity"] = {
            "rejected_draws": chain_stats[-1]["rejected"],
            "kept_previous": chain_stats[-1]["kept"],
            "sweeps": chain_stats[-1]["sweeps"],
        }
        out.append(frame)
    kept = sum(s["kept"] for s in chain_stats)
    if kept > 0.1 * m * n_sweeps:
        warnings.warn(
            f"mi_impute: in {kept} of {int(m) * int(n_sweeps)} sweeps no "
            f"stationary VAR({p}) was found in {_MAX_STATIONARY_TRIES} posterior "
            "draws and the previous parameters were kept; the series look "
            "nonstationary (unit root or explosive), which the imputation model "
            "excludes. Consider differencing, or passing a trend basis as exog.",
            UserWarning,
            stacklevel=3,
        )
    return out
