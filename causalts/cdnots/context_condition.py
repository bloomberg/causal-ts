# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Condition every CI test between observed variables on the context node C.

By default CDNOTS+ conditions on C only where the search has selected it, as a
parent or as a member of a separating set. A distribution shift that reaches
many variables is then absorbed only partly. :class:`ContextConditionedTest`
wraps the CI test so that every test between two observed variables also
conditions on the lag-0 C columns, while tests involving C itself -- the ones
that decide which variables C points to -- are passed through unchanged.
"""

from __future__ import annotations

import numpy as np

#: Values accepted by ``run_cdnots_plus(c_condition=...)``.
C_CONDITION_MODES = ("selected", "always", "auto")


class ContextConditionedTest:
    """CI-test proxy that adds the lag-0 C columns to conditioning sets.

    Column indices are those of the CDNOTS lag embedding: blocks of
    ``n_inst`` columns, lag 0 first, each block ending with its
    ``num_c_cols`` C columns. Both the window array and the deeper MCI array
    have that layout, so the C positions do not depend on which one is set as
    ``data``.

    A test is left unchanged when it is inactive or when ``x`` or ``y`` is a C
    column at any lag. Otherwise each lag-0 C column is appended unless it is
    already in the conditioning set or lies in the span of an intercept and
    the C columns the set already holds (any component, any lag, including
    those just appended) on the embedded rows -- e.g. a lagged copy of a
    ramp, or ``C2[t] = C1[t-1]``. Adding such a column carries no new context
    and makes the design singular for tests that invert a correlation matrix.
    A lagged copy of a step or block context is not in that span, so the
    lag-0 column is still added, and so is one that is missing on a row
    where the held columns are not (skipping it would admit that row). The
    span check is numerical and cached per
    (column, held set); a column sits at the same index, over the same rows,
    in the window and the deeper MCI array.

    Attribute reads and writes other than ``active`` go to the wrapped test,
    so ``data``, ``set_lag_structure`` and discrete indices behave as before.
    ``batch_test`` exists exactly when the wrapped test has it.
    """

    def __init__(self, base, n_inst, num_c_cols, active=True):
        if num_c_cols < 1:
            raise ValueError("ContextConditionedTest needs at least one C column")
        object.__setattr__(self, "_base", base)
        object.__setattr__(self, "_n_inst", int(n_inst))
        object.__setattr__(self, "_c0", int(n_inst) - int(num_c_cols))
        object.__setattr__(self, "active", bool(active))
        object.__setattr__(self, "_span", {})

    def _is_c(self, i):
        return int(i) % self._n_inst >= self._c0

    def extend(self, x, y, S, active=None):
        """Conditioning set passed to the wrapped test (``active`` overrides
        the current state, for rewriting records of an earlier phase)."""
        S = list(S) if S is not None else []
        on = self.active if active is None else active
        if not on or self._is_c(x) or self._is_c(y):
            return S
        held = [int(i) for i in S]
        held_c = [h for h in held if self._is_c(h)]
        add = []
        for c in range(self._c0, self._n_inst):
            if c in held or self._in_span(c, held_c + add):
                continue
            add.append(c)
        return S + add

    def _in_span(self, c, cols):
        """Is column ``c`` in the span of an intercept and columns ``cols``?"""
        if not cols:
            return False
        key = (c, tuple(sorted(cols)))
        if key in self._span:
            return self._span[key]
        data = getattr(self._base, "data", None)
        if data is None or max(cols + [c]) >= np.shape(data)[1]:
            return False  # not decidable on this array; do not cache
        A = np.asarray(data[:, cols], dtype=float).reshape(len(data), -1)
        b = np.asarray(data[:, c], dtype=float)
        a_ok = np.isfinite(A).all(axis=1)
        ok = np.isfinite(b) & a_ok
        inside = False
        # Skipping c must not admit a row where c is missing but the held
        # columns are present: the test would then use rows it should drop.
        if (a_ok & ~np.isfinite(b)).any():
            pass
        elif ok.sum() > len(cols) + 1:
            X = np.column_stack([np.ones(ok.sum()), A[ok]])
            bc = b[ok] - b[ok].mean()
            scale = np.linalg.norm(bc)
            if scale == 0:
                inside = True  # constant on these rows: the intercept spans it
            else:
                beta, *_ = np.linalg.lstsq(X, b[ok], rcond=None)
                inside = bool(np.linalg.norm(b[ok] - X @ beta) <= 1e-8 * scale)
        self._span[key] = inside
        return inside

    def rewrite_records(self, records, active):
        """CI records ``(x, y, S, p)`` with ``S`` as actually tested."""
        out = []
        for x, y, S, *rest in records:
            S2 = self.extend(x, y, S, active=active)
            out.append((x, y, type(S)(S2) if isinstance(S, tuple) else S2, *rest))
        return out

    def __call__(self, x, y, S=None, *args, **kwargs):
        return self._base(x, y, self.extend(x, y, S), *args, **kwargs)

    def __getattr__(self, name):
        base = object.__getattribute__(self, "_base")
        if name == "batch_test":
            fn = getattr(base, "batch_test")  # AttributeError if absent

            def batch_test(tests, *args, **kwargs):
                mapped = []
                for t in tests:
                    x, y, S, *rest = t
                    mapped.append((x, y, self.extend(x, y, S), *rest))
                return fn(mapped, *args, **kwargs)

            return batch_test
        return getattr(base, name)

    def __setattr__(self, name, value):
        if name == "active":
            object.__setattr__(self, name, bool(value))
        else:
            setattr(self._base, name, value)


#: Default family-wise threshold of the ``c_condition="auto"`` trend gate; the
#: per-variable threshold is this divided by the number of observed variables.
C_GATE_ALPHA = 1e-6


def trend_gate(obs, ctx, alpha=C_GATE_ALPHA, block=None):
    """Decide whether the observed series drift with the context columns.

    For each observed column, regress it on an intercept and the context
    columns and Wald-test the context coefficients with a Bartlett-kernel HAC
    covariance, so autocorrelation alone does not look like drift. The HAC
    bandwidth is the larger of the Newey-West rule ``floor(4 (n/100)^(2/9))``
    and Andrews' (1991) AR(1) plug-in, which widens the window as the
    residuals become more persistent; the Wald statistic is referred to a
    chi-square distribution. Known limit: on near-unit-root stationary series
    (AR coefficient >= 0.97) up to about a thousand rows the HAC variance is
    underestimated and the gate can fire spuriously, more often with many
    variables (e.g. most runs at 900 rows, AR 0.99, 30 variables). Firing
    then means conditioning every test on C; in tuning this cost about 0.015
    F1 at 300 rows and about 0.003 at 900 rows. Autocovariances are summed only within
    contiguous segments: rows of the same ``block`` with no dropped row in
    between. Rows with a missing value in the column or the context are
    dropped; context columns that are constant or collinear on the remaining
    rows are dropped before the sample-size check.

    Parameters
    ----------
    obs : array-like, shape (n, d)
        Observed variables.
    ctx : array-like, shape (n, k)
        Context (C) columns.
    alpha : float
        Family-wise threshold; the gate fires if the smallest per-variable
        p-value is below ``alpha / d``.
    block : array-like, shape (n,), optional
        Block labels of independently recorded segments (``block_id``).

    Returns
    -------
    (bool, float)
        Whether the gate fires, and the smallest per-variable p-value
        (``nan`` if no variable could be tested).
    """
    from scipy.stats import chi2

    obs = np.asarray(obs, dtype=float)
    ctx = np.asarray(ctx, dtype=float)
    if obs.ndim == 1:
        obs = obs[:, None]
    if ctx.ndim == 1:
        ctx = ctx[:, None]
    n_all, d = obs.shape
    block = np.zeros(n_all) if block is None else np.asarray(block)
    pmin = np.nan
    for j in range(d):
        keep = np.isfinite(obs[:, j]) & np.isfinite(ctx).all(axis=1)
        idx = np.flatnonzero(keep)
        y, z = obs[idx, j], ctx[idx]
        if len(y) < 3 or np.ptp(y) == 0:
            continue
        z = _independent_columns(z)
        n, k = len(y), z.shape[1]
        if k == 0 or n < k + 10:
            continue
        # segment starts: a dropped row or a block change breaks adjacency
        brk = np.r_[True, (np.diff(idx) != 1) | (block[idx][1:] != block[idx][:-1])]
        seg = np.cumsum(brk)
        p = _hac_wald_p(y, z, seg, chi2)
        if np.isfinite(p) and not p >= pmin:
            pmin = p
    fires = bool(np.isfinite(pmin) and pmin < alpha / d)
    return fires, pmin


def _independent_columns(z):
    """Orthonormal basis of the centred context columns (constants dropped).

    A column is constant if its range is within floating-point resolution of
    its own magnitude, so rescaling a context never changes the result. The
    basis comes from a pivoted QR with one relative rank tolerance, so the
    regression, its covariance and the Wald degrees of freedom all use the
    same retained span.
    """
    mag = np.abs(z).max(axis=0)
    keep = (mag > 0) & np.isfinite(mag)
    keep &= np.ptp(z, axis=0) > 64 * np.finfo(float).eps * np.where(keep, mag, 1)
    z = z[:, keep] / mag[keep]  # rescale first: no under/overflow below
    if z.shape[1] == 0:
        return z
    z = z - z.mean(axis=0)
    nrm = np.linalg.norm(z, axis=0)
    ok = (nrm > 0) & np.isfinite(nrm)
    z = z[:, ok] / nrm[ok]
    if z.shape[1] == 0:
        return z
    from scipy.linalg import qr

    q, r, _ = qr(z, mode="economic", pivoting=True)
    diag = np.abs(np.diag(r))
    rank = int((diag > 1e-8 * diag[0]).sum()) if diag[0] > 0 else 0
    return q[:, :rank] * np.sqrt(len(z))


def _hac_wald_p(y, z, seg, dist):
    """HAC Wald p-value for the context block (chi-square reference).

    ``z`` is centred and orthonormal (up to scale), so it is orthogonal to the
    intercept and ``X'X`` is diagonal.
    """
    n, k = z.shape
    X = np.column_stack([np.ones(n), z])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ beta
    same = seg[1:] == seg[:-1]  # pairs (t-1, t) inside one segment
    den = float(e[:-1][same] @ e[:-1][same])
    rho = float(e[1:][same] @ e[:-1][same]) / den if den > 0 else 0.0
    rho = min(max(rho, -0.99), 0.99)
    a = 4 * rho**2 / ((1 - rho) ** 2 * (1 + rho) ** 2)
    L = max(
        int(np.floor(4 * (n / 100) ** (2 / 9))),
        int(np.floor(1.1447 * (a * n) ** (1 / 3))),
    )
    L = min(L, n - 1)
    g = X * e[:, None]
    omega = g.T @ g
    for lag in range(1, L + 1):
        ok = seg[lag:] == seg[:-lag]
        if not ok.any():
            break
        gam = g[lag:][ok].T @ g[:-lag][ok]
        omega += (1 - lag / (L + 1)) * (gam + gam.T)
    # X'X is diagonal here (intercept orthogonal to the orthonormal context)
    xtx = np.diag(X.T @ X)
    V = omega / np.outer(xtx, xtx)
    b, Vc = beta[1:], V[1:, 1:]
    try:
        w = float(b @ np.linalg.solve(Vc, b))
    except np.linalg.LinAlgError:
        return np.nan
    if not (np.isfinite(w) and w >= 0):
        return np.nan
    return float(dist.sf(w, k))
