# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Blocked cross-fitting folds and a leave-one-out ridge, in plain NumPy.

Used by the residual-score CI tests (``_residual_score`` re-exports these
names) and by the lag plot's parent adjustment, which must not need
scikit-learn.
"""

import numpy as np


def blocked_folds(n, n_splits=5, gap=0):
    """Yield ``(train_idx, eval_idx)`` pairs of contiguous blocks with embargo.

    The evaluation blocks partition ``range(n)``. The training set for a block
    is everything outside it, minus ``gap`` rows on each side.

    Parameters
    ----------
    n : int
        Number of (time-ordered) rows.
    n_splits : int
        Number of contiguous evaluation blocks.
    gap : int
        Embargo width. Rows within ``gap`` positions of an evaluation block are
        withheld from that block's training set.

    Yields
    ------
    (np.ndarray, np.ndarray)
        Training and evaluation index arrays.
    """
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2.")
    if gap < 0:
        raise ValueError("gap must be non-negative.")

    bounds = np.linspace(0, n, n_splits + 1).astype(int)
    all_idx = np.arange(n)
    for k in range(n_splits):
        lo, hi = bounds[k], bounds[k + 1]
        if lo == hi:
            continue
        eval_idx = all_idx[lo:hi]
        embargo_lo = max(0, lo - gap)
        embargo_hi = min(n, hi + gap)
        train_mask = np.ones(n, dtype=bool)
        train_mask[embargo_lo:embargo_hi] = False
        yield all_idx[train_mask], eval_idx


#: Ridge penalties searched by :class:`SplineSelectRidge` (efficient leave-one-out).
_LOO_ALPHAS = np.logspace(-3, 3, 13)


def _loo_ridge(X, Y):
    """Ridge with an unpenalized intercept, one penalty per column of ``Y`` by LOO.

    One eigendecomposition of the centred design's Gram matrix gives the exact
    leave-one-out error of every penalty in :data:`_LOO_ALPHAS` in closed form
    (hat-matrix diagonal), without dividing by small singular values. ``Y`` is
    ``(n, k)``; each column picks its own penalty. Returns
    ``(loo_mse (k,), coef (p, k), x_mean, y_mean)``.
    """
    n, p = X.shape
    k = Y.shape[1]
    x_mean, y_mean = X.mean(0), Y.mean(0)
    Xc, Yc = X - x_mean, Y - y_mean
    if p > n:
        # Wide design (a spline basis on several columns at small T): the n x n
        # dual Gram gives the same hat matrix and coefficients more cheaply.
        eig, U = np.linalg.eigh(Xc @ Xc.T)
        eig = np.clip(eig, 0.0, None)
        Uty = U.T @ Yc  # (n, k)
        inv = 1.0 / (eig[None, :] + _LOO_ALPHAS[:, None])  # (A, n)
        shrink = eig[None, :] * inv  # (A, n)
        lev = (U**2) @ shrink.T + 1.0 / n  # (n, A)
        W = (shrink[:, :, None] * Uty[None]).transpose(1, 0, 2).reshape(n, -1)
        fit = (U @ W).reshape(n, len(_LOO_ALPHAS), k)
        loo = np.mean(((Yc[:, None, :] - fit) / (1.0 - lev)[:, :, None]) ** 2, axis=0)
        best = np.argmin(loo, axis=0)
        coef = Xc.T @ (U @ (inv[best].T * Uty))  # (p, k)
        return loo[best, np.arange(k)], coef, x_mean, y_mean
    eig, V = np.linalg.eigh(Xc.T @ Xc)
    eig = np.clip(eig, 0.0, None)
    P = Xc @ V  # (n, p): principal-axis scores
    Pty = P.T @ Yc  # (p, k)
    inv = 1.0 / (eig[None, :] + _LOO_ALPHAS[:, None])  # (A, p)
    lev = (P**2) @ inv.T + 1.0 / n  # (n, A)
    W = (inv[:, :, None] * Pty[None]).transpose(1, 0, 2).reshape(p, -1)  # (p, A*k)
    fit = (P @ W).reshape(n, len(_LOO_ALPHAS), k)
    resid = Yc[:, None, :] - fit
    loo = np.mean((resid / (1.0 - lev)[:, :, None]) ** 2, axis=0)  # (A, k)
    best = np.argmin(loo, axis=0)  # first minimum, as a strict-< scan would pick
    coef = V @ (inv[best].T * Pty)  # (p, k)
    return loo[best, np.arange(k)], coef, x_mean, y_mean
