# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Numba MSinf radii and neighbour counts for
:class:`~causalts.ci_tests.cmiknn_mixed.CMIknnMixed`.

One brute-force pass per row gives what ``_msinf_knn``, ``CMIknn._strict_radius``
and the three ``_msinf_count`` calls compute, with the same float operations:
each pair's max-norm distance over the X, Y and Z columns, infinite where a
discrete column differs, is computed once and shared by the full, XZ, YZ and Z
spaces. A column is discrete in every subspace or in none, so masking each group
(X, Y, Z) by its own discrete columns (compared through per-row stratum labels) and taking maxima of the groups is the same
as masking each subspace by its own discrete columns. Maxima are exact in floating
point, so the distances, the ``k_i``-th order statistic and the ``<=`` counts equal
the per-subspace kernels' exactly.

The parallel launch shares :mod:`~causalts.ci_tests._knn_counts`'s lock and fork
flags (one parallel launch at a time per process; serial after a fork).
"""

import numpy as np
from numba import prange

from ._knn_counts import _cached_njit, _kth_smallest

#: ``CMIknn._strict_radius``'s float64 factor (``1 - 1e-9``) and float32 floor
#: coefficient (``4 * finfo(float32).eps``, a power of two, exact in float32).
_SHRINK64 = 1 - 1e-9
_FLOOR32 = 4 * float(np.finfo(np.float32).eps)


@_cached_njit(nogil=True)
def _shrink32(e, s):
    """``CMIknn._strict_radius`` for one float32 radius ``e`` and scale ``s``."""
    e = np.float32(e)
    s = np.float32(s)
    floor = np.float32(_FLOOR32) * (s + e)
    rel = e * np.float32(1e-6)
    sh = e - (rel if rel > floor else floor)
    if not sh > 0:
        sh = np.nextafter(e, np.float32(0.0))
    return sh if e > 0 else e


@_cached_njit(nogil=True)
def _group_dists(at, i, cont, label, out):
    """Row i's max-norm distances to every row over the columns ``cont`` of the
    (D, T) transpose ``at`` (0 without columns), inf where ``label`` differs.
    Column by column, so the inner loop runs over contiguous memory (3-4x faster
    than pair by pair); a maximum, so the order does not change the value.
    Differences in ``at``'s dtype, as the per-subspace kernels."""
    T = at.shape[1]
    for j in range(T):
        out[j] = 0.0
    for c in cont:
        row = at[c]
        xi = row[i]
        for j in range(T):
            v = abs(row[j] - xi)
            out[j] = v if v > out[j] else out[j]
    li = label[i]
    for j in range(T):
        if label[j] != li:
            out[j] = np.inf


@_cached_njit(nogil=True)
def _msinf_rows(
    at,
    cont,
    strata,
    kf,
    kint,
    frac,
    f32,
    scale,
    lo,
    hi,
    eps_out,
    eps_s_out,
    k_out,
    k_xz,
    k_yz,
    k_z,
):
    """MSinf radii and counts for rows lo..hi-1 of the (D, T) transpose ``at``.

    ``cont`` is three int64 arrays, the continuous columns of X, Y and Z;
    ``strata`` (3, T) int64 labels each row's values in the discrete columns of
    X, Y and Z (equal labels if and only if every such column is equal; see
    ``cmiknn_mixed._strata``). Per row i: ``k_i`` from the
    number of other rows in its stratum (``_msinf_knn``'s rule: a fraction ``kf``
    of the stratum if ``frac``, else ``kint``, capped by the stratum; 0 for a
    singleton), the raw radius ``eps_i`` (the ``k_i``-th smallest finite distance;
    0 if ``k_i == 0``; where it is 0, ``k_i`` becomes the number of tied rows),
    the strict radius (``_strict_radius``: ``* (1 - 1e-9)`` in float64, the scaled
    float32 shrink if ``f32``) and the rows (itself included) within it in the
    XZ, YZ and Z spaces.
    """
    xc, yc, zc = cont
    T = at.shape[1]
    d_x = np.empty(T)
    d_y = np.empty(T)
    d_z = np.empty(T)
    w = np.empty(T)
    hist = np.empty(max(16, T), np.int64)
    buf = np.empty(T)
    for i in range(lo, hi):
        _group_dists(at, i, xc, strata[0], d_x)
        _group_dists(at, i, yc, strata[1], d_y)
        _group_dists(at, i, zc, strata[2], d_z)
        top = 0.0
        n = 0
        zeros = 0
        for j in range(T):
            m = d_x[j] if d_x[j] > d_y[j] else d_y[j]
            m = m if m > d_z[j] else d_z[j]
            if j != i and m < np.inf:
                w[n] = m
                n += 1
                if m > top:
                    top = m
                if m == 0:
                    zeros += 1
        if frac:
            ki = np.int64(np.floor(kf * np.float64(n + 1)))
            ki = min(max(ki, 1), n)
        else:
            ki = min(n, kint)
        e = 0.0
        if ki > 0:
            e = _kth_smallest(w[:n], ki - 1, top, hist, buf)
            if e == 0:
                ki = zeros
        if f32:
            es = np.float64(_shrink32(e, scale[i]))
        else:
            es = e * _SHRINK64
        eps_out[i] = e
        eps_s_out[i] = es
        k_out[i] = ki
        c_xz = 0
        c_yz = 0
        c_z = 0
        for j in range(T):
            dz = d_z[j]
            if (d_x[j] if d_x[j] > dz else dz) <= es:
                c_xz += 1
            if (d_y[j] if d_y[j] > dz else dz) <= es:
                c_yz += 1
            if dz <= es:
                c_z += 1
        k_xz[i] = c_xz
        k_yz[i] = c_yz
        k_z[i] = c_z


# Two functions, not one compiled twice (see _knn_counts): numba's on-disk cache
# keys on the Python function. Both fill the output arrays and return True (the
# launcher's None means failure).
@_cached_njit(nogil=True)
def _msinf_serial(
    at, cont, strata, kf, kint, frac, f32, scale, eps, eps_s, k_i, k_xz, k_yz, k_z
):
    T = at.shape[1]
    _msinf_rows(
        at,
        cont,
        strata,
        kf,
        kint,
        frac,
        f32,
        scale,
        0,
        T,
        eps,
        eps_s,
        k_i,
        k_xz,
        k_yz,
        k_z,
    )
    return True


@_cached_njit(parallel=True, nogil=True)
def _msinf_parallel(
    at,
    cont,
    strata,
    kf,
    kint,
    frac,
    f32,
    scale,
    eps,
    eps_s,
    k_i,
    k_xz,
    k_yz,
    k_z,
    n_blocks,
):
    T = at.shape[1]
    for b in prange(n_blocks):
        lo = b * T // n_blocks
        hi = (b + 1) * T // n_blocks
        _msinf_rows(
            at,
            cont,
            strata,
            kf,
            kint,
            frac,
            f32,
            scale,
            lo,
            hi,
            eps,
            eps_s,
            k_i,
            k_xz,
            k_yz,
            k_z,
        )
    return True
