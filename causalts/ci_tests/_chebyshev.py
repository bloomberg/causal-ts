# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Numba Chebyshev-distance kernels for the CMIknn tests' NumPy backend.

``scipy.spatial.distance.cdist(..., "chebyshev")`` is single-threaded and the
tests then partition or compare a full T x T matrix. These kernels work row by
row without building that matrix (in parallel by default; ``CAUSALTS_NUMBA_PARALLEL=0``
makes them serial, see ``_numba``). A
Chebyshev distance is a max of ``|a - b|``, one correctly rounded subtraction
per coordinate, so it does not depend on the order of evaluation: the k-th
smallest distance and the counts below a radius equal the scipy results exactly.

The ``cheb_*`` functions return ``None`` when the kernels cannot run (numba
missing or failing); callers then keep the scipy path. Only float32/float64
input without NaN qualifies (:func:`usable`); anything else keeps the scipy path.
"""

import numpy as np

from ._numba import Kernel, float_kind

# The kernels call these helpers as module globals, set by _ensure_helpers(), not
# as closure variables: numba's cache key hashes closure contents, and a fresh
# dispatcher pickles with a random uuid, so a closure would miss the on-disk cache
# in every process (and add a new cache file each time). Globals are resolved at
# compile time and stay out of the key; the file's mtime still invalidates it.
_row = None
_select = None


def _ensure_helpers():
    global _row, _select
    if _row is None:
        _row, _select = _helpers()


def _helpers():
    from numba import njit

    # xt is the (D, T) transpose, so the inner loops run over contiguous rows.
    @njit
    def _row(xt, i, cont, disc, buf):
        T = xt.shape[1]
        for j in range(T):
            buf[j] = 0.0
        for ci in range(cont.shape[0]):
            row = xt[cont[ci]]
            xi = row[i]
            for j in range(T):
                buf[j] = max(buf[j], abs(row[j] - xi))
        for ci in range(disc.shape[0]):
            row = xt[disc[ci]]
            xi = row[i]
            for j in range(T):
                if row[j] != xi:
                    buf[j] = np.inf

    @njit
    def _select(a, k):
        """k-th smallest (0-based) of ``a`` in place: Hoare quickselect with a
        median-of-three pivot (numba's ``np.partition`` copies and is slower)."""
        lo = 0
        hi = a.shape[0] - 1
        while hi > lo:
            x, y, z = a[lo], a[(lo + hi) >> 1], a[hi]
            if x < y:
                p = y if y < z else (z if x < z else x)
            else:
                p = x if x < z else (z if y < z else y)
            i, j = lo, hi
            while i <= j:
                while a[i] < p:
                    i += 1
                while a[j] > p:
                    j -= 1
                if i <= j:
                    a[i], a[j] = a[j], a[i]
                    i += 1
                    j -= 1
            if k <= j:
                hi = j
            elif k >= i:
                lo = i
            else:
                return a[k]
        return a[k]

    return _row, _select


def _build_matrix(prange):
    _ensure_helpers()

    def matrix(xt, cont, disc, out):
        for i in prange(xt.shape[1]):
            _row(xt, i, cont, disc, out[i])

    return matrix


def _build_kth(prange):
    _ensure_helpers()

    def kth(xt, k, cont, disc, out):
        T = xt.shape[1]
        for i in prange(T):
            buf = np.empty(T, dtype=xt.dtype)
            _row(xt, i, cont, disc, buf)
            buf[i] = np.inf
            out[i] = _select(buf, k - 1)

    return kth


def _build_count(prange):
    _ensure_helpers()

    def count(xt, eps, cont, disc, out):
        T = xt.shape[1]
        for i in prange(T):
            buf = np.empty(T, dtype=xt.dtype)
            _row(xt, i, cont, disc, buf)
            e = eps[i]
            n = 0
            for j in range(T):
                if buf[j] <= e:
                    n += 1
            out[i] = n

    return count


def _build_msinf_knn(prange):
    _ensure_helpers()

    def msinf_knn(xt, kf, kint, frac, cont, disc, eps_out, k_out):
        T = xt.shape[1]
        for i in prange(T):
            buf = np.empty(T, dtype=xt.dtype)
            _row(xt, i, cont, disc, buf)
            buf[i] = np.inf
            others = 0
            zeros = 0
            for j in range(T):
                if np.isfinite(buf[j]):
                    others += 1
                if buf[j] == 0:
                    zeros += 1
            if frac:
                ki = np.int64(np.floor(kf * np.float64(others + 1)))
                ki = min(max(ki, 1), others)
            else:
                ki = min(others, kint)
            eps_out[i] = 0.0
            if ki > 0:
                e = _select(buf, ki - 1)
                eps_out[i] = e
                if e == 0:
                    ki = zeros
            k_out[i] = ki

    return msinf_knn


_MATRIX = Kernel("chebyshev_matrix", _build_matrix)
_MSINF_KNN = Kernel("chebyshev_msinf_knn", _build_msinf_knn)
_KTH = Kernel("chebyshev_kth", _build_kth)
_COUNT = Kernel("chebyshev_count", _build_count)


def usable(be, x):
    """Kernels may apply: NumPy backend, float32/float64 ``x`` without NaN."""
    return be.name == "numpy" and float_kind(x) and not np.isnan(x).any()


def _cols(D, disc):
    disc = np.asarray(sorted(set(disc)), dtype=np.int64)
    cont = np.asarray([c for c in range(D) if c not in set(disc)], dtype=np.int64)
    return cont, disc


def cheb_matrix(x, disc=()):
    """Chebyshev distances over the non-``disc`` columns; inf across strata.

    ``None`` if the kernel cannot run.
    """
    xt = np.ascontiguousarray(np.asarray(x).T)
    out = np.empty((x.shape[0], x.shape[0]), dtype=x.dtype)
    return out if _MATRIX(xt, *_cols(x.shape[1], disc), out) else None


def cheb_kth(x, k, dtype=None):
    """k-th smallest Chebyshev distance from each row to the other rows."""
    if not 1 <= int(k) <= x.shape[0]:
        raise ValueError(f"k={k} out of range for {x.shape[0]} points")
    xt = np.ascontiguousarray(np.asarray(x).T)
    out = np.empty(x.shape[0], dtype=x.dtype)
    if not _KTH(xt, int(k), *_cols(x.shape[1], ()), out):
        return None
    return out if dtype is None else out.astype(dtype, copy=False)


def cheb_count(x, eps, dtype, disc=()):
    """Rows within Chebyshev distance ``<= eps[i]`` of row i (itself included)."""
    xt = np.ascontiguousarray(np.asarray(x).T)
    eps = np.ascontiguousarray(eps, dtype=np.result_type(x, eps))
    out = np.empty(x.shape[0], dtype=np.int64)
    if not _COUNT(xt, eps, *_cols(x.shape[1], disc), out):
        return None
    return out.astype(dtype)


def msinf_knn(x, k, disc=()):
    """Per-row ``(eps, k_i)`` of ``cmiknn_mixed._msinf_knn`` without the T x T
    matrix: each row's distances (inf across strata, itself excluded) give its
    ``k_i`` from its number of finite distances, the ``k_i``-th smallest distance
    by quickselect (the same order statistic the matrix partition picks), and,
    where that radius is 0, ``k_i`` = the number of tied rows. ``None`` if the
    kernel cannot run, or for non-finite ``x`` or a ``k`` the kernel cannot take
    exactly (see :func:`_knn_k`); the matrix path then gives the result, or raises."""
    if not np.isfinite(x).all():
        return None
    T = x.shape[0]
    kargs = _knn_k(k, T)
    if kargs is None:
        return None
    xt = np.ascontiguousarray(np.asarray(x).T)
    eps = np.empty(T, dtype=x.dtype)
    k_i = np.empty(T, dtype=np.int64)
    ok = _MSINF_KNN(xt, *kargs, *_cols(x.shape[1], disc), eps, k_i)
    return (eps, k_i) if ok else None


#: Scalar types whose fractional ``k`` the matrix path multiplies in float64, the
#: kernel's arithmetic (a float32 scalar promotes exactly against float64 counts).
_FLOAT64_K = (float, int, np.float32, np.float64)
_INT_K_BOUND = 2**62


def _knn_k(k, T):
    """``(kf, kint, frac)`` for the kernel, decided in Python as the matrix path
    decides it, or ``None`` to leave ``k`` to the matrix path. The matrix path
    takes ``k < 1`` as a fraction of each stratum, ``floor(k * (n_i + 1))`` in the
    arithmetic of ``k``'s own type; otherwise it clips to ``int(k)`` (Python's
    arbitrary-precision integer; ``inf`` and ``nan`` raise). Only the cases the
    kernel's int64/float64 arithmetic reproduces exactly run there: a fractional
    ``k`` of a type in ``_FLOAT64_K`` whose product stays well inside int64, and
    an integer ``int(k)`` within +-2**62."""
    try:
        frac = bool(k < 1)
    except Exception:  # noqa: BLE001 - the matrix path raises it
        return None
    if frac:
        if type(k) not in _FLOAT64_K:
            return None
        kf = float(k)
        if not np.isfinite(kf) or abs(kf) * (T + 1) >= _INT_K_BOUND:
            return None
        return kf, 0, True
    try:
        kint = int(k)
    except Exception:  # noqa: BLE001 - inf, nan: the matrix path raises it
        return None
    if not -_INT_K_BOUND <= kint <= _INT_K_BOUND:
        return None
    return 0.0, kint, False
