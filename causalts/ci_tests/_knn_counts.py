# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Numba Frenzel-Pompe neighbour counts for :class:`~causalts.ci_tests.cmiknn.CMIknn`.

One brute-force max-norm pass per row gives the counts in the full, XZ, YZ and
Z spaces that the cKDTree queries compute, with the same float operations.
"""

import os
import threading

import numpy as np
from numba import njit, prange


def _cached_njit(**options):
    """``njit(cache=True, ...)``, or without the on-disk cache if numba finds no
    writable cache directory (it would otherwise raise at import)."""

    def decorate(func):
        try:
            return njit(cache=True, **options)(func)
        except RuntimeError:
            return njit(**options)(func)

    return decorate


@_cached_njit(nogil=True)
def _sub_max(a, i, j, cols):
    """Max-norm distance between rows i and j of ``a`` over ``cols`` (0 if none)."""
    m = 0.0
    for c in cols:
        v = abs(a[i, c] - a[j, c])
        if v > m:
            m = v
    return m


@_cached_njit(nogil=True)
def _select(w, k):
    """The k-th smallest (0-based) of ``w``, reordering ``w`` in place.

    Three-way quickselect (median-of-three pivot), so runs of equal values cost
    one pass. The k-th order statistic is one value however it is found, so this
    returns exactly what ``np.partition(w, k)[k]`` does, without the copy."""
    lo, hi = 0, w.shape[0] - 1
    while lo < hi:
        mid = (lo + hi) >> 1
        x, y, z = w[lo], w[mid], w[hi]
        if x < y:
            p = y if y < z else (z if x < z else x)
        else:
            p = x if x < z else (z if y < z else y)
        lt, i, gt = lo, lo, hi
        while i <= gt:
            v = w[i]
            if v < p:
                w[i] = w[lt]
                w[lt] = v
                lt += 1
                i += 1
            elif v > p:
                w[i] = w[gt]
                w[gt] = v
                gt -= 1
            else:
                i += 1
        if k < lt:
            hi = lt - 1
        elif k > gt:
            lo = gt + 1
        else:
            return p
    return w[k]


@_cached_njit(nogil=True)
def _kth_smallest(w, k, top, hist, buf):
    """The k-th smallest (0-based) of ``w``, all in ``[0, top]``, exactly.

    Values go to ``len(hist)`` buckets by ``floor(v * scale)``. That map never
    decreases, so every value in a lower bucket is smaller than every value in a
    higher one, and the answer is the (k - below)-th smallest of the one bucket
    where the cumulative count passes k. Only that bucket (a few values) is
    selected; the buckets cost two linear passes instead of a quickselect over
    all of ``w``. ``hist`` and ``buf`` are scratch (``len(buf) >= len(w)``)."""
    if k < 0 or k >= w.shape[0]:
        raise ValueError("kth index out of range")
    nb = hist.shape[0]
    scale = nb / top if top > 0.0 else 0.0
    if not (top > 0.0 and np.isfinite(top) and np.isfinite(scale)):
        buf[: w.shape[0]] = w
        return _select(buf[: w.shape[0]], k)
    hist[:] = 0
    for j in range(w.shape[0]):
        b = int(w[j] * scale)
        hist[b if b < nb else nb - 1] += 1
    below = 0
    b = 0
    while below + hist[b] <= k:
        below += hist[b]
        b += 1
    n = 0
    for j in range(w.shape[0]):
        bj = int(w[j] * scale)
        if (bj if bj < nb else nb - 1) == b:
            buf[n] = w[j]
            n += 1
    return _select(buf[:n], k - below)


@_cached_njit(nogil=True)
def _knn_counts_rows(a, x_cols, y_cols, z_cols, knn, lo, hi, k_xz, k_yz, k_z):
    """Frenzel-Pompe neighbour counts for rows lo..hi-1, by brute force in max norm.

    For each row i of ``a`` (T, dim), eps_i is the distance to its knn-th nearest
    other row in the full space, shrunk by 1e-9 so the counts below are strict.
    Writes the number of rows (itself included) within eps_i in the XZ, YZ and Z
    subspaces into k_xz, k_yz, k_z. This is what the cKDTree queries compute, with
    the same float operations, so the counts are identical; it is faster because
    each row's distances are computed once and shared by all four spaces.

    A max norm over a union of columns is the larger of the max norms over its
    parts (a maximum, so exact in floating point): the X, Y and Z column groups
    are each scanned once per pair, and the XZ, YZ and full distances are maxima
    of those three.
    """
    T = a.shape[0]
    d_full = np.empty(T)
    d_xz = np.empty(T)
    d_yz = np.empty(T)
    d_z = np.empty(T)
    hist = np.empty(max(16, T), np.int64)
    buf = np.empty(T)
    for i in range(lo, hi):
        top = 0.0
        for j in range(T):
            m_x = _sub_max(a, i, j, x_cols)
            m_y = _sub_max(a, i, j, y_cols)
            m_z = _sub_max(a, i, j, z_cols)
            m_xz = m_x if m_x > m_z else m_z
            m_yz = m_y if m_y > m_z else m_z
            d_xz[j] = m_xz
            d_yz[j] = m_yz
            d_z[j] = m_z
            m = m_xz if m_xz > m_yz else m_yz
            d_full[j] = m
            if m > top:
                top = m
        # The knn-th smallest distance is the knn-th neighbour (index 0 is i).
        eps = _kth_smallest(d_full, knn, top, hist, buf) * 0.999999999
        c_xz = 0
        c_yz = 0
        c_z = 0
        for j in range(T):
            if d_xz[j] <= eps:
                c_xz += 1
            if d_yz[j] <= eps:
                c_yz += 1
            if d_z[j] <= eps:
                c_z += 1
        k_xz[i] = c_xz
        k_yz[i] = c_yz
        k_z[i] = c_z


# Two separate functions, not one compiled twice: numba's on-disk cache keys on
# the Python function, so a shared one loads the serial build for both. The serial
# driver never touches numba's threading layer. The parallel one serves more
# threads; its launches go through _PARALLEL_LOCK because numba's default
# workqueue layer aborts the process on concurrent launches. Both release the
# GIL, as the cKDTree queries did, so other Python threads keep running.
@_cached_njit(nogil=True)
def _knn_counts_serial(a, x_cols, y_cols, z_cols, knn):
    T = a.shape[0]
    k_xz = np.empty(T, np.int64)
    k_yz = np.empty(T, np.int64)
    k_z = np.empty(T, np.int64)
    _knn_counts_rows(a, x_cols, y_cols, z_cols, knn, 0, T, k_xz, k_yz, k_z)
    return k_xz, k_yz, k_z


@_cached_njit(parallel=True, nogil=True)
def _knn_counts_parallel(a, x_cols, y_cols, z_cols, knn, n_blocks):
    T = a.shape[0]
    k_xz = np.empty(T, np.int64)
    k_yz = np.empty(T, np.int64)
    k_z = np.empty(T, np.int64)
    for b in prange(n_blocks):
        lo = b * T // n_blocks
        hi = (b + 1) * T // n_blocks
        _knn_counts_rows(a, x_cols, y_cols, z_cols, knn, lo, hi, k_xz, k_yz, k_z)
    return k_xz, k_yz, k_z


_PARALLEL_LOCK = threading.Lock()
# Set once a parallel kernel has run in this process; a child forked after that
# uses the serial kernel, because some threading layers (GNU OpenMP on Linux)
# abort a forked child that starts a parallel region. Results are the same.
_PARALLEL_STARTED = False
_FORKED_AFTER_PARALLEL = False


def _reset_parallel_lock():
    # A child forked while another thread held the lock would inherit it locked.
    global _PARALLEL_LOCK, _FORKED_AFTER_PARALLEL
    _PARALLEL_LOCK = threading.Lock()
    _FORKED_AFTER_PARALLEL = _FORKED_AFTER_PARALLEL or _PARALLEL_STARTED


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_parallel_lock)
