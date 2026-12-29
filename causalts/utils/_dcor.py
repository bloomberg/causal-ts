# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Distance correlation of two univariate samples, O(T log T) with numba and
O(T log^2 T) in plain NumPy.

Replaces the ``dcor`` package on our univariate call sites. The cross term runs
in a numba kernel when numba is installed (a Fenwick-tree pass, faster than
``dcor``'s own kernel) and falls back to a NumPy merge without it.
Follows the decomposition of Huo & Szekely (2016): with ``a_ij = |x_i - x_j|``
and ``b_ij = |y_i - y_j|``, every distance covariance estimator is a function of

* the row sums ``a_i.`` and ``b_i.``, from one sort and a cumulative sum;
* the cross term ``sum_ij a_ij b_ij``, which is twice the sum of
  ``(x_i - x_j)(y_i - y_j)`` over concordant pairs minus that sum over all
  pairs. The concordant sums come from one Fenwick-tree pass over the x-order
  (numba), or from a bottom-up merge over it with one ``searchsorted`` and
  ``cumsum`` per level and no Python loop over points (NumPy).

Memory is O(T). Results agree with ``dcor`` to about 1e-14, including its edge
cases: a constant sample gives 0, the unbiased estimator needs at least four
points (``nan`` and a NumPy ``RuntimeWarning`` below that), and non-finite
input gives ``nan``.
"""

from __future__ import annotations

import warnings

import numpy as np

from ..ci_tests._numba import Kernel

__all__ = [
    "distance_correlation",
    "distance_correlation_t_test",
    "u_distance_correlation_sqr",
    "u_distance_correlation_t_statistic",
]


def _as_float(v):
    """``v`` as float64. Integer arrays wider than 32 bits are first shifted
    by their median (a data value) in exact integer arithmetic; distances are
    shift invariant. So distinct integers beyond 2^53, such as 2^60 and
    2^60 + 1, stay distinct, and so does the bulk of a sample next to an
    extreme value on either side (shifting by the minimum, -2^60 in
    ``[-2^60, 0, 1, ..., 6]``, rounded the bulk to one value). Each offset
    is then rounded once, relative to its own size: integers stay distinct
    when their offsets from the median are float64-representable (any range
    below 2^53), and variation finer than 2^-53 of an offset is lost."""
    v = np.asarray(v)
    if v.dtype.kind not in "iu" or v.dtype.itemsize <= 4 or not v.size:
        return np.asarray(v, dtype=np.float64)  # exact already
    flat = v.reshape(-1)
    med = np.partition(flat, flat.size // 2)[flat.size // 2]
    u = flat.astype(np.uint64)  # two's complement for signed input
    mu = np.asarray(med).astype(np.uint64)
    # On each side of the median the offset lies in [0, 2^64): exact modulo
    # 2^64 in uint64, then rounded once by the uint64 -> float64 conversion.
    d = np.where(flat >= med, (u - mu).astype(np.float64), -(mu - u).astype(np.float64))
    return d.reshape(v.shape)


def _as_pair(x, y):
    """Two float64 vectors of equal length (a ``(T, 1)`` column is accepted)."""
    x = _as_float(x)
    y = _as_float(y)
    for v in (x, y):
        if v.ndim > 2 or (v.ndim == 2 and v.shape[1] != 1):
            raise ValueError(
                f"distance correlation here is univariate; got shape {v.shape}"
            )
    x, y = x.reshape(-1), y.reshape(-1)
    if x.size != y.size:
        raise ValueError(f"x and y differ in length ({x.size} != {y.size})")
    return x, y


def _dot(a, b):
    """``sum(a * b)`` with NumPy's pairwise summation (error ~log T ulps): BLAS
    ``dot`` accumulates in blocks, which on tied data with an outlier drifted
    by enough to move the score by 1e-8 at T = 2e5."""
    return float(np.sum(a * b))


def _split_cumsum(v):
    """Prefix sums of each row of ``v``, with a leading 0, as ``(hi, lo)``.

    Each value splits into a multiple of a power-of-two grid ``g``, coarse
    enough that every partial sum of those parts is an exact float (``hi``),
    plus the exact remainder below ``g`` (``lo``, summed normally). Every
    prefix sum is then accurate to about one ulp, where a plain ``cumsum``
    drifts: with ties, many small values added after a large one (an outlier)
    each round the same way, and the prefixes lost a few hundred ulps.
    """
    v = np.atleast_2d(v)
    count = max(v.shape[1], 1)
    m = np.max(np.abs(v), axis=1, keepdims=True) if v.shape[1] else np.zeros((1, 1))
    # 2^e > count * max|v|, so the grid parts' sums stay below 2^51 * g.
    e = np.frexp(np.maximum(m, np.finfo(np.float64).tiny) * count)[1]
    g = np.ldexp(1.0, e - 51)
    hi_part = np.round(v / g) * g
    lo_part = v - hi_part
    hi = np.zeros((v.shape[0], v.shape[1] + 1))
    lo = np.zeros_like(hi)
    np.cumsum(hi_part, axis=1, out=hi[:, 1:])
    np.cumsum(lo_part, axis=1, out=lo[:, 1:])
    return hi, lo


def _row_sums(xs):
    """``sum_j |x_i - x_j|`` for each ``i`` of the sorted vector ``xs``."""
    n = xs.size
    hi, lo = _split_cumsum(xs)
    hi, lo = hi[0], lo[0]
    k = np.arange(n)
    before = hi[:-1] + lo[:-1]  # sum of the elements before position k
    after = (hi[-1] - hi[1:]) + (lo[-1] - lo[1:])  # and after it
    return xs * k - before + after - xs * (n - 1 - k)


def _build_concordant(prange):
    """numba kernel of :func:`_concordant_numpy`: one pass over the x-order with
    a Fenwick tree over the y-ranks holding the sums of 1, x, y and x*y of the
    points seen so far, O(T log T). Writes point ``i``'s term to ``out[i]``;
    the caller sums them pairwise (a running total here lost ~1e-8 at T = 1e6).

    The node sums of x, y and x*y are compensated (Neumaier): with ties, many
    small values land on a node that already holds a large one (an outlier),
    and plain sums lose a few hundred ulps there, which the U-centring can
    amplify into 1e-8 of the score. Counts are exact integers in float64.
    """

    def concordant(xs, y_rank, ys, out):
        n = xs.shape[0]
        t1 = np.zeros(n + 1)
        tree = np.zeros((3, n + 1))  # sums of x, y, x*y per node
        comp = np.zeros((3, n + 1))  # their compensations
        val = np.empty(3)
        s = np.empty(3)
        sc = np.empty(3)
        for i in range(n):
            r = y_rank[i]
            c = 0.0
            s[:] = 0.0
            sc[:] = 0.0
            k = r  # prefix over ranks 0 .. r-1 (tree slots 1 .. r)
            while k > 0:
                c += t1[k]
                for q in range(3):
                    a = s[q]
                    b = tree[q, k]
                    t = a + b
                    if abs(a) >= abs(b):
                        sc[q] += (a - t) + b
                    else:
                        sc[q] += (b - t) + a
                    s[q] = t
                    sc[q] += comp[q, k]
                k -= k & -k
            sx = s[0] + sc[0]
            sy = s[1] + sc[1]
            sxy = s[2] + sc[2]
            xi = xs[i]
            yi = ys[i]
            out[i] = c * xi * yi - xi * sy - yi * sx + sxy
            val[0] = xi
            val[1] = yi
            val[2] = xi * yi
            k = r + 1
            while k <= n:
                t1[k] += 1.0
                for q in range(3):
                    a = tree[q, k]
                    b = val[q]
                    t = a + b
                    if abs(a) >= abs(b):
                        comp[q, k] += (a - t) + b
                    else:
                        comp[q, k] += (b - t) + a
                    tree[q, k] = t
                k += k & -k

    return concordant


_CONCORDANT = Kernel("dcor_concordant", _build_concordant, serial=True)


def _concordant_sum(xs, y_rank, ys):
    """Sum of ``(x_i - x_j)(y_i - y_j)`` over pairs with ``x_j < x_i`` in the
    sort order and ``y_j < y_i``, given the x-sorted ``xs`` and ``ys``.

    Runs the numba kernel when numba is available, else the NumPy merge.
    """
    out = np.empty(xs.size)
    if _CONCORDANT(xs, y_rank, ys, out):
        return float(np.sum(out))
    return _concordant_numpy(xs, y_rank, ys)


def _concordant_numpy(xs, y_rank, ys):
    """NumPy version of :func:`_concordant_sum`: a bottom-up merge over the
    x-order, one ``searchsorted`` and ``cumsum`` per level.

    Pairs tied in x or y have a zero product, so how the ties are broken does
    not matter.
    """
    n = xs.size
    pos = np.arange(n)
    # For each i, the sums over its dominated j of 1, x_j, y_j and x_j * y_j.
    w = np.stack([np.ones(n), xs, ys, xs * ys])
    acc = np.zeros((4, n))
    s = 1
    while s < n:
        blk = pos // (2 * s)
        left = (pos // s) % 2 == 0
        has_right = blk * 2 * s + s < n
        lidx = np.nonzero(left & has_right)[0]
        ridx = np.nonzero(~left)[0]
        if ridx.size:
            lkey = blk[lidx] * n + y_rank[lidx]
            order = np.argsort(lkey, kind="stable")
            lkey = lkey[order]
            ch, cl = _split_cumsum(w[:, lidx[order]])
            rb = blk[ridx]
            hi = np.searchsorted(lkey, rb * n + y_rank[ridx], side="left")
            lo = np.searchsorted(lkey, rb * n, side="left")
            acc[:, ridx] += (ch[:, hi] - ch[:, lo]) + (cl[:, hi] - cl[:, lo])
        s *= 2
    c, sx, sy, sxy = acc
    return float(np.sum(c * xs * ys - xs * sy - ys * sx + sxy))


def _pow2_scale(v):
    """``v`` times the power of two that puts ``max|v|`` in [0.5, 1): exact in
    binary (integer-valued data keeps exact sums) and keeps every later product
    clear of overflow and underflow. ``v`` must not be all zero."""
    return np.ldexp(v, -int(np.frexp(np.max(np.abs(v)))[1]))


def _terms(x, y):
    """``(sum_ij a_ij b_ij, a_i., b_i., sum_ij a_ij^2, sum_ij b_ij^2, x, y)``,
    the last two being the shifted and scaled samples the sums refer to.

    ``x`` and ``y`` are shifted by their middle order statistic first:
    distances are shift invariant, and the products in the sums lose precision
    on series far from zero. Shifting by a data value (not the mean) keeps
    integer-valued data integer, so its sums stay exact. Each is then scaled
    by a power of two (:func:`_pow2_scale`); the correlation is scale free.
    """
    n = x.size
    ox = np.argsort(x, kind="stable")
    oy = np.argsort(y, kind="stable")
    x = _pow2_scale(x - x[ox[n // 2]])
    y = _pow2_scale(y - y[oy[n // 2]])
    xs, ys = x[ox], y[ox]
    y_rank = np.empty(n, dtype=np.int64)
    y_rank[np.argsort(ys, kind="stable")] = np.arange(n)

    sx, sy = x.sum(), y.sum()
    all_xy = 2 * n * _dot(x, y) - 2 * sx * sy  # sum_ij (x_i-x_j)(y_i-y_j)
    cross = 4 * _concordant_sum(xs, y_rank, ys) - all_xy
    cross_xx = 2 * n * _dot(x, x) - 2 * sx * sx
    cross_yy = 2 * n * _dot(y, y) - 2 * sy * sy

    ax = np.empty(n)
    ax[ox] = _row_sums(xs)
    ay = np.empty(n)
    ay[oy] = _row_sums(y[oy])
    return cross, ax, ay, cross_xx, cross_yy, x, y


def _dcov_scaled(cross, a, b, n, unbiased):
    """Squared distance covariance times a positive constant of ``n`` alone.

    Unbiased: ``n(n-1)(n-2)(n-3)`` times
    ``cross / (n(n-3)) - 2 a.b / (n(n-2)(n-3)) + A B / (n(n-1)(n-2)(n-3))``;
    biased: ``n^4`` times ``cross / n^2 - 2 a.b / n^3 + A B / n^4``. The constant
    cancels in the correlation, and without the divisions integer-valued data
    gives exact sums, so a zero variance comes out exactly zero.
    """
    if unbiased:
        return (n - 1) * (n - 2) * cross - 2 * (n - 1) * _dot(a, b) + a.sum() * b.sum()
    return n * n * cross - 2 * n * _dot(a, b) + a.sum() * b.sum()


def _term_size(u, v):
    """Magnitude of the terms that cancel in :func:`_dcov_scaled` for samples
    ``u`` and ``v``, up to a constant: ``T^2 (T sum|u_i v_i| + sum|u| sum|v|)``.

    Each of its three terms is a sum of products of that size (the cross term
    expands ``(u_i - u_j)(v_i - v_j)``; ``a_i. <= T|u_i| + sum|u|``)."""
    n = float(u.size)
    return (
        n * n * (n * np.dot(np.abs(u), np.abs(v)) + np.abs(u).sum() * np.abs(v).sum())
    )


def _rel_error(cov, var_x, var_y, xc, yc):
    """Estimated relative rounding error of ``cov / sqrt(var_x var_y)`` from the
    fast terms, in units of float64 eps (``inf`` for a zero variance)."""
    if var_x == 0.0 or var_y == 0.0:
        return np.inf
    sx, sy = np.sqrt(abs(var_x)), np.sqrt(abs(var_y))
    return (
        _term_size(xc, yc) / (sx * sy)
        + 0.5 * _term_size(xc, xc) / abs(var_x)
        + 0.5 * _term_size(yc, yc) / abs(var_y)
    )


#: Accepted error of the fast path up to ``_TOL_FLAT_N`` points (see
#: :func:`_tolerance`).
_REL_ERROR_EPS_MAX = 1e-10
_TOL_FLAT_N = 2000
#: Cap on the accepted error relative to the score's null standard error,
#: which is about 1/T: the tolerance never exceeds ``_TOL_SE_FRACTION / T``.
_TOL_SE_FRACTION = 1e-3
_DIRECT_BLOCK = 1 << 20  # matrix entries per block of the direct fallback
#: Longest sample for the O(T^2) fallback (about 1.5 s at T = 20000); a longer
#: ill-conditioned sample keeps the fast result, with a warning.
_DIRECT_MAX_N = 20000


def _tolerance(n):
    """Accepted error of the fast score at sample length ``n``:
    ``min(1e-10 max(1, T / 2000)^3, 1e-3 / T)``.

    1e-10 up to 2000 points; then it grows with the O(T^2) fallback's cost,
    capped at 0.1% of the null standard error (5e-8 at T = 20000, 1e-9 at
    T = 1e6), so a numerical error stays far below the sampling noise that a
    test decision rests on.
    """
    grow = _REL_ERROR_EPS_MAX * max(1.0, n / _TOL_FLAT_N) ** 3
    return min(grow, _TOL_SE_FRACTION / n)


def _ratio(cov, var_x, var_y):
    den = np.sqrt(abs(var_x)) * np.sqrt(abs(var_y))
    return 0.0 if den == 0.0 else cov / den


def _fast_moments(x, y, unbiased):
    """``(cov, var_x, var_y, rel, xc, yc)`` from the O(T log T) terms, with
    ``rel`` the :func:`_rel_error` estimate times eps."""
    n = x.size
    cross, ax, ay, cross_xx, cross_yy, xc, yc = _terms(x, y)
    cov = _dcov_scaled(cross, ax, ay, n, unbiased)
    var_x = _dcov_scaled(cross_xx, ax, ax, n, unbiased)
    var_y = _dcov_scaled(cross_yy, ay, ay, n, unbiased)
    rel = _rel_error(cov, var_x, var_y, xc, yc) * np.finfo(np.float64).eps
    return cov, var_x, var_y, rel, xc, yc


def _fast_is_accurate(x, y, unbiased, r, rel, tol):
    """Whether the fast score ``r`` (estimate ``rel``) is within ``tol``.

    The estimate alone decides when it is under ``tol / 100``. Above that it is
    unreliable both ways: on heavy-tailed data it overstates the error 1000x or
    more (Cauchy pairs at T = 20000 estimated at 2e-7 erred by 4e-11), and on
    ties after an outlier it understated it up to 15x. There the score is
    recomputed on ``(-x, y)`` and ``(x, -y)``: equal in exact arithmetic, but
    sorted the other way with concordant and discordant pairs swapped, so their
    rounding differs, and the spread usually tracked the real error within ~2x.
    It is accepted when that spread is 3x inside ``tol`` and the estimate is at
    most ``tol`` (or, past ``_DIRECT_MAX_N`` points, where the alternative is a
    warning, at most ``100 * tol``). The spread only probes the concordant
    sums, not the negation-invariant variance terms, so it cannot vouch for an
    estimate above ``tol``: one shared 1e6 outlier at T = 20000, estimated at
    1.1x ``tol``, erred by 1.6x ``tol`` with all three evaluations within
    1e-11 of each other under NumPy 2.2 (other NumPy versions round its
    pairwise sums differently).
    """
    if rel <= tol / 100:
        return True
    if not rel <= (100 * tol if x.size > _DIRECT_MAX_N else tol):
        return False
    spread = max(
        abs(r - _ratio(*_fast_moments(-x, y, unbiased)[:3])),
        abs(r - _ratio(*_fast_moments(x, -y, unbiased)[:3])),
    )
    return spread * 3 <= tol


# Error-free transformations for the double-double ("dd", value = hi + lo,
# about 106 bits) arithmetic of the direct fallback.
_SPLITTER = 134217729.0  # 2^27 + 1 (Dekker)
#: Unit roundoff of the dd arithmetic below (2^-104, with slack for the
#: non-normalised intermediate sums).
_DD_EPS = 2.0**-104


def _two_sum(a, b):
    """Knuth's TwoSum: ``s + e == a + b`` exactly, ``s = fl(a + b)``."""
    s = a + b
    bv = s - a
    return s, (a - (s - bv)) + (b - bv)


def _two_prod(a, b):
    """Dekker's TwoProd: ``p + e == a * b`` exactly, ``p = fl(a * b)``."""
    p = a * b
    t = _SPLITTER * a
    ah = t - (t - a)
    al = a - ah
    t = _SPLITTER * b
    bh = t - (t - b)
    bl = b - bh
    return p, ((ah * bh - p) + ah * bl + al * bh) + al * bl


def _dd_div(h, lo, k):
    """``(h + lo) / k`` in dd, ``k`` a positive integer below 2^53."""
    q = h / k
    p, pe = _two_prod(q, float(k))
    return _two_sum(q, ((h - p) - pe + lo) / k)


def _abs_diff(u, v):
    """``|u_i - v_j|`` exactly, as ``(hi, lo)`` arrays of shape ``(len(u), len(v))``."""
    h, lo = _two_sum(u[:, None], -v[None, :])
    neg = h < 0
    return np.abs(h), np.where(neg, -lo, lo)


def _grid(bound):
    """Power-of-two grid ``g`` with ``bound < 2^51 g``: partial sums of up to
    ``2^51`` multiples of ``g`` whose magnitudes add up to at most ``bound``
    are exact floats."""
    return np.ldexp(1.0, int(np.frexp(max(bound, np.finfo(np.float64).tiny))[1]) - 51)


def _dd_sum(h, lo, bound, axis=None):
    """``sum(h + lo)`` along ``axis`` in dd, ``bound`` >= every ``sum(|h|)``.

    As in :func:`_split_cumsum`, twice: each ``h`` splits into a multiple of a
    grid whose partial sums are exact, a multiple of a finer grid (below the
    first, likewise exact), and a remainder about ``2^-104`` of ``bound``
    summed in float64, so the sum errs by about ``2^-104`` of ``|lo|``'s sum
    plus ``2^-150`` of ``bound``.
    """
    count = h.size if axis is None else h.shape[axis]
    g1 = _grid(bound)
    p1 = np.round(h / g1) * g1
    r1 = h - p1  # exact, |r1| <= g1 / 2
    g2 = _grid(count * g1 / 2)
    p2 = np.round(r1 / g2) * g2
    s, e = _two_sum(p1.sum(axis=axis), p2.sum(axis=axis))
    return _two_sum(s, e + ((r1 - p2).sum(axis=axis) + lo.sum(axis=axis)))


def _dd_per_entry(n):
    """Bound on the error of each dd-centred entry, as a multiple of the
    sample's range: the float64 sums of the exact differences' low parts and
    the dd roundings of the row sums, their total and the centring constants
    (each a few ``2^-104`` of the range; the totals' ``log2 T``-ulp sums)."""
    return (6 * np.log2(n) + 32) * _DD_EPS


def _centring_rel_error(n, span, var, per_entry):
    """Bound on the relative error of a score normalised by ``sqrt(var)``, from
    centring errors of ``per_entry * span`` in each of the ``T^2`` entries
    (``inf`` for a zero variance). By Cauchy-Schwarz,
    ``sum |a_ij| |db_ij| <= T ||a||_F max|db|``, so the covariance and the
    variance each move by at most ``T max|d| / ||.||_F`` relative."""
    if not var > 0:
        return np.inf
    return 2 * n * per_entry * span / np.sqrt(var)


def _dd_cumsum(f):
    """Prefix sums of ``f`` with a leading 0, in dd: :func:`_dd_sum`'s two
    grids, so the float64 part only sums remainders about ``2^-102 T^2`` of
    ``max|f|``."""
    n = f.size
    g1 = _grid(n * float(np.max(np.abs(f))))
    p1 = np.round(f / g1) * g1
    r1 = f - p1
    g2 = _grid(n * g1 / 2)
    p2 = np.round(r1 / g2) * g2
    c1, c2, c3 = (np.r_[0.0, np.cumsum(t)] for t in (p1, p2, r1 - p2))
    h, lo = _two_sum(c1, c2)
    return _two_sum(h, lo + c3)


def _dd_add(ah, al, bh, bl):
    h, lo = _two_sum(ah, bh)
    return _two_sum(h, lo + (al + bl))


def _dd_row_sums(v):
    """``sum_j |v_i - v_j|`` for every ``i`` in dd, O(T log T): on the sorted
    sample ``u`` (shifted by its median, exactly in dd), the ``k``-th row sum is
    ``u_k (2k - T + 1) - P_k + (P_T - P_{k+1})`` with ``P`` the prefix sums.
    Every term is at most ``T`` times the range, so the result errs by a few
    ``2^-104`` of that."""
    n = v.size
    o = np.argsort(v, kind="stable")
    w = v[o]
    uh, ul = _two_sum(w, -w[n // 2])
    ph, pl = _dd_add(*_dd_cumsum(uh), *_dd_cumsum(ul))
    coef = 2.0 * np.arange(n) - (n - 1)
    th, tl = _two_prod(uh, coef)
    th, tl = _dd_add(th, tl + ul * coef, -ph[:-1], -pl[:-1])
    th, tl = _dd_add(th, tl, *_dd_add(ph[-1], pl[-1], -ph[1:], -pl[1:]))
    rh, rl = np.empty(n), np.empty(n)
    rh[o], rl[o] = _two_sum(th, tl)
    return rh, rl


def _dd_centring(v, unbiased):
    """Centring constants ``c`` with ``A_ij = |v_i - v_j| - c_i - c_j`` (off
    the diagonal for U-centring), in dd: ``(c_hi, c_lo)``.

    U-centring: ``c_i = a_i. / (T-2) - a.. / (2 (T-1)(T-2))``; double
    centring: ``c_i = a_i. / T - a.. / (2 T^2)``.
    """
    n = v.size
    span = float(np.max(v) - np.min(v))
    rh, rl = _dd_row_sums(v)
    th, tl = _dd_sum(rh, rl, n * n * span)
    k1, k0 = ((n - 2), (n - 1) * (n - 2)) if unbiased else (n, n * n)
    qh, ql = _dd_div(rh, rl, k1)
    gh, gl = _dd_div(th, tl, 2 * k0)
    h, lo = _two_sum(qh, -gh)
    return _two_sum(h, lo + (ql - gl))


def _dd_centred_rows(v, c, s, e, unbiased, c0=0):
    """Rows ``s:e``, columns ``c0:``, of the centred distance matrix of ``v``,
    each entry computed in dd and rounded once to float64."""
    ch, cl = c
    dh, dl = _abs_diff(v[s:e], v[c0:])
    h, lo = _two_sum(dh, -ch[s:e, None])
    lo += dl - cl[s:e, None]
    h, lo2 = _two_sum(h, -ch[None, c0:])
    a = h + ((lo + lo2) - cl[None, c0:])
    if unbiased:  # U-centring leaves the diagonal out
        i = np.arange(e - s)
        a[i, s - c0 + i] = 0.0
    return a


def _blocks(n):
    step = max(1, _DIRECT_BLOCK // n)
    return [(s, min(s + step, n)) for s in range(0, n, step)]


def centred_distance_matrix(v, unbiased):
    """The U-centred (``unbiased``) or double-centred distance matrix of a 1-D
    sample, every entry accurate to ``_dd_per_entry(T)`` of the range. The
    matrix is that of ``_pow2_scale(v)`` (exact; keeps subnormal and
    near-overflow samples finite), which the caller must use for the range.

    For callers that reuse one sample's matrix many times (the lag plot's
    permutation tests); O(T^2) memory. ``v`` must not be all zero.
    """
    vs = _pow2_scale(np.asarray(v, dtype=np.float64).reshape(-1))
    c = _dd_centring(vs, unbiased)
    return np.vstack(
        [_dd_centred_rows(vs, c, s, e, unbiased) for s, e in _blocks(vs.size)]
    )


def _dcov_direct(x, y, unbiased):
    """``(cov, var_x, var_y, rel)`` from the centred distance matrices, up to
    one common positive factor, in row blocks: O(T^2) time, O(T) memory.

    Used only for the samples :func:`_dcor_sqr` flags, whose fast terms cancel
    badly. Every ``|x_i - x_j|`` is computed exactly and centred in
    double-double arithmetic, so each centred entry is accurate to
    ``_dd_per_entry(T)`` of the range (about 6e-30 at T = 20000), where float64
    centring loses up to ``(2 log2 T + 4) eps`` of it: for one point 1e12 away
    from the rest in x and another in y, that had moved the score by 2e-6,
    silently. ``rel`` bounds the resulting relative error of the score
    (:func:`_centring_rel_error`, plus about ``(2 log2 T + 4) eps`` for the
    float64 products). ``x`` and ``y`` are the raw samples scaled by a power of
    two. The matrices are symmetric, so only the upper block triangle is
    formed. Samples whose U-centred matrix is identically zero never get here
    (see :func:`_u_degenerate`).
    """
    n = x.size
    cx = _dd_centring(x, unbiased)
    cy = _dd_centring(y, unbiased)
    cov = var_x = var_y = 0.0
    for s, e in _blocks(n):
        a = _dd_centred_rows(x, cx, s, e, unbiased, c0=s)
        b = _dd_centred_rows(y, cy, s, e, unbiased, c0=s)
        m = e - s
        out = []
        for p in (a * b, a * a, b * b):
            # The diagonal block holds both (i, j) and (j, i); the rest of
            # the rows stands for its mirror image too. Row sums first: np.sum
            # over a 2-D block adds its rows in sequence, not pairwise.
            out.append(p[:, :m].sum(axis=1).sum() + 2 * p[:, m:].sum(axis=1).sum())
        cov += float(out[0])
        var_x += float(out[1])
        var_y += float(out[2])
    per_entry = _dd_per_entry(n)
    rel = (
        _centring_rel_error(n, float(np.max(x) - np.min(x)), var_x, per_entry)
        + _centring_rel_error(n, float(np.max(y) - np.min(y)), var_y, per_entry)
        + (2 * np.log2(n) + 4) * np.finfo(np.float64).eps
    )
    return cov, var_x, var_y, rel


def _dcor_sqr(x, y, unbiased):
    """Squared distance correlation, from the O(T log T) terms when they are
    accurate enough, else from :func:`_dcov_direct`.

    The fast terms expand ``sum_ij |x_i - x_j||y_i - y_j|`` into sums that can
    be far larger than the result: in a sample dominated by a few extreme
    points they cancel to a small difference, and float64 rounding then moves
    the result by 0.1 or more (``dcor`` has the same failure).
    :func:`_fast_is_accurate` decides, against :func:`_tolerance`. When not
    even the direct computation can certify that tolerance (a sample whose
    spread besides one or two extreme points is some 1e17 times smaller than
    their distance), the score is ``nan`` with a ``RuntimeWarning``: 0 would
    read as measured independence.
    """
    n = x.size
    tol = _tolerance(n)
    # Exact power-of-two rescaling first (the score is scale free): subnormal
    # samples become normal and the differences of opposite-signed values
    # near the float64 maximum no longer overflow.
    x, y = _pow2_scale(x), _pow2_scale(y)
    cov, var_x, var_y, rel, xc, yc = _fast_moments(x, y, unbiased)
    r = _ratio(cov, var_x, var_y)
    if _fast_is_accurate(x, y, unbiased, r, rel, tol):
        return float(r)
    from .._warnings import external_stacklevel

    if n > _DIRECT_MAX_N:
        warnings.warn(
            f"Distance correlation of a sample dominated by a few extreme "
            f"points: T={n} is too long to recompute exactly, so the score may "
            f"be off by more than {tol:.1g}.",
            RuntimeWarning,
            stacklevel=external_stacklevel(),
        )
        return float(r)
    cov, var_x, var_y, rel = _dcov_direct(_pow2_scale(x), _pow2_scale(y), unbiased)
    if not rel <= tol:
        warnings.warn(
            "Distance correlation: a sample varies, apart from one or two "
            "extreme points, by less than double-double arithmetic resolves "
            "against them; returning nan.",
            RuntimeWarning,
            stacklevel=external_stacklevel(),
        )
        return float("nan")
    return float(_ratio(cov, var_x, var_y))


def _degenerate(x, y):
    """Shared edge cases: ``nan`` for non-finite data, 0 for a constant sample,
    else ``None`` (compute)."""
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        return float("nan")
    if x.min() == x.max() or y.min() == y.max():
        return 0.0
    return None


def _u_degenerate(v):
    """True if one value is shared by every point of ``v`` but at most one below
    it and one above it (``v`` not constant, at least 4 points).

    Exactly these samples have an identically zero U-centred distance matrix
    (an exhaustive 50-digit check over every sample of 4 to 7 points with five
    distinct values found no other), so their unbiased score is 0 whatever the
    other sample, as for a constant. Computing it would normalise rounding
    noise into a correlation. The shared value must be the median.
    """
    c = np.partition(v, v.size // 2)[v.size // 2]
    return np.count_nonzero(v < c) <= 1 and np.count_nonzero(v > c) <= 1


def u_distance_correlation_sqr(x, y) -> float:
    """Unbiased (U-centred) squared distance correlation of two samples.

    Can be negative under independence. Fewer than four points give ``nan``
    with a NumPy ``RuntimeWarning``, as ``dcor`` does; so does non-finite
    input. Finite data can also give ``nan``, with a ``RuntimeWarning``, when
    the score cannot be computed to the tolerance (a sample whose spread
    besides one or two extreme points is some 1e17 times smaller than their
    distance). ``nan`` means "not measured", never independence: callers
    abstain on it (no test rejects, no lag or pair is selected by it).
    """
    x, y = _as_pair(x, y)
    if x.size <= 3:
        # dcor divides by n - 3 here; 0/0 keeps the warning under np.errstate.
        return float(np.float64(0.0) / np.float64(0.0))
    early = _degenerate(x, y)
    if early is not None:
        return early
    if _u_degenerate(x) or _u_degenerate(y):
        return 0.0
    return _dcor_sqr(x, y, unbiased=True)


def distance_correlation(x, y) -> float:
    """Usual (biased, V-statistic) distance correlation of two samples, in [0, 1].

    ``nan`` for empty or non-finite input, or (with a ``RuntimeWarning``) when
    the score cannot be computed to the tolerance; see
    :func:`u_distance_correlation_sqr`.
    """
    x, y = _as_pair(x, y)
    if x.size == 0:
        return float(np.float64(0.0) / np.float64(0.0))
    early = _degenerate(x, y)
    if early is not None:
        return early
    r2 = _dcor_sqr(x, y, unbiased=False)
    return float(np.sqrt(max(r2, 0.0))) if np.isfinite(r2) else float("nan")


def u_distance_correlation_t_statistic(r_u_sq: float, n: int) -> tuple[float, float]:
    """Szekely & Rizzo (2013) t statistic of an unbiased squared dcor ``r_u_sq``
    on ``n`` points, and its degrees of freedom.

    ``T_n = sqrt(v - 1) * R / sqrt(1 - R^2)`` with ``v = n(n-3)/2`` and
    ``df = v - 1``; under independence ``T_n`` is approximately Student-t(df).
    ``R = +-1`` gives ``+-inf`` (as ``dcor``); ``|R|`` beyond 1 by more than
    rounding (``1e-12``), a non-finite ``R`` or ``df <= 0`` (``n < 4``) give
    ``nan``.
    """
    df = n * (n - 3) / 2 - 1
    r = float(r_u_sq)
    if not (df > 0 and abs(r) <= 1 + 1e-12):
        return float("nan"), float(df)
    denom = 1 - r * r
    if denom <= 0:  # |R| = 1 up to rounding
        return float(np.copysign(np.inf, r)), float(df)
    return float(np.sqrt(df) * r / np.sqrt(denom)), float(df)


def tie_floor(observed, absolute=True):
    """Smallest permuted statistic that counts as reaching ``observed`` in a
    permutation test: ``observed`` less ``1e-12`` of itself and, with
    ``absolute`` (statistics on a fixed scale such as dcor's), ``1e-13``.

    A tie in exact arithmetic then counts however it rounds. Two-valued data
    give such ties often, and their last bits depend on the coding and the
    summation order: the same binary sample coded {0, 1} (exact sums) and
    {0.1, 0.2} gave squared scores up to 1.1e-15 apart, which decided about
    one in ten tied comparisons either way. The margin is far below any
    statistic's sampling noise.
    """
    return observed - (1e-12 * np.abs(observed) + (1e-13 if absolute else 0.0))


def distance_correlation_t_test(x, y) -> float:
    """One-sided p-value of the dcor t-test of independence, as
    ``dcor.independence.distance_correlation_t_test(x, y).pvalue``; ``nan``
    (abstain) when the score is ``nan``."""
    from scipy.stats import t as t_dist  # lazy: plotting imports this module

    r = u_distance_correlation_sqr(x, y)
    if not np.isfinite(r):
        return float("nan")
    t_stat, df = u_distance_correlation_t_statistic(r, len(np.ravel(x)))
    # 1 - cdf rather than sf: keeps dcor's values bit for bit (it saturates to 0).
    return float(1 - t_dist.cdf(t_stat, df=df))
