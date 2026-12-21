# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

import warnings

import numpy as np
from scipy.stats import gamma

from ._backend import backend_of, no_grad
from ._device import maybe_probe, resolve_backend, resolve_device
from ._numba import Kernel, float_kind
from .cit_test import CIT_Base


def _is_constant_t(x):
    """Array twin of ``cit_test.is_constant``: compares on the device, so a
    query moves one boolean to the host instead of the tested columns."""
    xp = backend_of(x).xp
    x = xp.reshape(x, (x.shape[0], -1))
    if x.shape[0] * x.shape[1] == 0:
        return False
    return bool(xp.all(xp.max(x, axis=0) == xp.min(x, axis=0)))


def normalize_gpu(a):
    """
    Normalize a tensor by subtracting the mean and dividing by the standard deviation.

    Args:
        a (array): Input torch tensor or numpy array.

    Returns:
        array: Normalized array, same type as ``a``.
    """
    xp = backend_of(a).xp
    m = xp.mean(a, axis=0)
    std = xp.std(a, axis=0, correction=1)
    std = xp.clip(std, min=1e-10)
    return (a - m) / std


def rbf_kernel_gpu(x, width="empirical"):
    """
    Compute the RBF kernel for a single variable.

    Args:
        x (torch.Tensor): Input tensor.
        width (str or float, optional): Kernel bandwidth ('empirical', 'median', or a float). Defaults to "empirical".

    Returns:
        torch.Tensor: RBF kernel matrix.
    """
    be = backend_of(x)
    xp = be.xp
    T = x.shape[0]
    if len(x.shape) == 1:
        x = xp.reshape(x, (-1, 1))

    if width == "empirical":
        if T < 200:
            width = 1.2
        elif T < 1200:
            width = 0.7
        else:
            width = 0.4
    elif width == "median":
        if T > 500:
            dist = be.pdist(x[:500])
        else:
            dist = be.pdist(x)
        positive_dists = dist[dist > 0]
        if len(positive_dists) == 0:
            width = 1.0
        else:
            width = xp.sqrt(xp.asarray(x.shape[1], dtype=xp.float32)) * be.median_lower(
                positive_dists
            )

    w = 1.0 / (width**2)
    if be.name == "numpy" and x.shape[1] == 1:
        fused = _rbf_1d_numpy(x[:, 0], -w)
        if fused is not None:
            return fused
    return xp.exp(-w * be.cdist(x, x) ** 2)


def _build_rbf_1d(prange):
    def kernel(x, s, divide, out):
        T = x.shape[0]
        for i in prange(T):
            xi = x[i]
            for j in range(T):
                d = abs(x[j] - xi)
                if divide:
                    out[i, j] = -(d * d) / s
                else:
                    out[i, j] = s * (d * d)

    return kernel


_RBF_1D = Kernel("rbf_1d", _build_rbf_1d)


def _rbf_1d_numpy(x, s, divide=False):
    """One-column RBF Gram (exponent in one numba pass, then NumPy's in-place
    ``exp``), or ``None``.

    ``exp(s * |x_i - x_j|**2)`` (KCI), or ``exp(-|x_i - x_j|**2 / s)`` with
    ``divide=True`` (SplitKCI). The same arithmetic as the scipy path, without
    its temporaries: for one column the float64 scipy distance cast back is the
    correctly rounded ``|x_i - x_j|``, then the same multiply or negate-divide
    and ``exp`` in the dtype NumPy would use. Returns ``None`` (use the general
    path) for input other than float32/float64, with NaN, if ``s`` would promote
    the result to another dtype, or if the kernel cannot run (see ``_numba``).
    """
    if not float_kind(x) or np.isnan(x).any():
        return None
    probe = -x[:1] / s if divide else s * x[:1]
    if probe.dtype != x.dtype:
        return None
    x = np.ascontiguousarray(x)
    out = np.empty((x.shape[0], x.shape[0]), dtype=x.dtype)
    if not _RBF_1D(x, x.dtype.type(s), bool(divide), out):
        return None
    # NumPy's own exp, in place: numba's (libm) differs from NumPy's SIMD exp by
    # an ulp on some CPUs (AVX-512), and the fallback path must match bit for bit.
    return np.exp(out, out=out)


_BLOCK = 64  # tile edge for the kernels that read a matrix and its transpose
# Smaller matrices run main's NumPy operations unchanged: starting the
# numba thread pool costs more than the pass itself there (T = 200: 0.6x).
_NUMBA_MIN_N = 300


def _build_colsum(prange):
    def kernel(K, out):
        n, m = K.shape
        for b in prange((m + _BLOCK - 1) // _BLOCK):
            j0 = b * _BLOCK
            j1 = min(j0 + _BLOCK, m)
            for j in range(j0, j1):
                out[j] = K[0, j]
            for i in range(1, n):
                for j in range(j0, j1):
                    out[j] += K[i, j]

    return kernel


def _build_center(prange):
    def kernel(K, c, T, add, out):
        n = K.shape[0]
        for i in prange(n):
            ci = c[i]
            for j in range(n):
                out[i, j] = K[i, j] - (c[j] + ci) / T + add

    return kernel


def _build_trace(prange):
    def kernel(A, B, perm, use_perm, rows):
        n = A.shape[0]
        for b in prange((n + _BLOCK - 1) // _BLOCK):
            i0 = b * _BLOCK
            i1 = min(i0 + _BLOCK, n)
            acc = np.zeros(i1 - i0)
            for j0 in range(0, n, _BLOCK):
                j1 = min(j0 + _BLOCK, n)
                for i in range(i0, i1):
                    s = 0.0
                    if use_perm:
                        ai = perm[i]
                        for j in range(j0, j1):
                            s += np.float64(A[ai, perm[j]]) * np.float64(B[j, i])
                    else:
                        for j in range(j0, j1):
                            s += np.float64(A[i, j]) * np.float64(B[j, i])
                    acc[i - i0] += s
            for i in range(i0, i1):
                rows[i] = acc[i - i0]

    return kernel


def _build_sym(prange):
    def kernel(A, two, out):
        n = A.shape[0]
        for b in prange((n + _BLOCK - 1) // _BLOCK):
            i0 = b * _BLOCK
            i1 = min(i0 + _BLOCK, n)
            for j0 in range(0, n, _BLOCK):
                j1 = min(j0 + _BLOCK, n)
                for i in range(i0, i1):
                    for j in range(j0, j1):
                        out[i, j] = (A[i, j] + A[j, i]) / two

    return kernel


_COLSUM = Kernel("kci_colsum", _build_colsum)
_CENTER = Kernel("kci_center", _build_center)
_TRACE = Kernel("kci_trace", _build_trace)
_SYM = Kernel("kci_sym", _build_sym)


def _square_float(K):
    return (
        isinstance(K, np.ndarray)
        and K.ndim == 2
        and K.shape[0] == K.shape[1]
        and K.shape[0] > 0
        and float_kind(K)
    )


def _apply_H_numpy(K):
    """``apply_H`` in two numba passes, or ``None``.

    The same float operations in the same order as the NumPy expression (column
    sums accumulated row by row, as NumPy reduces axis 0 of a C-ordered array;
    the grand total by NumPy), so the result is bit-identical.
    """
    if not _square_float(K) or K.shape[0] < _NUMBA_MIN_N:
        return None
    K = np.ascontiguousarray(K)
    T = K.shape[0]
    colsums = np.empty(T, dtype=K.dtype)
    if not _COLSUM(K, colsums):
        return None
    add = np.sum(colsums) / T**2
    out = np.empty_like(K)
    if not _CENTER(K, colsums, K.dtype.type(T), K.dtype.type(add), out):
        return None
    return out


def apply_H(K):
    """
    Center a kernel matrix using the centering matrix H = I - 1/n.

    Args:
        K (torch.Tensor): Kernel matrix.

    Returns:
        torch.Tensor: Centered kernel matrix.
    """
    if backend_of(K).name == "numpy":
        fused = _apply_H_numpy(K)
        if fused is not None:
            return fused
    xp = backend_of(K).xp
    T = K.shape[0]
    K_colsums = xp.sum(K, axis=0)
    K_allsum = xp.sum(K_colsums)
    return K - (K_colsums[None, :] + K_colsums[:, None]) / T + (K_allsum / T**2)


def _trace_ab(A, B, perm=None):
    """``trace(A[perm][:, perm] @ B)`` (``perm=None``: ``trace(A @ B)``).

    On NumPy, one parallel numba pass that sums ``A[i, j] * B[j, i]`` per row
    in float64, in a fixed order (so not dependent on the thread count), without
    forming the permuted copy; the result has ``A``'s dtype. It matches
    ``einsum("ij,ji->")`` to float rounding (NumPy's einsum accumulates
    float32 in float32, single-threaded). A failed kernel uses
    ``_trace_rows_numpy``, which gives the same bits. Torch, and matrices below
    ``_NUMBA_MIN_N`` (as on main): einsum.
    """
    be = backend_of(A)
    if (
        be.name == "numpy"
        and _square_float(A)
        and A.shape[0] >= _NUMBA_MIN_N
        and B.shape == A.shape
        and B.dtype == A.dtype
    ):
        A_c = np.ascontiguousarray(A)
        B_c = np.ascontiguousarray(B)
        rows = np.empty(A.shape[0])
        use_perm = perm is not None
        p = np.asarray(perm if use_perm else np.zeros(1), dtype=np.int64)
        if not _TRACE(A_c, B_c, p, use_perm, rows):
            rows = _trace_rows_numpy(A_c[perm][:, perm] if use_perm else A_c, B_c)
        return A.dtype.type(np.sum(rows))
    if perm is not None:
        A = A[perm][:, perm]
    return be.einsum("ij,ji->", A, B)


def _trace_rows_numpy(A, B):
    """``_TRACE``'s per-row sums without numba, bit for bit: exact float64
    products, summed in order (``cumsum``) within each ``_BLOCK``-wide tile, tile
    sums then added in order."""
    P = A.astype(np.float64) * B.T.astype(np.float64)
    acc = np.zeros(A.shape[0])
    for j0 in range(0, A.shape[0], _BLOCK):
        acc += np.cumsum(P[:, j0 : j0 + _BLOCK], axis=1)[:, -1]
    return acc


def _symmetrize(A):
    """``(A + A.T) / 2``; on NumPy one tiled numba pass, bit-identical."""
    if (
        backend_of(A).name == "numpy"
        and _square_float(A)
        and A.shape[0] >= _NUMBA_MIN_N
    ):
        A_c = np.ascontiguousarray(A)
        out = np.empty_like(A_c)
        if _SYM(A_c, A_c.dtype.type(2), out):
            return out
    return (A + A.T) / 2


# Partial symmetric eigen-solve (NumPy path, see ``_eigh_above``); limits
# measured on an M-series Mac (Accelerate).
_PARTIAL_MIN_N = 400  # below this a full solve is faster
_PARTIAL_MAX_FRAC = 0.1  # more wanted eigenpairs than this: full solve
_PARTIAL_K0 = 24  # first guess for the number of eigenpairs


def _keep_above(w, thresh, floor=None):
    """The rule ``kci_cind`` applies to a full spectrum: ``w > max(w) * thresh``
    (with a ``floor``: ``w > maximum(max(w) * thresh, floor)``, LinSig's rule)."""
    cut = np.max(w) * thresh
    if floor is not None:
        cut = np.maximum(cut, floor)
    return w > cut


def _eigh_full_kept(A, thresh, vectors, floor=None):
    be = backend_of(A)
    if vectors:
        w, V = be.eigh_safe(A)
        keep = _keep_above(w, thresh, floor)
        return w[keep], V[:, keep]
    w = be.eigvalsh_safe(A)
    return w[_keep_above(w, thresh, floor)]


# Certificate for the NumPy partial eigensolve (``_certify_kept``).
# ``_NUMPY_PARTIAL = False`` restores the full solve on NumPy (as
# ``_CUDA_PARTIAL`` on torch).
_NUMPY_PARTIAL = True
_CERT_BUDGET = 32  # kept low-rank part: error <= this * eps * sqrt(n) * top
# The last ``_certify_kept`` call: "result" (None = certified, else why not),
# the Cholesky level, the bounds; for tests and timing scripts.
_CERT_INFO = {}
_U64 = 2.0**-53  # unit roundoff of float64


def _gamma(m):
    """Higham's ``gamma_m = m u / (1 - m u)`` for float64."""
    return m * _U64 / (1 - m * _U64)


def _certify_kept(A, U, w, thresh, floor=None, below=None, vectors=True):
    """Prove that the pairs ``(w, U)`` a partial solve kept are the ones an
    exact eigensolve of the NumPy matrix ``A`` keeps; ``None`` if proved, else
    why not (the caller then runs the full solve). Everything runs in float64;
    ``A`` is taken exactly as given, so for float32 input the reference is the
    exact spectrum of the float32 matrix, i.e. a float64 solve.

    Count. With ``B = A - U diag(w) U^T`` and ``w > 0`` the update has rank
    ``k``, so Weyl gives ``lambda_{k+1}(A) <= lambda_max(B)`` for any ``U``.
    ``lambda_max(B) < c`` is proved by one Cholesky factorisation of
    ``(c - m) I - B``: a Cholesky that completes in floating point factors the
    matrix plus ``Delta`` with ``|Delta| <= gamma_{n+1}/(1-gamma_{n+1}) d d^T``,
    ``d_i = sqrt(C_ii)`` (Demmel 1989; Higham, Thm 10.5 - any summation order,
    so blocked LAPACK / cuSOLVER too), so ``||Delta||_2 <= alpha trace(C)``;
    the margin ``m`` covers that plus the rounding made forming ``B`` (gemm
    bound ``gamma_{k+2} |U| diag(w) |U|^T``, whose Frobenius norm is at most
    ``sum w_i ||u_i||^2``). From below, Courant-Fischer on ``span(U)`` gives
    ``lambda_k(A) >= lambda_min(U^T A U, U^T U)`` (a Rayleigh-Ritz value of
    the float64 product, minus its rounding). The cut is ``thresh * lambda_1``
    (or ``floor``); ``lambda_1`` lies between the top Rayleigh-Ritz value and
    ``c + max(w) ||U||^2``. If ``lambda_k`` is above the highest possible cut
    and ``lambda_{k+1} < c`` with ``c`` at most the lowest, exactly ``k``
    eigenvalues are above the cut.

    Vectors (``vectors=True``). The callers use ``U diag(w) U^T`` (KCI's
    product kernels are built from it), so its distance to the exact
    ``P A P`` (``P`` the projector on the top ``k`` eigenvectors) is bounded:
    with ``Ub`` the orthonormalised ``U``, ``Hb = Ub^T A Ub`` and the block
    residual ``Rb = A Ub - Ub Hb``, Davis-Kahan bounds the subspace angle by
    ``||Rb|| / delta``, ``delta = lambda_k lower bound - c`` (every other
    eigenvalue is below ``c``), and
    ``||U diag(w) U^T - P A P|| <= e_rec + 2 ||Rb|| (1 + mu / delta)``,
    with ``e_rec = ||U diag(w) U^T - Ub Hb Ub^T||`` and ``mu`` an upper bound
    on ``||B||_2`` (its Frobenius norm), which bounds ``|lambda_j(A)|`` for
    ``j > k`` (``B <= A`` and Weyl) and ``||(I - Ub Ub^T) A (I - Ub Ub^T)||``.
    Accepted if at most ``_CERT_BUDGET * eps * sqrt(n) * lambda_1`` (``eps``
    of ``A``'s dtype): about the rounding of one product ``A @ u``, below
    the normwise backward error a full ``eigh`` itself guarantees. To make
    ``delta`` the gap between kept and dropped eigenvalues rather than the
    distance to the cut, the Cholesky is tried first a quarter of the way from
    ``below`` (the largest Ritz value the solver dropped) to ``lambda_k``,
    then at the cut. If the bound misses the budget with ``mu = ||B||_F``, a
    second Cholesky proves ``lambda_min(B) > -c``, so ``mu = c``. A cluster straddling the cut fails here and falls back.
    The residual is the computed float64 one (its own rounding is at most
    ``gamma_n ||A||_F ||U||_F``): the vector bound is a rounding-level
    statement, the count is exact.
    """
    info = _CERT_INFO
    info.clear()

    def _done(reason):
        # The verdict is returned from a local, never read back from the shared
        # diagnostics dict, which another thread may clear meanwhile.
        info["result"] = reason
        return reason

    n, k = U.shape
    if k == 0 and (floor is None or not float(floor) > 0):
        return _done("nothing kept")
    from scipy.linalg import lapack

    A64 = np.asarray(A, dtype=np.float64)
    U64 = np.asarray(U, dtype=np.float64)
    w64 = np.asarray(w, dtype=np.float64)
    eps = float(np.finfo(A.dtype).eps)

    def frob(x):
        return float(np.linalg.norm(x))

    def shift(x, s):
        np.einsum("ii->i", x)[...] += s  # writable diagonal view, any layout

    def chol_ok(C):
        # C.T is Fortran-ordered: factored in place, no copy.
        Lf, bad = lapack.dpotrf(C.T, lower=1, overwrite_a=1, clean=0)
        return bad == 0 and bool(np.all(np.isfinite(np.diagonal(Lf))))

    def cut_of(top):
        c = thresh * top
        return c if floor is None else max(c, floor)

    thresh = float(thresh)
    floor = None if floor is None else float(floor)
    if k == 0:
        # Nothing above the cut (LinSig's floor path when Z carries no
        # information): the cut is at least ``floor``, so proving
        # lambda_1(A) < floor (Weyl with B = A, one Cholesky of
        # (floor - m) I - A) proves the empty set. No product rounding enters.
        nA = frob(A64)
        dmax = float(np.max(np.abs(np.diagonal(A64))))
        a1 = _gamma(n + 1)
        alpha = a1 / (1 - a1)
        fd = 1.01 * _U64 * (nA + abs(floor) + dmax)
        m = 1.05 * (alpha * abs(n * floor - float(np.trace(A64))) + fd) + 1e-300
        C = -A64  # a new C-contiguous array
        shift(C, floor - m)
        ok = chol_ok(C)
        del C
        info.update(k=0, level=1.0, margin=m / floor, tries=1)
        return _done(None if ok else "eigenvalue above the floor not excluded")
    wv = w64
    AU = A64 @ U64
    H = U64.T @ AU
    G = U64.T @ U64
    H, G = (H + H.T) / 2, (G + G.T) / 2
    u2 = np.diagonal(G).copy()  # ||u_i||^2
    nA = frob(A64)
    hv, gv = np.linalg.eigvalsh(H), np.linalg.eigvalsh(G)
    # Rounding of the float64 products and of the k x k eigensolves.
    dH = _gamma(2 * n + 2) * nA * u2.sum() + 4 * k * _U64 * np.linalg.norm(H)
    dG = _gamma(n + 1) * u2.sum() + 4 * k * _U64 * np.linalg.norm(G)
    g_lo, g_hi = gv[0] - dG, gv[-1] + dG
    if not (np.all(np.isfinite(hv)) and g_lo > 0.5):
        return _done("kept vectors not independent")
    if not hv[0] - dH > 0:
        return _done("kept values not positive")
    lam_k = (hv[0] - dH) / g_hi  # <= lambda_min(H, G) <= lambda_k(A)
    lam_1 = (hv[-1] - dH) / g_hi  # <= lambda_1(A)
    cut_lo = cut_of(lam_1)
    info.update(lam_k=lam_k / cut_lo, k=k)
    # lambda_1(A) <= lambda_max(B) + lambda_max(U diag(w) U^T) < c + max(w) g_hi
    if not lam_k > cut_of(cut_lo + wv.max() * g_hi):
        return _done("kept value within rounding of the cut")

    Wt = U64 * w64

    def make_B():
        return A64 - Wt @ U64.T

    B = make_B()
    dB = np.diagonal(B)
    trB, nB = float(dB.sum()), frob(B)
    f = 1.01 * (_gamma(k + 2) * float(np.sum(wv * u2)) + _U64 * nB)
    dmax = float(np.max(np.abs(dB)))
    a1 = _gamma(n + 1)
    alpha = a1 / (1 - a1)
    levels = [cut_lo]
    if vectors and below is not None and np.isfinite(below):
        mid = float(below) + 0.25 * (lam_k - float(below))
        if mid < cut_lo:
            levels = [mid, cut_lo]
    for i, level in enumerate(levels):
        # trace((level - m) I - B) <= n level - trace(B), up to its rounding.
        # Plus the rounding of the diagonal shift (u per diagonal entry).
        fd = f + 1.01 * _U64 * (abs(level) + dmax)
        m = 1.05 * (alpha * abs(n * level - trB) + fd) + 1e-300
        C = B if i == len(levels) - 1 else make_B()
        C *= -1
        shift(C, level - m)
        ok = chol_ok(C)
        del C
        info.update(level=level / cut_lo, margin=m / cut_lo, tries=i + 1)
        if not ok:
            continue  # lambda_{k+1} may be above this level: try the cut
        if not lam_k > cut_of(level + wv.max() * g_hi):
            break
        if not vectors:
            return _done(None)
        R = AU - U64 * w64
        RtR = R.T @ R
        rn = np.sqrt(max(np.linalg.eigvalsh((RtR + RtR.T) / 2)[-1], 0.0))
        Gi = np.linalg.inv(G)
        GiH = Gi @ H
        d1 = np.linalg.norm(np.diag(wv) - GiH, 2)
        e_rec = g_hi * np.linalg.norm(np.diag(wv) - GiH @ Gi, 2)
        rb = (rn + np.sqrt(g_hi) * d1) / np.sqrt(g_lo)
        delta = lam_k - level
        top = level + wv.max() * g_hi
        budget = _CERT_BUDGET * eps * np.sqrt(n) * top
        bound = e_rec + 2 * rb * (1 + (nB + f + e_rec) / delta)
        if bound > budget and level > 0:
            # ||B||_F overstates ||B||_2 (the eigenvalues just below the cut
            # add up): prove lambda_min(B) > -level with a second Cholesky,
            # of (level - m2) I + B, so that ||B||_2 < level.
            m2 = 1.05 * (alpha * abs(n * level + trB) + fd) + 1e-300
            C = make_B()
            shift(C, level - m2)
            if chol_ok(C):
                bound = e_rec + 2 * rb * (1 + (level + e_rec) / delta)
            del C
            info["tries"] = i + 2
        info.update(bound=bound / top, budget=budget / top, gap=delta / cut_lo)
        if bound <= budget:
            return _done(None)
        return _done("gap too small for the vectors")
    return _done("eigenvalue above the cut not excluded")


def _arpack_maxiter(k):
    """ARPACK restart budget. SciPy's default (``10 * n``) lets a run that never
    converges cost far more than the full solve it falls back to; clean runs
    need a few dozen restarts at most."""
    return max(300, 20 * k)


def _eigh_above(A, thresh, vectors=True, k_hint=None, floor=None):
    """Eigenpairs of the symmetric NumPy matrix ``A`` with eigenvalue above
    ``max(eigenvalue) * thresh``, ascending: what a full ``eigh`` followed by
    that cut keeps, without computing the rest. With ``floor`` the cut is
    ``maximum(max(eigenvalue) * thresh, floor)``.

    ``kci_cind`` keeps a few dozen of ``T`` eigenpairs of kernel matrices with
    fast-decaying spectra. A full ``eigh`` spends most of its time reducing the
    whole matrix to tridiagonal form, so even a subset driver (``evr``) saves
    only ~25% there; Lanczos (ARPACK ``eigsh``, ``tol=0``, a fixed start
    vector) finds the top ``k`` pairs from matrix-vector products, ~15-20x
    faster at ``T`` = 1000-3000.

    ``k`` grows until the smallest of the ``k`` found eigenvalues is at or below
    the cut. A Lanczos run can miss an eigenvalue (a repeated one, or one its
    start vector barely touches), and no second Lanczos run can rule that out,
    so the kept pairs are proved by ``_certify_kept``: the count by one
    float64 Cholesky factorisation (a missed eigenvalue above the cut makes it
    fail), the vectors by a residual-over-gap bound. A cost of ``n^3 / 3``
    flops, ~25x less than the full ``eigh``. Not proved (an eigenvalue
    within rounding of the cut, a cluster straddling it, a missed one): the
    full solve. The kept set is then exactly that of a float64 solve; for
    float32 input the full float32 solve itself can be one off there (an
    eigenvalue at ``1e-5 * max`` carries about 1% float32 rounding error).

    Anything else (small or non-float input, a non-positive or non-finite top
    eigenvalue, more than ``_PARTIAL_MAX_FRAC * n`` pairs needed, an ARPACK
    error) runs the full solve, so the edge cases (a constant variable, a zero
    matrix) behave exactly as before.
    """
    if backend_of(A).name == "torch":
        return _eigh_above_torch(A, thresh, vectors, k_hint, floor)
    n = A.shape[0]
    if not _NUMPY_PARTIAL or not _square_float(A) or n < _PARTIAL_MIN_N:
        return _eigh_full_kept(A, thresh, vectors, floor)
    from scipy.sparse.linalg import eigsh

    k_max = int(_PARTIAL_MAX_FRAC * n)
    k = _PARTIAL_K0 if k_hint is None else int(k_hint)
    if k > k_max:
        return _eigh_full_kept(A, thresh, vectors, floor)
    k = max(k, 1)
    v0 = np.random.default_rng(0).standard_normal(n).astype(A.dtype)
    while True:
        try:
            w, V = eigsh(A, k=k, which="LA", tol=0, v0=v0, maxiter=_arpack_maxiter(k))
        except Exception:  # noqa: BLE001 - ARPACK no-convergence and the like
            break
        order = np.argsort(w)
        w, V = w[order], V[:, order]
        top = w[-1]
        if not (np.isfinite(top) and top > 0):
            break
        cut = top * thresh
        if floor is not None:
            cut = max(cut, floor)
        if w[0] <= cut:
            keep = w > cut
            below = float(np.max(w[~keep]))
            if _certify_kept(A, V[:, keep], w[keep], thresh, floor, below, vectors):
                break  # not proved: the full solve
            return (w[keep], V[:, keep]) if vectors else w[keep]
        # Not at the cut yet. Asking for more pairs than lie above it is what
        # makes Lanczos slow (they sit in a cluster at the noise floor), so
        # extrapolate the decay of the last few found ones.
        k_new = 2 * k
        m = min(8, k - 1)
        if m >= 1 and w[0] > 0 and w[m] > w[0]:
            rate = np.log(w[m] / w[0]) / m  # per eigenvalue, > 0
            need = np.log(w[0] / cut) / rate
            if not np.isfinite(need) or k + need > k_max:
                break  # a slow decay: a full solve is cheaper
            k_new = k + int(np.ceil(1.3 * need)) + 6
        k_new = max(min(k_new, 4 * k), k + 4)
        if k_new > k_max:  # a full solve is cheaper than that many pairs
            break
        k = k_new
    return _eigh_full_kept(A, thresh, vectors, floor)


# Partial symmetric eigen-solve on CUDA (torch path, see ``_eigh_above_torch``).
# Module flags, read at call time: ``_CUDA_PARTIAL = False`` restores the full
# solve everywhere; ``_CUDA_PARTIAL_FORCE = True`` runs the partial solve on any
# torch device (tests run it on the CPU).
_CUDA_PARTIAL = True
_CUDA_PARTIAL_FORCE = False
# Below this the full solve, unchanged: on an L4 (torch 2.6) the partial solve
# gains from about n = 1000 (1.4x at 1000, 2.5x at 1500, 4.2x at 2000; none at
# 750, where cuSOLVER's float32 path is already fast).
_CUDA_PARTIAL_MIN_N = 1000
_SUB_K0 = 40  # first guess for the count (block columns are cheap on CUDA)
_SUB_OVERSAMPLE = 24  # block columns beyond the wanted pairs
_SUB_MAX_ITER = 30
_SUB_RTOL = 0.5  # residual target: _SUB_RTOL * eps * sqrt(n) * max eigenvalue
_SUB_KAPPA = 0.5  # pairs above _SUB_KAPPA * cut must converge
_LANCZOS_CHECKS = (16, 32, 48)  # deflated-top Lanczos: steps at which to test
# Residual-energy safeguard (``_moment_safeguard``), with B the residual of the
# kept pairs: accept only if ||B||_F^2 <= _SAFE_EPS2 * sum(theta^2),
# ||B||_F^2 <= _SAFE_S2_CUT * cut^2 and ||B^2||_F^2 <= _SAFE_S4_CUT * cut^4.
_SAFE_EPS2 = 1e-7
_SAFE_S2_CUT = 1e3
_SAFE_S4_CUT = 1e2
# The last ``_subspace_eigh_above`` call: "result" ("ok" or why it gave up),
# steps, block size, residual; for tests and timing scripts.
_SUB_INFO = {}


def _torch_partial_ok(A, force=False):
    """Whether ``_eigh_above_torch`` solves the torch matrix ``A`` partially:
    CUDA (or ``force`` / ``_CUDA_PARTIAL_FORCE``), a square float32/float64
    matrix of at least ``_CUDA_PARTIAL_MIN_N`` rows, and no TF32 matmuls
    (their 10-bit mantissa would move the kept eigenvalues)."""
    be = backend_of(A)
    if be.name != "torch" or not _CUDA_PARTIAL:
        return False
    torch = be.torch
    if (
        A.ndim != 2
        or A.shape[0] != A.shape[1]
        or A.dtype not in (torch.float32, torch.float64)
        or A.shape[0] < _CUDA_PARTIAL_MIN_N
    ):
        return False
    if force or _CUDA_PARTIAL_FORCE:
        return True
    if A.device.type != "cuda":
        return False
    if A.dtype == torch.float32 and (
        torch.backends.cuda.matmul.allow_tf32
        or torch.get_float32_matmul_precision() != "highest"
    ):
        return False
    return True


def _cut_torch(w, thresh, floor):
    """The old torch path's cut, ``max(w) * thresh`` in ``w``'s dtype (with a
    ``floor``: ``maximum(max(w) * thresh, floor)``)."""
    torch = backend_of(w).torch
    cut = torch.max(w) * thresh
    if floor is not None:
        cut = torch.maximum(cut, torch.as_tensor(floor, dtype=w.dtype, device=w.device))
    return cut


def _eigh_full_kept_torch(A, thresh, vectors, floor=None):
    """The old torch path: a full ``eigh_safe`` (``eigvalsh_safe``), then the cut."""
    be = backend_of(A)
    if vectors:
        w, V = be.eigh_safe(A)
        keep = w > _cut_torch(w, thresh, floor)
        return w[keep], V[:, keep]
    w = be.eigvalsh_safe(A)
    return w[w > _cut_torch(w, thresh, floor)]


def _eigh_above_torch(A, thresh, vectors=True, k_hint=None, floor=None, force=False):
    """``_eigh_above`` for a torch matrix: the eigenpairs above
    ``max(eigenvalue) * thresh`` (or ``floor``), ascending. Off the gate
    (``_torch_partial_ok``) it is exactly a full ``eigh_safe`` followed by
    the cut. On the gate (CUDA) the kept count is not certified: an accepted
    result can omit pairs above the cut.

    On CUDA a full ``eigh`` costs ~23 ms at ``n`` = 1500 (float32, L4) while
    a few matrix products of ``A`` with a ``n x ~50`` block cost well under a
    millisecond, so ``_subspace_eigh_above`` finds the wanted pairs by block
    subspace iteration with Rayleigh-Ritz. The deflated-Lanczos trigger and the
    residual-energy safeguard (``_moment_safeguard``) decide whether the
    partial result is accepted; otherwise it returns ``None`` (here: the full
    solve).
    """
    if not _torch_partial_ok(A, force):
        return _eigh_full_kept_torch(A, thresh, vectors, floor)
    got = _subspace_eigh_above(A, thresh, k_hint, floor)
    if got is None:
        return _eigh_full_kept_torch(A, thresh, vectors, floor)
    w, V = got
    return (w, V) if vectors else w


def _subspace_eigh_above(A, thresh, k_hint=None, floor=None):
    """Block subspace iteration with Rayleigh-Ritz for the eigenpairs of the
    symmetric torch matrix ``A`` above the cut; ``(w, V)`` ascending, or
    ``None`` when the result is not trusted (the caller then runs the full
    solve).

    Each step multiplies ``A`` into an orthonormal ``n x b`` block ``Q``
    (``b`` = wanted pairs + ``_SUB_OVERSAMPLE``), solves the ``b x b``
    projected problem on the CPU in float64, and re-orthonormalises ``A U``
    (``U`` the Ritz vectors). The start block is drawn on the CPU from a fixed
    seed, so a matrix gives the same result on every run. The first step only
    iterates: the start block's Ritz values say little about the top
    eigenvalue, hence the cut.

    * Ritz values never exceed the matching eigenvalues (interlacing), so if
      the smallest is above the cut, at least ``b`` eigenvalues are: the block
      grows (extrapolating the decay, as ``_eigh_above``) and the iteration
      continues. The block also grows when fewer than ``_SUB_OVERSAMPLE / 2``
      of its columns are left below ``_SUB_KAPPA * cut``: pairs near the cut
      converge at the rate ``lambda_{b+1} / lambda``. Past
      ``_PARTIAL_MAX_FRAC * n`` pairs: ``None``.
    * Converged: every Ritz pair above ``_SUB_KAPPA * cut`` has residual
      ``r = ||A u - theta u||`` at most ``_SUB_RTOL * eps * sqrt(n) * max
      eigenvalue`` (about float rounding of ``A @ u``) and below
      ``|theta - cut|``. A symmetric matrix has an eigenvalue within ``r`` of
      ``theta``, so each kept pair is on the same side of the cut as its
      eigenvalue; a pair within rounding of the cut never gets there and the
      iteration stalls (below).
    * Completeness (an eigenvalue above the cut the block never saw) is not
      proved on this path, so the kept count is not certified; a float64
      certificate as on NumPy costs most of the gain on GPUs with slow
      float64. Two checks instead, both falling back to the full solve: a
      deflated Lanczos run (``_deflated_top_torch``) that finds an eigenvalue
      above the cut means a miss; and the residual-energy safeguard
      (``_moment_safeguard``) rejects a result whose residual could hold an
      eigenvalue above about 3.2 x the cut (working precision; a safeguard,
      not a bound on p-values).
    * ``None`` too on a non-positive or non-finite top eigenvalue, a
      convergence measure that stalls (no 10% drop in three steps) or
      ``_SUB_MAX_ITER`` steps.

    The kept set is cut in ``A``'s dtype with the old path's expression.
    """
    torch = backend_of(A).torch
    n = A.shape[0]
    dt, dev = A.dtype, A.device
    thresh_f = float(thresh)
    floor_f = None if floor is None else float(floor)
    k_max = int(_PARTIAL_MAX_FRAC * n)
    info = _SUB_INFO
    info.clear()
    info.update(n=n, iters=0, block=0)

    def give_up(reason):
        info["result"] = reason
        return None

    if k_hint is None:
        k = min(_SUB_K0, k_max)
    elif int(k_hint) > k_max:
        return give_up("too many pairs")
    else:
        k = int(k_hint)
    b_max = min(k_max + _SUB_OVERSAMPLE, n)
    b = min(max(k, 1) + _SUB_OVERSAMPLE, b_max)
    rng = np.random.default_rng(0)

    def draw(m):
        return torch.as_tensor(rng.standard_normal((n, m)), dtype=dt).to(dev)

    tol_rel = _SUB_RTOL * torch.finfo(dt).eps * np.sqrt(n)
    Q = torch.linalg.qr(draw(b))[0]
    errs = []
    for it in range(_SUB_MAX_ITER):
        info.update(iters=it + 1, block=b)
        Z = A @ Q
        H = (Q.T @ Z).double().cpu().numpy()
        th, S = np.linalg.eigh((H + H.T) / 2)
        top = th[-1]
        if not (np.all(np.isfinite(th)) and top > 0):
            return give_up("top eigenvalue not positive")
        cut = top * thresh_f
        if floor_f is not None:
            cut = max(cut, floor_f)
        S_t = torch.as_tensor(S, dtype=dt).to(dev)
        U = Q @ S_t
        AU = Z @ S_t
        if it == 0:
            # The Ritz values of the random start block say little about the
            # top eigenvalue, hence the cut (a long tail just below the cut
            # then looks like a slow decay): one subspace step first.
            Q = torch.linalg.qr(AU)[0]
            continue
        need = th > _SUB_KAPPA * cut
        n_need = int(need.sum())
        if th[0] > cut:
            # At least b eigenvalues above the cut: grow the block.
            b_new = 2 * b
            m = min(8, b - 1)
            if m >= 1 and th[m] > th[0]:
                rate = np.log(th[m] / th[0]) / m
                more = np.log(th[0] / cut) / rate
                if not np.isfinite(more) or b + more - _SUB_OVERSAMPLE > k_max:
                    return give_up("slow decay")  # a full solve is cheaper
                b_new = b + int(np.ceil(1.3 * more)) + _SUB_OVERSAMPLE
            b_new = max(min(b_new, 4 * b), b + 4)
            if b_new > b_max:
                return give_up("block too large")
        elif b - n_need < _SUB_OVERSAMPLE // 2 and b < b_max:
            b_new = min(n_need + _SUB_OVERSAMPLE, b_max)  # a thin margin
        else:
            b_new = b
        if b_new > b:
            Q = torch.linalg.qr(torch.cat((AU, draw(b_new - b)), dim=1))[0]
            b = b_new
            errs = []
            continue
        if not need.any():  # a floor above every eigenvalue
            return give_up("nothing above the floor")
        theta = torch.as_tensor(th, dtype=dt).to(dev)
        rn = torch.linalg.vector_norm(AU - U * theta, dim=0).double().cpu().numpy()
        rn = rn / top
        bound = np.minimum(tol_rel, np.abs(th - cut) / top)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(rn <= bound, rn / tol_rel, np.inf)
            score = rn[need] / bound[need]  # < 1 everywhere: converged
        err = float(np.max(score))
        info["residual"] = float(np.max(rn[need]))
        if err < 1:
            keep = theta > _cut_torch(theta, thresh, floor)
            if int(keep.sum()) != int(np.sum(th > cut)):
                return give_up("cut differs in the dtype")
            conv = np.isfinite(ratio)
            dtop = _deflated_top_torch(A, U[:, conv], theta[conv], cut)
            info["deflated_top"] = dtop / cut
            if dtop > cut:
                return give_up("missed eigenvalue")
            if not _moment_safeguard(A, U[:, keep], theta[keep], cut, info):
                return give_up("safeguard")
            info["result"] = "ok"
            return theta[keep], U[:, keep]
        errs.append(err)
        if len(errs) > 3 and not err < 0.9 * errs[-4]:
            return give_up("stalled")
        Q = torch.linalg.qr(AU)[0]
    return give_up("max iterations")


def _deflated_top_torch(A, U, theta, cut):
    """Largest eigenvalue of ``A - U diag(theta) U^T`` (never formed), from
    below: Lanczos with full reorthogonalisation from a fixed start vector
    (another seed than the block). Returns the top Ritz value once it is above
    ``cut`` (a Ritz value never exceeds the top eigenvalue, so that is a missed
    eigenvalue), ``top + rho`` once converged (residual ``rho`` within
    ``1e-3`` of it, or ``1e-2`` of the cut), ``inf`` when neither happens in
    ``_LANCZOS_CHECKS[-1]`` steps. Only a fallback trigger: a Krylov space
    can miss an eigenspace its start vector barely touches, so a value below
    the cut proves nothing (``_moment_safeguard`` limits that case).
    """
    torch = backend_of(A).torch
    n = A.shape[0]
    dt, dev = A.dtype, A.device
    steps = min(_LANCZOS_CHECKS[-1], n)
    v = torch.as_tensor(np.random.default_rng(1).standard_normal(n), dtype=dt)
    v = v.to(dev)
    V = torch.zeros((steps, n), dtype=dt, device=dev)
    V[0] = v / torch.linalg.vector_norm(v)
    alpha = torch.zeros(steps, dtype=dt, device=dev)
    beta = torch.zeros(steps, dtype=dt, device=dev)
    tiny = torch.finfo(dt).eps * np.sqrt(n)
    for j in range(steps):
        w = A @ V[j] - U @ (theta * (U.T @ V[j]))
        alpha[j] = V[j] @ w
        Vj = V[: j + 1]
        w = w - Vj.T @ (Vj @ w)
        w = w - Vj.T @ (Vj @ w)  # twice is enough (CGS2)
        beta[j] = torch.linalg.vector_norm(w)
        last = j + 1 == steps
        if last or j + 1 in _LANCZOS_CHECKS:
            a = alpha[: j + 1].double().cpu().numpy()
            bt = beta[: j + 1].double().cpu().numpy()
            if not (np.all(np.isfinite(a)) and np.all(np.isfinite(bt))):
                return np.inf  # a breakdown divided by zero
            T = np.diag(a) + np.diag(bt[:-1], 1) + np.diag(bt[:-1], -1)
            ev, es = np.linalg.eigh(T)
            top = ev[-1]
            rho = bt[-1] * abs(es[-1, -1])
            scale = max(abs(top), cut)
            if top > cut:
                return float(top)
            if rho <= max(1e-3 * abs(top), 1e-2 * cut):
                # An eigenvalue lies within rho of top: report the upper end, so
                # one that could sit just above the cut triggers the fallback.
                return float(top + rho)
            if bt[-1] <= tiny * scale:  # invariant subspace: exact
                return float(top)
        if not last:
            V[j + 1] = w / beta[j]
    return np.inf


def _moment_safeguard(A, U, theta, cut, info=None):
    """Whether the kept pairs ``(theta, U)`` of a partial solve leave little
    enough of ``A`` behind to accept them. With ``B`` the symmetrised residual
    ``A - U diag(theta) U^T`` (formed in ``A``'s dtype on its device),
    ``S2 = ||B||_F^2`` and ``S4 = ||B @ B||_F^2`` (products in ``A``'s dtype,
    sums in float64), accept only if all three hold:

    * ``S2 <= _SAFE_EPS2 * sum(theta^2)`` (relative residual energy);
    * ``S2 <= _SAFE_S2_CUT * cut^2`` (absolute cap);
    * ``S4 <= _SAFE_S4_CUT * cut^4``.

    ``S4`` is skipped (one ``n x n`` product) when an ``S2`` test already
    fails. ``info`` gets ``s1 = trace(B) / sum(theta)`` (a diagnostic only:
    the trace does not bound anything usable, since ``B``'s negative mass is
    not bounded), ``s2 = S2 / sum(theta^2)``, ``s2_cut = S2 / cut^2`` and
    ``s4_cut = S4 / cut^4`` (``None`` when skipped).

    What they say, in exact arithmetic. The update has rank ``k`` and
    ``theta > 0``, so Weyl gives ``lambda_{k+j}(A) <= mu_j`` for every ``j``
    and any ``U`` (``lambda`` the eigenvalues of ``A``, ``mu`` those of ``B``,
    both descending). If ``A`` has ``m`` eigenvalues above the cut beyond the
    ``k`` kept, then ``mu_1 .. mu_m > cut``, so ``m <= S2 / cut^2``,
    ``m <= S4 / cut^4`` and ``sum_{j <= m} lambda_{k+j}(A)^2 <= S2``; and
    ``lambda_{k+1}(A) <= mu_1 <= S4^(1/4)``, i.e. at most ``10^(1/2)``, about
    3.16 x the cut, when accepted. These are statements about the ordered
    tail ``lambda_{k+1}(A), lambda_{k+2}(A), ...``, not about which particular
    eigenpairs the solver missed.

    What they do not say. The checks run in working precision: ``B`` is
    formed and squared in ``A``'s dtype with no allowance for that rounding
    (or for the Ritz residuals and loss of orthogonality of ``U``), so this
    is a safeguard, not a certified bound. Nor does it bound KCI's null or
    p-value: the omitted pairs move the null's cumulants (``K2``, for one,
    to first order with coefficient 4), and the measured p-value and graph
    differences are evidence, not a theorem.

    The tolerances: ``_SAFE_EPS2`` is ~10x the largest converged real tail
    measured (relative ``S2`` 1e-8); the absolute caps keep a long tail just
    below the cut, which the full solve drops too (1000 eigenvalues at
    ``0.5 cut``: ``S2 = 250 cut^2``, ``S4 = 62.5 cut^4``), while ``S4``
    rejects any single residual eigenvalue above ~3.16 x the cut.
    """
    torch = backend_of(A).torch
    B = A - (U * theta) @ U.T
    B = (B + B.T) * 0.5
    th = theta.double()
    m1, m2 = float(th.sum()), float((th * th).sum())
    S1 = float(torch.diagonal(B).sum(dtype=torch.float64))
    S2 = float(torch.linalg.vector_norm(B, dtype=torch.float64) ** 2)
    ok = S2 <= _SAFE_EPS2 * m2 and S2 <= _SAFE_S2_CUT * cut**2
    s4_cut = None
    if ok:
        # Scaled by 1/cut so the float32 square neither underflows nor overflows.
        Bc = B / cut
        del B
        s4_cut = float(torch.linalg.vector_norm(Bc @ Bc, dtype=torch.float64) ** 2)
        ok = s4_cut <= _SAFE_S4_CUT
    if info is not None:
        info.update(s1=S1 / m1, s2=S2 / m2, s2_cut=S2 / cut**2, s4_cut=s4_cut)
    return bool(ok)


def ukci_gpu_no_gamma(
    x,
    y,
    approx="perm",
    nperms=200,
    width_x="empirical",
    width_y="empirical",
    seed=None,
):
    """
    Perform an unconditional kernel-based independence test (UKCI) without gamma approximation.

    Args:
        x (torch.Tensor): Input variable X.
        y (torch.Tensor): Input variable Y.
        approx (str, optional): Approximation method ('perm' or 'sw'). Defaults to 'perm'.
        nperms (int, optional): Number of permutations for permutation testing. Defaults to 200.
        width_x (str or float, optional): Kernel bandwidth for X. Defaults to "empirical".
        width_y (str or float, optional): Kernel bandwidth for Y. Defaults to "empirical".
        seed (int, optional): Seed for the permutations. None leaves them unseeded.

    Returns:
        tuple: P-value and test statistic (or additional parameters for non-permutation methods).
    """
    be = backend_of(x)
    xp = be.xp
    x = normalize_gpu(x)
    y = normalize_gpu(y)
    T = len(x)

    Kx = apply_H(rbf_kernel_gpu(x, width_x))
    Ky = apply_H(rbf_kernel_gpu(y, width_y))
    stat = _trace_ab(Kx, Ky)  # Trace(Kx @ Ky)
    stats = []
    if approx == "perm":
        rng = np.random.default_rng(seed)
        for i in range(nperms):
            perm = rng.permutation(T)
            # Trace(Kx[perm][:, perm] @ Ky)
            stats.append(be.item(_trace_ab(Kx, Ky, perm)))
        stats = np.array(stats)
        p = (stats >= be.item(stat)).mean()
        return p, stat
    else:
        mean_appr = be.trace(Kx) * be.trace(Ky) / T
        Kx_stat = _trace_ab(Kx, Kx)  # Trace(Kx @ Kx)
        Ky_stat = _trace_ab(Ky, Ky)  # Trace(Ky @ Ky)
        var_appr = 2 * Kx_stat * Ky_stat / (T**2)
        var_appr = xp.clip(var_appr, min=1e-20)
        mean_appr = xp.where(
            xp.abs(mean_appr) < 1e-20,
            xp.asarray(1e-20, dtype=be.default_float(), device=be.device_of(mean_appr)),
            mean_appr,
        )
        k_appr = (mean_appr**2) / var_appr
        theta_appr = var_appr / mean_appr

        return stat, k_appr, theta_appr


@no_grad
def kci_uind(
    x,
    y,
    approx="perm",
    nperms=200,
    width_x="empirical",
    width_y="empirical",
    seed=None,
):
    """
    Perform an unconditional kernel-based independence test (KCI).

    Args:
        x (torch.Tensor): Input variable X.
        y (torch.Tensor): Input variable Y.
        approx (str, optional): Approximation method ('perm' or 'sw'). Defaults to 'perm'.
        nperms (int, optional): Number of permutations for permutation testing. Defaults to 200.
        width_x (str or float, optional): Kernel bandwidth for X. Defaults to "empirical".
        width_y (str or float, optional): Kernel bandwidth for Y. Defaults to "empirical".
        seed (int, optional): Seed for the permutations. None leaves them unseeded.

    Returns:
        tuple: P-value and test statistic.
    """
    be = backend_of(x)
    if approx == "perm":
        p_val, stat = ukci_gpu_no_gamma(
            x,
            y,
            approx="perm",
            nperms=nperms,
            width_x=width_x,
            width_y=width_y,
            seed=seed,
        )
        return p_val, be.item(stat)
    else:
        stat, k_appr, theta_appr = ukci_gpu_no_gamma(
            x, y, approx="sw", width_x=width_x, width_y=width_y
        )
        stat, k_appr, theta_appr = (
            be.to_numpy(stat),
            be.to_numpy(k_appr),
            be.to_numpy(theta_appr),
        )
        p_val = 1 - gamma.cdf(stat, a=k_appr, scale=theta_appr)
        return p_val, stat.item()


def _product_eigvals(eiv_prodx, eiv_prody, thresh):
    """Eigenvalues above ``max * thresh`` of the Gram matrix of
    ``uu[t] = kron(eiv_prodx[t], eiv_prody[t])``, ascending; ``None`` if either
    side kept no eigenvalue.

    ``uu @ uu.T`` is the element-wise product of ``eiv_prodx @ eiv_prodx.T``
    and ``eiv_prody @ eiv_prody.T``, which NumPy builds in ``T^2 (nx + ny)``
    instead of ``T^2 nx ny`` operations; the smaller ``uu.T @ uu`` (same
    non-zero eigenvalues) is used when ``nx * ny <= T``, as on torch.
    """
    be = backend_of(eiv_prodx)
    xp = be.xp
    T = eiv_prodx.shape[0]
    size_u = eiv_prodx.shape[1] * eiv_prody.shape[1]
    if be.name == "numpy" and T >= _NUMBA_MIN_N:
        if size_u == 0:
            return None
        if size_u > T:
            uu_prod = (eiv_prodx @ eiv_prodx.T) * (eiv_prody @ eiv_prody.T)
        else:
            uu = np.reshape(eiv_prodx[:, :, None] * eiv_prody[:, None, :], (T, -1))
            uu_prod = uu.T @ uu
        # First guess for the count: the pairs whose eigenvalue product
        # clears the cut (column norms squared are Kxz's / Kyz's eigenvalues).
        lx = np.sum(eiv_prodx * eiv_prodx, axis=0)
        ly = np.sum(eiv_prody * eiv_prody, axis=0)
        est = int(np.sum(np.outer(lx, ly) > lx.max() * ly.max() * thresh))
        return _eigh_above(uu_prod, thresh, vectors=False, k_hint=1.2 * est + 8)

    uu = eiv_prodx[:, :, None] * eiv_prody[:, None, :]
    uu = xp.reshape(uu, (T, -1))
    if size_u > T:
        uu_prod = uu @ uu.T
    else:
        uu_prod = uu.T @ uu
    eig_uu = be.eigvalsh_safe(uu_prod)
    if eig_uu.shape[0] == 0:
        return None
    return eig_uu[eig_uu > xp.max(eig_uu) * thresh]


# Rows of chi-square draws requested from the generator at a time (see
# ``_bootstrap_null``). Fixed, so the draws an eigenvalue gets never depend on
# how many eigenvalues there are; changing it changes every seeded p-value.
_BOOT_BLOCK = 64


def _bootstrap_null(eig_uu, nperms, chunk, rng):
    """Draw ``nperms`` samples of ``sum_i eig_uu[i] * chi2_1``.

    Every eigenvalue enters the sum. Draws come from the CPU stream
    ``rng`` (device generators differ by backend), then move to the
    eigenvalues' device, so a seed gives the same draws everywhere.

    The number of tiny eigenvalues kept above the threshold varies with the
    eigensolver (torch or NumPy version, full or partial solve), so each
    eigenvalue's draws must not depend on that count:

    * draws are paired with the eigenvalues largest first (``eigvalsh`` sorts
      ascending; pairing from the smallest end shifted every draw when the
      count changed by one);
    * they are requested in fixed blocks of ``_BOOT_BLOCK`` rows, the last
      block padded rather than shortened, because torch's generator returns
      different numbers for the same position when the requested shape
      changes.

    A change in the count then only adds or removes draws on the smallest
    terms. ``chunk`` is accepted for compatibility; the fixed blocks also
    bound memory to ``_BOOT_BLOCK * nperms`` draws at a time.
    """
    be = backend_of(eig_uu)
    device = be.device_of(eig_uu)
    null_dstr = be.xp.zeros(nperms, dtype=eig_uu.dtype, device=device)
    eig_uu = be.xp.flip(eig_uu, axis=0)  # largest first: see the docstring
    for start in range(0, eig_uu.shape[0], _BOOT_BLOCK):
        sub = eig_uu[start : start + _BOOT_BLOCK]
        draws = rng.normal((_BOOT_BLOCK, nperms), dtype=eig_uu.dtype, device="cpu")
        draws = draws[: sub.shape[0]]  # the padded last block
        null_dstr = null_dstr + sub @ be.to_device(draws, device) ** 2
    return null_dstr


@no_grad
def kci_cind(
    x,
    y,
    z,
    approx="perm",
    nperms=200,
    width_xz="median",
    width_y="median",
    width_z="median",
    thresh=1e-5,
    lamda=0.001,
    seed=None,
):
    """
    Perform a kernel-based conditional independence test (KCI).

    Args:
        x (torch.Tensor): Input variable X.
        y (torch.Tensor): Input variable Y.
        z (torch.Tensor): Conditioning set Z.
        approx (str, optional): Approximation method ('perm', 'sw', or 'hbe'). Defaults to 'perm'.
        nperms (int, optional): Number of permutations for permutation testing. Defaults to 200.
        width_xz (str or float, optional): Kernel bandwidth for X and Z. Defaults to "median".
        width_y (str or float, optional): Kernel bandwidth for Y. Defaults to "median".
        width_z (str or float, optional): Kernel bandwidth for Z. Defaults to "median".
        thresh (float, optional): Threshold for eigenvalue filtering. Defaults to 1e-5.
        lamda (float, optional): Regularization parameter. Defaults to 0.001.
        seed (int, optional): Seed for the permutations / bootstrap draws; None = unseeded.

    Returns:
        tuple: P-value and test statistic.
    """
    be = backend_of(x)
    xp = be.xp
    T = len(x)
    x = xp.reshape(x, (T, -1))
    y = xp.reshape(y, (T, -1))
    z = xp.reshape(z, (T, -1))
    device = be.device_of(x)

    x = normalize_gpu(x)
    y = normalize_gpu(y)
    z = normalize_gpu(z)
    lamda = xp.asarray(lamda, dtype=be.default_float(), device=device)
    thresh = xp.asarray(thresh, dtype=be.default_float(), device=device)

    Kx = apply_H(rbf_kernel_gpu(xp.concat((x, z / 2.0), axis=1), width_xz))
    Ky = apply_H(rbf_kernel_gpu(y, width_y))
    Kz = apply_H(rbf_kernel_gpu(z, width_z))

    eye_T = xp.eye(T, dtype=be.default_float(), device=device)
    P1 = eye_T - Kz @ be.solve(Kz + lamda * eye_T, eye_T)
    Kxz = (P1 @ Kx) @ P1.T
    Kyz = (P1 @ Ky) @ P1.T
    stat = _trace_ab(Kxz, Kyz)  # Trace(Kxz @ Kyz)
    # Small T runs main's operations unchanged (bit-identical, and faster there).
    fast = be.name == "numpy" and T >= _NUMBA_MIN_N

    if approx == "perm":
        rng = np.random.default_rng(seed)
        stats = []
        obs = be.item(stat)
        if fast:
            # Trace(P1 Kx_p P1^T Kyz) = Trace(Kx_p M), M = P1^T Kyz P1: two
            # T^3 products in total instead of two per permutation. The observed
            # value is compared in the same contraction, so exact ties (a
            # permutation-invariant kernel) stay ties instead of rounding apart.
            # The reported statistic stays trace(Kxz @ Kyz), as in the other
            # approx modes and on main (Kxz costs two more T^3 products).
            M = (P1.T @ Kyz) @ P1
            obs = be.item(_trace_ab(Kx, M))
        for i in range(nperms):
            perm = rng.permutation(T)
            if fast:
                stats.append(be.item(_trace_ab(Kx, M, perm)))
                continue
            Kxz2 = (P1 @ Kx[perm][:, perm]) @ P1.T
            stats.append(be.item(be.einsum("ij,ji->", Kxz2, Kyz)))  # Trace(Kxz @ Kyz)
        stats = np.array(stats)
        p = (stats >= obs).mean()
        return p, be.item(stat)

    if fast or _torch_partial_ok(Kxz):
        # Only the kept eigenpairs (``_eigh_above``). NumPy returns a
        # certified kept set; CUDA uses the residual-energy-safeguarded
        # partial approximation (see ``_eigh_above_torch``).
        eig_Kxz, eivx = _eigh_above(_symmetrize(Kxz), thresh)
        eig_Kyz, eivy = _eigh_above(_symmetrize(Kyz), thresh)
    else:
        eig_Kxz, eivx = be.eigh_safe((Kxz + Kxz.T) / 2)
        eig_Kyz, eivy = be.eigh_safe((Kyz + Kyz.T) / 2)

        x_keep = eig_Kxz > xp.max(eig_Kxz) * thresh
        y_keep = eig_Kyz > xp.max(eig_Kyz) * thresh

        eig_Kxz = eig_Kxz[x_keep]
        eivx = eivx[:, x_keep]
        eig_Kyz = eig_Kyz[y_keep]
        eivy = eivy[:, y_keep]

    eiv_prodx = eivx * xp.sqrt(eig_Kxz)
    eiv_prody = eivy * xp.sqrt(eig_Kyz)

    eig_uu = _product_eigvals(eiv_prodx, eiv_prody, thresh)
    if eig_uu is None:
        # Kxz or Kyz kept no eigenvalue (a constant variable): there is no
        # dependence to detect.
        return 1.0, 0.0

    if approx == "bootstrap":
        # Drawn on the CPU generator (device generators differ by backend),
        # then moved, so a seed gives the same draws everywhere.
        rng = be.rng(seed, fresh=seed is None)

        if len(eig_uu) * T < 1e6:
            chunk = len(eig_uu)
        else:  # for Memory
            chunk = int(max(1e6 // T, 100))
        null_dstr = be.to_numpy(_bootstrap_null(eig_uu, nperms, chunk, rng))
        p_val = np.array(null_dstr > be.item(stat)).mean()
        return p_val, be.item(stat)

    elif approx == "sw":
        mean_appr = xp.sum(eig_uu)
        var_appr = 2 * xp.sum(eig_uu**2)
        k_appr = mean_appr**2 / var_appr
        theta_appr = var_appr / mean_appr
        stat, k_appr, theta_appr = (
            be.to_numpy(stat),
            be.to_numpy(k_appr),
            be.to_numpy(theta_appr),
        )
        p_val = 1 - gamma.cdf(stat, a=k_appr, scale=theta_appr)
        return p_val, stat.item()

    elif approx == "hbe":  # approx == "hbe"
        K1 = xp.sum(eig_uu)
        K2 = 2 * xp.sum(eig_uu**2)
        K3 = 8 * xp.sum(eig_uu**3)
        nu = 8 * (K2**3) / (K3**2)
        k = nu / 2
        x = ((2 * nu / K2) ** (0.5)) * (stat - K1) + nu
        x, k = be.to_numpy(x), be.to_numpy(k)
        p_val = 1 - gamma.cdf(x, a=k, scale=2)
        return p_val, be.item(stat)
    else:
        raise ValueError(
            f"KCI: approx={approx!r} is not supported; use one of "
            f"{', '.join(map(repr, KCI_APPROX))}"
        )


#: The ``approx`` values KCI's conditional test implements.
KCI_APPROX = ("perm", "bootstrap", "sw", "hbe")


class KCI(CIT_Base):
    """
    GPU-accelerated implementation of the Kernel-based Conditional Independence Test (KCI).

    ``approx`` (default ``"hbe"``) picks the null distribution: ``"perm"``
    (permutations), ``"bootstrap"`` (draws from the product eigenvalues),
    ``"sw"`` (Satterthwaite-Welch two-moment gamma) or ``"hbe"``
    (Hall-Buckley-Eagleson three-moment gamma). It applies as named to
    conditional tests. Unconditional tests (empty conditioning set) only have a
    permutation null and the two-moment gamma: ``"perm"`` permutes, every other
    value (including the default ``"hbe"`` and ``"bootstrap"``) uses the gamma.
    Any other value warns at construction and raises ``ValueError`` at the first
    conditional test.
    """

    rejects_inf = True  # an infinite tested value raises ValueError

    # Passed on to CIT_Base in **kwargs and read back below ("backend" is
    # taken out before).
    _kwargs_read_by_subclass = frozenset(
        {
            "backend",
            "width_x",
            "width_y",
            "width_xz",
            "width_z",
            "approx",
            "nperms",
            "lamda",
            "thresh",
        }
    )

    #: device=None moves to CUDA, when available, from this many rows (CDNOTS
    #: benchmarks on an L4 GPU; see causalts.ci_tests._device).
    _cuda_min_T = 500

    def __init__(self, data, device=None, **kwargs):
        """
        Initialize the KCI class.

        Parameters
        ----------
        data : numpy.ndarray
            Input data matrix.
        device : str, optional
            Device to use ('cuda' or 'cpu'). Defaults to None.
        backend : str, optional
            ``"auto"`` (NumPy on the CPU, torch on other devices), ``"torch"``
            or ``"numpy"``.
        **kwargs
            Additional parameters for KCI.
        """
        device = resolve_device(self, device, locals())
        self._be = resolve_backend(self, kwargs.pop("backend", "auto"), device)
        self.backend_name = self._be.name
        self.device = device  # resolve_device has replaced None
        # The cache's method name predates the class rename; kept so caches stay valid.
        super().__init__(data, method="kcigpu", **kwargs)

        self.kci_ui_kwargs = {
            k: v
            for k, v in kwargs.items()
            if k in ["width_x", "width_y", "approx", "nperms"]
        }
        self.kci_ci_kwargs = {
            k: v
            for k, v in kwargs.items()
            if k
            in ["width_xz", "width_y", "width_z", "approx", "nperms", "lamda", "thresh"]
        }
        self.kci_ui_kwargs.setdefault("approx", kwargs.get("approx", "hbe"))
        self.kci_ci_kwargs.setdefault("approx", kwargs.get("approx", "hbe"))

        if not self._has_nan:
            self.assert_input_data_is_valid()
        self.method = "kcigpu"
        self._data = data
        self.n_actual_tests = 0
        self.n_tests = 0
        self.nperms = kwargs.get("nperms", 200)
        self.approx = kwargs.get("approx", "hbe")
        if self.approx not in KCI_APPROX:
            warnings.warn(
                f"KCI: approx={self.approx!r} is not one of "
                f"{', '.join(map(repr, KCI_APPROX))}; unconditional tests use the "
                "gamma null and conditional tests raise ValueError.",
                UserWarning,
                stacklevel=self._caller_stacklevel(),
            )
        self.width_xz = kwargs.get("width_xz", "median")
        self.width_z = kwargs.get("width_z", "median")
        self.width_x = kwargs.get("width_x", "median")
        self.width_y = kwargs.get("width_y", "median")
        self.lamda = kwargs.get("lamda", 0.001)
        self.thresh = kwargs.get("thresh", 1e-5)
        # The bandwidths each path really uses: kci_uind defaults to
        # "empirical", kci_cind to "median".
        ui = {"width_x": "empirical", "width_y": "empirical", **self.kci_ui_kwargs}
        ci = {"width_xz": "median", "width_y": "median", "width_z": "median"}
        ci.update(self.kci_ci_kwargs)
        self.param_hash = (
            f"T{self._data.shape[0]}-{self.approx}-{self.nperms}"
            f"-u{ui['width_x']}-{ui['width_y']}"
            f"-c{ci['width_xz']}-{ci['width_y']}-{ci['width_z']}"
            f"-lam{self.lamda}-th{self.thresh}-ms{self._min_samples}{self._oi_tag}"
            "-c1"  # c1: a constant X or Y gives p = 1; older entries differ
        )
        if self.approx in ("perm", "bootstrap"):
            # Only these nulls draw random numbers; analytic p-values stay
            # shared across seeds.
            self.param_hash += f"-seed{self._base_seed}"
        if self.approx == "bootstrap":
            # b2: draws paired with the eigenvalues largest first; b1: the
            # null keeps every eigenvalue. Older entries differ.
            self.param_hash += "-b2"
        self.param_hash += self._be.cache_tag

    def get_data(self):
        return self._data

    def set_data(self, d):
        self._data = d
        self._has_nan = bool(np.isnan(d).any())
        self.data_torch = self._be.asarray(
            np.asarray(d).copy(), dtype=self._be.default_float(), device=self.device
        )

    data = property(get_data, set_data)

    def __call__(self, X, Y, condition_set=None):
        """
        Perform the KCI test for given variables.

        Args:
            X (int): Index of variable X.
            Y (int): Index of variable Y.
            condition_set (list, optional): Indices of conditioning set Z. Defaults to None.

        Returns:
            tuple: P-value and test statistic.
        """
        self.n_tests += 1
        self.n_actual_tests += 1
        # Before the cache: an entry persisted by an older build must not
        # answer for an infinite input.
        self._reject_inf(X, Y, condition_set)
        self._check_clean_rows(condition_set)

        cache_key = self._get_array_hash(X, Y, condition_set)
        cache_key = f"{self.method}-{cache_key}"
        combined_hash = cache_key, self.param_hash

        if combined_hash in self.pvalue_cache:
            p, stat = self.pvalue_cache[combined_hash]
            if combined_hash not in self.pvalue_local.keys():
                self.pvalue_local[combined_hash] = (p, stat)
            else:
                self.n_actual_tests -= 1

            return p, stat
        maybe_probe(self, X, Y, condition_set)  # usually a no-op (see _device)
        data_t = self.data_torch
        if self._has_nan:
            mask = self._pairwise_complete(X, Y, condition_set)
            self._check_rows(int(mask.sum()), condition_set)
            if mask.sum() < self._min_samples:
                p, stat = 1.0, 0.0
                self.pvalue_cache[combined_hash] = (p, stat)
                return p, stat
            data_t = self.data_torch[self._be.asarray(mask, device=self.device)]
        if _is_constant_t(data_t[:, X]) or _is_constant_t(data_t[:, Y]):
            p, stat = 1.0, 0.0
            self.pvalue_cache[combined_hash] = (p, stat)
            return p, stat

        X, Y, condition_set = self._canonical_query(X, Y, condition_set)
        seed = self._test_seed(cache_key)
        p, stat = (
            kci_uind(data_t[:, X], data_t[:, Y], seed=seed, **self.kci_ui_kwargs)
            if condition_set is None or len(condition_set) == 0
            else kci_cind(
                data_t[:, X],
                data_t[:, Y],
                data_t[:, condition_set],
                seed=seed,
                **self.kci_ci_kwargs,
            )
        )
        self.pvalue_cache[combined_hash] = (
            p,
            stat,
        )
        self.pvalue_local[combined_hash] = (
            p,
            stat,
        )
        self.save_incremental_cache(cache_key, self.param_hash, p, stat)
        return p, stat
