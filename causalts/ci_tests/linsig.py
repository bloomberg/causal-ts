# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later
#
# LinSig: Linear-Signature-Kernel Conditional Independence Test
#
# A fast, dependency-free signature-flavoured CI test. It uses the closed-form
# Goursat PDE recursion for a LINEAR static kernel on path increments
# (<dx_s, dy_t>, globally rescaled by 1/sigma**2), combined with the classic
# KCI conditioning framework (Zhang et al. 2011) and a gamma/HBE moment-matched
# null. It is inspired by, but not faithful to, the published signature-kernel
# CI method of Manten et al. (arXiv:2402.18477, 2024) -- that method uses an RBF
# static kernel, not a linear one.
#
# LinSig deliberately has no external dependencies and is deterministic in its
# kernel choice: it always uses the linear signature kernel. It is a useful cheap
# baseline -- a signature kernel expressible in closed form -- not an
# approximation of the RBF-kernel published method (the two use different,
# non-interchangeable static kernels and are not expected to produce comparable
# numbers).

import warnings

import numpy as np
from scipy.stats import gamma as gamma_distr

from ._backend import backend_of, no_grad
from ._device import maybe_probe, resolve_backend, resolve_device
from ._numba import Kernel, float_kind
from .cit_test import CIT_Base
from .kci import (
    _eigh_above,
    _product_eigvals,
    _symmetrize,
    _trace_ab,
    apply_H,
    normalize_gpu,
)

# NumPy fast path (fused numba Gram, partial eigensolves, low-rank conditioning)
# from this many paths on. Smaller problems run main's operations unchanged:
# the numba thread start-up costs more than it saves there. Read at call time
# (``_fast``), so tests can switch it off.
_FAST_MIN_N = 300
# Conditioning by ``I - U U^T`` in low-rank form while U has at most this
# fraction of n columns; above it the dense projector is cheaper.
_LOWRANK_MAX_FRAC = 0.25
# Below this ||P1 K P1^T|| / ||K|| the conditioned kernel is float32 rounding
# noise and the test runs main's operations (``_conditioned``). Measured:
# ordinary data 0.1-1; X = Z + 1e-3 noise ~2e-6; 1e-2 noise ~1e-4.
_RESID_MIN_RATIO = 1e-3


def _fast(be, n):
    return be.name == "numpy" and n >= _FAST_MIN_N


def _zeros_default(be, shape, like):
    """``torch.zeros(*shape, device=like.device)`` (the default dtype)."""
    return be.xp.zeros(shape, dtype=be.default_float(), device=be.device_of(like))


def _ones_default(be, shape, like):
    """``torch.ones(*shape, device=like.device)`` (the default dtype)."""
    return be.xp.ones(shape, dtype=be.default_float(), device=be.device_of(like))


def _time_delay_embedding(x, dim=3, lag=1):
    """Embed a 1D signal into a path via time-delay embedding.

    Args:
        x: (T,) or (T, d) tensor
        dim: embedding dimension
        lag: delay between coordinates

    Returns:
        (T - (dim-1)*lag, dim*d) tensor representing the path
    """
    xp = backend_of(x).xp
    if x.ndim == 1:
        x = x[:, None]
    T, d = x.shape
    n_points = T - (dim - 1) * lag
    if n_points < 2:
        return x[:2][None]
    cols = []
    for i in range(dim):
        cols.append(x[i * lag : i * lag + n_points])
    return xp.concat(cols, axis=1)


def _lead_lag_transform(x):
    """Lead-lag transform: embed 1D signal into 2D path.

    Maps (x_0, ..., x_T) to path in R^2:
    (x_0, x_0), (x_1, x_0), (x_1, x_1), (x_2, x_1), ...
    """
    be = backend_of(x)
    if x.ndim == 1:
        x = x[:, None]
    T, d = x.shape
    path = _zeros_default(be, (2 * T - 1, 2 * d), x)
    for i in range(T):
        path[2 * i, :d] = x[i]
        path[2 * i, d:] = x[i] if i == 0 else x[i - 1]
        if i < T - 1:
            path[2 * i + 1, :d] = x[i]
            path[2 * i + 1, d:] = x[i]
    return path


def _truncated_signature_kernel_gram(paths_x, paths_y, sigma=1.0, depth=4):
    """Compute signature kernel Gram matrix via PDE discretization.

    Uses the Goursat PDE approach to compute the untruncated signature
    kernel k_sig(x, y) = <phi(x), phi(y)> where phi is the signature
    feature map.

    Args:
        paths_x: (n, L_x, d) batch of paths
        paths_y: (m, L_y, d) batch of paths
        sigma: RBF bandwidth for the static kernel
        depth: dyadic order for PDE solver (higher = more accurate)

    Returns:
        (n, m) Gram matrix
    """
    n = paths_x.shape[0]
    m = paths_y.shape[0]
    K = _zeros_default(backend_of(paths_x), (n, m), paths_x)

    for i in range(n):
        for j in range(m):
            K[i, j] = _sig_kernel_pde(paths_x[i], paths_y[j], sigma, depth)

    return K


def _sig_kernel_pde(x, y, sigma=1.0, dyadic_order=0):
    """Compute signature kernel between two paths via PDE solver.

    Solves the Goursat PDE:
        d²K/ds dt = <dx_s, dy_t> * K(s,t)
    with boundary conditions K(0,t) = K(s,0) = 1.

    Args:
        x: (L_x, d) path
        y: (L_y, d) path
        sigma: bandwidth for inner product kernel
        dyadic_order: refinement level (0 = no refinement)

    Returns:
        scalar kernel value
    """
    L_x, d = x.shape
    L_y = y.shape[0]

    M = 2**dyadic_order * (L_x - 1)
    N = 2**dyadic_order * (L_y - 1)

    if dyadic_order > 0:
        inc_x = _refine_increments(x, dyadic_order)
        inc_y = _refine_increments(y, dyadic_order)
    else:
        inc_x = x[1:] - x[:-1]
        inc_y = y[1:] - y[:-1]

    be = backend_of(x)
    K_pde = _ones_default(be, (M + 1, N + 1), x)

    for i in range(1, M + 1):
        for j in range(1, N + 1):
            inner = be.xp.sum(inc_x[i - 1] * inc_y[j - 1]) / (sigma**2)
            K_pde[i, j] = (
                K_pde[i - 1, j]
                + K_pde[i, j - 1]
                - K_pde[i - 1, j - 1]
                + K_pde[i - 1, j - 1] * inner
            )

    return K_pde[M, N]


def _refine_increments(path, dyadic_order):
    """Refine path increments by linear interpolation."""
    xp = backend_of(path).xp
    inc = path[1:] - path[:-1]
    for _ in range(dyadic_order):
        inc = xp.repeat(inc, 2, axis=0) / 2.0
    return inc


def _linear_sig_gram_batch(paths, sigma=1.0, dyadic_order=0):
    """Compute symmetric Gram matrix for a batch of paths (loop version)."""
    n = paths.shape[0]
    K = _ones_default(backend_of(paths), (n, n), paths)

    for i in range(n):
        for j in range(i, n):
            val = _sig_kernel_pde(paths[i], paths[j], sigma, dyadic_order)
            K[i, j] = val
            K[j, i] = val

    return K


def _build_sig_gram_1d(prange):
    def kernel(incT, sig2, out):
        # One channel: each inner product is a single product (as BLAS forms
        # it), formed here. ``incT`` is (M, n); a column of pairs at a time
        # with ``a`` innermost, the float operations of each pair unchanged.
        M, n = incT.shape
        for b in prange(n):
            prev = np.ones((M + 1, n), dtype=np.float32)
            cur = np.ones((M + 1, n), dtype=np.float32)
            for i in range(1, M + 1):
                for j in range(1, M + 1):
                    w = incT[j - 1, b]
                    for a in range(n):
                        c = prev[j - 1, a]
                        v = incT[i - 1, a] * w / sig2
                        cur[j, a] = prev[j, a] + cur[j - 1, a] - c + c * v
                for j in range(1, M + 1):
                    for a in range(n):
                        prev[j, a] = cur[j, a]
            for a in range(n):
                out[a, b] = prev[M, a]

    return kernel


def _build_sig_pde(prange):
    def kernel(inner, out):
        # Inner products given (main's BLAS einsum): only the PDE sweep.
        n = inner.shape[0]
        M = inner.shape[2]
        for a in prange(n):
            prev = np.ones(M + 1, dtype=np.float32)
            cur = np.ones(M + 1, dtype=np.float32)
            for b in range(n):
                for j in range(M + 1):
                    prev[j] = 1.0
                for i in range(1, M + 1):
                    cur[0] = 1.0
                    for j in range(1, M + 1):
                        c = prev[j - 1]
                        cur[j] = (
                            prev[j] + cur[j - 1] - c + c * inner[a, b, i - 1, j - 1]
                        )
                    for j in range(M + 1):
                        prev[j] = cur[j]
                out[a, b] = prev[M]

    return kernel


def _build_sig_pde_cols(prange):
    def kernel(inner, out):
        # The same sweep with ``a`` innermost, for inner products laid out with
        # ``a`` varying fastest (NumPy's einsum output): a column of pairs at a
        # time, the float operations of each pair unchanged.
        n = inner.shape[0]
        M = inner.shape[2]
        for b in prange(n):
            prev = np.ones((M + 1, n), dtype=np.float32)
            cur = np.ones((M + 1, n), dtype=np.float32)
            for i in range(1, M + 1):
                for j in range(1, M + 1):
                    for a in range(n):
                        c = prev[j - 1, a]
                        v = inner[a, b, i - 1, j - 1]
                        cur[j, a] = prev[j, a] + cur[j - 1, a] - c + c * v
                for j in range(1, M + 1):
                    for a in range(n):
                        prev[j, a] = cur[j, a]
            for a in range(n):
                out[a, b] = prev[M, a]

    return kernel


_SIG_GRAM_1D = Kernel("linsig_gram_1d", _build_sig_gram_1d)
_SIG_PDE = Kernel("linsig_pde", _build_sig_pde)
_SIG_PDE_COLS = Kernel("linsig_pde_cols", _build_sig_pde_cols)


def _linear_sig_gram_vectorized(paths, sigma=1.0, dyadic_order=0):
    """Compute symmetric Gram matrix via vectorized PDE solver.

    Solves the Goursat PDE for all n² path pairs simultaneously by
    batching inner products and propagating the PDE grid in parallel.

    On NumPy from ``_FAST_MIN_N`` paths on, the PDE runs in one parallel numba
    pass over the path pairs (NumPy steps it through strided slices of an
    ``(n, n, M+1, M+1)`` grid on one thread) with the same float operations in
    the same order. The inner products stay NumPy's BLAS einsum, so the Gram
    is bit-identical: summing the ``d`` channels in another order moved
    p-values on near-collinear data. One channel needs no sum, so there the
    inner products are formed in the same pass.
    """
    be = backend_of(paths)
    n, L, d = paths.shape

    inc = paths[:, 1:] - paths[:, :-1]
    if dyadic_order > 0:
        for _ in range(dyadic_order):
            inc = be.xp.repeat(inc, 2, axis=1) / 2.0
    M = inc.shape[1]
    fast = _fast(be, n) and M > 0 and float_kind(inc)

    if fast and d == 1:
        inc1 = np.ascontiguousarray(inc[:, :, 0].T)  # (M, n)
        out = np.empty((n, n), dtype=np.float32)
        # ``array / sigma**2``: NumPy casts the Python float to the array's dtype.
        if _SIG_GRAM_1D(inc1, inc1.dtype.type(sigma**2), out):
            return out

    # Precompute all pairwise inner products: (n, n, M, M)
    # inner[a, b, i, j] = <inc_a[i], inc_b[j]> / sigma²
    inner = be.einsum("aid,bjd->abij", inc, inc) / (sigma**2)

    if fast:
        # Read in place (a copy costs more than the sweep), in the loop order
        # that follows the layout.
        out = np.empty((n, n), dtype=np.float32)
        sweep = _SIG_PDE_COLS if inner.strides[0] < inner.strides[1] else _SIG_PDE
        if sweep(inner, out):
            return out

    # Solve PDE for all pairs simultaneously
    # K_pde[a, b, i, j] with boundary K[:,:,0,:] = K[:,:,:,0] = 1
    K_pde = _ones_default(be, (n, n, M + 1, M + 1), paths)

    for i in range(1, M + 1):
        for j in range(1, M + 1):
            K_pde[:, :, i, j] = (
                K_pde[:, :, i - 1, j]
                + K_pde[:, :, i, j - 1]
                - K_pde[:, :, i - 1, j - 1]
                + K_pde[:, :, i - 1, j - 1] * inner[:, :, i - 1, j - 1]
            )

    return K_pde[:, :, M, M]


def _centered_spectrum(Gz):
    """Eigendecomposition of the centered Gram ``H Gz H`` in float64.

    Eigenvalues below rounding noise (about ``sqrt(T) * eps * max|Gz|``, measured
    on the uncentered ``Gz``) or below 1e-5 of the top eigenvalue are set to zero,
    so an all-zero spectrum means ``Gz`` carries no information.
    """
    be = backend_of(Gz)
    xp = be.xp
    T = Gz.shape[0]
    # MPS has no float64; decompose on the CPU there. Move first, then cast: a
    # combined .to() from MPS can cast on the device.
    work = "cpu" if be.device_type(Gz) == "mps" else be.device_of(Gz)
    G = be.to_float64(be.to_device((Gz + Gz.T) / 2, work))
    K = apply_H(G)
    d, Q = be.eigh_safe((K + K.T) / 2)
    # Rounding errors of size eps*max|G| per entry give a T x T perturbation of
    # spectral norm ~ 2*sqrt(T)*eps*max|G|; a floor linear in T would erase real,
    # weak structure such as a smooth (e.g. quadratic) trend at T in the hundreds.
    noise = 10 * T**0.5 * xp.finfo(Gz.dtype).eps * xp.max(xp.abs(G))
    # Relative to the top eigenvalue, eigenvectors below 1e-5 of it are not
    # stable under float32 perturbations of the data; zeroing them keeps the test
    # invariant to rescaling Z. The absolute floor alone decides whether a Gram
    # near zero (a trend) has any spectrum at all.
    cutoff = xp.maximum(1e-5 * xp.max(d), noise)
    return xp.where(d > cutoff, d, xp.zeros_like(d)), Q


def _affine_in_time(col, rtol=1e-6):
    """Whether a data column is affine in its position (row 0, 1, 2, ...).

    The linear signature kernel sees a path only through its increments, so a
    column with constant increments (a linear trend such as CDNOTS's time-index
    node C, or a constant) gives every window the same signature: the kernel
    cannot see it. Pass the rows the kernel will use, in order. This is decided
    on the data, not from a float32 Gram matrix, whose rounding makes a threshold
    there unreliable in both directions. ``rtol`` sits well above float32
    rounding (~1e-7) and far below any real curvature.
    """
    v = np.asarray(col, dtype=np.float64)
    if v.size < 3 or not np.isfinite(v).all():
        return False
    idx = np.arange(v.size)
    spread = np.abs(v - v.mean()).max()
    if spread == 0.0:
        return True
    slope, intercept = np.polyfit(idx, v, 1)
    return bool(np.abs(v - (slope * idx + intercept)).max() <= rtol * spread)


def _kci_residual_maker(Gz, ridge=1e-3):
    """KCI residual-maker ``Rz = lam (Kz + lam I)^-1`` for an UNCENTERED Gram ``Gz``.

    This is the finite-ridge form of Zhang et al. (2011), built from the
    eigendecomposition of the centered ``Kz = H Gz H`` in float64. The ridge
    ``lam = ridge * trace(Kz) / T`` scales with the kernel, so ``Rz`` does not
    depend on the kernel's overall scale, and its eigenvalues ``lam / (d + lam)``
    always lie in [0, 1]. Eigenvalues below rounding noise, measured on the
    uncentered ``Gz``, are set to zero; if none remain, Z carries no information
    in this kernel and ``Rz`` is the identity. That is the case for a linear
    trend (for example CDNOTS's time-index node C): its path increments are all
    equal, so the linear signature Gram is constant and centers to zero.
    """
    if not (ridge > 0 and np.isfinite(ridge)):
        raise ValueError(f"ridge must be positive and finite, got {ridge!r}")
    be = backend_of(Gz)
    xp = be.xp
    T = Gz.shape[0]
    d, Q = _centered_spectrum(Gz)
    if not bool(xp.any(d > 0)):
        return xp.eye(T, device=be.device_of(Gz), dtype=Gz.dtype)
    lam = ridge * xp.sum(d) / T
    R = xp.astype((Q * (lam / (d + lam))) @ Q.T, Gz.dtype)
    return be.to_device(R, be.device_of(Gz))


def _residualizer(Gz, ridge=1e-3):
    """NumPy fast path for ``P1 = _kci_residual_maker(Gz, ridge)``: returns the
    map ``K -> P1 @ K @ P1.T``.

    ``P1 = Q diag(lam / (d + lam)) Q^T`` is ``I - U U^T`` with
    ``U = Q_k sqrt(d_k / (d_k + lam))`` over the ``k`` eigenvalues kept above the
    cut (the zeroed ones contribute ``1``). Only those are computed (a partial
    eigensolve with the same cut, see ``kci._eigh_above``); the linear
    signature kernel has low rank (``k`` = 2-12 of ``T`` = 1000-3000), so the
    full float64 ``eigh`` and the ``T^3`` products that build and apply ``P1``
    give way to ``O(T^2 k)`` work. Same projector to float rounding.
    """
    if not (ridge > 0 and np.isfinite(ridge)):
        raise ValueError(f"ridge must be positive and finite, got {ridge!r}")
    T = Gz.shape[0]
    # _centered_spectrum's matrix and cut; only the kept pairs are computed.
    G = _symmetrize(Gz).astype(np.float64, copy=False)
    K = _symmetrize(apply_H(G))
    noise = 10 * T**0.5 * np.finfo(Gz.dtype).eps * np.max(np.abs(G))
    d, Q = _eigh_above(K, 1e-5, floor=noise)
    if d.shape[0] == 0:
        return lambda A: A  # P1 = I: Z carries no information in this kernel
    lam = ridge * np.sum(d) / T
    U = Q * np.sqrt(d / (d + lam))
    if U.shape[1] > _LOWRANK_MAX_FRAC * T:
        P1 = (np.eye(T) - U @ U.T).astype(Gz.dtype)
        return lambda A: P1 @ A @ P1.T
    U = U.astype(Gz.dtype)

    def resid(A):
        M1 = A - (A @ U) @ U.T  # A P1
        return M1 - U @ (U.T @ M1)  # P1 A P1

    return resid


def _trace(A, B, fast):
    """``trace(A @ B)``; ``kci._trace_ab`` (parallel, float64 sums) on the
    fast path, else main's einsum."""
    if fast:
        return _trace_ab(A, B)
    return backend_of(A).einsum("ij,ji->", A, B)


def _negligible(R, K):
    """Whether conditioning left ``R`` at the rounding level of ``K``."""
    scale = float(np.linalg.norm(K))
    return scale > 0 and float(np.linalg.norm(R)) < _RESID_MIN_RATIO * scale


def _conditioned(Gz, Kx, Ky, ridge, fast):
    """``(Kxz, Kyz, resid, P1, fast)``: ``Kx`` and ``Ky`` conditioned on Z.

    The fast path uses ``_residualizer`` (``resid``). When Z explains X or Y
    to within float32 rounding (the conditioned kernel below
    ``_RESID_MIN_RATIO`` of the unconditioned one), what is left is rounding
    noise, which any change in the arithmetic reshuffles (on main too: torch
    and NumPy disagree there), so the test then runs main's operations
    (``P1``, ``fast=False``) and reproduces main's p-value.
    """
    if fast:
        resid = _residualizer(Gz, ridge=ridge)
        Kxz, Kyz = resid(Kx), resid(Ky)
        if not (_negligible(Kxz, Kx) or _negligible(Kyz, Ky)):
            return Kxz, Kyz, resid, None, True
    P1 = _kci_residual_maker(Gz, ridge=ridge)
    return P1 @ Kx @ P1.T, P1 @ Ky @ P1.T, None, P1, False


def _gamma_or_hbe_pval(stat, Kx, Ky, T, approx):
    """Compute p-value for unconditional HSIC statistic."""
    if approx == "perm":
        raise ValueError(
            "LinSig: approx='perm' is not supported for unconditional tests on "
            "lag-structured paths (after set_lag_structure, as in CDNOTS); use "
            "approx='gamma' or 'hbe', or call linsig_uind directly"
        )
    return _gamma_pval(stat, Kx, Ky, T)


def _gamma_pval(stat, Kx, Ky, T):
    """Two-moment gamma p-value of the unconditional HSIC trace statistic."""
    be = backend_of(Kx)
    xp = be.xp
    fast = _fast(be, Kx.shape[0])
    mean_appr = be.trace(Kx) * be.trace(Ky) / T
    var_appr = 2 * _trace(Kx, Kx, fast) * _trace(Ky, Ky, fast) / (T**2)
    var_appr = xp.clip(var_appr, min=1e-20)
    mean_appr = xp.where(
        xp.abs(mean_appr) < 1e-20,
        xp.asarray(1e-20, dtype=be.default_float(), device=be.device_of(stat)),
        mean_appr,
    )
    k_appr = be.to_numpy(mean_appr**2 / var_appr)
    theta_appr = be.to_numpy(var_appr / mean_appr)
    p_val = 1 - gamma_distr.cdf(be.to_numpy(stat), a=k_appr, scale=theta_appr)
    return p_val, be.item(stat)


def _cond_pval(stat, Kxz_r, Ky_r, T, approx, exact=False):
    """Compute p-value for conditional HSIC statistic via eigendecomposition."""
    thresh = 1e-5

    # Degenerate-null guard: if the projected Kxz/Ky (or their downstream product
    # uu) has no eigenvalues surviving the threshold -- e.g. a curse-of-
    # dimensionality collapse at higher dim(Z) -- there's nothing to build a null
    # approximation from. `.max()` on an empty tensor also raises, so this must be
    # checked before every such call, not just at the end. Fail safe with the
    # honest "cannot reject" answer (p=1.0) rather than crashing or returning NaN
    # (NaN silently reads as "never reject" to any `p < alpha` check).
    be = backend_of(Kxz_r)
    xp = be.xp
    degenerate = (be.item(stat),)

    if not exact and _fast(be, Kxz_r.shape[0]) and Kxz_r.shape[0] > 0:
        # Only the kept eigenpairs (``_eigh_above``, the same rule), and the
        # product eigenvalues without forming ``uu`` (as KCI's fast path).
        eig_Kxz, eivx = _eigh_above(_symmetrize(Kxz_r), thresh)
        eig_Ky, eivy = _eigh_above(_symmetrize(Ky_r), thresh)
        if eig_Kxz.shape[0] == 0 or eig_Ky.shape[0] == 0:
            return (1.0,) + degenerate
        eig_uu = _product_eigvals(
            eivx * xp.sqrt(eig_Kxz), eivy * xp.sqrt(eig_Ky), thresh
        )
        if eig_uu is None or eig_uu.shape[0] == 0:
            return (1.0,) + degenerate
        return _cond_pval_from_eigs(stat, eig_uu, approx)

    eig_Kxz, eivx = be.eigh_safe((Kxz_r + Kxz_r.T) / 2)
    eig_Ky, eivy = be.eigh_safe((Ky_r + Ky_r.T) / 2)
    if eig_Kxz.shape[0] == 0 or eig_Ky.shape[0] == 0:
        return (1.0,) + degenerate
    x_keep = eig_Kxz > xp.max(eig_Kxz) * thresh
    y_keep = eig_Ky > xp.max(eig_Ky) * thresh
    eig_Kxz = eig_Kxz[x_keep]
    eivx = eivx[:, x_keep]
    eig_Ky = eig_Ky[y_keep]
    eivy = eivy[:, y_keep]
    if eig_Kxz.shape[0] == 0 or eig_Ky.shape[0] == 0:
        return (1.0,) + degenerate
    eiv_prodx = eivx * xp.sqrt(eig_Kxz)
    eiv_prody = eivy * xp.sqrt(eig_Ky)
    uu = eiv_prodx[:, :, None] * eiv_prody[:, None, :]
    uu = xp.reshape(uu, (T, -1))
    if uu.shape[1] > T:
        uu_prod = uu @ uu.T
    else:
        uu_prod = uu.T @ uu
    eig_uu = be.eigvalsh_safe(uu_prod)
    if eig_uu.shape[0] == 0:
        return (1.0,) + degenerate
    eig_uu = eig_uu[eig_uu > xp.max(eig_uu) * thresh]
    if eig_uu.shape[0] == 0:
        return (1.0,) + degenerate
    return _cond_pval_from_eigs(stat, eig_uu, approx)


def _cond_pval_from_eigs(stat, eig_uu, approx):
    """The gamma / HBE p-value from the kept product eigenvalues."""
    be = backend_of(eig_uu)
    xp = be.xp

    if approx == "gamma":
        mean_appr = xp.sum(eig_uu)
        var_appr = 2 * xp.sum(eig_uu**2)
        k_appr = be.to_numpy(mean_appr**2 / var_appr)
        theta_appr = be.to_numpy(var_appr / mean_appr)
        p_val = 1 - gamma_distr.cdf(be.to_numpy(stat), a=k_appr, scale=theta_appr)
    else:
        K1 = xp.sum(eig_uu)
        K2 = 2 * xp.sum(eig_uu**2)
        K3 = 8 * xp.sum(eig_uu**3)
        nu = 8 * (K2**3) / (K3**2)
        k = nu / 2
        x_stat = ((2 * nu / K2) ** 0.5) * (stat - K1) + nu
        p_val = 1 - gamma_distr.cdf(be.to_numpy(x_stat), a=be.to_numpy(k), scale=2)

    if not np.isfinite(p_val):
        # Same degenerate-null failure mode as the empty-eig_uu case above, just
        # surfacing as NaN/Inf from the moment-matching formulas instead -- fail
        # safe with the same honest "cannot reject" answer.
        return 1.0, be.item(stat)
    return p_val, be.item(stat)


def _rbf_gram(x, sigma=1.0):
    """RBF kernel Gram matrix for flat (non-path) data."""
    be = backend_of(x)
    if x.ndim == 3:
        x = be.xp.squeeze(x, axis=1)
    w = 1.0 / (sigma**2)
    return be.xp.exp(-w * be.cdist(x, x) ** 2)


def _compute_linear_gram(paths, sigma=1.0, dyadic_order=0):
    """Linear-static-kernel signature Gram matrix (the LinSig test's kernel).

    Always uses the dependency-free linear signature kernel -- LinSig is defined
    as the linear-kernel test.

    For 1-point paths (``time_delay_dim=1``) the signature kernel degenerates to
    a constant, so this falls back to a plain RBF kernel on the values.
    """
    if paths.shape[1] <= 1:
        return _rbf_gram(paths, sigma)
    return _linear_sig_gram_vectorized(paths, sigma, dyadic_order)


def _median_bandwidth(paths, max_samples=500):
    """Compute adaptive sigma via median heuristic on path increments."""
    be = backend_of(paths)
    xp = be.xp
    n, L, d = paths.shape
    if L < 2:
        flat = xp.squeeze(paths, axis=1)
    else:
        flat = xp.reshape(paths, (n, -1))
    subset = flat[:max_samples] if n > max_samples else flat
    dists = be.pdist(subset)
    positive = dists[dists > 0]
    if len(positive) == 0:
        return 1.0
    return be.item(
        xp.sqrt(xp.asarray(flat.shape[1], dtype=xp.float32)) * be.median_lower(positive)
    )


def _embed_as_paths(
    data, indices, path_transform="time_delay", time_delay_dim=3, time_delay_lag=1
):
    """Embed column data as a batch of T paths for signature kernel.

    Creates one path segment per observation using a local window,
    always returning exactly T paths. When time_delay_dim=1, returns
    trivial 1-point paths (no temporal embedding).
    """
    be = backend_of(data)
    xp = be.xp
    x = data[:, indices] if hasattr(indices, "__len__") else data[:, [indices]]
    T, d = x.shape
    window = time_delay_dim

    if window <= 1:
        return x[:, None]

    paths = _zeros_default(be, (T, window, d), x)
    for i in range(T):
        start = max(0, i - window + 1)
        end = start + window
        if end > T:
            end = T
            start = max(0, end - window)
        seg = x[start:end]
        if seg.shape[0] < window:
            pad = window - seg.shape[0]
            seg = xp.concat([xp.broadcast_to(seg[:1], (pad, d)), seg])
        paths[i] = seg

    return paths


def _perm_generator(be, seed):
    """CPU generator for permutations (device generators differ by backend)."""
    return be.rng(seed, fresh=seed is None)


@no_grad
def linsig_uind(
    x,
    y,
    sigma="median",
    dyadic_order=0,
    path_transform="time_delay",
    time_delay_dim=3,
    approx="gamma",
    nperms=200,
    seed=None,
):
    """Unconditional independence test using the linear signature kernel.

    ``seed`` seeds the permutations (``approx="perm"``); None leaves them
    unseeded.
    """
    be = backend_of(x)
    device = be.device_of(x)
    T = x.shape[0]

    x_in = x[:, None] if x.ndim == 1 else x
    y_in = y[:, None] if y.ndim == 1 else y

    paths_x = _embed_as_paths(
        x_in, list(range(x_in.shape[1])), path_transform, time_delay_dim
    )
    paths_y = _embed_as_paths(
        y_in, list(range(y_in.shape[1])), path_transform, time_delay_dim
    )

    if sigma == "median":
        sigma_x = _median_bandwidth(paths_x)
        sigma_y = _median_bandwidth(paths_y)
    else:
        sigma_x = sigma_y = float(sigma)

    Kx = apply_H(_compute_linear_gram(paths_x, sigma_x, dyadic_order))
    Ky = apply_H(_compute_linear_gram(paths_y, sigma_y, dyadic_order))
    fast = _fast(be, Kx.shape[0])
    stat = _trace(Kx, Ky, fast)

    if approx == "perm":
        gen = _perm_generator(be, seed)
        stats = []
        for _ in range(nperms):
            perm = be.to_device(gen.permutation(T, device="cpu"), device)
            if fast:  # trace(Kx[perm][:, perm] @ Ky), no permuted copy
                stats.append(be.item(_trace_ab(Kx, Ky, perm)))
                continue
            Kx2 = Kx[perm][:, perm]
            stats.append(be.item(be.einsum("ij,ji->", Kx2, Ky)))
        p_val = (np.array(stats) >= be.item(stat)).mean()
        return p_val, be.item(stat)
    else:
        return _gamma_pval(stat, Kx, Ky, T)


@no_grad
def linsig_cind(
    x,
    y,
    z,
    sigma="median",
    dyadic_order=0,
    path_transform="time_delay",
    time_delay_dim=3,
    approx="gamma",
    nperms=200,
    ridge=1e-3,
    seed=None,
):
    """Conditional independence test using the linear signature kernel.

    Uses the classic KCI framework with linear-signature-kernel matrices.
    ``seed`` seeds the permutations (``approx="perm"``); None leaves them
    unseeded.
    """
    be = backend_of(x)
    device = be.device_of(x)
    T = x.shape[0]

    if x.ndim == 1:
        x = x[:, None]
    if y.ndim == 1:
        y = y[:, None]
    if z.ndim == 1:
        z = z[:, None]

    xz = be.xp.concat([x, z], axis=1)
    paths_xz = _embed_as_paths(
        xz, list(range(xz.shape[1])), path_transform, time_delay_dim
    )
    paths_y = _embed_as_paths(
        y, list(range(y.shape[1])), path_transform, time_delay_dim
    )
    paths_z = _embed_as_paths(
        z, list(range(z.shape[1])), path_transform, time_delay_dim
    )

    if sigma == "median":
        sigma_xz = _median_bandwidth(paths_xz)
        sigma_y = _median_bandwidth(paths_y)
        sigma_z = _median_bandwidth(paths_z)
    else:
        sigma_xz = sigma_y = sigma_z = float(sigma)

    Gz = _compute_linear_gram(paths_z, sigma_z, dyadic_order)
    Kx = apply_H(_compute_linear_gram(paths_xz, sigma_xz, dyadic_order))
    Ky = apply_H(_compute_linear_gram(paths_y, sigma_y, dyadic_order))

    Kxz, Kyz, resid, P1, fast = _conditioned(Gz, Kx, Ky, ridge, _fast(be, Gz.shape[0]))
    stat = _trace(Kxz, Kyz, fast)

    if approx == "perm":
        gen = _perm_generator(be, seed)
        stats = []
        obs = be.item(stat)
        if fast:
            # trace(P1 Kx_p P1^T Kyz) = trace(Kx_p M) with M = P1^T Kyz P1 (P1
            # is symmetric): one product in all instead of two per permutation.
            # The observed value is compared in the same contraction, so exact
            # ties stay ties (as in KCI); the reported statistic is unchanged.
            M = resid(Kyz)
            obs = be.item(_trace_ab(Kx, M))
        for _ in range(nperms):
            perm = be.to_device(gen.permutation(T, device="cpu"), device)
            if fast:
                stats.append(be.item(_trace_ab(Kx, M, perm)))
                continue
            Kxz2 = P1 @ Kx[perm][:, perm] @ P1.T
            stats.append(be.item(be.einsum("ij,ji->", Kxz2, Kyz)))
        p_val = (np.array(stats) >= obs).mean()
        return p_val, be.item(stat)

    return _cond_pval(stat, Kxz, Kyz, T, approx, exact=not fast)


class LinSig(CIT_Base):
    """GPU-accelerated Linear-Signature-Kernel Conditional Independence Test.

    A fast, dependency-free signature-flavoured CI test: the closed-form
    Goursat PDE recursion for a LINEAR static kernel on path increments,
    combined with the classic KCI conditioning framework (Zhang et al. 2011)
    and a gamma/HBE moment-matched null.

    When called from CDNOTS (which provides lag structure metadata via
    set_lag_structure), builds proper temporal paths from consecutive
    rows — making the signature kernel genuinely different from KCI.
    Without lag structure (a direct call, the tigramite adapter, Cedar) each
    column is embedded as overlapping windows of ``time_delay_dim`` consecutive
    rows. With lag structure the row paths also slide one row at a time. Either
    way adjacent paths overlap, while the gamma/HBE null treats them as
    independent, so the null is liberal: on iid Gaussian data without lag
    structure (T=200, 100 repetitions) the default ``time_delay_dim=3``
    rejected at alpha 0.05 in 14% of tests with no conditioning set and 10%
    with one conditioning variable, testing distinct columns (the CDNOTS
    row-path case was not measured). A lagged self-test with no lag structure
    registered (``set_lag_structure``, which CDNOTS calls and the tigramite
    adapter does not) bypasses the same-variable fallback and can be far worse:
    on white noise (T=400, 20 repetitions, ``time_delay_dim=3``) ``X(t-2)``
    against ``X(t)`` rejected in 20 of 20 tests, against 1, 2 and 4 of 20 at
    lags 1, 3 and 4.
    ``time_delay_dim=1`` gave 7% and 3% on those iid rows, but it is no longer a
    signature test (one-point paths, a plain RBF kernel) and the null still
    assumes independent rows, so it does not help on autocorrelated series.

    This is not the published SigKCI method of Manten et al. (2024): it uses a
    linear (not RBF) static kernel and a KCI projection (not the authors'
    regression-residual approach). LinSig's kernel choice is deterministic and
    dependency-free.

    Conditioning uses the KCI residual-maker with a kernel-scaled ridge
    (``ridge``, default 1e-3; see :func:`_kci_residual_maker`). A conditioning
    variable whose path increments are constant, such as a linear trend or
    CDNOTS's time-index node C, is invisible to the linear signature kernel, so
    LinSig cannot adjust for it: a test whose conditioning set holds only such
    columns (affine in time, see :func:`_affine_in_time`) is run as the
    unconditional test, C-adjacency (nonstationarity) is not detected, and next
    to other conditioning variables it acts as a time coordinate added to their
    paths rather than as information of its own. A trend that is linear up to a
    curvature at float32 rounding level, whose centered Gram has no eigenvalue
    above ``10 * sqrt(T) * eps * max|Gz|`` (see :func:`_centered_spectrum`), is
    likewise not residualized.

    ``approx`` (default ``"hbe"``) picks the null: ``"perm"`` (``nperms``
    permutations), ``"gamma"`` (two-moment gamma) or ``"hbe"``
    (Hall-Buckley-Eagleson). Conditional tests use it as named, except that any
    value other than ``"gamma"`` or ``"perm"`` gives HBE, and ``"perm"`` also
    gives HBE on lag-structured paths (after ``set_lag_structure``).
    Unconditional tests have no HBE null: ``"perm"`` permutes (and raises
    ``ValueError`` on lag-structured paths), every other value uses the gamma.
    The permutation p-value is the fraction of permuted statistics at least as
    large as the observed one, so it can be 0. An unknown ``approx`` warns at
    construction.

    ``path_transform`` is not used: every column is embedded as windows of
    ``time_delay_dim`` consecutive rows. A value other than ``"time_delay"``
    warns at construction (it still enters the cache key).
    """

    #: The ``approx`` values LinSig implements.
    _APPROX = ("gamma", "hbe", "perm")

    #: set_lag_structure puts the layout in param_hash, so cached results stay valid.
    _cache_keyed_on_layout = True

    rejects_inf = True  # an infinite tested value raises ValueError

    #: device=None runs on CPU at every T (CPU was as fast or faster in
    #: CDNOTS benchmarks on an L4 GPU; see causalts.ci_tests._device).
    _cuda_min_T = None

    def __init__(
        self,
        data,
        device=None,
        sigma="median",
        dyadic_order=0,
        path_transform="time_delay",
        time_delay_dim=3,
        approx="hbe",
        nperms=200,
        ridge=1e-3,
        normalize=True,
        seed=42,
        backend="auto",
        **kwargs,
    ):
        device = resolve_device(self, device, locals())
        if "thresh_rel" in kwargs:
            raise TypeError(
                "LinSig no longer takes thresh_rel; conditioning uses a "
                "kernel-scaled KCI ridge, set with ridge= (default 1e-3)."
            )
        if not (ridge > 0 and np.isfinite(ridge)):
            raise ValueError(f"ridge must be positive and finite, got {ridge!r}")
        self._be = resolve_backend(self, backend, device)
        self.backend_name = self._be.name
        self.device = device  # resolve_device has replaced None
        self._data = data
        self.data_torch = self._be.asarray(
            np.asarray(data).copy(), dtype=self._be.xp.float32, device=self.device
        )
        self.sigma = sigma
        self.dyadic_order = dyadic_order
        self.path_transform = path_transform
        self.time_delay_dim = time_delay_dim
        self.approx = approx
        if approx not in self._APPROX:
            warnings.warn(
                f"LinSig: approx={approx!r} is not one of 'gamma', 'hbe', 'perm'; "
                "conditional tests use the HBE null and unconditional tests the "
                "gamma null.",
                UserWarning,
                stacklevel=self._caller_stacklevel(),
            )
        if path_transform != "time_delay":
            warnings.warn(
                f"LinSig: path_transform={path_transform!r} is ignored; paths are "
                "always windows of time_delay_dim consecutive rows.",
                UserWarning,
                stacklevel=self._caller_stacklevel(),
            )
        self.nperms = nperms
        self.ridge = ridge
        self.normalize = normalize
        self.param_hash = (
            f"T{data.shape[0]}-sig{sigma}-do{dyadic_order}"
            f"-{path_transform}-td{time_delay_dim}-{approx}-{nperms}-n{normalize}"
            f"-rr{ridge}-ms{kwargs.get('min_samples', 30)}"
            f"{'-oi' if kwargs.get('order_independent', False) else ''}"
        )
        if approx == "perm":
            # Only the permutation null draws random numbers; analytic
            # p-values stay shared across seeds.
            self.param_hash += f"-seed{seed}"
        self.param_hash += self._be.cache_tag
        self._has_lag_structure = False
        self._n_vars = None
        self._lags = None
        super().__init__(data, method="linsig", seed=seed, **kwargs)
        self.n_actual_tests = 0
        self.n_tests = 0

    def get_data(self):
        return self._data

    def set_data(self, d):
        self._data = d
        self._has_nan = bool(np.isnan(d).any())
        self.data_torch = self._be.asarray(
            np.asarray(d).copy(), dtype=self._be.xp.float32, device=self.device
        )

    data = property(get_data, set_data)

    def set_lag_structure(self, n_vars, lags):
        """Register lag-embedding structure from CDNOTS.

        This enables LinSig to build proper temporal paths from consecutive
        rows of the same original variable, instead of treating the lag-embedded
        matrix as flat tabular data.

        Args:
            n_vars: Number of original variables (including C if present).
            lags: List of lag indices used in embedding (e.g., [0, 1, 2]).
        """
        self._n_vars = n_vars
        self._lags = lags
        self._has_lag_structure = True
        # Results depend on the layout, and re-embedding keeps the leading columns
        # byte-identical: key the in-memory and disk caches on it.
        base = self.__dict__.setdefault(
            "_layout_free_hash",
            self._param_hash_untagged,
        )
        self.param_hash = f"{base}-lay{n_vars}x{'.'.join(map(str, lags))}"

    def _col_to_var(self, col):
        """Map lag-embedded column index to original variable index."""
        return col % self._n_vars

    def _value_parcorr(self, data_t, X, Y, condition_set):
        """Value-based partial-correlation fallback for self-loop tests.

        LinSig's time-delay embedding of two lags of the SAME raw variable
        produces overlapping/aligned paths whose linear-signature kernel is
        spuriously saturated -- a self-loop calibration failure that is
        non-monotone in the lag gap (worst at gap == time_delay_dim - 1, so with
        the default td=3 it fabricates lag-2 self-loops). There is no clean
        embedding-size shrink that fixes it across gaps, so any same-variable
        (self-loop) test is routed here: residualize X, Y on the conditioning
        columns by least squares and Fisher-z test the residual correlation.
        Detects AR / random-walk persistence and correctly rejects spurious
        self-dependence once conditioned. Computed inline, not by delegating to
        another CI-test class.
        """
        be = backend_of(data_t)
        xp = be.xp
        x = be.to_float64(xp.reshape(data_t[:, X], (-1,)))
        y = be.to_float64(xp.reshape(data_t[:, Y], (-1,)))
        n = x.shape[0]
        k = 0
        if condition_set is not None and len(condition_set) > 0:
            Z = be.to_float64(data_t[:, list(condition_set)])
            k = Z.shape[1]
            ones = xp.ones((n, 1), device=be.device_of(Z), dtype=Z.dtype)
            A = xp.concat([ones, Z], axis=1)
            sol_x = be.lstsq(A, x[:, None])
            sol_y = be.lstsq(A, y[:, None])
            x = x - xp.reshape(A @ sol_x, (-1,))
            y = y - xp.reshape(A @ sol_y, (-1,))
        xc = x - xp.mean(x)
        yc = y - xp.mean(y)
        denom = xp.sqrt(xp.sum(xc * xc) * xp.sum(yc * yc))
        if denom <= 0:
            return 1.0, 0.0
        r = float(xp.sum(xc * yc) / denom)
        r = max(min(r, 0.999999), -0.999999)
        dof = n - k - 3
        if dof <= 0:
            return 1.0, float(r)
        from scipy.stats import norm

        z = np.arctanh(r) * np.sqrt(dof)
        p = float(2.0 * norm.sf(abs(z)))
        return p, float(r)

    def _build_row_paths(self, data_t, col_indices):
        """Build temporal paths from consecutive rows for given columns.

        For each column, reads the same column across consecutive rows
        to form a genuine temporal path of that variable.

        Returns:
            (T_eff, time_delay_dim, n_cols) tensor of paths
        """
        T = data_t.shape[0]
        td = self.time_delay_dim
        n_cols = len(col_indices) if hasattr(col_indices, "__len__") else 1
        if not hasattr(col_indices, "__len__"):
            col_indices = [col_indices]

        x = data_t[:, col_indices]
        T_eff = T - td + 1
        if T_eff < 2:
            return x[:, None]

        paths = _zeros_default(backend_of(data_t), (T_eff, td, n_cols), data_t)
        for i in range(T_eff):
            paths[i] = x[i : i + td]

        return paths

    def __call__(self, X, Y, condition_set=None):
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
            if combined_hash not in self.pvalue_local:
                self.pvalue_local[combined_hash] = (p, stat)
            else:
                self.n_actual_tests -= 1
            return p, stat

        maybe_probe(self, X, Y, condition_set)  # usually a no-op (see _device)
        X, Y, condition_set = self._canonical_query(X, Y, condition_set)
        data_t = self.data_torch
        rows = slice(None)
        if self._has_nan:
            mask = self._pairwise_complete(X, Y, condition_set)
            self._check_rows(int(mask.sum()), condition_set)
            if mask.sum() < self._min_samples:
                p, stat = 1.0, 0.0
                self.pvalue_cache[combined_hash] = (p, stat)
                return p, stat
            data_t = self.data_torch[self._be.asarray(mask, device=self.device)]
            rows = mask

        # Self-loop tests go to a value-based test, which does see a trend's
        # levels. Every other test uses the kernel, which cannot see a
        # conditioning set made only of trends on the rows it uses, so that test
        # is unconditional (on the same rows).
        self_loop = (
            getattr(self, "_has_lag_structure", False)
            and not hasattr(X, "__len__")
            and not hasattr(Y, "__len__")
            and X != Y
            and self._col_to_var(X) == self._col_to_var(Y)
        )
        if (
            not self_loop
            and condition_set is not None
            and len(condition_set) > 0
            and self.time_delay_dim > 1
            and all(_affine_in_time(self._data[rows, c]) for c in condition_set)
        ):
            condition_set = None

        if self.normalize:
            data_t = normalize_gpu(data_t)

        # Self-loop guard (only the directly tested pair X vs Y, not Y vs Z --
        # the KCI projector handles conditioning overlap; guarding Y-vs-Z would
        # refuse legitimate cross-variable edges). A same-variable pair
        # is a self-loop test the time-delay signature kernel cannot calibrate;
        # route it to the value-based partial-correlation fallback.
        if self_loop:
            p, stat = self._value_parcorr(data_t, X, Y, condition_set)
            self.pvalue_cache[combined_hash] = (p, stat)
            self.pvalue_local[combined_hash] = (p, stat)
            self.save_incremental_cache(cache_key, self.param_hash, p, stat)
            return p, stat

        use_row_paths = (
            getattr(self, "_has_lag_structure", False) and self.time_delay_dim > 1
        )

        if use_row_paths:
            result = self._call_with_row_paths(data_t, X, Y, condition_set)
        else:
            x = data_t[:, X]
            y = data_t[:, Y]
            if condition_set is None or len(condition_set) == 0:
                result = linsig_uind(
                    x,
                    y,
                    sigma=self.sigma,
                    dyadic_order=self.dyadic_order,
                    path_transform=self.path_transform,
                    time_delay_dim=self.time_delay_dim,
                    approx=self.approx,
                    nperms=self.nperms,
                    seed=self._test_seed(cache_key),
                )
            else:
                z = data_t[:, condition_set]
                result = linsig_cind(
                    x,
                    y,
                    z,
                    sigma=self.sigma,
                    dyadic_order=self.dyadic_order,
                    path_transform=self.path_transform,
                    time_delay_dim=self.time_delay_dim,
                    approx=self.approx,
                    nperms=self.nperms,
                    ridge=self.ridge,
                    seed=self._test_seed(cache_key),
                )

        p, stat = result

        self.pvalue_cache[combined_hash] = (p, stat)
        self.pvalue_local[combined_hash] = (p, stat)
        self.save_incremental_cache(cache_key, self.param_hash, p, stat)
        return p, stat

    @no_grad
    def _call_with_row_paths(self, data_t, X, Y, condition_set):
        """CI test using row-based temporal paths from lag-embedded data.

        Builds genuine temporal paths by reading consecutive rows of
        the same column, producing paths of shape (T_eff, td, d).
        """
        x_cols = [X] if not hasattr(X, "__len__") else list(X)
        y_cols = [Y] if not hasattr(Y, "__len__") else list(Y)

        paths_x = self._build_row_paths(data_t, x_cols)
        paths_y = self._build_row_paths(data_t, y_cols)
        T_eff = paths_x.shape[0]

        sigma_x = (
            _median_bandwidth(paths_x) if self.sigma == "median" else float(self.sigma)
        )
        sigma_y = (
            _median_bandwidth(paths_y) if self.sigma == "median" else float(self.sigma)
        )

        Kx = apply_H(_compute_linear_gram(paths_x, sigma_x, self.dyadic_order))
        Ky = apply_H(_compute_linear_gram(paths_y, sigma_y, self.dyadic_order))

        be = backend_of(data_t)
        fast = _fast(be, Kx.shape[0])
        if condition_set is None or len(condition_set) == 0:
            stat = _trace(Kx, Ky, fast)
            return _gamma_or_hbe_pval(stat, Kx, Ky, T_eff, self.approx)

        z_cols = list(condition_set)
        xz_cols = x_cols + z_cols
        paths_xz = self._build_row_paths(data_t, xz_cols)
        paths_z = self._build_row_paths(data_t, z_cols)

        sigma_xz = (
            _median_bandwidth(paths_xz) if self.sigma == "median" else float(self.sigma)
        )
        sigma_z = (
            _median_bandwidth(paths_z) if self.sigma == "median" else float(self.sigma)
        )

        Gz = _compute_linear_gram(paths_z, sigma_z, self.dyadic_order)
        Kxz = apply_H(_compute_linear_gram(paths_xz, sigma_xz, self.dyadic_order))

        Kxz_r, Ky_r, _, _, fast = _conditioned(Gz, Kxz, Ky, self.ridge, fast)
        stat = _trace(Kxz_r, Ky_r, fast)
        return _cond_pval(stat, Kxz_r, Ky_r, T_eff, self.approx, exact=not fast)
