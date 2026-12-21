# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later
#
# SplitKCI: Practical Kernel Tests of Conditional Independence
# Based on: Pogodin, Gismalla, Oates, "Practical Kernel Tests of
# Conditional Independence", arXiv:2402.13196, 2024.
# Reference implementation: https://github.com/romanpogodin/kernel-ci-testing

import warnings

import numpy as np
from scipy.stats import gamma as gamma_distr

from .._warnings import external_stacklevel
from . import kci
from ._backend import backend_of, no_grad
from ._device import maybe_probe, resolve_backend, resolve_device
from ._numba import Kernel, float_kind
from .cit_test import CIT_Base, _validate_bandwidth
from .kci import (
    _eigh_above,
    _product_eigvals,
    _rbf_1d_numpy,
    _symmetrize,
    normalize_gpu,
)

_VALID_PVAL_METHODS = ("gamma", "hbe", "bootstrap", "wild_bootstrap", "wild")


def _eye_default(be, n, like):
    """``torch.eye(n, device=like.device)``: the default dtype, not ``like``'s."""
    return be.xp.eye(n, dtype=be.default_float(), device=be.device_of(like))


def _median_bandwidth(x):
    be = backend_of(x)
    xp = be.xp
    if x.shape[0] > 500:
        dist = be.pdist(x[:500])
    else:
        dist = be.pdist(x)
    positive = dist[dist > 0]
    if len(positive) == 0:
        return 1.0
    return be.item(
        xp.sqrt(xp.asarray(x.shape[1], dtype=xp.float32)) * be.median_lower(positive)
    )


def _gaussian_kernel(x, sigma2):
    be = backend_of(x)
    if be.name == "numpy" and x.ndim == 2 and x.shape[1] == 1:
        fused = _rbf_1d_numpy(x[:, 0], sigma2, divide=True)
        if fused is not None:
            return fused
    sq_dist = be.cdist(x, x) ** 2
    return be.xp.exp(-sq_dist / sigma2)


def _center_kernel(K):
    xp = backend_of(K).xp
    K = K - xp.mean(K, axis=1, keepdims=True)
    return K - xp.mean(K, axis=0, keepdims=True)


def _compute_hsic(K, L):
    return backend_of(K).einsum("ij,ij->", K, L) / (K.shape[0] ** 2)


# NumPy fast path (numba passes, shared LOO-CV solves), used for kernel
# matrices of at least this size; smaller ones run main's operations unchanged
# (the numba thread start-up costs more than it saves there). The size is the
# matrix's: the unconditional test's T, but the conditional test's half
# sample (its default split), so that test switches at T >= 600. With
# ``use_all_data=True`` only the centring and gamma passes are sped up, not
# the LOO-CV solves. Read at call time (``_fast``), so tests can switch it off.
_FAST_MIN_N = 300


def _fast(be, n):
    return be.name == "numpy" and n >= _FAST_MIN_N


def _build_sub_rows(prange):
    def kernel(K, r, out):
        n, m = K.shape
        for i in prange(n):
            ri = r[i]
            for j in range(m):
                out[i, j] = K[i, j] - ri

    return kernel


def _build_sub_cols(prange):
    def kernel(K, c, out):
        n, m = K.shape
        for i in prange(n):
            for j in range(m):
                out[i, j] = K[i, j] - c[j]

    return kernel


def _build_kl_sq_sums(prange):
    def kernel(K, L, rows):
        n, m = K.shape
        for i in prange(n):
            s = 0.0
            for j in range(m):
                p = K[i, j] * L[i, j]  # in the input dtype, as ``K * L``
                s += p * p
            rows[i] = s

    return kernel


def _build_loo_sq(prange):
    def kernel(Kyy, HK, lev, out):
        n, m = Kyy.shape
        for i in prange(n):
            li = lev[i]
            for j in range(m):
                q = (Kyy[i, j] - HK[i, j]) / li
                out[i, j] = q * q

    return kernel


_SUB_ROWS = Kernel("splitkci_sub_rows", _build_sub_rows)
_SUB_COLS = Kernel("splitkci_sub_cols", _build_sub_cols)
_KL_SQ_SUMS = Kernel("splitkci_kl_sq_sums", _build_kl_sq_sums)
_LOO_SQ = Kernel("splitkci_loo_sq", _build_loo_sq)


def _loo_sq_numpy(Kyy, HK, lev):
    """``((Kyy - HK) / lev[:, None]) ** 2`` in one parallel numba pass, or
    ``None``: the same float operations element by element (bit-identical);
    the mean over it stays NumPy's."""
    if not (
        Kyy.ndim == 2
        and Kyy.dtype == HK.dtype == lev.dtype
        and Kyy.shape == HK.shape
        and float_kind(Kyy)
    ):
        return None
    Kyy, HK = np.ascontiguousarray(Kyy), np.ascontiguousarray(HK)
    out = np.empty_like(Kyy)
    if not _LOO_SQ(Kyy, HK, np.ascontiguousarray(lev), out):
        return None
    return out


def _center_numpy(K):
    """``_center_kernel`` with its two subtractions as parallel numba passes,
    or ``None``. The means stay NumPy's and the subtractions are the same float
    operations, so the result is bit-identical.

    (It must be: the CME kernels have a large mean, so centring them in float32
    cancels most digits, and that rounding noise sets the small eigenvalues
    and ``hbe``'s kept count; a more accurate centring changes p-values by
    more than rounding.)
    """
    if not (isinstance(K, np.ndarray) and K.ndim == 2 and K.size and float_kind(K)):
        return None
    K = np.ascontiguousarray(K)
    r = np.mean(K, axis=1)
    K1 = np.empty_like(K)
    if r.dtype != K.dtype or not _SUB_ROWS(K, r, K1):
        return None
    c = np.mean(K1, axis=0)
    out = np.empty_like(K)
    if not _SUB_COLS(K1, c, out):
        return None
    return out


def _center(K, fast):
    if fast:
        out = _center_numpy(K)
        if out is not None:
            return out
    return _center_kernel(K)


def _hsic_gamma_numpy(K, L):
    """``(stat, p)`` of ``_compute_hsic`` and ``_gamma_pvalue`` for centred
    NumPy ``K``, ``L``, or ``None``.

    The statistic and the re-centring are main's operations (bit-identical);
    ``mean(diag(K * L))`` too. Only ``mean((K * L)**2)`` differs: one parallel
    pass forms the same products in the input dtype and sums their squares in
    float64 per row (a sum of positive terms: rounding-level difference).
    """
    if not (
        isinstance(K, np.ndarray)
        and K.ndim == 2
        and K.shape == L.shape
        and K.dtype == L.dtype
        and K.size
        and float_kind(K)
    ):
        return None
    stat = _compute_hsic(K, L)
    K, L = _center(K, True), _center(L, True)
    n = K.shape[0]
    rows = np.empty(n)
    if not _KL_SQ_SUMS(np.ascontiguousarray(K), np.ascontiguousarray(L), rows):
        return None
    mean = np.mean(np.diagonal(K) * np.diagonal(L))
    var = 2 * K.dtype.type(np.sum(rows) / K.size)
    if var < 1e-20 or np.abs(mean) < 1e-20:
        return stat, 1.0
    k = (mean**2 / var).item()
    theta = (var / mean / n).item()
    return stat, gamma_distr.sf(stat.item(), a=k, loc=0, scale=theta)


def _hsic_and_pvalue(Kc, Lc, pval_method, n_bootstrap, seed, fast):
    """``(stat, p)`` for centred kernels: the fused gamma pass on the fast
    path, else main's ``_compute_hsic`` and ``_compute_pvalue``."""
    if fast and pval_method == "gamma":
        out = _hsic_gamma_numpy(Kc, Lc)
        if out is not None:
            return out
    stat = _compute_hsic(Kc, Lc)
    return stat, _compute_pvalue(stat, Kc, Lc, pval_method, n_bootstrap, seed=seed)


def _loo_cv_ridge_multi(Kxx, Kyys, lambda_values):
    """``_loo_cv_ridge(Kxx, Kyy, lambda_values)`` for each ``Kyy`` in ``Kyys``
    (NumPy path), with the inverse ``(Kxx + lam I)^-1`` of each chosen ``lam``.

    The solve and ``H = Kxx A^-1`` depend only on ``Kxx`` and ``lam``, so they
    are computed once per ``lam`` for all targets instead of once per target,
    and the caller reuses the chosen inverse instead of solving again. Every
    operation is the one ``_loo_cv_ridge`` runs, so the errors, the chosen
    ``lam`` and the inverse are bit-identical. The inverse is ``None`` if no
    error was finite (``lam`` is then the first value, as there).
    """
    be = backend_of(Kxx)
    xp = be.xp
    n = Kxx.shape[0]
    best = [[lambda_values[0], float("inf"), None] for _ in Kyys]
    for lam in lambda_values:
        A = Kxx + lam * _eye_default(be, n, Kxx)
        A_inv = be.solve(A, _eye_default(be, n, Kxx))
        H = Kxx @ A_inv
        leverage = 1.0 - xp.linalg.diagonal(H)
        leverage = xp.clip(leverage, min=1e-10)
        for b, Kyy in zip(best, Kyys):
            HK = H @ Kyy
            sq = _loo_sq_numpy(Kyy, HK, leverage) if _fast(be, n) else None
            if sq is None:
                residuals = Kyy - HK
                loo_residuals = residuals / leverage[:, None]
                sq = loo_residuals**2
            error = be.item(xp.mean(sq))
            if error < b[1]:
                b[:] = [lam, error, A_inv]
    return [(lam, A_inv) for lam, _, A_inv in best]


def _loo_cv_ridge(Kxx, Kyy, lambda_values, cpu_solver=False):
    """Select ridge lambda via leave-one-out cross-validation."""
    be = backend_of(Kxx)
    xp = be.xp
    n = Kxx.shape[0]
    best_lambda = lambda_values[0]
    best_error = float("inf")

    for lam in lambda_values:
        A = Kxx + lam * _eye_default(be, n, Kxx)
        A_inv = be.solve(A, _eye_default(be, n, Kxx))
        H = Kxx @ A_inv
        residuals = Kyy - H @ Kyy
        leverage = 1.0 - xp.linalg.diagonal(H)
        leverage = xp.clip(leverage, min=1e-10)
        loo_residuals = residuals / leverage[:, None]
        error = be.item(xp.mean(loo_residuals**2))
        if error < best_error:
            best_error = error
            best_lambda = lam

    return best_lambda


def _fit_krr(x_train, y_train, sigma2_x, sigma2_y, ridge_lambda, lambda_values):
    """Fit kernel ridge regression and return precomputed matrices."""
    Kxx = _gaussian_kernel(x_train, sigma2_x)
    Kyy = _gaussian_kernel(y_train, sigma2_y)

    if lambda_values is not None:
        ridge_lambda = _loo_cv_ridge(Kxx, Kyy, lambda_values)

    be = backend_of(Kxx)
    n = Kxx.shape[0]
    A = Kxx + ridge_lambda * _eye_default(be, n, Kxx)
    Kxx_inv = be.solve(A, _eye_default(be, n, Kxx))
    Kxx_inv_Kyy = Kxx_inv @ Kyy

    return Kxx_inv, Kxx_inv_Kyy, Kxx, Kyy, ridge_lambda


def _cme_centered_kernel(
    x_test, y_test, x_train, y_train, Kxx_inv, Kxx_inv_Kyy, sigma2_x, sigma2_y
):
    """Compute the CME-centered kernel matrix on test data."""
    Kx_train_test = _gaussian_kernel_cross(x_train, x_test, sigma2_x)
    Ky_train_test = _gaussian_kernel_cross(y_train, y_test, sigma2_y)
    Ky_test = _gaussian_kernel(y_test, sigma2_y)

    Kxx_inv_Kx = Kxx_inv @ Kx_train_test
    cme_correction = -Ky_train_test.T @ Kxx_inv_Kx
    regression_term = Kx_train_test.T @ Kxx_inv_Kyy @ Kx_train_test

    result = Ky_test + cme_correction + cme_correction.T + regression_term
    return result


def _gaussian_kernel_cross(x, y, sigma2):
    be = backend_of(x)
    sq_dist = be.cdist(x, y) ** 2
    return be.xp.exp(-sq_dist / sigma2)


def _gamma_pvalue(stat, K, L):
    """Satterthwaite-Welch (2-moment) gamma approximation."""
    be = backend_of(K)
    xp = be.xp
    K = _center_kernel(K)
    L = _center_kernel(L)
    KL = K * L
    mean = xp.mean(xp.linalg.diagonal(KL))
    var = 2 * xp.mean(KL**2)
    if var < 1e-20 or xp.abs(mean) < 1e-20:
        return 1.0
    k = be.item(mean**2 / var)
    theta = be.item(var / mean / K.shape[0])
    return gamma_distr.sf(be.item(stat), a=k, loc=0, scale=theta)


def _hbe_pvalue(stat, Ka, Kb):
    """Hall-Buckley-Eagleson (3-moment) gamma approximation.

    Unlike KCI where Kxz = P1 @ Kx @ P1.T is PSD, SplitKCI's CME-centered
    kernels may not be PSD. We clamp negative eigenvalues to zero before
    computing the product eigenvalues for the null distribution.
    """
    be = backend_of(Ka)
    xp = be.xp
    Ka = _center_kernel(Ka)
    Kb = _center_kernel(Kb)
    T = Ka.shape[0]
    thresh = 1e-5

    if be.name == "numpy" and T >= kci._NUMBA_MIN_N:  # read at call time
        # Only the kept eigenpairs, as in KCI. Clamping at zero changes nothing
        # here: a positive top eigenvalue puts the cut above zero, and with a
        # non-positive one neither rule keeps any.
        eig_Ka, eivx = _eigh_above(_symmetrize(Ka), thresh)
        eig_Kb, eivy = _eigh_above(_symmetrize(Kb), thresh)
        if eig_Ka.shape[0] == 0 or eig_Kb.shape[0] == 0:
            return 1.0
        eig_uu = _product_eigvals(
            eivx * xp.sqrt(eig_Ka), eivy * xp.sqrt(eig_Kb), thresh
        )
        return _hbe_from_eigs(stat, eig_uu, T)

    eig_Ka, eivx = be.eigh_safe((Ka + Ka.T) / 2)
    eig_Kb, eivy = be.eigh_safe((Kb + Kb.T) / 2)

    # Clamp negative eigenvalues to zero (project onto PSD cone)
    eig_Ka = xp.clip(eig_Ka, min=0)
    eig_Kb = xp.clip(eig_Kb, min=0)

    x_keep = eig_Ka > xp.max(eig_Ka) * thresh
    y_keep = eig_Kb > xp.max(eig_Kb) * thresh

    if not bool(xp.any(x_keep)) or not bool(xp.any(y_keep)):
        return 1.0

    eig_Ka = eig_Ka[x_keep]
    eivx = eivx[:, x_keep]
    eig_Kb = eig_Kb[y_keep]
    eivy = eivy[:, y_keep]

    eiv_prodx = eivx * xp.sqrt(eig_Ka)
    eiv_prody = eivy * xp.sqrt(eig_Kb)

    uu = eiv_prodx[:, :, None] * eiv_prody[:, None, :]
    uu = xp.reshape(uu, (T, -1))

    if uu.shape[1] > T:
        uu_prod = uu @ uu.T
    else:
        uu_prod = uu.T @ uu
    eig_uu = be.eigvalsh_safe(uu_prod)
    eig_uu = eig_uu[eig_uu > xp.max(eig_uu) * thresh]
    return _hbe_from_eigs(stat, eig_uu, T)


def _hbe_from_eigs(stat, eig_uu, T):
    """The HBE p-value from the kept product eigenvalues."""
    be = backend_of(eig_uu)
    xp = be.xp
    if len(eig_uu) == 0:
        return 1.0

    # The stat uses HSIC = sum(Ka*Kb)/n^2, but eigenvalue moments
    # correspond to trace(Ka @ Kb). Convert stat to trace scale.
    stat_trace = stat * T * T

    K1 = xp.sum(eig_uu)
    K2 = 2 * xp.sum(eig_uu**2)
    K3 = 8 * xp.sum(eig_uu**3)

    if xp.abs(K3) < 1e-20 or xp.abs(K2) < 1e-20:
        return 1.0

    nu = 8 * (K2**3) / (K3**2)
    k = nu / 2
    x_stat = ((2 * nu / K2) ** 0.5) * (stat_trace - K1) + nu

    return 1 - gamma_distr.cdf(be.item(x_stat), a=be.item(k), scale=2)


def _wild_bootstrap_pvalue(stat, K, L, n_samples=500, chunk_size=500, seed=None):
    be = backend_of(K)
    xp = be.xp
    n = K.shape[0]
    device = be.device_of(K)
    KL = K * L
    dtype = KL.dtype if xp.isdtype(KL.dtype, "real floating") else xp.float32
    if KL.dtype != dtype:
        KL = xp.astype(KL, dtype)
    # Signs from a CPU generator, then moved: one seed, same draws everywhere.
    rng = be.rng(seed, fresh=seed is None)
    pval_count = 0
    total = 0

    for start in range(0, n_samples, chunk_size):
        end = min(start + chunk_size, n_samples)
        batch = end - start
        Q = (
            2
            * xp.astype(
                be.to_device(rng.randint(0, 2, (batch, n), device="cpu"), device),
                dtype,
            )
            - 1
        )
        # Contract Q with KL first so working memory stays O(n^2 + batch * n)
        # instead of materializing (batch, n, n) intermediates.
        boot_stats = xp.sum((Q @ KL) * Q, axis=1) / (n**2)
        pval_count += int(xp.sum(boot_stats > stat))
        total += batch

    return pval_count / total


def _compute_pvalue(stat, Ka, Kb, pval_method, n_bootstrap=500, seed=None):
    if pval_method == "hbe":
        return _hbe_pvalue(stat, Ka, Kb)
    elif pval_method == "gamma":
        return _gamma_pvalue(stat, Ka, Kb)
    else:
        return _wild_bootstrap_pvalue(stat, Ka, Kb, n_samples=n_bootstrap, seed=seed)


@no_grad
def splitkci_uind(
    x,
    y,
    bandwidth="median",
    pval_method="gamma",
    n_bootstrap=500,
    device=None,
    boot_seed=None,
):
    """Unconditional independence test using HSIC.

    ``boot_seed`` seeds the wild-bootstrap signs (pval_method other than
    "hbe" / "gamma"); None leaves them unseeded.
    """
    be = backend_of(x)
    xp = be.xp
    x = normalize_gpu(xp.reshape(x, (-1, 1)) if x.ndim == 1 else x)
    y = normalize_gpu(xp.reshape(y, (-1, 1)) if y.ndim == 1 else y)

    sigma2_x = _median_bandwidth(x) ** 2 if bandwidth == "median" else bandwidth**2
    sigma2_y = _median_bandwidth(y) ** 2 if bandwidth == "median" else bandwidth**2

    fast = _fast(be, x.shape[0])
    Kx = _center(_gaussian_kernel(x, sigma2_x), fast)
    Ky = _center(_gaussian_kernel(y, sigma2_y), fast)
    stat, p_val = _hsic_and_pvalue(Kx, Ky, pval_method, n_bootstrap, boot_seed, fast)
    return p_val, be.item(stat)


def _cme_one_direction(
    target_train,
    target_test,
    z_train,
    z_test,
    sigma2_target,
    sigma2_z,
    Kzz_train,
    lambda_values,
    device,
):
    """Compute CME-centered kernel for one variable (target|Z)."""
    be = backend_of(Kzz_train)
    n = Kzz_train.shape[0]
    Ktarget_train = _gaussian_kernel(target_train, sigma2_target)
    ridge_lam = _loo_cv_ridge(Kzz_train, Ktarget_train, lambda_values)
    A_inv = be.solve(
        Kzz_train + ridge_lam * _eye_default(be, n, Kzz_train),
        _eye_default(be, n, Kzz_train),
    )
    Kz_cross = _gaussian_kernel_cross(z_train, z_test, sigma2_z)
    Kt_cross = _gaussian_kernel_cross(target_train, target_test, sigma2_target)
    Kt_test = _gaussian_kernel(target_test, sigma2_target)

    Ainv_Kz = A_inv @ Kz_cross
    cme = -Kt_cross.T @ Ainv_Kz
    reg = Kz_cross.T @ A_inv @ Ktarget_train @ A_inv @ Kz_cross
    return Kt_test + cme + cme.T + reg


def _cme_both_numpy(
    x_train, x_test, y_train, y_test, z_train, z_test, s2x, s2y, s2z, Kzz, lams
):
    """``(Ka, Kb)``: ``_cme_one_direction`` for Y|Z and X|Z on NumPy.

    The two directions share ``Kzz``, the ridge grid, ``Kz_cross`` and, when
    they choose the same ridge, ``A^-1 Kz_cross`` and ``Kz_cross^T A^-1``
    (``A = Kzz + lam I``); the LOO-CV solves are shared
    (``_loo_cv_ridge_multi``) and the chosen inverse is not solved again. Every
    product is the one ``_cme_one_direction`` computes, so the result is
    bit-identical. (Reassociating ``reg`` would save a product but is not
    harmless: the result has a large mean, and the centring that follows
    turns rounding at that scale into visible changes of the small
    eigenvalues.)
    """
    be = backend_of(Kzz)
    n = Kzz.shape[0]
    Kyy = _gaussian_kernel(y_train, s2y)
    Kxx = _gaussian_kernel(x_train, s2x)
    choice = _loo_cv_ridge_multi(Kzz, [Kyy, Kxx], lams)
    Kz_cross = _gaussian_kernel_cross(z_train, z_test, s2z)
    ainv_kz, kz_ainv = {}, {}  # by lam (A_inv depends only on lam)
    out = []
    for (lam, A_inv), (t_train, t_test, s2t, Kt_train) in zip(
        choice, ((y_train, y_test, s2y, Kyy), (x_train, x_test, s2x, Kxx))
    ):
        if A_inv is None:  # no finite LOO error: solve as _cme_one_direction
            A_inv = be.solve(
                Kzz + lam * _eye_default(be, n, Kzz), _eye_default(be, n, Kzz)
            )
        Kt_cross = _gaussian_kernel_cross(t_train, t_test, s2t)
        Kt_test = _gaussian_kernel(t_test, s2t)
        if lam not in ainv_kz:
            ainv_kz[lam] = A_inv @ Kz_cross
            kz_ainv[lam] = Kz_cross.T @ A_inv
        cme = -Kt_cross.T @ ainv_kz[lam]
        # Kz_cross.T @ A_inv @ Kt_train @ A_inv @ Kz_cross, left to right
        reg = ((kz_ainv[lam] @ Kt_train) @ A_inv) @ Kz_cross
        out.append(Kt_test + cme + cme.T + reg)
    return out[0], out[1]


@no_grad
def splitkci_cind(
    x,
    y,
    z,
    split_ratio=0.5,
    ridge_lambda=1e-3,
    lambda_values=None,
    bandwidth="median",
    pval_method="gamma",
    n_bootstrap=500,
    seed=None,
    use_all_data=False,
    boot_seed=None,
):
    """Conditional independence test with train-test splitting.

    When use_all_data=True, fits two KRR models on each half and tests on
    all data using cross-predictions (no double-dipping). More powerful
    but ~4x slower due to full n×n kernel matrices. ``seed`` seeds the split,
    ``boot_seed`` the wild-bootstrap signs (None leaves either unseeded).
    ``split_ratio`` and ``ridge_lambda`` are not used: the split is always into
    two halves of ``T // 2`` rows, and the ridge is chosen by leave-one-out
    cross-validation over ``lambda_values``.
    """
    be = backend_of(x)
    xp = be.xp
    device = be.device_of(x)
    T = x.shape[0]
    x = normalize_gpu(xp.reshape(x, (-1, 1)) if x.ndim == 1 else x)
    y = normalize_gpu(xp.reshape(y, (-1, 1)) if y.ndim == 1 else y)
    z = normalize_gpu(xp.reshape(z, (-1, 1)) if z.ndim == 1 else z)

    sigma2_z = _median_bandwidth(z) ** 2 if bandwidth == "median" else bandwidth**2
    sigma2_x = _median_bandwidth(x) ** 2 if bandwidth == "median" else bandwidth**2
    sigma2_y = _median_bandwidth(y) ** 2 if bandwidth == "median" else bandwidth**2

    if lambda_values is None:
        lambda_values = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]

    perm = be.rng(seed, device="cpu").permutation(T, device="cpu")
    n_half = T // 2
    idx_1 = perm[:n_half]
    idx_2 = perm[n_half : 2 * n_half]

    if use_all_data:
        # Split KRR: fit on each half, test on ALL data
        x1, x2 = x[idx_1], x[idx_2]
        y1, y2 = y[idx_1], y[idx_2]
        z1, z2 = z[idx_1], z[idx_2]

        Kzz_1 = _gaussian_kernel(z1, sigma2_z)
        Kzz_2 = _gaussian_kernel(z2, sigma2_z)

        # KRR 1 predicts on all data, KRR 2 predicts on all data
        # CME-centered kernel = K_test + cross terms from both halves
        # For variable a (e.g. Y):
        #   Ka = Ky_all - Ky1^T @ Kzz1_inv @ Kz1_all
        #                - Ky2^T @ Kzz2_inv @ Kz2_all
        #                + Kz1_all^T @ Kzz1_inv @ Ky12 @ Kzz2_inv @ Kz2_all
        n1 = Kzz_1.shape[0]
        n2 = Kzz_2.shape[0]

        # Y|Z
        Kyy_1 = _gaussian_kernel(y1, sigma2_y)
        lam_y1 = _loo_cv_ridge(Kzz_1, Kyy_1, lambda_values)
        A_inv_y1 = be.solve(
            Kzz_1 + lam_y1 * _eye_default(be, n1, x),
            _eye_default(be, n1, x),
        )
        Kyy_2 = _gaussian_kernel(y2, sigma2_y)
        lam_y2 = _loo_cv_ridge(Kzz_2, Kyy_2, lambda_values)
        A_inv_y2 = be.solve(
            Kzz_2 + lam_y2 * _eye_default(be, n2, x),
            _eye_default(be, n2, x),
        )

        Kz1_all = _gaussian_kernel_cross(z1, z, sigma2_z)
        Kz2_all = _gaussian_kernel_cross(z2, z, sigma2_z)
        Ky1_all = _gaussian_kernel_cross(y1, y, sigma2_y)
        Ky2_all = _gaussian_kernel_cross(y2, y, sigma2_y)
        Ky_all = _gaussian_kernel(y, sigma2_y)
        Ky12 = _gaussian_kernel_cross(y1, y2, sigma2_y)

        cme_y = -Ky1_all.T @ (A_inv_y1 @ Kz1_all) - Ky2_all.T @ (A_inv_y2 @ Kz2_all)
        reg_y = Kz1_all.T @ A_inv_y1 @ Ky12 @ A_inv_y2 @ Kz2_all
        Ka = Ky_all + (cme_y + cme_y.T) / 2 + reg_y

        # X|Z
        Kxx_1 = _gaussian_kernel(x1, sigma2_x)
        lam_x1 = _loo_cv_ridge(Kzz_1, Kxx_1, lambda_values)
        A_inv_x1 = be.solve(
            Kzz_1 + lam_x1 * _eye_default(be, n1, x),
            _eye_default(be, n1, x),
        )
        Kxx_2 = _gaussian_kernel(x2, sigma2_x)
        lam_x2 = _loo_cv_ridge(Kzz_2, Kxx_2, lambda_values)
        A_inv_x2 = be.solve(
            Kzz_2 + lam_x2 * _eye_default(be, n2, x),
            _eye_default(be, n2, x),
        )

        Kx1_all = _gaussian_kernel_cross(x1, x, sigma2_x)
        Kx2_all = _gaussian_kernel_cross(x2, x, sigma2_x)
        Kx_all = _gaussian_kernel(x, sigma2_x)
        Kx12 = _gaussian_kernel_cross(x1, x2, sigma2_x)

        cme_x = -Kx1_all.T @ (A_inv_x1 @ Kz1_all) - Kx2_all.T @ (A_inv_x2 @ Kz2_all)
        reg_x = Kz1_all.T @ A_inv_x1 @ Kx12 @ A_inv_x2 @ Kz2_all
        Kb = Kx_all + (cme_x + cme_x.T) / 2 + reg_x

    else:
        # Standard split: train on one half, test on the other
        idx_train = idx_2
        idx_test = idx_1
        x_train, x_test = x[idx_train], x[idx_test]
        y_train, y_test = y[idx_train], y[idx_test]
        z_train, z_test = z[idx_train], z[idx_test]

        Kzz_train = _gaussian_kernel(z_train, sigma2_z)
        if _fast(be, Kzz_train.shape[0]):  # main's per-direction CMEs below
            Ka, Kb = _cme_both_numpy(
                x_train,
                x_test,
                y_train,
                y_test,
                z_train,
                z_test,
                sigma2_x,
                sigma2_y,
                sigma2_z,
                Kzz_train,
                lambda_values,
            )
        else:
            Ka = _cme_one_direction(
                y_train,
                y_test,
                z_train,
                z_test,
                sigma2_y,
                sigma2_z,
                Kzz_train,
                lambda_values,
                device,
            )
            Kb = _cme_one_direction(
                x_train,
                x_test,
                z_train,
                z_test,
                sigma2_x,
                sigma2_z,
                Kzz_train,
                lambda_values,
                device,
            )

    fast = _fast(be, Ka.shape[0])
    Ka_centered = _center(Ka, fast)
    Kb_centered = _center(Kb, fast)
    stat, p_val = _hsic_and_pvalue(
        Ka_centered, Kb_centered, pval_method, n_bootstrap, boot_seed, fast
    )
    return p_val, be.item(stat)


class SplitKCI(CIT_Base):
    """GPU-accelerated Split Kernel Conditional Independence Test.

    Uses train-test data splitting to control bias from kernel ridge
    regression, following Pogodin et al. (2024).

    ``split_ratio`` and ``ridge_lambda`` are accepted but not used: the data
    are always split into two halves of ``T // 2`` rows, and each kernel ridge
    regression picks its ridge by leave-one-out cross-validation over a fixed
    grid (1e-4 to 1). Both values still enter the cache key, and a value other
    than the default warns.

    Parameters
    ----------
    pval_method : {"gamma", "hbe", "bootstrap", "wild_bootstrap", "wild"}, default="gamma"
        Method used to compute p-values. ``"bootstrap"``, ``"wild_bootstrap"`` and
        ``"wild"`` all run the wild bootstrap.
    bandwidth : {"median"} or float, default="median"
        Kernel bandwidth heuristic (``"median"``) or a finite positive number.
    """

    rejects_inf = True  # an infinite tested value raises ValueError

    #: device=None moves to CUDA, when available, from this many rows (CDNOTS
    #: benchmarks on an L4 GPU; see causalts.ci_tests._device).
    _cuda_min_T = 500

    def __init__(
        self,
        data,
        device=None,
        split_ratio=0.5,
        ridge_lambda=1e-3,
        pval_method="gamma",
        n_bootstrap=500,
        bandwidth="median",
        use_all_data=False,
        seed=42,
        backend="auto",
        **kwargs,
    ):
        if not isinstance(pval_method, str) or pval_method not in _VALID_PVAL_METHODS:
            raise ValueError(
                "pval_method must be one of 'gamma', 'hbe', 'bootstrap', "
                f"'wild_bootstrap' or 'wild', got {pval_method!r}"
            )
        _validate_bandwidth(bandwidth, "median")
        device = resolve_device(self, device, locals())
        self._be = resolve_backend(self, backend, device)
        self.backend_name = self._be.name
        self.device = device  # resolve_device has replaced None
        self._data = data
        self.data_torch = self._be.asarray(
            np.asarray(data).copy(), dtype=self._be.xp.float32, device=self.device
        )
        self.split_ratio = split_ratio
        self.ridge_lambda = ridge_lambda
        ignored = [
            f"{name}={value!r}"
            for name, value, default in (
                ("split_ratio", split_ratio, 0.5),
                ("ridge_lambda", ridge_lambda, 1e-3),
            )
            if value != default
        ]
        if ignored:
            warnings.warn(
                f"SplitKCI ignores {' and '.join(ignored)}: the split is always "
                "into two halves and the ridge is chosen by leave-one-out "
                "cross-validation",
                UserWarning,
                stacklevel=external_stacklevel(),
            )
        self.pval_method = pval_method
        self.n_bootstrap = n_bootstrap
        self.bandwidth = bandwidth
        self.use_all_data = use_all_data
        self._seed = seed
        self.param_hash = (
            f"T{data.shape[0]}-split{split_ratio}-lam{ridge_lambda}"
            f"-{pval_method}-{n_bootstrap}-bw_{bandwidth}"
            f"-alldata{use_all_data}-seed{seed}-ms{kwargs.get('min_samples', 30)}"
            f"{self._be.cache_tag}"
        )
        super().__init__(data, method="splitkci", seed=seed, **kwargs)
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
        data_t = self.data_torch
        if self._has_nan:
            mask = self._pairwise_complete(X, Y, condition_set)
            self._check_rows(int(mask.sum()), condition_set)
            if mask.sum() < self._min_samples:
                p, stat = 1.0, 0.0
                self.pvalue_cache[combined_hash] = (p, stat)
                return p, stat
            data_t = self.data_torch[self._be.asarray(mask, device=self.device)]

        if condition_set is None or len(condition_set) == 0:
            p, stat = splitkci_uind(
                data_t[:, X],
                data_t[:, Y],
                bandwidth=self.bandwidth,
                pval_method=self.pval_method,
                n_bootstrap=self.n_bootstrap,
                device=self.device,
                boot_seed=self._test_seed(cache_key),
            )
        else:
            p, stat = splitkci_cind(
                data_t[:, X],
                data_t[:, Y],
                data_t[:, condition_set],
                split_ratio=self.split_ratio,
                ridge_lambda=self.ridge_lambda,
                bandwidth=self.bandwidth,
                pval_method=self.pval_method,
                n_bootstrap=self.n_bootstrap,
                seed=self._seed,
                use_all_data=self.use_all_data,
                boot_seed=self._test_seed(cache_key),
            )

        self.pvalue_cache[combined_hash] = (p, stat)
        self.pvalue_local[combined_hash] = (p, stat)
        self.save_incremental_cache(cache_key, self.param_hash, p, stat)
        return p, stat
