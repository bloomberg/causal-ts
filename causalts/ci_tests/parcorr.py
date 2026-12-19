# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""GPU-accelerated partial correlation CI test with batched evaluation."""

import hashlib
import inspect
import sys
import warnings
from collections import defaultdict
from collections.abc import Iterable

import numpy as np
from scipy import stats

from .._warnings import external_stacklevel
from ._backend import _NUMPY as _NUMPY_BACKEND
from ._device import (
    maybe_probe,
    maybe_probe_batch,
    resolve_backend,
    resolve_device,
    resolve_pending_device,
)
from .cit_test import CIT_Base, _test_columns


def _data_fingerprint(data):
    """Dataset identity hash — MD5 of every value, the shape and the dtype.

    Used in param_hash so pvalue_cache keys miss when data changes. The cache key
    is column indices only, so a hash that skips any value can return a p-value
    computed on other data (a strided sample skipped whole columns whenever the
    column count divided the stride). Hashing all of it is O(T*d), below the
    O(T*d^2) covariance the data setter builds anyway (about 1 ms at d=75,
    T=2000).
    """
    a = np.ascontiguousarray(data)
    h = hashlib.md5(f"{a.shape}-{a.dtype.str}".encode())
    h.update(a.data)
    return h.hexdigest()[:12]


def _centered64(d):
    """``d`` in float64 minus each column's mean over its finite values."""
    arr = np.array(d, dtype=np.float64)  # a copy, C-contiguous
    finite = np.isfinite(arr)
    n = finite.sum(axis=0)
    mean = np.where(finite, arr, 0.0).sum(axis=0) / np.maximum(n, 1)
    arr -= mean
    return arr


# Distinguishes builds whose cached statistic differs numerically, so a
# pvalue_cache persisted by one build misses rather than being reused by
# another. "cov64" marks the float64 covariance; earlier builds used float32,
# whose statistics differ by ~1e-8. "guard" marks the batched conditioning
# guard, which changed the batch statistic for ill-conditioned tests.
# "ols64" marks the OLS paths (complete-case NaN tests, the fallback for
# declined tests, method="ols" on CPU) computed in float64 on centred data.
# Bump on any numeric change to the estimator.
_STAT_VERSION = "cov64-guard-ols64"

# Reciprocal-condition floor for the correlation-scaled sub-covariance. Below
# this the inverse is dominated by rounding and the partial correlation is not
# determined, so the precision path declines the test instead of guessing.
_RCOND = 1e-10

# Exact types of a scalar column index (never iterable), for which
# ``_get_array_hash`` can build its key without the ``Iterable`` checks.
_SCALAR_INDEX = frozenset(
    {int, np.int64, np.int32, np.int16, np.int8, np.uint64, np.uint32, np.intp}
)


def _index_key(x, y, Z):
    """``_get_array_hash``'s key for scalar indices ``x``, ``y`` (plain ints)."""
    if x > y:
        x, y = y, x
    return f"{x}_{y}_{tuple(sorted(map(int, Z)))}"


def _is_index(v):
    """True for a scalar integer column index.

    ``bool`` is excluded: it is an ``int`` subclass, so ``True`` would otherwise
    be silently accepted as column 1.
    """
    return isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_))


def _unwrap_singleton(v):
    """``[i]`` (any one-element sequence of an index) -> ``i``; else ``v``.

    ``X=[0]`` names the same single variable as ``X=0`` (the form
    tigramite-style callers use), and every path here expects
    the scalar.
    """
    if type(v) in _SCALAR_INDEX or isinstance(v, (str, bytes)):
        return v
    if isinstance(v, Iterable):
        seq = list(v)
        if len(seq) == 1 and _is_index(seq[0]):
            return seq[0]
    return v


def _check_index(v, name):
    """Raise ``TypeError`` unless ``v`` is a valid ``X``/``Y`` index.

    Accepts a scalar integer, or (for ``ParCorrMult``-style multivariate tests)
    an iterable of them. Must run before ``_get_array_hash`` builds the cache
    key: that function calls ``int(v)`` unconditionally, so a non-integer index
    would otherwise be silently coerced into the key of an unrelated, already
    cached test and returned without ever reaching this check.
    """
    if isinstance(v, Iterable):
        if not all(_is_index(i) for i in v):
            raise TypeError(f"{name} must contain integer column indices, got {v!r}")
    elif not _is_index(v):
        raise TypeError(f"{name} must be an integer column index, got {v!r}")


def _check_condition_set(condition_set):
    """Raise ``TypeError`` unless every element of ``condition_set`` is an index."""
    if not all(_is_index(z) for z in condition_set):
        raise TypeError(
            f"condition_set must contain integer column indices, got {condition_set!r}"
        )


class ParCorr(CIT_Base):
    """GPU-accelerated partial correlation test with batched evaluation.

    Supports two methods for computing partial correlation:

    - ``"precision"`` (default): inverts the sub-covariance matrix for each
      test to obtain the partial correlation from the precision matrix.
      Much faster and more memory-efficient than OLS.
    - ``"ols"``: regresses out conditioning variables via OLS
      (torch.linalg.lstsq) and tests the Pearson correlation of residuals.

    Two paths run on the CPU in float64 on every device: the complete-case
    path for data with NaN (every query on such data) and the fallback for
    near-singular conditioning sets that the precision guard declines. A CUDA
    test can therefore mix CUDA and CPU queries; ``device`` and
    :func:`~causalts.ci_tests.device_record` name the device the test was
    built for, not where each query ran.

    Parameters
    ----------
    data : numpy.ndarray
        Input data matrix of shape (n_samples, n_features).
    device : str, optional
        Device to use ('cuda', 'mps', 'cpu' or 'auto'). None (default): CPU
        (see causalts.ci_tests._device).
    enable_batching : bool, optional
        Whether to enable batched evaluation. Default is True.
    method : str, optional
        ``"precision"`` (default) or ``"ols"``.
    backend : str, optional
        ``"auto"`` (default: NumPy on the CPU, torch on other devices),
        ``"torch"`` or ``"numpy"``. Both give the same statistics up to float rounding.
    **kwargs : dict
        Additional arguments passed to CIT_Base.
    """

    rejects_inf = True  # an infinite tested value raises ValueError

    #: device=None runs on CPU at every T (CPU was as fast or faster in
    #: CDNOTS benchmarks on an L4 GPU; see causalts.ci_tests._device).
    _cuda_min_T = None

    def __init__(
        self,
        data,
        device=None,
        enable_batching=True,
        method="precision",
        enable_caching=True,
        backend="auto",
        **kwargs,
    ):
        device = resolve_device(self, device, locals())
        self._be = resolve_backend(self, backend, device)
        self.backend_name = self._be.name
        self.device = device  # resolve_device has replaced None

        self._method = method
        # Precision path always runs on CPU — small matrix inversions (k×k, k=2-10)
        # are faster on CPU than GPU due to kernel launch overhead
        self._precision_device = "cpu"
        self._data = data
        self._cov_matrix = None
        self._cov_np = None
        # data_torch and the cached covariance are populated by the `data`
        # setter, which CIT_Base.__init__ triggers via `self.data = data`.
        # Building them here as well would do the O(T*d^2) work twice and hold
        # the first covariance live while the second is formed.
        # The data setter also sets param_hash (it fingerprints the data).
        # The cache's method name predates the class rename; kept so caches stay valid.
        super().__init__(data, method="parcorr_gpu", **kwargs)
        self.enable_batching = enable_batching and not self._has_nan
        # What the caller asked for, before NaN data switched batching off
        # (MIPooledCIT re-enables it on its complete imputed copies).
        self.batching_requested = bool(enable_batching)
        self.enable_caching = enable_caching
        if data is None:
            # built without data (assigned later, as tigramite-style tests allow): the
            # first assignment runs the check below
            self._validate_on_assign = True
        elif not self._has_nan:
            self.assert_input_data_is_valid()

    @property
    def batch_composition_invariant(self):
        """Whether a query's ``batch_test`` answer is independent of the rest
        of the batch, so a caller may regroup queries across calls (the CDNOTS
        skeleton then batches across pairs).

        Certified only for ``method="precision"`` on the NumPy backend:
        NumPy's batched ``inv`` and ``eigvalsh`` run LAPACK once per matrix,
        the conditioning guard and its OLS fallback decide per query, and
        the rest is elementwise, so every answer is bit-identical however
        queries are grouped. Not certified: ``method="ols"`` (batched least
        squares on near-collinear designs changes with the batch's other
        members, on torch by up to 1e-4 in p), the torch backend (batched
        linear algebra may dispatch by batch size), a pending ``device="auto"``
        probe (it times the first batch), subclasses (they may compute
        differently; one can opt in by overriding this attribute), an instance
        whose backend is not the canonical NumPy backend object, whose batched
        methods (``batch_test`` and the precision chunk path) are patched, or
        whose ``_get_array_hash`` is overridden in any way.

        Contract (the CDNOTS skeleton reads it statically): the answer is
        side-effect-free, deterministic for the current configuration and
        O(1), and it must hold for a whole discovery run, so do not
        reconfigure the instance (backend, method, data, patched methods)
        while a discovery uses it.
        """
        try:
            return (
                type(self) is ParCorr
                and self._method == "precision"
                and self._be is _NUMPY_BACKEND
                and not self.__dict__.get("_device_pending", False)
                and all(
                    inspect.getattr_static(self, name) is fn
                    for name, fn in _CERTIFIED_METHODS.items()
                )
                and _inline_keys_ok(self)
            )
        except Exception:
            return False

    @property
    def data(self):
        return self._data

    @data.setter
    def data(self, d):
        self._data = d
        # Per-column NaN flags, once per assignment (batch_test's OLS warning
        # looks up only the queried columns).
        self._nan_cols = np.isnan(d).any(axis=0) if d is not None else None
        self._has_nan = bool(self._nan_cols.any()) if d is not None else False
        # Per-column inf flags, once per assignment like the covariance below,
        # so the per-call check stays O(k) rather than O(T * k).
        self._inf_cols = np.isinf(d).any(axis=0) if d is not None else None
        # Clean data (the normal case) skips the per-test column checks.
        self._any_inf = bool(self._inf_cols.any()) if d is not None else False
        if self._has_nan:
            self.enable_batching = False
        if d is not None:
            # pandas copy-on-write hands out read-only ``df.values``; torch
            # warns on those, so copy only when the array is not writable.
            arr = np.asarray(d)
            if not arr.flags.writeable:
                arr = arr.copy()
            self.data_torch = self._be.asarray(
                arr, dtype=self._be.default_float(), device=self.device
            )
            # float64 copies for the OLS paths that run on the CPU, built on
            # first use (see _ols_data)
            self._data64 = self._data64_t = None
            if not self._has_nan:
                self._update_cov(d)
            else:
                self._cov_matrix = None
                self._cov_np = None
            self.param_hash = (
                f"T{d.shape[0]}-{self._method}-{_STAT_VERSION}-{_data_fingerprint(d)}"
                f"{self._be.cache_tag}"
            )
            if self.__dict__.pop("_validate_on_assign", False) and not self._has_nan:
                self.assert_input_data_is_valid()

    def _reject_inf(self, X, Y, condition_set):
        """``CIT_Base._reject_inf`` from the flags the data setter caches.

        Like the cached covariance, this assumes ``.data`` is not edited in
        place after assignment.
        """
        if self._inf_cols is None:
            # .data is None: the cached covariance still holds the old data
            raise ValueError("Data not set. Assign .data before testing.")
        if self._any_inf and self._inf_cols[_test_columns(X, Y, condition_set)].any():
            raise ValueError("ParCorr: the tested columns contain infinite values")

    def _update_cov(self, d):
        """Cache the covariance matrix backing the precision path.

        Held in float64, so the scalar and batched paths agree to 2e-16. The
        precision path inverts sub-covariance matrices, whose conditioning is
        roughly that of the data squared, and lag embedding makes near-collinear
        conditioning sets routine. The cost is d*d*8 bytes, independent of T,
        and batched throughput is the same as under float32 (6.62 us/test at
        T=1000, d=30).
        """
        xp = self._be.xp
        data_t = self._be.asarray(
            np.ascontiguousarray(d, dtype=np.float64), device=self._precision_device
        )
        data_centered = data_t - xp.mean(data_t, axis=0, keepdims=True)
        self._cov_matrix = (data_centered.T @ data_centered) / (
            data_centered.shape[0] - 1
        )
        # Zero-copy view; the scalar path indexes it with numpy fancy indexing.
        self._cov_np = self._be.to_numpy(self._cov_matrix)

    def _get_array_hash(self, X, Y, Z):
        """Hash a (X, Y, Z) CI test triple using column indices only.

        Since the dataset is fixed for the lifetime of this CI object, column
        index i always refers to the same data — no need to SHA1-hash the
        actual array contents. Plain integer formatting is ~10-25x faster
        than SHA1 and produces collision-free keys for our index range.
        """
        if Z is None:
            Z = []
        if self is not None:  # tests call the key logic unbound
            resolve_pending_device(self, X, Y, Z)  # param_hash names the device
        if type(X) in _SCALAR_INDEX and type(Y) in _SCALAR_INDEX:
            return _index_key(int(X), int(Y), Z)  # the common case, same key
        x = int(X) if not isinstance(X, Iterable) else tuple(sorted(int(i) for i in X))
        y = int(Y) if not isinstance(Y, Iterable) else tuple(sorted(int(i) for i in Y))
        z = tuple(sorted(int(i) for i in Z))
        lo, hi = (min(x, y), max(x, y)) if isinstance(x, int) else tuple(sorted([x, y]))
        return f"{lo}_{hi}_{z}"

    def __call__(self, X, Y, condition_set=None):
        """Perform partial correlation test for given variables.

        Parameters
        ----------
        X : int
            Index of variable X.
        Y : int
            Index of variable Y.
        condition_set : list, optional
            Indices of conditioning variables.

        Returns
        -------
        tuple
            (p_value, statistic)
        """
        self.n_tests += 1
        if condition_set is None:
            condition_set = []
        X, Y = _unwrap_singleton(X), _unwrap_singleton(Y)
        _check_index(X, "X")
        _check_index(Y, "Y")
        _check_condition_set(condition_set)
        # Before the cache: an entry persisted by an older build must not
        # answer for an infinite input.
        self._reject_inf(X, Y, condition_set)

        cache_key = self._get_array_hash(X, Y, condition_set)
        cache_key = f"{self.method}-{cache_key}"
        combined_hash = cache_key, self.param_hash
        if combined_hash in self.pvalue_cache:
            return self.pvalue_cache[combined_hash]
        maybe_probe(self, X, Y, condition_set)  # usually a no-op (see _device)
        self.n_actual_tests += 1

        if self._has_nan:
            mask = self._pairwise_complete(X, Y, condition_set)
            n_valid = int(mask.sum())
            self._check_rows(n_valid, condition_set)
            if n_valid < self._min_samples:
                self.pvalue_cache[combined_hash] = 1.0, 0.0
                return 1.0, 0.0
            data_clean = self._be.asarray(
                self._centered_data64()[mask],
                dtype=self._be.xp.float64,
                device=self._precision_device,
            )
            val = self._compute_parcorr_on(data_clean, X, Y, condition_set)
            pval = self._analytic_pvalue(val, condition_set, n_override=n_valid)
        else:
            # strict mode holds clean data to the same row minimum
            self._check_rows(self.data_torch.shape[0], condition_set)
            val = None
            if (
                self._method == "precision"
                and self._cov_np is not None
                and _is_index(X)
                and _is_index(Y)
            ):
                val = self._compute_parcorr_precision(X, Y, condition_set)
                if val is None:
                    val = self._compute_parcorr_canonical(X, Y, condition_set)
            if val is None:
                val = self._compute_parcorr(X, Y, condition_set)
            pval = self._analytic_pvalue(val, condition_set)

        self.pvalue_cache[combined_hash] = pval, val
        self.save_incremental_cache(cache_key, self.param_hash, pval, val)
        return pval, val

    def _centered_data64(self):
        """The data in float64, each column centred, as a NumPy array."""
        if getattr(self, "_data64", None) is None:  # also: pickled before it
            self._data64 = _centered64(self._data)
        return self._data64

    def _ols_data(self):
        """Data for the OLS paths: float64 (centred) on the CPU, else the
        working tensor (float32 on a GPU, for throughput).

        The OLS paths (``method="ols"`` and the fallback for tests the
        precision guard declines, which are near-singular by construction)
        solve least squares on the data; in float32 their rounding swamped
        near-collinear conditioning sets and large column offsets, giving
        p-values far from float64 partial correlation's.
        """
        if self._be.device_type(self.data_torch) != "cpu":
            return self.data_torch
        return self._cpu_data64()

    def _cpu_data64(self):
        """``_centered_data64`` as a CPU tensor of this backend (cached)."""
        if getattr(self, "_data64_t", None) is None:
            self._data64_t = self._be.asarray(
                self._centered_data64(), dtype=self._be.xp.float64, device="cpu"
            )
        return self._data64_t

    def _compute_parcorr(self, X, Y, condition_set):
        """Compute partial correlation between X and Y given condition_set."""
        data = self._ols_data()
        x = data[:, X][:, None]  # (T, 1)
        y = data[:, Y][:, None]  # (T, 1)

        # Standardize
        x = self._standardize(x)
        y = self._standardize(y)

        if len(condition_set) > 0:
            z = data[:, condition_set]  # (T, d)
            z = self._standardize(z)
            # Residualize X and Y w.r.t. Z
            x_resid = self._residualize(z, x)
            y_resid = self._residualize(z, y)
        else:
            x_resid = x
            y_resid = y

        # Pearson correlation of residuals
        val = self._pearson_corr(x_resid[:, 0], y_resid[:, 0])
        return float(val)

    def _compute_parcorr_canonical(self, X, Y, condition_set):
        """``_compute_parcorr`` in ``_get_array_hash``'s canonical column order.

        The OLS fallback for tests the precision guard declines, in float64 on
        centred data on every device (in float32 these near-singular solves
        gave p-values far from float64 partial correlation's). ``lstsq`` on
        rank-deficient inputs is order-sensitive, so ordering like the cache
        key keeps cache-equivalent calls, scalar or batched, on one answer.
        Clipped because rounding can land a near-collinear correlation just
        above 1. Runs on CPU off a CPU device: MPS has no
        ``lstsq``, and CUDA's only driver (``gels``, QR without pivoting)
        assumes a full-rank Z, which a declined test never has; CPU's default
        ``gelsy`` pivots and copes with rank deficiency.

        Known issue: some torch builds (seen on torch 2.6.0, MKL) return a
        different ``gelsy`` solution on repeated CPU calls with the same
        rank-deficient input, depending on allocator state. There a declined
        test's rho is not reproducible from call to call (it moved by up to
        0.28, and by more on near-singular designs, over 200 calls), so the
        order and scalar/batch agreement above holds only per call; the tests
        check it only on builds that repeat (``tests/_lstsq_probe.py``). torch
        2.15 repeats exactly; the NumPy backend (SciPy's ``gelsy``) is not
        affected.
        """
        x, y = sorted((int(X), int(Y)))
        z = sorted(int(i) for i in condition_set)
        val = self._compute_parcorr_on(self._cpu_data64(), x, y, z)
        return float(np.clip(val, -1.0, 1.0))

    def _compute_parcorr_precision(self, X, Y, condition_set):
        """Partial correlation read off the cached covariance matrix.

        The estimator ``_batch_test_precision`` uses — invert the (2 + |Z|)
        sub-covariance and take ``-P01 / sqrt(P00 * P11)`` — applied to a single
        test, so a scalar call costs one small inversion rather than an OLS
        solve over all T rows.

        Returns ``None`` when the partial correlation is not numerically
        determined, leaving the caller to fall back to the OLS path rather than
        returning a wrong number. ``np.linalg.inv`` raising is not a sufficient
        test: a sub-covariance can be rank-deficient to working precision, invert
        without complaint, and yield a plausible-looking but badly wrong rho (or
        one far outside [-1, 1], which ``_analytic_pvalue`` would then clip to 1
        and report as p = 0). The conditioning of a covariance is roughly that of
        the data squared, so the reciprocal-condition test below is the check
        that actually decides whether the inverse can be trusted.
        Column order is canonicalized to match ``_get_array_hash``'s cache-key
        equivalence (``X``/``Y`` sorted, ``condition_set`` sorted) before any
        arithmetic. ``eigvalsh`` is permutation-invariant mathematically but
        not bit-for-bit in floating point, so two calls the cache treats as the
        same test could otherwise evaluate the conditioning check on
        differently-ordered — and therefore not bit-identical — matrices. That
        matters exactly at the ``_RCOND`` boundary: measured case, the same
        data's reciprocal condition varied from 9.99997e-11 to 9.99998e-11
        across the four ``(X, Y)``/``Z`` orderings of one semantic test, a
        difference of about 1 part in 1e5 — enough that a different BLAS build
        landing a hair on the other side of the cutoff for only one ordering
        would let a cache-equivalent query accept on one call and decline (to
        the very different `method="ols"` value) on another.
        """
        x, y = sorted((int(X), int(Y)))
        z = sorted(int(i) for i in condition_set)
        idx = np.array([x, y] + z, dtype=np.intp)
        sub = self._cov_np[np.ix_(idx, idx)]

        # Each `not (... )` also rejects NaN, which compares False either way.
        diag = np.diag(sub)
        if not (diag > 0).all():
            return None  # constant, negative or NaN variance

        scale = np.sqrt(diag)
        if len(condition_set) == 0:
            return float(np.clip(sub[0, 1] / (scale[0] * scale[1]), -1.0, 1.0))

        # Work in the correlation scaling: identical partial correlation, but
        # unit-invariant, so one threshold is meaningful for any input.
        corr = sub / scale / scale[:, None]

        # Reciprocal condition number of the correlation-scaled sub-covariance.
        # A Cholesky-pivot test was tried first but rejected: the smallest
        # pivot depends on elimination order, which is [X, Y] + condition_set
        # here — a set whose *sorted* form is the cache key. Two callers
        # passing the same conditioning set in a different order would then
        # collide on one cache entry while the pivot test disagreed on whether
        # to trust the inverse. Measured case: reciprocal condition 4e-18
        # (should decline) with a pivot test of 3.6e-4 (would accept, and did,
        # returning rho = -0.17 against a true -0.97) for one ordering, while a
        # permutation of the same conditioning set correctly declined.
        # eigvalsh is invariant to the ordering of condition_set by construction.
        eig = np.linalg.eigvalsh(corr)
        if not (eig[0] > 0 and eig[0] / eig[-1] > _RCOND):
            return None

        try:
            prec = np.linalg.inv(corr)
        except np.linalg.LinAlgError:
            return None
        denom = prec[0, 0] * prec[1, 1]
        if not (prec[0, 0] > 0 and prec[1, 1] > 0 and denom < np.inf):
            return None

        rho = -prec[0, 1] / np.sqrt(denom)
        if not (abs(rho) <= 1.0 + 1e-8):
            return None
        return float(np.clip(rho, -1.0, 1.0))

    def _standardize(self, v):
        """Standardize tensor along sample dimension (dim=0)."""
        xp = self._be.xp
        mean = xp.mean(v, axis=0, keepdims=True)
        std = xp.std(v, axis=0, correction=1, keepdims=True)
        # Avoid division by zero for constant columns
        std = xp.where(std == 0, xp.ones_like(std), std)
        return (v - mean) / std

    def _residualize(self, z, target):
        """Compute residuals of regressing target on z via OLS."""
        beta = self._be.lstsq(z, target)
        return target - z @ beta

    def _pearson_corr(self, x, y):
        """Compute Pearson correlation between two 1-D tensors."""
        xp = self._be.xp
        x_c = x - xp.mean(x)
        y_c = y - xp.mean(y)
        num = xp.sum(x_c * y_c)
        denom = xp.sqrt(xp.sum(x_c * x_c) * xp.sum(y_c * y_c))
        if denom == 0:
            return 0.0
        return num / denom

    def _compute_parcorr_on(self, data_clean, X, Y, condition_set):
        """Compute partial correlation on a subset of rows (for NaN handling)."""
        x = self._standardize(data_clean[:, X][:, None])
        y = self._standardize(data_clean[:, Y][:, None])
        if condition_set and len(condition_set) > 0:
            z = self._standardize(data_clean[:, condition_set])
            x = self._residualize(z, x)
            y = self._residualize(z, y)
        return float(self._pearson_corr(x[:, 0], y[:, 0]))

    def _analytic_pvalue(self, val, condition_set, n_override=None):
        """Compute analytic p-value using Student's t-distribution."""
        T = n_override if n_override is not None else self.data_torch.shape[0]
        dim_z = (
            len(condition_set)
            if condition_set is not None and len(condition_set) > 0
            else 0
        )
        deg_f = T - dim_z - 2

        if deg_f < 1:
            return np.nan
        if abs(abs(val) - 1.0) <= sys.float_info.min:
            return 0.0

        # Clamp to avoid sqrt of negative
        val_clamped = np.clip(val, -1 + 1e-15, 1 - 1e-15)
        trafo_val = val_clamped * np.sqrt(deg_f / (1.0 - val_clamped**2))
        pval = stats.t.sf(np.abs(trafo_val), deg_f) * 2
        return pval

    def batch_test(self, tests, max_batch_size=2048):
        """Evaluate many CI tests in batched GPU operations.

        Parameters
        ----------
        tests : list of tuples
            Each element is (X, Y, condition_set) where X, Y are ints
            and condition_set is a list of ints (or None).
        max_batch_size : int, optional
            Maximum batch size per GPU kernel launch. Default 2048.

        Returns
        -------
        list of tuples
            Each element is (p_value, statistic) in the same order as input.
        """
        scalar = _SCALAR_INDEX
        if not all(type(X) in scalar and type(Y) in scalar for X, Y, _ in tests):
            tests = [
                (_unwrap_singleton(X), _unwrap_singleton(Y), cond)
                for X, Y, cond in tests
            ]
        # One check over every column the batch reads, before the cache. The
        # constructor's check is skipped when the data has NaN, and data
        # assigned later is never checked.
        if self._inf_cols is None:
            raise ValueError("Data not set. Assign .data before testing.")
        if self._any_inf:
            cols = set()
            for X, Y, cond in tests:
                cols.update(_test_columns(X, Y, cond))
            if cols and self._inf_cols[sorted(cols)].any():
                raise ValueError("ParCorr: the tested columns contain infinite values")
        if self.strict_untestable:  # same row minimum as the scalar path
            n_rows = self.data_torch.shape[0]
            for _, _, cond in tests:
                self._check_rows(n_rows, cond)
        # A pending device choice is settled on the whole first batch, before
        # the cache keys (they name the device), cached or not.
        maybe_probe_batch(self, tests)
        if not self.enable_caching:
            return self._batch_test_fast(tests)

        results = [None] * len(tests)

        # Normalize condition sets, compute hashes once, deduplicate
        hashes = [None] * len(tests)
        uncached_hashes = {}  # combined_hash -> first index
        uncached_indices = []
        # combined_hash -> the later indices duplicating its first (uncached) one;
        # only duplicated hashes get a list (fewer objects for the GC to track)
        dedup_map = {}

        self.n_tests += len(tests)
        prefix, param_hash, cache = (
            f"{self.method}-",
            self.param_hash,
            self.pvalue_cache,
        )
        # Build the keys inline only when _get_array_hash is certainly the
        # base method (no subclass, instance or runtime override); otherwise
        # look it up per query, as before, so a dynamic lookup still applies.
        inline = _inline_keys_ok(self)
        scalar = _SCALAR_INDEX
        for i, (X, Y, cond) in enumerate(tests):
            if cond is None:
                cond = []
                tests[i] = (X, Y, cond)

            if inline and type(X) in scalar and type(Y) in scalar:
                raw_hash = _index_key(int(X), int(Y), cond)
            else:
                raw_hash = self._get_array_hash(X, Y, cond)
            combined_hash = (prefix + raw_hash, param_hash)
            hashes[i] = combined_hash

            if combined_hash in cache:
                results[i] = cache[combined_hash]
            elif combined_hash in uncached_hashes:
                # Duplicate of another uncached test — will reuse its result
                dedup_map.setdefault(combined_hash, []).append(i)
            else:
                uncached_hashes[combined_hash] = i
                uncached_indices.append(i)

        if not uncached_indices:
            return results
        # Group unique uncached tests by conditioning set size
        groups = defaultdict(list)
        for i in uncached_indices:
            X, Y, cond = tests[i]
            groups[len(cond)].append(i)

        T = self.data_torch.shape[0]

        if self._method == "precision":
            self._batch_test_precision(tests, groups, hashes, results, dedup_map, T)
        else:
            if self._has_nan and self._uncached_touch_nan(tests, uncached_indices):
                # Kept as before (NaN p-values, cached); only the warning is new.
                # It fires when they are computed; a cache hit returns them silently.
                # Queries whose columns are all NaN-free get finite p-values and
                # do not warn.
                warnings.warn(
                    "ParCorr.batch_test with method='ols' returns NaN p-values "
                    "for queries whose columns contain NaN. Call the test per "
                    "query, ci_test(X, Y, Z), which uses the pairwise-complete "
                    "rows, or impute the data.",
                    UserWarning,
                    stacklevel=external_stacklevel(),
                )
            self._batch_test_ols(
                tests, groups, hashes, results, dedup_map, T, max_batch_size
            )

        return results

    def _uncached_touch_nan(self, tests, uncached_indices):
        """Whether any query about to be computed uses a column with NaN."""
        nan_cols = getattr(self, "_nan_cols", None)
        if nan_cols is None:  # a subclass data setter that does not set it
            nan_cols = np.isnan(np.asarray(self.data)).any(axis=0)
        for i in uncached_indices:
            X, Y, cond = tests[i]
            if nan_cols[int(X)] or nan_cols[int(Y)]:
                return True
            if any(nan_cols[int(c)] for c in cond):
                return True
        return False

    def _batch_conditioning_guard(self, sub_cov):
        """Vectorized form of the scalar path's conditioning guard.

        Returns ``(trust, near)`` boolean masks: ``trust`` is True where
        inverting this sub-covariance can be believed; ``near`` marks rows
        whose reciprocal condition is within 100x of ``_RCOND``, where torch
        and NumPy rounding can land on opposite sides of the cutoff, so the
        caller re-decides them with the scalar guard itself. Mirrors
        ``_compute_parcorr_precision`` (bloomberg/causal-ts#73) entry for
        entry — reject non-positive or non-finite variance first, then, for
        ``k > 2``, require the reciprocal condition of the
        correlation-scaled matrix to stay above ``_RCOND`` via ``eigvalsh``.
        Matrices failing the variance gate are replaced by the identity before
        ``eigvalsh`` so one degenerate test cannot poison the whole chunk with
        NaN (LAPACK rejects non-finite input outright and would take the
        batch down with it).

        ``k == 2`` needs no eigenvalue sweep: with no conditioning set there
        is no inverse to guard, and the scalar path gates that case on the
        variance alone. The guard runs in float64 (the covariance cache is
        float64) because a reciprocal condition of 4e-18 — the construction
        of bloomberg/causal-ts#74 — drowns below float32's ~1e-7 eigenvalue noise, which
        would let the check accept exactly the matrices it exists to reject.
        """
        xp = self._be.xp
        B, k = sub_cov.shape[0], sub_cov.shape[-1]
        diag = xp.linalg.diagonal(sub_cov)
        # Reshape rather than all(axis=(-1, -2)): tuple dims need torch >= 2.2.
        finite = xp.all(xp.reshape(xp.isfinite(sub_cov), (B, k * k)), axis=-1)
        ok = xp.all(diag > 0, axis=-1) & finite
        if k == 2:
            return ok, xp.zeros_like(ok)
        eye = xp.eye(k, dtype=sub_cov.dtype, device=self._precision_device)
        sub = xp.where(ok[:, None, None], sub_cov, eye)
        scale = xp.sqrt(xp.linalg.diagonal(sub))
        corr = sub / scale[:, :, None] / scale[:, None, :]
        eig = self._be.eigvalsh(corr)
        rcond = eig[:, 0] / eig[:, -1]
        near = ok & (rcond > _RCOND / 100) & (rcond < _RCOND * 100)
        return ok & (eig[:, 0] > 0) & (rcond > _RCOND), near

    def _guarded_precision_chunk(self, tests, chunk_idx, T):
        """Evaluate one uniform-|Z| chunk: guarded precision rho, OLS fallback.

        The precision estimator the scalar path guards in
        ``_compute_parcorr_precision`` (the batched paths inverted
        unconditionally and could return a badly wrong rho for a
        rank-deficient sub-covariance, which ``_analytic_pvalue`` then clips
        toward p = 0). The guard runs first; every test it declines — or
        whose inverse fails the scalar path's post-inversion checks — is
        recomputed through ``_compute_parcorr_canonical``, exactly what
        ``__call__`` does when the scalar guard returns None, so both entry
        points return the same statistic for a declined test. A batched OLS
        would not: float32
        batched and single-matrix ``lstsq`` disagree by up to ~0.3 in rho on
        these rank-deficient inputs. Declines are a small share even on
        collinear data (a CDNOTS run with a duplicated column, T=1000, d=7:
        45 of 1931 tests at num_lags=1, 75 of 4287 at 2, in about the time of
        the same run without the duplicate), so the per-test loop stays
        cheap; a well-conditioned chunk pays only the guard (about +17% on
        50k tests at T=1000, d=30). Inverting only identity-replaced matrices
        keeps an exactly singular input from raising inside
        ``torch.linalg.inv``.

        Row order is canonicalized the way ``_get_array_hash`` sorts the
        cache key (X/Y pair first, then Z), for the same reason the scalar
        guard canonicalizes: one semantic test must evaluate one matrix, or
        two orderings the cache treats as one entry could land on opposite
        sides of ``_RCOND`` in floating point.

        Returns ``(pvals, vals)`` numpy arrays aligned with ``chunk_idx``.
        """
        if self._cov_matrix is None:
            # NaN data: no full-sample covariance to slice (it previously
            # failed here with "'NoneType' object is not subscriptable").
            raise ValueError(
                "ParCorr.batch_test needs NaN-free data (enable_batching is "
                "False for this data). Call the test per query, ci_test(X, Y, Z), "
                "which uses the pairwise-complete rows, or impute the data."
            )
        be, xp = self._be, self._be.xp
        dev = self._precision_device
        d = len(tests[chunk_idx[0]][2])
        k = d + 2
        B = len(chunk_idx)

        idx_np = np.zeros((B, k), dtype=np.int64)
        for b, idx in enumerate(chunk_idx):
            X, Y, cond = tests[idx]
            # int(): any iterable of ints, numpy ints or torch scalars on any
            # device, as before; the tail is sorted below
            idx_np[b, 0] = int(X)
            idx_np[b, 1] = int(Y)
            idx_np[b, 2:] = [int(c) for c in cond]

        idx_np[:, :2].sort(axis=1)
        idx_np[:, 2:].sort(axis=1)
        idx_array = be.asarray(idx_np, device=dev)

        # Extract sub-covariance matrices: (B, k, k)
        sub_cov = self._cov_matrix[idx_array[:, :, None], idx_array[:, None, :]]

        trust, near = self._batch_conditioning_guard(sub_cov)
        if k == 2:
            rho = sub_cov[:, 0, 1] / xp.sqrt(sub_cov[:, 0, 0] * sub_cov[:, 1, 1])
        else:
            eye = xp.eye(k, dtype=sub_cov.dtype, device=dev)
            safe = (
                sub_cov
                if bool(xp.all(trust))
                else xp.where(trust[:, None, None], sub_cov, eye)
            )
            # inv_ex reports a failed row instead of raising for the chunk: the
            # guard approved the correlation-scaled matrix, and the raw one can
            # still hit an exact zero pivot (e.g. a variance that underflows).
            prec, info = be.inv_ex(safe)
            denom = prec[:, 0, 0] * prec[:, 1, 1]
            rho = -prec[:, 0, 1] / xp.sqrt(denom)
            pre = trust
            # The scalar path's post-inversion checks, elementwise (NaN
            # comparisons read False, so a poisoned row declines as well).
            trust = (
                trust
                & (info == 0)
                & (prec[:, 0, 0] > 0)
                & (prec[:, 1, 1] > 0)
                & (denom < float("inf"))
                & (xp.abs(rho) <= 1.0 + 1e-8)
            )
            # Same cutoff hazard for the |rho| check as for the rcond one, and
            # this raw-covariance inverse can fail where the scalar
            # correlation-scaled one does not (e.g. overflow at extreme scale).
            near = near | (xp.abs(rho) > 1.0 - 1e-6) | (pre & ~trust)

        vals_np = be.to_numpy(rho).astype(np.float64)
        trust_np = be.to_numpy(trust)
        near_np = be.to_numpy(near)
        for j in np.flatnonzero(~trust_np | near_np):
            X, Y, cond = tests[chunk_idx[j]]
            val = self._compute_parcorr_precision(X, Y, cond) if near_np[j] else None
            if val is None:
                val = self._compute_parcorr_canonical(X, Y, cond)
            vals_np[j] = val

        # Clip before the exact-one check, as `__call__` does.
        vals_np = np.clip(vals_np, -1.0, 1.0)
        vals_clamped = np.clip(vals_np, -1 + 1e-15, 1 - 1e-15)

        deg_f = T - d - 2
        if deg_f < 1:
            pvals = np.full(B, np.nan)
        else:
            trafo_vals = vals_clamped * np.sqrt(deg_f / (1.0 - vals_clamped**2))
            pvals = stats.t.sf(np.abs(trafo_vals), deg_f) * 2
            exact_one = np.abs(np.abs(vals_np) - 1.0) <= sys.float_info.min
            pvals[exact_one] = 0.0

        return pvals, vals_np

    def _batch_test_fast(self, tests, max_batch_size=50_000):
        """Fast path: skip all SHA1 hashing, caching, and deduplication.

        For CI tests that are cheap to compute (e.g., the ParCorr
        "precision" method), SHA1 hashing costs ~5 µs/test while the actual
        computation costs ~17 µs/test. With a typical cache hit rate of <10%,
        caching is net-negative — hashing overhead exceeds savings. This path
        groups tests by conditioning-set size and calls
        ``_batch_test_precision`` directly.
        """
        results = [None] * len(tests)
        groups = defaultdict(list)
        for i, (X, Y, cond) in enumerate(tests):
            if cond is None:
                cond = []
                tests[i] = (X, Y, cond)
            self.n_tests += 1
            self.n_actual_tests += 1
            groups[len(cond)].append(i)

        if not groups:
            return results

        T = self.data_torch.shape[0]

        for d, indices in groups.items():
            for chunk_start in range(0, len(indices), max_batch_size):
                chunk_idx = indices[chunk_start : chunk_start + max_batch_size]
                pvals, vals = self._guarded_precision_chunk(tests, chunk_idx, T)
                for j, idx in enumerate(chunk_idx):
                    results[idx] = (float(pvals[j]), float(vals[j]))

        return results

    def _batch_test_precision(
        self, tests, groups, hashes, results, dedup_map, T, max_batch_size=50_000
    ):
        """Batch CI tests via precision matrix (covariance inversion).

        Uses CUDA when available (fast batched inv), CPU otherwise.
        MPS falls back to CPU due to kernel launch overhead on small matrices.

        Tests are processed in chunks of ``max_batch_size`` to bound memory
        usage (at d=50 scale-free, a single depth can produce 7M+ tests;
        processing them all at once would allocate multi-GB tensors).
        Each chunk runs through ``_guarded_precision_chunk``: the scalar
        path's conditioning guard, with per-test OLS fallback for anything it
        declines.
        """
        for d, indices in groups.items():
            for chunk_start in range(0, len(indices), max_batch_size):
                chunk_idx = indices[chunk_start : chunk_start + max_batch_size]
                pvals, vals = self._guarded_precision_chunk(tests, chunk_idx, T)

                for j, idx in enumerate(chunk_idx):
                    p, v = float(pvals[j]), float(vals[j])
                    result = (p, v)
                    combined_hash = hashes[idx]
                    self.pvalue_cache[combined_hash] = result
                    cache_key = combined_hash[0]
                    self.save_incremental_cache(cache_key, self.param_hash, p, v)

                    results[idx] = result
                    self.n_actual_tests += 1
                    for dup_idx in dedup_map.get(combined_hash, ()):
                        results[dup_idx] = result  # one computation, counted once

    def _batch_test_ols(
        self, tests, groups, hashes, results, dedup_map, T, max_batch_size
    ):
        """Batch CI tests via OLS residualization (original approach)."""
        data = self._ols_data()
        for d, indices in groups.items():
            for start in range(0, len(indices), max_batch_size):
                batch_idx = indices[start : start + max_batch_size]
                B = len(batch_idx)

                be, xp = self._be, self._be.xp
                # Vectorized tensor construction via advanced indexing
                # int(): indices may be numpy ints or torch scalars on any device
                x_cols = be.asarray(
                    np.array([int(tests[idx][0]) for idx in batch_idx], dtype=np.int64)
                )
                y_cols = be.asarray(
                    np.array([int(tests[idx][1]) for idx in batch_idx], dtype=np.int64)
                )
                # (T, B) -> (B, T, 1)
                x_batch = data[:, x_cols].T[..., None]
                y_batch = data[:, y_cols].T[..., None]

                if d > 0:
                    # Flatten all conditioning columns, gather, reshape
                    z_flat = be.asarray(
                        np.array(
                            [int(c) for idx in batch_idx for c in tests[idx][2]],
                            dtype=np.int64,
                        )
                    )
                    # (T, B*d) -> (B, d, T) -> (B, T, d)
                    z_batch = xp.permute_dims(
                        xp.reshape(data[:, z_flat].T, (B, d, T)), (0, 2, 1)
                    )

                # Standardize along T dimension (dim=1)
                x_batch = self._batch_standardize(x_batch)
                y_batch = self._batch_standardize(y_batch)

                if d > 0:
                    z_batch = self._batch_standardize(z_batch)
                    x_resid = self._batch_residualize(z_batch, x_batch)
                    y_resid = self._batch_residualize(z_batch, y_batch)
                else:
                    x_resid = x_batch
                    y_resid = y_batch

                # Batched Pearson correlation
                vals = self._batch_pearson_corr(x_resid[..., 0], y_resid[..., 0])

                # Vectorized p-value computation
                vals_np = be.to_numpy(vals)
                deg_f = T - d - 2
                if deg_f < 1:
                    pvals = np.full(B, np.nan)
                else:
                    vals_clamped = np.clip(vals_np, -1 + 1e-15, 1 - 1e-15)
                    trafo_vals = vals_clamped * np.sqrt(deg_f / (1.0 - vals_clamped**2))
                    pvals = stats.t.sf(np.abs(trafo_vals), deg_f) * 2
                    exact_one = np.abs(np.abs(vals_np) - 1.0) <= sys.float_info.min
                    pvals[exact_one] = 0.0

                # Store results, cache, and propagate to duplicates
                for j, idx in enumerate(batch_idx):
                    p, v = float(pvals[j]), float(vals_np[j])
                    result = (p, v)
                    combined_hash = hashes[idx]
                    self.pvalue_cache[combined_hash] = result
                    cache_key = combined_hash[0]
                    self.save_incremental_cache(cache_key, self.param_hash, p, v)

                    # Assign to this index and all its duplicates
                    results[idx] = result
                    self.n_actual_tests += 1
                    for dup_idx in dedup_map.get(combined_hash, ()):
                        results[dup_idx] = result  # one computation, counted once

        return results

    def _batch_standardize(self, v):
        """Standardize batched tensor along sample dimension (dim=1).

        Parameters
        ----------
        v : array
            Shape (B, T, d)
        """
        xp = self._be.xp
        mean = xp.mean(v, axis=1, keepdims=True)
        std = xp.std(v, axis=1, correction=1, keepdims=True)
        std = xp.where(std == 0, xp.ones_like(std), std)
        return (v - mean) / std

    def _batch_residualize(self, z, target):
        """Batched OLS residualization.

        Parameters
        ----------
        z : array
            Shape (B, T, d)
        target : array
            Shape (B, T, 1)

        Returns
        -------
        array
            Residuals, shape (B, T, 1)
        """
        beta = self._be.lstsq(z, target)  # (B, d, 1)
        return target - z @ beta

    def _batch_pearson_corr(self, x, y):
        """Batched Pearson correlation.

        Parameters
        ----------
        x : array
            Shape (B, T)
        y : array
            Shape (B, T)

        Returns
        -------
        array
            Correlation values, shape (B,)
        """
        xp = self._be.xp
        x_c = x - xp.mean(x, axis=1, keepdims=True)
        y_c = y - xp.mean(y, axis=1, keepdims=True)
        num = xp.sum(x_c * y_c, axis=1)
        denom = xp.sqrt(xp.sum(x_c**2, axis=1) * xp.sum(y_c**2, axis=1))
        denom = xp.where(denom == 0, xp.ones_like(denom), denom)
        return num / denom


#: ParCorr._get_array_hash as defined here, for :func:`_inline_keys_ok`.
_BASE_GET_HASH = ParCorr.__dict__["_get_array_hash"]

#: The batched precision path as defined here: ``batch_composition_invariant``
#: holds only while lookup reaches these. The scalar fallbacks a declined test
#: takes (``_compute_parcorr_precision`` / ``_canonical``) run per query by
#: construction, so wrapping them does not affect invariance.
_CERTIFIED_METHODS = {
    name: ParCorr.__dict__[name]
    for name in (
        "batch_test",
        "_batch_test_precision",
        "_guarded_precision_chunk",
        "_batch_conditioning_guard",
    )
}


def _inline_keys_ok(ci):
    """Whether ``batch_test`` may build cache keys with ``_index_key``
    instead of calling ``ci._get_array_hash``: only when lookup of that name
    certainly reaches the unmodified base method. A subclass or instance
    override, a runtime patch of the base method or a custom
    ``__getattribute__`` all fall back to calling it."""
    try:
        return type(ci).__getattribute__ is object.__getattribute__ and (
            inspect.getattr_static(ci, "_get_array_hash") is _BASE_GET_HASH
        )
    except Exception:
        return False


def __getattr__(name):
    from ._renamed import missing

    # Removed copies of tigramite code; the error names the replacement.
    raise missing(__name__, name, ("PartialCorr", "CondIndTest"))
