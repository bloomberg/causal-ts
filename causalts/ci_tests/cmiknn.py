# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

import numpy as np

from . import _chebyshev as _cheb
from . import _numba
from . import _shuffle_neighbors as _nbrs
from ._backend import _CDIST_TILE_ELEMS, backend_of
from ._device import cache_device_tag, maybe_probe, resolve_backend, resolve_device
from .cit_test import CIT_Base, is_constant

_INF = float("inf")


def _resolve_k(k, knn):
    """``k`` from the ``k`` / ``knn`` (its alias) arguments; 0.2 when neither."""
    if knn is None:
        return 0.2 if k is None else k
    if k is not None and k != knn:
        raise ValueError(f"k={k!r} and knn={knn!r} differ; knn is an alias of k")
    return knn


def _check_workers(workers):
    if workers is None or workers == -1:
        return workers
    if isinstance(workers, bool) or not isinstance(workers, (int, np.integer)):
        raise ValueError(f"workers must be an int, -1 or None, got {workers!r}")
    if workers < 1:
        raise ValueError(f"Invalid number of workers {workers}, must be -1 or > 0")
    return int(workers)


def _fused_counts(a, x_idx, y_idx, z_idx, knn, threads):
    """Frenzel-Pompe counts ``(k_xz, k_yz, k_z)`` from one numba pass, or ``None``.

    Runs the :mod:`~causalts.ci_tests._knn_counts` kernel, which computes each row's
    max-norm distances once for the full, XZ, YZ and Z spaces. Its k-th
    distance, ``* (1 - 1e-9)`` shrink and ``<=`` counts are the matrix path's
    float operations, so the counts are identical; it was 2-4x faster than the
    matrix path at every T measured (30-5000). ``threads``: None for the numba
    thread budget, 1 for the serial build, n for up to n threads (see
    ``CMIknn.workers``); one parallel launch at a time per process. ``None``
    when numba cannot run it.
    """
    a = np.ascontiguousarray(a, dtype=np.float64)
    cols = [np.asarray(c, dtype=np.int64) for c in (x_idx, y_idx, z_idx)]
    return _run_counts_kernel(
        "_knn_counts",
        "_knn_counts_serial",
        "_knn_counts_parallel",
        (a, *cols, int(knn)),
        a.shape[0],
        threads,
        "the CMIknn neighbour-count kernel failed ({}); CMIknn uses its matrix path",
    )


def _run_counts_kernel(module, serial, parallel, args, T, threads, failure):
    """Run ``module.serial(*args)`` or ``module.parallel(*args, n_blocks)``, a
    numba row kernel over ``T`` rows; its return value, or ``None`` if numba
    cannot run it (missing, broken, forked while compiling, or a compile or cache
    failure, warned once with ``failure``). ``threads`` as in
    :func:`_fused_counts`. The parallel build runs under ``_numba._LOCK`` and
    ``_knn_counts._PARALLEL_LOCK`` (one launch per process), and not in a child
    forked after a parallel launch."""
    if _numba._numba_unusable:
        return None
    try:
        import importlib

        import numba

        from . import _knn_counts as _ck

        mod = importlib.import_module(f"{__package__}.{module}")
    except Exception:  # noqa: BLE001 - numba missing or broken
        return None
    if threads != 1 and _numba.parallel_enabled():
        cap = int(numba.config.NUMBA_NUM_THREADS)
        threads = min(_numba.thread_budget() if threads is None else threads, cap)
    else:
        threads = 1
    try:
        if threads <= 1 or _ck._FORKED_AFTER_PARALLEL:
            return getattr(mod, serial)(*args)
        n_blocks = min(T, 8 * threads)
        with _numba._LOCK, _ck._PARALLEL_LOCK:
            _ck._PARALLEL_STARTED = True
            _numba._ran_parallel = True
            previous = numba.get_num_threads()
            numba.set_num_threads(threads)
            try:
                return getattr(mod, parallel)(*args, n_blocks)
            finally:
                numba.set_num_threads(previous)
    except Exception as exc:  # noqa: BLE001 - compile or cache failure
        _numba._warn_once(
            f"fused:{module}", failure.format(f"{type(exc).__name__}: {exc}")
        )
        return None


class CMIknn(CIT_Base):
    """GPU-accelerated Conditional Mutual Information test via k-NN estimator.

    Uses torch.cdist with Chebyshev (L-infinity) distance on GPU to replace
    scipy.spatial.cKDTree. Implements the Frenzel-Pompe (2007) estimator with
    neighborhood-preserving shuffle significance test (Runge 2018).

    Parameters
    ----------
    data : np.ndarray, shape (T, n_features)
        Input data array.
    device : str or None
        Torch device ('cuda', 'cpu' or 'auto'). None (default): CUDA, when
        available, from T = 750 (see causalts.ci_tests._device).
        MPS is not supported (no float64 or cdist p=inf on Apple Silicon).
    k : int or float, optional (default: 0.2)
        Number of nearest neighbors. If < 1, fraction of T.
    knn : int or float, optional
        Alias of ``k`` (the name tigramite's ``CMIknn`` uses); giving both with different
        values raises ``ValueError``.
    workers : int or None, optional (default: -1)
        Threads for the numba neighbour counts on CPU: -1 uses the
        numba thread budget (``NUMBA_NUM_THREADS``, ``OMP_NUM_THREADS``,
        threadpoolctl and torch limits; ``CAUSALTS_NUMBA_PARALLEL=0`` makes it
        serial), 1 or None is serial, n > 1 is up to n threads (at most
        ``NUMBA_NUM_THREADS``). The p-value does not depend on it. Use 1 in
        process-parallel runs to avoid oversubscription. Ignored on CUDA,
        which runs no numba kernels.
    shuffle_neighbors : int, optional (default: 5)
        Neighbors in Z-space for shuffle surrogates.
    sig_samples : int, optional (default: 500)
        Number of shuffle surrogates for significance test.
    transform : str, optional (default: 'ranks')
        Data transform: 'ranks', 'standardize', 'uniform', or None.
    early_stop : bool, optional (default: True)
        Stop shuffle test early when significance is clear.
    target_quantile : float, optional (default: 0.05)
        Target significance level for early stopping.
    chunk_size : int, optional (default: 4096)
        Max samples before chunking distance computation.
    backend : str, optional
        ``"auto"`` (NumPy on the CPU, torch on other devices), ``"torch"`` or
        ``"numpy"``.
        All random draws come from NumPy on both backends, and both run the
        same shuffle test (the same Z-neighbours, ties broken by index, and
        each surrogate jittered and transformed afresh), so on CPU they give
        the same p-values with the same seed. On CUDA the
        statistic is computed in float32 for 'ranks' and 'uniform', which can
        move a p-value by a surrogate or so.
    """

    #: device=None moves to CUDA, when available, from this many rows (CDNOTS
    #: benchmarks on an L4 GPU; see causalts.ci_tests._device).
    _cuda_min_T = 750

    def __init__(
        self,
        data,
        device=None,
        k=None,
        shuffle_neighbors=5,
        sig_samples=500,
        transform="ranks",
        early_stop=True,
        target_quantile=0.05,
        chunk_size=4096,
        sig_blocklength=3,
        backend="auto",
        knn=None,
        workers=-1,
        **kwargs,
    ):
        device = resolve_device(self, device, locals())
        k = _resolve_k(k, knn)
        workers = _check_workers(workers)
        # The cache's method name predates the class rename; kept so caches stay valid.
        super().__init__(data=data, method="cmiknn_gpu", **kwargs)

        self._be = resolve_backend(self, backend, device)
        self.backend_name = self._be.name
        if self._be.name == "numpy":
            self.device = "cpu"
        else:
            # resolve_device has replaced None
            self.device = self._be.torch.device(device)

        self.k = k
        self.workers = workers
        self.shuffle_neighbors = shuffle_neighbors
        self.sig_samples = sig_samples
        self.transform = transform
        self.early_stop = early_stop
        self.target_quantile = target_quantile
        self.chunk_size = chunk_size
        self.sig_blocklength = sig_blocklength

    def get_data(self):
        return self._data

    def set_data(self, d):
        self._data = d
        self._has_nan = bool(np.isnan(d).any()) if d is not None else False

    data = property(get_data, set_data)

    def __call__(self, X, Y, condition_set=None):
        self.n_tests += 1
        self._check_clean_rows(condition_set)
        if condition_set is None:
            condition_set = []

        cache_key = self._get_array_hash(X, Y, condition_set)
        param_hash = (
            f"cmiknn_gpu-k{self.k}-sn{self.shuffle_neighbors}-ss{self.sig_samples}"
            f"-{self.transform}-es{self.early_stop}-q{self.target_quantile}"
            f"-bl{self.sig_blocklength}-seed{self._base_seed}-ms{self._min_samples}"
            # c1: a constant X or Y gives p = 1; c2: strict radius in float32
            # (CUDA) and for T > chunk_size; c3: shuffle neighbours tie-broken
            # by index on torch; c4: shuffle tests as in CMIknn (shared index
            # tie-broken neighbours, surrogates re-ranked, block tail at a random
            # boundary, CMIknn's early stop, float64 digamma). Older entries
            # differ.
            f"{self._oi_tag}-c4{self._be.cache_tag}{cache_device_tag(self)}"
        )
        cached = self.pvalue_cache.get((cache_key, param_hash))
        if cached is not None:
            return cached[0], cached[1]

        maybe_probe(self, X, Y, condition_set)  # usually a no-op (see _device)
        # order_independent=True: one cache key, one answer. Run in the key's
        # canonical order, with jitter, neighbour shuffles and block orders drawn
        # for this test from seed + test (the helpers, and subclasses' overrides,
        # read random_state). By default they draw from the instance generator,
        # as in earlier releases.
        if self._order_independent:
            X, Y, condition_set = self._canonical_query(X, Y, condition_set)
            self.random_state = np.random.default_rng(self._test_seed(cache_key))

        data = self.data
        if self._has_nan:
            mask = self._pairwise_complete(X, Y, condition_set)
            self._check_rows(int(mask.sum()), condition_set)
            if mask.sum() < self._min_samples:
                self.pvalue_cache[(cache_key, param_hash)] = [1.0, 0.0]
                return 1.0, 0.0
            data = self._data[mask]

        x = data[:, X]
        y = data[:, Y]
        z = data[:, condition_set] if len(condition_set) > 0 else None

        if x.ndim == 1:
            x = x.reshape(-1, 1)
        if y.ndim == 1:
            y = y.reshape(-1, 1)
        if z is not None and z.ndim == 1:
            z = z.reshape(-1, 1)
        if is_constant(x) or is_constant(y):
            self.pvalue_cache[(cache_key, param_hash)] = [1.0, 0.0]
            return 1.0, 0.0

        if z is not None:
            array = np.hstack([x, y, z]).T  # (dim, T)
            xyz = np.array(
                [0] * x.shape[1] + [1] * y.shape[1] + [2] * z.shape[1],
                dtype=np.int32,
            )
        else:
            array = np.hstack([x, y]).T  # (dim, T)
            xyz = np.array([0] * x.shape[1] + [1] * y.shape[1], dtype=np.int32)

        self.n_actual_tests += 1
        with _numba.threads(self._numba_threads()):
            val = self._cmi_estimate(array, xyz)
            if self.__dict__.get("_statistic_only"):
                # statistic(): no null, no cache entry
                return float("nan"), val
            pval = self._shuffle_significance(array, xyz, val)

        self.pvalue_cache[(cache_key, param_hash)] = [pval, val]
        self.save_incremental_cache(cache_key, param_hash, pval, val)

        return pval, val

    #: Count neighbours with the fused numba kernel on CPU (NumPy or torch)
    #: (identical counts; the matrix path stays for CUDA and as a fallback).
    _use_fused_counts = True

    #: statistic() computes the CMI estimate without the shuffle null.
    _supports_statistic_only = True

    def _numba_threads(self):
        """``workers`` as a thread count for ``_numba.threads`` (None: budget)."""
        w = getattr(self, "workers", -1)
        return 1 if w in (None, 1) else (None if w == -1 else w)

    def _fp_counts(self, data, x_idx, y_idx, z_idx, knn):
        """Neighbour counts ``(k_xz, k_yz, k_z)`` within each row's strict k-NN
        radius (``k_z`` is T for an empty Z)."""
        be, xp = self._be, self._be.xp
        T = data.shape[0]
        # torch on CPU shares the kernel (zero-copy view; counts are exact, so
        # p-values match the matrix path); CUDA keeps the matrix path.
        on_cpu = be.name == "numpy" or be.device_type(data) == "cpu"
        if (
            self._use_fused_counts
            and on_cpu
            and str(data.dtype).endswith("float64")
            and 1 <= knn < T
        ):
            arr = data if be.name == "numpy" else be.to_numpy(data)
            if np.isfinite(arr).all():
                counts = _fused_counts(
                    arr, x_idx, y_idx, z_idx, knn, self._numba_threads()
                )
                if counts is not None:
                    if be.name == "numpy":
                        return counts
                    return tuple(be.asarray(c, device=self.device) for c in counts)
        xz_idx = np.concatenate([x_idx, z_idx])
        yz_idx = np.concatenate([y_idx, z_idx])
        eps = self._strict_knn_radius(data, knn)
        k_xz = self._count_neighbors_in_radius(data[:, xz_idx], eps)
        k_yz = self._count_neighbors_in_radius(data[:, yz_idx], eps)
        if len(z_idx) > 0:
            k_z = self._count_neighbors_in_radius(data[:, z_idx], eps)
        else:
            k_z = xp.full((T,), float(T), dtype=be.default_float(), device=self.device)
        return k_xz, k_yz, k_z

    def _resolve_knn(self, T):
        if self.k < 1:
            return max(1, int(self.k * T))
        return max(1, int(self.k))

    def _apply_transform(self, array):
        """Transform array in-place. array shape: (dim, T)."""
        dim, T = array.shape
        array = array.astype(np.float64)
        array += (
            1e-6
            * array.std(axis=1).reshape(dim, 1)
            * self.random_state.random(array.shape)
        )

        if self.transform == "standardize":
            mean = array.mean(axis=1, keepdims=True)
            std = array.std(axis=1, keepdims=True)
            std[std == 0] = 1.0
            array = (array - mean) / std
        elif self.transform == "uniform":
            for i in range(dim):
                row = array[i]
                sorted_row = np.sort(row)
                uniform = np.linspace(1.0 / T, 1.0, T)
                array[i] = np.interp(row, sorted_row, uniform)
        elif self.transform == "ranks":
            array = array.argsort(axis=1).argsort(axis=1).astype(np.float64)

        return array

    def _chebyshev_knn(self, data_t, k):
        """Find k-th nearest neighbor Chebyshev distance per point.

        Parameters
        ----------
        data_t : array, shape (T, D)
        k : int

        Returns
        -------
        eps : array, shape (T,)
        """
        be = self._be
        T = data_t.shape[0]
        if _cheb.usable(be, data_t):
            fast = _cheb.cheb_kth(data_t, k)  # in the data's dtype
            if fast is not None:
                return fast
        if T <= self.chunk_size:
            dists = be.cdist(data_t, data_t, p=_INF)
            be.fill_diagonal_(dists, _INF)
            eps = be.kthvalue(dists, k, axis=1)
        else:
            # in the data's dtype: float32 radii (the default dtype) on float64
            # data lost the strict-radius shrink above chunk_size
            eps = be.xp.empty((T,), dtype=data_t.dtype, device=be.device_of(data_t))
            for i in range(0, T, self.chunk_size):
                end = min(i + self.chunk_size, T)
                chunk = data_t[i:end]
                d = be.cdist(chunk, data_t, p=_INF)
                be.fill_diagonal_(d[:, i:end], _INF)
                eps[i:end] = be.kthvalue(d, k, axis=1)
        return eps

    @staticmethod
    def _strict_radius(eps, dtype, scale=1.0):
        """Shrink eps so the ``<=`` counts below are strict (``< eps``).

        Frenzel-Pompe / tigramite count neighbours strictly inside eps. In
        float64 this is ``eps * (1 - 1e-9)``. In float32 that factor rounds to
        1.0, so the count would include every point on the boundary; with the
        rank transform distances are integers and ties are common, which
        biased the CUDA statistic down. float32 shrinks by ``1e-6`` relative,
        but by at least ``4 * finfo(float32).eps * (scale + eps)`` absolute,
        where ``scale`` is each point's own largest coordinate magnitude (an
        array of shape ``(T,)``, or a scalar): float32 rounds each coordinate
        by up to half an ulp of its size, and any neighbour inside the ball has
        coordinates no larger than ``scale + eps``. So a radius small next to
        the coordinates (e.g. an integer ``k`` under 'uniform') needs the
        floor, and it is per point. One ulp, as ``nextafter`` gives, is not
        enough for the 'uniform' grid. Both stay below the gap between tied
        distances for ranks or 'uniform' while T < 1e6, the only transforms
        that use float32 (``_float_dtype``). A zero radius stays 0.
        """
        be = backend_of(eps)
        xp = be.xp
        if dtype == xp.float64:
            return eps * (1 - 1e-9)
        floor = (4 * float(xp.finfo(dtype).eps)) * (scale + eps)
        shrunk = eps - xp.maximum(eps * 1e-6, floor)
        # A radius at or below the floor (tiny-scale data, jitter-level ties)
        # would vanish or go negative, collapsing the ball to the point itself;
        # shrink it by one ulp instead, which keeps it positive and strict.
        shrunk = xp.where(shrunk > 0, shrunk, be.nextafter(eps, xp.zeros_like(eps)))
        return xp.where(eps > 0, shrunk, eps)

    def _strict_knn_radius(self, data, knn):
        """k-NN radii shrunk so the neighbour counts are strict."""
        xp = self._be.xp
        eps = self._chebyshev_knn(data, knn)
        # the float32 floor scales with each point's largest coordinate
        # (unused in float64)
        scale = 1.0 if data.dtype == xp.float64 else xp.max(xp.abs(data), axis=1)
        return self._strict_radius(eps, data.dtype, scale)

    def _count_neighbors_in_radius(self, data_t, eps):
        """Count neighbors with Chebyshev distance <= eps[i] for each point.

        Uses <= to match scipy cKDTree.query_ball_point which includes the
        point itself (self-distance = 0 <= eps always), so counts include self.

        Parameters
        ----------
        data_t : array, shape (T, D)
        eps : array, shape (T,)

        Returns
        -------
        counts : array, shape (T,), dtype float32
        """
        be, xp = self._be, self._be.xp
        T = data_t.shape[0]
        if _cheb.usable(be, data_t):
            dtype = xp.float32 if T <= self.chunk_size else be.default_float()
            fast = _cheb.cheb_count(data_t, eps, dtype)
            if fast is not None:
                return fast
        if T <= self.chunk_size:
            dists = be.cdist(data_t, data_t, p=_INF)
            counts = xp.astype(xp.sum(dists <= eps[:, None], axis=1), xp.float32)
        else:
            counts = xp.zeros(
                (T,), dtype=be.default_float(), device=be.device_of(data_t)
            )
            for i in range(0, T, self.chunk_size):
                end = min(i + self.chunk_size, T)
                chunk = data_t[i:end]
                d = be.cdist(chunk, data_t, p=_INF)
                counts[i:end] = xp.astype(
                    xp.sum(d <= eps[i:end][:, None], axis=1), xp.float32
                )
        return counts

    def _float_dtype(self):
        """float32 on CUDA for the grid transforms, float64 otherwise.

        CUDA float64 throughput is ~1/32, so CUDA uses float32 where it is
        exact enough: under 'ranks' (the default) and 'uniform' the distances
        sit on a grid whose spacing is far above float32 rounding, so the
        strict radius separates ties from interior points (T < 1e6). With
        ``transform=None`` or 'standardize', clusters, near-ties and offsets
        finer than float32 resolution make any shrink either count boundary
        ties or drop interior neighbours, so those run in float64."""
        xp = self._be.xp
        grid = self.transform in ("ranks", "uniform")
        cuda = str(self.device).startswith("cuda")
        return xp.float32 if cuda and grid else xp.float64

    def _digamma_cmi(self, knn, k_z, k_xz, k_yz, knn_t=None):
        """Frenzel-Pompe CMI from the neighbour counts.

        In float64 on every device, in CMIknn's order of operations. The
        counts are exact integers in any dtype, but in float32 two different
        sets of counts can round to the same mean: a surrogate 5e-7 below the
        observed statistic then counted as ``>=`` it and moved a p-value by
        one surrogate against CMIknn. Only T values, so float64
        costs nothing even on CUDA.
        """
        be, xp = self._be, self._be.xp
        f64 = xp.float64
        if knn_t is None:
            knn_t = xp.asarray(float(knn), dtype=f64, device=self.device)
        k_z, k_xz, k_yz, knn_t = (xp.astype(a, f64) for a in (k_z, k_xz, k_yz, knn_t))
        val = be.digamma(knn_t) - xp.mean(
            be.digamma(k_xz) + be.digamma(k_yz) - be.digamma(k_z)
        )
        return be.item(val)

    def _cmi_estimate(self, array, xyz):
        """Compute CMI using Frenzel-Pompe k-NN estimator on GPU.

        Parameters
        ----------
        array : np.ndarray, shape (dim, T)
        xyz : np.ndarray, shape (dim,)

        Returns
        -------
        val : float
        """
        _, T = array.shape
        knn = self._resolve_knn(T)

        array = self._apply_transform(array.copy())
        data = self._be.asarray(array.T, dtype=self._float_dtype(), device=self.device)

        x_idx = np.where(xyz == 0)[0]
        y_idx = np.where(xyz == 1)[0]
        z_idx = np.where(xyz == 2)[0]

        k_xz, k_yz, k_z = self._fp_counts(data, x_idx, y_idx, z_idx, knn)
        return self._digamma_cmi(knn, k_z, k_xz, k_yz)

    def _shuffle_significance(self, array, xyz, value):
        """Neighborhood-preserving shuffle test with early stopping.

        Parameters
        ----------
        array : np.ndarray, shape (dim, T)
        xyz : np.ndarray, shape (dim,)
        value : float

        Returns
        -------
        pval : float
        """
        _, T = array.shape
        x_indices = np.where(xyz == 0)[0]
        z_indices = np.where(xyz == 2)[0]

        if len(z_indices) > 0 and self.shuffle_neighbors < T:
            return self._nn_shuffle(array, xyz, value, x_indices, z_indices)
        else:
            return self._random_shuffle(array, xyz, value, x_indices)

    def _cmi_from_gpu_tensor(self, data_gpu, xyz, knn, knn_t=None):
        """Compute CMI directly from a GPU tensor (no CPU round-trip)."""
        x_idx = np.where(xyz == 0)[0]
        y_idx = np.where(xyz == 1)[0]
        z_idx = np.where(xyz == 2)[0]
        k_xz, k_yz, k_z = self._fp_counts(data_gpu, x_idx, y_idx, z_idx, knn)
        return self._digamma_cmi(knn, k_z, k_xz, k_yz, knn_t)

    def _z_neighbours(self, z_data, k, strata=None):
        """``(distances, indices)`` of each row's ``k`` nearest rows of ``z_data``.

        Max-norm distances in float64 on every device (float32 rounding would
        create ties that pick other neighbours than on CPU), ties broken by
        index, as on both backends. Searched in row tiles so no T x T matrix
        exists. With ``strata`` (one label per row), rows of other strata are
        infinitely far away.
        """
        be, xp = self._be, self._be.xp
        T = z_data.shape[0]
        rows = max(1, _CDIST_TILE_ELEMS // max(1, T))
        same = None if strata is None else be.asarray(strata, device=self.device)
        vals, idx = [], []
        for r0 in range(0, T, rows):
            d = be.cdist(z_data[r0 : r0 + rows], z_data, p=_INF)
            if same is not None:
                d[same[r0 : r0 + rows, None] != same[None, :]] = _INF
            v, i = be.topk_smallest(d, k, axis=1)
            vals.append(v)
            idx.append(i)
        return xp.concat(vals), xp.concat(idx)

    def _shuffle_neighbours(self, z_array):
        """Each row's ``shuffle_neighbors`` nearest rows of ``z_array`` (T, dim_z).

        Max-norm, ties broken by index (so a row is in its own list unless more
        than ``shuffle_neighbors`` rows share its value); on the CPU for every
        backend, with :func:`~causalts.ci_tests._shuffle_neighbors.shuffle_neighbors`,
        so all backends shuffle among the same neighbours and draw the same null.
        """
        return _nbrs.shuffle_neighbors(z_array, self.shuffle_neighbors)

    def _nn_shuffle(self, array, xyz, value, x_indices, z_indices):
        """Neighborhood-preserving shuffle (Runge 2018), as in CMIknn.

        Each surrogate permutes the raw X rows and is then jittered and
        transformed like the data (``_apply_transform``), so X values the
        restricted permutation repeats get distinct ranks, as in ``CMIknn``.
        Permuting already-ranked data instead leaves them tied and shifts the
        null.
        """
        be, xp = self._be, self._be.xp
        _, T = array.shape
        knn = self._resolve_knn(T)
        dtype = self._float_dtype()

        # Z-space neighbours, once
        z_array = array[z_indices, :].copy()
        if self.transform == "standardize":
            mean = z_array.mean(axis=1, keepdims=True)
            std = z_array.std(axis=1, keepdims=True)
            std[std == 0] = 1.0
            z_array = (z_array - mean) / std
        elif self.transform == "uniform":
            for i in range(len(z_indices)):
                row = z_array[i]
                sorted_row = np.sort(row)
                uniform = np.linspace(1.0 / T, 1.0, T)
                z_array[i] = np.interp(row, sorted_row, uniform)
        elif self.transform == "ranks":
            z_array = z_array.argsort(axis=1).argsort(axis=1).astype(np.float64)

        neighbors = self._shuffle_neighbours(z_array.T)

        null_dist = np.zeros(self.sig_samples)
        running_pvals = np.zeros(self.sig_samples)
        knn_t = xp.asarray(float(knn), dtype=be.default_float(), device=self.device)

        sam = 0
        for sam in range(self.sig_samples):
            order = self.random_state.permutation(T).astype(np.int32)
            for i in range(T):
                self.random_state.shuffle(neighbors[i])
            perm = self._restricted_permutation(T, neighbors, order)
            array_shuf = array.copy()
            for i in x_indices:
                array_shuf[i] = array[i, perm]
            data_shuf = be.asarray(
                self._apply_transform(array_shuf).T, dtype=dtype, device=self.device
            )
            null_dist[sam] = self._cmi_from_gpu_tensor(data_shuf, xyz, knn, knn_t)

            if self._stop_early(null_dist, running_pvals, sam, value):
                break

        null_dist = null_dist[: sam + 1]
        pval = (null_dist >= value).mean()
        return float(pval)

    def _stop_early(self, null_dist, running_pvals, sam, value, strict=False):
        """CMIknn's early-stopping rule after surrogate ``sam`` (fills
        ``running_pvals[sam]``), so both stop at the same surrogate.

        Every 20 surrogates from 40 on, once the running p-value is above
        ``target_quantile + 0.1`` or has not moved: stop when the statistic is
        more than 5 null standard deviations from the null's
        ``target_quantile`` quantile, or the running p-values' median is at
        least (``strict``: more than) 3 of their standard deviations above
        ``target_quantile``. A constant null gives an infinite (or NaN) z, as
        in CMIknn.
        """
        if not self.early_stop:
            return False
        running_pvals[sam] = (null_dist[: sam + 1] >= value).mean()
        if not (
            sam > 20
            and sam % 20 == 0
            and (
                running_pvals[sam] > (self.target_quantile + 0.1)
                or np.std(running_pvals[:sam]) == 0
            )
        ):
            return False
        std_ = np.std(null_dist[:sam])
        q_ = np.quantile(null_dist[:sam], self.target_quantile)
        with np.errstate(divide="ignore", invalid="ignore"):
            z_ = np.abs(value - q_) / std_
        if z_ > 5:
            return True
        std_pvals = np.std(running_pvals[:sam])
        z_pval = (np.median(running_pvals[:sam]) - self.target_quantile) / max(
            std_pvals, 0.0001
        )
        return bool(z_pval > 3 if strict else z_pval >= 3)

    def _block_permutation(self, T):
        """Block-shuffle permutation of length T using sig_blocklength.

        Shuffles contiguous blocks rather than individual time steps, preserving
        short-range temporal autocorrelation in the null distribution. Matches
        the tigramite sig_blocklength=3 block-shuffle used by tigramite's CMIknn
        (``CondIndTest._get_shuffle_dist``), random draws included: the last
        ``T % bl`` rows go in at a random block boundary, not at the end, so
        both give the same p-value per seed.
        """
        bl = max(1, self.sig_blocklength)
        n_blocks = T // bl
        if n_blocks == 0:
            return np.arange(T, dtype=np.int32)
        block_order = self.random_state.permutation(n_blocks)
        perm = np.concatenate([np.arange(b * bl, (b + 1) * bl) for b in block_order])
        if T > n_blocks * bl:
            at = int(self.random_state.choice(np.arange(0, T - bl + 1, bl)))
            perm = np.insert(perm, at, np.arange(n_blocks * bl, T))
        return perm.astype(np.int32)

    def _random_shuffle(self, array, xyz, value, x_indices):
        """Block shuffle when Z is empty, preserving temporal autocorrelation.

        Matches tigramite CMIknn: shuffles raw X in block-permuted order then
        re-applies the rank transform per iteration. This gives the correct null
        distribution for autocorrelated time series, unlike shuffling pre-computed
        ranks which under-estimates null variance.
        """
        _, T = array.shape
        knn = self._resolve_knn(T)

        null_dist = np.zeros(self.sig_samples)
        running_pvals = np.zeros(self.sig_samples)

        sam = 0
        for sam in range(self.sig_samples):
            perm = self._block_permutation(T)
            # Shuffle raw X values, then re-rank the full array (matches tigramite)
            array_shuf = array.copy()
            for i in x_indices:
                array_shuf[i] = array[i, perm]
            array_t = self._apply_transform(array_shuf)
            data_gpu = self._be.asarray(
                array_t.T, dtype=self._float_dtype(), device=self.device
            )
            null_dist[sam] = self._cmi_from_gpu_tensor(data_gpu, xyz, knn)

            # CondIndTest._get_shuffle_dist stops on z_pval > 3, not >= 3
            if self._stop_early(null_dist, running_pvals, sam, value, strict=True):
                break

        null_dist = null_dist[: sam + 1]
        pval = (null_dist >= value).mean()
        return float(pval)

    @staticmethod
    def _restricted_permutation(T, neighbors, order):
        """Create permutation avoiding duplicate indices."""
        perm = np.zeros(T, dtype=np.int32)
        used = set()
        sn = neighbors.shape[1]
        for sample_index in order:
            m = 0
            use = neighbors[sample_index, m]
            while use in used and m < sn - 1:
                m += 1
                use = neighbors[sample_index, m]
            perm[sample_index] = use
            used.add(int(use))
        return perm


def __getattr__(name):
    from ._renamed import missing

    # Removed copies of tigramite code; the error names the replacement.
    raise missing(__name__, name, ("CMIKNN", "CondIndTest"))
