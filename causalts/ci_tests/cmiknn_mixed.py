# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""CMIknnMixed: GPU-accelerated CMI k-NN for mixed discrete-continuous data.

Implements the MSinf distance strategy (Popescu, Gerhardus, Runge 2023,
arXiv:2310.11132): pairs where any discrete dimension disagrees get infinite
distance, excluding them from all k-NN balls. Within the set of observations
sharing the same discrete values, standard Chebyshev (L-inf) distance over
continuous dimensions is used. This is exact stratification at the k-NN level.
"""

import numpy as np

from . import _chebyshev as _cheb
from ._backend import backend_of
from ._device import resolve_device
from .cmiknn import CMIknn

_INF = float("inf")


def _msinf_dists(data_t, disc_local):
    """Chebyshev distances over the continuous columns; infinite across strata."""
    be = backend_of(data_t)
    xp = be.xp
    T, D = data_t.shape
    if _cheb.usable(be, data_t):
        fast = _cheb.cheb_matrix(data_t, disc_local)
        if fast is not None:
            return fast
    cont_local = [i for i in range(D) if i not in set(disc_local)]
    dists = (
        be.cdist(data_t[:, cont_local], data_t[:, cont_local], p=_INF)
        if cont_local
        else xp.zeros((T, T), dtype=data_t.dtype, device=be.device_of(data_t))
    )
    for col in disc_local:
        vals = data_t[:, col]
        dists[vals[None, :] != vals[:, None]] = _INF
    return dists


def _msinf_knn(data_t, k, disc_local):
    """Per-point k-th nearest Chebyshev neighbor with MSinf masking.

    Neighbors can only come from the point's own discrete stratum of size
    ``n_i``. A fractional ``k`` (< 1) is a fraction of that stratum,
    ``k_i = max(1, int(k * n_i))``, as it is a fraction of T without discrete
    columns; an integer ``k`` is used as is. Either way ``k_i`` is capped at the
    ``n_i - 1`` other members, and the estimator uses ``digamma(k_i)`` for that
    point. Points alone in their stratum get ``k_i = 0`` and are left out. Where
    the ``k_i``-th distance is 0 (ties), ``k_i`` becomes the number of tied
    points, as in the mixed estimator of Gao et al. (2017).

    Parameters
    ----------
    data_t : torch.Tensor (T, D)
    k : int or float
    disc_local : list[int]  — local column indices that are discrete

    Returns
    -------
    eps : torch.Tensor (T,)
        Distance to the ``k_i``-th neighbor (0 where ``k_i == 0``).
    k_i : torch.Tensor (T,)
        Neighbors used per point.
    """
    be = backend_of(data_t)
    xp = be.xp
    T = data_t.shape[0]
    if _cheb.usable(be, data_t):
        # Row by row, the same values without the T x T matrix.
        fast = _cheb.msinf_knn(data_t, k, disc_local)
        if fast is not None:
            return fast
    dists = _msinf_dists(data_t, disc_local)

    be.fill_diagonal_(dists, _INF)
    others = xp.sum(xp.isfinite(dists), axis=1)
    if k < 1:
        k_frac = xp.astype(xp.floor(k * xp.astype(others + 1, xp.float64)), xp.int64)
        k_i = xp.minimum(xp.clip(k_frac, min=1), others)
    else:
        k_i = xp.clip(others, max=int(k))
    k_max = max(int(xp.max(k_i)), 1)
    nearest = be.topk_smallest_values(dists, k_max, axis=1)  # ascending
    rows = be.asarray(np.arange(T), device=be.device_of(dists))
    eps = nearest[rows, xp.clip(k_i - 1, min=0)]
    eps = xp.where(k_i > 0, eps, xp.zeros_like(eps))
    # Zero radius (ties, e.g. all columns discrete): the ball counts every tied
    # point, so k_i is the number of ties (Gao et al. 2017).
    zero = (k_i > 0) & (eps == 0)
    k_i = xp.where(zero, xp.sum(dists == 0, axis=1), k_i)
    return eps, k_i


def _cont_scale(data_t, disc_local):
    """Each point's largest continuous coordinate magnitude, shape (T,): what
    float32 rounding of its radius scales with (discrete columns only ever give
    distance 0 or inf). Per point, so one outlier does not shrink every radius."""
    be = backend_of(data_t)
    xp = be.xp
    if data_t.dtype == xp.float64:
        return 1.0  # unused: float64 shrinks by a relative factor only
    disc = set(disc_local)
    cont = [i for i in range(data_t.shape[1]) if i not in disc]
    return xp.max(xp.abs(data_t[:, cont]), axis=1) if cont else 1.0


def _msinf_cmi(
    data, eps_k, xz_local, yz_local, z_local, disc_xz, disc_yz, disc_z, scale=1.0
):
    """Frenzel-Pompe CMI from per-point radii and neighbor counts."""
    eps, k_i = eps_k
    # Strictly inside the k-th neighbor (Frenzel-Pompe), with the same shrink as
    # CMIknn. A zero radius stays 0 and counts the ties, matching k_i from
    # _msinf_knn. One ulp (nextafter, used before) is not enough under
    # 'uniform': rounding of the i/T coordinates moves tied distances by more.
    be = backend_of(data)
    xp = be.xp
    eps = CMIknn._strict_radius(eps, eps.dtype, scale)
    T = data.shape[0]
    k_xz = _msinf_count(data[:, xz_local], eps, disc_xz)
    k_yz = _msinf_count(data[:, yz_local], eps, disc_yz)
    k_z = (
        _msinf_count(data[:, z_local], eps, disc_z)
        if z_local
        else xp.full((T,), float(T), dtype=eps.dtype, device=be.device_of(data))
    )
    return _msinf_digamma(k_i, k_xz, k_yz, k_z, eps.dtype)


def _msinf_digamma(k_i, k_xz, k_yz, k_z, dtype):
    """Mean digamma terms over the points with ``k_i > 0`` (0.0 if none)."""
    be = backend_of(k_xz)
    xp = be.xp
    ok = k_i > 0
    if not bool(xp.any(ok)):
        return 0.0
    terms = (
        be.digamma(xp.astype(k_i[ok], dtype))
        + be.digamma(k_z[ok])
        - be.digamma(k_xz[ok])
        - be.digamma(k_yz[ok])
    )
    return be.item(xp.mean(terms))


def _strata(a, cols):
    """Per-row int64 labels, equal for two rows if and only if they are equal
    (``==``) in every column of ``cols`` (all 0 without columns). For finite
    values: one column at a time, as 1-D ``np.unique`` merges values that compare
    equal (``-0.0`` and ``0.0``), unlike a row-wise ``unique(axis=0)``, which
    compares bytes."""
    T = a.shape[0]
    label = np.zeros(T, dtype=np.int64)
    for c in cols:
        _, inv = np.unique(a[:, c], return_inverse=True)
        inv = np.asarray(inv, dtype=np.int64).ravel()
        _, label = np.unique(label * T + inv, return_inverse=True)
        label = np.asarray(label, dtype=np.int64).ravel()
    return label


def _msinf_fused(data, k, x_local, y_local, z_local, disc_local, threads=None):
    """``(k_i, k_xz, k_yz, k_z)`` of :func:`_msinf_knn` and :func:`_msinf_cmi`
    from one numba pass (see :mod:`~causalts.ci_tests._msinf_counts`), or ``None``
    to leave the query to them.

    ``data`` (T, D) is a float32 or float64 NumPy array or CPU torch tensor (used
    as a NumPy view); the result is on ``data``'s backend and device, in the
    dtypes of the per-subspace path (``k_i`` int64, counts float32, ``k_z`` T in
    ``data``'s dtype for an empty Z). ``disc_local``: the discrete columns of
    ``data``. ``threads`` as in ``cmiknn._fused_counts``. ``None`` where the
    per-subspace kernels' guards reject the input (non-finite values, a ``k``
    they cannot take exactly), numba cannot run, or the kernel's strict radii
    differ from ``CMIknn._strict_radius`` (never seen; it keeps the counts exact).
    """
    from .cmiknn import _run_counts_kernel

    be = backend_of(data)
    if be.name != "numpy" and be.device_type(data) != "cpu":
        return None
    arr = data if be.name == "numpy" else be.to_numpy(data)
    if arr.dtype not in (np.float32, np.float64) or arr.ndim != 2:
        return None
    T, D = arr.shape
    kargs = _cheb._knn_k(k, T)
    if kargs is None or T == 0 or not np.isfinite(arr).all():
        return None
    f32 = arr.dtype == np.float32
    a = np.ascontiguousarray(arr)
    disc = set(int(c) for c in disc_local)
    cont = []
    strata = np.empty((3, T), dtype=np.int64)
    for g, cols in enumerate((x_local, y_local, z_local)):
        cols = [int(c) for c in cols]
        cont.append(np.asarray([c for c in cols if c not in disc], dtype=np.int64))
        strata[g] = _strata(a, [c for c in cols if c in disc])
    scale = _cont_scale(a, disc_local)
    scale = np.broadcast_to(np.asarray(scale, dtype=a.dtype), (T,))
    scale = np.ascontiguousarray(scale, dtype=np.float64)
    eps = np.empty(T)
    eps_s = np.empty(T)
    k_i = np.empty(T, dtype=np.int64)
    k_xz, k_yz, k_z = (np.empty(T, dtype=np.int64) for _ in range(3))
    ok = _run_counts_kernel(
        "_msinf_counts",
        "_msinf_serial",
        "_msinf_parallel",
        (
            np.ascontiguousarray(a.T),
            tuple(cont),
            strata,
            *kargs,
            f32,
            scale,
            eps,
            eps_s,
            k_i,
            k_xz,
            k_yz,
            k_z,
        ),
        T,
        threads,
        "the CMIknnMixed MSinf kernel failed ({}); CMIknnMixed uses its "
        "per-subspace path",
    )
    if ok is None:
        return None
    eps = eps.astype(a.dtype)
    want = CMIknn._strict_radius(eps, a.dtype, _cont_scale(a, disc_local))
    if not np.array_equal(eps_s.astype(a.dtype), want):
        from . import _numba

        _numba._warn_once(
            "msinf-radius",
            "the CMIknnMixed MSinf kernel's strict radii differ from "
            "CMIknn._strict_radius; CMIknnMixed uses its per-subspace path",
        )
        return None
    counts = [c.astype(np.float32) for c in (k_xz, k_yz)]
    if z_local:
        counts.append(k_z.astype(np.float32))
    else:
        counts.append(np.full((T,), float(T), dtype=a.dtype))
    out = (k_i, *counts)
    if be.name == "numpy":
        return out
    return tuple(be.asarray(o, device=be.device_of(data)) for o in out)


def _msinf_count(data_t, eps, disc_local):
    """Count neighbors within radius eps with MSinf masking.

    Parameters
    ----------
    data_t : torch.Tensor (T, D)
    eps : torch.Tensor (T,)
    disc_local : list[int]
    """
    be = backend_of(data_t)
    xp = be.xp
    if _cheb.usable(be, data_t):
        fast = _cheb.cheb_count(data_t, eps, xp.float32, disc_local)
        if fast is not None:
            return fast
    dists = _msinf_dists(data_t, disc_local)
    return xp.astype(xp.sum(dists <= eps[:, None], axis=1), xp.float32)


def _subspace_disc(global_sequence, disc_global_set):
    """Local positions in global_sequence that are discrete.

    Parameters
    ----------
    global_sequence : list[int]
        Ordered global column indices forming a subspace (e.g. xz_global).
    disc_global_set : set[int]
        Set of global column indices that are discrete.

    Returns list[int] of local (0-based) positions within global_sequence.
    """
    return [i for i, g in enumerate(global_sequence) if g in disc_global_set]


class CMIknnMixed(CMIknn):
    """GPU CMI k-NN with MSinf distance for mixed discrete-continuous data.

    Inherits all parameters and behaviour from CMIknn. Overrides
    `_cmi_estimate` and `_cmi_from_gpu_tensor` to apply the MSinf rule using
    the global→local mapping established in `__call__`.

    Parameters
    ----------
    data : np.ndarray, shape (T, d)
        Lag-embedded data matrix.
    discrete_cols : list[int]
        Column indices (into data) that are discrete. Use
        `stratified_cit.compute_discrete_indices()` to convert from
        original DataFrame column names.
    device : str or None
        'cuda', 'cpu' or 'auto'. MPS not supported. None (default): CUDA,
        when available, from T = 750 (see causalts.ci_tests._device).
    (all other CMIknn parameters apply)
    """

    #: device=None moves to CUDA, when available, from this many rows (CDNOTS
    #: benchmarks on an L4 GPU; see causalts.ci_tests._device).
    _cuda_min_T = 750

    def __init__(self, data, discrete_cols, device=None, **kwargs):
        device = resolve_device(self, device, locals())
        super().__init__(data=data, device=device, **kwargs)
        self.discrete_cols = discrete_cols
        # Stores the global column sequence [X_cols, Y_cols, Z_cols] for the
        # current __call__ invocation; used by _cmi_estimate to remap subspaces
        self._current_global_cols = []
        self._query_disc = True

    @property
    def discrete_cols(self):
        return sorted(self._disc_global)

    @discrete_cols.setter
    def discrete_cols(self, cols):
        self._disc_global = set(int(c) for c in cols)

    def _get_array_hash(self, X, Y, Z):
        """Cache key: the columns plus which of them are discrete.

        The estimate depends on the discrete flags of the tested columns, so a
        result computed under another configuration (``discrete_cols`` or
        ``_disc_global`` changed on a live object) must not be reused. With no
        discrete column in the test the key is ``CMIknn``'s: the estimate then
        is ``CMIknn``'s too.
        """
        key = super()._get_array_hash(X, Y, Z)
        cols = [X] if isinstance(X, (int, np.integer)) else list(X)
        cols += [Y] if isinstance(Y, (int, np.integer)) else list(Y)
        cols += [] if Z is None else list(Z)
        disc = sorted({int(c) for c in cols if int(c) in self._disc_global})
        return f"{key}|disc{disc}" if disc else key

    def __call__(self, X, Y, condition_set=None):
        """Override to record the global column ordering before CMI estimation."""
        self._check_clean_rows(condition_set)
        if condition_set is None:
            condition_set = []
        # With order_independent=True, canonical order first, so the columns
        # recorded here match the order CMIknn.__call__ computes in (it
        # canonicalises the same way); a no-op otherwise.
        X, Y, condition_set = self._canonical_query(X, Y, condition_set)
        x_cols = [X] if isinstance(X, (int, np.integer)) else list(X)
        y_cols = [Y] if isinstance(Y, (int, np.integer)) else list(Y)
        z_cols = list(condition_set)
        self._current_global_cols = x_cols + y_cols + z_cols
        self._query_disc = any(
            c in self._disc_global for c in self._current_global_cols
        )
        return super().__call__(X, Y, condition_set)

    # ------------------------------------------------------------------
    # MSinf-aware CMI estimation
    # ------------------------------------------------------------------

    def _transform_preserve_discrete(self, array, gcols):
        """Apply transform but restore original values for discrete columns.

        After rank-transforming, all values in a discrete column become unique
        floats — breaking MSinf equality checks. We restore the original integer
        values for discrete columns so that equality comparisons work correctly.
        """
        array_orig = array.copy()
        array = self._apply_transform(array.copy())
        for local_i, global_i in enumerate(gcols):
            if global_i in self._disc_global:
                array[local_i] = array_orig[local_i]
        return array

    #: Estimate with the fused numba MSinf kernel on CPU (NumPy or torch), with
    #: the per-subspace path's counts; that path stays for CUDA and as fallback.
    _use_fused_msinf = True

    def _cmi_estimate(self, array, xyz):
        """Frenzel-Pompe CMI with MSinf distance for discrete columns."""
        if not self._query_disc:
            return super()._cmi_estimate(array, xyz)
        gcols = self._current_global_cols
        array = self._transform_preserve_discrete(array, gcols)

        data = self._be.asarray(array.T, dtype=self._float_dtype(), device=self.device)
        return self._msinf_value(data, xyz)

    def _cmi_from_gpu_tensor(self, data_gpu, xyz, knn, knn_t=None):
        """CMI from pre-uploaded tensor with MSinf (used by shuffle tests).

        ``knn`` and ``knn_t`` are unused: the estimator uses each point's own
        ``k_i`` (see ``_msinf_knn``).
        """
        if not self._query_disc:
            return super()._cmi_from_gpu_tensor(data_gpu, xyz, knn, knn_t)
        return self._msinf_value(data_gpu, xyz)

    def _msinf_value(self, data, xyz):
        """MSinf CMI of ``data`` (T, D) with columns in the roles ``xyz``."""
        x_local = list(np.where(xyz == 0)[0])
        y_local = list(np.where(xyz == 1)[0])
        z_local = list(np.where(xyz == 2)[0])
        xz_local = x_local + z_local
        yz_local = y_local + z_local
        full_local = list(range(len(xyz)))

        # Map local positions to global column indices using __call__'s record
        gcols = self._current_global_cols
        disc = self._disc_global

        disc_full = _subspace_disc([gcols[i] for i in full_local], disc)
        if self._use_fused_msinf:
            counts = _msinf_fused(
                data,
                self.k,
                x_local,
                y_local,
                z_local,
                disc_full,
                self._numba_threads(),
            )
            if counts is not None:
                return _msinf_digamma(*counts, data.dtype)
        disc_xz = _subspace_disc([gcols[i] for i in xz_local], disc)
        disc_yz = _subspace_disc([gcols[i] for i in yz_local], disc)
        disc_z = _subspace_disc([gcols[i] for i in z_local], disc)

        return _msinf_cmi(
            data,
            _msinf_knn(data, self.k, disc_full),
            xz_local,
            yz_local,
            z_local,
            disc_xz,
            disc_yz,
            disc_z,
            scale=_cont_scale(data, disc_full),
        )

    # ------------------------------------------------------------------
    # Shuffle overrides: preserve original discrete values after transform
    # ------------------------------------------------------------------

    def _build_gpu_tensor(self, array):
        """Transform array but keep original values for discrete columns, then upload."""
        array = self._transform_preserve_discrete(array, self._current_global_cols)
        return self._be.asarray(array.T, dtype=self._float_dtype(), device=self.device)

    def _stratum_block_permutation(self, members, bl):
        """Shuffle a stratum's rows (in time order) by blocks of length bl.

        Blocks are shortened so the stratum has at least 4 of them; with fewer,
        the permutation barely moves the rows and the p-value goes to 1.
        """
        bl = max(1, min(bl, len(members) // 4))
        blocks = [members[k : k + bl] for k in range(0, len(members), bl)]
        order = self.random_state.permutation(len(blocks))
        return np.concatenate([blocks[b] for b in order])

    def _transform_z_rows(self, z_array):
        """Transform continuous Z rows for neighbor search, as CMIknn does."""
        z_array = z_array.astype(np.float64)
        T = z_array.shape[1]
        if self.transform == "standardize":
            mean = z_array.mean(axis=1, keepdims=True)
            std = z_array.std(axis=1, keepdims=True)
            std[std == 0] = 1.0
            z_array = (z_array - mean) / std
        elif self.transform == "uniform":
            uniform = np.linspace(1.0 / T, 1.0, T)
            z_array = np.stack([np.interp(r, np.sort(r), uniform) for r in z_array])
        elif self.transform == "ranks":
            z_array = z_array.argsort(axis=1).argsort(axis=1).astype(np.float64)
        return z_array

    def _nn_shuffle(self, array, xyz, value, x_indices, z_indices):
        """Neighborhood-preserving shuffle that never moves X across Z strata.

        X is permuted only within the stratum of the discrete Z columns: by
        blocks of consecutive members of each stratum when every Z column is
        discrete (at least ``sig_blocklength`` long, and longer for a persistent
        X, so its serial dependence survives in the null), and among each point's ``shuffle_neighbors``
        nearest same-stratum neighbors in the continuous Z columns otherwise.
        """
        if not self._query_disc:
            return super()._nn_shuffle(array, xyz, value, x_indices, z_indices)
        be, xp = self._be, self._be.xp
        _, T = array.shape
        knn = self._resolve_knn(T)

        data_gpu = self._build_gpu_tensor(array)

        gcols = self._current_global_cols
        disc_z = [r for r, zi in enumerate(z_indices) if gcols[zi] in self._disc_global]
        cont_z = [r for r in range(len(z_indices)) if r not in set(disc_z)]
        if disc_z:
            _, strata = np.unique(
                array[np.asarray(z_indices)[disc_z], :].T, axis=0, return_inverse=True
            )
            strata = np.asarray(strata).ravel()
        else:  # the discrete columns are in X or Y only
            strata = np.zeros(T, dtype=int)

        neighbors = None
        if cont_z:
            # Continuous Z transformed as in CMIknn; other strata are infinitely
            # far away.
            z_array = self._transform_z_rows(array[np.asarray(z_indices)[cont_z], :])
            z_data = be.asarray(z_array.T, dtype=xp.float64, device=self.device)
            n_nb = min(self.shuffle_neighbors, T)
            nn_d, nn_idx = self._z_neighbours(z_data, n_nb, strata=strata)
            neighbors = be.to_numpy(nn_idx).astype(np.int32)
            finite = be.to_numpy(xp.isfinite(nn_d))
            # A stratum smaller than shuffle_neighbors: cycle through its own
            # members (self is always among them) instead of crossing strata.
            for i in np.nonzero(~finite.all(axis=1))[0]:
                own = neighbors[i, finite[i]]
                neighbors[i] = np.resize(own, n_nb)
        groups = [np.nonzero(strata == g)[0] for g in np.unique(strata)]
        # Block length for the within-stratum shuffle: at least sig_blocklength,
        # longer for persistent X ((1 + r) / (1 - r) for lag-1 autocorrelation
        # r, the variance inflation of an AR(1) mean). Short blocks leave a
        # persistent X's serial dependence in the data but not in the null.
        r1 = 0.0
        for xi in x_indices:
            xs = array[xi]
            if xs.std() > 0:
                r1 = max(r1, abs(float(np.corrcoef(xs[:-1], xs[1:])[0, 1])))
        r1 = min(r1, 0.95)
        block_len = max(1, int(self.sig_blocklength), int(np.ceil((1 + r1) / (1 - r1))))

        null_dist = np.zeros(self.sig_samples)
        running_pvals = np.zeros(self.sig_samples)
        knn_t = xp.asarray(float(knn), dtype=be.default_float(), device=self.device)

        sam = 0
        for sam in range(self.sig_samples):
            if neighbors is None:
                perm = np.arange(T)
                for g in groups:
                    perm[g] = self._stratum_block_permutation(g, block_len)
            else:
                order = self.random_state.permutation(T).astype(np.int32)
                for i in range(T):
                    self.random_state.shuffle(neighbors[i])
                perm = self._restricted_permutation(T, neighbors, order)
            perm_t = be.asarray(np.asarray(perm).astype(np.int64), device=self.device)
            data_shuf = be.copy(data_gpu)
            for i in x_indices:
                data_shuf[:, i] = data_gpu[perm_t, i]
            null_dist[sam] = self._cmi_from_gpu_tensor(data_shuf, xyz, knn, knn_t)

            if self.early_stop:
                running_pvals[sam] = (null_dist[: sam + 1] >= value).mean()
            if (
                self.early_stop
                and sam > 20
                and sam % 20 == 0
                and running_pvals[sam] > (self.target_quantile + 0.1)
            ):
                std_ = np.std(null_dist[:sam])
                if std_ > 0:
                    q_ = np.quantile(null_dist[:sam], self.target_quantile)
                    z_ = np.abs(value - q_) / std_
                    if z_ > 5:
                        break

        null_dist = null_dist[: sam + 1]
        return float((null_dist >= value).mean())

    def _random_shuffle(self, array, xyz, value, x_indices):
        """Override: build data_gpu with discrete columns un-transformed."""
        if not self._query_disc:
            return super()._random_shuffle(array, xyz, value, x_indices)
        _, T = array.shape
        knn = self._resolve_knn(T)

        null_dist = np.zeros(self.sig_samples)
        running_pvals = np.zeros(self.sig_samples)

        sam = 0
        for sam in range(self.sig_samples):
            perm = self._block_permutation(T)
            array_shuf = array.copy()
            for i in x_indices:
                array_shuf[i] = array[i, perm]
            data_gpu = self._build_gpu_tensor(array_shuf)
            null_dist[sam] = self._cmi_from_gpu_tensor(data_gpu, xyz, knn)

            if self.early_stop:
                running_pvals[sam] = (null_dist[: sam + 1] >= value).mean()
            if (
                self.early_stop
                and sam > 20
                and sam % 20 == 0
                and running_pvals[sam] > (self.target_quantile + 0.1)
            ):
                std_ = np.std(null_dist[:sam])
                if std_ > 0:
                    q_ = np.quantile(null_dist[:sam], self.target_quantile)
                    z_ = np.abs(value - q_) / std_
                    if z_ > 5:
                        break

        null_dist = null_dist[: sam + 1]
        return float((null_dist >= value).mean())
