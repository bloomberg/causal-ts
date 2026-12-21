# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

import sys

import numpy as np
from scipy.stats import gamma

from ._backend import backend_of, get_backend
from ._device import maybe_probe, resolve_backend, resolve_device
from .cit_test import CIT_Base, stable_seed


def _linalg_errors():
    """Linear-algebra failures RCoT can hit on few rows (not OOM / device errors).

    NumPy's, plus torch's when torch is loaded (only then can it raise one);
    looked up at ``except`` time so importing this module never imports torch.
    """
    errors = (np.linalg.LinAlgError,)
    torch = sys.modules.get("torch")
    if torch is not None:
        errors += (getattr(torch.linalg, "LinAlgError", np.linalg.LinAlgError),)
    return errors


def _resolve_backend(x, backend, device=None):
    """Backend for a module-level call: explicit, else ``x``'s, else ``"auto"``.

    NumPy input with ``backend=None`` goes to ``"auto"``: NumPy on the CPU, torch
    on another ``device``.
    """
    if backend is not None:
        return get_backend(backend, device)
    if isinstance(x, (np.ndarray, list, tuple)):
        return get_backend("auto", device)
    return backend_of(x)


def _as_float64(be, x, device):
    """``torch.Tensor(x).double().to(device)``: input that is not already a tensor
    passes through float32 (the legacy constructor casts ndarrays and lists to
    the default dtype), on both backends."""
    if be.name == "torch":
        if not isinstance(x, be.torch.Tensor):
            x = be.torch.Tensor(x)
        # .double() returns a float64 input as is (a strided column view stays
        # strided); a copying cast would change the BLAS path and the rounding.
        return x.double().to(device)
    return np.asarray(x, dtype=np.float32).astype(np.float64)


def normalize_gpu(a):
    """Normalize a tensor by subtracting the mean and dividing by the std.

    Parameters
    ----------
    a : torch.Tensor
        Input tensor.

    Returns
    -------
    torch.Tensor
        Normalized tensor.
    """
    xp = backend_of(a).xp
    m = xp.mean(a, axis=0)
    std = xp.std(a, axis=0, correction=1)
    std = xp.clip(std, min=1e-10)
    return (a - m) / std


def random_fourier_features(
    x, w=None, b=None, num_f=25, sigma=None, seed=None, device=None
):
    """Generate random Fourier features for kernel approximation.

    Parameters
    ----------
    x : torch.Tensor
        Input data.
    w : torch.Tensor, optional
        Weight matrix. Default is None.
    b : torch.Tensor, optional
        Bias vector. Default is None.
    num_f : int, optional
        Number of features. Default is 25.
    sigma : float, optional
        Kernel bandwidth. Default is None.
    seed : int, optional
        Random seed. Default is None.
    device : str, optional
        Device to use ('cuda' or 'cpu'). Default is None.

    Returns
    -------
    torch.Tensor
        Random Fourier features.
    """

    be = backend_of(x)
    xp = be.xp
    T, c = x.shape
    pi = np.pi

    if (sigma is None) or (sigma == 0):
        sigma = 1

    if w is None:
        # A local generator, not torch.manual_seed: a seeded call must not reset the
        # process-wide RNG under other torch code. Draws stay on the CPU, so w and b
        # equal those of global CPU seeding with the same seed.
        rng = be.rng(seed, use_global=True)

        w = be.to_device(rng.normal((num_f, c), dtype=xp.float64), device)
        w = w / sigma

        b = be.to_device(rng.uniform((num_f,), dtype=xp.float64), device)
        b = 2 * pi * xp.reshape(b, (-1, 1))
    feat = np.sqrt(2) * (xp.cos(w @ x.T + b)).T

    return feat


def Sta_perm(f_x, f_y, r, num_f2):
    """Compute the test statistic for permutation testing.

    Parameters
    ----------
    f_x : torch.Tensor
        Fourier features of X.
    f_y : torch.Tensor
        Fourier features of Y.
    r : int
        Sample size.
    num_f2 : int
        Number of Fourier features.

    Returns
    -------
    torch.Tensor
        Test statistic.
    """
    be = backend_of(f_x)
    xp = be.xp
    Cxy = be.cov(xp.concat((f_x.T, f_y.T), axis=0))[:num_f2, num_f2:]
    Sta = r * xp.sum(Cxy**2)
    return Sta


def RIT(
    x,
    y,
    num_f2=10,
    seed=None,
    device=None,
    approx="hbe",
    nperm=200,
    max_sample_4_std_est=500,
    backend=None,
):
    """Perform the Randomized Independence Test (RIT).

    Parameters
    ----------
    x : torch.Tensor
        Input variable X.
    y : torch.Tensor
        Input variable Y.
    num_f2 : int, optional
        Number of Fourier features. Default is 10.
    seed : int, optional
        Random seed. Default is None.
    device : str, optional
        Device to use ('cuda' or 'cpu'). Default is None.
    approx : str, optional
        Approximation method ('hbe', 'sw', or 'perm'). Default is 'hbe'.
    nperm : int, optional
        Number of permutations for permutation testing. Default is 200.
    max_sample_4_std_est : int, optional
        Maximum sample size for standard deviation estimation.
        Default is 500.
    backend : str, optional
        ``"torch"`` or ``"numpy"``; None follows ``x`` (``"auto"`` for NumPy
        input: NumPy on the CPU, torch on a GPU ``device``). Pass ``"torch"``
        for torch's random streams on the CPU.

    Returns
    -------
    p : float
        P-value.
    Sta : float
        Test statistic.
    """
    be = _resolve_backend(x, backend, device)
    xp = be.xp
    if be.name == "numpy":
        device = "cpu"
    x = _as_float64(be, x, device)
    y = _as_float64(be, y, device)

    if (xp.std(x, correction=1) == 0) or (xp.std(y, correction=1) == 0):
        return 1, 0  # if sd of x or sd of y == 0 then x and y are independent

    T = len(x)
    x = xp.reshape(x, (T, -1))
    y = xp.reshape(y, (T, -1))

    r1 = max_sample_4_std_est if T > max_sample_4_std_est else T

    x = normalize_gpu(x)
    y = normalize_gpu(y)

    sigma_x = be.median_lower(be.pdist(x[:r1,]))
    sigma_y = be.median_lower(be.pdist(y[:r1,]))

    four_x = random_fourier_features(
        x, w=None, b=None, num_f=num_f2, sigma=sigma_x, seed=seed, device=device
    )
    four_y = random_fourier_features(
        y, w=None, b=None, num_f=num_f2, sigma=sigma_y, seed=seed, device=device
    )
    f_x = normalize_gpu(four_x)
    f_y = normalize_gpu(four_y)

    Sta = be.item(Sta_perm(f_x, f_y, T, num_f2))
    if approx == "perm":
        p = _perm_pvalue(be, f_x, f_y, Sta, T, num_f2, nperm, seed)
    else:
        p = _gamma_pvalue(
            be, f_x - xp.mean(f_x, axis=0), f_y - xp.mean(f_y, axis=0), Sta, T, approx
        )
    return max(0, p), Sta


def _perm_pvalue(be, res_x, res_y, Sta, T, num_f2, nperm, seed):
    """Permutation p-value of ``Sta_perm`` (rows of ``res_x`` shuffled)."""
    rng = be.rng(seed, use_global=True)
    Stas = []
    for i in range(nperm):
        perm = rng.permutation(T)
        Stas.append(Sta_perm(res_x[perm], res_y, T, num_f2))
    Stas = be.xp.stack(Stas)
    return 1 - be.item(be.xp.sum(Stas < Sta)) / len(Stas)


def _gamma_pvalue(be, res_x, res_y, Sta, T, approx):
    """Satterthwaite-Welch (``"sw"``) or Hall-Buckley-Eagleson (``"hbe"``) p-value."""
    xp = be.xp
    res = xp.reshape(res_x[:, None, :] * res_y[:, :, None], (res_x.shape[0], -1))

    Cov = 1 / T * ((res.T) @ res)
    w = be.eigvalsh(Cov)
    eig_thresh = max(1e-10, 1e-10 * be.item(xp.max(w))) if w.shape[0] > 0 else 1e-10
    eig_ = w[w > eig_thresh]

    p = None
    if approx == "sw":  # Satterthwaite-Welch
        w = xp.sum(eig_)
        u = xp.sum(eig_**2) / (w**2)
        k = 0.5 / u
        theta = 2 * u * w
        a, scale = be.item(k), be.item(theta)
        p = 1 - gamma.cdf(Sta, a=a, scale=scale)
    if approx == "hbe":  # Hall-Buckley-Eagleson
        K_1 = xp.sum(eig_)
        K_2 = 2 * xp.sum(eig_**2)
        K_3 = 8 * xp.sum(eig_**3)
        nu = 8 * (K_2**3) / (K_3**2)
        k = nu / 2
        xx = (xp.sqrt(2 * nu / K_2)) * (Sta - K_1) + nu
        xx, a = be.item(xx), be.item(k)
        p = 1 - gamma.cdf(xx, a=a, scale=2)
    return p


def rcot(
    x,
    y,
    z=None,
    num_f=25,
    num_f2=10,
    seed=None,
    device=None,
    approx="hbe",
    nperm=200,
    max_sample_4_std_est=500,
    backend=None,
):
    """Perform the Randomized Conditional Independence Test (RCOT).

    Parameters
    ----------
    x : torch.Tensor
        Input variable X.
    y : torch.Tensor
        Input variable Y.
    z : torch.Tensor, optional
        Conditioning set Z. Default is None.
    num_f : int, optional
        Number of Fourier features for Z. Default is 25.
    num_f2 : int, optional
        Number of Fourier features for X and Y. Default is 10.
    seed : int, optional
        Random seed. Default is None.
    device : str, optional
        Device to use ('cuda' or 'cpu'). Default is None.
    approx : str, optional
        Approximation method ('hbe', 'sw', or 'perm'). Default is 'hbe'.
    nperm : int, optional
        Number of permutations for permutation testing. Default is 200.
        Not passed on to `RIT` when ``z`` is empty, which then uses 200.
    max_sample_4_std_est : int, optional
        Maximum sample size for standard deviation estimation.
        Default is 500. Not passed on to `RIT` when ``z`` is empty, which
        then uses 500.
    backend : str, optional
        ``"torch"`` or ``"numpy"``; None follows ``x`` (``"auto"`` for NumPy
        input: NumPy on the CPU, torch on a GPU ``device``). Pass ``"torch"``
        for torch's random streams on the CPU.

    Returns
    -------
    p : float
        P-value.
    Sta : float
        Test statistic.
    """
    be = _resolve_backend(x, backend, device)
    xp = be.xp
    if be.name == "numpy":
        device = "cpu"
    elif device is None:
        device = "cuda" if be.torch.cuda.is_available() else "cpu"
    # Unconditional Testing
    if z is None or len(z) == 0:
        return RIT(
            x, y, num_f2=num_f2, approx=approx, seed=seed, device=device, backend=be
        )

    x = _as_float64(be, x, device)
    y = _as_float64(be, y, device)

    if xp.std(x, correction=1) == 0 or xp.std(y, correction=1) == 0:
        return 1, 0  # if sd of x or sd of y == 0 then x and y are independent

    T = len(x)
    x = xp.reshape(x, (T, -1))
    y = xp.reshape(y, (T, -1))

    z = _as_float64(be, z, device)
    z = xp.reshape(z, (T, -1))
    r1 = max_sample_4_std_est if T > max_sample_4_std_est else T

    x = normalize_gpu(x)
    y = normalize_gpu(y)
    z = normalize_gpu(z)

    sigma_x = be.median_lower(be.pdist(x[:r1,]))
    sigma_y = be.median_lower(be.pdist(y[:r1,]))
    sigma_z = be.median_lower(be.pdist(z[:r1,]))

    four_x = random_fourier_features(
        x, w=None, b=None, num_f=num_f2, sigma=sigma_x, seed=seed, device=device
    )
    four_y = random_fourier_features(
        y, w=None, b=None, num_f=num_f2, sigma=sigma_y, seed=seed, device=device
    )
    four_z = random_fourier_features(
        z, w=None, b=None, num_f=num_f, sigma=sigma_z, seed=seed, device=device
    )

    f_x = normalize_gpu(four_x)
    f_y = normalize_gpu(four_y)
    f_z = normalize_gpu(four_z)

    Cxy = be.cov(xp.concat((f_x.T, f_y.T), axis=0))[:num_f2, num_f2:]
    Czz = be.cov(xp.concat((f_z.T, f_z.T), axis=0))[:num_f, :num_f]

    Imat = xp.eye(num_f, dtype=be.default_float(), device=be.device_of(x))
    L = be.cholesky(Czz + Imat * 1e-10)
    L_inv = be.solve_triangular_lower(L, Imat)

    i_Czz = L_inv.T @ L_inv  # numf,numf

    Cxz = be.cov(xp.concat((f_x.T, f_z.T), axis=0))[:num_f2, num_f2:]  # numf2,numf
    Czy = be.cov(xp.concat((f_z.T, f_y.T), axis=0))[:num_f, num_f:]  # numf,numf2

    z_i_Czz = f_z @ i_Czz
    e_x_z = z_i_Czz @ Cxz.T
    e_y_z = z_i_Czz @ Czy
    res_x = f_x - e_x_z
    res_y = f_y - e_y_z

    if approx == "perm":
        Sta = be.item(Sta_perm(res_x, res_y, T, num_f2))
        p = np.array(_perm_pvalue(be, res_x, res_y, Sta, T, num_f2, nperm, seed))

    else:
        matmul = Cxz @ (i_Czz @ Czy)
        Cxy_z = Cxy - matmul  # less accurate for permutation testing
        Sta = T * be.item(xp.sum(Cxy_z**2))
        p = _gamma_pvalue(be, res_x, res_y, Sta, T, approx)
    return max(0, p), Sta


class RCoT(CIT_Base):
    """
    GPU-accelerated implementation of the RCOT.
    """

    rejects_inf = True  # an infinite tested value raises ValueError

    #: The ``approx`` values RCoT implements.
    _APPROX = ("hbe", "sw", "perm")

    # Passed on to CIT_Base in **kwargs and read back for the cache key.
    _kwargs_read_by_subclass = frozenset({"rcot_backend"})

    #: device=None runs on CPU at every T (CPU was as fast or faster in
    #: CDNOTS benchmarks on an L4 GPU; see causalts.ci_tests._device).
    _cuda_min_T = None

    def __init__(
        self,
        data=None,
        num_f=25,
        num_f2=None,
        approx="hbe",
        nperm=200,
        max_sample_4_std_es=500,
        seed=42,
        n_avg=1,
        device=None,
        backend="auto",
        **kwargs,
    ):
        """Initialize the RCoT class.

        Parameters
        ----------
        data : numpy.ndarray
            Input data matrix.
        num_f : int, optional
            Number of Fourier features for Z. Default is 25.
        num_f2 : int, optional
            Number of Fourier features for X and Y. Default ``None`` uses
            ``min(25, floor(sqrt(T)))`` (at least 2): the statistic estimates a
            ``num_f2**2``-square covariance from ``T`` rows, which is rank-deficient
            once ``num_f2**2 > T``, so the cap changes nothing from T=625 up. At
            T=50 a fixed 25 decomposes a 625x625 covariance of rank at most 50; on
            a d=30 CDNOTS run that measured 29x the runtime of ``num_f2=10``.
            Resolved on every call from the rows actually tested, so it follows
            data assigned after construction and the pairwise-complete subset
            used when the data has NaNs.
        approx : str, optional
            Approximation method ('hbe', 'sw', or 'perm'). Default is 'hbe'.
            Any other value raises ``ValueError``.
        nperm : int, optional
            Number of permutations for permutation testing. Default is 200.
            Currently used only on conditional tests: an unconditional test
            (empty conditioning set) always uses 200.
        max_sample_4_std_es : int, optional
            Sample size for std estimation. Default is 500. Currently used
            only on conditional tests: an unconditional test always uses 500.
        seed : int or None, optional
            Seed for the Fourier features and, with ``approx="perm"``, the
            permutations. Each test derives its own seed from this value and its
            data, so tests get independent draws while the same data gives the
            same p-value on every run. Default is 42. ``None`` draws fresh ones on
            every call (not reproducible).
        n_avg : int, optional
            Number of independent RFF draws whose p-values are combined via
            harmonic mean, applied only when T <= 300. Default is 1 (a single
            draw); averaging costs ``n_avg`` times the runtime.
        device : str, optional
            Device to use ('cuda', 'cpu' or 'auto'). None (default): CPU (see
            causalts.ci_tests._device).
        backend : str, optional
            ``"auto"`` (NumPy on the CPU, torch on other devices), ``"torch"``
            or ``"numpy"``. The random features come from each library's own RNG,
            so NumPy p-values differ from torch's for the same seed.
        """
        if approx not in self._APPROX:
            raise ValueError(
                f"approx must be one of {', '.join(map(repr, self._APPROX))}, "
                f"got {approx!r}"
            )
        device = resolve_device(self, device, locals())
        self._be = resolve_backend(self, backend, device)
        self.backend_name = self._be.name
        self.device = device  # resolve_device has replaced None

        self._data = data
        if data is not None:
            self.data_torch = self._be.asarray(
                np.asarray(data).copy(),
                dtype=self._be.default_float(),
                device=self.device,
            )

        # The cache's method name predates the class rename; kept so caches stay valid.
        super().__init__(data, method="rcotgpu", **kwargs)
        self.num_f = num_f
        self.num_f2 = num_f2
        self.seed = seed
        self.n_avg = max(1, int(n_avg))
        self.approx = approx
        self.nperm = nperm  # for perm method only
        self.max_sample_4_std_es = max_sample_4_std_es
        rcot_backend = kwargs.get("rcot_backend", "python")
        xy = "auto" if num_f2 is None else num_f2
        self.param_hash = (
            f"T{data.shape[0]}-z{num_f}-xy{xy}-{approx}-{nperm}-"
            f"navg{self.n_avg}-seed{seed}-bknd_{rcot_backend}"
            f"-ms{max_sample_4_std_es}-min{self._min_samples}-c2"
            f"{self._be.cache_tag}"
        )
        self._data = data

    @property
    def data(self):
        return self._data

    @data.setter
    def data(self, d):
        self._data = d
        if d is not None:
            self._has_nan = bool(np.isnan(d).any())
            self.data_torch = self._be.asarray(
                np.asarray(d).copy(), dtype=self._be.default_float(), device=self.device
            )
        else:
            self._has_nan = False

    def _num_f2_for(self, T):
        """X/Y Fourier features for ``T`` rows: the explicit value, or the
        ``min(25, floor(sqrt(T)))`` cap (at least 2) when ``num_f2`` is None."""
        if self.num_f2 is not None:
            return self.num_f2
        return max(2, min(25, int(T**0.5)))

    def __call__(self, X, Y, condition_set=None):
        """Perform the RCOT test for given variables.

        Parameters
        ----------
        X : int
            Index of variable X.
        Y : int
            Index of variable Y.
        condition_set : list, optional
            Indices of conditioning set.

        Returns
        -------
        p : float
            P-value.
        stat : float
            Test statistic.
        """

        self.n_tests += 1
        # Same column order as the cache key: the seeded random features are
        # assigned by position, so [2, 3] and [3, 2] must build the same Z.
        if condition_set is not None and len(condition_set) > 0:
            condition_set = sorted(condition_set)
        # Before the cache: an entry persisted by an older build must not
        # answer for an infinite input.
        self._reject_inf(X, Y, condition_set)
        self._check_clean_rows(condition_set)
        cache_key = self._get_array_hash(X, Y, condition_set)
        cache_key = f"{self.method}-{cache_key}"
        combined_hash = cache_key, self.param_hash
        if combined_hash in self.pvalue_cache:
            return self.pvalue_cache[combined_hash]
        maybe_probe(self, X, Y, condition_set)  # usually a no-op (see _device)
        self.n_actual_tests += 1  # actually need to compute now

        data_t = self.data_torch
        if self._has_nan:
            mask = self._pairwise_complete(X, Y, condition_set)
            self._check_rows(int(mask.sum()), condition_set)
            if mask.sum() < self._min_samples:
                self.pvalue_cache[combined_hash] = (1.0, 0.0)
                return 1.0, 0.0
            data_t = self._be.asarray(
                self._data[mask], dtype=data_t.dtype, device=self.device
            )

        if condition_set is None or len(condition_set) == 0:
            z = []
        else:
            z = data_t[:, condition_set]

        rcot_kwargs = dict(
            x=data_t[:, X],
            y=data_t[:, Y],
            z=z,
            num_f=self.num_f,
            num_f2=self._num_f2_for(data_t.shape[0]),
            device=self.device,
            approx=self.approx,
            nperm=self.nperm,
            max_sample_4_std_est=self.max_sample_4_std_es,
            backend=self._be,
        )

        # Harmonic-mean averaging over multiple RFF draws stabilises p-values when
        # T is small (RFF randomness is high). For large T the approximation is
        # already stable, so a single draw is sufficient and much faster.
        T = data_t.shape[0]
        effective_n_avg = self.n_avg if T <= 300 else 1
        # One reproducible draw per test: the seed is combined with the test's
        # data hash, so tests do not all share a single (possibly poor) draw.
        base_seed = None if self.seed is None else stable_seed(self.seed, cache_key)

        if effective_n_avg == 1:
            try:
                p, stat = rcot(seed=base_seed, **rcot_kwargs)
            except _linalg_errors() as exc:
                # A conditioning covariance that is not positive definite on
                # few rows. In strict mode that is an explicit numerical
                # failure, never independence; legacy mode re-raises as
                # before. Only linear-algebra errors: an out-of-memory or
                # device error must not become an abstention.
                self._raise_untestable("numerical_failure", repr(exc)[:200])
                raise
        else:
            # Combine p-values from effective_n_avg independent RFF draws via the
            # harmonic mean (Wilson 2019, PNAS). Unlike arithmetic mean, the harmonic
            # mean is dominated by small p-values, so one noisy high-p draw cannot
            # rescue a strong signal. Valid under arbitrary dependence between draws
            # sharing the same data.
            ps, stat = [], None
            for i in range(effective_n_avg):
                seed_i = None if base_seed is None else base_seed + i
                try:
                    p_i, stat_i = rcot(seed=seed_i, **rcot_kwargs)
                except _linalg_errors() as exc:
                    self._raise_untestable("numerical_failure", repr(exc)[:200])
                    raise
                ps.append(max(p_i, 1e-300))  # guard against exact zero
                if stat is None:
                    stat = stat_i
            p = float(effective_n_avg / np.sum(1.0 / np.array(ps)))
            p = min(p, 1.0)

        self.pvalue_cache[combined_hash] = p, stat
        self.save_incremental_cache(cache_key, self.param_hash, p, stat)
        return p, stat
