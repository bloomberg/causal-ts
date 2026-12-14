# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Array backend for the CI tests: NumPy on the CPU, torch on other devices.

Each test is written once against an ``array_api_compat`` namespace (``be.xp``)
plus the few helpers below, for operations the array API lacks or where torch
and NumPy disagree. ``get_backend("auto")`` picks NumPy on the CPU and torch on
other devices. Torch is imported lazily, never when this module is.

On the torch backend every helper makes the same torch call the tests made
before the shim, so results are unchanged (except the eigensolvers on CUDA
float32, which pad orders 220-512 for speed: float32 rounding only, see
``_eigh_pad_applies``). On NumPy, deterministic statistics
match torch-on-CPU to floating-point noise; tests that draw random numbers use
``numpy.random.Generator`` streams, so their p-values differ from torch's.
"""

import importlib
import importlib.util
import os

import numpy as np

_BACKENDS = ("auto", "torch", "numpy")

# torch.Generator()'s seed when never seeded. A test that relied on an unseeded
# torch generator was deterministic; the NumPy stream uses this seed to match.
_TORCH_DEFAULT_SEED = 67280421310721


def torch_available():
    """True when a torch package is installed (found, not imported: it may
    still fail to load)."""
    from ..utils._optional import _installed

    return _installed("torch")


def no_grad(fn):
    """``torch.no_grad()`` around ``fn`` when torch is loaded; a no-op otherwise.

    Checked per call so decorating a function never imports torch.
    """
    import functools
    import sys

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        torch = sys.modules.get("torch")
        if torch is None:
            return fn(*args, **kwargs)
        with torch.no_grad():
            return fn(*args, **kwargs)

    return wrapper


def backend_of(a):
    """The backend an array belongs to: NumPy for ndarrays, torch otherwise."""
    if isinstance(a, (np.ndarray, np.generic)):
        return _NUMPY
    return get_backend("torch")


_torch_import_error = None  # set once a torch import has failed in this process


def _import_torch():
    """Import torch, or return the exception from the first failed attempt.

    An installed but broken torch is tried only once per process: a failed
    ``import torch`` leaves some submodules in ``sys.modules``, and a second
    attempt can fail differently (e.g. ``RuntimeError: function
    '_has_torch_function' already has a docstring``), so any exception counts
    and is remembered. A torch that is simply not installed is not remembered,
    so installing it later in the same session (e.g. in a notebook) is seen.
    """
    global _torch_import_error
    if _torch_import_error is not None:
        return _torch_import_error
    if not torch_available():
        return ModuleNotFoundError("No module named 'torch'", name="torch")
    try:
        importlib.import_module("torch")
    except Exception as err:  # noqa: BLE001 - any failure means "no torch"
        _torch_import_error = err
        return err
    return None


def _is_cpu(device):
    """``None`` or any CPU device (``"cpu"``, ``"cpu:0"``, ``torch.device("cpu")``)."""
    return device is None or str(device).split(":", 1)[0] == "cpu"


def get_backend(backend="auto", device=None):
    """Return the array backend for ``backend`` (``"auto"``, ``"torch"``, ``"numpy"``).

    ``"auto"`` is NumPy on the CPU (``device`` ``None`` or a CPU device) and
    torch on any other device: NumPy was as fast as torch-on-CPU or faster for
    most tests (``docs/ci_tests.md``, *Backends*), and it needs no
    torch. A CI test that may move to CUDA later (``device=None`` or
    ``"auto"`` on a CUDA machine) asks for torch itself; see
    ``_device.resolve_backend``. On NumPy, ``device`` must be ``None`` or
    ``"cpu"``. Accepts an existing backend object and returns it unchanged.
    """
    if isinstance(backend, (TorchBackend, NumpyBackend)):
        return backend
    if backend not in _BACKENDS:
        raise ValueError(f"backend must be one of {_BACKENDS}, got {backend!r}")
    requested = backend
    if backend == "auto":
        # Only torch can serve a non-CPU device; its branch below reports why
        # torch is missing or broken instead of a CPU-only error.
        backend = "numpy" if _is_cpu(device) else "torch"
    if backend == "numpy":
        if not _is_cpu(device):
            raise ValueError(
                f"the numpy backend runs on CPU only; got device={device!r}"
            )
        return _NUMPY
    err = _import_torch()
    if err is not None:
        # A non-CPU device sends backend='auto' here too: name what the caller
        # asked for, and a fallback that works (numpy is CPU-only).
        if _is_cpu(device):
            what, fallback = "backend='torch'", "backend='numpy'"
        elif requested == "auto":
            what, fallback = f"device={device!r}", "device='cpu'"
        else:
            what = f"backend='torch', device={device!r}"
            fallback = "backend='numpy', device='cpu'"
        if torch_available():
            msg = (
                f"{what}: PyTorch is installed but failed to import "
                f"({type(err).__name__}: {err}); fix the install or use {fallback}"
            )
        else:
            msg = (
                f'{what} needs PyTorch: pip install "causalts[torch]", '
                f"or use {fallback}"
            )
        raise ImportError(msg) from err
    global _TORCH
    if _TORCH is None:
        _TORCH = TorchBackend()
    return _TORCH


class _BackendBase:
    """Backends are stateless singletons that hold module references: copying
    returns the same object and pickling stores only the name, so CI-test
    objects holding one stay deep-copyable and picklable."""

    name = None

    def __deepcopy__(self, memo):
        return self

    def __copy__(self):
        return self

    def __reduce__(self):
        return (get_backend, (self.name,))


class NumpyBackend(_BackendBase):
    """NumPy implementation of the backend helpers."""

    name = "numpy"
    #: Appended to a CI test's ``param_hash`` so a shared ``cache_dir`` never
    #: serves torch p-values to a NumPy run or the reverse (empty on torch, so
    #: existing torch cache entries keep their keys).
    cache_tag = "-np"

    def default_float(self):
        """float32, the dtype torch tensors get by default."""
        return np.float32

    def __init__(self):
        import array_api_compat.numpy as xp
        from scipy import special

        self.xp = xp
        self._special = special

    # -- arrays ------------------------------------------------------------
    def asarray(self, x, dtype=None, device=None):
        return np.asarray(x, dtype=dtype)

    def to_numpy(self, a):
        return np.asarray(a)

    def to_device(self, a, device):
        return a

    def to_float64(self, a):
        """``Tensor.double()``: no copy when ``a`` is already float64."""
        return a.astype(np.float64, copy=False)

    def device_type(self, a):
        return "cpu"

    def device_of(self, a):
        return "cpu"

    def item(self, a):
        return np.asarray(a).item()

    # -- elementwise / reductions -----------------------------------------
    def einsum(self, subscripts, *operands):
        """``np.einsum``; contractions to a tensor go through BLAS like torch's.

        Without ``optimize`` NumPy loops in C, about 20x slower than torch for
        LinSig's ``aid,bjd->abij`` Gram (and the BLAS result matches torch's
        there bit for bit). Full reductions to a scalar keep the plain loop.
        """
        scalar = subscripts.replace(" ", "").endswith("->")
        return np.einsum(subscripts, *operands, optimize=not scalar)

    def digamma(self, a):
        return self._special.digamma(a)

    def erfinv(self, a):
        return self._special.erfinv(a)

    # -- distances / statistics -------------------------------------------
    def pdist(self, x):
        from scipy.spatial.distance import pdist

        # scipy computes in float64; keep the input dtype as torch does
        return pdist(x).astype(x.dtype, copy=False)

    def cdist(self, a, b, p=2):
        from scipy.spatial.distance import cdist

        metric = {1: "cityblock", 2: "euclidean", float("inf"): "chebyshev"}[p]
        dtype = np.result_type(a, b)
        if a.ndim == 2:
            return cdist(a, b, metric).astype(dtype, copy=False)
        out = np.empty(a.shape[:-1] + (b.shape[-2],), dtype=dtype)
        for i in np.ndindex(a.shape[:-2]):
            out[i] = cdist(a[i], b[i], metric)
        return out

    def copy(self, a):
        return a.copy()

    def fill_diagonal_(self, a, value):
        """In place, like ``Tensor.fill_diagonal_`` (``a`` may be a view)."""
        np.fill_diagonal(a, value)
        return a

    def kthvalue(self, a, k, axis=-1):
        """The ``k``-th smallest value (1-based) along ``axis``."""
        return np.take(np.partition(a, k - 1, axis=axis), k - 1, axis=axis)

    def topk_smallest(self, a, k, axis=-1):
        """``(values, indices)`` of the ``k`` smallest along ``axis``, ascending.

        Ties are broken by index (stable sort), on both backends.
        """
        idx = np.take(np.argsort(a, axis=axis, kind="stable"), np.arange(k), axis=axis)
        return np.take_along_axis(a, idx, axis=axis), idx

    def topk_smallest_indices(self, a, k, axis=-1):
        return self.topk_smallest(a, k, axis)[1]

    def topk_smallest_values(self, a, k, axis=-1):
        """The ``k`` smallest values along ``axis``, ascending (no indices).

        Partition then sort the first ``k``: O(n) per row instead of a full sort,
        and the same values as ``topk_smallest`` (ties cannot change values).
        """
        part = np.partition(a, k - 1, axis=axis)
        return np.sort(np.take(part, np.arange(k), axis=axis), axis=axis)

    def nextafter(self, a, b):
        return np.nextafter(a, b)

    def sliding_windows(self, block, window):
        """``(N, window, c)`` trailing windows over the rows of a ``(T, c)`` block."""
        from numpy.lib.stride_tricks import sliding_window_view

        view = sliding_window_view(block, window, axis=0)  # (N, c, window)
        return np.ascontiguousarray(view.transpose(0, 2, 1))

    def triu_indices(self, n, offset=1, device=None):
        return np.triu_indices(n, k=offset)

    def norm(self, a):
        """2-norm of a vector, Frobenius norm of a matrix."""
        return np.linalg.norm(a)

    LinAlgError = np.linalg.LinAlgError

    def median_lower(self, a):
        """``torch.median``: the lower of the two middle values, not their mean.

        Selection rather than a full sort. Like ``torch.median`` (unlike
        ``np.partition``, which sorts NaN last), any NaN gives NaN, and so does
        an empty array.
        """
        flat = np.ravel(a)
        if flat.size == 0:
            dtype = flat.dtype if np.issubdtype(flat.dtype, np.floating) else np.float64
            return np.dtype(dtype).type(np.nan)
        if np.isnan(flat).any():
            return flat.dtype.type(np.nan)
        k = (flat.size - 1) // 2
        return np.partition(flat, k)[k]

    def trace(self, a):
        return np.trace(a)

    def cov(self, x):
        # dtype kept, as torch.cov does (np.cov promotes float32 to float64)
        return np.cov(x, dtype=x.dtype)

    def argsort(self, x, axis=-1):
        return np.argsort(x, axis=axis)

    # -- linear algebra ----------------------------------------------------
    def lstsq(self, a, b):
        """``torch.linalg.lstsq`` on CPU: LAPACK ``gelsy``, batched over leading dims.

        Torch's default CPU driver is the pivoted-QR ``gelsy`` with rank cutoff
        ``eps(dtype) * max(m, n)``. ``np.linalg.lstsq`` (``gelsd``) uses a
        float64 epsilon even on float32 input, which keeps near-collinear
        directions torch drops and can move a partial correlation completely.
        """
        from scipy.linalg import lstsq

        def solve(ai, bi):
            cond = np.finfo(ai.dtype).eps * max(ai.shape)
            return lstsq(ai, bi, cond=cond, lapack_driver="gelsy", check_finite=False)[
                0
            ]

        out = np.empty(a.shape[:-2] + (a.shape[-1], b.shape[-1]), dtype=a.dtype)
        if b.shape[-1] == 0:  # gelsy rejects an empty RHS; torch returns (..., n, 0)
            return out
        if a.ndim == 2:
            return solve(a, b)
        for i in np.ndindex(a.shape[:-2]):
            out[i] = solve(a[i], b[i])
        return out

    def inv(self, a):
        return np.linalg.inv(a)

    def solve(self, a, b):
        """``a x = b`` as LAPACK getrf + getrs, like torch on CPU.

        For a single float32/float64 matrix this matches ``torch.linalg.solve``
        bit for bit and runs about 3x faster than ``np.linalg.solve`` (whose
        float32 result also differs from torch's by float rounding). Singular
        ``a`` raises ``LinAlgError`` as before. Batched or mixed-dtype input
        falls back to ``np.linalg.solve``.
        """
        if (
            a.ndim == 2
            and b.ndim in (1, 2)
            and a.shape[0] > 0
            and a.dtype == b.dtype
            and a.dtype in (np.float32, np.float64)
        ):
            from scipy.linalg import get_lapack_funcs

            if a.shape[0] != a.shape[1] or b.shape[0] != a.shape[0]:
                return np.linalg.solve(a, b)  # raises numpy's shape error
            getrf, getrs = get_lapack_funcs(("getrf", "getrs"), (a, b))
            lu, piv, info = getrf(a)
            if info > 0:
                raise np.linalg.LinAlgError("Singular matrix")
            x, info = getrs(lu, piv, b)
            if info != 0:  # pragma: no cover - only for invalid arguments
                raise ValueError(f"getrs: illegal argument {-info}")
            return x
        return np.linalg.solve(a, b)

    def cholesky(self, a):
        return np.linalg.cholesky(a)

    def solve_triangular_lower(self, L, b):
        from scipy.linalg import solve_triangular

        return solve_triangular(L, b, lower=True)

    def inv_ex(self, a):
        """Batched inverse with a per-matrix failure flag (0 = success)."""
        try:
            return np.linalg.inv(a), np.zeros(a.shape[:-2], dtype=np.int32)
        except np.linalg.LinAlgError:
            pass
        out = np.full(a.shape, np.nan, dtype=a.dtype)
        info = np.zeros(a.shape[:-2], dtype=np.int32)
        for i in np.ndindex(a.shape[:-2]):
            try:
                out[i] = np.linalg.inv(a[i])
            except np.linalg.LinAlgError:
                info[i] = 1
        return out, info

    # One symmetric float32/float64 matrix goes to SciPy's divide-and-conquer
    # driver (``evd``) in its own precision, as torch does (``np.linalg.eigh``
    # solves float32 in float64). 2000 x 2000 float32, one thread: eigh 0.19 s
    # (np.linalg 0.48 s, torch 0.17 s), eigenvalues only 0.10 s (0.22 s, 0.22 s).
    # Agreement with torch is about as close as with float64. Batches and other
    # dtypes stay on ``np.linalg`` (its batched loop runs in C).
    @staticmethod
    def _evd_ok(a):
        return a.ndim == 2 and a.shape[0] > 0 and a.dtype in (np.float32, np.float64)

    def eigvalsh(self, a):
        if self._evd_ok(a):
            from scipy.linalg import eigh

            return eigh(a, eigvals_only=True, driver="evd", check_finite=False)
        return np.linalg.eigvalsh(a)

    def eigh(self, a):
        if self._evd_ok(a):
            from scipy.linalg import eigh

            return eigh(a, driver="evd", check_finite=False)
        return np.linalg.eigh(a)

    # The MKL float32 workspace bug (``causalts.utils.torch_linalg``) is
    # torch-only; NumPy's own LAPACK sizes its workspace correctly.
    def eigh_safe(self, a):
        return self.eigh(a)

    def eigvalsh_safe(self, a):
        return self.eigvalsh(a)

    def diag(self, v):
        return np.diag(v)

    def pinv_hermitian_safe(self, a):
        return self.pinv_hermitian(a)

    def pinv_hermitian(self, a, atol=None):
        """``torch.linalg.pinv(a, atol=atol, hermitian=True)``'s cutoffs.

        Eigenvalues with ``|lambda| <= atol`` are dropped; with no ``atol``,
        those below ``eps * n * max|lambda|`` (torch's default ``rtol``).
        """
        vals, vecs = self.eigh(a)
        absv = np.abs(vals)
        if atol is None:
            cut = np.finfo(a.dtype).eps * a.shape[-1] * absv.max(axis=-1, keepdims=True)
        else:
            cut = atol
        inv = np.where(absv > cut, 1.0 / np.where(absv > cut, vals, 1.0), 0.0)
        return (vecs * inv[..., None, :]) @ np.swapaxes(vecs, -1, -2)

    def svdvals(self, a):
        return np.linalg.svd(a, compute_uv=False)

    # -- random numbers ----------------------------------------------------
    def rng(self, seed=None, device="cpu", use_global=False, fresh=False):
        """Random stream; see ``NumpyRNG``."""
        return NumpyRNG(seed, use_global=use_global or fresh)


class NumpyRNG:
    """``numpy.random.Generator`` behind the ``TorchRNG`` interface.

    ``seed=None`` uses torch's default generator seed, so a test that was
    deterministic under an unseeded ``torch.Generator()`` stays deterministic.
    ``use_global=True`` (torch's global RNG) draws fresh entropy instead.
    """

    def __init__(self, seed=None, use_global=False):
        if use_global and seed is None:
            self.gen = np.random.default_rng()
        else:
            self.gen = np.random.default_rng(
                _TORCH_DEFAULT_SEED if seed is None else int(seed)
            )

    def permutation(self, n, device=None):
        return self.gen.permutation(n)

    def randint(self, low, high, size, device=None):
        return self.gen.integers(low, high, size=size)

    # ``dtype is None``, not ``dtype or ...``: an ``np.dtype`` is falsy on NumPy 1.x
    def normal(self, size, dtype=None, device=None):
        dtype = np.float32 if dtype is None else dtype
        return self.gen.standard_normal(size).astype(dtype, copy=False)

    def uniform(self, size, dtype=None, device=None):
        dtype = np.float32 if dtype is None else dtype
        return self.gen.random(size).astype(dtype, copy=False)


# Elements in one scratch tile of ``_cdist_columnwise`` (64 MB in float32).
_CDIST_TILE_ELEMS = 1 << 24


def _cdist_columnwise(torch, a, b, p):
    """``torch.cdist(a, b, p)`` for p=inf (or p=1), one column at a time:
    ``|a_d - b_d|`` per column, then a running max (or sum). Bandwidth-bound on
    a GPU. For p=inf the arithmetic is the same as torch's (one subtraction,
    an abs and a max per term), so the values are bit-identical; for p=1 the
    sum order can differ from torch's in the last bits with several columns.

    NaN terms (``inf - inf``, or NaN input): torch's p=inf kernel skips them,
    starting from 0, so a pair whose every term is NaN gets 0; ``fmax`` and a
    NaN-to-0 first column do the same. p=1 propagates NaN, as torch's does.

    Memory: the first column is written straight into the output and later
    columns go through one scratch buffer (rows of ``a`` in tiles). Beyond
    ``torch.cdist``'s output, that is one more output-sized buffer below
    ``_CDIST_TILE_ELEMS`` elements (64 MB in float32), and at most that many
    elements above it.
    """
    n, m = a.shape[-2], b.shape[-2]
    batch = tuple(torch.broadcast_shapes(a.shape[:-2], b.shape[:-2]))
    out = torch.empty(batch + (n, m), dtype=torch.result_type(a, b), device=a.device)
    per_row = max(1, m * int(np.prod(batch, dtype=np.int64)))
    rows = max(1, _CDIST_TILE_ELEMS // per_row)
    scratch = None
    for r0 in range(0, n, rows):
        r1 = min(n, r0 + rows)
        tile = out[..., r0:r1, :]
        for d in range(a.shape[-1]):
            ad, bd = a[..., r0:r1, None, d], b[..., None, :, d]
            if d == 0:
                torch.sub(ad, bd, out=tile)
                tile.abs_()
                if p != 1:
                    torch.nan_to_num_(tile, nan=0.0, posinf=float("inf"))
                continue
            if scratch is None:  # the first (full-size) tile's shape
                scratch = torch.empty_like(tile)
            s = scratch[..., : r1 - r0, :]  # the last tile can be shorter
            torch.sub(ad, bd, out=s)
            s.abs_()
            if p == 1:
                tile.add_(s)
            else:
                torch.fmax(tile, s, out=tile)
    return out


# PyTorch's CUDA eigh dispatch sends single float32 matrices of order <= 512 to
# cuSOLVER's Jacobi syevj and larger ones to syevd, which is faster and more
# accurate here. On an L4 (torch 2.6, CUDA 12.4), a centred RBF Gram matrix took
# 5.1 ms at n = 250 and 14.8 ms at n = 500, with relative eigenvalue error up to
# 1.8e-4 against float64; padded to n = 513 it took 4.2-4.6 ms, error ~3e-7.
# Below ~220 the plain call is faster. float64 has no such step. The cutoff is a
# torch heuristic, not checked at run time: on a torch upgrade, re-time float32
# CUDA eigh plain vs padded for n = 200-600 and adjust or drop these.
# On by default; CAUSALTS_EIGH_PAD=0 or set_eigh_padding(False) turns it off.
_PAD_ENV = "CAUSALTS_EIGH_PAD"
_pad_setting = None  # None: read the environment variable
_PAD_MIN = 220  # smallest order padded (break-even on the L4)
_PAD_MAX = 512  # largest float32 order torch sends to syevj (torch 2.6)
_PAD_TO = 513  # padded order


def set_eigh_padding(enabled):
    """Turn the CUDA float32 eigh padding on (``True``) or off (``False``);
    ``None`` returns to the ``CAUSALTS_EIGH_PAD`` environment variable (default
    on). Off restores torch's plain ``eigh`` for every matrix."""
    global _pad_setting
    _pad_setting = None if enabled is None else bool(enabled)


def eigh_padding_enabled():
    """Whether CUDA float32 eigh padding is on (the default)."""
    if _pad_setting is not None:
        return _pad_setting
    value = os.environ.get(_PAD_ENV, "").strip().lower()
    return value not in ("0", "false", "no", "off")


def _eigh_pad_applies(torch, a, force=False):
    """True when ``_padded_eigh`` replaces the plain solve of ``a``: a single
    square float32 CUDA matrix of order ``_PAD_MIN`` to ``_PAD_MAX``, not
    tracked by autograd. ``force`` skips only the device check (for tests on
    machines without CUDA)."""
    if not eigh_padding_enabled() or a.ndim != 2 or a.shape[0] != a.shape[1]:
        return False
    if not _PAD_MIN <= a.shape[0] <= _PAD_MAX or a.dtype != torch.float32:
        return False
    if a.requires_grad and torch.is_grad_enabled():
        # The pad block's repeated eigenvalue makes eigh's backward 0/0.
        return False
    if force:
        return True
    # The gain is cuSOLVER's (syevj for float32 order <= 512): skip padding on
    # ROCm builds, which also report "cuda", and when the user picked MAGMA.
    return (
        a.device.type == "cuda"
        and getattr(torch.version, "hip", None) is None
        and not _magma_preferred(torch)
    )


def _magma_preferred(torch):
    """True when torch is set to MAGMA for CUDA linear algebra."""
    try:
        lib = torch.backends.cuda.preferred_linalg_library()
    except Exception:  # very old or stripped torch builds
        return False
    return "magma" in str(lib).lower()


def _pad_matrix(torch, a):
    """``[[a, 0], [0, -c I]]`` of order ``_PAD_TO``, or ``None`` if ``c`` is not
    finite (NaN/Inf input or overflow: the caller then solves ``a`` as is).

    ``eigh`` reads only the lower triangle, so ``r`` is the max absolute row
    sum of the symmetric matrix that triangle defines, an upper bound on its
    spectral radius. ``c = 2r`` puts every pad eigenvalue at least ``r`` below
    ``a``'s smallest, half of the padded matrix's norm, so float32 rounding
    cannot reorder them, and scales with ``a`` (a fixed pad would swamp the
    eigenvalues of a small-norm matrix). ``a == 0`` gets ``c = 1``.
    """
    n = a.shape[0]
    low = torch.tril(a).abs()
    r = (low.sum(dim=0) + low.sum(dim=1) - low.diagonal()).max()
    c = torch.where(r > 0, 2 * r, torch.ones_like(r))
    if not bool(torch.isfinite(r) & torch.isfinite(c)):
        return None
    P = a.new_zeros((_PAD_TO, _PAD_TO))
    P[:n, :n] = a
    P.diagonal()[n:] = -c
    return P


_PAD_FAILED = object()  # _padded_eigh: the padded solve failed numerically


def _padded_eigh(torch, solver, a, vectors):
    """``solver(a)`` computed as ``solver`` of the padded matrix: the top
    ``n`` eigenvalues (ascending) and the first ``n`` rows of their vectors,
    in the column-major layout ``torch.linalg.eigh`` returns. ``None`` if
    ``_pad_matrix`` declines; ``_PAD_FAILED`` if the padded solve raises a
    ``torch.linalg`` numerical error (cuSOLVER can fail on the padded matrix
    where the plain one succeeds). Other errors propagate."""
    from ..utils.torch_linalg import is_linalg_failure

    P = _pad_matrix(torch, a)
    if P is None:
        return None
    k = _PAD_TO - a.shape[0]
    try:
        out = solver(P)
    except RuntimeError as err:
        if not is_linalg_failure(err):
            raise
        return _PAD_FAILED
    if not vectors:
        return out[k:].clone()
    w, V = out
    # same result type as the plain call (torch.return_types.linalg_eigh for
    # torch.linalg.eigh, so .eigenvalues / .eigenvectors keep working)
    return type(out)((w[k:].clone(), V[: a.shape[0], k:].mT.contiguous().mT))


def _eigh_maybe_padded(
    torch, solver, a, vectors, force=False, pad_solver=None, pad_fallback=None
):
    """``solver(a)``, via ``_padded_eigh`` when ``_eigh_pad_applies``.

    ``pad_solver`` (default ``solver``) solves the padded matrix. If that
    solve fails numerically, ``pad_fallback(a)`` runs (default ``solver``,
    i.e. the plain solve, as before padding). The ``*_safe`` methods pass the
    raw torch solver as ``pad_solver`` and a float64 solve of ``a`` as
    ``pad_fallback``: a matrix that defeated the padded float32 solve is
    solved at higher precision rather than by the less accurate plain float32
    path."""
    if _eigh_pad_applies(torch, a, force):
        out = _padded_eigh(torch, pad_solver or solver, a, vectors)
        if out is _PAD_FAILED:
            return (pad_fallback or solver)(a)
        if out is not None:
            return out
    return solver(a)


class TorchBackend(_BackendBase):
    """Torch implementation; each helper is the torch call the tests used."""

    name = "torch"
    cache_tag = ""

    def default_float(self):
        """``torch.get_default_dtype()``: what the tests' bare ``torch.tensor``,
        ``torch.eye`` etc. gave before the shim."""
        return self.torch.get_default_dtype()

    def __init__(self):
        import array_api_compat.torch as xp
        import torch

        self.xp = xp
        self.torch = torch

    # -- arrays ------------------------------------------------------------
    def asarray(self, x, dtype=None, device=None):
        if isinstance(x, np.ndarray) and any(s < 0 for s in x.strides):
            # torch cannot wrap a negative-stride view (e.g. ``data[::-1]``)
            x = np.ascontiguousarray(x)
        return self.torch.as_tensor(x, dtype=dtype, device=device)

    def to_numpy(self, a):
        if isinstance(a, self.torch.Tensor):
            return a.detach().cpu().numpy()
        return np.asarray(a)

    def to_device(self, a, device):
        return a.to(device)

    def to_float64(self, a):
        return a.double()

    def device_type(self, a):
        return a.device.type

    def device_of(self, a):
        return a.device

    def item(self, a):
        return a.item()

    # -- elementwise / reductions -----------------------------------------
    def einsum(self, subscripts, *operands):
        return self.torch.einsum(subscripts, *operands)

    def digamma(self, a):
        return self.torch.digamma(a)

    def erfinv(self, a):
        return self.torch.erfinv(a)

    # -- distances / statistics -------------------------------------------
    def pdist(self, x):
        return self.torch.nn.functional.pdist(x)

    def cdist(self, a, b, p=2):
        """``torch.cdist``; on CUDA, p=inf and single-column p=1 elementwise.

        ``torch.cdist`` has no fast kernel for p=1 or p=inf: its generic kernel
        took 98% of a CMIknn CUDA call (12.8 ms per 2000x2000 float32 matrix on
        an L4; 0.5 ms elementwise). See ``_cdist_columnwise``. CPU tensors keep
        torch's kernel (as fast with one column, faster with several), and so
        do p=2 (matmul-based) and multi-column p=1 (whose sum order differs).
        """
        d = a.shape[-1]
        if a.device.type == "cuda" and (
            (p == float("inf") and d > 0) or (p == 1 and d == 1)
        ):
            return _cdist_columnwise(self.torch, a, b, p)
        return self.torch.cdist(a, b, p=p)

    def cov(self, x):
        return self.torch.cov(x)

    def copy(self, a):
        return a.clone()

    def fill_diagonal_(self, a, value):
        return a.fill_diagonal_(value)

    def kthvalue(self, a, k, axis=-1):
        return a.kthvalue(k, dim=axis)[0]

    def topk_smallest(self, a, k, axis=-1):
        """``(values, indices)`` of the ``k`` smallest along ``axis``, ascending.

        Ties are broken by index (stable sort), as on NumPy. ``topk`` leaves the
        order among ties unspecified, and the CMIknn shuffle test draws from
        these neighbour sets: with rank-transformed data the max-norm distances
        tie often, and ``topk`` gave a different null than NumPy.
        """
        values, indices = self.torch.sort(a, dim=axis, stable=True)
        return (
            values.narrow(axis, 0, k).contiguous(),
            indices.narrow(axis, 0, k).contiguous(),
        )

    def topk_smallest_indices(self, a, k, axis=-1):
        return self.topk_smallest(a, k, axis)[1]

    def topk_smallest_values(self, a, k, axis=-1):
        return a.topk(k, dim=axis, largest=False)[0]

    def nextafter(self, a, b):
        return self.torch.nextafter(a, b)

    def sliding_windows(self, block, window):
        return block.unfold(0, window, 1).permute(0, 2, 1).contiguous()

    def triu_indices(self, n, offset=1, device=None):
        return self.torch.triu_indices(n, n, offset=offset, device=device)

    def norm(self, a):
        return self.torch.linalg.norm(a)

    @property
    def LinAlgError(self):
        return self.torch._C._LinAlgError

    def median_lower(self, a):
        return a.median()

    def trace(self, a):
        return self.torch.trace(a)

    def argsort(self, x, axis=-1):
        return self.torch.argsort(x, dim=axis)

    # -- linear algebra ----------------------------------------------------
    def lstsq(self, a, b):
        return self.torch.linalg.lstsq(a, b).solution

    def inv(self, a):
        return self.torch.linalg.inv(a)

    def solve(self, a, b):
        return self.torch.linalg.solve(a, b)

    def cholesky(self, a):
        return self.torch.linalg.cholesky(a)

    def solve_triangular_lower(self, L, b):
        return self.torch.linalg.solve_triangular(L, b, upper=False)

    def inv_ex(self, a):
        return self.torch.linalg.inv_ex(a)

    # The four eigensolvers pad float32 CUDA input of order 220-512 to 513
    # (``_eigh_maybe_padded``): same eigenpairs, faster and more accurate.
    def eigvalsh(self, a):
        torch = self.torch
        return _eigh_maybe_padded(torch, torch.linalg.eigvalsh, a, vectors=False)

    def eigh(self, a):
        torch = self.torch
        return _eigh_maybe_padded(torch, torch.linalg.eigh, a, vectors=True)

    def eigh_safe(self, a):
        """``torch_linalg.eigh`` (float64 retry on MKL's workspace error or a
        float32 non-convergence)."""
        from ..utils import torch_linalg

        torch = self.torch
        return _eigh_maybe_padded(
            torch,
            torch_linalg.eigh,
            a,
            vectors=True,
            pad_solver=torch.linalg.eigh,
            pad_fallback=torch_linalg.eigh_float64,
        )

    def eigvalsh_safe(self, a):
        """``torch_linalg.eigvalsh`` (float64 retry on MKL's workspace error or
        a float32 non-convergence)."""
        from ..utils import torch_linalg

        torch = self.torch
        return _eigh_maybe_padded(
            torch,
            torch_linalg.eigvalsh,
            a,
            vectors=False,
            pad_solver=torch.linalg.eigvalsh,
            pad_fallback=torch_linalg.eigvalsh_float64,
        )

    def pinv_hermitian(self, a, atol=None):
        if atol is None:
            return self.torch.linalg.pinv(a, hermitian=True)
        return self.torch.linalg.pinv(a, atol=atol, hermitian=True)

    def svdvals(self, a):
        return self.torch.linalg.svdvals(a)

    def diag(self, v):
        return self.torch.diag(v)

    def pinv_hermitian_safe(self, a):
        """``torch_linalg.pinv_hermitian`` (float64 retry on MKL's workspace error
        or a float32 non-convergence)."""
        from ..utils import torch_linalg

        return torch_linalg.pinv_hermitian(a)

    # -- random numbers ----------------------------------------------------
    def rng(self, seed=None, device="cpu", use_global=False, fresh=False):
        """Random stream; see ``TorchRNG``."""
        return TorchRNG(
            self.torch, seed, device=device, use_global=use_global, fresh=fresh
        )


class TorchRNG:
    """A ``torch.Generator`` (or torch's global RNG) with NumPy-style methods.

    ``seed=None`` leaves the generator unseeded (torch's fixed default seed).
    ``use_global=True`` with ``seed=None`` passes ``generator=None``, drawing
    from torch's global RNG. ``fresh=True`` with ``seed=None`` seeds a new
    generator from OS entropy (``Generator.seed()``).
    """

    def __init__(self, torch, seed=None, device="cpu", use_global=False, fresh=False):
        self._torch = torch
        if use_global and seed is None:
            self.gen = None
        else:
            self.gen = torch.Generator(device=device)
            if seed is not None:
                self.gen.manual_seed(int(seed))
            elif fresh:
                self.gen.seed()

    def __getstate__(self):
        # The torch module cannot be pickled; keep the generator's device and
        # state so a copy continues the same stream.
        if self.gen is None:
            return {"gen": None}
        return {"device": str(self.gen.device), "state": self.gen.get_state()}

    def __setstate__(self, state):
        import torch

        self._torch = torch
        if state.get("gen", True) is None:
            self.gen = None
            return
        self.gen = torch.Generator(device=state["device"])
        self.gen.set_state(state["state"])

    def _dev(self, device):
        # Only pass device= when the caller did, as the original calls did:
        # an omitted device follows torch's default device.
        return {} if device is None else {"device": device}

    def permutation(self, n, device=None):
        return self._torch.randperm(n, generator=self.gen, **self._dev(device))

    def randint(self, low, high, size, device=None):
        return self._torch.randint(
            low, high, tuple(size), generator=self.gen, **self._dev(device)
        )

    def normal(self, size, dtype=None, device=None):
        return self._torch.randn(
            tuple(size), generator=self.gen, dtype=dtype, **self._dev(device)
        )

    def uniform(self, size, dtype=None, device=None):
        return self._torch.rand(
            tuple(size), generator=self.gen, dtype=dtype, **self._dev(device)
        )


_NUMPY = NumpyBackend()
_TORCH = None
