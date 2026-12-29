# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Optional numba kernels for the NumPy backend's hot loops.

Each :class:`Kernel` wraps a builder ``build(prange) -> function`` and compiles
it lazily on first use. Kernels run in parallel by default
(``CAUSALTS_NUMBA_PARALLEL=0``, or :func:`set_parallel`, makes them serial).

Every call holds one process-wide lock, so calls from several threads wait for
each other: numba's ``workqueue`` threading layer aborts the process on
concurrent parallel kernels. Inside the lock the kernel uses at most the
smallest of ``NUMBA_NUM_THREADS``, ``OMP_NUM_THREADS`` (if set), the
threadpoolctl BLAS/OpenMP limits and ``torch.get_num_threads()`` (if torch is
imported) threads, set with ``numba.set_num_threads`` and restored afterwards.

Both builds are cached on disk, each under a name salted with the build mode and
a cache version: numba's cache does not key on the ``parallel`` flag, so without
the salt a cached build of one could be loaded as the other. Caching the serial
build too spares forked workers (which run it, see ``_after_fork_in_child``) and
``CAUSALTS_NUMBA_PARALLEL=0`` runs a compile in every process.

A kernel call returns ``False`` when numba is missing, cannot compile or fails,
after one warning; the caller then runs its plain NumPy/SciPy path. A cache
failure ("cannot cache function") recompiles without the cache first. Results do
not depend on the mode: each output element is computed by one iteration, with no
reduction across the parallel loop.
"""

import contextlib
import contextvars
import os
import sys
import threading
import time
import warnings

_ENV = "CAUSALTS_NUMBA_PARALLEL"
_parallel_setting = None  # None: read the environment variable
_warned = set()
_LOCK = threading.Lock()
# Thread count set by :func:`threads` (None: the default budget).
_THREADS = contextvars.ContextVar("causalts_numba_threads", default=None)
# Bump when the cache policy or a kernel's build changes (see Kernel._compile).
_CACHE_VERSION = 3


def set_parallel(enabled):
    """Force parallel (``True``) or serial (``False``) kernels; ``None`` returns
    to the ``CAUSALTS_NUMBA_PARALLEL`` environment variable (default parallel)."""
    global _parallel_setting
    _parallel_setting = None if enabled is None else bool(enabled)


@contextlib.contextmanager
def threads(n):
    """Run the kernels called inside on ``n`` threads.

    ``None`` keeps the default (:func:`thread_budget`); 1 runs the serial
    builds; ``n > 1`` uses up to ``n`` threads (at most
    ``NUMBA_NUM_THREADS``), whatever the budget, unless kernels are serial
    (``CAUSALTS_NUMBA_PARALLEL=0``, :func:`set_parallel`, or a child forked
    after a parallel run). Per thread and per asyncio task.
    """
    token = _THREADS.set(None if n is None else max(1, int(n)))
    try:
        yield
    finally:
        _THREADS.reset(token)


def parallel_enabled():
    """Whether kernels run in parallel (the default)."""
    if _parallel_setting is not None:
        return _parallel_setting
    value = os.environ.get(_ENV, "").strip().lower()
    return value not in ("0", "false", "no", "off")


def _warn_once(key, message):
    if key not in _warned:
        _warned.add(key)
        warnings.warn(message, RuntimeWarning, stacklevel=3)


_controller = None
_controller_modules = -1
_controller_time = float("-inf")
_REFRESH_SECONDS = 1.0


def _pool_limits():
    """Current threadpoolctl BLAS/OpenMP thread limits (see :func:`_pool_libs`)."""
    libs = _pool_libs()
    return [] if libs is None else [n for _, _, n in libs]


def pool_signature():
    """``((internal_api, filepath, num_threads), ...)`` for every BLAS/OpenMP
    library threadpoolctl controls, or ``None`` if threadpoolctl cannot tell. Cheap
    (see :func:`_pool_libs`); the residual cache keys on it, as a fit's floating
    point can depend on the thread counts."""
    return _pool_libs()


def _pool_libs():
    """Current threadpoolctl libraries and thread limits, ``None`` on failure.

    ``threadpool_info()`` rescans the loaded libraries (1.5-4 ms), too slow for
    every kernel call. One controller is kept and rebuilt when new modules have
    been imported or, for libraries loaded otherwise (``ctypes.CDLL``), when it
    is more than ``_REFRESH_SECONDS`` old. Reading its libraries' current limits
    is cheap and follows ``threadpool_limits`` on them at once.
    """
    global _controller, _controller_modules, _controller_time
    try:
        now = time.monotonic()
        if (
            _controller is None
            or _controller_modules != len(sys.modules)
            or now - _controller_time > _REFRESH_SECONDS
        ):
            from threadpoolctl import ThreadpoolController

            _controller = ThreadpoolController()
            _controller_modules = len(sys.modules)
            _controller_time = now
        return tuple(
            (
                str(getattr(lib, "internal_api", "")),
                str(getattr(lib, "filepath", "")),
                int(lib.num_threads),
            )
            for lib in _controller.lib_controllers
        )
    except Exception:  # noqa: BLE001 - optional
        return None


_ran_parallel = False  # a parallel kernel has run in this process
_numba_unusable = False  # forked while numba's compiler lock was held


def _after_fork_in_child():
    """A fork while another thread held ``_LOCK`` (compiling or running a
    kernel) would leave the child's copy locked forever: give the child a fresh
    lock and drop the per-process threadpoolctl state.

    A child forked after the parent ran a parallel kernel must not start the
    threading layer again: numba's ``omp`` layer (GNU OpenMP, the default on
    Linux without TBB) aborts the process there, which no ``except`` can catch.
    Such a child runs the serial builds, which give identical results, unless
    ``set_parallel`` chose otherwise.
    """
    global _LOCK, _controller, _controller_modules, _controller_time
    global _parallel_setting, _numba_unusable
    _LOCK = threading.Lock()
    _controller = None
    _controller_modules = -1
    _controller_time = float("-inf")
    # Our own parallel runs, or any other numba parallel code in the parent
    # (user @njit(parallel=True), another library's prange): numba records
    # the launch of its threading layer.
    launched = _ran_parallel
    try:
        par = sys.modules.get("numba.np.ufunc.parallel")
        launched = launched or bool(getattr(par, "_is_initialized", False))
    except Exception:  # noqa: BLE001 - numba internals moved
        pass
    if launched and _parallel_setting is None:
        _parallel_setting = False
    # numba compiles lazily under its own global compiler lock. If another
    # thread held it at the fork (compiling one of our kernels or anything
    # else), the child's copy stays locked forever and any compile hangs, so
    # this child skips numba and uses the plain NumPy/SciPy paths.
    compiler_lock = sys.modules.get("numba.core.compiler_lock")
    if compiler_lock is not None:
        try:
            inner = compiler_lock.global_compiler_lock._lock
            if inner.acquire(blocking=False):
                inner.release()
            else:
                _numba_unusable = True
        except Exception:  # noqa: BLE001 - numba internals moved: leave it on
            pass


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_in_child)


def thread_budget():
    """The smallest thread limit set for numba, OpenMP, BLAS or torch."""
    import numba

    limits = [int(numba.config.NUMBA_NUM_THREADS)]
    omp = os.environ.get("OMP_NUM_THREADS", "").strip()
    if omp.isdigit() and int(omp) > 0:
        limits.append(int(omp))
    limits += _pool_limits()
    torch = sys.modules.get("torch")
    if torch is not None:
        try:
            limits.append(int(torch.get_num_threads()))
        except Exception:  # noqa: BLE001
            pass
    return max(1, min(limits))


class Kernel:
    """A lazily compiled numba kernel with a plain-Python fallback signal.

    ``serial=True`` marks a kernel with no parallel loop (an inherently
    sequential scan): it always runs its serial build, so it never takes the
    launch lock or touches the threading layer.
    """

    def __init__(self, name, builder, serial=False):
        self.name = name
        self._builder = builder
        self._serial = bool(serial)
        self._compiled = {}  # parallel flag -> dispatcher, or None if failed
        self._cached = {}

    def _compile(self, parallel, cache):
        from numba import njit, prange

        fn = self._builder(prange)
        # numba keys its on-disk cache by qualified name and source line, not by
        # ``parallel``: salt the name with the build mode and a cache-policy
        # version, so neither the other mode's artifacts nor those written under
        # an earlier policy can be loaded.
        fn.__qualname__ = (
            f"{fn.__qualname__}__{'par' if parallel else 'ser'}_v{_CACHE_VERSION}"
        )
        return njit(cache=cache, parallel=parallel, error_model="numpy")(fn)

    def _get(self, parallel):
        if parallel in self._compiled:
            return self._compiled[parallel]
        disp = None
        try:
            import numba  # noqa: F401
        except ImportError:
            _warn_once(
                "missing",
                "numba is not installed; the NumPy-backend CI tests and distance "
                "correlation use their slower NumPy/SciPy paths",
            )
        except Exception as exc:  # noqa: BLE001 - e.g. a broken llvmlite (OSError)
            _warn_once(
                "broken",
                f"numba failed to import ({type(exc).__name__}: {exc}); the "
                "NumPy-backend CI tests and distance correlation use their slower "
                "NumPy/SciPy paths",
            )
        else:
            # Both modes are cached under salted names (see _compile); a cache
            # failure retries without it.
            for cache in (True, False):
                try:
                    disp = self._compile(parallel, cache)
                    self._cached[parallel] = cache
                    break
                except Exception as exc:  # noqa: BLE001 - e.g. cannot cache
                    err = exc
            if disp is None:
                self._fail(err)
        self._compiled[parallel] = disp
        return disp

    def _fail(self, exc):
        _warn_once(
            "fail",
            f"numba kernel {self.name!r} is unavailable "
            f"({type(exc).__name__}: {exc}); the NumPy-backend CI tests and "
            "distance correlation use their NumPy/SciPy paths where a kernel "
            "fails (warned once)",
        )

    @staticmethod
    def _run(disp, parallel, args):
        if not parallel:
            disp(*args)
            return
        import numba

        global _ran_parallel
        _ran_parallel = True
        before = numba.get_num_threads()
        n = _THREADS.get()
        if n is None:
            n = min(thread_budget(), before)
        numba.set_num_threads(min(n, int(numba.config.NUMBA_NUM_THREADS)))
        try:
            disp(*args)
        finally:
            numba.set_num_threads(before)

    def __call__(self, *args):
        """Run the kernel; ``False`` means the caller must use its fallback."""
        if _numba_unusable:
            _warn_once(
                "fork",
                "this process was forked while numba was compiling; its NumPy-"
                "backend CI tests and distance correlation use the plain "
                "NumPy/SciPy paths",
            )
            return False
        parallel = not self._serial and parallel_enabled() and _THREADS.get() != 1
        with _LOCK:
            disp = self._get(parallel)
            if disp is None:
                return False
            if parallel:  # the threading layer: one launch at a time
                try:
                    self._run(disp, parallel, args)
                    return True
                except Exception as exc:  # noqa: BLE001 - compile or cache failure
                    return self._recover(parallel, args, exc)
        # Serial builds never touch the threading layer, so threads may run them
        # concurrently; only a failure goes back under the lock.
        try:
            self._run(disp, parallel, args)
            return True
        except Exception as exc:  # noqa: BLE001 - compile or cache failure
            with _LOCK:
                return self._recover(parallel, args, exc)

    def _recover(self, parallel, args, exc):
        """After a failed run (caller holds ``_LOCK``): retry once without the
        disk cache, else disable this build and warn."""
        if self._cached.get(parallel):
            # A cache problem can surface only on the first dispatch.
            try:
                disp = self._compile(parallel, cache=False)
                self._cached[parallel] = False
                self._compiled[parallel] = disp
                self._run(disp, parallel, args)
                return True
            except Exception as exc2:  # noqa: BLE001
                exc = exc2
        self._compiled[parallel] = None
        self._fail(exc)
        return False


def float_kind(*arrays):
    """True if every array is float32 or float64 (the kernels' supported dtypes)."""
    import numpy as np

    return all(a.dtype in (np.float32, np.float64) for a in arrays)
