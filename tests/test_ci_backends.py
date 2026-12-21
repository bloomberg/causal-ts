# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""The numpy/torch backend shim and the CI tests ported to it."""

import os
import subprocess
import sys
import tempfile
import textwrap

import numpy as np
import pytest

from causalts.ci_tests import _backend
from causalts.ci_tests._backend import get_backend

# An empty working directory for `python -c` subprocesses: `-c` puts the cwd
# on sys.path, and `-P` (which drops it) needs Python 3.11.
_EMPTY_CWD = tempfile.mkdtemp(prefix="causalts-test-")


BACKENDS = ["torch", "numpy"]


@pytest.fixture(params=BACKENDS)
def backend(request):
    if request.param == "torch":
        pytest.importorskip("torch")
    return request.param


@pytest.fixture
def be(backend):
    return get_backend(backend)


# ---------------------------------------------------------------- shim helpers


def test_get_backend_auto_and_errors():
    # "auto" is NumPy on the CPU whether or not torch is installed
    assert get_backend("auto").name == "numpy"
    assert get_backend("auto", device="cpu").name == "numpy"
    assert get_backend("numpy", device="cpu").name == "numpy"
    with pytest.raises(ValueError, match="CPU only"):
        get_backend("numpy", device="cuda")
    with pytest.raises(ValueError, match="backend must be"):
        get_backend("jax")
    nb = get_backend("numpy")
    assert get_backend(nb) is nb


def test_backend_survives_copy_and_pickle(backend):
    """CI tests get deep-copied (causal-learn's PC) and pickled (multiprocessing)."""
    import copy
    import pickle

    from causalts.ci_tests.parcorr import ParCorr

    ci = ParCorr(_chain(T=50), device="cpu", backend=backend)
    for clone in (copy.deepcopy(ci), pickle.loads(pickle.dumps(ci))):
        assert clone._be is ci._be
        assert clone(0, 1, [2]) == ci(0, 1, [2])


@pytest.mark.parametrize("kind", ["seeded", "global"])
def test_rng_copies_continue_the_stream(be, kind):
    """A deep-copied or pickled stream draws what the original draws next."""
    import copy
    import pickle

    rng = be.rng(seed=11) if kind == "seeded" else be.rng(use_global=True)
    rng.normal((3,), dtype=be.xp.float64)
    for make in (copy.deepcopy, lambda r: pickle.loads(pickle.dumps(r))):
        clone = make(rng)
        if kind == "global":  # torch's global RNG / fresh NumPy entropy
            if be.name == "torch":  # the clone must still draw from the global RNG
                import torch

                torch.manual_seed(5)
                got = be.to_numpy(clone.permutation(9))
                torch.manual_seed(5)
                np.testing.assert_array_equal(got, torch.randperm(9).numpy())
            else:
                assert be.to_numpy(clone.permutation(5)).shape == (5,)
            continue
        np.testing.assert_array_equal(
            be.to_numpy(clone.normal((4,), dtype=be.xp.float64)),
            be.to_numpy(rng.normal((4,), dtype=be.xp.float64)),
        )
        np.testing.assert_array_equal(
            be.to_numpy(clone.permutation(9)), be.to_numpy(rng.permutation(9))
        )


@pytest.mark.parametrize("lead", [(), (2,)])
def test_lstsq_empty_rhs(be, lead):
    """An RHS with no columns gives an empty solution, as torch does."""
    a = be.asarray(np.ones(lead + (7, 3)), dtype=be.xp.float64)
    b = be.asarray(np.ones(lead + (7, 0)), dtype=be.xp.float64)
    assert tuple(be.lstsq(a, b).shape) == lead + (3, 0)


def test_asarray_roundtrip(be):
    a = np.arange(6, dtype=np.float64).reshape(2, 3)
    t = be.asarray(a, dtype=be.xp.float32)
    back = be.to_numpy(t)
    assert back.dtype == np.float32
    np.testing.assert_array_equal(back, a)


def test_lstsq_batched_matches_numpy(be):
    rng = np.random.default_rng(0)
    A = rng.standard_normal((3, 20, 4))
    b = rng.standard_normal((3, 20, 1))
    got = be.to_numpy(be.lstsq(be.asarray(A), be.asarray(b)))
    for i in range(3):
        ref = np.linalg.lstsq(A[i], b[i], rcond=None)[0]
        np.testing.assert_allclose(got[i], ref, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_lstsq_rank_deficient_matches_torch(dtype):
    """NumPy follows torch's CPU ``gelsy`` with an ``eps(dtype) * max(m, n)`` cutoff;
    ``np.linalg.lstsq`` keeps float32 near-collinear directions torch drops."""
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(4)
    A = rng.standard_normal((100, 4)).astype(dtype)
    A[:, 2] = A[:, 1] + 1e-6 * A[:, 0]  # collinear to working precision in float32
    A[:, 3] = A[:, 0]  # exactly collinear
    B = rng.standard_normal((100, 2)).astype(dtype)
    want = torch.linalg.lstsq(torch.as_tensor(A), torch.as_tensor(B)).solution.numpy()
    got = get_backend("numpy").lstsq(A, B)
    assert got.dtype == dtype
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-5)
    batched = get_backend("numpy").lstsq(np.stack([A, A]), np.stack([B, B]))
    np.testing.assert_allclose(batched[1], want, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_solve_matches_torch_and_raises_on_singular(dtype):
    """NumPy's single-matrix solve is getrf + getrs, as torch on CPU (bit-equal
    when both link the same LAPACK); singular input still raises."""
    torch = pytest.importorskip("torch")
    be = get_backend("numpy")
    rng = np.random.default_rng(5)
    A = rng.standard_normal((60, 60)).astype(dtype)
    A = A @ A.T / 60 + 0.1 * np.eye(60, dtype=dtype)
    for B in (rng.standard_normal(60), rng.standard_normal((60, 3))):
        B = B.astype(dtype)
        want = torch.linalg.solve(torch.as_tensor(A), torch.as_tensor(B)).numpy()
        got = be.solve(A, B)
        assert got.dtype == dtype and got.shape == B.shape
        np.testing.assert_allclose(
            got, want, rtol=1e-4 if dtype == np.float32 else 1e-10
        )
    with pytest.raises(be.LinAlgError):
        be.solve(np.ones((3, 3), dtype=dtype), np.eye(3, dtype=dtype))


def test_inv_ex_flags_singular_rows(be):
    good = np.array([[2.0, 0.5], [0.5, 1.0]])
    bad = np.zeros((2, 2))
    inv, info = be.inv_ex(be.asarray(np.stack([good, bad, good])))
    info = be.to_numpy(info)
    assert info[0] == 0 and info[2] == 0 and info[1] != 0
    np.testing.assert_allclose(be.to_numpy(inv)[0], np.linalg.inv(good))


def test_distances_match_scipy(be):
    from scipy.spatial.distance import cdist, pdist

    rng = np.random.default_rng(1)
    a = rng.standard_normal((7, 3))
    b = rng.standard_normal((5, 3))
    np.testing.assert_allclose(be.to_numpy(be.pdist(be.asarray(a))), pdist(a))
    np.testing.assert_allclose(
        be.to_numpy(be.cdist(be.asarray(a), be.asarray(b))), cdist(a, b), atol=1e-6
    )
    batched = be.to_numpy(be.cdist(be.asarray(a[None]), be.asarray(b[None])))
    np.testing.assert_allclose(batched[0], cdist(a, b), atol=1e-6)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_chebyshev_kernels_equal_scipy(dtype):
    """The CMIknn numba kernels give exactly the scipy-based values, ties included."""
    pytest.importorskip("numba")
    from scipy.spatial.distance import cdist

    from causalts.ci_tests import _chebyshev as cheb

    rng = np.random.default_rng(2)
    for T, D, k in [(2, 1, 1), (40, 3, 5), (120, 2, 120), (300, 4, 30)]:
        x = np.round(rng.standard_normal((T, D)), 1).astype(dtype)  # many ties
        x[:, -1] = rng.integers(0, 3, T)
        full = cdist(x, x, "chebyshev").astype(dtype)
        np.testing.assert_array_equal(cheb.cheb_matrix(x), full)
        off = full.copy()
        np.fill_diagonal(off, np.inf)
        eps = np.partition(off, k - 1, axis=1)[:, k - 1]
        np.testing.assert_array_equal(cheb.cheb_kth(x, k), eps)
        np.testing.assert_array_equal(
            cheb.cheb_count(x, eps, np.float32), (full <= eps[:, None]).sum(axis=1)
        )
        strata = cdist(x[:, :-1], x[:, :-1], "chebyshev").astype(dtype)
        strata[x[:, -1][:, None] != x[:, -1][None, :]] = np.inf
        np.testing.assert_array_equal(cheb.cheb_matrix(x, [D - 1]), strata)
        np.testing.assert_array_equal(
            cheb.cheb_count(x, eps, np.float32, [D - 1]),
            (strata <= eps[:, None]).sum(axis=1),
        )
    with pytest.raises(ValueError):
        cheb.cheb_kth(x, T + 1)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_msinf_knn_kernel_equals_the_matrix_path(dtype):
    """CMIknnMixed's per-row k-th neighbour kernel gives exactly the radii and
    neighbour counts of the T x T matrix path: ties, zero radii, singleton
    strata, fractional and integer k."""
    pytest.importorskip("numba")
    from causalts.ci_tests import _chebyshev as cheb
    from causalts.ci_tests import cmiknn_mixed as mixed

    def matrix_path(x, k, disc):
        be = get_backend("numpy")
        dists = cheb.cheb_matrix(x, disc)
        be.fill_diagonal_(dists, np.inf)
        others = np.isfinite(dists).sum(axis=1)
        if k < 1:
            k_frac = np.floor(k * (others + 1).astype(np.float64)).astype(np.int64)
            k_i = np.minimum(np.clip(k_frac, 1, None), others)
        else:
            k_i = np.clip(others, None, int(k))
        srt = np.sort(dists, axis=1)
        eps = srt[np.arange(len(x)), np.clip(k_i - 1, 0, None)]
        eps = np.where(k_i > 0, eps, np.zeros_like(eps))
        zero = (k_i > 0) & (eps == 0)
        return eps, np.where(zero, (dists == 0).sum(axis=1), k_i)

    rng = np.random.default_rng(3)
    for T, D, disc, k in [
        (2, 1, [], 1),
        (40, 3, [2], 0.2),
        (120, 2, [1], 5),
        (300, 4, [0, 3], 0.1),
        (60, 2, [0, 1], 0.5),  # all discrete: zero radii, k_i = ties
        (50, 2, [0], 0.3),  # singleton strata: k_i = 0
    ]:
        x = np.round(rng.standard_normal((T, D)), 1)
        for c in disc:
            x[:, c] = rng.integers(0, 3, T)
        if (T, D) == (50, 2):
            x[:, 0] = np.arange(T)
        x = x.astype(dtype)
        got = cheb.msinf_knn(x, k, disc)
        want = matrix_path(x, k, disc)
        assert got[0].dtype == want[0].dtype == dtype
        np.testing.assert_array_equal(got[0], want[0])
        np.testing.assert_array_equal(got[1], want[1])
        # and _msinf_knn takes the kernel path with the same result
        via = mixed._msinf_knn(x, k, disc)
        np.testing.assert_array_equal(via[0], want[0])
        np.testing.assert_array_equal(via[1], want[1])
    x[0, 0] = np.inf  # non-finite: left to the matrix path
    assert cheb.msinf_knn(x, 0.2, [1]) is None


@pytest.mark.parametrize(
    "k",
    [
        10**20,
        2**63,
        2**62 + 1,
        np.float64(1e20),
        np.inf,
        np.nan,
        -np.inf,
        -1e300,
        np.float32(0.3),
        np.float64(0.3),
        np.longdouble(0.3) - np.finfo(np.longdouble).eps,
        np.float16(0.3),
        0,
        -3,
        False,
        True,
        np.int64(7),
        7.9,
    ],
)
def test_msinf_knn_kernel_takes_k_as_the_matrix_path_does(k, monkeypatch):
    """Extreme and odd ``k``: the kernel path gives the matrix path's exact radii
    and counts, or raises the same exception (``int(inf)``, ``int(nan)``)."""
    pytest.importorskip("numba")
    from causalts.ci_tests import cmiknn_mixed as mixed

    T = 40
    x = np.column_stack([np.arange(T, dtype=np.float64), np.arange(T) % 2.0])
    disc = [1]

    def run():
        try:
            return mixed._msinf_knn(x, k, disc)
        except Exception as exc:  # noqa: BLE001 - compared below
            return type(exc)

    got = run()
    monkeypatch.setattr(mixed._cheb, "usable", lambda be, x: False)
    want = run()
    if isinstance(want, type):
        assert got is want
    else:
        np.testing.assert_array_equal(got[0], want[0])
        np.testing.assert_array_equal(got[1], want[1])
        assert got[1].dtype == want[1].dtype


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_numpy_eigh_works_in_the_input_precision_like_torch(dtype):
    """One matrix: SciPy ``evd`` in the input dtype (float32 stays float32, as in
    torch); eigenvalues and the reconstruction agree with torch to that precision."""
    torch = pytest.importorskip("torch")
    be = get_backend("numpy")
    rng = np.random.default_rng(7)
    tol = 1e-4 if dtype == np.float32 else 1e-10
    for n in (8, 60):
        A = rng.standard_normal((n, n)).astype(dtype)
        A = (A + A.T) / 2
        vals, vecs = be.eigh(A)
        assert vals.dtype == dtype and vecs.dtype == dtype
        want = torch.linalg.eigvalsh(torch.as_tensor(A)).numpy()
        scale = np.abs(want).max()
        np.testing.assert_allclose(vals, want, atol=tol * scale)
        np.testing.assert_allclose((vecs * vals) @ vecs.T, A, atol=tol * scale)
        only = be.eigvalsh(A)
        assert only.dtype == dtype
        np.testing.assert_allclose(only, want, atol=tol * scale)
    batch = np.stack([A, A])  # batches stay on np.linalg
    np.testing.assert_array_equal(be.eigvalsh(batch), np.linalg.eigvalsh(batch))


@pytest.fixture
def fresh_kernels(monkeypatch):
    """Call to recompile every numba kernel from scratch and reset the one-time
    warnings (the kernels compile once, on first use)."""
    from causalts.ci_tests import _chebyshev, _numba, dfcit, kci
    from causalts.ci_tests.cmiknn import CMIknn

    def fresh():
        monkeypatch.setattr(_numba, "_warned", set())
        # CMIknn's counts through the Chebyshev kernels, not cmiknn's fused one
        monkeypatch.setattr(CMIknn, "_use_fused_counts", False)
        for mod, attr in [
            (_chebyshev, "_MATRIX"),
            (_chebyshev, "_KTH"),
            (_chebyshev, "_COUNT"),
            (_chebyshev, "_MSINF_KNN"),
            (dfcit, "_PERM_STAT"),
            (kci, "_RBF_1D"),
            (kci, "_COLSUM"),
            (kci, "_CENTER"),
            (kci, "_TRACE"),
            (kci, "_SYM"),
        ]:
            old = getattr(mod, attr)
            monkeypatch.setattr(mod, attr, _numba.Kernel(old.name, old._builder))

    return fresh


def _kernel_outputs():
    """CMIknn, CMIknnMixed, DFCIT, KCI and SplitKCI on the NumPy backend."""
    from causalts.ci_tests.cmiknn import CMIknn
    from causalts.ci_tests.cmiknn_mixed import CMIknnMixed
    from causalts.ci_tests.dfcit import DFCIT
    from causalts.ci_tests.kci import KCI
    from causalts.ci_tests.splitkci import SplitKCI

    rng = np.random.default_rng(6)
    X = rng.standard_normal((80, 4))
    X[:, 1] += X[:, 0]
    X[:, 3] = X[:, 3] > 0
    specs = [
        (CMIknn, {"sig_samples": 20}),
        (CMIknnMixed, {"sig_samples": 20, "discrete_cols": [3]}),
        (DFCIT, {"n_perm": 60}),
        (KCI, {}),
        (SplitKCI, {}),
    ]
    return [
        tuple(float(v) for v in cls(X, device="cpu", backend="numpy", **kw)(0, 1, [2]))
        for cls, kw in specs
    ]


def test_numba_kernels_fall_back_without_numba(fresh_kernels, monkeypatch):
    """With numba missing every kernel reports failure once, with one warning,
    and the tests give the same results through the NumPy/SciPy paths."""
    pytest.importorskip("numba")
    want = _kernel_outputs()
    fresh_kernels()
    monkeypatch.setitem(sys.modules, "numba", None)
    with pytest.warns(RuntimeWarning, match="numba is not installed") as rec:
        got = _kernel_outputs()
    assert got == want
    assert sum("numba is not installed" in str(w.message) for w in rec) == 1


@pytest.mark.parametrize("where", ["decorate", "dispatch"])
def test_numba_kernels_survive_cache_failures(fresh_kernels, monkeypatch, where):
    """``cannot cache function`` (no writable cache) at decoration or on the first
    call: the kernels recompile without the cache and give the same results."""
    numba = pytest.importorskip("numba")
    want = _kernel_outputs()
    fresh_kernels()
    real = numba.njit

    def njit(*args, cache=False, **kw):
        if not cache:
            return real(*args, **kw)
        if where == "decorate":
            raise RuntimeError("cannot cache function 'kernel': no locator available")

        def wrap(fn):
            def first_call(*a):
                raise RuntimeError("cannot cache function 'kernel'")

            return first_call

        return wrap

    monkeypatch.setattr(numba, "njit", njit)
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)  # no fallback warning
        got = _kernel_outputs()
    assert got == want


def test_numba_kernel_failure_warns_once_and_falls_back(fresh_kernels, monkeypatch):
    numba = pytest.importorskip("numba")
    want = _kernel_outputs()
    fresh_kernels()

    def njit(*args, **kw):
        raise TypeError("unsupported")

    monkeypatch.setattr(numba, "njit", njit)
    with pytest.warns(RuntimeWarning, match="numba kernel 'chebyshev_kth'") as rec:
        got = _kernel_outputs()
    assert got == want
    assert sum("numba kernel" in str(w.message) for w in rec) == 1


def _run_python(code, **env_extra):
    env = {k: v for k, v in os.environ.items() if k != "CAUSALTS_NUMBA_PARALLEL"}
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env["PYTHONPATH"] = root + os.pathsep + env.get("PYTHONPATH", "")
    env.update(env_extra)
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        env=env,
        capture_output=True,
        text=True,
        cwd=_EMPTY_CWD,
    )


def test_numba_thread_budget_sees_pools_loaded_later(monkeypatch):
    """Limits on known pools apply at once; a pool loaded without a new module
    (``ctypes.CDLL``) is seen once the cached controller is older than
    ``_REFRESH_SECONDS``."""
    threadpoolctl = pytest.importorskip("threadpoolctl")
    from causalts.ci_tests import _numba

    class Lib:
        def __init__(self, n):
            self.num_threads = n

    libs = [Lib(10)]

    class Controller:
        def __init__(self):
            self.lib_controllers = list(libs)

    clock = [100.0]
    monkeypatch.setattr(threadpoolctl, "ThreadpoolController", Controller)
    monkeypatch.setattr(_numba.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(_numba, "_controller", None)
    assert _numba._pool_limits() == [10]
    libs[0].num_threads = 3  # threadpool_limits on a known pool
    assert _numba._pool_limits() == [3]
    libs.append(Lib(1))  # a new OpenMP runtime loaded through ctypes
    clock[0] += 0.5
    assert _numba._pool_limits() == [3]  # within the refresh interval
    clock[0] += _numba._REFRESH_SECONDS
    assert _numba._pool_limits() == [3, 1]


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
def test_numba_kernel_in_a_child_forked_while_the_lock_is_held():
    """A fork while another thread holds the kernel lock must not leave the child
    blocked forever on its first kernel call."""
    pytest.importorskip("numba")
    out = _run_python(
        """
        import os, threading, time, warnings
        import numpy as np
        warnings.filterwarnings("ignore", category=DeprecationWarning)  # fork + threads
        from causalts.ci_tests import _chebyshev as cheb, _numba
        x = np.random.default_rng(0).standard_normal((50, 2))
        want = cheb.cheb_kth(x, 3)  # compiled in the parent
        held, release = threading.Event(), threading.Event()
        def hold():
            with _numba._LOCK:
                held.set()
                release.wait()
        t = threading.Thread(target=hold)
        t.start()
        held.wait()
        pid = os.fork()
        if pid == 0:
            ok = np.array_equal(cheb.cheb_kth(x, 3), want)
            os._exit(0 if ok else 3)
        release.set()
        t.join()
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            done, status = os.waitpid(pid, os.WNOHANG)
            if done:
                print("child", os.waitstatus_to_exitcode(status))
                break
            time.sleep(0.05)
        else:
            os.kill(pid, 9)
            print("child hung")
        """
    )
    assert out.returncode == 0, out.stderr[-2000:]
    assert "child 0" in out.stdout, out.stdout + out.stderr[-2000:]


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
def test_child_forked_after_a_parallel_kernel_runs_serial():
    """GNU OpenMP (numba's omp layer on Linux) aborts a forked child that reuses
    it, so a child forked after a parallel run switches to the serial builds,
    which give the same result; an explicit set_parallel choice is kept."""
    pytest.importorskip("numba")
    out = _run_python(
        """
        import os, warnings
        import numpy as np
        warnings.filterwarnings("ignore", category=DeprecationWarning)
        from causalts.ci_tests import _chebyshev as cheb, _numba
        x = np.random.default_rng(0).standard_normal((50, 2))
        assert _numba.parallel_enabled()
        want = cheb.cheb_kth(x, 3)  # runs the parallel build in the parent
        for forced in (None, True):
            _numba.set_parallel(forced)
            pid = os.fork()
            if pid == 0:
                expect_parallel = forced is True
                ok = _numba.parallel_enabled() == expect_parallel
                if not expect_parallel:  # don't touch OpenMP in a forked child
                    ok = ok and np.array_equal(cheb.cheb_kth(x, 3), want)
                os._exit(0 if ok else 3)
            _, status = os.waitpid(pid, 0)
            print("child", forced, os.waitstatus_to_exitcode(status))
        _numba.set_parallel(None)
        assert _numba.parallel_enabled()  # the parent is unaffected
        """
    )
    assert out.returncode == 0, out.stderr[-2000:]
    assert "child None 0" in out.stdout and "child True 0" in out.stdout, (
        out.stdout + out.stderr[-2000:]
    )


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
def test_child_forked_while_numba_compiles_uses_the_fallback():
    """numba's own global compiler lock, held by another thread at the fork, stays
    locked in the child: the child must skip numba (scipy path), not hang."""
    pytest.importorskip("numba")
    out = _run_python(
        """
        import os, signal, threading, warnings
        import numpy as np
        warnings.filterwarnings("ignore", category=DeprecationWarning)
        from numba.core.compiler_lock import global_compiler_lock
        from causalts.ci_tests import _chebyshev as cheb, _numba
        _numba.set_parallel(False)
        ready, release = threading.Event(), threading.Event()
        def hold():
            with global_compiler_lock:
                ready.set()
                release.wait()
        t = threading.Thread(target=hold)
        t.start()
        ready.wait()
        pid = os.fork()
        if pid == 0:
            signal.alarm(30)  # a hang ends the child with SIGALRM
            warnings.simplefilter("ignore")
            r = cheb.cheb_kth(np.arange(20.0)[:, None], 3)
            os._exit(0 if r is None else 3)  # None: callers keep the scipy path
        release.set()
        t.join()
        _, status = os.waitpid(pid, 0)
        print("child", os.waitstatus_to_exitcode(status))
        """
    )
    assert out.returncode == 0, out.stderr[-2000:]
    assert "child 0" in out.stdout, out.stdout + out.stderr[-2000:]


def test_numba_kernels_load_from_the_disk_cache_in_a_new_process(tmp_path):
    """Every kernel hits the on-disk cache in a second process and writes no new
    cache files (a closure over a fresh dispatcher would miss every time)."""
    pytest.importorskip("numba")
    code = """
        import gc
        import numpy as np
        from causalts.ci_tests import _numba
        from causalts.ci_tests.cmiknn import CMIknn
        from causalts.ci_tests.dfcit import DFCIT
        from causalts.ci_tests.kci import KCI
        d = np.random.default_rng(0).standard_normal((120, 4))
        CMIknn._use_fused_counts = False  # through the Chebyshev kernels
        KCI(d, backend="numpy")(0, 1)
        DFCIT(d, backend="numpy")(0, 1, [2])
        CMIknn(d, backend="numpy")(0, 1, [2])
        stats = {}
        for o in gc.get_objects():
            if isinstance(o, _numba.Kernel):
                for disp in o._compiled.values():
                    if disp is not None:
                        s = disp.stats
                        stats[o.name] = (sum(s.cache_hits.values()), sum(s.cache_misses.values()))
        print(sorted(stats.items()))
        """
    env = {"NUMBA_CACHE_DIR": str(tmp_path / "cache")}
    first = _run_python(code, **env)
    n_files = len(list((tmp_path / "cache").rglob("*.nbc")))
    second = _run_python(code, **env)
    assert first.returncode == 0 and second.returncode == 0, second.stderr[-2000:]
    stats = eval(second.stdout.strip().splitlines()[-1])
    names = {name for name, _ in stats}
    assert {"chebyshev_kth", "chebyshev_count", "dfcit_perm_stat", "rbf_1d"} <= names
    assert all(hits >= 1 and misses == 0 for _, (hits, misses) in stats), stats
    assert len(list((tmp_path / "cache").rglob("*.nbc"))) == n_files


def test_broken_numba_import_falls_back():
    """An installed numba that raises on import (e.g. llvmlite's OSError) gives the
    plain NumPy path with one warning, not a crash."""
    out = _run_python(
        """
        import importlib.abc, sys, warnings
        class BrokenNumba(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "numba" or fullname.startswith("numba."):
                    raise OSError("libllvmlite cannot load")
        sys.meta_path.insert(0, BrokenNumba())
        import numpy as np
        from causalts.ci_tests.kci import KCI
        data = np.random.default_rng(0).normal(size=(60, 3))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            p = KCI(data, backend="numpy")(0, 1)[0]
        assert 0.0 <= float(p) <= 1.0
        assert any("numba failed to import" in str(w.message) for w in caught), [
            str(w.message) for w in caught
        ]
        print("ok")
        """
    )
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip().endswith("ok"), out.stdout + out.stderr[-2000:]


def test_numba_kernels_are_safe_from_concurrent_threads():
    """Parallel by default; 32 concurrent calls from a thread pool wait on the
    kernel lock instead of aborting the process (numba's workqueue layer aborts on
    concurrent parallel kernels)."""
    pytest.importorskip("numba")
    out = _run_python(
        """
        import numpy as np
        from concurrent.futures import ThreadPoolExecutor
        from causalts.ci_tests import _chebyshev as cheb
        from causalts.ci_tests._numba import parallel_enabled
        assert parallel_enabled()
        x = np.random.default_rng(0).standard_normal((400, 3))
        want = cheb.cheb_kth(x, 5)
        with ThreadPoolExecutor(8) as pool:
            outs = list(pool.map(lambda _: cheb.cheb_kth(x, 5), range(32)))
        assert all(np.array_equal(o, want) for o in outs)
        print("ok")
        """
    )
    assert out.returncode == 0 and "ok" in out.stdout, out.stderr[-2000:]


def test_numba_parallel_by_default_with_an_opt_out(monkeypatch):
    from causalts.ci_tests import _numba

    monkeypatch.delenv("CAUSALTS_NUMBA_PARALLEL", raising=False)
    assert _numba.parallel_enabled()
    monkeypatch.setenv("CAUSALTS_NUMBA_PARALLEL", "0")
    assert not _numba.parallel_enabled()
    _numba.set_parallel(True)
    try:
        assert _numba.parallel_enabled()
    finally:
        _numba.set_parallel(None)


@pytest.mark.filterwarnings("ignore:Cannot cache")
def test_numba_thread_budget_applies_inside_the_call_and_is_restored(monkeypatch):
    numba = pytest.importorskip("numba")
    from causalts.ci_tests import _numba

    def build(prange):
        from numba import get_num_threads

        def kernel(out):
            for i in prange(out.shape[0]):
                out[i] = get_num_threads()

        return kernel

    k = _numba.Kernel("threads_probe", build)
    before = numba.get_num_threads()
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    out = np.zeros(4, dtype=np.int64)
    assert k(out) and (out == 1).all()
    assert numba.get_num_threads() == before
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    assert _numba.thread_budget() <= 2
    monkeypatch.delenv("OMP_NUM_THREADS")
    threadpoolctl = pytest.importorskip("threadpoolctl")
    if threadpoolctl.threadpool_info():
        with threadpoolctl.threadpool_limits(1):
            assert _numba.thread_budget() == 1
    torch = pytest.importorskip("torch")
    tbefore = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        assert _numba.thread_budget() == 1
    finally:
        torch.set_num_threads(tbefore)


def test_numba_parallel_and_serial_outputs_are_identical(fresh_kernels):
    """No reduction crosses the parallel loop (DFCIT adds its fixed row blocks in
    order afterwards), so DFCIT's means, the CMIknn counts and every test result
    are the same either way."""
    pytest.importorskip("numba")
    from causalts.ci_tests import _chebyshev as cheb
    from causalts.ci_tests import _numba
    from causalts.ci_tests.dfcit import _perm_stats

    be = get_backend("numpy")
    rng = np.random.default_rng(9)
    uu = rng.random((150, 150)).astype(np.float32)
    perms = np.stack([rng.permutation(150) for _ in range(20)])
    fixed = rng.random(150 * 150).astype(np.float32)
    x = np.round(rng.standard_normal((300, 3)), 1)
    outs = {}
    for parallel in (True, False):
        fresh_kernels()
        _numba.set_parallel(parallel)
        try:
            eps = cheb.cheb_kth(x, 7)
            outs[parallel] = (
                _perm_stats(be, uu, perms, fixed),
                eps,
                cheb.cheb_count(x, eps, np.float32),
                cheb.cheb_matrix(x, [2]),
                _kernel_outputs(),
            )
        finally:
            _numba.set_parallel(None)
    for a, b in zip(outs[True], outs[False]):
        if isinstance(a, list):
            assert a == b
        else:
            np.testing.assert_array_equal(a, b)


def test_numba_cache_keeps_parallel_and_serial_builds_apart(tmp_path):
    """numba's cache ignores ``parallel``; each build is cached under a name salted
    with its mode, so a later process reuses each build's own artifact, never the
    other's, nor one cached under the earlier unsalted serial policy."""
    pytest.importorskip("numba")
    # numba caches only functions defined in a source file
    (tmp_path / "probe_mod.py").write_text(
        "def build(prange):\n"
        "    def kernel(a, out):\n"
        "        for i in prange(a.shape[0]):\n"
        "            out[i] = 2 * a[i]\n"
        "    return kernel\n"
    )
    code = f"""
        import sys
        sys.path.insert(0, {str(tmp_path)!r})
        import numpy as np
        from causalts.ci_tests import _numba
        from probe_mod import build
        hits = {{}}
        for parallel in (False, True):
            _numba.set_parallel(parallel)
            k = _numba.Kernel("cache_probe", build)
            a = np.arange(5.0); out = np.empty(5)
            assert k(a, out) and (out == 2 * a).all()
            d = k._compiled[parallel]
            hits[parallel] = (sum(d.stats.cache_hits.values()), d.targetoptions.get("parallel"))
        print(hits)
        """
    env = {"NUMBA_CACHE_DIR": str(tmp_path / "cache")}
    # Seed the cache as the earlier policy did: the unsalted serial build.
    seed = _run_python(
        f"""
        import sys
        sys.path.insert(0, {str(tmp_path)!r})
        import numpy as np
        from numba import njit, prange
        from probe_mod import build
        d = njit(cache=True, parallel=False)(build(prange))
        d(np.arange(5.0), np.empty(5))
        print("seeded", sum(d.stats.cache_misses.values()))
        """,
        **env,
    )
    assert "seeded 1" in seed.stdout, seed.stdout + seed.stderr[-2000:]
    first = _run_python(code, **env)
    second = _run_python(code, **env)
    assert first.returncode == 0, first.stderr[-2000:]
    assert second.returncode == 0, second.stderr[-2000:]
    # the old unsalted serial artifact is loaded as neither new build
    assert "False: (0, False), True: (0, True)" in first.stdout, first.stdout
    # a later process gets one hit per build, each from its own salted entry
    assert "False: (1, False), True: (1, True)" in second.stdout, second.stdout


@pytest.mark.parametrize(
    "values",
    [[3.0, 1.0, 2.0, 4.0], [5.0, np.nan, 1.0], [np.nan, np.nan, 2.0, 7.0, 1.0], []],
)
def test_median_lower_matches_torch_including_nan(be, values):
    """``torch.median``: the lower middle value, and NaN as soon as any is NaN or
    the array is empty."""
    a = np.asarray(values, dtype=np.float32)
    got = float(be.to_numpy(be.median_lower(be.asarray(a, dtype=be.xp.float32))))
    if a.size == 0 or np.isnan(a).any():
        assert np.isnan(got)
    else:
        assert got == np.sort(a)[(a.size - 1) // 2]


def test_numba_fast_paths_only_take_float32_and_float64():
    from causalts.ci_tests import _chebyshev, kci

    be = get_backend("numpy")
    assert not _chebyshev.usable(be, np.array([[0], [255]], dtype=np.uint8))
    assert _chebyshev.usable(be, np.zeros((3, 2), dtype=np.float32))
    x16 = np.random.default_rng(0).standard_normal((50, 1)).astype(np.float16)
    assert kci._rbf_1d_numpy(x16[:, 0], -2.0) is None
    K = kci.rbf_kernel_gpu(x16, 0.5)  # previous path, no error
    assert K.dtype == np.float16 and K.shape == (50, 50)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("width", ["empirical", "median", 0.5])
def test_kci_rbf_numba_path_equals_numpy_formula(dtype, width):
    """KCI's one-column numba RBF reproduces ``exp(-w * cdist**2)`` exactly."""
    pytest.importorskip("numba")
    from causalts.ci_tests import kci

    be = get_backend("numpy")
    x = np.random.default_rng(3).standard_normal((300, 1)).astype(dtype)
    got = kci.rbf_kernel_gpu(x, width)
    w = {"empirical": 0.7, 0.5: 0.5}.get(width)
    if w is None:
        d = be.pdist(x)
        w = np.sqrt(np.asarray(1, dtype=np.float32)) * be.median_lower(d[d > 0])
    want = np.exp(-(1.0 / w**2) * be.cdist(x, x) ** 2)
    assert got.dtype == want.dtype
    np.testing.assert_array_equal(got, want)


def test_pinv_hermitian_cutoffs(be):
    rng = np.random.default_rng(2)
    v = rng.standard_normal((4, 2))
    a = v @ v.T  # rank 2
    ref = np.linalg.pinv(a, hermitian=True, rcond=1e-10)
    for atol in (None, 1e-8):
        got = be.to_numpy(be.pinv_hermitian(be.asarray(a), atol=atol))
        np.testing.assert_allclose(got, ref, atol=1e-10)
    sv = be.to_numpy(be.svdvals(be.asarray(v)))
    np.testing.assert_allclose(sv, np.linalg.svd(v, compute_uv=False))


def test_special_functions(be):
    from scipy import special

    x = np.array([0.5, 1.0, 3.0])
    np.testing.assert_allclose(
        be.to_numpy(be.digamma(be.asarray(x))), special.digamma(x), rtol=1e-12
    )
    u = np.array([-0.5, 0.0, 0.9])
    np.testing.assert_allclose(
        be.to_numpy(be.erfinv(be.asarray(u))), special.erfinv(u), rtol=1e-10
    )


def test_rng_is_reproducible(be):
    a = be.rng(seed=3)
    b = be.rng(seed=3)
    np.testing.assert_array_equal(
        be.to_numpy(a.permutation(10)), be.to_numpy(b.permutation(10))
    )
    assert sorted(be.to_numpy(a.permutation(10)).tolist()) == list(range(10))
    r = be.to_numpy(a.randint(0, 2, (4, 5)))
    assert r.shape == (4, 5) and set(np.unique(r)) <= {0, 1}
    assert be.to_numpy(a.normal((3, 2), dtype=be.xp.float64)).shape == (3, 2)
    u = be.to_numpy(a.uniform((100,), dtype=be.xp.float64))
    assert ((u >= 0) & (u < 1)).all()


def test_numpy_rng_keeps_a_dtype_instance():
    """An ``np.dtype`` instance (e.g. ``x.dtype``) is kept, not replaced by the
    float32 default: it is falsy on NumPy 1.x, so ``dtype or float32`` lost it."""
    rng = get_backend("numpy").rng(seed=0)
    for draw in (rng.normal, rng.uniform):
        assert draw((3,), dtype=np.dtype("float64")).dtype == np.float64
        assert draw((3,)).dtype == np.float32


# ---------------------------------------------------------------- parity


def _chain(T=300, d=6, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((T, d))
    X[:, 2] += 0.8 * X[:, 0]
    X[:, 1] += 0.7 * X[:, 2]
    return X


@pytest.mark.parametrize("method", ["precision", "ols"])
def test_parcorr_numpy_matches_torch(method):
    pytest.importorskip("torch")
    from causalts.ci_tests.parcorr import ParCorr

    data = _chain()
    tests = [(0, 1, []), (0, 1, [2]), (0, 3, [1, 2]), (3, 4, [0, 1, 2])]
    out = {}
    for b in BACKENDS:
        ci = ParCorr(data, device="cpu", method=method, backend=b)
        assert ci.backend_name == b
        out[b] = [ci(X, Y, Z) for X, Y, Z in tests]
        out[b + "-batch"] = ParCorr(
            data, device="cpu", method=method, backend=b
        ).batch_test(list(tests))
    # precision is float64 throughout; the OLS path runs in float32
    tol = 1e-12 if method == "precision" else 1e-6
    for key in ("", "-batch"):
        np.testing.assert_allclose(
            np.array(out["numpy" + key]), np.array(out["torch" + key]), atol=tol
        )


@pytest.mark.parametrize("method", ["precision", "ols"])
def test_parcorr_batch_accepts_any_iterable_conditioning_set(be, method):
    """``batch_test`` takes sets and tuples for the conditioning set, as before the
    port; the result equals the list form."""
    from causalts.ci_tests.parcorr import ParCorr

    data = _chain()
    as_list = [(0, 3, [1, 2]), (3, 4, [0, 1, 2])]
    as_other = [(0, 3, {2, 1}), (3, 4, (2, 0, 1))]
    want = ParCorr(data, method=method, backend=be.name).batch_test(as_list)
    got = ParCorr(data, method=method, backend=be.name).batch_test(as_other)
    # precision sorts Z (exact); float32 OLS depends on column order at ~1e-8
    tol = dict(rtol=1e-12) if method == "precision" else dict(atol=1e-6)
    np.testing.assert_allclose(np.array(got), np.array(want), **tol)


def _index_kinds():
    kinds = ["numpy-int"]
    try:
        import torch
    except Exception:  # noqa: BLE001
        return kinds
    kinds.append("torch-cpu")
    if torch.backends.mps.is_available():
        kinds.append("torch-mps")
    return kinds


@pytest.mark.parametrize("kind", _index_kinds())
@pytest.mark.parametrize("method", ["precision", "ols"])
def test_parcorr_batch_accepts_numpy_and_torch_indices(be, method, kind):
    """numpy-int indices and a torch-tensor conditioning set (on any device) work
    in ``batch_test``, as on origin/main (0-d tensor X/Y fail there too)."""
    from causalts.ci_tests.parcorr import ParCorr

    data = _chain()
    want = ParCorr(data, method=method, backend=be.name).batch_test([(0, 3, [1, 2])])
    if kind == "numpy-int":
        x, y, z = np.int64(0), np.int64(3), np.array([1, 2])
    else:
        import torch

        x, y, z = 0, 3, torch.tensor([1, 2], device=kind.split("-")[1])
    got = ParCorr(data, method=method, backend=be.name).batch_test([(x, y, z)])
    rtol = 1e-12
    if be.name == "torch" and method == "ols":
        from tests._lstsq_probe import lstsq_rtol

        # where torch's CPU lstsq does not repeat itself, 200 calls moved rho
        # by 3.0e-7 and p by 4.0e-8 (relative)
        rtol = max(rtol, lstsq_rtol(3e-6))
    np.testing.assert_allclose(np.array(got), np.array(want), rtol=rtol)


def _collinear_cases():
    rng = np.random.default_rng(8)
    x, e, z = rng.normal(size=(3, 100))
    yield "codex", np.column_stack([x, x + 0.2 * e, z, z + 1e-6 * x]), (0, 1, [2, 3])
    rng = np.random.default_rng(9)
    a, b, c, d = rng.normal(size=(4, 150))
    yield "dup", np.column_stack([a, a + 0.3 * b, c, c.copy(), d]), (0, 1, [2, 3, 4])
    yield "near", np.column_stack([a, a + 0.3 * b, c, c + 1e-4 * d, d]), (0, 1, [2, 3])
    yield "sum", np.column_stack([a, a + 0.5 * b, c, d, c + d]), (0, 1, [2, 3, 4])


@pytest.mark.parametrize("method", ["precision", "ols"])
@pytest.mark.parametrize("path", ["scalar", "batch"])
def test_parcorr_near_collinear_conditioning_matches_torch(method, path):
    """Conditioning sets collinear to float32 precision (the precision path
    declines them): the float64 OLS fallback, and method="ols", agree with
    PartialCorr on both backends. PartialCorr (a removed copy of tigramite's
    ParCorr) is frozen in golden/legacy_ci_parity.json, recorded before its
    removal."""
    pytest.importorskip("torch")
    import json
    from pathlib import Path

    from causalts.ci_tests.parcorr import ParCorr

    golden = Path(__file__).parent / "golden" / "legacy_ci_parity.json"
    refs = json.loads(golden.read_text())["parcorr_collinear"]
    for name, data, (X, Y, Z) in _collinear_cases():
        ref = refs[name]
        for b in BACKENDS:
            ci = ParCorr(data, device="cpu", method=method, backend=b)
            p, rho = ci(X, Y, Z) if path == "scalar" else ci.batch_test([(X, Y, Z)])[0]
            if name == "codex":
                # X = 1e6 * (Z[1] - Z[0]) lies in the span of Z, so X is
                # independent of Y given Z and every float64 rho is rounding
                # (PartialCorr's is -2e-3); float32 kept rho = 0.98 (p 3e-72)
                assert abs(rho) < 0.5 and p > 1e-6, (b, p, rho)
                continue
            np.testing.assert_allclose(rho, ref[1], rtol=1e-8, err_msg=b)
            np.testing.assert_allclose(p, ref[0], rtol=1e-4, err_msg=b)


def test_gcmi_numpy_matches_torch():
    """Normal scores are float32, so agreement is to float32 rounding."""
    pytest.importorskip("torch")
    from causalts.ci_tests.gcmi import GCMI

    data = _chain()
    tests = [(0, 1, []), (0, 1, [2]), (0, 3, [1, 2]), ([0, 3], [1, 4], [2])]
    out = {}
    for b in BACKENDS:
        ci = GCMI(data, device="cpu", backend=b)
        out[b] = np.array([ci(X, Y, Z) for X, Y, Z in tests], dtype=float)
    np.testing.assert_allclose(out["numpy"], out["torch"], rtol=1e-4, atol=1e-6)


def test_gcmi_backends_break_ties_alike():
    """Tied data: both backends draw the tie-breaking jitter from NumPy, so the
    ranks, and the statistics, agree (they differed by up to 0.66 in p before)."""
    pytest.importorskip("torch")
    from causalts.ci_tests.gcmi import GCMI

    rng = np.random.default_rng(3)
    data = rng.standard_normal((300, 5))
    data[:, 4] = rng.integers(0, 3, 300)  # discrete: heavy ties
    data[:, :2] += 2.0 * data[:, [4]]  # which matter once Z holds column 4
    tests = [
        (i, j, [c for c in range(5) if c not in (i, j)][:k])
        for i in range(5)
        for j in range(i + 1, 5)
        for k in (0, 1, 3)
    ]
    out = {}
    for b in BACKENDS:
        ci = GCMI(data, device="cpu", backend=b, seed=0)
        out[b] = np.array([ci(X, Y, Z) for X, Y, Z in tests], dtype=float)
    # Normal scores are float32, so agreement is to float32 rounding.
    np.testing.assert_allclose(out["numpy"], out["torch"], rtol=1e-4, atol=1e-6)


def test_gcmi_torch_cache_key_marks_numpy_jitter():
    """Torch rows cached before its jitter came from NumPy are not served."""
    pytest.importorskip("torch")
    from causalts.ci_tests.gcmi import GCMI

    data = np.zeros((20, 3))
    assert GCMI(data, device="cpu", backend="torch")._jitter_tag() == "-npjit"
    assert GCMI(data, device="cpu", backend="torch", jitter=0)._jitter_tag() == ""
    assert GCMI(data, device="cpu", backend="numpy")._jitter_tag() == ""


def test_kci_numpy_matches_torch():
    """Unconditional KCI agrees to float32 rounding.

    The conditional statistic inverts ``Kz + 1e-3 I`` in float32, which is ill
    conditioned: torch and NumPy each land about 0.2% from the float64 value
    (on opposite sides), so the conditional check is loose.
    """
    pytest.importorskip("torch")
    from causalts.ci_tests.kci import KCI

    data = _chain(T=150)
    out = {}
    for b in BACKENDS:
        ci = KCI(data, device="cpu", backend=b)
        out[b] = np.array([ci(0, 3), ci(0, 1), ci(0, 1, [2])], dtype=float)
    np.testing.assert_allclose(out["numpy"][:2], out["torch"][:2], rtol=1e-4)
    np.testing.assert_allclose(out["numpy"][2, 1], out["torch"][2, 1], rtol=2e-2)


def test_splitkci_unconditional_numpy_matches_torch():
    """The unconditional HSIC is deterministic; the conditional test's random
    train/test split is drawn from each library's own RNG, so it is not compared.
    """
    pytest.importorskip("torch")
    from causalts.ci_tests.splitkci import SplitKCI

    data = _chain(T=200)
    out = {}
    for b in BACKENDS:
        ci = SplitKCI(data, device="cpu", backend=b)
        out[b] = np.array([ci(0, 3), ci(0, 1)], dtype=float)
    np.testing.assert_allclose(out["numpy"], out["torch"], rtol=1e-4)


def test_rcot_pieces_match_given_the_same_features():
    """RCoT draws its random features from each library's RNG; with the same
    weights supplied, the features and statistic agree across backends."""
    torch = pytest.importorskip("torch")
    from causalts.ci_tests.rcot import Sta_perm, random_fourier_features

    rng = np.random.default_rng(3)
    x, y = rng.standard_normal((100, 2)), rng.standard_normal((100, 1))
    w, b = rng.standard_normal((5, 2)), rng.random((5, 1))
    wy = rng.standard_normal((5, 1))
    f_np = random_fourier_features(x, w=w, b=b)
    g_np = random_fourier_features(y, w=wy, b=b)
    f_t = random_fourier_features(
        torch.as_tensor(x), w=torch.as_tensor(w), b=torch.as_tensor(b)
    )
    g_t = random_fourier_features(
        torch.as_tensor(y), w=torch.as_tensor(wy), b=torch.as_tensor(b)
    )
    np.testing.assert_allclose(f_np, f_t.numpy(), rtol=1e-12)
    np.testing.assert_allclose(
        Sta_perm(f_np, g_np, 100, 5), Sta_perm(f_t, g_t, 100, 5).item(), rtol=1e-10
    )


def test_dfcit_statistics_match_torch():
    """Statistics agree to float32 rounding. The default unconditional null is
    a block shuffle drawn from NumPy's RNG on both backends, so its p-value
    matches too; row permutations come from each library's own RNG."""
    pytest.importorskip("torch")
    from causalts.ci_tests.dfcit import DFCIT

    data = _chain(T=150)
    out = {}
    for b in BACKENDS:
        ci = DFCIT(data, device="cpu", backend=b)
        out[b] = np.array([ci(0, 3), ci(0, 1, [2])], dtype=float)
    np.testing.assert_allclose(out["numpy"][:, 1], out["torch"][:, 1], rtol=1e-5)
    assert out["numpy"][0, 0] == out["torch"][0, 0]


def test_linsig_numpy_matches_torch():
    """Float32 Grams: unconditional to ~1e-5, conditional to ~1e-3."""
    pytest.importorskip("torch")
    from causalts.ci_tests.linsig import LinSig

    data = _chain(T=150)
    out = {}
    for b in BACKENDS:
        ci = LinSig(data, device="cpu", backend=b)
        lag = LinSig(data, device="cpu", backend=b)
        lag.set_lag_structure(3, [0, 1])  # (0, 3) is a self-loop test
        out[b] = np.array([ci(0, 3), ci(0, 1, [2]), lag(0, 4), lag(0, 3, [1])], float)
    np.testing.assert_allclose(out["numpy"][:, 1], out["torch"][:, 1], rtol=1e-3)
    np.testing.assert_allclose(out["numpy"][:, 0], out["torch"][:, 0], atol=1e-3)


def test_cmiknn_numpy_matches_torch():
    """CMIknn's shuffles come from NumPy on both backends, so the p-values
    agree too; the statistic is accumulated in float32."""
    pytest.importorskip("torch")
    from causalts.ci_tests.cmiknn import CMIknn

    data = _chain(T=150)
    out = {}
    for b in BACKENDS:
        ci = CMIknn(
            data, device="cpu", transform="standardize", sig_samples=50, backend=b
        )
        out[b] = np.array([ci(0, 3), ci(0, 1, [2])], dtype=float)
    np.testing.assert_allclose(out["numpy"], out["torch"], rtol=1e-5, atol=1e-6)


def test_cmiknn_ranks_numpy_matches_torch():
    """Rank-transformed data (the default) has many tied max-norm distances in
    Z. Both backends break ties by index, so they shuffle over the same
    neighbour sets and give the same p-values."""
    pytest.importorskip("torch")
    from causalts.ci_tests.cmiknn import CMIknn

    data = _chain(T=150)
    out = {}
    for b in BACKENDS:
        ci = CMIknn(data, device="cpu", sig_samples=50, backend=b)
        out[b] = np.array(
            [ci(0, 3, [1, 2]), ci(1, 4, [2, 3]), ci(0, 1, [2])], dtype=float
        )
    np.testing.assert_allclose(out["numpy"], out["torch"], rtol=1e-5, atol=1e-6)


def test_topk_smallest_breaks_ties_by_index():
    pytest.importorskip("torch")
    import torch

    a = np.array([[3.0, 1.0, 1.0, 0.0, 1.0, 1.0]])
    for be in (get_backend("numpy"), get_backend("torch")):
        x = a if be.name == "numpy" else torch.as_tensor(a)
        vals, idx = be.topk_smallest(x, 3, axis=1)
        assert be.to_numpy(idx).tolist() == [[3, 1, 2]]
        assert be.to_numpy(vals).tolist() == [[0.0, 1.0, 1.0]]
        assert be.to_numpy(be.topk_smallest_indices(x, 3, axis=1)).tolist() == [
            [3, 1, 2]
        ]


def test_cmiknn_z_neighbours_tiles_match_full_search(monkeypatch):
    """Row tiles (forced small here) give the full search's neighbours and tie
    order on both backends, with and without strata."""
    pytest.importorskip("torch")
    from causalts.ci_tests import cmiknn
    from causalts.ci_tests.cmiknn import CMIknn

    rng = np.random.default_rng(0)
    z = rng.integers(0, 4, size=(9, 2)).astype(float)  # many tied distances
    strata = rng.integers(0, 2, size=9)
    d = np.max(np.abs(z[:, None, :] - z[None, :, :]), axis=2)
    d_strata = np.where(strata[:, None] != strata[None, :], np.inf, d)
    want = {
        None: np.argsort(d, axis=1, kind="stable")[:, :4],
        "strata": np.argsort(d_strata, axis=1, kind="stable")[:, :4],
    }
    monkeypatch.setattr(cmiknn, "_CDIST_TILE_ELEMS", 18)  # 2 rows per tile
    for b in BACKENDS:
        ci = CMIknn(_chain(T=60), device="cpu", backend=b)
        zd = ci._be.asarray(z, dtype=ci._be.xp.float64, device="cpu")
        for key, st in ((None, None), ("strata", strata)):
            _, idx = ci._z_neighbours(zd, 4, strata=st)
            np.testing.assert_array_equal(ci._be.to_numpy(idx), want[key])


def test_cmiknn_mixed_numpy_matches_torch():
    pytest.importorskip("torch")
    from causalts.ci_tests.cmiknn_mixed import CMIknnMixed

    data = _chain(T=150)
    data[:, 5] = (data[:, 0] > 0).astype(float)
    out = {}
    for b in BACKENDS:
        ci = CMIknnMixed(
            data,
            discrete_cols=[5],
            device="cpu",
            transform="standardize",
            sig_samples=50,
            backend=b,
        )
        out[b] = np.array([ci(0, 5), ci(1, 5, [2]), ci(0, 1, [5])], dtype=float)
    np.testing.assert_allclose(out["numpy"], out["torch"], rtol=1e-5, atol=1e-6)


# ---------------------------------------------------------------- sanity


def _parcorr(data, backend):
    from causalts.ci_tests.parcorr import ParCorr

    return ParCorr(data, device="cpu", backend=backend)


def _gcmi(data, backend):
    from causalts.ci_tests.gcmi import GCMI

    return GCMI(data, device="cpu", backend=backend)


def _kci(data, backend):
    from causalts.ci_tests.kci import KCI

    return KCI(data, device="cpu", backend=backend)


def _splitkci(data, backend):
    from causalts.ci_tests.splitkci import SplitKCI

    return SplitKCI(data, device="cpu", backend=backend)


def _rcot(data, backend):
    from causalts.ci_tests.rcot import RCoT

    return RCoT(data, device="cpu", backend=backend)


def _dfcit(data, backend):
    from causalts.ci_tests.dfcit import DFCIT

    return DFCIT(data, device="cpu", n_perm=200, backend=backend)


def _linsig(data, backend):
    from causalts.ci_tests.linsig import LinSig

    return LinSig(data, device="cpu", backend=backend)


def _cmiknn(data, backend):
    from causalts.ci_tests.cmiknn import CMIknn

    return CMIknn(data, device="cpu", sig_samples=100, backend=backend)


def _cmiknn_mixed(data, backend):
    from causalts.ci_tests.cmiknn_mixed import CMIknnMixed

    data = data.copy()
    data[:, 3] = np.round(data[:, 3])  # a discrete conditioning variable
    return CMIknnMixed(
        data, discrete_cols=[3], device="cpu", sig_samples=100, backend=backend
    )


SANITY = {
    "parcorr": _parcorr,
    "gcmi": _gcmi,
    "kci": _kci,
    "splitkci": _splitkci,
    "rcot": _rcot,
    "dfcit": _dfcit,
    "linsig": _linsig,
    "cmiknn": _cmiknn,
    "cmiknn_mixed": _cmiknn_mixed,
}


@pytest.mark.parametrize("name", sorted(SANITY))
def test_sanity_independent_vs_dependent(name, backend):
    """Independent -> large p, strongly dependent -> small p, on both backends."""
    rng = np.random.default_rng(7)
    T = 200
    z = rng.standard_normal(T)
    x = z + 0.5 * rng.standard_normal(T)
    y_dep = x + 0.3 * rng.standard_normal(T)
    y_ind = z + 0.5 * rng.standard_normal(T)
    w = rng.standard_normal(T)
    data = np.column_stack([x, y_dep, y_ind, z, w])
    ci = SANITY[name](data, backend)
    assert ci.backend_name == backend
    p_ind, _ = ci(0, 4, [])
    p_cind, _ = ci(0, 2, [3])
    p_dep, _ = ci(0, 1, [3])
    assert p_ind > 0.01
    assert p_cind > 0.01
    assert p_dep < 0.01


# ---------------------------------------------------------------- cache keys

CACHE_CLASSES = {
    "parcorr": ("ParCorr", {}),
    "gcmi": ("GCMI", {}),
    "kci": ("KCI", {}),
    "splitkci": ("SplitKCI", {}),
    "rcot": ("RCoT", {}),
    "dfcit": ("DFCIT", {"n_perm": 50}),
    "linsig": ("LinSig", {}),
    "cmiknn": ("CMIknn", {"sig_samples": 20}),
    "cmiknn_mixed": ("CMIknnMixed", {"sig_samples": 20, "discrete_cols": [3]}),
}


@pytest.mark.parametrize("module", sorted(CACHE_CLASSES))
def test_backends_sharing_a_cache_dir_keep_separate_entries(module, tmp_path):
    """A torch result in a shared ``cache_dir`` is never served to a NumPy run.

    Every cached row is overwritten with a sentinel p-value: a second torch
    instance must read it back (the cache works), a NumPy one must not.
    """
    pytest.importorskip("torch")
    import importlib

    import pandas as pd

    name, kw = CACHE_CLASSES[module]
    cls = getattr(importlib.import_module(f"causalts.ci_tests.{module}"), name)
    data = _chain(T=80, d=5)
    data[:, 3] = np.round(data[:, 3])

    def make(backend):
        return cls(data, device="cpu", cache_dir=str(tmp_path), backend=backend, **kw)

    first = make("torch")
    first(0, 1, [2])
    first.flush_cache()
    (csv,) = list(tmp_path.glob("*.csv"))
    rows = pd.read_csv(csv)
    assert len(rows) >= 1
    rows["pval"] = 0.123456
    rows.to_csv(csv, index=False)

    assert make("torch")(0, 1, [2])[0] == pytest.approx(0.123456)
    assert make("numpy")(0, 1, [2])[0] != pytest.approx(0.123456)


# ---------------------------------------------------------------- torch-free


def test_auto_falls_back_to_numpy_when_torch_fails_to_load():
    """An installed torch that raises on import (e.g. a missing shared library):
    ``import causalts`` works, ``"auto"`` on the CPU uses NumPy without trying
    torch, and explicit ``"torch"`` says it is installed but broken."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    code = f"ROOT = {root!r}\n" + textwrap.dedent(
        """
        import importlib.abc, importlib.machinery, sys, types
        attempts = []
        class Broken(importlib.abc.Loader):
            # first attempt: a missing shared library; a retry of a partial
            # torch import fails differently, as real torch does
            def create_module(self, spec):
                return None
            def exec_module(self, module):
                attempts.append(1)
                if len(attempts) == 1:
                    raise OSError("libtorch_cpu.so: cannot open shared object file")
                raise RuntimeError("function '_has_torch_function' already has a docstring")
        class Finder(importlib.abc.MetaPathFinder):
            def find_spec(self, name, path=None, target=None):
                if name == "torch":
                    return importlib.machinery.ModuleSpec("torch", Broken())
        sys.meta_path.insert(0, Finder())
        import causalts  # the real import route: no torch needed
        assert causalts.__file__.startswith(ROOT), causalts.__file__
        assert not attempts  # importing causalts does not try torch
        from causalts.ci_tests._backend import get_backend
        import warnings
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            assert get_backend("auto").name == "numpy"
            assert get_backend("auto", device="cpu").name == "numpy"
        assert not attempts  # "auto" on the CPU never imports torch
        assert not [w for w in caught if "failed to import" in str(w.message)]
        # explicit torch, or auto with a device only torch can serve, reports the
        # broken install rather than a NumPy CPU-only error
        for kwargs in ({"backend": "torch"}, {"backend": "auto", "device": "cuda"}):
            try:
                get_backend(**kwargs)
            except ImportError as err:
                msg = str(err)
                assert "installed but failed to import" in msg, msg
                assert "OSError" in msg and "libtorch_cpu" in msg, msg
            else:
                raise AssertionError(f"{kwargs} did not raise")
        assert len(attempts) == 1, attempts  # tried once, then remembered
        # a CI test built under auto runs on NumPy
        import numpy as np
        from causalts.ci_tests.parcorr import ParCorr
        x = np.random.default_rng(0).standard_normal((100, 3))
        ci = ParCorr(x)
        assert ci.backend_name == "numpy" and 0 <= ci(0, 1, [2])[0] <= 1
        # a test that could move to CUDA says once why it does not
        from causalts.ci_tests.kci import KCI
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            assert KCI(x).backend_name == "numpy"
            auto = KCI(x, device="auto")
        broken = [w for w in caught if "failed to import" in str(w.message)]
        assert len(broken) == 1 and broken[0].category is RuntimeWarning, caught
        assert "CUDA is not considered" in str(broken[0].message)
        assert auto.backend_name == "numpy"
        assert auto.device_probe["reason"] == "torch_import_error"
        assert KCI(x, device="auto", backend="numpy").device_probe["reason"] == (
            "numpy_backend"
        )
        # CDNOTS's orientation score, choosing for itself, says so too (once
        # per process: here it was said already, so test the helper path)
        import causalts.ci_tests._device as dev
        dev._warned_broken_torch = False
        import pandas as pd
        from causalts.cdnots.phase3_utils import infer_nonsta_dir
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            c = pd.Series(np.arange(100.0))
            infer_nonsta_dir(pd.DataFrame(x[:, :1]), pd.DataFrame(x[:, 1:2]), c)
        assert [w for w in caught if "failed to import" in str(w.message)], caught
        # the module-level rcot()/RIT() keep a GPU request too
        from causalts.ci_tests.rcot import RIT, rcot
        xy = np.random.default_rng(0).standard_normal((2, 50))
        for fn in (rcot, RIT):
            try:
                fn(xy[0], xy[1], device="cuda")
            except ImportError as err:
                assert "installed but failed to import" in str(err), str(err)
            else:
                raise AssertionError(f"{fn.__name__} with device='cuda' did not raise")
        print("ok")
        """
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = root + os.pathsep + env.get("PYTHONPATH", "")
    res = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        cwd=_EMPTY_CWD,
    )
    assert res.returncode == 0, res.stderr[-2000:]
    assert res.stdout.strip().endswith("ok")


PORTED_MODULES = {
    "parcorr": "ParCorr",
    "gcmi": "GCMI",
    "kci": "KCI",
    "splitkci": "SplitKCI",
    "rcot": "RCoT",
    "dfcit": "DFCIT",
    "linsig": "LinSig",
    "cmiknn": "CMIknn",
    "cmiknn_mixed": "CMIknnMixed",
}
CTOR_KWARGS = {"cmiknn_mixed": "discrete_cols=[2]"}


@pytest.mark.parametrize("module", sorted(PORTED_MODULES))
def test_runs_without_torch(module):
    """With torch unimportable, ``causalts`` and the module import and run on
    numpy."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    code = textwrap.dedent(
        f"""
        import sys
        class Block:
            def find_spec(self, name, path=None, target=None):
                if name == "torch" or name.startswith("torch."):
                    raise ImportError("torch blocked")
        sys.meta_path.insert(0, Block())
        import numpy as np
        import causalts
        assert causalts.__file__.startswith({root!r}), causalts.__file__
        import causalts.ci_tests._backend as b
        assert b.get_backend("auto").name == "numpy"
        mod = __import__("causalts.ci_tests.{module}", fromlist=["x"])
        rng = np.random.default_rng(0)
        x = rng.standard_normal(150)
        data = np.column_stack([x, x + 0.3 * rng.standard_normal(150),
                                rng.integers(0, 2, 150).astype(float)])
        ci = getattr(mod, "{PORTED_MODULES[module]}")(data, {CTOR_KWARGS.get(module, "")})
        assert ci.backend_name == "numpy"
        p, _ = ci(0, 1, [2])
        assert p < 0.01, p
        assert not any(k == "torch" or k.startswith("torch.") for k in sys.modules)
        print("ok")
        """
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = root + os.pathsep + env.get("PYTHONPATH", "")
    res = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        cwd=_EMPTY_CWD,
    )
    assert res.returncode == 0, res.stderr[-2000:]
    assert res.stdout.strip().endswith("ok")


@pytest.mark.parametrize("parallel", [False, True])
def test_rbf_kernel_zero_bandwidth_keeps_numba_enabled(parallel, monkeypatch):
    """A zero SplitKCI bandwidth divides by zero: the numba kernel must give
    NumPy's float result (error_model="numpy"), not raise and get disabled for
    the rest of the process (it is shared with KCI). The serial build raised."""
    import warnings

    from causalts.ci_tests import _numba, kci

    x = np.array([0.0, 1.0, 3.0])
    # restore the tri-state setting (None follows the environment), not the bool
    monkeypatch.setattr(_numba, "_parallel_setting", _numba._parallel_setting)
    _numba.set_parallel(parallel)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # NumPy's 0/0 warning
        warnings.filterwarnings("error", message="numba kernel")  # not disabled
        got = kci._rbf_1d_numpy(x, 0.0, divide=True)
        assert got is not None
        d2 = np.subtract.outer(x, x) ** 2
        with np.errstate(divide="ignore", invalid="ignore"):
            want = np.exp(-d2 / 0.0)
        np.testing.assert_array_equal(got, want)  # nan on the diagonal, else 0
        assert kci._rbf_1d_numpy(x, 0.5) is not None  # still enabled


def test_fork_child_goes_serial_after_a_foreign_parallel_launch(monkeypatch):
    """numba's threading layer started by code outside causalts (no causalts
    parallel run): a forked child must still switch to the serial builds."""
    par = pytest.importorskip("numba.np.ufunc.parallel")
    from causalts.ci_tests import _numba

    monkeypatch.setattr(par, "_is_initialized", True)
    monkeypatch.setattr(_numba, "_ran_parallel", False)
    monkeypatch.setattr(_numba, "_parallel_setting", None)
    monkeypatch.setattr(_numba, "_numba_unusable", False)
    monkeypatch.setattr(_numba, "_LOCK", _numba._LOCK)  # restored after
    _numba._after_fork_in_child()
    assert _numba._parallel_setting is False


def test_serial_kernel_runs_outside_the_lock(monkeypatch):
    """Only parallel launches need the process-wide lock; serial runs from
    several threads may overlap."""
    from causalts.ci_tests import _numba

    seen = []
    k = _numba.Kernel("lock_probe", lambda: None)
    monkeypatch.setattr(
        k,
        "_get",
        lambda parallel: lambda *a: seen.append((parallel, _numba._LOCK.locked())),
    )
    monkeypatch.setattr(_numba, "parallel_enabled", lambda: False)
    assert k(1)
    monkeypatch.setattr(_numba, "parallel_enabled", lambda: True)
    assert k(1)
    assert seen == [(False, False), (True, True)]


@pytest.mark.parametrize("device", ["cpu:0", "cpu"])
def test_indexed_cpu_device_is_cpu(device):
    """ "cpu:0" (or torch.device("cpu", 0)) is CPU: numpy accepts it and auto
    may pick numpy."""
    assert get_backend("numpy", device).name == "numpy"
    assert _backend._is_cpu(device) and _backend._is_cpu(None)
    assert not _backend._is_cpu("cuda:0")


def test_rcot_float64_input_rounded_like_torch():
    """torch.Tensor(ndarray) casts float64 to float32; the NumPy path rounds a
    float64 ndarray the same way, so both backends see the same input."""
    from causalts.ci_tests.rcot import _as_float64

    x = np.array([0.1, 1.0 / 3.0])
    got = _as_float64(get_backend("numpy"), x, "cpu")
    np.testing.assert_array_equal(got, x.astype(np.float32).astype(np.float64))
    torch = pytest.importorskip("torch")
    want = torch.Tensor(x).double().numpy()
    np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_cdist_columnwise_matches_torch_cdist(dtype):
    # The CUDA path for p=inf (and single-column p=1) gives torch.cdist's values
    # bit for bit; checked on CPU tensors so it runs without a GPU.
    torch = pytest.importorskip("torch")
    dt = getattr(torch, dtype)
    g = torch.Generator().manual_seed(0)
    a = torch.randn(300, 6, generator=g, dtype=dt)
    a[:40] = torch.round(a[:40])  # ties, as under the ranks transform
    b = torch.randn(250, 6, generator=g, dtype=dt)
    for x, y in ((a, a), (a, b), (a[:, :1], b[:, :1]), (a[None, :50], a[None, 50:90])):
        got = _backend._cdist_columnwise(torch, x, y, float("inf"))
        assert torch.equal(got, torch.cdist(x, y, p=float("inf")))
    got = _backend._cdist_columnwise(torch, a[:, :1], b[:, :1], 1)
    assert torch.equal(got, torch.cdist(a[:, :1], b[:, :1], p=1))


def test_cdist_columnwise_nonfinite_matches_torch_cdist():
    # torch's p=inf kernel skips NaN terms (inf - inf, NaN input) and starts
    # from 0; p=1 propagates them. The column-wise path does the same.
    torch = pytest.importorskip("torch")
    inf, nan = float("inf"), float("nan")
    a = torch.tensor([[1.0, inf, 0.0], [2.0, inf, nan], [5.0, 1.0, 3.0]])
    for p, cols in ((inf, [0, 1, 2]), (inf, [1]), (inf, [2]), (1, [1]), (1, [2])):
        x = a[:, cols].contiguous()
        got = _backend._cdist_columnwise(torch, x, x, p)
        want = torch.cdist(x, x, p=p)
        assert torch.equal(got.nan_to_num(nan=-1.0), want.nan_to_num(nan=-1.0))


def test_cdist_columnwise_row_tiles(monkeypatch):
    # A small tile forces several row tiles (the last one shorter); the values
    # stay torch.cdist's, batched input included.
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(_backend, "_CDIST_TILE_ELEMS", 7 * 90)
    g = torch.Generator().manual_seed(1)
    a = torch.randn(2, 100, 5, generator=g)
    b = torch.randn(2, 90, 5, generator=g)
    for x, y in ((a, b), (a[0], b[0]), (a[0], a[0])):
        got = _backend._cdist_columnwise(torch, x, y, float("inf"))
        assert torch.equal(got, torch.cdist(x, y, p=float("inf")))


def test_torch_cdist_dispatch(monkeypatch):
    # CPU tensors and p=2 / multi-column p=1 keep torch's kernel; on CUDA,
    # p=inf (float, math or numpy inf) and single-column p=1 go column-wise.
    # Values match either way, so the routing itself is checked.
    import math

    torch = pytest.importorskip("torch")
    calls = []
    real = _backend._cdist_columnwise
    monkeypatch.setattr(
        _backend,
        "_cdist_columnwise",
        lambda *args: calls.append(args[-1]) or real(*args),
    )
    a = torch.randn(64, 3, dtype=torch.float64)
    cases = [(float("inf"), a, True), (math.inf, a, True), (np.inf, a, True)]
    cases += [(1, a[:, :1], True), (1, a, False), (2, a, False)]
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for dev in devices:
        be = get_backend("torch", device=dev)
        for p, x, routed in cases:
            x = x.to(dev)
            calls.clear()
            got = be.cdist(x, x, p=p)
            assert torch.equal(got.cpu(), torch.cdist(x, x, p=p).cpu())
            assert bool(calls) == (routed and dev == "cuda"), (dev, p, x.shape)


def test_phase3_backend_follows_only_an_explicit_ci_test_backend():
    """A default ("auto") test leaves CDNOTS's orientation score free to use
    CUDA; an explicit backend="numpy" keeps it on NumPy (no torch)."""
    from causalts.cdnots.phase3_utils import _phase3_backend
    from causalts.ci_tests import ParCorr, StratifiedCIT
    from causalts.ci_tests.abstain import AbstainingCIT

    rng = np.random.default_rng(0)
    x = np.c_[rng.standard_normal((200, 2)), rng.integers(0, 2, 200)]
    auto = ParCorr(x)
    assert auto.backend_name == "numpy" and _phase3_backend(auto) is None
    assert _phase3_backend(ParCorr(x, backend="numpy")) == "numpy"
    # the real wrappers (backend_name mirrors the inner test): it decides
    for backend, want in (("auto", None), ("numpy", "numpy")):
        inner = ParCorr(x, backend=backend)
        stratified = StratifiedCIT(data=x, discrete_cols=[2], inner_cit=inner)
        assert stratified.backend_name == "numpy"
        assert _phase3_backend(stratified) == want
        assert _phase3_backend(AbstainingCIT(stratified)) == want
    assert _phase3_backend(object()) is None
