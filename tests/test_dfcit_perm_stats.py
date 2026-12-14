# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""DFCIT's permutation statistics: the bounded-memory NumPy kernel and fallback
against the batched computation they replaced, and torch's unchanged path."""

import os
import subprocess
import sys
import textwrap
import tracemalloc
import warnings

import numpy as np
import pytest

from causalts.ci_tests import _numba, dfcit
from causalts.ci_tests._backend import get_backend
from causalts.ci_tests.dfcit import _build_uu_matrix, _perm_stats


def _reference_perm_stats(uu, perms, fixed):
    """The NumPy computation before the kernel: stack the batch of permuted
    matrices, multiply by the flat fixed matrix and average each row."""
    n = uu.shape[0]
    stacked = np.stack([uu[p][:, p] for p in perms])
    return np.mean(np.reshape(stacked, (len(perms), n * n)) * fixed.reshape(-1), axis=1)


def _reference_torch_perm_stats(torch, uu, perms, fixed):
    """Torch's computation before the change (gather, multiply, mean)."""
    n = uu.shape[0]
    g = torch.gather(uu[perms], 2, perms.unsqueeze(1).expand(-1, n, -1))
    return torch.mean(torch.reshape(g, (len(perms), n * n)) * fixed.reshape(-1), axis=1)


def _inputs(n, batch=23, seed=0, dtype=np.float64):
    """DFCIT-shaped inputs: uu and fixed built from CDF-like values."""
    rng = np.random.default_rng(seed)
    uu = _build_uu_matrix(rng.random(n)).astype(dtype)
    fixed = (_build_uu_matrix(rng.random(n)) * np.exp(-rng.random((n, n)))).astype(
        dtype
    )
    perms = np.stack([rng.permutation(n) for _ in range(batch)])
    return uu, perms, fixed


@pytest.fixture
def fresh_kernel(monkeypatch):
    """Recompile the DFCIT kernel and reset the one-time warnings."""

    def fresh():
        monkeypatch.setattr(_numba, "_warned", set())
        old = dfcit._PERM_STAT
        monkeypatch.setattr(dfcit, "_PERM_STAT", _numba.Kernel(old.name, old._builder))

    return fresh


@pytest.fixture
def no_numba(fresh_kernel, monkeypatch):
    fresh_kernel()
    monkeypatch.setitem(sys.modules, "numba", None)


# n = 3 is below one unrolled step, 61 leaves a remainder of rows and columns
@pytest.mark.parametrize("n", [3, 61, 200])
def test_kernel_matches_batched_mean_float64(n):
    pytest.importorskip("numba")
    uu, perms, fixed = _inputs(n)
    got = _perm_stats(get_backend("numpy"), uu, perms, fixed)
    want = _reference_perm_stats(uu, perms, fixed)
    assert got.dtype == np.float64 and got.shape == (len(perms),)
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-14)


def test_kernel_matches_batched_mean_float32():
    """float32 products, as before, but summed in float64 (the batched mean
    summed in float32): agreement to float32 rounding of the sum of |terms|."""
    pytest.importorskip("numba")
    uu, perms, fixed = _inputs(150, dtype=np.float32)
    got = _perm_stats(get_backend("numpy"), uu, perms, fixed)
    want = _reference_perm_stats(uu, perms, fixed)
    exact = _reference_perm_stats(
        uu.astype(np.float64), perms, fixed.astype(np.float64)
    )
    assert got.dtype == np.float32
    scale = float(np.mean(np.abs(uu * fixed)))
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-6 * scale)
    # float64 accumulation is at least as close to the exact value
    assert np.max(np.abs(got - exact)) <= np.max(np.abs(want - exact)) + 1e-7 * scale


def test_fallback_without_numba_is_bit_identical(no_numba):
    uu, perms, fixed = _inputs(120)
    with pytest.warns(RuntimeWarning, match="numba is not installed"):
        got = _perm_stats(get_backend("numpy"), uu, perms, fixed)
    np.testing.assert_array_equal(got, _reference_perm_stats(uu, perms, fixed))


def test_serial_and_parallel_kernels_agree_exactly(fresh_kernel):
    """Partial sums over fixed row blocks, added in block order: the result does
    not depend on the build or the thread count."""
    pytest.importorskip("numba")
    be = get_backend("numpy")
    uu, perms, fixed = _inputs(203, batch=17)
    outs = []
    for parallel, n_threads in ((True, None), (True, 2), (False, None)):
        fresh_kernel()
        _numba.set_parallel(parallel)
        try:
            with _numba.threads(n_threads):
                outs.append(_perm_stats(be, uu, perms, fixed))
        finally:
            _numba.set_parallel(None)
    for o in outs[1:]:
        np.testing.assert_array_equal(o, outs[0])


def _peak_bytes(fn):
    tracemalloc.start()
    try:
        fn()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


@pytest.mark.parametrize("use_numba", [True, False])
def test_memory_does_not_grow_with_the_batch(use_numba, fresh_kernel, monkeypatch):
    """Peak NumPy allocation stays O(n^2) for a batch of 50 permutations (the
    batched version held two (batch, n*n) arrays)."""
    if use_numba:
        pytest.importorskip("numba")
    else:
        fresh_kernel()
        monkeypatch.setitem(sys.modules, "numba", None)
    n = 400
    uu, perms, fixed = _inputs(n, batch=50)
    be = get_backend("numpy")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        _perm_stats(be, uu, perms[:1], fixed)  # compile outside the measurement
        peak = _peak_bytes(lambda: _perm_stats(be, uu, perms, fixed))
    matrix = n * n * 8
    assert peak < 4 * matrix, peak / matrix
    if not use_numba:
        return
    assert peak < matrix / 4, peak / matrix  # no n x n copy at all


def test_a_permutation_gives_the_same_value_in_any_batch():
    """A permutation's value must not depend on the batch around it: the identity
    is evaluated alone as the reference that identity draws must tie with."""
    pytest.importorskip("numba")
    be = get_backend("numpy")
    uu, perms, fixed = _inputs(400, batch=50)  # 25 row blocks
    perms[17] = np.arange(400)
    batch = _perm_stats(be, uu, perms, fixed)
    for b in (0, 17, 49):
        assert _perm_stats(be, uu, perms[b : b + 1], fixed)[0] == batch[b]


def test_identity_permutations_tie_with_the_statistic():
    """Two blocks give two orderings, half of them the identity, whose statistic
    is the observed one: those draws count as >= on every path."""
    pytest.importorskip("numba")
    n = 200  # 13 row blocks: enough for np.sum's order to depend on the shape
    u = np.random.default_rng(1).random(n)
    uu = _build_uu_matrix(u)
    fixed = _build_uu_matrix(np.clip(u + 0.05 * np.sin(np.arange(n)), 0, 1))
    stat = np.mean(uu * fixed)  # dependent: only identity draws reach it
    p = dfcit._permutation_test(
        uu, fixed, stat, 200, n, "cpu", seed=3, early_stop=False, block_length=n // 2
    )
    # the swapped ordering: the second half of the rows, then the first
    swap = np.r_[np.arange(n // 2, n), np.arange(n // 2)]
    swapped_ge = _reference_perm_stats(uu, swap[None], fixed)[0] >= stat
    rng = np.random.default_rng(3)  # the block shuffle's generator for seed=3
    identity = sum(int(rng.permutation(2)[0] == 0) for _ in range(200))
    want = (identity + (200 - identity) * int(swapped_ge)) / 200
    assert p == want
    assert 0 < identity < 200 and not swapped_ge


def test_torch_path_is_unchanged():
    torch = pytest.importorskip("torch")
    be = get_backend("torch")
    uu, perms, fixed = _inputs(90, batch=31)
    uu_t, fixed_t = torch.as_tensor(uu), torch.as_tensor(fixed)
    perms_t = torch.as_tensor(perms)
    got = _perm_stats(be, uu_t, perms_t, fixed_t)
    want = _reference_torch_perm_stats(torch, uu_t, perms_t, fixed_t)
    assert torch.equal(got, want)
    uu32, fixed32 = uu_t.float(), fixed_t.float()
    assert torch.equal(
        _perm_stats(be, uu32, perms_t, fixed32),
        _reference_torch_perm_stats(torch, uu32, perms_t, fixed32),
    )


def test_numpy_p_values_match_the_fallback(fresh_kernel, monkeypatch):
    """Kernel and fallback agree on whole tests, unconditional and conditional."""
    pytest.importorskip("numba")
    from causalts.ci_tests.dfcit import DFCIT

    rng = np.random.default_rng(5)
    X = rng.standard_normal((150, 4))
    X[:, 1] += X[:, 0]

    def results():
        out = []
        for bl in (None, 10, "auto"):
            ci = DFCIT(X, device="cpu", backend="numpy", n_perm=73, sig_blocklength=bl)
            out += [ci(0, 1), ci(2, 3)]
        ci = DFCIT(X, device="cpu", backend="numpy", n_perm=73, early_stop=False)
        return out + [ci(0, 1, [2]), ci(2, 3, [0])]

    want = results()
    fresh_kernel()
    monkeypatch.setitem(sys.modules, "numba", None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        got = results()
    assert got == want


def test_runs_without_torch():
    code = textwrap.dedent(
        """
        import sys
        sys.modules["torch"] = None  # not importable
        import numpy as np
        from causalts.ci_tests import create_ci_test
        X = np.random.default_rng(0).standard_normal((120, 4))
        X[:, 1] += X[:, 0]
        ci = create_ci_test("dfcit", X, backend="numpy", device="cpu", n_perm=60)
        p0, _ = ci(0, 1)
        p1, _ = ci(0, 1, [2])
        p2, _ = ci(2, 3, [0])
        assert 0 <= p0 <= 1 and 0 <= p1 <= 1 and 0 <= p2 <= 1
        print("ok", p0, p1, p2)
        """
    )
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(
        os.environ, PYTHONPATH=root + os.pathsep + os.environ.get("PYTHONPATH", "")
    )
    out = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.startswith("ok")
