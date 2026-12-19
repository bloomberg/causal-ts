# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""CMIknnMixed's fused numba MSinf kernel (issue 155) against the per-subspace
path it replaces on CPU: identical radii, ``k_i`` and counts, identical p-values,
the same fallbacks, serial and parallel builds."""

import os
import warnings

import numpy as np
import pytest

pytest.importorskip("numba")

from causalts.ci_tests import _knn_counts  # noqa: E402
from causalts.ci_tests import _msinf_counts as _mc  # noqa: E402
from causalts.ci_tests import _numba
from causalts.ci_tests import cmiknn_mixed as mixed  # noqa: E402
from causalts.ci_tests.cmiknn import CMIknn  # noqa: E402
from causalts.ci_tests.cmiknn_mixed import CMIknnMixed  # noqa: E402


def _old(a, k, x, y, z, disc):
    """``(eps, eps_strict, k_i, k_xz, k_yz, k_z)`` of the per-subspace path."""
    eps, k_i = mixed._msinf_knn(a, k, disc)
    strict = CMIknn._strict_radius(eps, eps.dtype, mixed._cont_scale(a, disc))

    def count(cols):
        local = [i for i, c in enumerate(cols) if c in set(disc)]
        return mixed._msinf_count(a[:, cols], strict, local)

    T = a.shape[0]
    k_z = count(z) if z else np.full((T,), float(T), dtype=a.dtype)
    return eps, strict, k_i, count(x + z), count(y + z), k_z


def _groups(a, x, y, z, disc):
    """The kernel's continuous columns per group and stratum labels (3, T)."""
    cont = tuple(
        np.asarray([c for c in g if c not in disc], dtype=np.int64) for g in (x, y, z)
    )
    strata = np.stack(
        [mixed._strata(a, [c for c in g if c in disc]) for g in (x, y, z)]
    )
    return cont, strata


def _kernel(a, k, x, y, z, disc, n_blocks=None):
    """The raw kernel outputs, serial or with ``n_blocks`` parallel row blocks."""
    T = a.shape[0]
    a = np.ascontiguousarray(a)
    scale = np.broadcast_to(
        np.asarray(mixed._cont_scale(a, disc), dtype=a.dtype), (T,)
    ).astype(np.float64)
    out = [np.empty(T), np.empty(T)] + [np.empty(T, np.int64) for _ in range(4)]
    args = (
        np.ascontiguousarray(a.T),
        *_groups(a, x, y, z, set(disc)),
        *mixed._cheb._knn_k(k, T),
    )
    args += (a.dtype == np.float32, scale, *out)
    if n_blocks is None:
        _mc._msinf_serial(*args)
    else:
        _mc._msinf_parallel(*args, n_blocks)
    return out


def _case(rng, T, kind):
    """(data, x, y, z, disc): local columns of one query, discrete ones in disc."""
    D = 5
    a = np.round(rng.standard_normal((T, D)), 1)  # ties within strata
    if kind == "all-discrete-z":
        x, y, z, disc = [0], [1], [2, 3], [2, 3]
    elif kind == "mixed-z":
        x, y, z, disc = [0], [1], [2, 3, 4], [3]
    elif kind == "discrete-x":
        x, y, z, disc = [0], [1], [2], [0]
    elif kind == "discrete-y":
        x, y, z, disc = [0, 4], [1], [2, 3], [1]
    elif kind == "discrete-xy-no-z":
        x, y, z, disc = [0], [1], [], [0, 1]
    elif kind == "all-discrete":  # zero radii everywhere: k_i = ties
        x, y, z, disc = [0], [1], [2], [0, 1, 2]
    elif kind == "singletons":  # a continuous discrete-looking id: k_i = 0
        x, y, z, disc = [0], [1], [2, 3], [3]
    elif kind == "heavy-ties":
        a = np.round(a, 0)
        x, y, z, disc = [0], [1], [2, 4], [4]
    for c in disc:
        a[:, c] = rng.integers(0, 3, T)
    if kind == "singletons":
        a[: T // 3, 3] = np.arange(T // 3) + 10.0
    cols = sorted(set(x + y + z))  # the query's columns only, renumbered
    pos = {c: i for i, c in enumerate(cols)}
    x, y, z, disc = ([pos[c] for c in g] for g in (x, y, z, disc))
    return a[:, cols], x, y, z, disc


KINDS = [
    "all-discrete-z",
    "mixed-z",
    "discrete-x",
    "discrete-y",
    "discrete-xy-no-z",
    "all-discrete",
    "singletons",
    "heavy-ties",
]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("kind", KINDS)
def test_fused_kernel_equals_the_per_subspace_path(kind, dtype):
    """eps, the strict radius, k_i and the XZ/YZ/Z counts are identical (not
    close) to _msinf_knn + _strict_radius + _msinf_count, over many inputs,
    integer and fractional k, serial and parallel; and _msinf_fused returns
    them in the per-subspace path's dtypes."""
    rng = np.random.default_rng([KINDS.index(kind), int(dtype == np.float32)])
    for rep in range(6):
        T = int(rng.integers(2, 160))
        a, x, y, z, disc = _case(rng, T, kind)
        a = a.astype(dtype)
        if dtype == np.float32 and rep % 2:
            a = a * np.asarray(1e4, dtype=dtype)  # the float32 floor binds
        for k in (0.2, 0.05, 0.6, 1, 3, 10**6):
            eps, strict, k_i, k_xz, k_yz, k_z = _old(a, k, x, y, z, disc)
            for n_blocks in (None, 1, 7):
                got = _kernel(a, k, x, y, z, disc, n_blocks)
                np.testing.assert_array_equal(got[0].astype(dtype), eps)
                np.testing.assert_array_equal(got[1].astype(dtype), strict)
                np.testing.assert_array_equal(got[2], k_i)
                np.testing.assert_array_equal(got[3], k_xz)
                np.testing.assert_array_equal(got[4], k_yz)
                if z:
                    np.testing.assert_array_equal(got[5], k_z)
            fused = mixed._msinf_fused(a, k, x, y, z, disc, threads=1)
            assert fused is not None
            for g, w in zip(fused, (k_i, k_xz, k_yz, k_z)):
                assert g.dtype == w.dtype
                np.testing.assert_array_equal(g, w)


def test_strata_follow_float_equality():
    """Stratum labels are equal exactly where every discrete column is ``==``:
    -0.0 and 0.0 are one stratum (a byte-wise unique would split them)."""
    a = np.array([[0.0, 1.0], [-0.0, 1.0], [0.0, 2.0], [1.0, 1.0], [-0.0, 1.0]])
    lab = mixed._strata(a, [0, 1])
    eq = (a[:, None, :] == a[None, :, :]).all(axis=2)
    np.testing.assert_array_equal(lab[:, None] == lab[None, :], eq)
    np.testing.assert_array_equal(mixed._strata(a, []), np.zeros(5, np.int64))
    rng = np.random.default_rng(0)
    b = rng.integers(-2, 3, (300, 3)).astype(float)
    lab = mixed._strata(b, [0, 1, 2])
    eq = (b[:, None, :] == b[None, :, :]).all(axis=2)
    np.testing.assert_array_equal(lab[:, None] == lab[None, :], eq)


def test_shrink32_is_strict_radius():
    """The kernel's float32 shrink is CMIknn._strict_radius bit for bit, in the
    relative, floor and one-ulp branches and at 0."""
    rng = np.random.default_rng(0)
    eps = np.concatenate(
        [
            [0.0, 1e-45, 1e-38, 1e-12, 1e-7, 1.0, 3.0e38],
            10.0 ** rng.uniform(-40, 38, 20000),
            rng.integers(1, 2000, 2000) / 1000.0,
        ]
    ).astype(np.float32)
    scale = np.concatenate([np.ones(7), 10.0 ** rng.uniform(-40, 30, 22000)]).astype(
        np.float32
    )
    want = CMIknn._strict_radius(eps, np.float32, scale)
    got = np.array([_mc._shrink32(e, s) for e, s in zip(eps, scale)], np.float32)
    np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize(
    "k", [np.float16(0.3), np.longdouble(0.3), np.inf, np.nan, 10**20, 2**62 + 1]
)
def test_fused_leaves_odd_k_to_the_per_subspace_path(k):
    """The kernel takes only the ``k`` the per-subspace kernels take
    (``_chebyshev._knn_k``); the rest returns None and falls back."""
    rng = np.random.default_rng(1)
    a, x, y, z, disc = _case(rng, 40, "mixed-z")
    assert mixed._msinf_fused(a, k, x, y, z, disc) is None


def test_fused_leaves_non_finite_input_to_the_per_subspace_path():
    rng = np.random.default_rng(2)
    a, x, y, z, disc = _case(rng, 40, "mixed-z")
    for bad in (np.inf, np.nan):
        b = a.copy()
        b[3, 0] = bad
        assert mixed._msinf_fused(b, 0.2, x, y, z, disc) is None


def _data(T=160, seed=5):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((T, 6))
    X[:, 5] = rng.integers(0, 3, T)
    X[:, 4] = np.round(X[:, 4])
    X[:, 1] += np.sin(X[:, 0]) + 0.5 * X[:, 5]
    return X


QUERIES = [(0, 1, [5]), (0, 1, [5, 4, 3]), (5, 1, [0]), (0, 5, []), (0, 5, [2])]


def _pvalues(backend="numpy", fused=True, **kw):
    ci = CMIknnMixed(
        _data(),
        discrete_cols=[5],
        device="cpu",
        backend=backend,
        seed=0,
        sig_samples=40,
        **kw,
    )
    ci._use_fused_msinf = fused
    return [ci(x, y, z) for x, y, z in QUERIES]


@pytest.mark.parametrize(
    "kw", [{}, {"k": 5, "early_stop": False}, {"transform": "uniform", "workers": 1}]
)
def test_numpy_pvalues_identical_with_and_without_the_kernel(kw, monkeypatch):
    calls = []
    real = mixed._msinf_fused
    monkeypatch.setattr(
        mixed, "_msinf_fused", lambda *a, **k: calls.append(1) or real(*a, **k)
    )
    fused = _pvalues(**kw)
    assert calls
    assert fused == _pvalues(fused=False, **kw)


def test_kernel_failure_warns_once_and_falls_back(monkeypatch):
    want = _pvalues(fused=False)

    def broken(*args):
        raise RuntimeError("cannot compile")

    monkeypatch.setattr(_numba, "_warned", set())
    monkeypatch.setattr(_mc, "_msinf_serial", broken)
    monkeypatch.setattr(_mc, "_msinf_parallel", broken)
    with pytest.warns(RuntimeWarning, match="MSinf kernel failed") as rec:
        got = _pvalues()
    assert got == want
    assert sum("MSinf kernel failed" in str(w.message) for w in rec) == 1


def test_radius_mismatch_falls_back(monkeypatch):
    """The wrapper checks the kernel's strict radii against _strict_radius and
    keeps the per-subspace path if they ever differ."""
    rng = np.random.default_rng(3)
    a, x, y, z, disc = _case(rng, 60, "mixed-z")
    monkeypatch.setattr(_numba, "_warned", set())
    monkeypatch.setattr(mixed.CMIknn, "_strict_radius", staticmethod(lambda e, *_: e))
    with pytest.warns(RuntimeWarning, match="strict radii differ"):
        assert mixed._msinf_fused(a, 0.2, x, y, z, disc) is None


def _no_parallel(*args):
    raise AssertionError("parallel kernel used")


@pytest.mark.parametrize("workers", [None, 1])
def test_workers_none_or_one_is_serial(workers, monkeypatch):
    monkeypatch.setattr(_mc, "_msinf_parallel", _no_parallel)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        _pvalues(workers=workers)


def test_parallel_build_runs_with_workers_and_matches_serial(monkeypatch):
    calls = []
    real = _mc._msinf_parallel
    monkeypatch.setattr(
        _mc, "_msinf_parallel", lambda *a: calls.append(a[-1]) or real(*a)
    )
    monkeypatch.setattr(_numba, "_parallel_setting", True)
    monkeypatch.setattr(_knn_counts, "_FORKED_AFTER_PARALLEL", False)
    par = _pvalues(workers=2)
    assert calls and all(n >= 2 for n in calls)
    assert par == _pvalues(workers=1)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
def test_child_forked_after_a_parallel_run_uses_the_serial_build(monkeypatch):
    monkeypatch.setattr(_numba, "_parallel_setting", True)
    parent = _pvalues(workers=2)
    pid = os.fork()
    if pid == 0:
        try:
            _mc._msinf_parallel = _no_parallel
            os._exit(0 if _pvalues(workers=2) == parent else 2)
        except BaseException:
            os._exit(3)
    _, status = os.waitpid(pid, 0)
    assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0


@pytest.mark.torch
@pytest.mark.parametrize("kind", ["mixed-z", "all-discrete", "discrete-xy-no-z"])
def test_torch_cpu_counts_equal_numpy(kind):
    import torch

    rng = np.random.default_rng(4)
    a, x, y, z, disc = _case(rng, 120, kind)
    want = mixed._msinf_fused(a, 0.2, x, y, z, disc)
    got = mixed._msinf_fused(torch.from_numpy(a), 0.2, x, y, z, disc)
    assert all(isinstance(g, torch.Tensor) for g in got)
    for g, w in zip(got, want):
        np.testing.assert_array_equal(g.numpy(), w)


@pytest.mark.torch
def test_torch_cpu_uses_the_kernel_and_gives_numpy_pvalues(monkeypatch):
    calls = []
    real = mixed._msinf_fused
    monkeypatch.setattr(
        mixed, "_msinf_fused", lambda *a, **k: calls.append(1) or real(*a, **k)
    )
    got = _pvalues("torch")
    assert calls
    want = _pvalues("numpy")
    assert [p for p, _ in got] == [p for p, _ in want]
    # The counts are equal; the statistic differs only by torch's and scipy's
    # digamma of the float32 counts, a few float32 ulps of terms of size 1-5.
    np.testing.assert_allclose([s for _, s in got], [s for _, s in want], atol=1e-6)
