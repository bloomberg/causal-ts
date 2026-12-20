# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""CPU CMIknn: the numba neighbour-count kernels and their threading."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import spatial

import causalts
from causalts.ci_tests import _knn_counts
from causalts.ci_tests._knn_counts import _knn_counts_parallel, _knn_counts_serial
from causalts.ci_tests.cmiknn import CMIknn


def _data(T=200, dz=1, seed=0):
    """(T, 2 + dz): x and y both driven by z."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((T, dz))
    x = z.sum(1) + rng.standard_normal(T)
    y = z.sum(1) + rng.standard_normal(T)
    return np.column_stack([x, y, z])


def _pvalue(data, workers, seed=0):
    ci = CMIknn(
        data, device="cpu", backend="numpy", workers=workers, seed=seed, sig_samples=30
    )
    return ci(0, 1, list(range(2, data.shape[1])))


def _tree_counts(a, xyz, knn):
    """The KD-tree neighbour counts the numba kernel replaces."""
    eps = spatial.cKDTree(a).query(a, k=[knn + 1], p=np.inf)[0][:, 0] * 0.999999999
    x, y, z = (np.where(xyz == v)[0] for v in (0, 1, 2))
    counts = []
    for cols in (np.r_[x, z], np.r_[y, z], z):
        if len(cols) == 0:
            counts.append(np.full(len(a), len(a)))
            continue
        s = a[:, cols]
        counts.append(
            spatial.cKDTree(s).query_ball_point(s, r=eps, p=np.inf, return_length=True)
        )
    return counts


def _parallel_kernel(*args):
    return _knn_counts_parallel(*args, 7)  # 7 row blocks: uneven block sizes


@pytest.mark.parametrize("kernel", [_knn_counts_serial, _parallel_kernel])
@pytest.mark.parametrize("seed", range(6))
def test_knn_kernel_matches_kdtree(kernel, seed):
    rng = np.random.default_rng(seed)
    T = int(rng.integers(20, 300))
    dz = seed % 4
    xyz = np.array([0, 1] + [2] * dz)
    a = rng.standard_normal((T, len(xyz)))
    if seed % 2:
        a = np.round(a, 1)  # many tied distances
    else:
        a = a.argsort(0).argsort(0).astype(float)  # the default rank transform
    knn = max(1, int(rng.choice([0.05, 0.2, 0.5]) * T))
    cols = [np.where(xyz == v)[0] for v in (0, 1, 2)]
    got = kernel(a, cols[0], cols[1], cols[2], knn)
    want = _tree_counts(a, xyz, knn)
    np.testing.assert_array_equal(got[0], want[0])
    np.testing.assert_array_equal(got[1], want[1])
    if dz:
        np.testing.assert_array_equal(got[2], want[2])


@pytest.mark.parametrize("kind", ["normal", "ties", "zeros", "huge", "tiny", "inf"])
def test_kth_smallest_is_the_exact_order_statistic(kind):
    """The bucketed selection returns np.sort(w)[k] for every k, ties and
    degenerate ranges included (an infinite or subnormal top falls back to a
    plain quickselect)."""
    from causalts.ci_tests._knn_counts import _kth_smallest

    rng = np.random.default_rng(0)
    for T in (1, 2, 7, 64, 301):
        w = np.abs(rng.standard_normal(T))
        if kind == "ties":
            w = np.round(w, 1)
        elif kind == "zeros":
            w[: T // 2 + 1] = 0.0
        elif kind == "huge":
            w *= 1e307
        elif kind == "tiny":
            w *= 1e-320
        elif kind == "inf":
            w[0] = np.inf
        hist, buf = np.empty(max(16, T), np.int64), np.empty(T)
        want = np.sort(w)
        for k in range(T):
            got = _kth_smallest(w.copy(), k, float(w.max()), hist, buf)
            assert got == want[k], (T, k)
    with pytest.raises(ValueError):
        _kth_smallest(w.copy(), T, float(w.max()), hist, buf)


def test_parallel_kernel_from_several_threads_does_not_abort(tmp_path):
    # numba's default workqueue layer aborts the process on concurrent parallel
    # launches, so run the threads in a subprocess and check it exits cleanly.
    # A private numba cache: without the lock this reliably aborts (exit 134).
    code = """
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from causalts.ci_tests.cmiknn import CMIknn
a = np.random.default_rng(0).normal(size=(500, 3))
def stat(i):
    ci = CMIknn(a, device="cpu", backend="numpy", workers=2, seed=i)
    return ci.statistic(0, 1, [2])
stat(0)
with ThreadPoolExecutor(4) as pool:
    list(pool.map(stat, range(16)))
print("ok")
"""
    env = {
        **os.environ,
        # The causalts under test, ahead of any other install on sys.path.
        "PYTHONPATH": str(Path(causalts.__file__).parents[1]),
        "NUMBA_CACHE_DIR": str(tmp_path),
    }
    run = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        cwd=tmp_path,  # "-c" puts the cwd first on sys.path
    )
    assert run.returncode == 0, run.stderr[-2000:]
    assert run.stdout.strip() == "ok"


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
def test_child_forked_while_parallel_lock_is_held_does_not_hang():
    with _knn_counts._PARALLEL_LOCK:  # as if another thread were mid-launch
        pid = os.fork()
        if pid == 0:  # child: must get a fresh lock, then exit
            ok = _knn_counts._PARALLEL_LOCK.acquire(timeout=10)
            os._exit(0 if ok else 1)
    _, status = os.waitpid(pid, 0)
    assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0


def _no_parallel(*args):
    raise AssertionError("parallel kernel used")


@pytest.mark.parametrize("workers", [None, 1])
def test_workers_none_or_one_is_serial(workers, monkeypatch):
    monkeypatch.setattr(_knn_counts, "_knn_counts_parallel", _no_parallel)
    _pvalue(_data(), workers)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
def test_child_forked_after_a_parallel_run_counts_serially():
    # GNU OpenMP aborts a forked child that starts a parallel region.
    data = _data()
    parent = _pvalue(data, workers=2)
    pid = os.fork()
    if pid == 0:
        try:
            _knn_counts._knn_counts_parallel = _no_parallel
            child = _pvalue(data, workers=2)
            os._exit(0 if child == parent else 2)
        except BaseException:
            os._exit(3)
    _, status = os.waitpid(pid, 0)
    assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0


def test_cached_njit_falls_back_without_a_cache_locator():
    # A function with no source file has nowhere to cache, which is what numba
    # sees with read-only site-packages and HOME: njit(cache=True) raises there.
    from causalts.ci_tests._knn_counts import _cached_njit

    namespace = {}
    exec("def add_one(x):\n    return x + 1\n", namespace)
    assert _cached_njit()(namespace["add_one"])(1) == 2
