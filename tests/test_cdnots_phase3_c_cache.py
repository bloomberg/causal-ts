# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Phase three reuses the C-only terms of the orientation score.

``infer_nonsta_dir`` keeps the C kernel and the pseudo-inverse of
``K_C + lambda I`` for the last C it saw, instead of rebuilding them for every
candidate. A cached call must give exactly the value of a fresh one, a
different C must not reuse the entry, and nothing stays cached after a run.
"""

import numpy as np
import pandas as pd
import pytest

import causalts.cdnots.phase3_utils as P
from causalts.ci_tests.parcorr import ParCorr


def _frames(T, seed):
    rng = np.random.default_rng(seed)
    x = pd.DataFrame(rng.normal(size=(T, 2)))
    y = pd.DataFrame(rng.normal(size=(T, 1)) + 0.5 * x.iloc[:, :1].to_numpy())
    return x, y


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_cached_equals_fresh(backend):
    if backend == "torch":
        pytest.importorskip("torch")
    T = 60
    c = pd.DataFrame(P.make_c_array(T, "linear"))
    x1, y1 = _frames(T, 1)
    x2, y2 = _frames(T, 2)
    fresh = P.infer_nonsta_dir(x2, y2, c, backend=backend)  # no caching here
    with P._caching_c_terms():
        P.infer_nonsta_dir(x1, y1, c, backend=backend)  # fills the cache
        assert len(P._c_state().cache) == 1
        cached = P.infer_nonsta_dir(x2, y2, c, backend=backend)
        assert cached == fresh  # bit-identical, not approximately equal

        # another C replaces the entry instead of reusing it
        c2 = pd.DataFrame(np.c_[np.arange(T, dtype=float) ** 2])
        with_c2 = P.infer_nonsta_dir(x2, y2, c2, backend=backend)
        assert len(P._c_state().cache) == 1
    assert P._c_state().cache == {}
    assert with_c2 == P.infer_nonsta_dir(x2, y2, c2, backend=backend)


def test_direct_call_does_not_cache():
    """Outside phase three, infer_nonsta_dir must not keep T x T arrays."""
    T = 40
    c = pd.DataFrame(P.make_c_array(T, "linear"))
    x, y = _frames(T, 4)
    P._c_state().cache.clear()
    P.infer_nonsta_dir(x, y, c, backend="numpy")
    assert P._c_state().cache == {}


def test_cache_empty_after_run():
    rng = np.random.default_rng(0)
    T = 120
    e = rng.normal(size=(T, 3))
    x = e.copy()
    x[:, 0] += np.linspace(0, 2, T)
    x[:, 1] = 0.9 * x[:, 0] + 0.3 * e[:, 1]
    x[:, 2] = 0.7 * x[:, 1] + 0.5 * e[:, 2]
    df = pd.DataFrame(x, columns=list("abc"))
    P.run_cdnots(df, ParCorr(df.values, backend="numpy"), num_lags=1)
    assert P._c_state().cache == {}


def test_cache_empty_after_phase_three_raises(monkeypatch):
    """An exception after the cache is filled must not leave the T x T terms
    behind (on a GPU they would hold device memory after discovery exits)."""
    real = P.infer_nonsta_dir
    calls = []

    def fill_then_fail(*args, **kwargs):
        calls.append(real(*args, **kwargs))  # fills the cache
        assert P._c_state().cache
        raise RuntimeError("score failed")

    monkeypatch.setattr(P, "infer_nonsta_dir", fill_then_fail)
    # a fork with shifting means: C-adjacent, with lag-0 edges for phase three
    rng = np.random.default_rng(3)
    n = 400
    t = np.arange(n) / n
    a = rng.standard_normal(n) + 3 * t
    b = a + rng.standard_normal(n) + 2 * t
    c = a + rng.standard_normal(n) - 2 * t
    df = pd.DataFrame({"a": a, "b": b, "c": c})
    with pytest.raises(RuntimeError, match="score failed"):
        P.run_cdnots(df, ParCorr(df.values, backend="numpy"), num_lags=1)
    assert calls  # phase three ran and filled the cache before failing
    assert P._c_state().cache == {}


def test_cache_key_uses_the_resolved_device():
    """The same C on another device (e.g. "cuda:1" vs "cuda:0", both reached
    through the alias "cuda") must not reuse the first device's arrays. The
    key follows the backend's device_of, not the device argument."""
    from causalts.ci_tests._backend import get_backend

    base = get_backend("numpy")

    class OnDevice:
        def __init__(self, label):
            self.label = label

        def device_of(self, a):
            return self.label

        def __getattr__(self, name):
            return getattr(base, name)

    T = 30
    c = np.arange(T, dtype=float)[:, None]
    tc = base.asarray(c, dtype=base.xp.float32)
    fdt = base.default_float()
    with P._caching_c_terms():
        first = P._c_terms(OnDevice("cuda:0"), tc, c, "cpu", fdt, 2)
        again = P._c_terms(OnDevice("cuda:0"), tc, c, "cpu", fdt, 2)
        assert again[0] is first[0] and again[1] is first[1]  # cache hit
        other = P._c_terms(OnDevice("cuda:1"), tc, c, "cpu", fdt, 2)
        assert other[0] is not first[0]  # rebuilt for the other device
        (key,) = P._c_state().cache
        assert "cuda:1" in key
    assert P._c_state().cache == {}


def test_cache_state_is_per_thread():
    """A thread's phase-three cache is invisible to another thread: a direct
    call there does not cache, and its own block keeps its own entry."""
    import threading

    T = 30
    c = pd.DataFrame(P.make_c_array(T, "linear"))
    x, y = _frames(T, 5)
    seen = {}

    def other():
        seen["depth"] = P._c_state().depth
        P.infer_nonsta_dir(x, y, c, backend="numpy")  # direct call: no cache
        seen["direct"] = dict(P._c_state().cache)
        with P._caching_c_terms():
            P.infer_nonsta_dir(x, y, c, backend="numpy")
            seen["own"] = len(P._c_state().cache)
        seen["after"] = dict(P._c_state().cache)

    with P._caching_c_terms():
        P.infer_nonsta_dir(x, y, c, backend="numpy")
        mine = dict(P._c_state().cache)
        th = threading.Thread(target=other)
        th.start()
        th.join()
        assert P._c_state().cache == mine  # untouched by the other thread
    assert seen == {"depth": 0, "direct": {}, "own": 1, "after": {}}
    assert P._c_state().cache == {} and P._c_state().depth == 0
