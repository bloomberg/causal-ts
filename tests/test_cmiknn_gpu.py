# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for CMIknn (k-NN CMI) conditional independence test."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import scipy

from causalts.ci_tests import CMIknn

#: The removed CMIKNN's answers to the queries the parity tests below compared
#: it with, recorded with it just before its removal (tests/golden).
LEGACY = json.loads(
    (Path(__file__).parent / "golden" / "legacy_ci_parity.json").read_text()
)

_REC = LEGACY["_meta"]


def _minor(version):
    return version.split(".")[:2]


#: CMIKNN's shuffle-test answers depend on NumPy's Generator stream and SciPy's
#: digamma, which may change between releases: the tests compare with them only
#: under the versions they were recorded with (their other checks always run).
SAME_STREAM = _minor(np.__version__) == _minor(_REC["numpy"]) and _minor(
    scipy.__version__
) == _minor(_REC["scipy"])

DEVICE = "cpu"


def test_unconditional_independent():
    rng = np.random.default_rng(42)
    x = rng.standard_normal(80).astype(np.float32)
    y = rng.standard_normal(80).astype(np.float32)
    data = np.column_stack([x, y])
    ci = CMIknn(data, device=DEVICE, sig_samples=20)
    p, stat = ci(0, 1)
    assert 0 <= p <= 1


def test_conditional_independent(independent_data):
    data = independent_data(n=80)
    ci = CMIknn(data, device=DEVICE, sig_samples=20)
    p, stat = ci(0, 1, [2])
    assert 0 <= p <= 1


def test_conditional_dependent(dependent_data):
    data = dependent_data(n=80)
    ci = CMIknn(data, device=DEVICE, sig_samples=20)
    p, stat = ci(0, 1, [2])
    assert 0 <= p <= 1


def test_cache(independent_data):
    data = independent_data(n=60)
    ci = CMIknn(data, device=DEVICE, sig_samples=20)
    p1, s1 = ci(0, 1, [2])
    n_after = ci.n_actual_tests
    p2, s2 = ci(0, 1, [2])
    assert p1 == p2 and s1 == s2
    assert ci.n_actual_tests == n_after


def _float32(cls):
    """``cls`` on the CUDA code path (float32 arrays), run on CPU."""
    return type(f"_Float32{cls.__name__}", (cls,), {"_float_dtype": _xp_float32})


def _xp_float32(self):
    return self._be.xp.float32


_Float32CMIknnGPU = _float32(CMIknn)


@pytest.fixture(params=["torch", "numpy"])
def backend(request):
    if request.param == "torch":
        pytest.importorskip("torch")
    return request.param


def _tie_data(kind, T=120):
    rng = np.random.default_rng(3)
    if kind == "continuous":
        data = rng.standard_normal((T, 5))
    else:  # few distinct values: heavy ties before jitter
        data = rng.integers(0, 3, size=(T, 5)).astype(float)
    data[:, 1] += 0.5 * data[:, 0] + data[:, 2]
    return data


@pytest.mark.parametrize(
    "kind,transform",
    [
        ("continuous", "ranks"),
        ("continuous", "uniform"),
        ("continuous", "standardize"),
        ("ties", "ranks"),
        ("ties", "uniform"),
    ],
)
def test_float32_path_matches_float64(kind, transform, backend):
    # In float32 the eps * (1 - 1e-9) shrink rounds to 1.0; dropping it counts
    # boundary ties and puts the CUDA statistic ~0.1 lower at T=100.
    # ("ties", "standardize") is left out: float32 cannot hold the 1e-6
    # tie-breaking jitter on standardized discrete values, so ties remain.
    data = _tie_data(kind)
    out = []
    for cls in (CMIknn, _Float32CMIknnGPU):
        ci = cls(
            data,
            device="cpu",
            seed=0,
            sig_samples=50,
            transform=transform,
            backend=backend,
        )
        out.append([ci(0, 1, [2, 3]), ci(4, 1, [2, 3]), ci(0, 4)])
    f64, f32 = np.array(out[0]), np.array(out[1])
    np.testing.assert_allclose(f32[:, 1], f64[:, 1], atol=1e-5)
    if backend == "torch":
        # p-values may move by a surrogate or two: the float32 statistic can
        # rank a surrogate differently (the shuffle neighbours are searched in
        # float64 either way). float32 is a CUDA-only (torch) path, so only
        # torch is held to this.
        np.testing.assert_allclose(f32[:, 0], f64[:, 0], atol=0.05)


def test_cpu_path_matches_tigramite(backend):
    tigramite_cmiknn = pytest.importorskip("tigramite.independence_tests.cmiknn")
    data = _tie_data("continuous", T=200)
    arr = data[:, [0, 1, 2, 3]].T.copy()
    xyz = np.array([0, 1, 2, 2])
    ours = CMIknn(data, device="cpu", backend=backend)
    ours.random_state = np.random.default_rng(5)
    ref = tigramite_cmiknn.CMIknn(knn=0.2, transform="ranks", workers=1)
    ref.random_state = np.random.default_rng(5)
    assert ours._cmi_estimate(arr.copy(), xyz) == pytest.approx(
        ref.get_dependence_measure(arr.copy(), xyz), abs=1e-5
    )


@pytest.mark.parametrize("transform", ["ranks", "uniform", "standardize"])
def test_chunked_knn_matches_unchunked(transform, backend):
    """T > chunk_size (default 4096) takes the chunked k-NN path: its radii
    must keep the data's dtype (they were float32 even on CPU)."""
    data = _tie_data("ties", T=300)
    arr = data[:, [0, 1, 2, 3]].T.copy()
    xyz = np.array([0, 1, 2, 2])
    kw = dict(device="cpu", transform=transform, backend=backend)
    full = CMIknn(data, **kw)
    chunked = CMIknn(data, chunk_size=64, **kw)
    assert chunked._cmi_estimate(arr.copy(), xyz) == full._cmi_estimate(arr.copy(), xyz)


@pytest.mark.parametrize("transform", ["uniform", "standardize"])
def test_float32_small_radius_integer_k(transform, backend):
    """A small integer k gives radii well below 1, where a purely relative float32
    shrink is smaller than the absolute rounding of O(1) coordinates."""
    rng = np.random.default_rng(1)
    data = rng.standard_normal((1000, 4))
    data[:, 1] += 0.5 * data[:, 0]
    arr = data[:, [0, 1, 2, 3]].T.copy()
    xyz = np.array([0, 1, 2, 2])
    vals = [
        cls(
            data, device="cpu", k=1, transform=transform, backend=backend
        )._cmi_estimate(arr.copy(), xyz)
        for cls in (CMIknn, _Float32CMIknnGPU)
    ]
    assert vals[1] == pytest.approx(vals[0], abs=1e-5)


def test_mixed_float32_path_matches_float64_uniform(backend):
    """CMIknnMixed's discrete-aware counts in float32 (CUDA) agree with
    float64 under the 'uniform' transform, which one ulp did not cover."""
    from causalts.ci_tests.cmiknn_mixed import CMIknnMixed

    _Float32Mixed = _float32(CMIknnMixed)

    rng = np.random.default_rng(2)
    T = 400
    d = rng.integers(0, 3, T).astype(float)
    x = rng.standard_normal(T) + d
    y = 0.6 * x + rng.standard_normal(T)
    z = rng.standard_normal(T)
    data = np.column_stack([x, y, z, d])
    out = []
    for cls in (CMIknnMixed, _Float32Mixed):
        ci = cls(
            data,
            [3],
            device="cpu",
            seed=0,
            sig_samples=50,
            transform="uniform",
            backend=backend,
        )
        out.append([ci(0, 1, [2, 3]), ci(0, 3, [2]), ci(1, 2, [3])])
    f64, f32 = np.array(out[0]), np.array(out[1])
    np.testing.assert_allclose(f32[:, 1], f64[:, 1], atol=1e-5)
    np.testing.assert_allclose(f32[:, 0], f64[:, 0], atol=0.05)


def test_float32_radius_below_floor_stays_positive(backend):
    """A positive radius at or below the float32 floor (tiny-scale data with
    transform=None) is shrunk by one ulp: not negative (counts 0, digamma
    -inf) and not 0 (the ball collapses to the point, biasing CMI up)."""
    eps = np.array([0.0, 1e-8, 3e-7, 1.0], dtype=np.float32)  # floor ~4.8e-7
    if backend == "torch":
        import torch

        out = CMIknn._strict_radius(torch.from_numpy(eps), torch.float32).numpy()
    else:
        out = CMIknn._strict_radius(eps, np.float32)
    assert out.dtype == np.float32
    assert out[0] == 0 and out[3] < 1.0
    tiny = eps[1:3]
    np.testing.assert_array_equal(out[1:3], np.nextafter(tiny, np.float32(0)))
    rng = np.random.default_rng(4)
    data = 1e-7 * rng.standard_normal((200, 4))
    arr = data.T.copy()
    xyz = np.array([0, 1, 2, 2])
    vals = [
        cls(data, device="cpu", transform=None, backend=backend)._cmi_estimate(
            arr.copy(), xyz
        )
        for cls in (CMIknn, _Float32CMIknnGPU)
    ]
    assert np.isfinite(vals[1]) and abs(vals[1] - vals[0]) < 0.02, vals


@pytest.mark.parametrize("scale", [1e-6, 1e-3, 1e3])
def test_float32_floor_scales_with_the_data(scale, backend):
    """transform=None on data of any scale: the float32 floor follows the
    coordinate magnitude, so it neither removes interior neighbours (tiny
    data; a fixed ~1e-6 floor gave 4.11 vs 0.015 at scale 1e-6) nor stays
    below rounding (large data)."""
    data = scale * np.random.default_rng(4).standard_normal((200, 4))
    arr = data.T.copy()
    xyz = np.array([0, 1, 2, 2])
    vals = [
        cls(data, device="cpu", transform=None, backend=backend)._cmi_estimate(
            arr.copy(), xyz
        )
        for cls in (CMIknn, _Float32CMIknnGPU)
    ]
    assert abs(vals[1] - vals[0]) < 0.02, vals


@pytest.mark.parametrize(
    "transform,device,expected",
    [
        ("ranks", "cuda", "float32"),
        ("uniform", "cuda:0", "float32"),
        (None, "cuda", "float64"),
        ("standardize", "cuda", "float64"),
        ("ranks", "cpu", "float64"),
    ],
)
def test_float32_only_for_grid_transforms_on_cuda(transform, device, expected):
    """CUDA uses float32 only under 'ranks'/'uniform' (distances on a grid far
    above float32 rounding). transform=None or 'standardize' run in float64:
    e.g. integer data with 1e-8 noise gave CMI 2.34 in float32 vs 0.003."""
    ci = CMIknn(_tie_data("continuous"), device="cpu", transform=transform)
    ci.device = device  # dtype choice only; nothing runs on the device
    assert ci._float_dtype() == getattr(ci._be.xp, expected)


@pytest.mark.parametrize("mixed", [False, True])
def test_float32_floor_ignores_a_far_outlier(mixed, backend):
    """The float32 floor is per point: one outlier (transform=None) must not
    shrink every other point's radius. A global floor gave CMI 4.09 vs 0.015.
    The outlier's own count stays wrong in float32 (at 2e6 float32 steps by
    0.125, coarser than the gaps between its neighbours' distances), which
    moves the mean by at most ~(digamma(k) + 0.58) / T = 0.021 here."""
    from causalts.ci_tests.cmiknn_mixed import CMIknnMixed

    data = np.random.default_rng(4).normal(size=(200, 4))
    data[-1, 0] = 2e6
    if mixed:
        data = np.column_stack([data, np.arange(200) % 3])
        classes, args = (CMIknnMixed, _float32(CMIknnMixed)), ([4],)
        test = (0, 1, [2, 4])
    else:
        classes, args, test = (CMIknn, _Float32CMIknnGPU), (), (0, 1, [2, 3])
    vals = [
        cls(
            data,
            *args,
            device="cpu",
            seed=0,
            sig_samples=20,
            transform=None,
            backend=backend,
        )(*test)[1]
        for cls in classes
    ]
    assert abs(vals[1] - vals[0]) < 0.03, vals


def test_mixed_float32_tiny_scale_matches_float64(backend):
    from causalts.ci_tests.cmiknn_mixed import CMIknnMixed

    _Float32Mixed = _float32(CMIknnMixed)

    rng = np.random.default_rng(5)
    T = 300
    d = rng.integers(0, 3, T).astype(float) * 1000  # large codes: not the scale
    x = 1e-6 * (rng.standard_normal(T) + d / 1000)
    y = 0.6 * x + 1e-6 * rng.standard_normal(T)
    z = 1e-6 * rng.standard_normal(T)
    data = np.column_stack([x, y, z, d])
    out = []
    for cls in (CMIknnMixed, _Float32Mixed):
        ci = cls(
            data,
            [3],
            device="cpu",
            seed=0,
            sig_samples=20,
            transform=None,
            backend=backend,
        )
        out.append([ci(0, 1, [2, 3])[1], ci(0, 3, [2])[1]])
    np.testing.assert_allclose(out[1], out[0], atol=0.02)


def _chain(T, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((T, 5))
    x[:, 1] += 0.6 * x[:, 0]
    x[:, 2] += 0.5 * x[:, 1]
    x[:, 3] += 0.3 * x[:, 2] + 0.2 * x[:, 0]
    x[:, 4] += 0.15 * x[:, 3]
    return x


def test_shuffle_neighbours_break_ties_by_index(backend):
    # Rank-transformed Z with |Z| = 2 has many ties at the k-th max-norm
    # distance; of a tie group the lowest row indices are kept, on every
    # backend, as in CMIknn, so both draw the same null.
    data = _chain(150)
    z = data[:, [2, 3]].argsort(axis=0).argsort(axis=0).astype(np.float64)
    ci = CMIknn(data, device="cpu", backend=backend)
    d = np.abs(z[:, None, :] - z[None, :, :]).max(axis=2)
    want = np.argsort(d, axis=1, kind="stable")[:, :5]
    np.testing.assert_array_equal(ci._shuffle_neighbours(z), want)


def test_nn_shuffle_surrogates_match_cmiknn(monkeypatch, backend):
    # Same seed: the former CMIKNN and CMIknn draw the same permutations and
    # compute the same surrogate statistic from each (raw X permuted, then
    # jittered and re-ranked, so values the restricted permutation repeats are
    # not tied). CMIKNN's side is frozen in LEGACY["nn_shuffle"].
    perms = {"gpu": []}
    stats = {"gpu": []}
    rp_gpu = CMIknn._restricted_permutation
    st_gpu = CMIknn._cmi_from_gpu_tensor

    def rec(key, store, fn):
        def wrapped(*a, **k):
            out = fn(*a, **k)
            store[key].append(np.array(out, dtype=float))
            return out

        return wrapped

    monkeypatch.setattr(
        CMIknn, "_restricted_permutation", staticmethod(rec("gpu", perms, rp_gpu))
    )
    monkeypatch.setattr(CMIknn, "_cmi_from_gpu_tensor", rec("gpu", stats, st_gpu))

    old = LEGACY["nn_shuffle"]
    data = _chain(150)
    kw = dict(seed=3, sig_samples=15, early_stop=False)
    b = CMIknn(data, device="cpu", backend=backend, **kw)(1, 4, [2, 3])
    assert len(perms["gpu"]) == old["n_perms"] == 15
    got = np.asarray(perms["gpu"], dtype=np.int64)
    assert list(got.shape) == old["perms_shape"]
    # CMIKNN recorded the observed statistic first, then one per surrogate.
    assert len(old["stats"]) == 16 and len(stats["gpu"]) == 15
    if SAME_STREAM:
        assert hashlib.sha256(got.tobytes()).hexdigest() == old["perms_sha256"]
        # equal counts, and digamma in float64 in both
        np.testing.assert_allclose(old["stats"][1:], stats["gpu"], rtol=0, atol=1e-12)
        assert old["pval"] == b[0]
        assert old["stat"] == pytest.approx(b[1], rel=0, abs=1e-12)


@pytest.mark.parametrize(
    "z,T",
    # |Z| = 0 with T % 3 != 0: the block shuffle puts the tail at a random
    # block boundary, as CMIknn does
    [([2], 120), ([2, 3], 120), ([0, 2, 3], 120), ([], 121), ([], 122)],
)
def test_p_values_match_cmiknn_per_seed(z, T, backend):
    data = _chain(T)
    for seed in (0, 1):
        kw = dict(seed=seed, sig_samples=20, early_stop=False)
        b = CMIknn(data, device="cpu", backend=backend, **kw)(1, 4, z)
        ref = CMIknn(data, device="cpu", backend="numpy", **kw)(1, 4, z)
        assert b[0] == ref[0]  # the backends draw the same stream
        if SAME_STREAM:
            assert LEGACY["cmiknn_per_seed"][f"{z}-{T}-{seed}"] == b[0]  # CMIKNN's


def test_early_stop_matches_cmiknn_per_seed(backend):
    # Default early stopping: both stop at the same surrogate, so a run of
    # queries on one instance stays on the same random stream. CMIKNN's answers
    # (CMIKNN(data, seed=0, sig_samples=100)) are frozen.
    data = _chain(121)
    queries = [(0, 4, []), (1, 4, []), (0, 2, [1]), (1, 4, [2, 3]), (0, 3, [1, 2])]
    b = CMIknn(data, seed=0, sig_samples=100, device="cpu", backend=backend)
    ref = CMIknn(data, seed=0, sig_samples=100, device="cpu", backend="numpy")
    got = [b(*q)[0] for q in queries]
    assert got == [ref(*q)[0] for q in queries]
    if SAME_STREAM:
        assert LEGACY["cmiknn_early_stop"] == got


def test_digamma_cmi_in_float64(backend):
    # Counts arrive as float32; the statistic must still be CMIknn's float64
    # value. In float32 two count vectors can give the same mean, and a
    # surrogate 5e-7 below the observed statistic counted as >= it (one
    # seed in 40 at T=300, |Z| = 1).
    from scipy import special

    rng = np.random.default_rng(0)
    T, knn = 300, 60
    k_xz, k_yz = rng.integers(knn, 200, size=(2, T))
    k_z = np.maximum(k_xz, k_yz) + rng.integers(0, 50, size=T)
    ci = CMIknn(_chain(T), device="cpu", backend=backend)
    be = ci._be
    counts = [
        be.asarray(c.astype(np.float32), device=ci.device) for c in (k_z, k_xz, k_yz)
    ]
    want = (
        special.digamma(knn)
        - (special.digamma(k_xz) + special.digamma(k_yz) - special.digamma(k_z)).mean()
    )
    assert ci._digamma_cmi(knn, *counts) == pytest.approx(want, rel=0, abs=1e-14)
