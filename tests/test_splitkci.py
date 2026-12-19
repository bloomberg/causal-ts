# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for SplitKCI GPU conditional independence test."""

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from torch.profiler import ProfilerActivity, profile

from causalts.ci_tests import SplitKCI
from causalts.ci_tests.splitkci import (
    _wild_bootstrap_pvalue,
    splitkci_cind,
    splitkci_uind,
)

DEVICE = "cpu"


def test_unconditional_independent():
    rng = np.random.default_rng(42)
    x = rng.standard_normal(100).astype(np.float32)
    y = rng.standard_normal(100).astype(np.float32)
    data = np.column_stack([x, y])
    ci = SplitKCI(data, device=DEVICE)
    p, stat = ci(0, 1)
    assert isinstance(p, float)
    assert isinstance(stat, float)
    assert 0 <= p <= 1
    assert p > 0.01


def test_conditional_independent(independent_data):
    data = independent_data(n=150)
    ci = SplitKCI(data, device=DEVICE, pval_method="gamma")
    p, stat = ci(0, 1, [2])
    assert 0 <= p <= 1


def test_conditional_dependent(dependent_data):
    data = dependent_data(n=150)
    ci = SplitKCI(data, device=DEVICE, pval_method="gamma")
    p, stat = ci(0, 1, [2])
    assert 0 <= p <= 1


def test_cache(independent_data):
    data = independent_data(n=80)
    ci = SplitKCI(data, device=DEVICE)
    p1, s1 = ci(0, 1, [2])
    n_tests_after_first = ci.n_actual_tests
    p2, s2 = ci(0, 1, [2])
    assert p1 == p2 and s1 == s2
    assert ci.n_actual_tests == n_tests_after_first


def test_wild_bootstrap(independent_data):
    data = independent_data(n=100)
    ci = SplitKCI(data, device=DEVICE, pval_method="wild_bootstrap", n_bootstrap=50)
    p, stat = ci(0, 1, [2])
    assert 0 <= p <= 1


def _reference_wild_bootstrap(stat, K, L, n_samples=500, chunk_size=500, seed=None):
    """Original batched-(batch, n, n) implementation for small-n comparison."""
    n = K.shape[0]
    device = K.device
    dtype = torch.result_type(K, L)
    K = K.to(dtype)
    L = L.to(dtype)
    gen = torch.Generator()
    if seed is None:
        gen.seed()
    else:
        gen.manual_seed(seed)
    all_q = []
    all_stats = []
    for start in range(0, n_samples, chunk_size):
        batch = min(start + chunk_size, n_samples) - start
        Q = (
            2
            * torch.randint(0, 2, (batch, n), generator=gen, device="cpu")
            .to(dtype=dtype)
            .to(device)
            - 1
        )
        QQ = Q.unsqueeze(2) * Q.unsqueeze(1)
        KQ = QQ * K.unsqueeze(0)
        boot_stats = torch.einsum("bij,ij->b", KQ, L) / (n**2)
        all_q.append(Q)
        all_stats.append(boot_stats)
    q_cat = torch.cat(all_q, dim=0)
    stats_cat = torch.cat(all_stats, dim=0)
    pval = (stats_cat > stat).sum().item() / n_samples
    return pval, q_cat, stats_cat


def test_wild_bootstrap_no_batch_nn_allocations():
    """A multirow batch must not allocate (batch, n, n) intermediates on CPU."""
    n = 120
    batch = 10
    gen = torch.Generator().manual_seed(0)
    K = torch.randn(n, n, generator=gen)
    L = torch.randn(n, n, generator=gen)
    stat = (K * L).sum() / (n**2)

    batch_nn_elems = batch * n * n
    batch_nn_bytes = batch_nn_elems * K.element_size()

    max_allocs = []
    for n_samples in (20, 60):
        with profile(
            activities=[ProfilerActivity.CPU],
            profile_memory=True,
            record_shapes=True,
        ) as prof:
            _wild_bootstrap_pvalue(
                stat, K, L, n_samples=n_samples, chunk_size=batch, seed=1
            )

        oversized_shapes = []
        for evt in prof.key_averages(group_by_input_shape=True):
            if evt.cpu_memory_usage <= 0 and evt.self_cpu_memory_usage <= 0:
                continue
            for shape in evt.input_shapes:
                if shape and (len(shape) >= 3 or math.prod(shape) >= batch_nn_elems):
                    oversized_shapes.append((evt.key, shape, evt.cpu_memory_usage))

        assert (
            not oversized_shapes
        ), f"Found (batch, n, n)-scale ops: {oversized_shapes}"

        max_single_alloc = max(
            (evt.cpu_memory_usage for evt in prof.events() if evt.cpu_memory_usage > 0),
            default=0,
        )
        assert max_single_alloc < batch_nn_bytes
        max_allocs.append(max_single_alloc)

    # Single-allocation bound stays flat when n_samples triples at fixed chunk_size.
    assert max_allocs[0] == max_allocs[1]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("seed", [0, 1, 42])
@pytest.mark.parametrize("chunk_size", [1, 7, 20, 50])
def test_wild_bootstrap_matches_reference_across_chunks_seeds_dtypes(
    dtype, seed, chunk_size
):
    n = 24
    n_samples = 20
    data_gen = torch.Generator().manual_seed(99)
    A = torch.randn(n, 3, generator=data_gen, dtype=dtype)
    B = torch.randn(n, 2, generator=data_gen, dtype=dtype)
    K = torch.exp(-torch.cdist(A, A) ** 2)
    L = torch.exp(-torch.cdist(B, B) ** 2)
    K = K - K.mean(0) - K.mean(1, keepdim=True) + K.mean()
    L = L - L.mean(0) - L.mean(1, keepdim=True) + L.mean()

    # Probe reference distribution and pick a threshold separated from all draws
    # so tiny floating-point reduction differences cannot cross it.
    _, q_ref, ref_stats = _reference_wild_bootstrap(
        torch.tensor(0.0, dtype=dtype),
        K,
        L,
        n_samples=n_samples,
        chunk_size=n_samples,
        seed=seed,
    )
    sorted_stats, _ = torch.sort(ref_stats)
    diffs = sorted_stats[1:] - sorted_stats[:-1]
    gap_idx = int(torch.argmax(diffs).item())
    stat = ((sorted_stats[gap_idx] + sorted_stats[gap_idx + 1]) / 2).to(dtype)

    ref_p, q_chunked, ref_chunk_stats = _reference_wild_bootstrap(
        stat, K, L, n_samples=n_samples, chunk_size=chunk_size, seed=seed
    )
    assert torch.equal(q_chunked, q_ref)

    KL = K * L
    quad_stats = ((q_chunked.to(dtype) @ KL) * q_chunked.to(dtype)).sum(dim=1) / (n**2)
    tol = (
        dict(rtol=1e-5, atol=1e-6)
        if dtype == torch.float32
        else dict(rtol=1e-12, atol=1e-13)
    )
    torch.testing.assert_close(quad_stats, ref_chunk_stats, **tol)

    got_p = _wild_bootstrap_pvalue(
        stat, K, L, n_samples=n_samples, chunk_size=chunk_size, seed=seed
    )
    assert round(got_p * n_samples) == round(ref_p * n_samples)
    assert got_p == ref_p


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_wild_bootstrap_strict_greater_on_exact_dyadic_ties(dtype):
    """Exact IEEE-754 dyadic fixture verifying strict `>` excludes ties."""
    n = 4
    K = torch.eye(n, dtype=dtype)
    K[0, 1] = K[1, 0] = 0.5
    K[2, 3] = K[3, 2] = 1.0
    L = torch.ones((n, n), dtype=dtype)
    # KL has 1s on diagonal, 0.5 at (0,1)/(1,0), 1.0 at (2,3)/(3,2), so for
    # Q in {-1, +1}^4, Q^T KL Q / 16 takes exact values in {1, 3, 5, 7} / 16.
    stat = torch.tensor(5.0 / 16.0, dtype=dtype)

    n_samples = 40
    chunk_size = 13
    seed = 5
    ref_p, q_ref, ref_stats = _reference_wild_bootstrap(
        stat, K, L, n_samples=n_samples, chunk_size=chunk_size, seed=seed
    )
    # Confirm fixture actually hits both ties (== stat) and exceedances (> stat).
    assert (ref_stats == stat).any()
    assert (ref_stats > stat).any()
    assert (ref_stats >= stat).sum() > (ref_stats > stat).sum()

    got_p = _wild_bootstrap_pvalue(
        stat, K, L, n_samples=n_samples, chunk_size=chunk_size, seed=seed
    )
    assert got_p == ref_p


def test_wild_bootstrap_mixed_dtype_kernels():
    n = 12
    gen = torch.Generator().manual_seed(11)
    K = torch.randn(n, n, generator=gen, dtype=torch.float32)
    L = torch.randn(n, n, generator=gen, dtype=torch.float64)
    stat = torch.tensor(0.0, dtype=torch.float64)
    ref_p, _, _ = _reference_wild_bootstrap(
        stat, K, L, n_samples=25, chunk_size=10, seed=3
    )
    got_p = _wild_bootstrap_pvalue(stat, K, L, n_samples=25, chunk_size=10, seed=3)
    assert got_p == ref_p


_ACCEL = (
    "cuda"
    if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available() else None
)


@pytest.mark.skipif(_ACCEL is None, reason="needs a CUDA or MPS device")
def test_wild_bootstrap_accelerator_matches_cpu_exact_fixture():
    n = 4
    K_cpu = torch.eye(n, dtype=torch.float32)
    K_cpu[0, 1] = K_cpu[1, 0] = 0.5
    K_cpu[2, 3] = K_cpu[3, 2] = 1.0
    L_cpu = torch.ones((n, n), dtype=torch.float32)
    stat_cpu = torch.tensor(5.0 / 16.0, dtype=torch.float32)

    p_cpu = _wild_bootstrap_pvalue(
        stat_cpu, K_cpu, L_cpu, n_samples=40, chunk_size=13, seed=5
    )
    p_acc = _wild_bootstrap_pvalue(
        stat_cpu.to(_ACCEL),
        K_cpu.to(_ACCEL),
        L_cpu.to(_ACCEL),
        n_samples=40,
        chunk_size=13,
        seed=5,
    )
    assert p_acc == p_cpu


def test_splitkci_gamma_default_and_seeded_bootstrap_repeatability(independent_data):
    data = independent_data(n=80)
    ci_default = SplitKCI(data, device=DEVICE)
    assert ci_default.pval_method == "gamma"

    x = torch.tensor(data[:, 0], dtype=torch.float32)
    y = torch.tensor(data[:, 1], dtype=torch.float32)
    z = torch.tensor(data[:, 2:3], dtype=torch.float32)

    u1 = splitkci_uind(x, y, pval_method="bootstrap", n_bootstrap=50, boot_seed=17)
    u2 = splitkci_uind(x, y, pval_method="bootstrap", n_bootstrap=50, boot_seed=17)
    assert u1 == u2

    c1 = splitkci_cind(
        x, y, z, pval_method="bootstrap", n_bootstrap=50, seed=42, boot_seed=17
    )
    c2 = splitkci_cind(
        x, y, z, pval_method="bootstrap", n_bootstrap=50, seed=42, boot_seed=17
    )
    assert c1 == c2


@pytest.mark.parametrize(
    ("kwargs", "option_name"),
    [
        ({"pval_method": "gama"}, "pval_method"),
        ({"pval_method": True}, "pval_method"),
        ({"bandwidth": "silverman"}, "bandwidth"),
        ({"bandwidth": "1.0"}, "bandwidth"),
        ({"bandwidth": 0}, "bandwidth"),
        ({"bandwidth": -1.5}, "bandwidth"),
        ({"bandwidth": float("nan")}, "bandwidth"),
        ({"bandwidth": float("inf")}, "bandwidth"),
        ({"bandwidth": True}, "bandwidth"),
    ],
)
def test_splitkci_invalid_options(kwargs, option_name):
    data = np.random.default_rng(0).standard_normal((60, 3)).astype(np.float32)
    with pytest.raises(ValueError, match=option_name):
        SplitKCI(data, device=DEVICE, **kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"pval_method": "gamma"},
        {"pval_method": "hbe"},
        {"pval_method": "bootstrap", "n_bootstrap": 20},
        {"pval_method": "wild_bootstrap", "n_bootstrap": 20},
        {"bandwidth": "median"},
        {"bandwidth": 1.5},
        {"bandwidth": np.float32(0.8)},
    ],
)
def test_splitkci_valid_options(independent_data, kwargs):
    data = independent_data(n=80)
    ci = SplitKCI(data, device=DEVICE, **kwargs)
    p, _ = ci(0, 1, [2])
    assert 0 <= p <= 1


@pytest.mark.parametrize("case", ["psd", "indefinite", "negative"])
def test_hbe_numpy_fast_path_matches_main(case, monkeypatch):
    # The NumPy hbe fast path (T >= _NUMBA_MIN_N: partial eigensolve, no clip)
    # gives main's p-value, including CME-centred kernels that are not PSD, and
    # returns 1.0 when one side keeps no eigenvalue (non-positive spectrum).
    from causalts.ci_tests import kci
    from causalts.ci_tests.splitkci import _hbe_pvalue

    rng = np.random.default_rng(3)
    a, b, c = rng.standard_normal((3, 600, 1))
    b = b + 0.7 * a
    Ka = kci.rbf_kernel_gpu(a, "median")
    Kb = kci.rbf_kernel_gpu(b, "median")
    if case == "indefinite":  # positive top eigenvalue, negative tail
        Ka = Ka - 0.5 * kci.rbf_kernel_gpu(c, "median")
    elif case == "negative":
        Ka = -Ka
    stat = float(np.einsum("ij,ji->", Ka, Kb)) / 600

    p_fast = _hbe_pvalue(stat, Ka, Kb)
    monkeypatch.setattr(kci, "_NUMBA_MIN_N", 10**9)  # main's operations
    monkeypatch.setattr(kci, "_PARTIAL_MIN_N", 10**9)
    p_main = _hbe_pvalue(stat, Ka, Kb)
    if case == "negative":
        assert p_fast == p_main == 1.0
    else:
        assert p_fast == pytest.approx(p_main, rel=1e-6, abs=1e-9)


# ---- NumPy fast path ------------------------------------------------------------

_LAMS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]


def _main_operations(monkeypatch):
    """Run main's NumPy operations: SplitKCI's fast path off. (KCI's size
    limits stay: main's ``hbe`` uses KCI's partial eigensolve from 300 on.)"""
    from causalts.ci_tests import splitkci

    monkeypatch.setattr(splitkci, "_FAST_MIN_N", 10**9)


def _xyz(T, seed=0):
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((T, 2)).astype(np.float32)
    x = (np.tanh(z[:, :1]) + 0.5 * rng.standard_normal((T, 1))).astype(np.float32)
    y = (0.2 * x + np.sin(z[:, 1:]) + rng.standard_normal((T, 1))).astype(np.float32)
    return x, y, z


def _count_calls(monkeypatch, module, name):
    calls = []
    real = getattr(module, name)

    def spy(*a):
        calls.append(1)
        return real(*a)

    monkeypatch.setattr(module, name, spy)
    return calls


@pytest.mark.parametrize("n", [100, 400])
def test_loo_cv_ridge_multi_is_bit_identical(n, monkeypatch):
    # Shared solves for several targets: the same lambdas as _loo_cv_ridge per
    # target, and the very inverse a fresh solve of the chosen lambda gives.
    from causalts.ci_tests import splitkci as sk

    x, y, z = _xyz(n)
    Kzz = sk._gaussian_kernel(z, np.float32(2.0))
    Ks = [sk._gaussian_kernel(v, np.float32(1.0)) for v in (y, x)]
    calls = _count_calls(monkeypatch, sk, "_LOO_SQ")
    got = sk._loo_cv_ridge_multi(Kzz, Ks, _LAMS)
    assert len(calls) == (2 * len(_LAMS) if n >= sk._FAST_MIN_N else 0)
    eye = np.eye(n, dtype=np.float32)
    for (lam, A_inv), K in zip(got, Ks):
        assert lam == sk._loo_cv_ridge(Kzz, K, _LAMS)
        assert np.array_equal(A_inv, sk.backend_of(Kzz).solve(Kzz + lam * eye, eye))


def test_cme_both_matches_one_direction(monkeypatch):
    # The shared computation is bit-identical to two _cme_one_direction calls.
    from causalts.ci_tests import splitkci as sk

    x, y, z = _xyz(800)
    train, test = slice(400, 800), slice(0, 400)
    s2 = dict(x=np.float32(1.3), y=np.float32(0.9), z=np.float32(2.1))
    Kzz = sk._gaussian_kernel(z[train], s2["z"])
    args = (x[train], x[test], y[train], y[test], z[train], z[test])
    got = sk._cme_both_numpy(*args, s2["x"], s2["y"], s2["z"], Kzz, _LAMS)
    want = (
        sk._cme_one_direction(
            y[train], y[test], z[train], z[test], s2["y"], s2["z"], Kzz, _LAMS, "cpu"
        ),
        sk._cme_one_direction(
            x[train], x[test], z[train], z[test], s2["x"], s2["z"], Kzz, _LAMS, "cpu"
        ),
    )
    for g, ref in zip(got, want):
        assert np.array_equal(g, ref)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_numpy_centring_and_gamma_match(dtype):
    # The centring is bit-identical (it must be: see _center_numpy); the gamma
    # p-value differs only in the float64 sum of (K * L)^2.
    from causalts.ci_tests import splitkci as sk

    rng = np.random.default_rng(2)
    K = (5 + rng.standard_normal((350, 350))).astype(dtype)  # a large mean
    L = (K + 0.3 * rng.standard_normal((350, 350))).astype(dtype)
    Kc = sk._center_numpy(K)
    assert np.array_equal(Kc, sk._center_kernel(K))
    Lc = sk._center_numpy(L)
    stat, p = sk._hsic_gamma_numpy(Kc, Lc)
    want_stat = sk._compute_hsic(Kc, Lc)
    assert type(stat) is type(want_stat) and stat == want_stat
    assert p == pytest.approx(sk._gamma_pvalue(want_stat, Kc, Lc), rel=1e-5, abs=1e-12)


@pytest.mark.parametrize("pval_method", ["gamma", "hbe", "bootstrap"])
@pytest.mark.parametrize("conditional", [False, True])
def test_splitkci_numpy_fast_path_matches_main(pval_method, conditional, monkeypatch):
    # End to end against main's exact operations (all size limits patched off);
    # the fast run is checked to use the numba centring.
    from causalts.ci_tests import splitkci as sk

    x, y, z = _xyz(800, seed=3)
    kw = dict(pval_method=pval_method, n_bootstrap=200, boot_seed=5)

    def call():
        if conditional:
            return splitkci_cind(x, y, z, seed=7, **kw)
        return splitkci_uind(x, y, **kw)

    calls = _count_calls(monkeypatch, sk, "_SUB_ROWS")
    p_fast, s_fast = call()
    n_fast = len(calls)
    assert n_fast == (4 if pval_method == "gamma" else 2)
    _main_operations(monkeypatch)
    p_main, s_main = call()
    assert len(calls) == n_fast  # main's operations: no numba pass
    assert s_fast == s_main  # bit-identical up to the p-value
    if pval_method == "gamma":  # float64 sum of (K * L)^2
        assert p_fast == pytest.approx(p_main, rel=1e-5, abs=1e-12)
    else:
        assert p_fast == p_main


def test_unused_split_ratio_and_ridge_lambda_warn(independent_data):
    """Both are accepted but not used (fixed halves, LOO-CV ridge): a value
    other than the default warns, and the p-value is the default one."""
    import warnings

    data = independent_data(n=80)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ref = SplitKCI(data, device=DEVICE, backend="numpy")(0, 1, [2])
    with pytest.warns(UserWarning, match=r"ignores split_ratio=0\.3 and ridge_lambda"):
        ci = SplitKCI(
            data, device=DEVICE, backend="numpy", split_ratio=0.3, ridge_lambda=0.1
        )
    assert ci(0, 1, [2]) == ref
    with pytest.warns(UserWarning, match=r"ignores ridge_lambda=1\.0:"):
        SplitKCI(data, device=DEVICE, backend="numpy", ridge_lambda=1.0)


def test_splitkci_former_name_validates():
    import causalts.ci_tests as ci_tests

    data = np.random.default_rng(0).standard_normal((60, 3)).astype(np.float32)
    with pytest.warns(FutureWarning, match="SplitKCIGPU is a former name"):
        SplitKCIGPU = ci_tests.SplitKCIGPU
    with pytest.raises(ValueError, match="pval_method"):
        SplitKCIGPU(data, device=DEVICE, pval_method="gama")
