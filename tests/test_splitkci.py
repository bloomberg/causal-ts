# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for SplitKCI GPU conditional independence test."""

import math

import numpy as np
import pytest
import torch
from torch.profiler import ProfilerActivity, profile

from causalts.ci_tests import SplitKCIGPU
from causalts.ci_tests.splitkci_gpu import (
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
    ci = SplitKCIGPU(data, device=DEVICE)
    p, stat = ci(0, 1)
    assert isinstance(p, float)
    assert isinstance(stat, float)
    assert 0 <= p <= 1
    assert p > 0.01


def test_conditional_independent(independent_data):
    data = independent_data(n=150)
    ci = SplitKCIGPU(data, device=DEVICE, pval_method="gamma")
    p, stat = ci(0, 1, [2])
    assert 0 <= p <= 1


def test_conditional_dependent(dependent_data):
    data = dependent_data(n=150)
    ci = SplitKCIGPU(data, device=DEVICE, pval_method="gamma")
    p, stat = ci(0, 1, [2])
    assert 0 <= p <= 1


def test_cache(independent_data):
    data = independent_data(n=80)
    ci = SplitKCIGPU(data, device=DEVICE)
    p1, s1 = ci(0, 1, [2])
    n_tests_after_first = ci.n_actual_tests
    p2, s2 = ci(0, 1, [2])
    assert p1 == p2 and s1 == s2
    assert ci.n_actual_tests == n_tests_after_first


def test_wild_bootstrap(independent_data):
    data = independent_data(n=100)
    ci = SplitKCIGPU(data, device=DEVICE, pval_method="wild_bootstrap", n_bootstrap=50)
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
    ci_default = SplitKCIGPU(data, device=DEVICE)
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
        SplitKCIGPU(data, device=DEVICE, **kwargs)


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
    ci = SplitKCIGPU(data, device=DEVICE, **kwargs)
    p, _ = ci(0, 1, [2])
    assert 0 <= p <= 1
