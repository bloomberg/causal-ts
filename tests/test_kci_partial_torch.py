# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""The torch (CUDA) partial eigensolve of KCI, forced onto the torch CPU
backend: on clean spectra it keeps what an exact (float64) ``eigh`` keeps, with
the kept low-rank part at rounding level, and gives KCI's p-values; the
residual-energy safeguard accepts a long tail below the cut and rejects a
residual eigenvalue above about 3.2 x the cut that no other check sees."""

import numpy as np
import pytest

from causalts.ci_tests import _backend

if not _backend.torch_available():
    pytest.skip("torch not installed", allow_module_level=True)

import torch  # noqa: E402

from causalts.ci_tests import KCI, kci  # noqa: E402
from tests._orth import orth

THRESH = 1e-5


def _spectrum(kind, n):
    """Eigenvalues (top 1) with the cut ``1e-5`` well clear of every one."""
    i = np.arange(n, dtype=np.float64)
    lam = np.exp(-i * np.log(1e5) / 30.5)  # 31 above the cut, midway between
    if kind == "slow":
        lam = np.exp(-i * np.log(1e5) / 380.5)  # 381 above: too many, full solve
    elif kind == "medium":
        lam = np.exp(-i * np.log(1e5) / 110.5)  # 111 above
    elif kind == "cluster":
        top = np.repeat(lam[:30:6], 6) * (1 + 1e-6 * np.tile(np.arange(6), 5))
        lam[:30] = top
    elif kind == "repeat":  # repeated eigenvalues either side of the cut
        lam[26:30] = 1.5e-5
        lam[30:34] = 0.6e-5
    lam = np.sort(lam)[::-1]
    # A noise floor of both signs, as centred kernel matrices have.
    lam[n // 2 :] *= np.random.default_rng(5).choice([-1, 1], n - n // 2)
    return lam


def _matrix(lam, dtype, seed=0):
    n = len(lam)
    Q = orth(np.random.default_rng(seed).standard_normal((n, n)))
    A = (Q * lam) @ Q.T
    return torch.as_tensor((A + A.T) / 2, dtype=dtype)


def _tol(dtype, top):
    return (1e-5 if dtype == torch.float32 else 1e-12) * top


def _check_against_float64(A, w, V, w_only, spy):
    """Count = a float64 solve's; eigenvalues and the kept low-rank part at
    rounding level (``_CERT_BUDGET * eps * sqrt(n) * max``, the NumPy
    certificate's budget; nothing is proved on this path)."""
    w64, V64 = torch.linalg.eigh(A.double())
    keep = w64 > w64[-1] * THRESH
    w64, V64 = w64[keep], V64[:, keep]
    n = A.shape[0]
    assert len(w) == len(w_only) == len(w64)
    assert w.dtype == V.dtype == A.dtype and V.shape == (n, len(w))
    assert bool(torch.all(torch.diff(w) >= 0))  # ascending, as eigh
    top = float(w64[-1])
    budget = kci._CERT_BUDGET * torch.finfo(A.dtype).eps * np.sqrt(n) * top
    np.testing.assert_allclose(w.double().numpy(), w64.numpy(), rtol=0, atol=budget)
    np.testing.assert_allclose(
        w_only.double().numpy(), w64.numpy(), rtol=0, atol=budget
    )
    if spy[0]:  # partial result
        Vd = V.double()
        diff = torch.linalg.matrix_norm(
            (Vd * w.double()) @ Vd.T - (V64 * w64) @ V64.T, 2
        )
        assert float(diff) <= budget


@pytest.fixture(autouse=True)
def _small_gate(monkeypatch):
    """The production gate (n >= 1000) is set from L4 timings; the solver's
    logic is tested from n = 300 to keep matrices small."""
    monkeypatch.setattr(kci, "_CUDA_PARTIAL_MIN_N", 300)


@pytest.fixture
def spy(monkeypatch):
    """Records each ``_subspace_eigh_above`` outcome: True = partial result."""
    calls = []
    real = kci._subspace_eigh_above

    def wrapped(*a, **k):
        got = real(*a, **k)
        calls.append(got is not None)
        return got

    monkeypatch.setattr(kci, "_subspace_eigh_above", wrapped)
    return calls


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("kind", ["fast", "cluster", "repeat", "medium", "slow"])
def test_partial_matches_full_solve(kind, dtype, spy):
    n = 1500 if kind == "medium" else 800
    A = _matrix(_spectrum(kind, n), dtype)
    w_full, V_full = kci._eigh_full_kept_torch(A, THRESH, True)
    w, V = kci._eigh_above_torch(A, THRESH, True, force=True)
    w_only = kci._eigh_above_torch(A, THRESH, False, force=True)
    assert len(spy) == 2
    if kind in ("fast", "cluster", "repeat"):
        assert spy == [True, True]  # no fallback on these
    if kind == "slow":
        # Too many pairs: exactly the old full solve. (In float32 eigh and
        # eigvalsh themselves can disagree on an eigenvalue 1.5% from the cut
        # here, so the counts are not compared.)
        assert spy == [False, False]
        assert kci._SUB_INFO["result"] == "slow decay"
        assert torch.equal(w, w_full) and torch.equal(V, V_full)
        assert torch.equal(w_only, kci._eigh_full_kept_torch(A, THRESH, False))
        return
    _check_against_float64(A, w, V, w_only, spy)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_kci_gram_matrices_match_full_solve(dtype, spy):
    # Real KCI inputs: a centred RBF Gram matrix and a conditioned one.
    rng = np.random.default_rng(0)
    x = torch.as_tensor(rng.standard_normal((1000, 3)), dtype=dtype)
    K = kci.apply_H(kci.rbf_kernel_gpu(x, "median"))
    K = kci._symmetrize(K)
    w, V = kci._eigh_above_torch(K, THRESH, True, force=True)
    w_only = kci._eigh_above_torch(K, THRESH, False, force=True)
    assert spy == [True, True]
    _check_against_float64(K, w, V, w_only, spy)


def test_gate(monkeypatch, spy):
    gate = kci._CUDA_PARTIAL_MIN_N
    for n, used in ((gate - 1, False), (gate, True), (gate + 1, True)):
        A = _matrix(_spectrum("fast", n), torch.float32)
        before = len(spy)
        w, _ = kci._eigh_above_torch(A, THRESH, True, force=True)
        assert (len(spy) > before) == used
        assert len(w) == len(kci._eigh_full_kept_torch(A, THRESH, True)[0])
    A = _matrix(_spectrum("fast", gate + 1), torch.float32)
    # Not forced: a CPU tensor takes the full solve, as do a disabled switch,
    # an integer matrix and NumPy input.
    assert not kci._torch_partial_ok(A)
    assert kci._torch_partial_ok(A, force=True)
    assert not kci._torch_partial_ok(A.to(torch.int64), force=True)
    assert not kci._torch_partial_ok(A.numpy(), force=True)
    monkeypatch.setattr(kci, "_CUDA_PARTIAL_FORCE", True)
    assert kci._torch_partial_ok(A)
    monkeypatch.setattr(kci, "_CUDA_PARTIAL", False)
    assert not kci._torch_partial_ok(A, force=True)
    before = len(spy)
    kci._eigh_above_torch(A, THRESH, True, force=True)
    assert len(spy) == before


def test_full_solve_fallbacks(monkeypatch, spy):
    calls = []
    real = kci._eigh_full_kept_torch

    def full(A, t, vectors, floor=None):
        calls.append(A.shape[0])
        return real(A, t, vectors, floor)

    monkeypatch.setattr(kci, "_eigh_full_kept_torch", full)
    # A zero matrix (a constant variable) keeps nothing, as before.
    w, V = kci._eigh_above_torch(torch.zeros((500, 500)), THRESH, True, force=True)
    assert len(w) == 0 and V.shape == (500, 0) and calls == [500]
    assert kci._SUB_INFO["result"] == "top eigenvalue not positive"
    # The moment safeguard trips: full solve.
    A = _matrix(_spectrum("fast", 600), torch.float32)
    ref = real(A, THRESH, True)[0]
    monkeypatch.setattr(kci, "_moment_safeguard", lambda *a: False)
    w, _ = kci._eigh_above_torch(A, THRESH, True, force=True)
    assert calls == [500, 600] and kci._SUB_INFO["result"] == "safeguard"
    assert torch.equal(w, ref)
    # The deflated Lanczos check finds an eigenvalue above the cut: full solve.
    monkeypatch.setattr(kci, "_deflated_top_torch", lambda *a: np.inf)
    w, _ = kci._eigh_above_torch(A, THRESH, True, force=True)
    assert calls[-1] == 600 and kci._SUB_INFO["result"] == "missed eigenvalue"
    assert torch.equal(w, ref)
    # No convergence within the step budget: full solve.
    monkeypatch.undo()
    monkeypatch.setattr(kci, "_CUDA_PARTIAL_MIN_N", 300)  # undo reset it
    monkeypatch.setattr(kci, "_eigh_full_kept_torch", full)
    monkeypatch.setattr(kci, "_SUB_MAX_ITER", 1)
    monkeypatch.setattr(kci, "_SUB_RTOL", 0.0)
    w, _ = kci._eigh_above_torch(A, THRESH, True, force=True)
    assert calls[-1] == 600 and kci._SUB_INFO["result"] == "max iterations"
    assert torch.equal(w, ref)


@pytest.mark.parametrize("rel", [1.003, 0.997])
def test_eigenvalue_close_to_the_cut(rel):
    # 0.3% from the cut: kept (or dropped) as the full solve does, either
    # after the pair's residual certifies its side or by the full solve.
    lam = _spectrum("fast", 800)
    lam[30] = rel * THRESH  # between lam[29] and lam[31]
    A = _matrix(np.sort(lam)[::-1], torch.float64)
    w_full = kci._eigh_full_kept_torch(A, THRESH, False)
    w = kci._eigh_above_torch(A, THRESH, False, force=True)
    assert len(w_full) == (31 if rel > 1 else 30)
    assert len(w) == len(w_full)
    np.testing.assert_allclose(w.numpy(), w_full.numpy(), rtol=0, atol=1e-12)


def _hbe_p(eig_uu, stat):
    """KCI's ``hbe`` p-value from the product eigenvalues (as ``kci_cind``)."""
    from scipy.stats import gamma

    e = eig_uu.double().numpy()
    K1, K2, K3 = e.sum(), 2 * (e**2).sum(), 8 * (e**3).sum()
    nu = 8 * K2**3 / K3**2
    x = np.sqrt(2 * nu / K2) * (stat - K1) + nu
    return float(1 - gamma.cdf(x, a=nu / 2, scale=2))


def _exact_pairs_without(lam, drop_value=None):
    """A float64 matrix with eigenvalues ``lam``, its exact eigenpairs above the
    cut, minus the pair at ``drop_value`` (a residual eigenvalue the solver
    "missed"); ``(A, U, theta, cut)``."""
    A = _matrix(np.sort(lam)[::-1], torch.float64)
    w, V = torch.linalg.eigh(A)
    keep = w > w[-1] * THRESH
    if drop_value is not None:
        keep &= ~torch.isclose(w, torch.tensor(drop_value, dtype=w.dtype))
    return A, V[:, keep], w[keep], float(w[-1]) * THRESH


def test_safeguard_moments():
    # Exact eigenpairs: s1, s2 and s4_cut are the dropped tail's first, second
    # and fourth moments (B is exactly the tail part).
    lam = _spectrum("fast", 600)
    A, U, th, cut = _exact_pairs_without(lam)
    info = {}
    assert kci._moment_safeguard(A, U, th, cut, info)
    w = np.linalg.eigvalsh(A.numpy())
    tail = w[w <= w[-1] * THRESH]
    m1, m2 = float(th.sum()), float((th**2).sum())
    assert info["s1"] == pytest.approx(tail.sum() / m1, rel=1e-6, abs=1e-15)
    assert info["s2"] == pytest.approx((tail**2).sum() / m2, rel=1e-6)
    assert info["s2_cut"] == pytest.approx((tail**2).sum() / cut**2, rel=1e-6)
    assert info["s4_cut"] == pytest.approx((tail**4).sum() / cut**4, rel=1e-6)
    # Missing the third-largest eigenvalue trips the relative S2 test.
    drop = torch.arange(len(th)) != len(th) - 3
    assert not kci._moment_safeguard(A, U[:, drop], th[drop], cut, info)
    assert info["s2"] > kci._SAFE_EPS2 and info["s4_cut"] is None
    # A residual eigenvalue at 40 x cut passes the relative S2 test here
    # (1600 cut^2 < eps2 sum(theta^2) ~ 1.9e3 cut^2) but not the absolute cap.
    lam2 = lam.copy()
    lam2[35] = 40 * THRESH
    A2, U2, th2, cut2 = _exact_pairs_without(lam2, 40 * THRESH)
    assert not kci._moment_safeguard(A2, U2, th2, cut2, info)
    assert info["s2"] <= kci._SAFE_EPS2
    assert info["s2_cut"] == pytest.approx(1600, rel=1e-3)


def test_safeguard_s1_alone_no_longer_accepts():
    # A residual with eigenvalues +50 cut and -50 cut: trace 0, so the old
    # first-moment test (|S1| <= 1e-6 sum(theta)) accepted it although S2 is
    # far above both S2 limits. The trace is a diagnostic now: full solve.
    lam = np.zeros(600)
    lam[:31] = np.exp(-np.arange(31) * np.log(1e5) / 30.5)
    lam[31], lam[32] = 50 * THRESH, -50 * THRESH
    A, U, th, cut = _exact_pairs_without(lam, 50 * THRESH)
    info = {}
    assert not kci._moment_safeguard(A, U, th, cut, info)
    assert abs(info["s1"]) <= 1e-6  # the old acceptance branch
    assert info["s2"] > kci._SAFE_EPS2
    assert info["s2_cut"] == pytest.approx(5000, rel=1e-3)


def test_single_residual_eigenvalue_at_5_cut_is_rejected():
    # 25 cut^2 passes both S2 tests; S4 = 625 cut^4 > 100 cut^4 does not.
    lam = _spectrum("fast", 600)
    lam[35] = 5 * THRESH
    A, U, th, cut = _exact_pairs_without(lam, 5 * THRESH)
    info = {}
    assert not kci._moment_safeguard(A, U, th, cut, info)
    assert info["s2"] <= kci._SAFE_EPS2
    assert info["s2_cut"] <= kci._SAFE_S2_CUT
    assert info["s4_cut"] == pytest.approx(625, rel=0.01)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_long_subcut_tail_is_accepted(dtype, spy):
    # 1000 eigenvalues at 0.5 x cut: the full solve drops them too. S2 = 250
    # cut^2 and S4 = 62.5 cut^4 are within the caps: no fallback. (Their mass
    # makes the trace large: s1 is only a diagnostic.)
    n = 1500
    lam = np.exp(-np.arange(31) * np.log(1e5) / 30.5)  # 31 above the cut
    lam = np.concatenate([lam, np.full(1000, 0.5 * THRESH)])
    rng = np.random.default_rng(5)
    lam = np.concatenate([lam, 1e-9 * rng.choice([-1, 1], n - len(lam))])
    A = _matrix(np.sort(lam)[::-1], dtype)
    w, V = kci._eigh_above_torch(A, THRESH, True, force=True)
    info = dict(kci._SUB_INFO)
    assert spy == [True] and info["result"] == "ok"
    assert info["s1"] > 1e-6
    assert info["s2"] <= kci._SAFE_EPS2
    assert info["s2_cut"] == pytest.approx(250, rel=0.02)
    assert info["s4_cut"] == pytest.approx(62.5, rel=0.02)
    w_only = kci._eigh_above_torch(A, THRESH, False, force=True)
    _check_against_float64(A, w, V, w_only, spy)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_hidden_spike_is_rejected(dtype, monkeypatch, spy):
    # A hidden spike: 100 eigenvalues 1 and 25 below the
    # cut in the span of the solver's start block (seed 0, 124 columns with
    # k_hint = 100) and the Lanczos start (seed 1); one eigenvalue at 300 x
    # cut orthogonal to all of them and to the constant vector. The block
    # keeps 100 pairs instead of 101. The production path falls back through
    # the Lanczos check (rounding leaks the spike in; not guaranteed).
    from tests._eig_adversarial import hidden_spike_matrix

    n, k = 1200, 100
    b = k + kci._SUB_OVERSAMPLE
    starts = np.column_stack(
        [
            np.random.default_rng(0).standard_normal((n, b)),
            np.random.default_rng(1).standard_normal(n),
        ]
    )
    A64, n_above = hidden_spike_matrix(n, starts)
    A = torch.as_tensor(A64, dtype=dtype)
    full = kci._eigh_full_kept_torch(A, THRESH, False)
    assert len(full) == n_above == 101
    w = kci._eigh_above_torch(A, THRESH, False, k_hint=k, force=True)
    assert spy == [False] and kci._SUB_INFO["result"] == "missed eigenvalue"
    assert torch.equal(w, full)
    # With the Lanczos check blind, the old rule accepted (relative S2 9e-8 <=
    # 1e-7); the absolute S2 cap (S2 = 9e4 cut^2) rejects: full solve.
    monkeypatch.setattr(kci, "_deflated_top_torch", lambda *a: -np.inf)
    w = kci._eigh_above_torch(A, THRESH, False, k_hint=k, force=True)
    info = dict(kci._SUB_INFO)
    assert spy == [False, False] and info["result"] == "safeguard"
    assert info["s2"] <= kci._SAFE_EPS2  # the old rule's acceptance
    assert info["s2_cut"] == pytest.approx(9e4, rel=1e-3)
    assert torch.equal(w, full)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_hidden_eigenspace_is_bounded(dtype, monkeypatch, spy):
    # A hidden eigenspace: 20 eigenvalues 10% above the cut in a
    # subspace orthogonal to the solver's fixed start block (seed 0, 64
    # columns at n = 1000) and to the Lanczos check's start (seed 1). The
    # block never sees them. The Lanczos check does, through rounding (the
    # hidden part is the top of the deflated operator, and 48 steps amplify a
    # rounding-level overlap past 1e16), so the production path falls back;
    # that is not guaranteed (exact arithmetic would stay blind).
    from tests._eig_adversarial import hidden_eigenspace_matrix

    n = 1000
    b = min(kci._SUB_K0, n // 10) + kci._SUB_OVERSAMPLE
    starts = np.column_stack(
        [
            np.random.default_rng(0).standard_normal((n, b)),
            np.random.default_rng(1).standard_normal(n),
        ]
    )
    A64, _, _, n_above = hidden_eigenspace_matrix(n, starts)
    A = torch.as_tensor(A64, dtype=dtype)
    w = kci._eigh_above_torch(A, THRESH, False, force=True)
    assert spy == [False] and kci._SUB_INFO["result"] == "missed eigenvalue"
    assert len(w) == n_above == 50
    # With the Lanczos check blind too, the safeguard accepts: the misses are
    # within 3.2 x the cut (1.1 x here), which is all it is built to ensure.
    # 30 pairs are kept instead of 50. The ordered tail lambda_31, lambda_32,
    # ... of A then obeys the Weyl bounds from S2 and S4.
    monkeypatch.setattr(kci, "_deflated_top_torch", lambda *a: -np.inf)
    w, V = kci._eigh_above_torch(A, THRESH, True, force=True)
    info = dict(kci._SUB_INFO)
    assert spy == [False, True] and info["result"] == "ok"
    assert len(w) == 30
    assert info["s2_cut"] <= kci._SAFE_S2_CUT
    assert info["s4_cut"] <= kci._SAFE_S4_CUT
    lam = np.sort(np.linalg.eigvalsh(A64))[::-1]
    cut = THRESH * lam[0]
    tail = lam[30:]  # lambda_{k+1}, ... (k = 30)
    m = int(np.sum(tail > cut))
    np.testing.assert_allclose(tail[:m], 1.1 * cut, rtol=1e-6)
    assert m == 20
    assert m <= info["s2_cut"] and m <= info["s4_cut"]
    assert np.sum((tail[:m] / cut) ** 2) <= info["s2_cut"]
    assert tail[0] / cut <= info["s4_cut"] ** 0.25 <= 10**0.5
    # KCI's p-value with this matrix as Kxz and a real Gram matrix as Kyz,
    # at a statistic one null standard deviation above the null mean.
    # Measured, not bounded: |dp| was 1.8e-5 at p = 0.15.
    rng = np.random.default_rng(0)
    y = torch.as_tensor(rng.standard_normal((n, 1)), dtype=dtype)
    Ky = kci._symmetrize(kci.apply_H(kci.rbf_kernel_gpu(y, "median")))
    wy, Vy = kci._eigh_full_kept_torch(Ky, THRESH, True)
    wf, Vf = kci._eigh_full_kept_torch(A, THRESH, True)
    prody = Vy * torch.sqrt(wy)
    e_full = kci._product_eigvals(Vf * torch.sqrt(wf), prody, THRESH)
    e_part = kci._product_eigvals(V * torch.sqrt(w), prody, THRESH)
    e = e_full.double()
    stat = float(e.sum() + torch.sqrt(2 * (e**2).sum()))
    p_full, p_part = _hbe_p(e_full, stat), _hbe_p(e_part, stat)
    assert 0.05 < p_full < 0.5
    assert abs(p_part - p_full) <= 1e-4


def test_partial_solve_is_deterministic():
    A = _matrix(_spectrum("cluster", 700), torch.float32)
    w1, V1 = kci._eigh_above_torch(A, THRESH, True, force=True)
    w2, V2 = kci._eigh_above_torch(A, THRESH, True, force=True)
    assert torch.equal(w1, w2) and torch.equal(V1, V2)


def _kci_data(T, dz, seed):
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((T, 2))
    x = np.tanh(z[:, 0] + z[:, 1]) + 0.5 * rng.standard_normal(T)
    y = np.sin(z[:, 0]) + 0.1 * x + 0.5 * rng.standard_normal(T)
    return np.column_stack([x, y, z[:, :dz]]).astype(np.float32), list(range(2, 2 + dz))


@pytest.mark.parametrize("approx", ["hbe", "sw", "bootstrap"])
@pytest.mark.parametrize("dz", [0, 1, 2])
@pytest.mark.parametrize("T", [300, 600, 1000])
def test_kci_forced_partial_matches_full(T, dz, approx, monkeypatch, spy):
    data, cond = _kci_data(T, dz, seed=T + dz)
    kw = dict(backend="torch", device="cpu", approx=approx, nperms=200, seed=0)
    p_full, s_full = KCI(data, **kw)(0, 1, cond)
    assert spy == []  # torch CPU, not forced: the old path
    monkeypatch.setattr(kci, "_CUDA_PARTIAL_FORCE", True)
    p_part, s_part = KCI(data, **kw)(0, 1, cond)
    if dz:
        # Kxz and Kyz partial; uu_prod always takes the full solve on torch.
        assert spy == [True, True]
    else:  # the unconditional test has no eigensolve
        assert spy == []
    assert s_part == s_full
    if approx == "bootstrap":
        # A count over nperms null draws: rounding of the eigenpairs moves the
        # draws nearest the statistic across it (3 of 200 on Windows).
        assert abs(p_part - p_full) <= 5 / kw["nperms"]
        return
    # float32 rounding of the kept eigenpairs: ~5e-6 relative in p on macOS,
    # up to 3.3e-5 with Linux's LAPACK at p ~ 6e-5 (a small tail magnifies it).
    assert p_part == pytest.approx(p_full, rel=1e-4, abs=1e-9)
