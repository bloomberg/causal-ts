# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for KCI (kernel) conditional independence test."""

import warnings

import numpy as np
import pytest

from causalts.ci_tests import KCI
from tests._orth import orth

DEVICE = "cpu"


def test_unconditional_independent():
    rng = np.random.default_rng(42)
    x = rng.standard_normal(60).astype(np.float32)
    y = rng.standard_normal(60).astype(np.float32)
    data = np.column_stack([x, y])
    ci = KCI(data, device=DEVICE)
    p, stat = ci(0, 1, [])
    assert 0 <= p <= 1


def test_conditional_independent(independent_data):
    data = independent_data(n=60)
    ci = KCI(data, device=DEVICE)
    p, stat = ci(0, 1, [2])
    assert 0 <= p <= 1


def test_conditional_dependent(dependent_data):
    data = dependent_data(n=80)
    ci = KCI(data, device=DEVICE)
    p, stat = ci(0, 1, [2])
    assert 0 <= p <= 1


def test_cache(independent_data):
    data = independent_data(n=50)
    ci = KCI(data, device=DEVICE)
    p1, s1 = ci(0, 1, [2])
    n_after = ci.n_actual_tests
    p2, s2 = ci(0, 1, [2])
    assert p1 == p2 and s1 == s2
    assert ci.n_actual_tests == n_after


def test_bootstrap_emits_no_deprecation_warning(dependent_data):
    data = dependent_data(n=80)
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        p, _ = KCI(data, approx="bootstrap", device=DEVICE)(0, 1, [2])
    assert 0 <= p <= 1


@pytest.mark.parametrize("backend", ["torch", "numpy"])
def test_bootstrap_null_uses_every_eigenvalue(backend):
    # Regression: a chunked loop dropped its last, shorter chunk of eigenvalues.
    # Rebuild the null independently from the same seeded stream (blocks of
    # _BOOT_BLOCK rows, the last padded, paired largest first) and require an
    # exact match, so a dropped or misaligned block fails. 250 eigenvalues
    # leave a padded last block of 58.
    from causalts.ci_tests import _backend
    from causalts.ci_tests.kci import _BOOT_BLOCK, _bootstrap_null

    if backend == "torch" and not _backend.torch_available():
        pytest.skip("torch not installed")
    be = _backend.get_backend(backend)
    eig = be.xp.arange(1, 251, dtype=be.xp.float64)  # ascending, like eigvalsh
    null = be.to_numpy(_bootstrap_null(eig, 2000, be.rng(0)))
    assert null.shape == (2000,)
    desc = be.to_numpy(eig)[::-1]
    rng = be.rng(0)
    rows = []
    for start in range(0, len(desc), _BOOT_BLOCK):
        block = rng.normal((_BOOT_BLOCK, 2000), dtype=be.xp.float64, device="cpu")
        rows.append(be.to_numpy(block)[: len(desc[start : start + _BOOT_BLOCK])])
    expected = (desc[:, None] * np.concatenate(rows) ** 2).sum(axis=0)
    np.testing.assert_allclose(null, expected, rtol=1e-10)
    assert len(desc) % _BOOT_BLOCK != 0  # the padded last block is exercised


@pytest.mark.parametrize("backend", ["torch", "numpy"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("nperms", [7, 200])
@pytest.mark.parametrize("n_eig", [1, 63, 64])
def test_bootstrap_draws_ignore_a_new_tiny_eigenvalue(backend, dtype, nperms, n_eig):
    # A new eigensolver can keep one more near-zero eigenvalue. The existing
    # terms must keep their draws (largest-first pairing, fixed-size draw
    # blocks), so the null moves by no more than the tiny term itself. Before,
    # torch redrew part of the dominant term's samples (a max change of ~5.8
    # for eigenvalues [2.0] vs [2e-5, 2.0]).
    from causalts.ci_tests import _backend
    from causalts.ci_tests.kci import _bootstrap_null

    if backend == "torch" and not _backend.torch_available():
        pytest.skip("torch not installed")
    be = _backend.get_backend(backend)
    dt = getattr(be.xp, dtype)
    base = np.linspace(0.5, 2.0, n_eig)
    tiny = 2.01e-5  # just above the default 2 * 1e-5 cut
    a = be.asarray(base, dtype=dt, device="cpu")
    b = be.asarray(np.concatenate([[tiny], base]), dtype=dt, device="cpu")
    null_a = be.to_numpy(_bootstrap_null(a, nperms, be.rng(0)))
    null_b = be.to_numpy(_bootstrap_null(b, nperms, be.rng(0)))
    # chi2_1 draws stay below 60 with overwhelming probability.
    assert np.max(np.abs(null_b - null_a)) <= tiny * 60 + 1e-4 * np.max(null_a)


def test_bootstrap_p_on_true_null_matches_hbe(independent_data, monkeypatch):
    # Repro: with > 1e6 / T eigenvalues (T = 1200, narrow kernels: ~1000
    # of them) bootstrap took the chunked path and gave p = 0 on a true null
    # where hbe gives a moderate p.
    from causalts.ci_tests import kci

    calls = []
    real = kci._bootstrap_null

    def spy(eig_uu, nperms, rng):
        calls.append(len(eig_uu))
        return real(eig_uu, nperms, rng)

    monkeypatch.setattr(kci, "_bootstrap_null", spy)
    data = independent_data(n=1200, seed=0)
    kw = dict(device=DEVICE, width_xz=0.3, width_y=0.3, width_z=0.3)
    p_boot, s_boot = KCI(data, approx="bootstrap", seed=0, **kw)(0, 1, [2])
    # Many eigenvalues, so several draw blocks (the padded last block is
    # checked exactly in test_bootstrap_null_uses_every_eigenvalue).
    [n_eig] = calls
    assert n_eig > kci._BOOT_BLOCK  # several draw blocks
    p_hbe, s_hbe = KCI(data, approx="hbe", **kw)(0, 1, [2])
    assert s_boot == s_hbe
    assert p_hbe > 0.1  # the draw is a true null and hbe agrees
    assert abs(p_boot - p_hbe) < 0.15


def test_bootstrap_cache_tag():
    data = np.random.default_rng(0).standard_normal((30, 3))
    assert "-b2" in KCI(data, approx="bootstrap", device=DEVICE).param_hash
    assert "-b2" not in KCI(data, approx="hbe", device=DEVICE).param_hash


def _centered_gram(T, width, dtype, seed=0):
    from causalts.ci_tests import kci

    x = np.random.default_rng(seed).standard_normal((T, 3)).astype(dtype)
    return kci._symmetrize(kci.apply_H(kci.rbf_kernel_gpu(x, width)))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("n", [800, 1500])
def test_partial_eigensolve_matches_full_solve(dtype, n, monkeypatch):
    # The NumPy path keeps only the eigenpairs above max * thresh via Lanczos;
    # it must keep what an exact (float64) solve keeps, with the same pairs:
    # the kept low-rank part within the certified bound, which is at float
    # rounding (_CERT_BUDGET * eps * sqrt(n) * max).
    from causalts.ci_tests import kci

    A = _centered_gram(n, "median", dtype)
    thresh = np.float32(1e-5)
    w64, V64 = kci._eigh_full_kept(A.astype(np.float64), thresh, True)
    assert 0 < len(w64) < kci._PARTIAL_MAX_FRAC * A.shape[0]

    def no_full(*a):
        raise AssertionError("fell back to the full solve")

    monkeypatch.setattr(kci, "_eigh_full_kept", no_full)
    w, V = kci._eigh_above(A, thresh)
    info = dict(kci._CERT_INFO)
    w_only = kci._eigh_above(A, thresh, vectors=False)
    assert info["result"] is None and kci._CERT_INFO["result"] is None
    assert len(w) == len(w_only) == len(w64)
    assert np.all(np.diff(w) >= 0)  # ascending, as eigh returns them
    top = w64[-1]
    eps = np.finfo(dtype).eps
    budget = kci._CERT_BUDGET * eps * np.sqrt(n)
    assert info["bound"] <= info["budget"] <= 1.01 * budget
    np.testing.assert_allclose(w, w64, rtol=0, atol=budget * top)
    np.testing.assert_allclose(w_only, w64, rtol=0, atol=budget * top)
    # Same pairs up to sign and rotation: the kept low-rank part, within the
    # bound the certificate proved (plus the float64 reference's rounding).
    V = V.astype(np.float64)
    diff = np.linalg.norm((V * w) @ V.T - (V64 * w64) @ V64.T, 2)
    assert diff <= (info["bound"] * 1.01 + 1e-12) * top


def test_partial_eigensolve_uses_full_solve_when_it_should(monkeypatch):
    from causalts.ci_tests import kci

    thresh = np.float32(1e-5)
    calls = []
    real = kci._eigh_full_kept

    def spy(A, t, vectors, floor=None):
        calls.append(A.shape[0])
        return real(A, t, vectors, floor)

    monkeypatch.setattr(kci, "_eigh_full_kept", spy)
    # A zero matrix (a constant variable) keeps nothing, as before.
    w, V = kci._eigh_above(np.zeros((500, 500), np.float32), thresh)
    assert len(w) == 0 and V.shape == (500, 0) and calls == [500]
    # Narrow kernels keep most eigenpairs: the full solve is cheaper.
    A = _centered_gram(600, 0.3, np.float32)
    w, _ = kci._eigh_above(A, thresh)
    assert calls == [500, 600] and len(w) > kci._PARTIAL_MAX_FRAC * 600
    # Small matrices go straight to the full solve.
    kci._eigh_above(_centered_gram(100, "median", np.float32), thresh)
    assert calls == [500, 600, 100]
    # A kept set the certificate does not prove: full solve.
    monkeypatch.setattr(kci, "_certify_kept", lambda *a: "not proved")
    w, _ = kci._eigh_above(_centered_gram(800, "median", np.float32), thresh)
    assert calls[-1] == 800 and len(w) > 0


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_certificate_rejects_a_missed_pair(dtype):
    from causalts.ci_tests import kci

    A = _centered_gram(600, "median", dtype)
    w, V = np.linalg.eigh(A.astype(np.float64))
    top = w[-1]
    keep = w > top * 1e-5
    below = w[~keep][-1]
    w, V = w[keep].astype(dtype), V[:, keep].astype(dtype)
    # Every kept pair: proved, count and vectors.
    assert kci._certify_kept(A, V, w, 1e-5, below=below) is None
    # Drop the third-largest pair, as a Lanczos run that missed it would.
    drop = np.arange(len(w)) != len(w) - 3
    why = kci._certify_kept(A, V[:, drop], w[drop], 1e-5, below=below)
    assert why == "eigenvalue above the cut not excluded"
    # Drop the smallest kept pair, just above the cut.
    why = kci._certify_kept(A, V[:, 1:], w[1:], 1e-5, below=below, vectors=False)
    assert why == "eigenvalue above the cut not excluded"
    # Keep one pair below the cut as if it were above: not proved either.
    wb, Vb = np.linalg.eigh(A.astype(np.float64))
    extra = np.flatnonzero(~(wb > top * 1e-5))[-1:]
    sel = np.concatenate([extra, np.flatnonzero(wb > top * 1e-5)])
    why = kci._certify_kept(A, Vb[:, sel].astype(dtype), wb[sel].astype(dtype), 1e-5)
    assert why is not None


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_certificate_proves_the_empty_set_below_the_floor(dtype, monkeypatch):
    """LinSig's floor path when Z carries no information: every eigenvalue is
    below ``floor``, so nothing is kept. The certificate proves the empty set
    (one Cholesky), so the full solve is not run, and the result equals it."""
    from causalts.ci_tests import kci

    A = _centered_gram(600, "median", dtype)
    top = float(np.linalg.eigvalsh(A.astype(np.float64))[-1])
    empty = np.zeros((A.shape[0], 0), dtype)
    assert kci._certify_kept(A, empty, empty[0], 1e-5, floor=1.1 * top) is None
    assert kci._certify_kept(A, empty, empty[0], 1e-5) == "nothing kept"
    # Fortran-ordered input: the diagonal shift must not be lost.
    AF = np.asfortranarray(A)
    assert kci._certify_kept(AF, empty, empty[0], 1e-5, floor=1.1 * top) is None
    # Floor just below the top eigenvalue: the empty set must not be proved.
    why = kci._certify_kept(A, empty, empty[0], 1e-5, floor=0.999 * top)
    assert why == "eigenvalue above the floor not excluded"
    full = kci._eigh_full_kept(A, 1e-5, True, 1.1 * top)
    assert len(full[0]) == 0

    def no_full(*a, **k):
        raise AssertionError("full solve run")

    monkeypatch.setattr(kci, "_eigh_full_kept", no_full)
    w, V = kci._eigh_above(A, 1e-5, floor=1.1 * top)
    assert len(w) == 0 and V.shape == (A.shape[0], 0)


@pytest.mark.parametrize("above", [1.005, 1.0005])
def test_certificate_flags_eigenvalue_just_above_cut(above):
    """An eigenvalue just above the cut, missed, with a clean one just below:
    the certificate must not prove the three found pairs complete."""
    from causalts.ci_tests import kci

    n = 600
    lam = np.concatenate([[50.0, 20.0, 8.0], [above, 0.995]])
    lam = np.concatenate([lam, 1e-3 * np.exp(-np.arange(n - len(lam)) / 50.0)])
    Q = orth(np.random.default_rng(0).standard_normal((n, n)))
    A = (Q * lam) @ Q.T
    A = (A + A.T) / 2
    w, V = np.linalg.eigh(A)
    U, theta = V[:, -3:], w[-3:]  # the three clear ones were found; the rest missed
    why = kci._certify_kept(A, U, theta, 1 / 50.0, below=0.995)  # cut 1.0
    assert why == "eigenvalue above the cut not excluded"


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_partial_eigensolve_hidden_eigenspace(dtype, monkeypatch):
    # An eigenspace 10% above the cut that the
    # Lanczos start vector cannot see. ARPACK leaks into it through rounding,
    # so the miss is simulated exactly: eigsh returns eigenpairs of the
    # visible part only (exact eigenpairs of A too). The old miss check
    # (a Lanczos run from another fixed start) could not catch it in general;
    # the certificate must, and the full solve then keeps every pair.
    import scipy.sparse.linalg as spla

    from causalts.ci_tests import kci
    from tests._eig_adversarial import hidden_eigenspace_matrix

    n = 1000
    v0 = np.random.default_rng(0).standard_normal(n)
    A, Qv, lv, n_above = hidden_eigenspace_matrix(n, v0)
    A = A.astype(dtype)

    def blind_eigsh(M, k, **kw):  # a run that never touches the hidden part
        order = np.argsort(lv)[::-1][:k]
        return lv[order].astype(dtype), Qv[:, order].astype(dtype)

    monkeypatch.setattr(spla, "eigsh", blind_eigsh)
    monkeypatch.setattr(kci, "_certify_kept", lambda *a: None)
    assert len(kci._eigh_above(A, 1e-5, vectors=False)) == 30  # the bug
    monkeypatch.undo()
    monkeypatch.setattr(spla, "eigsh", blind_eigsh)
    for vectors in (True, False):
        got = kci._eigh_above(A, 1e-5, vectors=vectors)
        w = got[0] if vectors else got
        assert kci._CERT_INFO["result"] == "eigenvalue above the cut not excluded"
        assert len(w) == n_above


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_numpy_kernels_match_numpy_expressions(dtype):
    # apply_H and the symmetrisation are bit-identical to the NumPy expressions;
    # the trace kernel is bit-identical to its no-numba fallback (float64 sums).
    from causalts.ci_tests import kci

    rng = np.random.default_rng(3)
    for T in (1, 70, 300, 500):
        K = rng.standard_normal((T, T)).astype(dtype)
        B = rng.standard_normal((T, T)).astype(dtype)
        cs = np.sum(K, axis=0)
        want = K - (cs[None, :] + cs[:, None]) / T + (np.sum(cs) / T**2)
        assert np.array_equal(kci.apply_H(K), want)
        assert np.array_equal(kci._symmetrize(K), (K + K.T) / 2)
        perm = rng.permutation(T)
        for p in (None, perm):
            got = kci._trace_ab(K, B, p)
            Kp = K if p is None else K[p][:, p]
            if T < kci._NUMBA_MIN_N:  # main's einsum, unchanged
                want = np.einsum("ij,ji->", Kp, B)
            else:
                want = dtype(np.sum(kci._trace_rows_numpy(Kp, B)))
            assert type(got) is dtype and got == want
            if T >= kci._NUMBA_MIN_N:  # float64 sums: close to exact
                exact = np.einsum(
                    "ij,ji->", Kp.astype(np.float64), B.astype(np.float64)
                )
                assert got == pytest.approx(exact, rel=1e-6, abs=1e-6)


@pytest.mark.parametrize("approx", ["hbe", "sw", "bootstrap", "perm"])
def test_kci_numpy_fast_path_matches_full_solve(approx, monkeypatch, dependent_data):
    # End to end: the partial eigensolve and the fused kernels give the
    # p-values of the full solve to float rounding.
    from causalts.ci_tests import kci

    data = dependent_data(n=600, seed=1)
    data[:, 1] = np.tanh(data[:, 1]) + 0.5 * data[:, 2]
    x, y, z = data[:, 0], data[:, 1], data[:, 2:]
    kw = dict(approx=approx, nperms=50, seed=0)
    p_fast, s_fast = kci.kci_cind(x, y, z, **kw)
    monkeypatch.setattr(kci, "_PARTIAL_MIN_N", 10**9)
    monkeypatch.setattr(kci, "_NUMBA_MIN_N", 10**9)  # main's exact operations
    p_full, s_full = kci.kci_cind(x, y, z, **kw)
    assert s_fast == pytest.approx(s_full, rel=1e-5)
    assert p_fast == pytest.approx(p_full, rel=1e-4, abs=1e-6)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("approx", ["hbe", "sw"])
def test_kci_numpy_partial_pvalue_matches_full_solve(dtype, approx, monkeypatch):
    # Same operations except the eigensolve: the certified partial solve moves
    # p only at float rounding (float64: ~1e-15; float32: ~5e-6 relative,
    # the float32 rounding of the kept eigenvalues).
    from causalts.ci_tests import kci

    rng = np.random.default_rng(1)
    data = rng.standard_normal((1200, 4)).astype(dtype)
    data[:, 1] = np.tanh(data[:, 1]) + 0.5 * data[:, 2]
    x, y, z = data[:, 0], data[:, 1], data[:, 2:]
    calls = []
    real = kci._certify_kept

    def spy(*a, **k):
        calls.append(real(*a, **k))
        return calls[-1]

    monkeypatch.setattr(kci, "_certify_kept", spy)
    p_part, s_part = kci.kci_cind(x, y, z, approx=approx)
    assert calls[:2] == [None, None]  # Kxz and Kyz: proved, not a fallback
    monkeypatch.setattr(kci, "_NUMPY_PARTIAL", False)
    p_full, s_full = kci.kci_cind(x, y, z, approx=approx)
    assert s_part == s_full
    rel = 1e-12 if dtype == np.float64 else 3e-5
    assert p_part == pytest.approx(p_full, rel=rel, abs=0)


def test_partial_eigensolve_no_convergence_falls_back(monkeypatch):
    # An ARPACK run that hits its restart budget raises; the full solve then
    # gives the same kept eigenvalues.
    from causalts.ci_tests import kci

    rng = np.random.default_rng(0)
    x = rng.standard_normal((600, 2))
    K = kci.apply_H(kci.rbf_kernel_gpu(x, "median"))
    ref = kci._eigh_full_kept(K, 1e-5, vectors=False)
    import scipy.sparse.linalg as spla

    calls = []

    def no_convergence(*args, **kwargs):
        calls.append(kwargs)
        raise spla.ArpackNoConvergence("budget reached", np.empty(0), np.empty(0))

    monkeypatch.setattr(spla, "eigsh", no_convergence)
    got = kci._eigh_above(K, 1e-5, vectors=False)
    assert calls and all(c["maxiter"] == kci._arpack_maxiter(c["k"]) for c in calls)
    np.testing.assert_allclose(np.sort(got), np.sort(ref), rtol=1e-10, atol=1e-12)


def test_kci_perm_fast_path_keeps_exact_ties():
    # A tiny width makes the centred Kx permutation-invariant, so every
    # permuted statistic ties the observed one and p must be 1 (as on main).
    # The observed value must be compared in the same contraction as the null,
    # or rounding can push every null value below it and give p = 0.
    from causalts.ci_tests import kci

    data = np.random.default_rng(4).standard_normal((300, 3)).astype(np.float32)
    x, y, z = data[:, 0], data[:, 1], data[:, 2:]
    p, _ = kci.kci_cind(x, y, z, approx="perm", nperms=50, width_xz=1e-6, seed=0)
    assert p == 1.0
