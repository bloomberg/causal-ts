# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Padded symmetric eigensolve on the torch backend (``_backend._padded_eigh``).

CUDA float32 matrices of order 220-512 are padded to 513 to reach cuSOLVER's
faster, more accurate path. The padding itself is device-independent, so it is
checked here on CPU (``force=True`` skips only the device check): it must give
the plain solve's eigenpairs, to ~1e-12 in float64 and float32 tolerance in
float32.
"""

from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from causalts.ci_tests import _backend  # noqa: E402
from tests._orth import orth  # noqa: E402

SIZES = (220, 300, 512)


def _rng(seed):
    return np.random.default_rng(seed)


def _psd(n, seed=0):
    """Centred RBF Gram matrix, as KCI builds."""
    x = _rng(seed).standard_normal((n, 2))
    d2 = ((x[:, None, :] - x[None, :, :]) ** 2).sum(-1)
    K = np.exp(-d2 / (2 * np.median(d2)))
    H = np.eye(n) - 1.0 / n
    K = H @ K @ H
    return torch.from_numpy((K + K.T) / 2)


def _indefinite(n, seed=0):
    a = _rng(seed).standard_normal((n, n))
    return torch.from_numpy((a + a.T) / 2)


def _near_pad(n, seed=0):
    """``-J``: eigenvalue ``-n`` equals minus the max absolute row sum, the
    closest any eigenvalue can get to the pad ``-2r``; the other ``n - 1``
    eigenvalues are a repeated 0."""
    return -torch.ones(n, n, dtype=torch.float64)


def _repeated(n, seed=0):
    """Eigenvalues 3 (x40), 1 (x40), -2 (x40), rest spread in [-1, 1]."""
    q = orth(_rng(seed).standard_normal((n, n)))
    lam = np.concatenate(
        [np.full(40, 3.0), np.full(40, 1.0), np.full(40, -2.0)]
        + [np.linspace(-0.9, 0.9, n - 120)]
    )
    return torch.from_numpy((q * lam) @ q.T)


MATRICES = {
    "psd": _psd,
    "indefinite": _indefinite,
    "near_pad": _near_pad,
    "repeated": _repeated,
}


def _clusters(w, tol):
    """Index groups of (numerically) equal eigenvalues, ascending ``w``."""
    groups, start = [], 0
    for i in range(1, len(w) + 1):
        if i == len(w) or w[i] - w[i - 1] > tol:
            groups.append(np.arange(start, i))
            start = i
    return groups


def _check_pairs(A, w, V, w_ref, V_ref, rtol):
    """Eigenvalues within ``rtol * ||A||``; per eigenvalue cluster, the same
    invariant subspace (projector), so repeated eigenvalues are compared by
    subspace, not by vectors; vectors orthonormal and ``A V = V diag(w)``."""
    A, w, V = A.double().numpy(), w.double().numpy(), V.double().numpy()
    w_ref, V_ref = w_ref.double().numpy(), V_ref.double().numpy()
    scale = max(np.abs(w_ref).max(), 1.0)
    assert np.all(np.diff(w) >= -rtol * scale), "not ascending"
    np.testing.assert_allclose(w, w_ref, rtol=0, atol=rtol * scale)
    n = A.shape[0]
    np.testing.assert_allclose(V.T @ V, np.eye(n), rtol=0, atol=50 * rtol * n**0.5)
    resid = np.abs(A @ V - V * w).max()
    assert resid <= 50 * rtol * scale
    # Clusters separated by much more than the rounding level.
    for idx in _clusters(w_ref, 1e3 * rtol * scale):
        P = V[:, idx] @ V[:, idx].T
        P_ref = V_ref[:, idx] @ V_ref[:, idx].T
        assert np.abs(P - P_ref).max() <= 1e3 * rtol * n**0.5


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("kind", sorted(MATRICES))
def test_padded_matches_plain_float64(kind, n):
    A = MATRICES[kind](n)
    w_ref, V_ref = torch.linalg.eigh(A)
    w, V = _backend._padded_eigh(torch, torch.linalg.eigh, A, vectors=True)
    assert w.shape == (n,) and V.shape == (n, n)
    assert w.dtype == V.dtype == torch.float64
    _check_pairs(A, w, V, w_ref, V_ref, rtol=1e-12)
    vals = _backend._padded_eigh(torch, torch.linalg.eigvalsh, A, vectors=False)
    np.testing.assert_allclose(
        vals.numpy(), w_ref.numpy(), rtol=0, atol=1e-12 * w_ref.abs().max().item()
    )


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("kind", sorted(MATRICES))
def test_padded_float32_within_rounding(kind, n):
    A64 = MATRICES[kind](n)
    A = A64.float()
    w_ref, V_ref = torch.linalg.eigh(A.double())  # the float32 matrix, exactly
    w, V = _backend._eigh_maybe_padded(
        torch, torch.linalg.eigh, A, vectors=True, force=True
    )
    assert w.dtype == V.dtype == torch.float32
    rtol = 1e-5
    _check_pairs(A, w, V, w_ref, V_ref, rtol=rtol)
    # Same tolerance holds for the plain float32 solve: padding is no worse.
    w0, V0 = torch.linalg.eigh(A)
    _check_pairs(A, w0, V0, w_ref, V_ref, rtol=rtol)


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("kind", sorted(MATRICES))
def test_pad_rows_of_kept_vectors_vanish(kind, dtype):
    """The full padded solve: the kept vectors carry ~0 in the pad rows and
    the discarded eigenvalues are all the pad value, even for ``-J`` whose
    smallest eigenvalue sits at the bound."""
    n = 300
    A = MATRICES[kind](n).to(dtype)
    P = _backend._pad_matrix(torch, A)
    w, V = torch.linalg.eigh(P)
    k = _backend._PAD_TO - n
    eps = torch.finfo(dtype).eps
    assert V[n:, k:].abs().max().item() <= 100 * eps
    pad = P[-1, -1].item()
    assert torch.all(w[:k] <= pad * (1 - 100 * eps)) or torch.allclose(
        w[:k], torch.full_like(w[:k], pad)
    )
    assert w[:k].max().item() < w[k:].min().item()


def test_lower_triangle_only():
    """eigh reads the lower triangle; padding keeps that (garbage above)."""
    n = 300
    A = _indefinite(n)
    B = A.clone()
    iu = torch.triu_indices(n, n, offset=1)
    B[iu[0], iu[1]] = 1e3  # ignored by eigh; would also break a full-row bound
    w_ref, V_ref = torch.linalg.eigh(B)
    w, V = _backend._padded_eigh(torch, torch.linalg.eigh, B, vectors=True)
    _check_pairs(A, w, V, w_ref, V_ref, rtol=1e-12)


def test_zero_matrix():
    A = torch.zeros(300, 300)
    w, V = _backend._eigh_maybe_padded(
        torch, torch.linalg.eigh, A, vectors=True, force=True
    )
    assert torch.all(w == 0) and w.shape == (300,)
    assert torch.allclose(V.T @ V, torch.eye(300), atol=1e-5)


def test_tiny_norm_keeps_relative_accuracy():
    """The pad scales with ``A``, so a small-norm matrix is not swamped."""
    A = _psd(300) * 1e-20
    w_ref = torch.linalg.eigvalsh(A)
    w = _backend._padded_eigh(torch, torch.linalg.eigvalsh, A, vectors=False)
    np.testing.assert_allclose(
        w.numpy(), w_ref.numpy(), rtol=0, atol=1e-12 * w_ref.abs().max().item()
    )


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), 1e36])
def test_nonfinite_pad_takes_plain_path(bad):
    """NaN/Inf input, or a pad that overflows float32: no padding, so the
    plain solver's NaN/error behaviour is unchanged."""
    A = _psd(300).float()
    A[5, 3] = bad
    if bad == 1e36:
        A = torch.full((300, 300), 1e36)
    assert _backend._pad_matrix(torch, A) is None
    calls = []

    def solver(x):
        calls.append(x.shape)
        return torch.linalg.eigvalsh(x)

    try:
        _backend._eigh_maybe_padded(torch, solver, A, vectors=False, force=True)
    except Exception:  # noqa: BLE001 - whatever the plain solver does
        pass
    assert calls == [(300, 300)]


def _fake(n=300, m=None, ndim=2, dtype=None, device="cuda", grad=False):
    m = n if m is None else m
    shape = (n, m) if ndim == 2 else (4, n, m)
    return SimpleNamespace(
        ndim=ndim,
        shape=shape,
        dtype=torch.float32 if dtype is None else dtype,
        device=SimpleNamespace(type=device),
        requires_grad=grad,
    )


@pytest.mark.parametrize(
    "a, expected",
    [
        (_fake(220), True),
        (_fake(300), True),
        (_fake(512), True),
        (_fake(219), False),
        (_fake(100), False),
        (_fake(513), False),
        (_fake(1000), False),
        (_fake(300, dtype=torch.float64), False),
        (_fake(300, dtype=torch.float16), False),
        (_fake(300, device="cpu"), False),
        (_fake(300, device="mps"), False),
        (_fake(300, ndim=3), False),
        (_fake(300, m=301), False),
        (_fake(300, grad=True), False),
    ],
)
def test_gate(a, expected):
    assert _backend._eigh_pad_applies(torch, a) is expected


def test_gate_force_skips_only_device():
    assert _backend._eigh_pad_applies(torch, _fake(device="cpu"), force=True)
    assert not _backend._eigh_pad_applies(
        torch, _fake(device="cpu", dtype=torch.float64), force=True
    )
    assert not _backend._eigh_pad_applies(torch, _fake(219, device="cpu"), force=True)


def test_gate_grad_disabled_pads():
    a = _fake(grad=True)
    with torch.no_grad():
        assert _backend._eigh_pad_applies(torch, a)


def test_gate_setter(monkeypatch):
    monkeypatch.setattr(_backend, "_pad_setting", None)
    monkeypatch.delenv("CAUSALTS_EIGH_PAD", raising=False)
    assert _backend._eigh_pad_applies(torch, _fake())
    _backend.set_eigh_padding(False)
    assert not _backend.eigh_padding_enabled()
    assert not _backend._eigh_pad_applies(torch, _fake())
    _backend.set_eigh_padding(True)
    assert _backend._eigh_pad_applies(torch, _fake())


@pytest.mark.parametrize(
    "value,expected",
    [("0", False), ("off", False), ("False", False), ("1", True), ("", True)],
)
def test_gate_env_var(monkeypatch, value, expected):
    monkeypatch.setattr(_backend, "_pad_setting", None)
    monkeypatch.setenv("CAUSALTS_EIGH_PAD", value)
    assert _backend.eigh_padding_enabled() is expected
    assert _backend._eigh_pad_applies(torch, _fake()) is expected


def test_setter_overrides_env_and_none_restores(monkeypatch):
    monkeypatch.setattr(_backend, "_pad_setting", None)
    monkeypatch.setenv("CAUSALTS_EIGH_PAD", "0")
    _backend.set_eigh_padding(True)
    assert _backend.eigh_padding_enabled()
    _backend.set_eigh_padding(None)
    assert not _backend.eigh_padding_enabled()


def test_public_exports():
    from causalts.ci_tests import eigh_padding_enabled, set_eigh_padding

    assert set_eigh_padding is _backend.set_eigh_padding
    assert eigh_padding_enabled is _backend.eigh_padding_enabled


@pytest.mark.parametrize(
    "lib,expected", [("_LinalgBackend.Default", True), ("_LinalgBackend.Magma", False)]
)
def test_gate_skips_when_magma_preferred(monkeypatch, lib, expected):
    """The gain is cuSOLVER's float32 path; with MAGMA preferred, no padding."""
    monkeypatch.setattr(torch.backends.cuda, "preferred_linalg_library", lambda: lib)
    assert _backend._eigh_pad_applies(torch, _fake()) is expected


def test_gate_skips_rocm(monkeypatch):
    """ROCm builds report device type "cuda" but have no cuSOLVER syevj step."""
    monkeypatch.setattr(torch.version, "hip", "6.2.0", raising=False)
    assert not _backend._eigh_pad_applies(torch, _fake())


def test_real_cpu_tensors_never_padded():
    for dtype in (torch.float32, torch.float64):
        assert not _backend._eigh_pad_applies(torch, torch.zeros(300, 300, dtype=dtype))


@pytest.fixture
def force_pad(monkeypatch):
    """Make the backend pad CPU tensors (as it would CUDA) and count pads."""
    gate = _backend._eigh_pad_applies
    pad = _backend._padded_eigh
    calls = []

    def padded(*args, **kwargs):
        calls.append(args[2].shape)
        return pad(*args, **kwargs)

    monkeypatch.setattr(
        _backend, "_eigh_pad_applies", lambda t, a, force=False: gate(t, a, True)
    )
    monkeypatch.setattr(_backend, "_padded_eigh", padded)
    return calls


@pytest.mark.parametrize("method", ["eigh", "eigh_safe", "eigvalsh", "eigvalsh_safe"])
def test_backend_methods_pad(force_pad, method):
    be = _backend.get_backend("torch")
    A = _psd(300).float()
    out = getattr(be, method)(A)
    ref = (
        torch.linalg.eigh(A) if method.startswith("eigh") else torch.linalg.eigvalsh(A)
    )
    assert force_pad == [(300, 300)]
    # same result type as an unpadded call (n=100 is outside the window), e.g.
    # torch.return_types.linalg_eigh with .eigenvalues / .eigenvectors
    assert type(out) is type(getattr(be, method)(_psd(100).float()))
    if method == "eigh":
        assert torch.equal(out.eigenvalues, out[0])
    if method.startswith("eigh"):
        (w, V), (w0, V0) = out, ref
        assert V.shape == V0.shape and V.dtype == V0.dtype
        assert V.stride() == V0.stride()
        _check_pairs(A, w, V, *torch.linalg.eigh(A.double()), rtol=1e-5)
    else:
        w, w0 = out, ref
    assert w.shape == w0.shape and w.dtype == w0.dtype and w.is_contiguous()
    atol = 1e-5 * w0.abs().max().item()
    np.testing.assert_allclose(w.numpy(), w0.numpy(), rtol=0, atol=atol)


@pytest.mark.parametrize("method", ["eigh", "eigh_safe", "eigvalsh", "eigvalsh_safe"])
def test_backend_methods_outside_window_unpadded(force_pad, method):
    """Batched, small, large and float64 input take the plain solver."""
    be = _backend.get_backend("torch")
    for A in (
        _psd(100).float(),
        _psd(600).float(),
        _psd(300),
        torch.stack([_psd(300, s).float() for s in range(2)]),
    ):
        out = getattr(be, method)(A)
        plain = getattr(torch.linalg, method.replace("_safe", ""))(A)
        for o, p in zip(
            out if isinstance(out, tuple) else (out,),
            plain if isinstance(plain, tuple) else (plain,),
        ):
            assert torch.equal(o, p)
    assert force_pad == []


@pytest.mark.parametrize("vectors", [False, True])
def test_padded_non_convergence_falls_back_to_plain(vectors):
    """cuSOLVER can fail to converge on the padded matrix where the plain one
    succeeds (seen on an L4 with a 420 x 420 KCI product kernel): the plain
    solve then runs, so the result is the unpadded one."""
    A = _psd(300).float()
    err = getattr(torch.linalg, "LinAlgError", RuntimeError)
    calls = []
    plain = torch.linalg.eigh if vectors else torch.linalg.eigvalsh

    def solver(x):
        calls.append(x.shape[0])
        if x.shape[0] == _backend._PAD_TO:
            raise err("linalg.eigh: The algorithm failed to converge (error code: 1).")
        return plain(x)

    out = _backend._eigh_maybe_padded(torch, solver, A, vectors=vectors, force=True)
    assert calls == [_backend._PAD_TO, 300]
    ref = plain(A)
    if vectors:
        assert torch.equal(out[0], ref[0]) and torch.equal(out[1], ref[1])
    else:
        assert torch.equal(out, ref)


def test_padded_other_errors_propagate():
    """Only a torch.linalg numerical error (LinAlgError, any message) falls
    back; any other error, e.g. a plain RuntimeError, is raised from the padded
    attempt."""
    A = _psd(300).float()
    calls = []

    def solver(x):
        calls.append(x.shape[0])
        raise RuntimeError("some other failure")

    with pytest.raises(RuntimeError, match="some other failure"):
        _backend._eigh_maybe_padded(torch, solver, A, vectors=False, force=True)
    assert calls == [_backend._PAD_TO]


def test_padded_linalg_error_with_any_message_falls_back():
    """A LinAlgError whose wording differs from cuSOLVER's still abandons the
    padded solve: the plain solve runs."""
    err = getattr(torch.linalg, "LinAlgError", None)
    if err is None:
        pytest.skip("torch without LinAlgError")
    A = _psd(300).float()
    calls = []

    def solver(x):
        calls.append(x.shape[0])
        if x.shape[0] == _backend._PAD_TO:
            raise err("convergence failed in some backend")
        return torch.linalg.eigvalsh(x)

    out = _backend._eigh_maybe_padded(torch, solver, A, vectors=False, force=True)
    assert calls == [_backend._PAD_TO, 300]
    assert torch.equal(out, torch.linalg.eigvalsh(A))


@pytest.mark.parametrize("method", ["eigh_safe", "eigvalsh_safe"])
@pytest.mark.parametrize("message", ["failed to converge (error code: 1)", "other"])
def test_safe_padded_failure_takes_plain_float64_solve(
    force_pad, monkeypatch, method, message
):
    """The path KCI uses: a ``*_safe`` method whose padded float32 solve raises
    a LinAlgError (any message). The 300 x 300 matrix is then solved in float64
    and cast back: no plain float32 solve, no float64 solve of the padded
    matrix."""
    be = _backend.get_backend("torch")
    A = _psd(300).float()
    err = getattr(torch.linalg, "LinAlgError", RuntimeError)
    name = "eigh" if method == "eigh_safe" else "eigvalsh"
    real = getattr(torch.linalg, name)
    ref = real(A.double())
    seen = []

    def flaky(x, *args, **kwargs):
        seen.append((x.shape[0], x.dtype))
        if x.shape[0] == _backend._PAD_TO:
            raise err(f"linalg.eigh: {message}")
        return real(x, *args, **kwargs)

    monkeypatch.setattr(torch.linalg, name, flaky)
    out = getattr(be, method)(A)
    assert seen == [(_backend._PAD_TO, torch.float32), (300, torch.float64)]
    if name == "eigh":
        assert out[0].dtype == torch.float32 and out[1].dtype == torch.float32
        assert torch.equal(out[0], ref[0].float())
        assert torch.equal(out[1], ref[1].float())
    else:
        assert out.dtype == torch.float32
        assert torch.equal(out, ref.float())


@pytest.mark.parametrize("method", ["eigh_safe", "eigvalsh_safe"])
def test_safe_float64_fallback_failure_propagates(force_pad, monkeypatch, method):
    """If the float64 fallback fails too, its error is raised."""
    be = _backend.get_backend("torch")
    A = _psd(300).float()
    err = getattr(torch.linalg, "LinAlgError", RuntimeError)
    name = "eigh" if method == "eigh_safe" else "eigvalsh"

    def broken(x, *args, **kwargs):
        raise err(f"linalg.eigh: failed to converge ({x.dtype})")

    monkeypatch.setattr(torch.linalg, name, broken)
    with pytest.raises(RuntimeError, match="float64"):
        getattr(be, method)(A)
