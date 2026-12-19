# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Float32 fallback for MKL's symmetric-eigensolver workspace bug.

The real failure needs Linux + oneMKL and n >= 2895, so these tests fake it by
making the float32 call raise the error MKL produces.
"""

import pytest

torch = pytest.importorskip("torch")

from causalts.utils import torch_linalg as tla

MKL_ERROR = (
    'false INTERNAL ASSERT FAILED at "BatchLinearAlgebra.cpp":1601, please report '
    "a bug to PyTorch. linalg.eigh: Argument 8 has illegal value."
)


def _spd(n=6, dtype=torch.float32):
    g = torch.Generator().manual_seed(0)
    a = torch.randn(n, n, generator=g, dtype=torch.float64)
    return (a @ a.T + n * torch.eye(n, dtype=torch.float64)).to(dtype)


@pytest.fixture
def mkl_bug(monkeypatch):
    """Make float32 eigh/eigvalsh/pinv(hermitian) fail as oneMKL does."""
    calls = {"float32": 0}

    def wrap(fn):
        def broken(a, *args, **kwargs):
            if a.dtype == torch.float32:
                calls["float32"] += 1
                raise RuntimeError(MKL_ERROR)
            return fn(a, *args, **kwargs)

        return broken

    for name in ("eigh", "eigvalsh", "pinv"):
        monkeypatch.setattr(torch.linalg, name, wrap(getattr(torch.linalg, name)))
    return calls


def test_unaffected_calls_are_unchanged():
    a = _spd()
    vals, vecs = tla.eigh(a)
    ref_vals, ref_vecs = torch.linalg.eigh(a)
    assert torch.equal(vals, ref_vals) and torch.equal(vecs, ref_vecs)
    assert torch.equal(tla.eigvalsh(a), torch.linalg.eigvalsh(a))
    assert torch.equal(tla.pinv_hermitian(a), torch.linalg.pinv(a, hermitian=True))


def test_fallback_recovers_in_float32(mkl_bug):
    a = _spd()
    a64 = a.double()
    vals, vecs = tla.eigh(a)
    assert vals.dtype == vecs.dtype == torch.float32
    assert torch.allclose(vals.double(), torch.linalg.eigh(a64)[0], rtol=1e-5)
    w = tla.eigvalsh(a)
    assert w.dtype == torch.float32
    assert torch.allclose(w.double(), torch.linalg.eigvalsh(a64), rtol=1e-5)
    p = tla.pinv_hermitian(a)
    assert p.dtype == torch.float32
    assert torch.allclose(p @ a, torch.eye(6), atol=1e-4)
    assert mkl_bug["float32"] == 3


def test_other_errors_propagate(monkeypatch):
    def fail(a, *args, **kwargs):
        raise RuntimeError("linalg.eigh: The algorithm failed to converge")

    monkeypatch.setattr(torch.linalg, "eigh", fail)
    with pytest.raises(RuntimeError, match="failed to converge"):
        tla.eigh(_spd())


def test_float64_errors_propagate(monkeypatch):
    def fail(a, *args, **kwargs):
        raise RuntimeError(MKL_ERROR)

    monkeypatch.setattr(torch.linalg, "eigvalsh", fail)
    with pytest.raises(RuntimeError, match="illegal value"):
        tla.eigvalsh(_spd(dtype=torch.float64))


def test_infer_nonsta_dir_survives_mkl_bug(mkl_bug):
    """The CDNOTS phase-3 call that crashed on 3000-row grid problems."""
    import numpy as np
    import pandas as pd

    from causalts.cdnots.phase3_utils import infer_nonsta_dir

    rng = np.random.default_rng(0)
    t = 80
    x = rng.normal(size=t)
    y = 0.8 * x + rng.normal(size=t)
    c = pd.DataFrame({"c": np.linspace(0, 1, t)})
    infer_nonsta_dir(pd.DataFrame({"x": x}), pd.DataFrame({"y": y}), c, backend="torch")
    assert mkl_bug["float32"] >= 2


def test_mkl_size_goes_straight_to_float64(monkeypatch):
    """On an MKL CPU build at n >= 2895, float32 is never attempted."""
    monkeypatch.setattr(tla, "_MKL_MIN_N", 6)
    monkeypatch.setattr(torch.backends.mkl, "is_available", lambda: True)
    seen = []

    def spy(fn):
        def call(a, *args, **kwargs):
            seen.append(a.dtype)
            return fn(a, *args, **kwargs)

        return call

    for name in ("eigh", "pinv"):
        monkeypatch.setattr(torch.linalg, name, spy(getattr(torch.linalg, name)))
    a = _spd()
    assert tla.eigh(a)[0].dtype == torch.float32
    assert tla.pinv_hermitian(a).dtype == torch.float32
    assert seen == [torch.float64, torch.float64]
    seen.clear()
    tla.eigh(_spd(n=5))
    assert seen == [torch.float32]


def test_pinv_fallback_keeps_float32_cutoff(mkl_bug):
    """A tiny eigenvalue that float32 pinv zeroes must stay zeroed on fallback."""
    q, _ = torch.linalg.qr(
        torch.randn(6, 6, generator=torch.Generator().manual_seed(1))
    )
    w = torch.tensor([1e-9, 1.0, 2.0, 3.0, 4.0, 5.0])
    a = (q @ torch.diag(w) @ q.T).float()
    p = tla.pinv_hermitian(a)
    assert p.abs().max() < 10  # 1/1e-9 would be ~1e9


def test_eigvalsh_with_grad_goes_straight_to_float64(monkeypatch):
    monkeypatch.setattr(tla, "_MKL_MIN_N", 6)
    monkeypatch.setattr(torch.backends.mkl, "is_available", lambda: True)
    seen = []
    orig = torch.linalg.eigvalsh

    def spy(a, *args, **kwargs):
        seen.append(a.dtype)
        return orig(a, *args, **kwargs)

    monkeypatch.setattr(torch.linalg, "eigvalsh", spy)
    a = _spd().requires_grad_()
    w = tla.eigvalsh(a)
    w.sum().backward()
    assert seen == [torch.float64] and a.grad.dtype == torch.float32
    seen.clear()
    tla.eigvalsh(_spd())  # no grad: values-only workspace, float32 is fine
    assert seen == [torch.float32]


CONVERGE_ERROR = (
    "linalg.eigh: The algorithm failed to converge because the input matrix is "
    "ill-conditioned or has too many repeated eigenvalues (error code: 1)."
)


@pytest.mark.parametrize("name", ["eigh", "eigvalsh", "pinv_hermitian"])
def test_float32_non_convergence_retries_in_float64(name, monkeypatch):
    """cuSOLVER can fail to converge on an ill-conditioned float32 matrix that
    float64 solves: the wrappers retry in float64 and cast back."""
    err = getattr(torch.linalg, "LinAlgError", RuntimeError)
    seen = []

    def wrap(fn):
        def flaky(a, *args, **kwargs):
            seen.append(a.dtype)
            if a.dtype == torch.float32:
                raise err(CONVERGE_ERROR)
            return fn(a, *args, **kwargs)

        return flaky

    for fn in ("eigh", "eigvalsh", "pinv"):
        monkeypatch.setattr(torch.linalg, fn, wrap(getattr(torch.linalg, fn)))
    a = _spd()
    out = getattr(tla, name)(a)
    assert seen == [torch.float32, torch.float64]
    first = out[0] if name == "eigh" else out
    assert first.dtype == torch.float32


def test_float64_non_convergence_is_raised(monkeypatch):
    """float64 has nothing wider to retry in: the error propagates."""
    err = getattr(torch.linalg, "LinAlgError", RuntimeError)

    def broken(a, *args, **kwargs):
        raise err(CONVERGE_ERROR)

    monkeypatch.setattr(torch.linalg, "eigvalsh", broken)
    with pytest.raises(RuntimeError, match="failed to converge"):
        tla.eigvalsh(_spd(dtype=torch.float64))


def test_linalg_error_with_any_message_retries_in_float64(monkeypatch):
    """Any float32 LinAlgError on a finite matrix retries in float64, whatever
    its wording."""
    err = getattr(torch.linalg, "LinAlgError", None)
    if err is None:
        pytest.skip("torch without LinAlgError")
    seen = []
    real = torch.linalg.eigvalsh

    def flaky(a, *args, **kwargs):
        seen.append(a.dtype)
        if a.dtype == torch.float32:
            raise err("convergence failed in some backend")
        return real(a, *args, **kwargs)

    monkeypatch.setattr(torch.linalg, "eigvalsh", flaky)
    out = tla.eigvalsh(_spd())
    assert seen == [torch.float32, torch.float64] and out.dtype == torch.float32


def test_non_finite_matrix_is_not_retried(monkeypatch):
    """A LinAlgError on a matrix holding NaN/Inf is raised unchanged."""
    err = getattr(torch.linalg, "LinAlgError", RuntimeError)
    seen = []

    def broken(a, *args, **kwargs):
        seen.append(a.dtype)
        raise err("linalg.eigh: failed to converge")

    monkeypatch.setattr(torch.linalg, "eigvalsh", broken)
    a = _spd()
    a[0, 1] = a[1, 0] = float("nan")
    with pytest.raises(RuntimeError, match="failed to converge"):
        tla.eigvalsh(a)
    assert seen == [torch.float32]


def test_other_runtime_errors_are_not_retried(monkeypatch):
    """A plain RuntimeError that is neither MKL's workspace error nor a
    LinAlgError is raised unchanged."""
    seen = []

    def broken(a, *args, **kwargs):
        seen.append(a.dtype)
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(torch.linalg, "eigvalsh", broken)
    with pytest.raises(RuntimeError, match="out of memory"):
        tla.eigvalsh(_spd())
    assert seen == [torch.float32]
