# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Symmetric eigensolvers that survive MKL's float32 workspace bug.

PyTorch's CPU build links Intel oneMKL on Linux. For a float32 matrix of
order ``n >= 2895``, the LAPACK workspace size ``1 + 6n + 2n^2`` that
``eigh`` (and so ``pinv(hermitian=True)``) requests passes 2**24, float32
rounds it down, and MKL rejects its own workspace ("Parameter 8 was incorrect
on entry to SSYEVD"), raising ``RuntimeError: ... linalg.eigh: Argument 8 has
illegal value``. Builds using Accelerate (macOS) or OpenBLAS, and CUDA, are
not affected.

On an MKL CPU build at that size these wrappers decompose in float64 and cast
back, so MKL never prints its error. Elsewhere they call torch unchanged, with
the same float64 retry if that error still occurs. Results are bit-for-bit
unchanged below 2895 rows and on non-MKL builds.

The same float64 retry covers a float32 solve that raises ``LinAlgError``
(e.g. "failed to converge"): cuSOLVER occasionally gives up on an
ill-conditioned float32 kernel matrix that float64 solves. A solve that
succeeds is unchanged.
"""

import torch

_MKL_MIN_N = 2895  # smallest n with 1 + 6n + 2n^2 > 2**24
# torch's numerical-failure exception (a RuntimeError subclass); torch builds
# without it fall back to matching the convergence message.
LINALG_ERROR = getattr(torch.linalg, "LinAlgError", None)


def is_linalg_failure(err: BaseException) -> bool:
    """``err`` is a numerical failure of a ``torch.linalg`` solver."""
    if LINALG_ERROR is not None:
        return isinstance(err, LINALG_ERROR)
    return isinstance(err, RuntimeError) and "failed to converge" in str(err)


def _mkl_will_fail(a: torch.Tensor) -> bool:
    return (
        a.dtype == torch.float32
        and a.device.type == "cpu"
        and a.shape[-1] >= _MKL_MIN_N
        and torch.backends.mkl.is_available()
    )


def _float64_retry_helps(err: RuntimeError, a: torch.Tensor) -> bool:
    """A float32 failure that a float64 solve can avoid: MKL's workspace
    error (retried as before, whatever the input), or a numerical failure
    (``LinAlgError``) on a finite matrix. A ``LinAlgError`` on a non-finite
    matrix is not retried, so its error is unchanged."""
    if a.dtype != torch.float32:
        return False
    if "illegal value" in str(err):
        return True
    return is_linalg_failure(err) and bool(torch.isfinite(a).all())


def eigh_float64(a: torch.Tensor):
    """``torch.linalg.eigh`` of ``a`` in float64, cast back to ``a.dtype``."""
    vals, vecs = torch.linalg.eigh(a.double())
    return vals.to(a.dtype), vecs.to(a.dtype)


def eigvalsh_float64(a: torch.Tensor) -> torch.Tensor:
    """``torch.linalg.eigvalsh`` of ``a`` in float64, cast back to ``a.dtype``."""
    return torch.linalg.eigvalsh(a.double()).to(a.dtype)


def eigh(a: torch.Tensor):
    """``torch.linalg.eigh`` with the float64 retry (MKL's float32 workspace
    error, or a float32 ``LinAlgError``)."""
    if not _mkl_will_fail(a):
        try:
            return torch.linalg.eigh(a)
        except RuntimeError as err:
            if not _float64_retry_helps(err, a):
                raise
    vals, vecs = torch.linalg.eigh(a.double())
    return vals.to(a.dtype), vecs.to(a.dtype)


def eigvalsh(a: torch.Tensor) -> torch.Tensor:
    """``torch.linalg.eigvalsh`` with the float64 retry (MKL's float32
    workspace error, or a float32 ``LinAlgError``).

    Values-only requests a small workspace, but with autograd enabled torch
    also computes eigenvectors, which hits the same MKL failure.
    """
    if a.requires_grad and torch.is_grad_enabled() and _mkl_will_fail(a):
        return torch.linalg.eigvalsh(a.double()).to(a.dtype)
    try:
        return torch.linalg.eigvalsh(a)
    except RuntimeError as err:
        if not _float64_retry_helps(err, a):
            raise
        return torch.linalg.eigvalsh(a.double()).to(a.dtype)


def pinv_hermitian(a: torch.Tensor) -> torch.Tensor:
    """``torch.linalg.pinv(a, hermitian=True)`` with the float64 retry (MKL's
    float32 workspace error, or a float32 ``LinAlgError``).

    Uses torch's default tolerance; the fallback keeps float32's default
    cutoff, which float64's much smaller one would otherwise replace.
    """
    if not _mkl_will_fail(a):
        try:
            return torch.linalg.pinv(a, hermitian=True)
        except RuntimeError as err:
            if not _float64_retry_helps(err, a):
                raise
    rtol = torch.finfo(a.dtype).eps * max(a.shape[-2:])
    return torch.linalg.pinv(a.double(), hermitian=True, rtol=rtol).to(a.dtype)
