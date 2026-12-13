# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Orthonormal basis of a matrix's columns without LAPACK's QR.

On macOS (Accelerate), ``numpy.linalg.qr`` / ``scipy.linalg.qr`` of some square
matrices (e.g. 550 x 550, 600 x 600) can corrupt the heap, and the test process
crashes later. Tests that need a random orthogonal matrix use :func:`orth`.
"""

import numpy as np
from scipy.linalg import solve_triangular


def orth(X):
    """``Q`` with orthonormal columns spanning ``X``'s (full column rank).

    CholeskyQR2: two passes of ``Q = X R^{-1}`` with ``R`` the Cholesky factor
    of ``X^T X``. Equals the Householder QR's ``Q`` up to column signs, so a
    matrix ``Q diag(lam) Q^T`` built from it is unchanged.
    """
    Q = np.asarray(X, dtype=np.float64)
    for _ in range(2):
        R = np.linalg.cholesky(Q.T @ Q).T
        Q = solve_triangular(R, Q.T, trans="T", lower=False).T
    return Q
