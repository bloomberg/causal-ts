# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""A centred PSD matrix with an eigenspace above the cut that start vectors
cannot see (tests only): adversarial inputs for the partial eigensolver's
miss check and safeguard.

The start vectors lie in an invariant subspace (``visible`` = ``Qv``) with 30
eigenvalues from 1 down to 2e-5 and a fast decay below the cut (1e-5 = 1e-5 *
max); ``hidden`` orthonormal directions, orthogonal to the constant vector and
to ``Qv``, have eigenvalue 1.1e-5 (10% above the cut); the rest lie below the
cut. A solver started inside ``Qv`` never leaves it in exact arithmetic, so it
finds 30 pairs above the cut instead of ``30 + hidden``.
"""

import numpy as np


def hidden_eigenspace_matrix(n, starts, hidden=20, m_vis=200, seed=5):
    """``(A, Qv, lv, n_above)``: ``A`` and its visible part ``Qv diag(lv) Qv^T``."""
    rng = np.random.default_rng(seed)
    starts = np.reshape(starts, (n, -1))
    e = np.ones((n, 1)) / np.sqrt(n)
    S = np.column_stack([starts, rng.standard_normal((n, m_vis - starts.shape[1]))])
    Qv = np.linalg.qr(S - e @ (e.T @ S))[0]
    R = rng.standard_normal((n, n - 1 - m_vis))
    for _ in range(2):
        R = R - e @ (e.T @ R)
        R = R - Qv @ (Qv.T @ R)
    Qr = np.linalg.qr(R)[0]
    Hd, W = Qr[:, :hidden], Qr[:, hidden:]
    lv = np.concatenate(
        [
            np.logspace(0, np.log10(2e-5), 30),
            np.logspace(np.log10(5e-6), -9, m_vis - 30),
        ]
    )
    lw = np.logspace(np.log10(9e-6), -9, W.shape[1])
    A = (Qv * lv) @ Qv.T + 1.1e-5 * Hd @ Hd.T + (W * lw) @ W.T
    return (A + A.T) / 2, Qv, lv, 30 + hidden


def hidden_spike_matrix(n, starts, top=100, tail=0.4e-5, spike=300e-5, seed=5):
    """``(A, n_above)``, a hidden spike far above the cut: the start vectors
    span (after removing the constant direction) an invariant subspace with
    ``top`` eigenvalues 1 and the rest ``tail`` (below the cut 1e-5); one
    direction orthogonal to it and to the constant vector has eigenvalue
    ``spike`` (300 x the cut); everything else is 0. A solver started inside
    the visible subspace keeps ``top`` pairs instead of ``top + 1``."""
    rng = np.random.default_rng(seed)
    S = np.reshape(starts, (n, -1))
    e = np.ones((n, 1)) / np.sqrt(n)
    Qv = np.linalg.qr(S - e @ (e.T @ S))[0]
    h = rng.standard_normal((n, 1))
    for _ in range(2):
        h = h - e @ (e.T @ h)
        h = h - Qv @ (Qv.T @ h)
    h = h / np.linalg.norm(h)
    lv = np.full(Qv.shape[1], tail)
    lv[:top] = 1.0
    A = (Qv * lv) @ Qv.T + spike * h @ h.T
    return (A + A.T) / 2, top + 1
