# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Z-space neighbours for the CMIknn nearest-neighbour shuffle test.

Used by :class:`~causalts.ci_tests.cmiknn.CMIknn` on every backend, so all
of them shuffle among exactly the same neighbours.
"""

import numpy as np
from scipy import spatial

#: Largest number of (row, candidate) pairs held at once.
_MAX_CANDIDATES = 1 << 22


def shuffle_neighbors(z, k):
    """Each row's ``k`` nearest rows of ``z`` in the max-norm (itself included
    unless more than ``k`` rows share its exact value; then the lowest-numbered
    of them are kept).

    Ties are broken by index: rows at the same distance are ordered by row
    number, and of the rows tied at the k-th distance the lowest-numbered are
    kept. ``cKDTree.query`` alone returns an arbitrary subset of such a tie
    group, set by the tree's internals (scipy version, platform), and with
    |Z| >= 2 rank-transformed Z has many of them.

    The tree is asked for more than ``k`` neighbours, and again with twice as
    many for the rows whose last returned distance still equals their k-th
    one, until every row has its whole tie group at the k-th distance. The
    candidates are then sorted by (distance, index). Rows with equal values
    have the same neighbours, so each distinct row is searched once (discrete
    or constant Z under ``transform=None`` / ``'standardize'`` would otherwise
    need all T candidates for every row), and the candidate arrays are built
    in batches of at most ``_MAX_CANDIDATES`` entries.

    Parameters
    ----------
    z : array, shape (T, dim_z)
    k : int
        Neighbours per row, ``1 <= k <= T``.

    Returns
    -------
    neighbors : int32 array, shape (T, k), nearest first.
    """
    z = np.ascontiguousarray(z, dtype=np.float64)
    T = z.shape[0]
    k = int(k)
    if not 1 <= k <= T:
        raise ValueError(f"k must be in [1, {T}], got {k}")
    tree = spatial.cKDTree(z)
    uniq, inverse = np.unique(z, axis=0, return_inverse=True)
    inverse = np.asarray(inverse).ravel()
    U = uniq.shape[0]
    out = np.empty((U, k), dtype=np.int32)
    rows = np.arange(U)
    fetch = min(T, 2 * k)
    while rows.size:
        batch = max(1, _MAX_CANDIDATES // fetch)
        pending = []
        for b0 in range(0, rows.size, batch):
            r = rows[b0 : b0 + batch]
            dist, idx = tree.query(uniq[r], k=fetch, p=np.inf, eps=0.0)
            dist = dist.reshape(r.size, fetch)
            idx = idx.reshape(r.size, fetch)
            # whole tie group seen: the last candidate is farther than the
            # k-th, or every row was returned
            if fetch < T:
                done = dist[:, -1] > dist[:, k - 1]
            else:
                done = np.ones(r.size, dtype=bool)
            order = np.lexsort((idx[done], dist[done]), axis=-1)[:, :k]
            out[r[done]] = np.take_along_axis(idx[done], order, axis=1)
            pending.append(r[~done])
        rows = np.concatenate(pending)
        fetch = min(T, 2 * fetch)
    return out[inverse]
