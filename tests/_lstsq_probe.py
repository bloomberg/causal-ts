# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests that need torch's CPU ``lstsq`` to repeat itself bit for bit.

Some torch builds (seen on torch 2.6.0, MKL) return a different basic solution
from the default CPU driver (``gelsy``) on repeated calls with the same
rank-deficient input; the answer depends on what the allocator handed out.
Tests that compare a declined ParCorr test's fallback with the OLS path bit for
bit cannot hold there: they keep only their build-independent checks (the
decline, rho in [-1, 1]), or, where the spread over 200 calls stays at float32
rounding, compare with a tolerance. torch 2.15 repeats itself, so the exact
checks run there.
"""

import functools

import numpy as np


def _rank_deficient_cases():
    """A duplicated column (150 x 3, rank 2) and a wider design (40 x 12, rank
    6), since the non-repeating solutions may depend on the shape."""
    rng = np.random.default_rng(9)
    a, c, d = rng.standard_normal((3, 150))
    yield np.column_stack([c, c, d]), a
    rng = np.random.default_rng(4)
    base = rng.standard_normal((40, 6))
    wide = np.column_stack([base, base[:, :4] @ rng.standard_normal((4, 6))])
    yield wide, rng.standard_normal(40)


@functools.lru_cache(maxsize=None)
def torch_lstsq_repeats(n_calls=200):
    """Whether ``torch.linalg.lstsq`` gives the same solution on ``n_calls``
    repeated CPU calls with each of two rank-deficient float32 matrices
    (``True`` without torch).

    On torch 2.6.0 (MKL) both matrices gave a different solution by the
    second repeat in 12 of 12 fresh processes; on a build that repeats, the
    2 x 200 calls take about 0.4 s, once per process.
    """
    try:
        import torch
    except Exception:  # noqa: BLE001
        return True
    held = []
    for A, b in _rank_deficient_cases():
        A = torch.tensor(A, dtype=torch.float32)
        b = torch.tensor(b, dtype=torch.float32)[:, None]
        first = torch.linalg.lstsq(A, b).solution
        # Two back-to-back calls often agree; vary the allocator state.
        for i in range(n_calls):
            held.append(torch.empty(1 + 997 * i))
            if not torch.equal(torch.linalg.lstsq(A, b).solution, first):
                return False
    return True


def lstsq_rtol(rtol):
    """``0`` (exact) where torch's CPU ``lstsq`` repeats itself, else ``rtol``:
    the measured float32 spread of the compared result on a build that does not
    (torch 2.6.0, 200 repeated calls), with headroom."""
    return 0.0 if torch_lstsq_repeats() else rtol
