# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""A cheaper ``deepcopy`` for the ``CausalGraph`` objects CDNOTS passes along."""

from __future__ import annotations

from copy import deepcopy

import numpy as np

# Exact types whose values are immutable (so a deep copy equals the original).
_ATOMIC = frozenset(
    {int, float, bool, str, np.int64, np.int32, np.intp, np.float64, np.bool_}
)


def _keep_alive(memo, obj):
    """Hold ``obj`` for the memo's lifetime, as ``copy.deepcopy`` does, so
    no id in the memo can be reused by a new object."""
    memo.setdefault(id(memo), []).append(obj)


def _copy_sepset(sep, memo):
    """``deepcopy(sep)`` for an object array of separating-set lists.

    Each list is copied (``append_value`` grows them in place) and its tuples
    are shared; anything else goes through ``deepcopy`` with the same
    ``memo``, so objects with their own ``__deepcopy__`` (``LazySepset``
    returns itself) and lists shared between cells copy exactly as before.
    The array and every list enter the memo before their contents are
    copied, as ``deepcopy`` registers a container before its children, so
    self, mutual and array-referencing cycles keep their alias structure.
    Returns None (caller falls back to ``deepcopy``) for a layout whose
    cells cannot be walked through a view.
    """
    out = sep.copy(order="K")  # the memory layout deepcopy keeps
    flat = out.ravel(order="K")
    if out.size and not np.shares_memory(flat, out):
        return None
    memo[id(sep)] = out
    _keep_alive(memo, sep)
    # A tuple of plain scalars (a separating set) is immutable, so sharing it
    # is indistinguishable from a deep copy.
    atomic = _ATOMIC.issuperset
    for i, cell in enumerate(flat):
        if cell is None:
            continue
        if type(cell) is list:
            new = memo.get(id(cell))
            if new is None:
                new = []
                memo[id(cell)] = new
                _keep_alive(memo, cell)
                new.extend(
                    (
                        e
                        if type(e) is tuple and atomic(map(type, e))
                        else deepcopy(e, memo)
                    )
                    for e in cell
                )
            flat[i] = new
        else:
            flat[i] = deepcopy(cell, memo)
    return out


def copy_graph(cg):
    """``deepcopy(cg)``, without deep-copying every separating set.

    ``cg.sepset`` (an object array of lists of tuples) is most of the cost
    of deep-copying a graph after the skeleton search. It is copied by
    :func:`_copy_sepset`; every other attribute goes through ``deepcopy``
    unchanged, sharing one memo.
    """
    sep = getattr(cg, "sepset", None)
    if not (isinstance(sep, np.ndarray) and sep.dtype == object):
        return deepcopy(cg)
    memo = {}
    if _copy_sepset(sep, memo) is None:
        return deepcopy(cg)
    return deepcopy(cg, memo)
