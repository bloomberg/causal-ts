# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""copy_graph must copy a CausalGraph exactly as deepcopy does: same values,
same alias structure (shared references, cycles), same array layout, and no
mutable state shared with the original."""

import copy
import enum
import pickle

import numpy as np
import pytest

from causalts.cdnots._graph_copy import copy_graph
from causalts.cdnots.skeleton_discovery import LazySepset, initialize_graph

_SCALARS = (int, float, str, bool, type(None), np.generic)


def _enc(o, seen):
    """Value plus alias structure: each mutable object is numbered on first
    visit and later visits become references to that number."""
    if isinstance(o, _SCALARS):
        return ("v", type(o).__name__, repr(o))
    if type(o) is tuple and all(isinstance(v, _SCALARS) for v in o):
        return ("t", tuple(_enc(v, seen) for v in o))
    if id(o) in seen:
        return ("ref", seen[id(o)])
    seen[id(o)] = len(seen)
    if isinstance(o, tuple):
        return ("tuple", [_enc(v, seen) for v in o])
    if isinstance(o, list):
        return ("list", [_enc(v, seen) for v in o])
    if isinstance(o, dict):
        return ("dict", [(_enc(k, seen), _enc(v, seen)) for k, v in o.items()])
    if isinstance(o, (set, frozenset)):
        return ("set", sorted(repr(v) for v in o))
    if isinstance(o, np.ndarray):
        layout = (o.flags.c_contiguous, o.flags.f_contiguous)
        if o.dtype == object:
            return ("ndo", o.shape, layout, [_enc(v, seen) for v in o.ravel("K")])
        return ("arr", str(o.dtype), o.shape, layout, o.tobytes("K"))
    if isinstance(o, LazySepset):
        return ("lazy", sorted(o.known()))
    if isinstance(o, enum.Enum) or isinstance(o, type) or callable(o):
        return ("atom", repr(o))
    if hasattr(o, "__dict__"):
        return (type(o).__name__, [(k, _enc(v, seen)) for k, v in vars(o).items()])
    return ("opaque", type(o).__name__)


def enc(o):
    return _enc(o, {})


def _mutable_ids(o, seen=None, out=None):
    seen = set() if seen is None else seen
    out = set() if out is None else out
    if id(o) in seen or isinstance(o, _SCALARS) or isinstance(o, LazySepset):
        return out
    seen.add(id(o))
    if isinstance(o, (list, dict, set, np.ndarray)):
        out.add(id(o))
    kids = []
    if isinstance(o, dict):
        kids = list(o.values())
    elif isinstance(o, (list, tuple, set, frozenset)):
        kids = list(o)
    elif isinstance(o, np.ndarray) and o.dtype == object:
        kids = list(o.ravel("K"))
    for k in kids:
        _mutable_ids(k, seen, out)
    return out


def _random_cell(rng, pool):
    kind = rng.integers(0, 9)
    if kind == 0:
        return None
    if kind == 1:
        return [tuple(np.int64(v) for v in rng.integers(0, 9, rng.integers(0, 3)))]
    if kind == 2:
        return [(1, 2), [3, [4, 5]], {"a": [6]}]
    if kind == 3:
        return [{1, 2}, frozenset({3}), np.arange(3.0)]
    if kind == 4:
        return [np.array([[1], (2,)], dtype=object)]
    if kind == 5 and pool:  # shared with an earlier cell
        return pool[rng.integers(0, len(pool))]
    if kind == 6:  # self-cycle
        a = [(0,)]
        a.append(a)
        return a
    if kind == 7:  # mutual cycle
        a, b = [(1,)], [(2,)]
        a.append(b)
        b.append(a)
        return a
    return [LazySepset(None, [], 1, None, found=(int(rng.integers(0, 5)),))]


def _graph(seed, order="C"):
    rng = np.random.default_rng(seed)
    cg = initialize_graph(np.zeros((10, 5)))
    sep = np.empty((5, 5), dtype=object, order=order)
    pool = []
    for i in range(5):
        for j in range(5):
            cell = _random_cell(rng, pool)
            if isinstance(cell, list):
                pool.append(cell)
            sep[i, j] = cell
    cg.sepset = sep
    cg.extra = {"shared": pool[0] if pool else None, "arr": np.ones(2)}
    return cg


@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("seed", range(25))
def test_copy_graph_matches_deepcopy_structure(seed, order):
    cg = _graph(seed, order)
    ref = enc(copy.deepcopy(cg))
    for c in (copy_graph(cg), copy_graph(copy_graph(cg))):
        assert enc(c) == ref
        assert enc(c) == enc(cg)
        assert c.sepset.flags.f_contiguous == cg.sepset.flags.f_contiguous
        assert not (_mutable_ids(c) & _mutable_ids(cg))
        assert enc(pickle.loads(pickle.dumps(c))) == ref


def test_cell_referencing_the_array_keeps_its_cycle():
    # deepcopy itself recurses forever on this (ndarray registers itself in the
    # memo only after copying its items); copy_graph keeps the cycle.
    cg = initialize_graph(np.zeros((10, 3)))
    cg.sepset[0, 1] = [(1,), cg.sepset]
    c = copy_graph(cg)
    assert c.sepset[0, 1][1] is c.sepset
    assert c.sepset is not cg.sepset
    assert c.sepset[0, 1] is not cg.sepset[0, 1]


def test_non_contiguous_sepset_view_is_copied():
    cg = initialize_graph(np.zeros((10, 4)))
    big = np.empty((8, 8), dtype=object)
    big[::2, ::2] = cg.sepset
    view = big[::2, ::2]
    view[0, 1] = [(2,)]
    cg.sepset = view
    c = copy_graph(cg)
    assert enc(c) == enc(copy.deepcopy(cg))
    assert c.sepset[0, 1] == [(2,)] and c.sepset[0, 1] is not view[0, 1]
