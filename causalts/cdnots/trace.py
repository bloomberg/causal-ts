# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Light-weight record of which CDNOTS stage last changed each edge.

:meth:`CdnotsResult.explain_edge` reads it. Every stage of the pipeline works
on a copy of the causal-learn graph, so the record travels as attributes of
the graph object (copied along with it):

``edge_trace``
    An :class:`EdgeTrace`, read like ``{(a, b): stage}``, for every window
    pair anchored at lag 0 (``b`` a lag-0 node; ``a`` a lagged node or a
    lag-0 node with ``a < b``): the last stage that changed its adjacency or
    endpoints.
``meek_rules``
    ``{(x, y): (rule, witness)}`` for lag-0 edges a Meek rule oriented
    ``x -> y``.
``c_node_orient`` / ``c_node_info``
    The C-node (nonstationarity) step: ``{(x, y): {...}}`` per lag-0 edge it
    oriented into a sink, and how the step ended.
``majority_votes``
    ``{(x, y, z): (n_with_y, n_separating)}`` of the majority collider rule.

Recording costs one comparison of the endpoint matrix per stage; the stage
record is one byte per window pair (:class:`EdgeTrace`) and the other records
hold only the edges a rule oriented. It runs no CI test.
"""

from __future__ import annotations

import numpy as np

#: Stage names, coded 1.. in :class:`EdgeTrace` (0: no stage changed the pair).
STAGES = (
    "structural",
    "skeleton",
    "mci",
    "lag_verify",
    "constraints",
    "collider",
    "lag_refine",
    "meek",
    "c_node",
    "ancestral",
    "lag0_orient",
)
_CODE = {s: k + 1 for k, s in enumerate(STAGES)}


class EdgeTrace:
    """The last stage that changed each window pair, as an int8 code matrix.

    ``codes[a, b]`` for ``b`` a lag-0 node, shape ``(n_window, n_inst)``:
    one byte per pair, so copying and pickling it stay cheap at high ``d``.
    Read and written by key ``(a, b)`` like a dict.
    """

    __slots__ = ("codes",)

    def __init__(self, codes):
        self.codes = codes

    def get(self, key, default=None):
        a, b = key
        c = int(self.codes[a, b]) if a < self.codes.shape[0] else 0
        return STAGES[c - 1] if c else default

    def __setitem__(self, key, stage):
        self.codes[key] = _CODE[stage]

    def pop(self, key, default=None):
        out = self.get(key, default)
        self.codes[key] = 0
        return out

    def copy(self):
        return EdgeTrace(self.codes.copy())

    def __getstate__(self):
        return self.codes

    def __setstate__(self, codes):
        self.codes = codes


def _n_inst(cg, num_lags):
    return cg.G.graph.shape[0] // (num_lags + 1)


def snapshot(cg):
    """``(endpoint matrix, edge_trace)`` of ``cg`` now, for a stage that
    modifies its graph in place."""
    old = getattr(cg, "edge_trace", None)
    return cg.G.graph.copy(), None if old is None else old.copy()


def trace_stage(before, after, stage, num_lags):
    """Record on ``after`` the window pairs ``stage`` changed from ``before``.

    ``before`` is the input graph or its :func:`snapshot`. ``after.edge_trace``
    becomes a new :class:`EdgeTrace` (``before``'s, updated), so a graph shared
    by later stages (a reusable CDNOTS+ prefix) is never modified through it.
    Returns ``after``.
    """
    if isinstance(before, tuple):
        g0, old = before
    else:
        g0, old = before.G.graph, getattr(before, "edge_trace", None)
    g1 = after.G.graph
    n = _n_inst(after, num_lags)
    if old is None or old.codes.shape != (g1.shape[0], n):
        codes = np.zeros((g1.shape[0], n), dtype=np.int8)
    else:
        codes = old.codes.copy()
    if g0.shape == g1.shape:
        changed = (g0[:, :n] != g1[:, :n]) | (g0[:n, :].T != g1[:n, :].T)
        # Keys: a lagged node, or a lag-0 node a < b (one cell per pair).
        rows = np.arange(g1.shape[0])[:, None]
        cols = np.arange(n)[None, :]
        changed &= (rows >= n) | (rows < cols)
        codes[changed] = _CODE[stage]
    after.edge_trace = EdgeTrace(codes)
    return after


def own_record(cg, attr):
    """``cg.<attr>`` as a dict of its own (a copy of what it held), for a step
    to add entries to without touching the graph it was copied from."""
    rec = dict(getattr(cg, attr, None) or {})
    setattr(cg, attr, rec)
    return rec
