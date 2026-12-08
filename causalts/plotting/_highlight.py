# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Highlight-and-fade selection shared by ``plot_graph`` and ``compare_graphs``."""

import numpy as np


def resolve_node(spec, names, what="node"):
    """Index of a node given by name or index."""
    names = list(names)
    if isinstance(spec, (bool, np.bool_)):  # bool is an int subclass
        raise ValueError(f"{what} {spec!r} is neither a variable name nor an index")
    if spec in names:
        return names.index(spec)
    if isinstance(spec, (int, np.integer)) and 0 <= int(spec) < len(names):
        return int(spec)
    raise ValueError(f"{what} {spec!r} is neither a variable name nor an index")


class Highlight:
    """Which strokes and nodes are drawn in full; the rest is faded.

    *nodes* is a list of node names or indices; *edges* a list of
    ``(i, j)`` (every lag) or ``(i, j, lag)`` tuples. With *incident*, every
    stroke touching a highlighted node is highlighted too. A node is drawn
    in full if it is highlighted or ends a highlighted stroke. Nothing is
    faded when neither *nodes* nor *edges* is given. *node_indices* adds
    nodes that are already graph indices (not resolved through *names*).
    """

    def __init__(self, nodes, edges, incident, names, node_indices=()):
        self.nodes = {
            resolve_node(n, names, "highlight_nodes entry") for n in nodes or ()
        }
        self.nodes.update(int(n) for n in node_indices)
        self.edges = []
        for e in edges or ():
            if len(e) not in (2, 3):
                raise ValueError(
                    "highlight_edges entries must be (i, j) or (i, j, lag), "
                    f"got {e!r}"
                )
            i = resolve_node(e[0], names, "highlight_edges node")
            j = resolve_node(e[1], names, "highlight_edges node")
            lag = None if len(e) == 2 or e[2] is None else int(e[2])
            self.edges.append((i, j, lag))
        self.incident = bool(incident)
        self.active = bool(self.nodes or self.edges)
        # A self-edge entry (i, i[, lag]) keeps its node in full even when
        # the loops are not drawn (show_self_loops=False).
        self._ends = {a for a, b, _ in self.edges if a == b}

    def stroke(self, i, j, lags, either_way=False):
        """Whether the stroke i -> j carrying *lags* is drawn in full.

        *either_way* also matches ``(j, i)`` / ``(j, i, 0)`` when the stroke
        carries lag 0 (a lag-0 link is drawn once for the pair). Records the stroke's ends as full nodes.
        """
        if not self.active:
            return True
        lags = set(int(t) for t in lags)
        hit = self.incident and (i in self.nodes or j in self.nodes)
        for a, b, lag in self.edges:
            if (a, b) == (i, j):
                match = lag is None or lag in lags
            elif either_way and (a, b) == (j, i):
                # Only a lag-0 link is drawn once for both orders; at a
                # later lag the mirror is a different temporal link.
                match = 0 in lags and lag in (None, 0)
            else:
                match = False
            if match:
                hit = True
                break
        if hit:
            self._ends.update((i, j))
        return hit

    def node(self, n):
        """Whether node *n* is drawn in full (call after every stroke)."""
        return not self.active or n in self.nodes or n in self._ends
