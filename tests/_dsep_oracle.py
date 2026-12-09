# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""d-separation oracle CI test over the CDNOTS lag/C embedding (tests only).

The window column ``lag * n_inst + v`` is variable ``v`` at time ``t - lag``,
where ``n_inst = n_vars + n_c`` and the C columns come last in each slice, as
:func:`causalts.cdnots.phase3_utils.cdnots_discovery` lays them out. The oracle
unrolls the time-homogeneous graph ``links[cause, effect, lag]`` over the
window plus ``history`` earlier steps, adds one root C node per time step
pointing at ``c_children``, and answers d-separation in that DAG. The earlier
steps are latent, so the window marginal need not be a DAG (autocorrelated
variables share unobserved past causes); the answers are deterministic either
way, which is what the equivalence tests need.
"""

from __future__ import annotations

import networkx as nx
import numpy as np

# d-separation answers depend only on the graph, so oracles built from the same
# links share one cache (tests build a fresh oracle per run and per mode).
_SHARED_CACHES = {}


class DSepOracle:
    """Callable ``(x, y, S) -> (p, stat)``: p = 1 if d-separated, else 0."""

    def __init__(self, links, num_lags, c_children=(), n_c=None, history=None):
        links = np.asarray(links)
        self.n_vars = links.shape[0]
        self.n_c = (1 if len(c_children) else 0) if n_c is None else n_c
        self.n_inst = self.n_vars + self.n_c
        self.num_lags = num_lags
        horizon = num_lags + (2 * num_lags + 2 if history is None else history)
        g = nx.DiGraph()
        for tau in range(horizon + 1):
            for v in range(self.n_vars):
                g.add_node(("x", v, tau))
            for c in range(self.n_c):
                g.add_node(("c", c, tau))
                for v in c_children:
                    g.add_edge(("c", c, tau), ("x", v, tau))
        for cause, effect, lag in zip(*np.nonzero(links)):
            if lag == 0 and cause == effect:
                continue
            for tau in range(horizon + 1 - lag):
                g.add_edge(("x", cause, tau + lag), ("x", effect, tau))
        assert nx.is_directed_acyclic_graph(g)
        self.graph = g
        self.data = None  # run_cdnots assigns the embedded data here
        self.calls = 0
        key = (links.shape, links.astype(bool).tobytes(), num_lags, horizon)
        key += (tuple(int(c) for c in c_children), self.n_c)
        self._cache = _SHARED_CACHES.setdefault(key, {})

    def node(self, idx):
        lag, v = divmod(int(idx), self.n_inst)
        if v < self.n_vars:
            return ("x", v, lag)
        return ("c", v - self.n_vars, lag)

    def __call__(self, x, y, condition_set=None):
        self.calls += 1
        S = frozenset(int(s) for s in (condition_set or ()))
        key = (min(int(x), int(y)), max(int(x), int(y)), S)
        if key not in self._cache:
            if int(x) in S or int(y) in S:
                sep = True
            else:
                sep = not self._connected(
                    self.node(x), self.node(y), {self.node(s) for s in S}
                )
            self._cache[key] = sep
        return (1.0, 0.0) if self._cache[key] else (0.0, 1.0)

    def _connected(self, a, b, Z):
        """Whether ``a`` and ``b`` are d-connected given ``Z`` (Bayes ball,
        Koller & Friedman 2009, Alg. 3.1)."""
        g = self.graph
        anc_z = set(Z)
        stack = list(Z)
        while stack:
            for p in g.predecessors(stack.pop()):
                if p not in anc_z:
                    anc_z.add(p)
                    stack.append(p)
        # (node, True) = reached from a child (travelling up), False = from a parent
        stack, seen = [(a, True)], set()
        while stack:
            node, up = stack.pop()
            if (node, up) in seen:
                continue
            seen.add((node, up))
            if node not in Z and node == b:
                return True
            if up and node not in Z:
                stack += [(p, True) for p in g.predecessors(node)]
                stack += [(c, False) for c in g.successors(node)]
            elif not up:
                if node not in Z:
                    stack += [(c, False) for c in g.successors(node)]
                if node in anc_z:
                    stack += [(p, True) for p in g.predecessors(node)]
        return False


def random_links(n_vars, num_lags, rng, p_lag=0.15, p_contemp=0.25, p_auto=0.7):
    """Random time-homogeneous graph ``links[cause, effect, lag]``: acyclic
    lag-0 part (random order), random cross links, frequent lag-1 self links."""
    links = np.zeros((n_vars, n_vars, num_lags + 1), dtype=int)
    order = rng.permutation(n_vars)
    for a in range(n_vars):
        for b in range(a + 1, n_vars):
            if rng.random() < p_contemp:
                links[order[a], order[b], 0] = 1
    for lag in range(1, num_lags + 1):
        for i in range(n_vars):
            for j in range(n_vars):
                if i == j:
                    links[i, i, lag] = int(lag == 1 and rng.random() < p_auto)
                elif rng.random() < p_lag:
                    links[i, j, lag] = 1
    return links
