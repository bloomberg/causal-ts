# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""``require_edge(..., quantifier="any")`` groups in the CDNOTS skeleton searches.

A group is the set of window lag copies of one pair ``cause(t-lag) ->
effect(t)``, ``lag`` in the required range. The skeleton searches report the
p-value of every test of a copy (:meth:`AnyLagGroups.record`) and ask, before
they remove edges, which removals to skip (:meth:`AnyLagGroups.veto`): a
removal that would delete every remaining copy of a group is vetoed for the
copy with the smallest max p-value. After the skeleton,
:meth:`AnyLagGroups.pin` protects the strongest surviving copy of each group
as a required edge for the remaining steps.
"""

from __future__ import annotations

import warnings
from copy import deepcopy

from .._warnings import external_stacklevel


class AnyLagGroups:
    """Mode-``"any"`` lag groups over the nodes of a CDNOTS window.

    Parameters
    ----------
    groups : dict
        ``{(cause_idx, effect_idx): slots}``: variable indices and the window
        slots of the admissible lags.
    n_per_lag : int
        Nodes per window slice (variables plus C columns).
    var_names : list of str
        Variable names, for reports.
    lags : list of int
        Lag of each window slot.
    required0 : iterable of (int, int)
        Required lag-0 ``(cause_idx, effect_idx)`` edges, so that :meth:`pin`
        never closes a lag-0 cycle with them.
    """

    def __init__(self, groups, n_per_lag, var_names, lags, required0=()):
        self.n_per_lag = int(n_per_lag)
        self.var_names = list(var_names)
        self.lags = list(lags)
        self.pairs = list(groups)
        self.slots = [tuple(groups[p]) for p in self.pairs]
        self.copies = []  # per group: list of node keys (min, max)
        # key -> groups; X -> Y and Y -> X groups share the lag-0 copy
        self.key_group = {}
        for g, ((ci, ei), slots) in enumerate(zip(self.pairs, self.slots)):
            keys = [self._key(ei, ci + s * self.n_per_lag) for s in slots]
            self.copies.append(keys)
            for k in keys:
                self.key_group.setdefault(k, []).append(g)
        self.maxp = {}
        self.vetoed = set()  # groups kept alive by a veto
        self.required0 = {(int(a), int(b)) for a, b in required0}

    @staticmethod
    def _key(a, b):
        a, b = int(a), int(b)
        return (a, b) if a < b else (b, a)

    def __bool__(self):
        return bool(self.pairs)

    def record(self, a, b, p, untested=False):
        """Note the p-value of a test of edge ``a - b``.

        An abstained query (``untested``, answered ``UNTESTED_P``) or a NaN
        p-value is no evidence and is not recorded.
        """
        key = self._key(a, b)
        if untested or p is None or key not in self.key_group:
            return
        p = float(p)
        if p == p and p > self.maxp.get(key, -1.0):
            self.maxp[key] = p

    def _evidence(self, key):
        """Max p-value of a copy; a copy never tested ranks last (inf)."""
        return self.maxp.get(key, float("inf"))

    def _present(self, cg, key):
        nodes = cg.G.nodes
        return cg.G.get_edge(nodes[key[0]], nodes[key[1]]) is not None

    def veto(self, cg, removals):
        """Keys among ``removals`` (node pairs) that must not be removed.

        For each group whose tested present copies would all go, the copy
        with the smallest max p-value stays. Copies not tested yet (the lag-0
        copy in CDNOTS+ phase 1, tested only by the MCI phase) are undecided,
        not survivors; the group counts as vetoed only once none is left.
        """
        removing = {self._key(a, b) for a, b in removals}
        keep = set()
        for g, keys in enumerate(self.copies):
            present = [k for k in keys if self._present(cg, k)]
            tested = [k for k in present if k in self.maxp]
            if tested and all(k in removing for k in tested):
                best = min(tested, key=lambda k: self.maxp[k])
                keep.add(best)
                if len(tested) == len(present):
                    self.vetoed.add(g)
        return keep

    def is_copy(self, a, b):
        """Whether edge ``a - b`` is a lag copy of some group."""
        return self._key(a, b) in self.key_group

    def _restore(self, cg, ci, ei, slot):
        """Add the lag copy back, with its shifts (the skeleton removes
        an edge together with its shifted copies)."""
        from causallearn.graph.Edge import Edge
        from causallearn.graph.Endpoint import Endpoint

        nodes = cg.G.nodes
        for i in range(len(self.lags) - slot):
            a = ci + (slot + i) * self.n_per_lag
            b = ei + i * self.n_per_lag
            if cg.G.get_edge(nodes[a], nodes[b]) is None:
                cg.G.add_edge(Edge(nodes[a], nodes[b], Endpoint.TAIL, Endpoint.TAIL))

    def pin(self, cg, background_knowledge):
        """Protect each group's strongest surviving copy; report violations.

        Returns ``(background_knowledge, violations)``: a copy of the
        knowledge (a new one if None) with the kept copy of every group
        required, and one record per group that survived only through a
        veto or whose kept copy was never tested (warned). A copy with no
        test evidence ranks below every tested one, not as p = 0. Groups are
        pinned strongest first, and a lag-0 copy
        that would close a cycle of required lag-0 edges is skipped; if no
        positive-lag copy survived, the strongest one is restored (and
        reported).
        """
        from causallearn.utils.PCUtils.BackgroundKnowledge import (
            BackgroundKnowledge,
        )

        bk = (
            BackgroundKnowledge()
            if background_knowledge is None
            else deepcopy(background_knowledge)
        )
        arcs0 = set(self.required0)

        def reaches(src, dst):
            seen, stack = {src}, [src]
            while stack:
                u = stack.pop()
                if u == dst:
                    return True
                for a, b in arcs0:
                    if a == u and b not in seen:
                        seen.add(b)
                        stack.append(b)
            return False

        def strength(g):
            ps = [self._evidence(k) for k in self.copies[g]]
            return min(ps) if ps else float("inf")

        violations = []
        for g in sorted(range(len(self.copies)), key=strength):
            keys = self.copies[g]
            ci, ei = self.pairs[g]
            present = [
                (k, s) for k, s in zip(keys, self.slots[g]) if self._present(cg, k)
            ]
            if not present:  # cannot happen: every removal path vetoes
                raise RuntimeError("a quantifier='any' group lost all its lag copies")
            present.sort(key=lambda ks: self._evidence(ks[0]))
            restored = False
            ok = [(k, s) for k, s in present if self.lags[s] > 0 or not reaches(ei, ci)]
            if ok:
                key, slot = ok[0]
            else:  # only a cycle-closing lag-0 copy survived
                pos = sorted(
                    ((k, s) for k, s in zip(keys, self.slots[g]) if self.lags[s] > 0),
                    key=lambda ks: self._evidence(ks[0]),
                )
                key, slot = pos[0]
                self._restore(cg, ci, ei, slot)
                restored = True
            if self.lags[slot] == 0:
                arcs0.add((ci, ei))
            bk.add_required_by_pattern(f"^X{ci + slot * self.n_per_lag}$", f"^X{ei}$")
            untested = key not in self.maxp  # the kept copy has no test evidence
            if g in self.vetoed or restored or untested:
                lag = self.lags[slot]
                rec = {
                    "cause": self.var_names[ci],
                    "effect": self.var_names[ei],
                    "lags": tuple(self.lags[s] for s in self.slots[g]),
                    "kept_lags": [lag],
                    "max_pvalue": {lag: self.maxp.get(key, float("nan"))},
                }
                violations.append(rec)
                why = (
                    "lag 0 would close a cycle of lag-0 edges"
                    if restored
                    else (
                        "has no significant lag"
                        if g in self.vetoed
                        else "the kept lag was never tested"
                    )
                )
                warnings.warn(
                    f"Required edge {rec['cause']} -> {rec['effect']} "
                    f"(quantifier='any', lags={list(rec['lags'])}): {why}; kept at "
                    f"lag {lag} (max p-value {rec['max_pvalue'][lag]:.3g}).",
                    UserWarning,
                    stacklevel=external_stacklevel(),
                )
        from .ancestral import check_lag0_acyclic

        check_lag0_acyclic(arcs0, self.var_names, "CDNOTS")
        return bk, violations
