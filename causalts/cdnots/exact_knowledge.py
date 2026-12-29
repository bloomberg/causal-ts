# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""``BackgroundKnowledge`` (copied from causal-learn) with set lookups for exact
node names."""

import re

from causalts._graph.BackgroundKnowledge import BackgroundKnowledge
from causalts._graph.Node import Node

# "^X12$": a pattern that matches one node name and nothing else (no regex
# metacharacters between the anchors).
_EXACT = re.compile(r"\^(\w+)\$")


def _exact_name(pattern):
    m = _EXACT.fullmatch(pattern) if isinstance(pattern, str) else None
    return m.group(1) if m else None


class _Specs(set):
    """A rule set that counts its mutations, so a lookup index built from it
    knows when to rebuild (whoever mutates it: causal-learn's ``add_*`` /
    ``remove_*``, or a caller merging rules in place)."""

    version = 0

    def _bump(self):
        self.version += 1


def _mutator(name):
    base = getattr(set, name)

    def method(self, *args):
        out = base(self, *args)
        self._bump()
        return self if name.startswith("__i") else out

    method.__name__ = name
    return method


for _name in (
    "add",
    "discard",
    "remove",
    "pop",
    "clear",
    "update",
    "difference_update",
    "intersection_update",
    "symmetric_difference_update",
    "__ior__",
    "__iand__",
    "__isub__",
    "__ixor__",
):
    setattr(_Specs, _name, _mutator(_name))


class ExactPairKnowledge(BackgroundKnowledge):
    """``BackgroundKnowledge`` that answers exact-name rules by set lookup.

    causal-learn's :meth:`is_forbidden` / :meth:`is_required` scan every rule
    and run two regexes per pattern rule on each lookup. CDNOTS knowledge
    (``allowed_lags`` above all) compiles to thousands of ``"^X{i}$"`` rules,
    so each lookup was a scan of thousands of regexes.

    The rules are stored exactly as causal-learn stores them
    (``forbidden_pattern_rules_specs`` / ``required_pattern_rules_specs``
    hold every pattern pair, for code that reads, merges or serialises them),
    and an index built from them answers lookups: a rule whose two patterns
    are both ``"^name$"`` is a set entry ``(name, name)``, and only the other
    rules (real regexes, node rules, tiers) are scanned, with causal-learn's
    semantics. The index follows every change to the rule sets.

    ``forbidden`` / ``required`` seed the rules with ``(from_name, to_name)``
    pairs.
    """

    def __init__(self, forbidden=(), required=()):
        super().__init__()
        self.forbidden_pattern_rules_specs = _Specs()
        self.required_pattern_rules_specs = _Specs()
        self._index = {}
        for a, b in forbidden:
            self.add_forbidden_by_pattern(f"^{re.escape(a)}$", f"^{re.escape(b)}$")
        for a, b in required:
            self.add_required_by_pattern(f"^{re.escape(a)}$", f"^{re.escape(b)}$")

    def _split(self, kind):
        """``(exact name pairs, other pattern rules)`` of ``kind``'s rules."""
        attr = f"{kind}_pattern_rules_specs"
        specs = getattr(self, attr)
        if not isinstance(specs, _Specs):  # the attribute was replaced
            specs = _Specs(specs)
            setattr(self, attr, specs)
        cached = self._index.get(kind)
        if cached is None or cached[0] is not specs or cached[1] != specs.version:
            exact, other = set(), []
            for p1, p2 in specs:
                a, b = _exact_name(p1), _exact_name(p2)
                if a is None or b is None:
                    other.append((p1, p2))
                else:
                    exact.add((a, b))
            cached = (specs, specs.version, exact, other)
            self._index[kind] = cached
        return cached[2], cached[3]

    @property
    def exact_forbidden(self):
        """The exact-name forbidden rules as ``(from_name, to_name)`` pairs."""
        return frozenset(self._split("forbidden")[0])

    @property
    def exact_required(self):
        """The exact-name required rules as ``(from_name, to_name)`` pairs."""
        return frozenset(self._split("required")[0])

    def _matches(self, rules, node1, node2):
        match = self._is_node_match_regular_expression
        return any(match(p1, node1) and match(p2, node2) for p1, p2 in rules)

    def is_forbidden(self, node1, node2):
        if not (isinstance(node1, Node) and isinstance(node2, Node)):
            return super().is_forbidden(node1, node2)  # raises TypeError
        exact, other = self._split("forbidden")
        if (node1.get_name(), node2.get_name()) in exact:
            return True
        # causal-learn's remaining checks, over the non-exact rules only
        for from_node, to_node in self.forbidden_rules_specs:
            if from_node == node1 and to_node == node2:
                return True
        if self._matches(other, node1, node2):
            return True
        tiers = self.tier_value_map
        if node1 in tiers and node2 in tiers:
            t1, t2 = tiers[node1], tiers[node2]
            if t1 > t2 or (t1 == t2 and t1 in self.forbidden_within_tiers):
                return True
        return False

    def is_required(self, node1, node2):
        if not (isinstance(node1, Node) and isinstance(node2, Node)):
            return super().is_required(node1, node2)  # raises TypeError
        exact, other = self._split("required")
        if (node1.get_name(), node2.get_name()) in exact:
            return True
        for from_node, to_node in self.required_rules_specs:
            if from_node == node1 and to_node == node2:
                return True
        return self._matches(other, node1, node2)
