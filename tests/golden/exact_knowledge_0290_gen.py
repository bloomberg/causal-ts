# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Write ``exact_knowledge_0290.pkl``: CDNOTS knowledge pickled by causalts 0.29.0.

Run with causalts 0.29.0 (and causal-learn) importable, for example from a
checkout of the v0.29.0 tag::

    PYTHONPATH=<v0.29.0 checkout> python tests/golden/exact_knowledge_0290_gen.py

In 0.29.0 ``ExactPairKnowledge`` extended causal-learn's ``BackgroundKnowledge``,
so its node rules and tiers hold causal-learn ``GraphNode`` objects. Window of
three variables (A, B, D) and one lag: nodes X0..X5, lag-0 slice X0, X1, X2.
"""

import os
import pickle

from causallearn.graph.GraphNode import GraphNode

from causalts.cdnots.exact_knowledge import ExactPairKnowledge
from causalts.cdnots.phase3_utils import make_background_knowledge

# 0.29.0's class: a subclass of causal-learn's BackgroundKnowledge
assert ExactPairKnowledge.__mro__[1].__module__.startswith(
    "causallearn."
), ExactPairKnowledge.__mro__

bk = make_background_knowledge(
    ["A", "B", "D"], 1, include_C=False, forbidden=[("D", "A", 1, 0)]
)
n = {i: GraphNode(f"X{i}") for i in range(6)}
bk.add_required_by_node(n[0], n[1])  # A(t) -> B(t) required
bk.add_forbidden_by_node(n[1], n[0])  # B(t) -> A(t) forbidden
bk.add_node_to_tier(n[1], 0)  # tiers: D(t) after B(t), so D(t) -> B(t) forbidden
bk.add_node_to_tier(n[2], 1)
out = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "exact_knowledge_0290.pkl"
)
with open(out, "wb") as f:
    pickle.dump(bk, f, protocol=4)
print("wrote", out, type(bk).__mro__)
