# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Knowledge pickled by causalts 0.29.0 keeps its node rules and tiers.

0.29.0's ``ExactPairKnowledge`` extended causal-learn's ``BackgroundKnowledge``,
so a pickle holds causal-learn ``GraphNode`` objects in its node rule sets and
tier maps. Now it extends the copied class and is looked up with the copied
``GraphNode``, which a stored causal-learn node never equals, so unpickling must
convert them, or required, forbidden and tier rules would be dropped silently.
The fixture comes from ``tests/golden/exact_knowledge_0290_gen.py`` run on 0.29.0.
"""

import os
import pickle

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("causallearn")  # the 0.29.0 pickle names causal-learn classes

from causalts._graph.BackgroundKnowledge import BackgroundKnowledge  # noqa: E402
from causalts._graph.GraphNode import GraphNode  # noqa: E402
from causalts.cdnots.exact_knowledge import ExactPairKnowledge  # noqa: E402

FIXTURE = os.path.join(os.path.dirname(__file__), "golden", "exact_knowledge_0290.pkl")


def _load():
    with open(FIXTURE, "rb") as f:
        return pickle.load(f)


def test_0290_pickle_keeps_node_rules_and_tiers():
    bk = _load()
    assert isinstance(bk, ExactPairKnowledge) and isinstance(bk, BackgroundKnowledge)
    n = {i: GraphNode(f"X{i}") for i in range(6)}
    assert bk.is_required(n[0], n[1])  # node rule
    assert bk.is_forbidden(n[1], n[0])  # node rule
    assert bk.is_forbidden(n[2], n[1])  # tiers: D(t) after B(t)
    assert not bk.is_forbidden(n[1], n[2])
    assert bk.is_forbidden(n[5], n[0])  # pattern rule (D(t-1) -> A(t))
    nodes = [
        x for pair in bk.required_rules_specs | bk.forbidden_rules_specs for x in pair
    ]
    nodes += list(bk.tier_value_map) + [x for s in bk.tier_map.values() for x in s]
    assert nodes and all(type(x) is GraphNode for x in nodes)
    # still usable after the conversion
    bk.add_required_by_node(n[3], n[4])
    assert bk.is_required(n[3], n[4])
    assert pickle.loads(pickle.dumps(bk)).is_required(n[0], n[1])


def test_0290_pickle_constrains_cdnots():
    from causalts.cdnots.phase3_utils import run_cdnots
    from causalts.ci_tests import ParCorr

    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.standard_normal((300, 3)), columns=["A", "B", "D"])
    res = run_cdnots(
        df,
        ParCorr(np.zeros((2, 2)), device="cpu"),
        num_lags=1,
        include_C=False,
        background_knowledge=_load(),
    )
    # independent data: only the required A(t) -> B(t) edge can be there
    assert res.cg_tig[0, 1, 0] == 1 and res.cg_tig[1, 0, 0] == 0


def test_as_background_knowledge_converts_causallearn_nodes_in_our_object():
    from causallearn.graph.GraphNode import GraphNode as CLGraphNode

    from causalts._graph.compat import as_background_knowledge

    bk = ExactPairKnowledge()
    bk.required_rules_specs.add((CLGraphNode("X0"), CLGraphNode("X1")))  # direct
    assert not bk.is_required(GraphNode("X0"), GraphNode("X1"))
    assert as_background_knowledge(bk) is bk
    assert bk.is_required(GraphNode("X0"), GraphNode("X1"))
