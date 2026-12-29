# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The copied graph classes (causalts._graph) survive pickling, without
causal-learn: CDNOTS results hold them."""

import copy
import pickle

import numpy as np
import pandas as pd

from causalts._graph.BackgroundKnowledge import BackgroundKnowledge
from causalts._graph.Endpoint import Endpoint
from causalts._graph.GraphNode import GraphNode
from causalts._graph.NodeType import NodeType


def _round_trip(obj):
    return pickle.loads(pickle.dumps(obj))


def test_enums_round_trip_to_the_same_member():
    for member in [*Endpoint, *NodeType]:
        assert _round_trip(member) is member
        assert copy.deepcopy(member) is member


def test_cdnots_result_graph_and_knowledge_round_trip():
    from causalts import run_cdnots
    from causalts.ci_tests import ParCorr

    rng = np.random.default_rng(0)
    x = rng.standard_normal((300, 3))
    x[1:, 1] += 0.7 * x[:-1, 0]
    df = pd.DataFrame(x, columns=["A", "B", "D"])
    bk = BackgroundKnowledge()
    bk.add_forbidden_by_node(GraphNode("X2"), GraphNode("X0"))
    res = run_cdnots(df, ParCorr(x, device="cpu"), num_lags=1, background_knowledge=bk)
    back = _round_trip(res)
    np.testing.assert_array_equal(back.cg_tig, res.cg_tig)
    G, G2 = res.graph.G, back.graph.G
    np.testing.assert_array_equal(G2.graph, G.graph)
    assert [str(e) for e in G2.get_graph_edges()] == [
        str(e) for e in G.get_graph_edges()
    ]
    assert all(
        e.get_endpoint1() in tuple(Endpoint) for e in G2.get_graph_edges()
    )  # the same enum class after loading
    bk2 = _round_trip(bk)
    assert bk2.is_forbidden(GraphNode("X2"), GraphNode("X0"))
    assert not bk2.is_forbidden(GraphNode("X0"), GraphNode("X2"))
