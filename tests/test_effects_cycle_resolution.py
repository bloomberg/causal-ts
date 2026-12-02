# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Cycle handling in the DoWhy graph bridge (no DoWhy required).

``cycle_resolution="drop"`` and ``"first"`` only resolve opposing lag-0
pairs. A longer directed lag-0 cycle still raises, and the error has to send
the caller to the edge rather than to a policy already in use.
"""

import networkx as nx
import numpy as np
import pytest

from causalts.effects.graph_bridge import graph_to_networkx

NAMES = ["a", "b", "c"]


def _lag0_graph(names, *edges):
    """Graph array with lag-0 edges given as ``(source, target)`` name pairs."""
    graph = np.zeros((len(names), len(names), 2), dtype=np.int8)
    for src, dst in edges:
        graph[names.index(src), names.index(dst), 0] = 1
    return graph


def _three_cycle():
    return _lag0_graph(NAMES, ("a", "b"), ("b", "c"), ("c", "a"))


def _opposing_pair():
    return _lag0_graph(["a", "b"], ("a", "b"), ("b", "a"))


@pytest.mark.parametrize("policy", ["drop", "first"])
@pytest.mark.parametrize("mode,horizon", [("transition", None), ("unrolled", 1)])
def test_long_cycle_error_points_at_the_edge_not_the_policy(policy, mode, horizon):
    """A three-cycle survives either policy, so the advice has to change."""
    with pytest.raises(ValueError) as excinfo:
        graph_to_networkx(
            _three_cycle(),
            var_names=NAMES,
            mode=mode,
            cycle_resolution=policy,
            horizon=horizon,
        )

    message = str(excinfo.value)
    assert "orient or remove a lag-0 edge" in message
    assert "Set cycle_resolution" not in message


def test_error_policy_still_suggests_the_policies():
    with pytest.raises(ValueError) as excinfo:
        graph_to_networkx(_three_cycle(), var_names=NAMES, cycle_resolution="error")

    assert "Set cycle_resolution='drop' or 'first'" in str(excinfo.value)


@pytest.mark.parametrize("policy", ["drop", "first"])
def test_opposing_pair_still_resolves_to_one_direction(policy):
    dag = graph_to_networkx(
        _opposing_pair(), var_names=["a", "b"], cycle_resolution=policy
    )

    assert nx.is_directed_acyclic_graph(dag)
    assert sorted(dag.edges) == [("a", "b")]


def test_opposing_pair_under_error_still_raises():
    with pytest.raises(ValueError, match="Cycle detected"):
        graph_to_networkx(
            _opposing_pair(), var_names=["a", "b"], cycle_resolution="error"
        )


def test_acyclic_lagged_graph_is_unchanged():
    graph = np.zeros((2, 2, 2), dtype=np.int8)
    graph[0, 1, 1] = 1  # a(t-1) -> b(t)

    dag = graph_to_networkx(graph, var_names=["a", "b"], cycle_resolution="drop")

    assert sorted(dag.edges) == [("a_lag1", "b")]
