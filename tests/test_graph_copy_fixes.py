# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The causal-learn 0.1.4.9 fixes carried by the copied graph classes
(causalts._graph), checked without causal-learn installed."""

from causalts._graph.BackgroundKnowledge import BackgroundKnowledge
from causalts._graph.Edge import Edge
from causalts._graph.Endpoint import Endpoint
from causalts._graph.GeneralGraph import GeneralGraph
from causalts._graph.GraphNode import GraphNode


def test_moving_a_node_to_another_tier_keeps_its_new_tier():
    x, y = GraphNode("x"), GraphNode("y")
    bk = BackgroundKnowledge()
    bk.add_node_to_tier(x, 0)
    bk.add_node_to_tier(y, 0)
    bk.add_node_to_tier(x, 1)
    assert x not in bk.tier_map[0]
    bk.remove_node_from_tier(x, 0)  # a stale membership: x is in tier 1 now
    assert bk.is_in_which_tier(x) == 1
    assert bk.is_forbidden(x, y)  # later tier -> earlier tier
    bk.remove_node_from_tier(x, 1)
    assert bk.is_in_which_tier(x) == -1
    assert not bk.is_forbidden(x, y)


def test_reapplying_an_arrowhead_keeps_the_edge_directed():
    a, b = GraphNode("a"), GraphNode("b")
    g = GeneralGraph([a, b])
    e = Edge(a, b, Endpoint.TAIL, Endpoint.ARROW)
    g.add_edge(e)
    e.set_endpoint2(Endpoint.ARROW)
    assert (e.numerical_endpoint_1, e.numerical_endpoint_2) == (-1, 1)
    g.remove_edge(e)
    assert g.get_edge(a, b) is None


class _ForeignNode:
    """Stands in for causal-learn's GraphNode (same module and class name),
    so these run without causal-learn; equal only to its own class."""

    def __init__(self, name):
        self.name = name

    def get_name(self):
        return self.name

    def __eq__(self, other):
        return isinstance(other, _ForeignNode) and self.name == other.name

    def __hash__(self):
        return hash(self.name)


_ForeignNode.__name__ = "GraphNode"
_ForeignNode.__module__ = "causallearn.graph.GraphNode"


def _chain():
    a, b = GraphNode("a"), GraphNode("b")
    g = GeneralGraph([a, b])
    g.add_edge(Edge(a, b, Endpoint.TAIL, Endpoint.ARROW))
    return g, a, b


def test_methods_with_node_parameters_resolve_foreign_nodes():
    """A guard, not an exhaustive check: flags a GeneralGraph method whose
    parameters are named like nodes or edges but that is not in
    _NODE_METHODS (a few internal helpers are exempt)."""
    import inspect

    node_params = {"node", "node1", "node2", "node3", "nodes", "z", "edge"}
    node_params |= {"edges", "triples"}
    # Internal helpers, and set_nodes, which replaces the node list.
    exempt = {"__init__", "collect_ancestors", "reconstitute_dpath", "set_nodes"}
    missing = [
        name
        for name, fn in inspect.getmembers(GeneralGraph, inspect.isfunction)
        if name not in exempt
        # Graph's own methods are unimplemented stubs in the trimmed copy.
        and not fn.__qualname__.startswith("Graph.")
        and node_params & set(inspect.signature(fn).parameters)
        and not getattr(fn, "_resolves_nodes", False)
    ]
    assert missing == []


def test_proper_ancestry_does_not_depend_on_argument_order():
    g, a, b = _chain()
    fa, fb = _ForeignNode("a"), _ForeignNode("b")
    for x, y in [(fa, a), (a, fa), (fa, fa)]:
        assert not g.is_proper_ancestor_of(x, y)
        assert not g.is_proper_descendant_of(x, y)
    assert g.is_proper_ancestor_of(fa, b) and g.is_proper_descendant_of(fb, a)
    assert g.get_ancestors([fb]) == g.get_ancestors([b])
    assert g.get_edge(fa, fb).get_node1() is a
    assert g.is_def_collider(fa, fb, fa) == g.is_def_collider(a, b, a)


def test_a_node_name_is_added_once_whatever_the_class():
    g, a, _ = _chain()
    assert not g.add_node(_ForeignNode("a")) and g.get_num_nodes() == 2
    h = GeneralGraph([_ForeignNode("a")])
    assert not h.add_node(GraphNode("a")) and h.get_num_nodes() == 1
    assert h.add_node(GraphNode("c")) and h.get_num_nodes() == 2


def test_traverse_directed_matches_a_foreign_node_by_name():
    from causalts._graph.Edges import Edges

    g, a, b = _chain()
    assert Edges().traverse_directed(_ForeignNode("a"), g.get_edge(a, b)) is b


class _ForeignEndpoint:
    def __init__(self, name):
        self.name = name


class _ForeignEdge:
    """Stands in for causal-learn's Edge: its own class, nodes and endpoints."""

    def __init__(self, node1, node2, end1, end2):
        self.node1, self.node2, self.end1, self.end2 = node1, node2, end1, end2

    def get_node1(self):
        return self.node1

    def get_node2(self):
        return self.node2

    def get_endpoint1(self):
        return self.end1

    def get_endpoint2(self):
        return self.end2


_ForeignEdge.__name__ = "Edge"
_ForeignEdge.__module__ = "causallearn.graph.Edge"


def _foreign_edge(n1="a", n2="b"):
    tail, arrow = _ForeignEndpoint("TAIL"), _ForeignEndpoint("ARROW")
    return _ForeignEdge(_ForeignNode(n1), _ForeignNode(n2), tail, arrow)


def test_foreign_edges_are_rebuilt_on_the_graphs_nodes():
    a, b = GraphNode("a"), GraphNode("b")
    g = GeneralGraph([a, b])
    g.add_edge(_foreign_edge())
    assert g.get_endpoint(a, b) == Endpoint.ARROW
    edge = g.get_edge(a, b)
    assert edge.get_node1() is a and edge.get_node2() is b
    assert g.contains_edge(_foreign_edge())
    g.remove_edge(_foreign_edge())
    assert g.get_edge(a, b) is None
    g.add_edge(_foreign_edge())
    g.remove_edges([_foreign_edge()])
    assert g.get_edge(a, b) is None


def test_sets_and_generators_of_foreign_nodes_and_edges_are_resolved():
    nodes = [GraphNode(n) for n in "abcd"]
    g = GeneralGraph(list(nodes))
    g.add_edge(_foreign_edge())
    g.add_edge(_foreign_edge("c", "d"))
    g.remove_edges(e for e in [_foreign_edge(), _foreign_edge("c", "d")])
    assert g.get_num_edges() == 0
    g.remove_nodes({_ForeignNode("a")})
    g.remove_nodes(_ForeignNode(n) for n in "cd")
    assert g.get_node_names() == ["b"]


def _path_graph(n=4):
    nodes = [GraphNode(f"X{i}") for i in range(n)]
    g = GeneralGraph(list(nodes))
    for u, v in zip(nodes, nodes[1:]):
        g.add_edge(Edge(u, v, Endpoint.TAIL, Endpoint.ARROW))
    return g


def test_generators_that_read_the_graph_are_consumed_lazily():
    """remove_edges / remove_nodes take each item as it is produced, so a
    generator that looks at the graph sees the previous removal (it would
    never end if it were listed up front). Capped so a regression fails
    instead of hanging."""
    g, seen = _path_graph(), []

    def edges():
        for _ in range(10):
            if not g.get_graph_edges():
                return
            seen.append(g.get_num_edges())
            yield g.get_graph_edges()[0]

    g.remove_edges(edges())
    assert seen == [3, 2, 1] and g.get_num_edges() == 0

    g, seen = _path_graph(), []

    def nodes():
        for _ in range(10):
            if g.get_num_nodes() <= 1:
                return
            seen.append(g.get_num_nodes())
            yield _ForeignNode(g.get_nodes()[0].get_name())

    g.remove_nodes(nodes())
    assert seen == [4, 3, 2] and g.get_node_names() == ["X3"]


def test_filter_generator_over_get_nodes_removes_every_match():
    """remove_node builds a new node list, so a filter generator over
    get_nodes() keeps walking the original list and skips nothing; the list
    passed to the constructor is not edited either."""
    names = [GraphNode(f"X{i}") for i in range(4)]
    g = GeneralGraph(names)
    g.remove_nodes(n for n in g.get_nodes() if n.get_name() != "X2")
    assert g.get_node_names() == ["X2"]
    assert [n.get_name() for n in names] == ["X0", "X1", "X2", "X3"]
    g.add_node(GraphNode("X9"))
    assert len(names) == 4
    g = GeneralGraph(list(names))
    g.remove_nodes(g.get_nodes())
    assert g.get_num_nodes() == 0


def test_multi_pass_methods_get_generators_as_lists():
    """Methods that read an argument more than once see a generator's items
    every time; only remove_edges / remove_nodes consume one lazily."""
    a, m1, m2, b = (GraphNode(n) for n in ["a", "m1", "m2", "b"])
    g = GeneralGraph([a, m1, m2, b])
    for u, v in [(a, m1), (m1, b), (a, m2), (m2, b)]:
        g.add_edge(Edge(u, v, Endpoint.TAIL, Endpoint.ARROW))
    # Separated only given both mediators.
    assert not g.is_dseparated_from(a, b, [m1])
    assert g.is_dseparated_from(a, b, [m1, m2])
    assert g.is_dseparated_from(a, b, (n for n in [m1, m2]))
    assert not g.is_dconnected_to(a, b, (n for n in [m1, _ForeignNode("m2")]))
    sub = g.subgraph(n for n in [a, _ForeignNode("m1")])
    assert sub.get_node_names() == ["a", "m1"] and sub.get_num_edges() == 1
    g.set_ambiguous_triples(t for t in [(a, m1, b)])
    assert g.get_ambiguous_triples() == [(a, m1, b)]


def test_subgraph_keeps_edges_whatever_the_node_order():
    """subgraph() aligns the adjacency matrix with the order the nodes are
    given in, so a list, a reversed iterator or a set keeps a -> b."""
    a, b, c = (GraphNode(n) for n in "abc")
    g = GeneralGraph([a, b, c])
    g.add_edge(Edge(a, b, Endpoint.TAIL, Endpoint.ARROW))
    g.add_edge(Edge(c, b, Endpoint.TAIL, Endpoint.ARROW))
    for arg in ([b, a], iter([b, a]), {a, b}, [c, b, a]):
        sub = g.subgraph(arg)
        assert sub.is_parent_of(a, b) and not sub.is_parent_of(b, a), arg
        assert sub.get_num_edges() == len(sub.get_nodes()) - 1
    sub = g.subgraph([c, b, a])
    assert sub.is_parent_of(c, b) and sub.is_parent_of(a, b)
