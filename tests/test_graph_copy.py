# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The causal-learn code copied into ``causalts._graph`` against causal-learn.

CDNOTS and the fisherz / chisq / gsquared tests run on the copies, so these
check that the copies give causal-learn's answers and that causal-learn objects
users already hold (a ``BackgroundKnowledge``) still work. The paths that must
run without causal-learn are in ``test_optional_dependencies.py``.
"""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("causallearn")

from causallearn.graph.GraphNode import GraphNode as CLGraphNode  # noqa: E402
from causallearn.utils.PCUtils.BackgroundKnowledge import (  # noqa: E402
    BackgroundKnowledge as CLBackgroundKnowledge,
)

from causalts._graph.BackgroundKnowledge import BackgroundKnowledge  # noqa: E402
from causalts._graph.compat import as_background_knowledge  # noqa: E402
from causalts._graph.GraphNode import GraphNode  # noqa: E402


@pytest.fixture(scope="module")
def df():
    rng = np.random.default_rng(3)
    T = 400
    X = rng.standard_normal((T, 3))
    for t in range(1, T):
        X[t, 1] += 0.8 * X[t - 1, 0]
        X[t, 2] += 0.6 * X[t, 1] + 0.5 * X[t - 1, 2]
    return pd.DataFrame(X, columns=["A", "B", "D"])


def _cl_knowledge():
    """A causal-learn BackgroundKnowledge using every kind of rule."""
    n = {i: CLGraphNode(f"X{i}") for i in range(9)}
    bk = CLBackgroundKnowledge()
    bk.add_forbidden_by_node(n[2], n[0])
    bk.add_required_by_node(n[3], n[1])
    bk.add_forbidden_by_pattern("X5", "X1")
    bk.add_required_by_pattern("X6", "X2")
    bk.add_node_to_tier(n[7], 0)
    bk.add_node_to_tier(n[8], 1)
    bk.add_node_to_tier(n[4], 1)
    bk.forbid_within_tier(1)
    return bk


def test_causallearn_knowledge_is_copied_rule_for_rule():
    cl = _cl_knowledge()
    ours = as_background_knowledge(cl)
    assert isinstance(ours, BackgroundKnowledge)
    for i in range(9):
        for j in range(9):
            if i == j:
                continue
            a, b = f"X{i}", f"X{j}"
            for query in ("is_forbidden", "is_required"):
                want = getattr(cl, query)(CLGraphNode(a), CLGraphNode(b))
                got = getattr(ours, query)(GraphNode(a), GraphNode(b))
                assert got == want, (query, a, b)


def test_own_knowledge_and_none_pass_through():
    bk = BackgroundKnowledge()
    assert as_background_knowledge(bk) is bk
    assert as_background_knowledge(None) is None


@pytest.mark.parametrize("algo", ["run_cdnots", "run_cdnots_plus"])
def test_cdnots_accepts_causallearn_knowledge(df, algo):
    """The same rules as a causal-learn object and as ours give one graph."""
    import causalts
    from causalts.ci_tests import ParCorr

    def knowledge(bk_cls, node_cls):
        bk = bk_cls()
        bk.add_forbidden_by_node(node_cls("X2"), node_cls("X1"))  # D(t) -> B(t)
        bk.add_required_by_node(node_cls("X0"), node_cls("X1"))  # A(t) -> B(t)
        return bk

    run = getattr(causalts, algo)
    kw = dict(num_lags=1, include_C=False)
    ci = ParCorr(df.values, device="cpu")
    ours = run(
        df, ci, background_knowledge=knowledge(BackgroundKnowledge, GraphNode), **kw
    )
    theirs = run(
        df, ci, background_knowledge=knowledge(CLBackgroundKnowledge, CLGraphNode), **kw
    )
    np.testing.assert_array_equal(ours.cg_tig, theirs.cg_tig)
    assert ours.cg_tig[0, 1, 0] and not ours.cg_tig[2, 1, 0]  # the rules held


def test_cdnots_asks_a_causallearn_knowledge_subclass(df):
    """A subclass of causal-learn's BackgroundKnowledge is queried itself, so
    an overridden rule still decides."""
    from causalts import run_cdnots
    from causalts.ci_tests import ParCorr

    class NoInstantaneousBD(CLBackgroundKnowledge):
        """Forbids B(t) - D(t) both ways (nodes X1, X2) by override only."""

        def is_forbidden(self, node1, node2):
            pair = {node1.get_name(), node2.get_name()}
            return pair == {"X1", "X2"} or super().is_forbidden(node1, node2)

    kw = dict(num_lags=1, include_C=False)
    ci = ParCorr(df.values, device="cpu")
    plain = run_cdnots(df, ci, **kw)
    res = run_cdnots(df, ci, background_knowledge=NoInstantaneousBD(), **kw)
    assert plain.cg_tig[1, 2, 0] or plain.cg_tig[2, 1, 0]  # B - D without it
    assert not (res.cg_tig[1, 2, 0] or res.cg_tig[2, 1, 0])  # gone with it


def test_cdnots_graph_works_in_causallearn_algorithms():
    """causal-learn's own algorithms compare endpoints against its Endpoint; the
    copy's members compare equal, so a CDNOTS graph keeps its edges there."""
    from causallearn.utils.DAG2CPDAG import dag2cpdag
    from causallearn.utils.PDAG2DAG import pdag2dag

    from causalts import run_cdnots
    from causalts.cdnots.phase3_utils import make_background_knowledge
    from causalts.ci_tests import ParCorr

    rng = np.random.default_rng(0)
    x = rng.standard_normal((300, 2))
    x[:, 1] += 0.8 * x[:, 0]
    frame = pd.DataFrame(x, columns=["A", "B"])
    bk = make_background_knowledge(
        ["A", "B"], 0, include_C=False, required=[("A", "B", 0, 0)]
    )
    G = run_cdnots(
        frame,
        ParCorr(x, device="cpu"),
        num_lags=0,
        include_C=False,
        background_knowledge=bk,
    ).graph.G
    assert G.graph.tolist() == [[0, -1], [1, 0]]
    dag = pdag2dag(G)
    assert dag.graph.tolist() == [[0, -1], [1, 0]]  # A -> B kept
    assert dag2cpdag(dag).graph.tolist() == [[0, -1], [-1, 0]]


def test_endpoints_equal_causallearn_members():
    from causallearn.graph.Endpoint import Endpoint as CLEndpoint
    from causallearn.graph.NodeType import NodeType as CLNodeType

    from causalts._graph.Endpoint import Endpoint
    from causalts._graph.NodeType import NodeType

    for e in Endpoint:
        assert e == CLEndpoint[e.name] and not (e != CLEndpoint[e.name])
        assert all(e != CLEndpoint[o.name] for o in Endpoint if o is not e)
    for t in NodeType:
        assert t == CLNodeType[t.name] and not (t != CLNodeType[t.name])
        assert all(t != CLNodeType[o.name] for o in NodeType if o is not t)


def _discrete(kind, rng):
    if kind == "three categories":
        return np.floor(np.clip(rng.standard_normal((300, 5)), -1.5, 1.49) + 1.5)
    if kind == "sparse strata":
        return rng.integers(0, 6, (40, 5)).astype(float)
    if kind == "NaN as a category":
        d = rng.integers(0, 3, (150, 5)).astype(float)
        d[rng.random(d.shape) < 0.1] = np.nan
        return d
    d = rng.integers(0, 4, (400, 5))  # dependent, with a constant column
    d[:, 1] = (d[:, 0] + rng.integers(0, 2, 400)) % 4
    d[:, 3] = 1
    return d.astype(float)


_QUERIES = [(0, 1, []), (1, 0, [2]), (0, 3, [2, 1]), (3, 2, [4, 0, 1]), (2, 4, [3])]


@pytest.mark.parametrize("name", ["chisq", "gsquared"])
@pytest.mark.parametrize(
    "kind", ["three categories", "sparse strata", "NaN as a category", "dependent"]
)
def test_discrete_ci_tests_match_causallearn_exactly(name, kind):
    """Same table layout and arithmetic as causal-learn: identical p-values."""
    from causallearn.utils.cit import CIT

    from causalts.ci_tests import create_ci_test

    x = _discrete(kind, np.random.default_rng(7))
    ref = CIT(x, {"chisq": "chisq", "gsquared": "gsq"}[name])
    ours = create_ci_test(name, x)
    for X, Y, S in _QUERIES:
        assert ours(X, Y, S)[0] == float(ref(X, Y, S)), (X, Y, S)


def test_fisherz_matches_causallearn_exactly():
    from causallearn.utils.cit import CIT

    from causalts.ci_tests import create_ci_test

    rng = np.random.default_rng(7)
    x = rng.standard_normal((300, 5))
    x[:, 1] += 0.3 * x[:, 0] + 0.2 * x[:, 2]
    ref = CIT(x, "fisherz")
    ours = create_ci_test("fisherz", x)
    for X, Y, S in _QUERIES:
        assert ours(X, Y, S)[0] == float(ref(X, Y, S)), (X, Y, S)


def test_drawing_conversion_keeps_every_edge(df):
    """draw_pydot_graph hands causal-learn its own classes (its renderer
    compares against its own enums); the conversion keeps nodes and marks."""
    from causalts import run_cdnots
    from causalts._graph.compat import to_causallearn_graph as _to_causallearn
    from causalts.ci_tests import ParCorr

    G = run_cdnots(df, ParCorr(df.values, device="cpu"), num_lags=1).graph.G
    cl = _to_causallearn(G)
    assert [n.get_name() for n in cl.get_nodes()] == [
        n.get_name() for n in G.get_nodes()
    ]
    np.testing.assert_array_equal(cl.graph, G.graph)


def test_endpoint_equality_is_one_sided_and_documented():
    """Ours == causal-learn's (so causal-learn code that writes
    `edge.get_endpoint1() == Endpoint.ARROW` works on our graphs); the reverse
    order, identity and hashing do not interoperate. to_causallearn() is the
    path for those."""
    from causallearn.graph.Endpoint import Endpoint as CLEndpoint

    from causalts._graph.Endpoint import Endpoint

    ours, theirs = Endpoint.ARROW, CLEndpoint.ARROW
    assert ours == theirs and not (ours != theirs)
    assert not (theirs == ours)  # causal-learn's __eq__ knows only its class
    assert ours is not theirs
    # x in lst asks the stored element: ours stored answers, theirs stored does not
    assert theirs in [ours] and ours not in [theirs]
    hash(ours)  # ours stays hashable
    with pytest.raises(TypeError):
        hash(theirs)  # causal-learn's is not, so no mixed sets / dict keys
    assert ours != 1 and ours != "ARROW"

    class Endpoint2:  # a look-alike outside causallearn.graph is not equal
        name = "ARROW"

    Endpoint2.__name__ = "Endpoint"
    Endpoint2.__module__ = "causallearn.something_else"
    assert ours != Endpoint2()


def test_causallearn_nodes_resolve_to_the_graphs_own_nodes():
    """A causal-learn GraphNode made by name works in graph methods, as when
    CDNOTS returned causal-learn graphs: the graph resolves it by name to its
    own node, so the answer does not depend on which side it is passed."""
    from causalts._graph.Edge import Edge
    from causalts._graph.Endpoint import Endpoint
    from causalts._graph.GeneralGraph import GeneralGraph

    a, b = GraphNode("a"), GraphNode("b")
    G = GeneralGraph([a, b])
    G.add_edge(Edge(a, b, Endpoint.TAIL, Endpoint.ARROW))
    ca, cb = CLGraphNode("a"), CLGraphNode("b")
    for x, y in [(ca, a), (a, ca), (ca, ca)]:
        assert not G.is_proper_ancestor_of(x, y)
        assert not G.is_proper_descendant_of(x, y)
    assert G.is_proper_ancestor_of(ca, b) and G.is_proper_ancestor_of(a, cb)
    assert G.is_proper_descendant_of(cb, a) and G.is_proper_descendant_of(b, ca)
    edge = G.get_edge(ca, cb)
    assert edge.get_node1() is a and edge.get_node2() is b
    assert G.get_endpoint(ca, cb) == Endpoint.ARROW
    assert G.get_parents(cb) == [a] and G.get_children(ca) == [b]
    assert G.contains_node(ca) and not G.add_node(ca)
    assert G.get_num_nodes() == 2
    G.remove_edge(Edge(ca, cb, Endpoint.TAIL, Endpoint.ARROW))
    assert not G.is_adjacent_to(a, b)
    # The copied GraphNode equals only its own class, as causal-learn's does.
    assert a != ca and ca != a


def test_causallearn_edges_work_in_graph_methods():
    from causallearn.graph.Edge import Edge as CLEdge
    from causallearn.graph.Endpoint import Endpoint as CLEndpoint

    from causalts._graph.Endpoint import Endpoint
    from causalts._graph.GeneralGraph import GeneralGraph

    a, b = GraphNode("X1"), GraphNode("X2")
    G = GeneralGraph([a, b])

    def cl_edge():
        x1, x2 = CLGraphNode("X1"), CLGraphNode("X2")
        return CLEdge(x1, x2, CLEndpoint.TAIL, CLEndpoint.ARROW)

    G.add_edge(cl_edge())
    assert G.get_endpoint(a, b) == Endpoint.ARROW
    assert G.get_edge(a, b).get_node1() is a and G.contains_edge(cl_edge())
    G.remove_edges([cl_edge()])
    assert G.get_edge(a, b) is None


def test_to_causallearn_gives_causallearn_objects(df):
    from causallearn.graph.Endpoint import Endpoint as CLEndpoint
    from causallearn.graph.GeneralGraph import GeneralGraph as CLGeneralGraph

    from causalts import run_cdnots
    from causalts.ci_tests import ParCorr

    G = run_cdnots(df, ParCorr(df.values, device="cpu"), num_lags=1).graph.G
    cl = G.to_causallearn()
    assert isinstance(cl, CLGeneralGraph)
    np.testing.assert_array_equal(cl.graph, G.graph)
    for e in cl.get_graph_edges():
        assert CLEndpoint.ARROW == e.get_endpoint2() or e.get_endpoint2() in (
            CLEndpoint.TAIL,
            CLEndpoint.CIRCLE,
        )  # causal-learn's own members: both comparison orders work


def test_one_based_causallearn_knowledge_is_refused(df):
    """causal-learn graphs number nodes from X1; CDNOTS from X0. Knowledge that
    names a node past the window raises rather than shifting every rule."""
    from causalts import run_cdnots
    from causalts.ci_tests import ParCorr

    bk = CLBackgroundKnowledge()
    bk.add_forbidden_by_node(CLGraphNode("X1"), CLGraphNode("X3"))  # 3 vars, lag 0
    with pytest.raises(ValueError, match="X0, not X1"):
        run_cdnots(
            df,
            ParCorr(df.values, device="cpu"),
            num_lags=0,
            include_C=False,
            background_knowledge=bk,
        )


def test_wrapped_knowledge_combines_local_and_wrapped_rules():
    """is_required overrides decide too, and rules added to the wrapper (as
    CDNOTS does) are ORed with the wrapped object's."""

    class RequiresX0X1(CLBackgroundKnowledge):
        def is_required(self, node1, node2):
            return (node1.get_name(), node2.get_name()) == ("X0", "X1") or (
                super().is_required(node1, node2)
            )

    inner = RequiresX0X1()
    inner.add_forbidden_by_node(CLGraphNode("X2"), CLGraphNode("X0"))
    bk = as_background_knowledge(inner)
    bk.add_forbidden_by_node(GraphNode("X1"), GraphNode("X2"))  # local rule
    n = {i: GraphNode(f"X{i}") for i in range(3)}
    assert bk.is_required(n[0], n[1]) and not bk.is_required(n[1], n[0])
    assert bk.is_forbidden(n[2], n[0])  # wrapped rule
    assert bk.is_forbidden(n[1], n[2])  # local rule
    assert not bk.is_forbidden(n[0], n[2])
    inner.add_forbidden_by_node(CLGraphNode("X0"), CLGraphNode("X2"))
    assert bk.is_forbidden(n[0], n[2])  # later changes to the wrapped object count


def _cl_bk(rule=None, tier=None):
    bk = CLBackgroundKnowledge()
    if rule is not None:
        bk.add_forbidden_by_node(CLGraphNode(rule[0]), CLGraphNode(rule[1]))
    if tier is not None:
        bk.add_node_to_tier(CLGraphNode(tier), 0)
    return bk


@pytest.mark.parametrize(
    "kwargs, n_nodes",
    [
        # three slices (lags 0..2) x 3 variables
        (dict(num_lags=2, include_C=False, num_c_cols=None), 9),
        # two C columns per slice: 2 slices x (3 variables + 2 C columns)
        (dict(num_lags=1, include_C=True, num_c_cols=2), 10),
    ],
)
def test_knowledge_window_boundary(kwargs, n_nodes):
    """The last window node passes in a rule and a tier; the next one raises."""
    from causalts.cdnots.phase3_utils import _resolve_knowledge

    last, first_bad = f"X{n_nodes - 1}", f"X{n_nodes}"
    names = ["A", "B", "D"]
    _resolve_knowledge(None, _cl_bk(("X0", last), last), names, **kwargs)
    with pytest.raises(ValueError, match=first_bad):
        _resolve_knowledge(None, _cl_bk(("X0", first_bad)), names, **kwargs)
    with pytest.raises(ValueError, match=first_bad):
        _resolve_knowledge(None, _cl_bk(tier=first_bad), names, **kwargs)


def test_in_window_knowledge_is_taken_by_exact_name():
    """X1 -> X2 over three nodes is not detected as one-based: the check is a
    range check, and the rule constrains CDNOTS's own X1 and X2."""
    bk = as_background_knowledge(_cl_bk(("X1", "X2")), ["X0", "X1", "X2"])
    n = {i: GraphNode(f"X{i}") for i in range(3)}
    assert bk.is_forbidden(n[1], n[2])
    assert not bk.is_forbidden(n[0], n[1])


def test_pattern_rules_are_not_range_checked():
    """Regex rules are skipped by the window check, even if they match nothing."""
    cl = CLBackgroundKnowledge()
    cl.add_forbidden_by_pattern("Y9", "X1")
    bk = as_background_knowledge(cl, ["X0", "X1", "X2"])
    assert not bk.is_forbidden(GraphNode("X0"), GraphNode("X1"))


def test_nodetype_comparisons_both_ways():
    """causal-learn's NodeType is a plain Enum, so the comparison falls back to
    ours in either order, and matching members hash alike."""
    from causallearn.graph.NodeType import NodeType as CLNodeType

    from causalts._graph.NodeType import NodeType

    for member in NodeType:
        theirs = CLNodeType[member.name]
        assert member == theirs and theirs == member
        assert hash(member) == hash(theirs)
        assert {member: 1}[theirs] == 1 and {theirs: 1}[member] == 1
    assert NodeType.LATENT != CLNodeType.MEASURED
    assert NodeType.MEASURED != 1


def test_to_causallearn_keeps_latent_types_and_bidirected_edges():
    """Like causal-learn's, the copied add_edge refuses B -> A once A -> B is
    in (no two-cycles); a bidirected edge and a latent node type round-trip."""
    from causallearn.graph.NodeType import NodeType as CLNodeType

    from causalts._graph.Edge import Edge
    from causalts._graph.Endpoint import Endpoint
    from causalts._graph.GeneralGraph import GeneralGraph
    from causalts._graph.NodeType import NodeType

    a, b, c = (GraphNode(x) for x in ("A", "B", "C"))
    c.set_node_type(NodeType.LATENT)
    G = GeneralGraph([a, b, c])
    G.add_edge(Edge(a, b, Endpoint.TAIL, Endpoint.ARROW))
    assert G.add_edge(Edge(b, a, Endpoint.TAIL, Endpoint.ARROW)) is False
    G.add_edge(Edge(c, b, Endpoint.ARROW, Endpoint.ARROW))
    cl = G.to_causallearn()
    np.testing.assert_array_equal(cl.graph, G.graph)
    types = {n.get_name(): n.get_node_type() for n in cl.get_nodes()}
    assert types["C"] is CLNodeType.LATENT and types["A"] is CLNodeType.MEASURED
    assert sorted(map(str, cl.get_graph_edges())) == ["A --> B", "B <-> C"]


def test_to_causallearn_keeps_circle_tail_edges():
    """causal-learn's add_edge refuses a CIRCLE-TAIL edge in that order; the
    converter retries it from the other end instead of dropping it."""
    from causalts._graph.Edge import Edge
    from causalts._graph.Endpoint import Endpoint
    from causalts._graph.GeneralGraph import GeneralGraph

    a, b, c = (GraphNode(x) for x in ("A", "B", "C"))
    G = GeneralGraph([a, b, c])
    G.add_edge(Edge(b, a, Endpoint.TAIL, Endpoint.CIRCLE))
    G.add_edge(Edge(c, a, Endpoint.CIRCLE, Endpoint.CIRCLE))
    G.add_edge(Edge(b, c, Endpoint.ARROW, Endpoint.ARROW))
    cl = G.to_causallearn()
    np.testing.assert_array_equal(cl.graph, G.graph)
    assert sorted(map(str, cl.get_graph_edges())) == sorted(
        map(str, G.get_graph_edges())
    )


def test_draw_pydot_graph_leaves_warning_filters_alone(df, monkeypatch):
    """The UserWarning suppression while rendering is scoped; upstream added a
    process-wide ignore filter that hid every later UserWarning."""
    import warnings

    from causallearn.utils.GraphUtils import GraphUtils

    from causalts import run_cdnots
    from causalts.ci_tests import ParCorr

    class _Stop(Exception):
        pass

    class _FakeDot:
        def create_png(self, f):
            raise _Stop  # no graphviz needed: stop once rendering is reached

    monkeypatch.setattr(GraphUtils, "to_pydot", lambda *a, **k: _FakeDot())
    graph = run_cdnots(df, ParCorr(df.values, device="cpu"), num_lags=1).graph
    before = list(warnings.filters)
    with pytest.raises(_Stop):
        graph.draw_pydot_graph()
    assert list(warnings.filters) == before
