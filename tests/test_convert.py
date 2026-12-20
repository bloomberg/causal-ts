# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Graph converters: ``result.to(fmt)`` and the ``causalts.convert`` importers."""

import json

import numpy as np
import pandas as pd
import pytest

from causalts import convert as cv
from causalts.cdnots.phase3_utils import run_cdnots, run_cdnots_plus
from causalts.ci_tests.parcorr_gpu import ParCorrGPU
from causalts.effects.graph_bridge import graph_to_networkx
from causalts.tigramite_discovery import tigramite_graph_to_binary
from causalts.tigramite_result import TigramiteResult
from causalts.utils.helpers import evaluate_graph

# ----------------------------------------------------------------------
# Fixtures
# ----------------------------------------------------------------------


def _ci():
    return ParCorrGPU(np.zeros((2, 2)), device="cpu")


def _lag0_pair_data(n=600, seed=0):
    """A(t) -> B(t) and nothing else: no orientation evidence, so ``o-o``."""
    rng = np.random.default_rng(seed)
    a = rng.normal(size=n)
    b = 0.8 * a + rng.normal(size=n)
    c = rng.normal(size=n)
    return pd.DataFrame({"A": a, "B": b, "D": c})


def _chain_data(n=600, seed=1):
    rng = np.random.default_rng(seed)
    e = rng.normal(size=(n, 3))
    x = np.zeros((n, 3))
    for t in range(1, n):
        x[t, 0] = 0.5 * x[t - 1, 0] + e[t, 0]
        x[t, 1] = 0.8 * x[t, 0] + e[t, 1]
        x[t, 2] = 0.6 * x[t - 1, 1] + e[t, 2]
    return pd.DataFrame(x, columns=["A", "B", "D"])


@pytest.fixture(scope="module")
def cdnots_oo():
    res = run_cdnots(
        _lag0_pair_data(), _ci(), num_lags=1, include_C=False, show_progress=False
    )
    assert (res.to_marks() == "o-o").any(), "fixture needs an unoriented lag-0 edge"
    return res


@pytest.fixture(scope="module")
def cdnots_plus_oo():
    res = run_cdnots_plus(
        _lag0_pair_data(), _ci(), num_lags=1, include_C=False, show_progress=False
    )
    assert (res.to_marks() == "o-o").any()
    return res


@pytest.fixture(scope="module")
def cdnots_c():
    res = run_cdnots(
        _chain_data(), _ci(), num_lags=1, include_C=True, show_progress=False
    )
    assert res.cg_tig.shape[0] == len(res.var_names) + 1
    return res


def _marks(d, max_lag, links):
    """A tigramite mark array from ``(i, j, lag, mark)``, lag 0 mirrored."""
    m = np.full((d, d, max_lag + 1), "", dtype="<U3")
    for i, j, k, mark in links:
        m[i, j, k] = mark
        if k == 0:
            m[j, i, 0] = cv._mirror(mark)
    return m


def _tig_result(marks, names, pvals=True):
    d = marks.shape[0]
    df = pd.DataFrame(np.zeros((5, d)), columns=names)
    rng = np.random.default_rng(0)
    info = {"method": "pcmciplus", "graph_raw": marks}
    if pvals:
        info["p_matrix"] = rng.uniform(size=marks.shape)
        info["val_matrix"] = rng.normal(size=marks.shape)
    return TigramiteResult(tigramite_graph_to_binary(marks), df, info)


@pytest.fixture
def conflict_result():
    marks = _marks(3, 1, [(0, 1, 0, "x-x"), (1, 2, 0, "-->"), (2, 0, 1, "-->")])
    return _tig_result(marks, ["A", "B", "D"])


@pytest.fixture
def lag0_only_result():
    marks = _marks(3, 0, [(0, 1, 0, "-->"), (2, 1, 0, "o-o")])
    return _tig_result(marks, ["A", "B", "D"])


@pytest.fixture
def lag3_result():
    marks = _marks(
        3,
        3,
        [(0, 1, 3, "-->"), (1, 2, 1, "-->"), (2, 2, 2, "-->"), (2, 0, 0, "-->")],
    )
    return _tig_result(marks, ["A", "B", "D"])


# ----------------------------------------------------------------------
# Round trips
# ----------------------------------------------------------------------

_IMPORTERS = {
    "tigramite": lambda out, r, **kw: cv.from_tigramite(out, _names(r, kw), **kw),
    "causallearn": lambda out, r, **kw: cv.from_causallearn(out, **kw),
    "edges": lambda out, r, **kw: cv.from_edges(out, **kw),
    "json": lambda out, r, **kw: cv.from_json(out, **kw),
}


def _names(r, kw):
    return kw.pop("_names")


def _round_trip(result, fmt, include_c=False, names=None, to_kw=None, **from_kw):
    out = result.to(fmt, include_c=include_c, **(to_kw or {}))
    if fmt == "tigramite":
        from_kw["_names"] = names
    return _IMPORTERS[fmt](out, result, **from_kw)


@pytest.mark.parametrize("fmt", ["tigramite", "causallearn", "edges", "json"])
def test_round_trip_cdnots_lag0_undirected(cdnots_oo, fmt):
    names = list(cdnots_oo.var_names)
    back = _round_trip(cdnots_oo, fmt, names=names, undirected="bidirected")
    np.testing.assert_array_equal(back.marks, cdnots_oo.to_marks())
    # run_cdnots keeps o-o as symmetric 1s; undirected="bidirected" reproduces it.
    np.testing.assert_array_equal(back.cg_tig, cdnots_oo.cg_tig)
    assert back.var_names == names
    cg, var_names = back  # unpacks as (cg_tig, var_names)
    assert var_names == names


@pytest.mark.parametrize("fmt", ["tigramite", "causallearn", "edges", "json"])
def test_round_trip_cdnots_plus_drops_oo_in_cg(cdnots_plus_oo, fmt):
    back = _round_trip(
        cdnots_plus_oo, fmt, names=list(cdnots_plus_oo.var_names), undirected="drop"
    )
    np.testing.assert_array_equal(back.marks, cdnots_plus_oo.to_marks())
    np.testing.assert_array_equal(back.cg_tig, cdnots_plus_oo.cg_tig)


@pytest.mark.parametrize("fmt", ["tigramite", "edges", "json"])
def test_round_trip_conflicts(conflict_result, fmt):
    back = _round_trip(conflict_result, fmt, names=["A", "B", "D"])
    np.testing.assert_array_equal(back.marks, conflict_result.to_marks())
    np.testing.assert_array_equal(back.cg_tig, conflict_result.cg_tig)


def test_round_trip_conflicts_causallearn(conflict_result):
    with pytest.raises(ValueError, match="conflict"):
        conflict_result.to("causallearn")
    g = conflict_result.to("causallearn", conflict="arrow")
    back = cv.from_causallearn(g, arrow_arrow="x-x")
    np.testing.assert_array_equal(back.marks, conflict_result.to_marks())
    np.testing.assert_array_equal(back.cg_tig, conflict_result.cg_tig)
    # Read as a latent confounder by default, never as a silent conflict.
    assert (cv.from_causallearn(g).marks[:, :, 0] == "<->").sum() == 2


@pytest.mark.parametrize("fmt", ["tigramite", "causallearn", "edges", "json"])
@pytest.mark.parametrize("which", ["lag0_only_result", "lag3_result"])
def test_round_trip_max_lag(request, which, fmt):
    res = request.getfixturevalue(which)
    back = _round_trip(res, fmt, names=["A", "B", "D"])
    np.testing.assert_array_equal(back.marks, res.to_marks())
    np.testing.assert_array_equal(back.cg_tig, res.cg_tig)
    assert back.cg_tig.shape == res.cg_tig.shape


@pytest.mark.parametrize("fmt", ["tigramite", "causallearn", "edges", "json"])
def test_round_trip_c_node(cdnots_c, fmt):
    names = list(cdnots_c.var_names) + list(cdnots_c._c_names_of(cdnots_c.cg_tig))
    back = _round_trip(cdnots_c, fmt, include_c=True, names=names)
    assert back.var_names == names
    np.testing.assert_array_equal(back.marks, cdnots_c.to_marks())
    np.testing.assert_array_equal(
        back.cg_tig, tigramite_graph_to_binary(cdnots_c.to_marks())
    )


def test_c_node_left_out_by_default(cdnots_c):
    d = len(cdnots_c.var_names)
    np.testing.assert_array_equal(cdnots_c.to("tigramite"), cdnots_c.to_marks()[:d, :d])
    edges = cdnots_c.to("edges")
    assert set(edges.cause) | set(edges.effect) <= set(cdnots_c.var_names)
    assert "C_lin(t)" in cdnots_c.to("dot", include_c=True)
    assert "C_lin" not in cdnots_c.to("dot")


def test_round_trip_networkx_directed(lag3_result):
    for mode, kw in (("transition", {}), ("unrolled", {"horizon": 5})):
        dag = lag3_result.to("networkx", mode=mode, **kw)
        back = cv.from_networkx(dag, max_lag=3)
        np.testing.assert_array_equal(back.cg_tig, lag3_result.cg_tig)
        np.testing.assert_array_equal(back.marks, lag3_result.to_marks())


def test_networkx_matches_graph_to_networkx(lag3_result):
    dag = lag3_result.to("networkx")
    ref = graph_to_networkx(lag3_result.cg_tig, ["A", "B", "D"])
    assert set(dag.nodes) == set(ref.nodes)
    assert set(dag.edges) == set(ref.edges)


def test_networkx_refuses_unresolved_marks(cdnots_plus_oo):
    # cg_tig of CDNOTS+ has dropped the o-o: exporting it as is would lose it.
    with pytest.raises(ValueError, match="undirected="):
        cdnots_plus_oo.to("networkx")
    dag = cdnots_plus_oo.to("networkx", undirected="drop")
    back = cv.from_networkx(dag)
    np.testing.assert_array_equal(
        back.cg_tig, cdnots_plus_oo.to_binary(undirected="drop")
    )
    dag = cdnots_plus_oo.to(
        "networkx", undirected="bidirected", cycle_resolution="first"
    )
    assert dag.has_edge("A", "B") and not dag.has_edge("B", "A")


def test_networkx_warns_for_pag_marks():
    marks = _marks(2, 1, [(0, 1, 1, "o->"), (0, 1, 0, "<->")])
    res = _tig_result(marks, ["A", "B"])
    res.method = "lpcmci"
    with pytest.warns(UserWarning, match="o->") as rec:
        dag = res.to("networkx", undirected="drop")
    assert set(dag.edges) == {("A_lag1", "B")}
    msg = str(rec[0].message)
    assert "'o->': A -> B" in msg and "'<->': left out" in msg


def test_networkx_warning_follows_stored_marks_rendering():
    # With graph_marks set, cg_tig holds only the directed edges: a PAG's
    # lagged o-> is not one, and the warning must not claim it became '-->'.
    marks = _marks(2, 1, [(0, 1, 1, "o->"), (0, 1, 0, "o-o")])
    res = _tig_result(marks, ["A", "B"])
    res.graph_marks = marks
    res.cg_tig = np.zeros(marks.shape, dtype=int)
    with pytest.warns(UserWarning, match="'o->': left out"):
        dag = res.to("networkx", undirected="drop")
    assert not dag.edges


def test_result_relabel_must_name_every_variable(lag3_result, cdnots_c):
    with pytest.raises(ValueError, match="must name each one"):
        lag3_result.to("edges", var_names=["A", "B"])
    # A relabel of CDNOTS's variables plus its C node keeps C out by default...
    names = ["a", "b", "d", "trend"]
    assert len(names) == cdnots_c.cg_tig.shape[0]
    edges = cdnots_c.to("edges", var_names=names)
    assert edges.attrs["var_names"] == names[:3]
    assert "trend" not in set(edges.cause) | set(edges.effect)
    # ...and labels it with include_c=True.
    assert (
        cdnots_c.to("edges", var_names=names, include_c=True).attrs["var_names"]
        == names
    )


def test_importers_reject_duplicate_var_names():
    edges = [{"cause": "A", "effect": "B", "lag": 0, "mark": "-->"}]
    with pytest.raises(ValueError, match="more than once"):
        cv.from_edges(edges, var_names=["A", "A", "B"])
    with pytest.raises(ValueError, match="more than once"):
        cv.from_tigramite(np.zeros((2, 2, 1), dtype=int), ["A", "A"])


def test_from_networkx_refuses_non_stationary_edges():
    import networkx as nx

    dag = nx.DiGraph([("A_lag1", "B_lag1")])  # no slice-t copy
    dag.add_nodes_from(["A", "B"])
    with pytest.raises(ValueError, match="stationary"):
        cv.from_networkx(dag)
    plain = nx.DiGraph([("A", "B")])
    cg, names = cv.from_networkx(plain)
    assert names == ["A", "B"] and cg.shape == (2, 2, 1) and cg[0, 1, 0] == 1


def test_from_networkx_refuses_undirected_graph():
    import networkx as nx

    with pytest.raises(TypeError, match="directed graph"):
        cv.from_networkx(nx.Graph([("A", "B")]))


def test_networkx_skips_lag0_self_loops_with_warning():
    with pytest.warns(UserWarning, match="self-loop"):
        dag = cv.to_networkx(np.eye(2, dtype=int)[:, :, None])
    assert list(dag.edges()) == []
    g = np.zeros((2, 2, 2), dtype=int)
    g[0, 1, 0] = g[0, 0, 0] = g[1, 1, 1] = 1
    with pytest.warns(UserWarning, match="self-loop"):
        dag = cv.to_networkx(g, ["A", "B"])
    assert sorted(dag.edges()) == [("A", "B"), ("B_lag1", "B")]


# ----------------------------------------------------------------------
# Arrays, scoring, edge table
# ----------------------------------------------------------------------


def test_bare_arrays():
    g = np.zeros((2, 2, 2), dtype=int)
    g[0, 1, 1] = 1
    assert cv.to_edges(g).to_dict("records") == [
        {"cause": "X0", "effect": "X1", "lag": 1, "mark": "-->"}
    ]
    marks = cv.to_tigramite(g, ["a", "b"])
    assert marks[0, 1, 1] == "-->"
    cg, names = cv.from_tigramite(marks, ["a", "b"])
    np.testing.assert_array_equal(cg, g)


def test_bare_array_c_names():
    g = np.zeros((3, 3, 1), dtype=int)
    g[2, 0, 0] = 1
    g[0, 1, 0] = 1
    edges = cv.to_edges(g, ["A", "B"], c_names=["C"])
    assert list(edges.cause) == ["A"]
    edges = cv.to_edges(g, ["A", "B", "C"], include_c=True)
    assert set(edges.cause) == {"A", "C"}
    # A last variable named "C" is an ordinary variable unless declared.
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for fmt in ("edges", "tigramite", "dot", "networkx"):
            out = cv.to_format(g, fmt, var_names=["A", "B", "C"])
            if fmt == "edges":
                assert set(out.cause) == {"A", "C"}
                assert out.attrs["var_names"] == ["A", "B", "C"]
            elif fmt == "tigramite":
                assert out.shape[0] == 3
            elif fmt == "dot":
                assert '"C(t)" -> "A(t)"' in out
            else:
                assert out.has_edge("C", "A")
    edges = cv.to_edges(g, ["A", "B", "C"], c_names=["C"])
    assert edges.attrs["var_names"] == ["A", "B"]


def test_edges_scores_and_json(conflict_result):
    edges = conflict_result.to("edges")
    assert list(edges.columns) == ["cause", "effect", "lag", "mark", "score", "pvalue"]
    row = edges[(edges.cause == "B") & (edges.effect == "D")].iloc[0]
    assert row.pvalue == pytest.approx(conflict_result.p_matrix[1, 2, 0])
    assert row.score == pytest.approx(conflict_result.val_matrix[1, 2, 0])
    doc = json.loads(conflict_result.to("json"))
    assert doc["var_names"] == ["A", "B", "D"] and doc["max_lag"] == 1
    assert len(doc["edges"]) == len(edges)


def test_external_graph_scores_with_evaluate_graph(lag3_result):
    df = pd.DataFrame({"cause": ["B", "A"], "effect": ["D", "B"], "lag": [1, 3]})
    cg, _ = cv.from_edges(df, var_names=["A", "B", "D"], max_lag=3)
    metrics = evaluate_graph(cg, lag3_result.cg_tig)
    assert metrics["Precision"] == 1.0


def test_from_edges_rejects_contradictions():
    df = pd.DataFrame(
        {"cause": ["A", "B"], "effect": ["B", "A"], "lag": [0, 0], "mark": ["-->"] * 2}
    )
    with pytest.raises(ValueError, match="contradicts"):
        cv.from_edges(df)
    with pytest.raises(ValueError, match="max_lag"):
        cv.from_edges(
            pd.DataFrame({"cause": ["A"], "effect": ["B"], "lag": [2]}), max_lag=1
        )


def test_inconsistent_lag0_marks_raise():
    m = np.full((2, 2, 1), "", dtype="<U3")
    m[0, 1, 0] = "-->"  # no mirrored "<--"
    with pytest.raises(ValueError, match="disagree"):
        cv.to_edges(m)


def test_unknown_format(conflict_result):
    with pytest.raises(ValueError, match="fmt must be one of"):
        conflict_result.to("png")


def test_causallearn_unoriented_endpoints(cdnots_oo):
    from causallearn.graph.Endpoint import Endpoint

    def oo_endpoints(g):
        (e,) = [
            e
            for e in g.get_graph_edges()
            if {e.get_node1().get_name(), e.get_node2().get_name()} == {"A(t)", "B(t)"}
        ]
        return e.get_endpoint1(), e.get_endpoint2()

    assert oo_endpoints(cdnots_oo.to("causallearn")) == (Endpoint.TAIL, Endpoint.TAIL)
    assert oo_endpoints(cdnots_oo.to("causallearn", unoriented="circle")) == (
        Endpoint.CIRCLE,
        Endpoint.CIRCLE,
    )


# ----------------------------------------------------------------------
# Golden text output
# ----------------------------------------------------------------------


@pytest.fixture
def tiny():
    return _marks(2, 1, [(0, 1, 1, "-->"), (0, 1, 0, "o-o")])


GOLDEN_DOT = """\
digraph "causal_graph" {
  rankdir=LR;
  node [shape=ellipse];
  { rank=same; "A(t-1)"; "B(t-1)"; }
  { rank=same; "A(t)"; "B(t)"; }
  "A(t)" -> "B(t)" [mark="o-o", lag=0, dir=both, arrowtail=odot, arrowhead=odot, \
style=dashed, color="gray40"];
  "A(t-1)" -> "B(t)" [mark="-->", lag=1, dir=both, arrowtail=none, \
arrowhead=normal, style=solid, color="black"];
}
"""

GOLDEN_GRAPHML = """\
<?xml version="1.0" encoding="UTF-8"?>
<graphml xmlns="http://graphml.graphdrawing.org/xmlns">
  <key id="v" for="node" attr.name="variable" attr.type="string"/>
  <key id="t" for="node" attr.name="time_lag" attr.type="int"/>
  <key id="m" for="edge" attr.name="mark" attr.type="string"/>
  <key id="l" for="edge" attr.name="lag" attr.type="int"/>
  <key id="k" for="edge" attr.name="edge_type" attr.type="string"/>
  <graph id="G" edgedefault="directed">
    <node id="A(t)"><data key="v">A</data><data key="t">0</data></node>
    <node id="B(t)"><data key="v">B</data><data key="t">0</data></node>
    <node id="A(t-1)"><data key="v">A</data><data key="t">1</data></node>
    <node id="B(t-1)"><data key="v">B</data><data key="t">1</data></node>
    <edge source="A(t)" target="B(t)"><data key="m">o-o</data>\
<data key="l">0</data><data key="k">unoriented</data></edge>
    <edge source="A(t-1)" target="B(t)"><data key="m">--&gt;</data>\
<data key="l">1</data><data key="k">directed</data></edge>
  </graph>
</graphml>
"""


def test_golden_dot(tiny):
    assert cv.to_dot(tiny, ["A", "B"]) == GOLDEN_DOT


def test_golden_graphml(tiny):
    assert cv.to_graphml(tiny, ["A", "B"]) == GOLDEN_GRAPHML


def test_graphml_reads_back_with_networkx(conflict_result):
    import networkx as nx

    g = nx.read_graphml(
        __import__("io").BytesIO(conflict_result.to("graphml").encode())
    )
    marks = {(u, v): d["mark"] for u, v, d in g.edges(data=True)}
    assert marks[("A(t)", "B(t)")] == "x-x"
    assert marks[("D(t-1)", "A(t)")] == "-->"
    assert all("pvalue" in d for _, _, d in g.edges(data=True))


def test_dot_escapes_quotes():
    g = np.zeros((2, 2, 1), dtype=int)
    g[0, 1, 0] = 1
    text = cv.to_dot(g, ['a"b', "c"])
    assert '"a\\"b(t)" -> "c(t)"' in text


def test_dot_parses_with_pydot_if_available(tiny):
    pydot = pytest.importorskip("pydot")
    (graph,) = pydot.graph_from_dot_data(cv.to_dot(tiny, ["A", "B"]))
    assert len(graph.get_edges()) == 2


def test_empty_graph_round_trips():
    g = np.zeros((2, 2, 2), dtype=int)
    for fmt in cv.FORMATS:
        cv.to_format(g, fmt, var_names=["a", "b"])
    back = cv.from_json(cv.to_json(g, ["a", "b"]))
    assert back.var_names == ["a", "b"]
    np.testing.assert_array_equal(back.cg_tig, g)


# ----------------------------------------------------------------------
# Review regressions: no mark vanishes, no edge refused silently
# ----------------------------------------------------------------------


def test_bare_array_include_c_with_c_names():
    g = np.zeros((3, 3, 1), dtype=int)
    g[2, 0, 0] = 1  # C -> A
    g[0, 1, 0] = 1  # A -> B
    edges = cv.to_edges(g, ["A", "B"], include_c=True, c_names=["C"])
    assert sorted(zip(edges.cause, edges.effect)) == [("A", "B"), ("C", "A")]
    assert edges.attrs["var_names"] == ["A", "B", "C"]
    # Without var_names the C dimensions keep their names too.
    edges = cv.to_edges(g, include_c=True, c_names=["C"])
    assert edges.attrs["var_names"] == ["X0", "X1", "C"]


def test_importers_render_marks_tigramite_skips():
    marks = np.full((3, 3, 2), "", dtype="<U3")
    marks[0, 1, 0], marks[1, 0, 0] = "--o", "o--"
    marks[0, 2, 0], marks[2, 0, 0] = "x->", "<-x"
    marks[2, 1, 1] = "o--"
    marks[1, 2, 1] = "x->"
    marks[0, 0, 1] = "<->"
    cg = cv.from_tigramite(marks).cg_tig
    assert cg[0, 1, 0] == 1 and cg[1, 0, 0] == 0  # from the tail end
    assert cg[0, 2, 0] == cg[2, 0, 0] == 0  # conflict="drop"
    assert cg[2, 1, 1] == 1 and cg[1, 2, 1] == 1  # lagged: forward link
    assert cg[0, 0, 1] == 0  # a latent "<->" is no link
    cg = cv.from_tigramite(marks, conflict="bidirected").cg_tig
    assert cg[0, 2, 0] == cg[2, 0, 0] == 1


def test_from_edges_tail_tail_follows_undirected():
    rows = [{"cause": "A", "effect": "B", "lag": 0, "mark": "---"}]
    assert not cv.from_edges(rows).cg_tig.any()
    cg = cv.from_edges(rows, undirected="bidirected").cg_tig
    assert cg[0, 1, 0] == cg[1, 0, 0] == 1


def test_from_causallearn_tail_circle_edge():
    from causallearn.graph.Edge import Edge
    from causallearn.graph.Endpoint import Endpoint
    from causallearn.graph.GeneralGraph import GeneralGraph
    from causallearn.graph.GraphNode import GraphNode

    a, b = GraphNode("A(t)"), GraphNode("B(t)")
    g = GeneralGraph([a, b])
    g.add_edge(Edge(a, b, Endpoint.TAIL, Endpoint.CIRCLE))
    imp = cv.from_causallearn(g)
    assert imp.marks[0, 1, 0] == "--o"
    assert imp.cg_tig[0, 1, 0] == 1 and imp.cg_tig[1, 0, 0] == 0


def test_unknown_marks_raise():
    marks = np.full((2, 2, 2), "", dtype="<U3")
    marks[0, 1, 1] = "-?>"
    with pytest.raises(ValueError, match="unknown edge mark"):
        cv.from_tigramite(marks)
    with pytest.raises(ValueError, match="unknown edge mark"):
        cv.to_edges(marks)
    with pytest.raises(ValueError, match="unknown mark"):
        cv.from_edges([{"cause": "A", "effect": "B", "lag": 1, "mark": "abc"}])


def test_causallearn_keeps_refused_endpoint_orders():
    # Lagged o-- is CIRCLE-TAIL, which GeneralGraph.add_edge refuses in that
    # order: it is written from the other end, not lost.
    marks = np.full((3, 3, 2), "", dtype="<U3")
    marks[0, 1, 1] = "o--"
    g = cv.to_causallearn(marks, ["A", "B", "D"])
    assert len(g.get_graph_edges()) == 1
    np.testing.assert_array_equal(cv.from_causallearn(g).marks, marks)


@pytest.mark.parametrize("mark", ["<--", "<-o", "x--"])
def test_causallearn_refuses_lagged_back_in_time_arrowheads(mark):
    # An arrowhead on the earlier node only would point back in time in
    # causal-learn, while cg_tig reads the lagged mark forward: raise.
    marks = np.full((2, 2, 2), "", dtype="<U3")
    marks[0, 1, 1] = mark
    with pytest.raises(ValueError, match="back in time"):
        cv.to_causallearn(marks, ["A", "B"], conflict="arrow")
    # Lagged --o, o-- and <-> still export and read back.
    for ok in ("--o", "o--", "<->"):
        marks[0, 1, 1] = ok
        g = cv.to_causallearn(marks, ["A", "B"])
        assert cv.from_causallearn(g).marks[0, 1, 1] == ok


def _cl(edges, names):
    from causallearn.graph.Edge import Edge
    from causallearn.graph.Endpoint import Endpoint
    from causallearn.graph.GeneralGraph import GeneralGraph
    from causallearn.graph.GraphNode import GraphNode

    nodes = {n: GraphNode(n) for n in names}
    g = GeneralGraph(list(nodes.values()))
    for a, b, e1, e2 in edges:
        g.add_edge(
            Edge(nodes[a], nodes[b], getattr(Endpoint, e1), getattr(Endpoint, e2))
        )
    return g


NODES = ["A(t)", "B(t)", "A(t-1)", "B(t-1)"]


def test_from_causallearn_back_in_time_raises():
    g = _cl([("B(t)", "A(t-1)", "TAIL", "ARROW")], NODES)
    with pytest.raises(ValueError, match="points back in time"):
        cv.from_causallearn(g)
    # A latent "<->" across slices has arrowheads at both ends: allowed.
    g = _cl([("B(t)", "A(t-1)", "ARROW", "ARROW")], NODES)
    assert cv.from_causallearn(g).marks[0, 1, 1] == "<->"


def test_from_causallearn_past_slice_copy_needs_slice_t_link():
    g = _cl([("A(t-1)", "B(t-1)", "TAIL", "ARROW")], NODES)
    with pytest.raises(ValueError, match="must copy a link into"):
        cv.from_causallearn(g)
    g = _cl(
        [("A(t-1)", "B(t-1)", "TAIL", "ARROW"), ("A(t)", "B(t)", "TAIL", "ARROW")],
        NODES,
    )
    imp = cv.from_causallearn(g)
    assert imp.marks[0, 1, 0] == "-->" and imp.cg_tig.sum() == 1


def test_lag0_tail_circle_written_from_tail_end():
    # The same link stored either way round exports alike.
    a = np.full((2, 2, 1), "", dtype="<U3")
    a[0, 1, 0], a[1, 0, 0] = "o--", "--o"
    b = np.full((2, 2, 1), "", dtype="<U3")
    b[0, 1, 0], b[1, 0, 0] = "--o", "o--"
    ea = cv.to_edges(a, ["P", "Q"])
    eb = cv.to_edges(b, ["Q", "P"])
    assert list(zip(ea.cause, ea.effect, ea.mark)) == [("Q", "P", "--o")]
    assert list(zip(eb.cause, eb.effect, eb.mark)) == [("Q", "P", "--o")]
    assert '<data key="k">partially_directed</data>' in cv.to_graphml(a, ["P", "Q"])
    assert cv.from_edges(ea).cg_tig[1, 0, 0] == 1  # Q -> P, from the tail


def test_from_networkx_variable_named_like_a_lag():
    import networkx as nx

    dag = nx.DiGraph([("A_lag1", "B"), ("B_lag1", "B")])
    dag.add_nodes_from(["A_lag1_lag1"])
    cg, names = cv.from_networkx(dag, var_names=["A_lag1", "B"], max_lag=1)
    assert names == ["A_lag1", "B"]
    assert cg[0, 1, 0] == 1 and cg[1, 1, 1] == 1 and cg.sum() == 2


def test_from_edges_rejects_fractional_and_negative_lags():
    for lag in (1.9, -0.5, -1, "x"):
        with pytest.raises(ValueError, match="non-negative integer"):
            cv.from_edges([{"cause": "A", "effect": "B", "lag": lag}])
    assert cv.from_edges([{"cause": "A", "effect": "B", "lag": 1.0}]).cg_tig[0, 1, 1]


# ----------------------------------------------------------------------
# C nodes listed in var_names (Cedar) and explicit c_names on a result
# ----------------------------------------------------------------------


@pytest.fixture(scope="module")
def cedar_c():
    import warnings

    from causalts.cedar import run_cedar

    rng = np.random.default_rng(1)
    n = 300
    a = rng.standard_normal(n) + 3 * np.arange(n) / n
    b = np.zeros(n)
    b[1:] = 0.8 * a[:-1]
    b += 0.3 * rng.standard_normal(n)
    df = pd.DataFrame({"A": a, "B": b})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = run_cedar(df, _ci(), max_lag=1, n_permutations=50, include_C=True)
    assert r.var_names[-1] == "C_lin" and r.cg_tig[2, :2].any()
    return r


def test_cedar_c_nodes_in_var_names(cedar_c):
    edges = cedar_c.to("edges")
    assert "C_lin" not in set(edges.cause) | set(edges.effect)
    assert edges.attrs["var_names"] == ["A", "B"]
    kept = cedar_c.to("edges", include_c=True)
    assert "C_lin" in set(kept.cause)
    cg, names = cv.from_edges(kept)
    np.testing.assert_array_equal(cg, cedar_c.cg_tig)
    assert names == ["A", "B", "C_lin"]
    with pytest.raises(ValueError, match="not the trailing entries"):
        cedar_c.to("edges", c_names=["A"])


def test_result_c_names_declare_trailing_var_names():
    marks = _marks(3, 1, [(0, 1, 1, "-->"), (2, 0, 0, "-->")])
    r = _tig_result(marks, ["A", "B", "T"])
    edges = r.to("edges", c_names=["T"])
    assert edges.attrs["var_names"] == ["A", "B"]
    assert list(zip(edges.cause, edges.effect)) == [("A", "B")]
    assert "T" in set(r.to("edges", c_names=["T"], include_c=True).cause)
    with pytest.raises(ValueError, match="not the trailing entries"):
        r.to("edges", c_names=["A"])


def test_cedar_relabelled_var_names_keep_c_out(cedar_c):
    edges = cedar_c.to("edges", var_names=["a", "b", "trend"])
    assert edges.attrs["var_names"] == ["a", "b"]
    assert "trend" not in set(edges.cause) | set(edges.effect)
    # An observed variable relabelled as the C node's name is not dropped.
    edges = cedar_c.to("edges", var_names=["C_lin", "b", "trend"])
    assert edges.attrs["var_names"] == ["C_lin", "b"]


def test_from_networkx_unrolled_keeps_the_window_not_the_horizon():
    g = np.zeros((2, 2, 3), dtype=int)
    g[0, 1, 2] = 1  # X0(t-2) -> X1(t)
    g[0, 1, 0] = 1  # X0 -> X1
    # Our export records the window...
    dag = cv.to_networkx(g, mode="unrolled", horizon=4)
    cg, names = cv.from_networkx(dag)
    np.testing.assert_array_equal(cg, g)
    # ...and a bare graph_to_networkx DAG reads it from the links into t.
    dag = graph_to_networkx(g, ["X0", "X1"], mode="unrolled", horizon=4)
    cg, names = cv.from_networkx(dag)
    assert names == ["X0", "X1"]
    np.testing.assert_array_equal(cg, g)
    # Trailing empty lags survive only through the recorded window.
    g4 = np.zeros((2, 2, 4), dtype=int)
    g4[0, 1, 1] = 1
    dag = cv.to_networkx(g4, mode="unrolled", horizon=5)
    assert cv.from_networkx(dag).cg_tig.shape == (2, 2, 4)


# ----------------------------------------------------------------------
# Gapped lag_list (CDNOTS): slots are not lags
# ----------------------------------------------------------------------


@pytest.fixture(scope="module")
def gapped_result():
    rng = np.random.default_rng(3)
    n = 800
    e = rng.normal(size=(n, 2))
    x = np.zeros((n, 2))
    for t in range(3, n):
        x[t, 0] = e[t, 0]
        x[t, 1] = 0.8 * x[t - 3, 0] + e[t, 1]
    res = run_cdnots(
        pd.DataFrame(x, columns=["A", "B"]),
        _ci(),
        lag_list=[1, 3],
        include_C=False,
        show_progress=False,
    )
    assert res.cg_tig.shape[2] == 3 and res.cg_tig[0, 1, 2] == 1, "needs A(t-3)->B"
    return res


def test_gapped_lag_list_exports_real_lags(gapped_result):
    res = gapped_result
    edges = res.to("edges")
    assert ("A", "B", 3) in set(zip(edges.cause, edges.effect, edges.lag))
    assert 2 not in set(edges.lag)
    assert edges.attrs["max_lag"] == 3
    marks = res.to("tigramite")
    assert marks.shape == (2, 2, 4) and marks[0, 1, 3] == "-->"
    assert not marks[:, :, 2].any()
    assert '"A(t-3)" -> "B(t)"' in res.to("dot")
    dag = res.to("networkx")
    assert dag.has_edge("A_lag3", "B") and not dag.has_edge("A_lag2", "B")
    back = cv.from_networkx(dag)
    assert back.cg_tig.shape == (2, 2, 4) and back.cg_tig[0, 1, 3] == 1
    np.testing.assert_array_equal(back.cg_tig[:, :, [0, 1, 3]], res.cg_tig)
    np.testing.assert_array_equal(cv.from_edges(edges).marks, marks)
    if "score" in edges:
        assert np.isfinite(edges.score).all()


def test_unsorted_lag_list_keeps_its_slot_order(gapped_result, monkeypatch):
    # Discovery keeps lag_list=[3, 1] in order: slot 1 is lag 3, slot 2 lag 1.
    monkeypatch.setattr(gapped_result, "lag_list", [3, 1], raising=False)
    marks = gapped_result.to("tigramite")
    assert marks.shape == (2, 2, 4) and marks[0, 1, 1] == "-->"
    assert not marks[:, :, 2].any()
    raw = gapped_result.to_marks()
    np.testing.assert_array_equal(marks[:, :, [0, 3, 1]], raw)
    edges = gapped_result.to("edges")
    assert ("A", "B", 1) in set(zip(edges.cause, edges.effect, edges.lag))
    np.testing.assert_array_equal(cv.from_edges(edges).marks, marks)


@pytest.mark.parametrize("lag_list", [[1, 1], [0, 3]])
def test_bad_lag_list_raises(gapped_result, monkeypatch, lag_list):
    monkeypatch.setattr(gapped_result, "lag_list", lag_list, raising=False)
    with pytest.raises(ValueError, match="distinct positive lags"):
        gapped_result.to("tigramite")


def test_importers_refuse_nodes_that_merge_as_strings():
    import networkx as nx

    with pytest.raises(ValueError, match="same time-indexed variable"):
        cv.from_networkx(nx.DiGraph([(1, "B"), ("1", "C")]))
    with pytest.raises(ValueError, match="same time-indexed variable"):
        cv.from_edges([{"cause": 1, "effect": "B"}, {"cause": "1", "effect": "C"}])
    from causallearn.graph.GeneralGraph import GeneralGraph
    from causallearn.graph.GraphNode import GraphNode

    g = GeneralGraph([GraphNode("X"), GraphNode("X(t)"), GraphNode("Y(t)")])
    with pytest.raises(ValueError, match="same time-indexed variable"):
        cv.from_causallearn(g)


def test_contiguous_lag_list_unchanged(lag3_result, monkeypatch):
    monkeypatch.setattr(lag3_result, "lag_list", [1, 2, 3], raising=False)
    np.testing.assert_array_equal(lag3_result.to("tigramite"), lag3_result.to_marks())


def test_networkx_round_trip_keeps_lag_like_variable_names():
    import io

    import networkx as nx

    cg = np.zeros((2, 2, 2), dtype=int)
    cg[0, 1, 0] = 1  # A_lag1(t) -> B(t)
    dag = cv.to_networkx(cg, ["A_lag1", "B"])
    back = cv.from_networkx(dag)
    assert back.var_names == ["A_lag1", "B"]
    np.testing.assert_array_equal(back.cg_tig, cg)
    # The schema survives GraphML / GML files.
    for write, read in (
        (nx.write_graphml, nx.read_graphml),
        (nx.write_gml, nx.read_gml),
    ):
        buf = io.BytesIO()
        write(dag, buf)
        buf.seek(0)
        again = cv.from_networkx(read(buf))
        assert again.var_names == ["A_lag1", "B"]
        np.testing.assert_array_equal(again.cg_tig, cg)
    # Without the schema, "A_lag1" is a variable unless "A" is a node too.
    plain = nx.DiGraph([("A_lag1", "B")])
    assert cv.from_networkx(plain).var_names == ["A_lag1", "B"]
    plain.add_node("A")
    lagged = cv.from_networkx(plain)
    assert lagged.var_names == ["B", "A"]
    assert lagged.cg_tig[1, 0, 1] == 1 and lagged.cg_tig.sum() == 1


def test_c_node_name_colliding_with_a_variable_raises(cdnots_c):
    c = cdnots_c.to("edges", include_c=True).attrs["var_names"][-1]
    names = [c] + list(cdnots_c.var_names[1:])
    for fmt in ("edges", "dot", "graphml", "tigramite"):
        with pytest.raises(ValueError, match="more than one exported node"):
            cdnots_c.to(fmt, var_names=names, include_c=True)
    # Distinct C names, or leaving C out, are fine.
    edges = cdnots_c.to("edges", var_names=names, include_c=True, c_names=["C_t"])
    assert edges.attrs["var_names"] == names + ["C_t"]
    assert cdnots_c.to("edges", var_names=names).attrs["var_names"] == names
    # A bare array is refused too (by resolve_graph_schema, before our check).
    with pytest.raises(ValueError, match="more than on"):
        cv.to_edges(
            np.zeros((3, 3, 1), dtype=int), ["A", "B"], include_c=True, c_names=["A"]
        )


def test_from_edges_fills_missing_lag_and_mark_per_row():
    out = cv.from_edges(
        [
            {"cause": "A", "effect": "B", "lag": 1},
            {"cause": "B", "effect": "C", "mark": "o-o"},
        ]
    )
    assert out.var_names == ["A", "B", "C"]
    assert out.marks[0, 1, 1] == "-->" and out.marks[1, 2, 0] == "o-o"
    assert out.cg_tig[0, 1, 1] == 1 and out.cg_tig.sum() == 1  # o-o dropped


def test_multiline_variable_names_round_trip():
    g = np.zeros((2, 2, 2), dtype=int)
    g[0, 1, 1] = 1
    names = ["price\nUSD", "volume"]
    back = cv.from_causallearn(cv.to_causallearn(g, names))
    assert back.var_names == names
    np.testing.assert_array_equal(back.cg_tig, g)
    back = cv.from_networkx(cv.to_networkx(g, names))
    assert back.var_names == names
    np.testing.assert_array_equal(back.cg_tig, g)
    # Also without the stored schema.
    dag = cv.to_networkx(g, names)
    dag.graph.clear()
    back = cv.from_networkx(dag)
    assert back.var_names == names
    np.testing.assert_array_equal(back.cg_tig, g)


# ---------------------------------------------------- non-binary numeric input


@pytest.mark.parametrize("fmt", cv.FORMATS)
@pytest.mark.parametrize("bad", [2, -1, 0.5, np.nan])
def test_non_binary_numeric_graph_is_rejected(fmt, bad):
    g = np.zeros((2, 2, 2))
    g[0, 1, 1] = bad
    with pytest.raises(ValueError, match="0/1"):
        cv.to_format(g, fmt)
    with pytest.raises(ValueError, match="0/1"):
        cv.from_tigramite(g)


@pytest.mark.parametrize("fmt", cv.FORMATS)
def test_bool_and_object_binary_graphs_match_int(fmt):
    g = np.zeros((2, 2, 2), dtype=int)
    g[0, 1, 1] = 1
    for alt in (g.astype(bool), g.astype(float), g.astype(object)):
        assert cv.to_edges(alt).equals(cv.to_edges(g))
        cv.to_format(alt, fmt)  # every exporter takes the normalized form
    np.testing.assert_array_equal(cv.from_tigramite(g.astype(object)).cg_tig, g)


def test_networkx_and_mark_exporters_see_the_same_binary():
    g = np.zeros((2, 2, 2), dtype=float)
    g[0, 1, 1] = 1.0
    dag = cv.to_networkx(g, ["a", "b"])
    assert sorted(dag.edges()) == [("a_lag1", "b")]
    assert cv.to_tigramite(g)[0, 1, 1] == "-->"


def test_mixed_object_graph_is_rejected():
    g = np.zeros((2, 2, 2), dtype=object)
    g[0, 1, 1] = "-->"
    with pytest.raises(ValueError, match="object graph"):
        cv.to_edges(g)
