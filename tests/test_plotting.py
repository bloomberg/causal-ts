# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Smoke tests for plotting (non-interactive Agg backend)."""

import matplotlib
import pytest

matplotlib.use("Agg")

import numpy as np  # noqa: E402


def test_graphviz_layout_uses_pydot_without_unsupported_args(monkeypatch):
    # Regression test for https://github.com/bloomberg/causal-ts/issues/53.
    import networkx as nx
    import networkx.drawing.nx_agraph as nx_agraph
    import networkx.drawing.nx_pydot as nx_pydot

    from causalts.plotting._core import compute_node_positions

    graph = nx.path_graph(3)
    expected = {node: np.array([float(node), float(node) + 1]) for node in graph}
    calls = []

    def unavailable(*args, **kwargs):
        raise ImportError("pygraphviz is not installed")

    def pydot_layout(graph, prog="neato", root=None):
        calls.append((prog, root))
        return expected

    monkeypatch.setattr(nx_agraph, "graphviz_layout", unavailable)
    monkeypatch.setattr(nx_pydot, "graphviz_layout", pydot_layout)

    positions = compute_node_positions(
        graph,
        layout="neato",
        layout_kwargs={"args": "-Goverlap=false"},
        normalize=False,
    )

    assert calls == [("neato", None)]
    assert all(np.array_equal(positions[node], expected[node]) for node in graph)


def test_graphviz_layout_warns_before_auto_fallback(monkeypatch):
    # Regression test for https://github.com/bloomberg/causal-ts/issues/53.
    import networkx as nx
    import networkx.drawing.nx_agraph as nx_agraph
    import networkx.drawing.nx_pydot as nx_pydot

    from causalts.plotting import _layout_search
    from causalts.plotting._core import compute_node_positions

    graph = nx.path_graph(5)

    def unavailable(*args, **kwargs):
        raise ImportError("Graphviz backend is unavailable")

    monkeypatch.setattr(nx_agraph, "graphviz_layout", unavailable)
    monkeypatch.setattr(nx_pydot, "graphviz_layout", unavailable)
    monkeypatch.setattr(_layout_search, "_graphviz_available", lambda: False)

    with pytest.warns(
        UserWarning, match="'neato' unavailable; falling back to the 'auto'"
    ):
        positions = compute_node_positions(graph, layout="neato", normalize=False)

    assert set(positions) == set(graph)
    expected = _layout_search.auto_layout(graph, seed=0)
    for node in graph:
        assert np.allclose(positions[node], expected[node])
    # Not the old circular fallback.
    circle = nx.circular_layout(graph)
    assert not all(np.allclose(positions[v], circle[v]) for v in graph)


def test_graphviz_fallback_stays_circular_on_large_graphs(monkeypatch):
    # The 'auto' search is too slow for very large graphs; keep the circle.
    import networkx as nx
    import networkx.drawing.nx_agraph as nx_agraph
    import networkx.drawing.nx_pydot as nx_pydot

    from causalts.plotting import _core, _layout_search

    def unavailable(*args, **kwargs):
        raise ImportError("Graphviz backend is unavailable")

    monkeypatch.setattr(nx_agraph, "graphviz_layout", unavailable)
    monkeypatch.setattr(nx_pydot, "graphviz_layout", unavailable)
    monkeypatch.setattr(_layout_search, "_graphviz_available", lambda: False)
    monkeypatch.setattr(_core, "_AUTO_FALLBACK_MAX_NODES", 4)

    graph = nx.path_graph(5)
    with pytest.warns(UserWarning, match=r"circular layout \(more than 4 nodes\)"):
        positions = _core.compute_node_positions(graph, layout="neato", normalize=False)
    circle = nx.circular_layout(graph)
    for node in graph:
        assert np.allclose(positions[node], circle[node])


@pytest.mark.parametrize("fn", ["plot_graph", "compare_graphs"])
def test_graphviz_fallback_matches_explicit_auto(monkeypatch, fn):
    # Without Graphviz the default 'neato' must place nodes exactly as an
    # explicit 'auto' does, which scores the strokes as drawn.
    import matplotlib.pyplot as plt
    import networkx.drawing.nx_agraph as nx_agraph
    import networkx.drawing.nx_pydot as nx_pydot

    from causalts import plotting
    from causalts.plotting import _layout_search

    def unavailable(*args, **kwargs):
        raise ImportError("Graphviz backend is unavailable")

    monkeypatch.setattr(nx_agraph, "graphviz_layout", unavailable)
    monkeypatch.setattr(nx_pydot, "graphviz_layout", unavailable)
    monkeypatch.setattr(_layout_search, "_graphviz_available", lambda: False)

    g = np.zeros((6, 6, 3), dtype=int)
    for i, j, lag in [
        (0, 1, 0),
        (1, 2, 1),
        (2, 3, 0),
        (3, 4, 2),
        (4, 5, 1),
        (5, 0, 1),
        (0, 3, 2),
        (1, 4, 0),
        (2, 5, 1),
        (1, 2, 2),
    ]:
        g[i, j, lag] = 1
    names = [f"X{i}" for i in range(6)]

    def positions(layout):
        if fn == "plot_graph":
            out = plotting.plot_graph(
                g, var_names=names, node_layout=layout, return_pos=True
            )
        else:
            out = plotting.compare_graphs(
                g, g, var_names=names, node_layout=layout, return_pos=True
            )
        plt.close(out[0])
        return np.column_stack([out[2]["x"], out[2]["y"]])

    with pytest.warns(UserWarning, match="falling back to the 'auto' layout"):
        fallback = positions("neato")
    explicit = positions("auto")
    assert np.allclose(fallback, explicit)


def _make_graph():
    g = np.zeros((3, 3, 2), dtype=np.int8)
    g[0, 1, 1] = 1
    g[1, 2, 1] = 1
    return g


def test_plot_graph_smoke():
    from causalts.plotting import plot_graph

    g = _make_graph()
    plot_graph(g, var_names=["X", "Y", "Z"])


def test_plot_graph_var_names_wrong_length():
    from causalts.plotting._core import plot_graph

    g = _make_graph()

    with pytest.raises(ValueError, match="var_names"):
        plot_graph(g, var_names=["X", "Y"])


def test_plot_time_series_graph_var_names_wrong_length():
    from causalts.plotting import plot_time_series_graph

    g = _make_graph()
    with pytest.raises(ValueError, match=r"graph\[:2, :2\]"):
        plot_time_series_graph(g, var_names=["X", "Y"])


def test_plot_time_series_graph_smoke():
    from causalts.plotting import plot_time_series_graph

    g = _make_graph()
    plot_time_series_graph(g, var_names=["X", "Y", "Z"])


def test_plot_graph_edge_color():
    from causalts.plotting import plot_graph

    g = _make_graph()
    plot_graph(g, var_names=["X", "Y", "Z"], edge_color="steelblue")


def test_plot_graph_target_node():
    from causalts.plotting import plot_graph

    g = _make_graph()
    plot_graph(
        g,
        var_names=["X", "Y", "Z"],
        target_node="Y",
        target_in_color="blue",
        target_out_color="red",
    )


def test_plot_graph_target_node_with_val_matrix():
    from causalts.plotting import plot_graph

    g = _make_graph()
    v = np.random.default_rng(42).standard_normal(g.shape)
    plot_graph(g, val_matrix=v, var_names=["X", "Y", "Z"], target_node="Z")


def test_plot_graph_multi_target():
    from causalts.plotting import plot_graph

    g = _make_graph()
    plot_graph(
        g,
        var_names=["X", "Y", "Z"],
        target_node=["X", "Z"],
        target_node_color=["#4CAF50", "#E91E63"],
        target_in_color=["#2196F3", "#00BCD4"],
        target_out_color=["#FF9800", "#FFC107"],
        target_between_color="#9C27B0",
    )


def test_extract_subgraph_depth1():
    from causalts.utils.graph import extract_subgraph

    g = np.zeros((4, 4, 2), dtype=np.int8)
    g[0, 1, 1] = 1
    g[1, 2, 1] = 1
    g[2, 3, 1] = 1
    sub, indices, names = extract_subgraph(
        g, target="X1", depth=1, var_names=["X0", "X1", "X2", "X3"]
    )
    assert set(indices) == {0, 1, 2}
    assert names == ["X0", "X1", "X2"]
    assert sub.shape == (3, 3, 2)
    assert sub[0, 1, 1] == 1
    assert sub[1, 2, 1] == 1


def test_extract_subgraph_parents_only():
    from causalts.utils.graph import extract_subgraph

    g = np.zeros((4, 4, 2), dtype=np.int8)
    g[0, 2, 1] = 1
    g[1, 2, 1] = 1
    g[2, 3, 1] = 1
    sub, indices, _ = extract_subgraph(g, target=2, depth=1, direction="parents")
    assert set(indices) == {0, 1, 2}


@pytest.mark.parametrize("mirror", ["<--", "<-o"])
def test_extract_subgraph_string_graph_follows_lag0_direction(mirror):
    from causalts.utils.graph import extract_subgraph

    # 0 -> 1 at lag 0, stored with its mirror at [1, 0, 0]; 2 -> 0 at lag 1.
    g = np.full((3, 3, 2), "", dtype="<U3")
    g[0, 1, 0], g[1, 0, 0] = "-->", mirror
    g[2, 0, 1] = "-->"

    _, parents, _ = extract_subgraph(g, target=0, direction="parents")
    _, children, _ = extract_subgraph(g, target=0, direction="children")
    _, both, _ = extract_subgraph(g, target=0)
    assert parents == [0, 2]
    assert children == [0, 1]
    assert both == [0, 1, 2]

    _, parents_of_1, _ = extract_subgraph(g, target=1, direction="parents")
    _, children_of_1, _ = extract_subgraph(g, target=1, direction="children")
    assert parents_of_1 == [0, 1]
    assert children_of_1 == [1]


def test_compare_graphs_smoke():
    from causalts.plotting import compare_graphs

    g = _make_graph()
    g2 = g.copy()
    g2[2, 0, 1] = 1
    compare_graphs(g, g2, var_names=["X", "Y", "Z"])


def _marks(edges, d=3, n_lags=2):
    """Tigramite edge-mark graph: lag-0 links are written with their mirror."""
    marks = np.full((d, d, n_lags), "", dtype="<U3")
    for i, j, tau in edges:
        marks[i, j, tau] = "-->"
        if tau == 0:
            marks[j, i, 0] = "<--"
    return marks


def _mark_graph(marks, d=2, n_lags=1):
    """Tigramite edge-mark graph from explicit ``(i, j, tau, mark)`` entries."""
    graph = np.full((d, d, n_lags), "", dtype="<U3")
    for i, j, tau, mark in marks:
        graph[i, j, tau] = mark
    return graph


def _oo_pair(mark="o-o", d=2, n_lags=1):
    """A lag-0 symmetric pair, as PCMCI+ stores an unoriented adjacency."""
    return _mark_graph([(0, 1, 0, mark), (1, 0, 0, mark)], d=d, n_lags=n_lags)


def _visible_arrow_colors(ax):
    """Edge colours of visible arrows/lines, ignoring label midpoint markers."""
    from matplotlib.patches import FancyArrowPatch

    return [
        a.get_edgecolor()
        for a in ax.get_children()
        if isinstance(a, FancyArrowPatch) and a.get_edgecolor()[3] > 0
    ]


def test_plot_lag_metrics_string_graph_mirror_is_not_an_edge():
    from causalts.plotting import plot_lag_metrics

    edges = [(0, 1, 0), (2, 1, 1)]
    binary = np.zeros((3, 3, 2), dtype=np.int8)
    for i, j, tau in edges:
        binary[i, j, tau] = 1

    _, ax = plot_lag_metrics(binary, _marks(edges))
    # Rows: Precision, Recall, F1; columns: lag 0, lag 1.
    np.testing.assert_allclose(ax.images[0].get_array(), np.ones((3, 2)))


def test_compare_graphs_string_graph_reversed_lag0_edge_is_not_tp():
    from matplotlib.colors import to_rgba
    from matplotlib.patches import FancyArrowPatch

    from causalts.plotting import compare_graphs

    _, ax = compare_graphs(_marks([(0, 1, 0)]), _marks([(1, 0, 0)]), tp_color="#00ff00")
    arrows = [a for a in ax.get_children() if isinstance(a, FancyArrowPatch)]
    assert arrows
    assert not any(a.get_facecolor() == to_rgba("#00ff00") for a in arrows)


@pytest.mark.parametrize("mirror", ["<--", "<-o"])
def test_plot_lag_metrics_one_sided_lag0_mirror_is_reversed_edge(mirror):
    import matplotlib.pyplot as plt

    from causalts.plotting import plot_lag_metrics

    # Only the mirror half of 1 -> 0 is stored, at [0, 1, 0]: still the edge 1 -> 0.
    gt = np.zeros((2, 2, 1), dtype=np.int8)
    gt[1, 0, 0] = 1
    marks = np.full((2, 2, 1), "", dtype="<U3")
    marks[0, 1, 0] = mirror

    _, ax = plot_lag_metrics(gt, marks)
    np.testing.assert_allclose(ax.images[0].get_array(), np.ones((3, 1)))
    plt.close("all")


@pytest.mark.parametrize("n_lags", [1, 3])
@pytest.mark.parametrize("as_marks", [False, True])
def test_compare_functions_single_variable_graph(n_lags, as_marks):
    import matplotlib.pyplot as plt

    from causalts.plotting import (
        compare_graphs,
        plot_lag_metrics,
        plot_pvalue_distribution,
    )

    # A (1, 1, n_lags) graph must not be squeezed down to 1-D or 0-D.
    if as_marks:
        g = np.full((1, 1, n_lags), "", dtype="<U3")
        g[0, 0, n_lags - 1] = "-->"
    else:
        g = np.zeros((1, 1, n_lags), dtype=np.int8)
        g[0, 0, n_lags - 1] = 1
    pvals = np.full((1, 1, n_lags), 0.5)

    compare_graphs(g, g)
    _, ax = plot_lag_metrics(g, g)
    assert ax.images[0].get_array().shape == (3, n_lags)
    plot_pvalue_distribution(pvals, g, graph_discovered=g)
    plt.close("all")


@pytest.mark.parametrize("tau", [0, 1])
def test_plot_lag_metrics_latent_mark_is_not_an_edge(tau):
    import matplotlib.pyplot as plt

    from causalts.plotting import plot_lag_metrics

    # "<->" asserts there is no direct edge, so it is a false negative here,
    # not a true positive plus a false positive.
    gt = np.zeros((2, 2, 2), dtype=np.int8)
    gt[0, 1, tau] = 1
    disc = np.full((2, 2, 2), "", dtype="<U3")
    disc[0, 1, tau] = "<->"
    if tau == 0:
        disc[1, 0, 0] = "<->"

    _, ax = plot_lag_metrics(gt, disc, metrics=["TP", "FP", "FN"])
    np.testing.assert_array_equal(ax.images[0].get_array()[:, tau], [0, 0, 1])
    plt.close("all")


def test_compare_functions_read_object_dtype_marks():
    import matplotlib.pyplot as plt

    from causalts.plotting import compare_graphs, plot_lag_metrics

    # Marks loaded from a DataFrame or CSV arrive as object arrays.
    gt = np.full((2, 2, 1), "", dtype=object)
    gt[0, 1, 0], gt[1, 0, 0] = "-->", "<--"
    disc = np.full((2, 2, 1), "", dtype=object)
    disc[0, 1, 0] = disc[1, 0, 0] = "<->"
    _, ax = plot_lag_metrics(gt, disc, metrics=["TP", "FP", "FN"])
    np.testing.assert_array_equal(ax.images[0].get_array()[:, 0], [0, 0, 1])
    bad = gt.copy()
    bad[0, 1, 0] = bad[1, 0, 0] = "o-o"
    with pytest.raises(ValueError, match="must be a DAG"):
        compare_graphs(bad, disc)
    plt.close("all")


@pytest.mark.parametrize("mark", ["o-o", "x-x", "<->", "o->", "<-o", "->"])
def test_compare_functions_reject_non_dag_ground_truth(mark):
    from causalts.plotting import (
        compare_graphs,
        plot_lag_metrics,
        plot_pvalue_distribution,
    )

    gt = np.full((2, 2, 1), "", dtype="<U3")
    gt[0, 1, 0] = gt[1, 0, 0] = mark
    disc = np.zeros((2, 2, 1), dtype=np.int8)
    pvals = np.full((2, 2, 1), 0.5)

    with pytest.raises(ValueError, match="must be a DAG"):
        compare_graphs(gt, disc)
    with pytest.raises(ValueError, match="must be a DAG"):
        plot_lag_metrics(gt, disc)
    with pytest.raises(ValueError, match="must be a DAG"):
        plot_pvalue_distribution(pvals, gt)


@pytest.mark.parametrize(
    "policy, expected",
    [
        # Directed TP/FP/FN, then adjacency TP/FP/FN.
        ("bidirected", [1, 1, 0, 1, 0, 0]),
        ("drop", [0, 0, 1, 0, 0, 1]),
        # The pair is found but not oriented: directed FN, adjacency TP.
        ("adjacency", [0, 0, 1, 1, 0, 0]),
    ],
)
def test_plot_lag_metrics_oo_policies(policy, expected):
    import matplotlib.pyplot as plt

    from causalts.plotting import plot_lag_metrics

    gt = np.zeros((2, 2, 1), dtype=np.int8)
    gt[0, 1, 0] = 1

    _, ax = plot_lag_metrics(
        gt,
        _oo_pair(),
        metrics=[
            "TP",
            "FP",
            "FN",
            "Adjacency TP",
            "Adjacency FP",
            "Adjacency FN",
        ],
        undirected=policy,
    )
    np.testing.assert_array_equal(ax.images[0].get_array()[:, 0], expected)
    plt.close("all")


def test_plot_lag_metrics_adjacency_rows_are_added_by_default():
    import matplotlib.pyplot as plt

    from causalts.plotting import plot_lag_metrics

    gt = np.zeros((2, 2, 1), dtype=np.int8)
    gt[0, 1, 0] = 1

    _, ax = plot_lag_metrics(gt, _oo_pair(), undirected="adjacency")
    data = ax.images[0].get_array()
    # Precision, Recall, F1, Adjacency Precision, Adjacency Recall, Adjacency F1.
    assert data.shape == (6, 1)
    np.testing.assert_allclose(data[:3, 0], np.zeros(3))
    np.testing.assert_allclose(data[3:, 0], np.ones(3))
    plt.close("all")


def test_plot_lag_metrics_spurious_adjacency_is_fp():
    import matplotlib.pyplot as plt

    from causalts.plotting import plot_lag_metrics

    gt = np.zeros((2, 2, 1), dtype=np.int8)
    _, ax = plot_lag_metrics(
        gt,
        _oo_pair(),
        metrics=["Adjacency TP", "Adjacency FP", "Adjacency FN"],
        undirected="adjacency",
    )
    np.testing.assert_array_equal(ax.images[0].get_array()[:, 0], [0, 1, 0])
    plt.close("all")


@pytest.mark.parametrize(
    "mark, parameter", [("o-o", "undirected"), ("x-x", "conflict")]
)
def test_plot_lag_metrics_adjacency_policy_per_mark(mark, parameter):
    import matplotlib.pyplot as plt

    from causalts.plotting import plot_lag_metrics

    gt = np.zeros((2, 2, 1), dtype=np.int8)
    gt[0, 1, 0] = 1

    _, ax = plot_lag_metrics(
        gt,
        _oo_pair(mark),
        metrics=[
            "TP",
            "FP",
            "FN",
            "Adjacency TP",
            "Adjacency FP",
            "Adjacency FN",
        ],
        **{parameter: "adjacency"},
    )
    np.testing.assert_array_equal(ax.images[0].get_array()[:, 0], [0, 0, 1, 1, 0, 0])
    plt.close("all")


@pytest.mark.parametrize("policy", ["drop", "bidirected", "adjacency"])
def test_plot_lag_metrics_latent_mark_dropped_under_all_policies(policy):
    import matplotlib.pyplot as plt

    from causalts.plotting import plot_lag_metrics

    gt = np.zeros((2, 2, 1), dtype=np.int8)
    gt[0, 1, 0] = 1

    _, ax = plot_lag_metrics(
        gt,
        _oo_pair("<->"),
        metrics=["TP", "FP", "FN"],
        undirected=policy,
        conflict=policy,
    )
    np.testing.assert_array_equal(ax.images[0].get_array()[:, 0], [0, 0, 1])
    plt.close("all")


@pytest.mark.parametrize("true_cell", [(0, 1), (1, 0)])
def test_plot_lag_metrics_lagged_oo_is_scored_at_its_own_cell(true_cell):
    import matplotlib.pyplot as plt

    from causalts.plotting import plot_lag_metrics

    # At lag >= 1 the reverse cell is a different temporal link, so an
    # unoriented o-o at [0, 1, 1] only matches a true edge at that same cell.
    gt = np.zeros((2, 2, 2), dtype=np.int8)
    gt[true_cell[0], true_cell[1], 1] = 1
    disc = _mark_graph([(0, 1, 1, "o-o")], n_lags=2)

    _, ax = plot_lag_metrics(
        gt,
        disc,
        metrics=["TP", "FP", "FN", "Adjacency TP", "Adjacency FP", "Adjacency FN"],
        undirected="adjacency",
    )
    expected = [0, 0, 1, 0, 1, 1] if true_cell == (1, 0) else [0, 0, 1, 1, 0, 0]
    np.testing.assert_array_equal(ax.images[0].get_array()[:, 1], expected)
    plt.close("all")


@pytest.mark.parametrize(
    "policy, expected",
    [
        # TP, FP, FN, adjacency line.
        ("bidirected", {"TP": 1, "FP": 1, "FN": 0, "adjacency": 0}),
        ("drop", {"TP": 0, "FP": 0, "FN": 1, "adjacency": 0}),
        ("adjacency", {"TP": 0, "FP": 0, "FN": 0, "adjacency": 1}),
    ],
)
def test_compare_graphs_oo_policies(policy, expected):
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgba

    from causalts.plotting import compare_graphs

    gt = np.zeros((2, 2, 1), dtype=np.int8)
    gt[0, 1, 0] = 1
    colors = {
        "TP": to_rgba("#00ff00"),
        "FP": to_rgba("#ff8800"),
        "FN": to_rgba("#ff0000"),
        "adjacency": to_rgba("#123456"),
    }

    _, ax = compare_graphs(
        gt,
        _oo_pair(),
        undirected=policy,
        tp_color="#00ff00",
        fp_color="#ff8800",
        fn_color="#ff0000",
        adjacency_color="#123456",
    )
    visible = _visible_arrow_colors(ax)
    for name, color in colors.items():
        assert visible.count(color) == expected[name], name
    plt.close("all")


def test_compare_graphs_adjacency_is_drawn_without_arrowhead():
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgba
    from matplotlib.patches import FancyArrowPatch

    from causalts.plotting import compare_graphs

    gt = np.zeros((2, 2, 1), dtype=np.int8)
    gt[0, 1, 0] = 1

    _, ax = compare_graphs(
        gt, _oo_pair(), undirected="adjacency", adjacency_color="#123456"
    )
    adjacency = [
        a
        for a in ax.get_children()
        if isinstance(a, FancyArrowPatch)
        and a.get_edgecolor() == to_rgba("#123456")
        and a.get_edgecolor()[3] > 0
    ]
    assert adjacency
    assert all(type(a.get_arrowstyle()).__name__ == "Curve" for a in adjacency)
    plt.close("all")


@pytest.mark.parametrize("truth", [True, False])
def test_compare_graphs_adjacency_skips_lagged_self_links(truth):
    """A lagged o-o self-link is not drawn, as directed self-links are not."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch

    from causalts.plotting import compare_graphs

    gt = np.zeros((2, 2, 2), dtype=np.int8)
    if truth:
        gt[0, 0, 1] = 1
    disc = _mark_graph([(0, 0, 1, "o-o")], d=2, n_lags=2)
    _, ax = compare_graphs(gt, disc, undirected="adjacency")
    curves = [
        a
        for a in ax.get_children()
        if isinstance(a, FancyArrowPatch)
        and type(a.get_arrowstyle()).__name__ == "Curve"
    ]
    assert curves == []
    plt.close("all")


@pytest.mark.parametrize(
    "mark, parameter", [("o-o", "undirected"), ("x-x", "conflict")]
)
@pytest.mark.parametrize("truth", [True, False])
def test_compare_graphs_adjacency_lines_are_visible(mark, parameter, truth):
    """Hiding the adjacency line must change the rendered image."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch

    from causalts.plotting import compare_graphs

    gt = np.zeros((2, 2, 1), dtype=np.int8)
    if truth:
        gt[0, 1, 0] = 1  # correct adjacency, else spurious
    fig, ax = compare_graphs(gt, _oo_pair(mark), **{parameter: "adjacency"})
    lines = [
        a
        for a in ax.get_children()
        if isinstance(a, FancyArrowPatch)
        and type(a.get_arrowstyle()).__name__ == "Curve"
    ]
    assert lines

    def pixels():
        fig.canvas.draw()
        return np.asarray(fig.canvas.buffer_rgba()).copy()

    shown = pixels()
    for a in lines:
        a.set_visible(False)
    assert (shown != pixels()).any()
    plt.close("all")


@pytest.mark.parametrize(
    "policy, true_count, false_count",
    # A lag-0 adjacency claim contributes one p-value, not one per cell.
    [("bidirected", 1, 1), ("drop", 0, 0), ("adjacency", 1, 0)],
)
def test_plot_pvalue_distribution_oo_policies(policy, true_count, false_count):
    import matplotlib.pyplot as plt

    from causalts.plotting import plot_pvalue_distribution

    gt = np.zeros((2, 2, 1), dtype=np.int8)
    gt[0, 1, 0] = 1
    pvals = np.full((2, 2, 1), 0.5)

    _, ax = plot_pvalue_distribution(
        pvals, gt, graph_discovered=_oo_pair(), undirected=policy
    )
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert f"TP (n={true_count})" in labels
    assert f"FP (n={false_count})" in labels
    plt.close("all")


@pytest.mark.parametrize("cause, effect", [(0, 1), (1, 0)])
def test_plot_pvalue_distribution_adjacency_uses_the_true_cell(cause, effect):
    import matplotlib.pyplot as plt

    from causalts.plotting import plot_pvalue_distribution

    gt = np.zeros((2, 2, 1), dtype=np.int8)
    gt[cause, effect, 0] = 1
    pvals = np.full((2, 2, 1), 0.9)
    pvals[cause, effect, 0] = 0.01

    _, ax = plot_pvalue_distribution(
        pvals, gt, graph_discovered=_oo_pair(), undirected="adjacency"
    )
    tp = [p for p in ax.patches if p.get_height() > 0 and p.get_x() < 0.5]
    assert sum(p.get_height() for p in tp) > 0
    assert not [p for p in ax.patches if p.get_height() > 0 and p.get_x() > 0.5]
    plt.close("all")


def test_plot_pvalue_distribution_adjacency_falls_back_to_tested_mirror():
    import matplotlib.pyplot as plt

    from causalts.plotting import plot_pvalue_distribution

    gt = np.zeros((2, 2, 1), dtype=np.int8)
    gt[0, 1, 0] = 1
    pvals = np.full((2, 2, 1), np.nan)
    pvals[1, 0, 0] = 0.01

    _, ax = plot_pvalue_distribution(
        pvals, gt, graph_discovered=_oo_pair(), undirected="adjacency"
    )
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert "TP (n=1)" in labels
    plt.close("all")


def test_compare_graphs_adjacency_with_zero_curvature_terminates():
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch

    from causalts.plotting import compare_graphs

    # A lagged directed edge and a lag-0 adjacency on the same pair need two
    # strokes; with curved_radius=0 the second must still get its own radius.
    gt = np.zeros((2, 2, 2), dtype=np.int8)
    gt[0, 1, 0] = 1
    disc = _mark_graph([(0, 1, 0, "o-o"), (0, 1, 1, "-->")], n_lags=2)

    _, ax = compare_graphs(gt, disc, undirected="adjacency", curved_radius=0)
    rads = {
        a.get_connectionstyle().rad
        for a in ax.get_children()
        if isinstance(a, FancyArrowPatch)
    }
    assert len(rads) >= 2
    plt.close("all")


@pytest.mark.parametrize("curved_radius", [0.2, 0.0])
def test_compare_graphs_strokes_on_one_pair_take_distinct_arcs(curved_radius):
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch

    from causalts.plotting import compare_graphs

    gt = np.zeros((2, 2, 2), dtype=np.int8)
    gt[0, 1, 0] = 1
    disc = _mark_graph([(0, 1, 0, "o-o"), (0, 1, 1, "-->"), (1, 0, 1, "-->")], n_lags=2)

    _, ax = compare_graphs(
        gt, disc, undirected="adjacency", curved_radius=curved_radius
    )
    arcs = []
    for a in ax.get_children():
        if isinstance(a, FancyArrowPatch):
            (xa, ya), (xb, yb) = a._posA_posB
            rad = a.get_connectionstyle().rad
            # arc3 radius is relative to travel direction; normalise it.
            arcs.append(round(rad if (xa, ya) < (xb, yb) else -rad, 6))
    # Two directed arrows and one adjacency line: three physical arcs.
    assert len(set(arcs)) == 3
    plt.close("all")


def test_plot_lag_metrics_adjacency_rows_do_not_depend_on_the_graph():
    import matplotlib.pyplot as plt

    from causalts.plotting import plot_lag_metrics

    gt = np.zeros((2, 2, 1), dtype=np.int8)
    gt[0, 1, 0] = 1
    directed_only = _mark_graph([(0, 1, 0, "-->")])

    _, ax = plot_lag_metrics(gt, directed_only, undirected="adjacency")
    assert ax.images[0].get_array().shape[0] == 6
    plt.close("all")


def _self_loop_graphs():
    gt = np.zeros((2, 2, 3), dtype=np.int8)
    gt[0, 1, 0] = 1
    gt[0, 0, 1] = 1  # missed
    gt[1, 1, 1] = 1  # found
    disc = _mark_graph([(0, 1, 0, "-->"), (1, 1, 1, "-->"), (1, 1, 2, "-->")], n_lags=3)
    return gt, disc


def test_compare_graphs_self_loops_off_by_default():
    import matplotlib.pyplot as plt

    from causalts.plotting import compare_graphs

    gt, disc = _self_loop_graphs()
    _, ax = compare_graphs(gt, disc)
    assert not _loop_patches(ax)
    plt.close("all")


def _loop_patches(ax):
    return [a for a in ax.get_children() if a.get_gid() == "self-loop"]


def test_compare_graphs_self_loops_colour_and_label_by_status():
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt

    from causalts.plotting import compare_graphs

    gt, disc = _self_loop_graphs()
    _, ax = compare_graphs(gt, disc, show_self_loops=True, node_layout="circular")
    colours = sorted(mcolors.to_hex(a.get_edgecolor()) for a in _loop_patches(ax))
    # Missed X(t-1) -> X(t) and the found / spurious Y self-links.
    assert colours == sorted([mcolors.to_hex("red"), mcolors.to_hex("green")])
    texts = {t.get_text() for t in ax.texts}
    assert {"1", "1\u2713,2\u2717"} <= texts
    plt.close("all")


def test_compare_graphs_self_loop_points_away_from_the_edges():
    import matplotlib.pyplot as plt

    from causalts.plotting import compare_graphs

    gt = np.zeros((2, 2, 2), dtype=np.int8)
    gt[0, 1, 0] = 1
    gt[0, 0, 1] = 1
    node_pos = {"x": np.array([0.0, 1.0]), "y": np.array([0.0, 0.0])}
    _, ax = compare_graphs(
        gt, gt, show_self_loops=True, node_pos=node_pos, show_legend=False
    )
    labels = [t for t in ax.texts if t.get_text() == "1"]
    # The 0 -> 1 edge goes right, so node 0's loop label sits to its left.
    assert any(t.get_position()[0] < 0 for t in labels)
    plt.close("all")


def test_compare_graphs_adjacency_self_loop_has_no_arrowhead():
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt

    from causalts.plotting import compare_graphs

    gt = np.zeros((2, 2, 2), dtype=np.int8)
    gt[0, 0, 1] = 1
    disc = _mark_graph([(0, 0, 1, "o-o")], n_lags=2)
    _, ax = compare_graphs(gt, disc, undirected="adjacency", show_self_loops=True)
    loops = _loop_patches(ax)
    assert len(loops) == 1
    assert type(loops[0].get_arrowstyle()).__name__ == "Curve"
    assert mcolors.to_hex(loops[0].get_edgecolor()) == mcolors.to_hex("tab:blue")
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert "Adjacency (correct, unoriented)" in labels
    plt.close("all")


def test_compare_graphs_self_loop_avoids_curved_edges():
    from causalts.plotting.compare import _self_loop_angle

    # Six edges from node 0, evenly spaced: every chord gap is 60 degrees,
    # but the arcs leave rotated by the curvature, so the free gap moves.
    angles = np.deg2rad(np.arange(6) * 60)
    pos = {
        0: (0.0, 0.0),
        **{k + 1: (np.cos(a), np.sin(a)) for k, a in enumerate(angles)},
    }
    edges = [(0, k, 0.2) for k in range(1, 7)]
    centre, _ = _self_loop_angle(0, pos, edges)
    tangents = []
    for _, k, rad in edges:
        xb, yb = pos[k]
        tangents.append(np.arctan2(-rad * xb + yb / 2, xb / 2 + rad * yb))
    gap = min(abs(np.angle(np.exp(1j * (centre - t)))) for t in tangents)
    assert np.isclose(gap, np.deg2rad(30))


def test_compare_graphs_legend_below_fits_in_the_figure():
    import matplotlib.pyplot as plt

    from causalts.plotting import compare_graphs

    gt = np.zeros((3, 3, 1), dtype=np.int8)
    gt[0, 1, 0] = gt[1, 2, 0] = 1
    fig, ax = compare_graphs(
        gt, gt, legend_loc="below", node_layout="circular", figsize=(4, 3)
    )
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    legend_box = ax.get_legend().get_window_extent(renderer)
    assert legend_box.y1 <= ax.get_window_extent(renderer).y0 + 1
    assert legend_box.y0 >= 0
    plt.close("all")


def test_compare_graphs_legend_below_clears_a_bulging_edge():
    import matplotlib.pyplot as plt

    from causalts.plotting import compare_graphs

    gt = np.zeros((2, 2, 1), dtype=np.int8)
    gt[1, 0, 0] = 1
    fig, ax = compare_graphs(gt, gt, node_layout="circular", legend_loc="below")
    _assert_edges_clear_legend(fig, ax)
    plt.close("all")

    # A sloped, strongly curved edge whose lowest point is off its midpoint.
    gt = np.zeros((2, 2, 1), dtype=np.int8)
    gt[0, 1, 0] = 1
    node_pos = {"x": np.array([0.0, 2.0]), "y": np.array([0.0, 1.7])}
    fig, ax = compare_graphs(
        gt, gt, node_pos=node_pos, curved_radius=1, figsize=(6, 6), legend_loc="below"
    )
    _assert_edges_clear_legend(fig, ax)
    plt.close("all")


def _assert_edges_clear_legend(fig, ax):
    from matplotlib.patches import FancyArrowPatch

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    legend_top = ax.get_legend().get_window_extent(renderer).y1
    for a in ax.get_children():
        if isinstance(a, FancyArrowPatch) and a.get_alpha() != 0:
            assert a.get_window_extent(renderer).y0 >= legend_top - 1


@pytest.mark.parametrize(
    "kwargs, expected", [({}, 1.2), ({"self_loop_linewidth": 1.5}, 1.5)]
)
def test_compare_graphs_self_loop_linewidth(kwargs, expected):
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt

    from causalts.plotting import compare_graphs

    gt, disc = _self_loop_graphs()
    _, ax = compare_graphs(gt, disc, show_self_loops=True, **kwargs)
    widths = {
        mcolors.to_hex(a.get_edgecolor()): a.get_linewidth() for a in _loop_patches(ax)
    }
    # Default arrow_linewidth=3: loops use the FN width, 0.4 * 3 = 1.2.
    assert widths[mcolors.to_hex("green")] == pytest.approx(expected)
    assert widths[mcolors.to_hex("red")] == pytest.approx(min(1.2, expected))
    plt.close("all")


def test_compare_graphs_self_loops_with_zero_edge_width():
    import matplotlib.pyplot as plt

    from causalts.plotting import compare_graphs

    gt, disc = _self_loop_graphs()
    _, ax = compare_graphs(
        gt, disc, show_self_loops=True, arrow_linewidth=0, self_loop_linewidth=2
    )
    assert _loop_patches(ax)
    plt.close("all")


@pytest.mark.parametrize("show_self_loops", [False, True])
def test_compare_graphs_default_limits_depend_on_nodes_only(show_self_loops):
    import matplotlib.pyplot as plt

    from causalts.plotting import compare_graphs

    # Panels sharing node_pos must share their framing, whatever edges they draw.
    node_pos = {"x": np.array([0.0, 1.0, 0.5]), "y": np.array([0.0, 0.0, 0.8])}
    sparse = np.zeros((3, 3, 1), dtype=np.int8)
    sparse[0, 2, 0] = 1
    dense = sparse.copy()
    dense[0, 1, 0] = dense[1, 0, 0] = 1
    dense = np.concatenate([dense, np.zeros_like(dense)], axis=2)
    dense[0, 0, 1] = dense[2, 2, 1] = 1  # self-loops only in this panel
    sparse = np.concatenate([sparse, np.zeros_like(sparse)], axis=2)
    limits = []
    for graph in (sparse, dense):
        fig, ax = compare_graphs(
            sparse,
            graph,
            node_pos=node_pos,
            curved_radius=0.5,
            show_self_loops=show_self_loops,
        )
        fig.canvas.draw()
        limits.append((ax.get_xlim(), ax.get_ylim()))
        plt.close("all")
    np.testing.assert_allclose(limits[0], limits[1])


def test_compare_graphs_legend_below_fits_a_narrow_figure():
    import matplotlib.pyplot as plt

    from causalts.plotting import compare_graphs

    # An adjacency entry makes the legend wide; a 4-inch figure cannot hold
    # two columns, so it must stack them rather than clip.
    gt = np.zeros((2, 2, 1), dtype=np.int8)
    gt[0, 1, 0] = 1
    fig, ax = compare_graphs(
        gt,
        _oo_pair(),
        undirected="adjacency",
        legend_loc="below",
        figsize=(4, 3),
        legend_fontsize=10,
    )
    fig.canvas.draw()
    box = ax.get_legend().get_window_extent(fig.canvas.get_renderer())
    assert box.x0 >= 0 and box.x1 <= fig.bbox.width
    assert box.y0 >= 0
    plt.close("all")


@pytest.mark.parametrize("backend", ["pdf", "svg"])
def test_compare_graphs_legend_below_on_vector_backends(backend, tmp_path):
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure

    from causalts.plotting import compare_graphs

    gt, disc = _self_loop_graphs()
    fig = Figure()
    if backend == "pdf":
        from matplotlib.backends.backend_pdf import FigureCanvasPdf as Canvas
    else:
        from matplotlib.backends.backend_svg import FigureCanvasSVG as Canvas
    Canvas(fig)
    ax = fig.add_subplot(111)
    compare_graphs(gt, disc, legend_loc="below", fig_ax=(fig, ax))
    fig.savefig(tmp_path / f"out.{backend}")
    plt.close("all")


def test_compare_graphs_legend_below_fits_each_panel():
    import matplotlib.pyplot as plt

    from causalts.plotting import compare_graphs

    gt = np.zeros((2, 2, 1), dtype=np.int8)
    gt[0, 1, 0] = 1
    fig, axes = plt.subplots(1, 2, figsize=(8, 3))
    for ax in axes:
        compare_graphs(
            gt,
            _oo_pair(),
            undirected="adjacency",
            legend_loc="below",
            legend_fontsize=10,
            fig_ax=(fig, ax),
        )
    fig.canvas.draw()
    left, right = (ax.get_legend().get_window_extent() for ax in axes)
    assert left.x1 <= right.x0
    plt.close("all")


@pytest.mark.parametrize("legend_loc", ["below", "bottom"])
@pytest.mark.parametrize("figsize", [(12, 3), (10, 2), (4, 3), (3, 6)])
def test_compare_graphs_legend_below_stays_on_the_canvas(figsize, legend_loc):
    import matplotlib.pyplot as plt

    from causalts.plotting import compare_graphs

    gt = np.zeros((2, 2, 1), dtype=np.int8)
    gt[0, 1, 0] = 1
    fig, ax = compare_graphs(
        gt, gt, node_layout="circular", figsize=figsize, legend_loc=legend_loc
    )
    fig.canvas.draw()
    box = ax.get_legend().get_window_extent()
    assert box.y0 >= 0 and box.x0 >= 0 and box.x1 <= fig.bbox.width
    plt.close("all")


def _plot_graph_with_self_links():
    graph = np.full((3, 3, 3), "", dtype="<U3")
    graph[0, 1, 1] = "-->"
    graph[1, 2, 0], graph[2, 1, 0] = "-->", "<--"
    graph[0, 0, 1] = graph[0, 0, 2] = "-->"  # node 0: lags 1 and 2
    graph[2, 2, 1] = "-->"
    val = np.zeros(graph.shape)
    val[graph != ""] = 0.5
    val[0, 0, 2] = 0.9
    return graph, val


def test_plot_graph_self_loops_off_by_default():
    import matplotlib.pyplot as plt

    from causalts.plotting import plot_graph

    graph, val = _plot_graph_with_self_links()
    fig, ax = plot_graph(graph=graph, val_matrix=val)
    assert not _loop_patches(ax)
    plt.close("all")


def test_plot_graph_self_loops():
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt

    from causalts.plotting import plot_graph

    graph, val = _plot_graph_with_self_links()
    fig, ax = plot_graph(
        graph=graph, val_matrix=val, show_self_loops=True, arrow_linewidth=3
    )
    loops = _loop_patches(ax)
    assert len(loops) == 2  # nodes 0 and 2
    assert all(a.get_linewidth() == pytest.approx(1.2) for a in loops)
    texts = {t.get_text() for t in ax.texts}
    assert {"2,1", "1"} <= texts  # strongest lag first, as link labels
    # coloured with the link colour map at the strongest lag (0.9 vs 0.5)
    colours = {mcolors.to_hex(a.get_edgecolor()) for a in loops}
    assert len(colours) == 2
    plt.close("all")


def test_plot_graph_self_loop_linewidth():
    import matplotlib.pyplot as plt

    from causalts.plotting import plot_graph

    graph, val = _plot_graph_with_self_links()
    fig, ax = plot_graph(
        graph=graph, val_matrix=val, show_self_loops=True, self_loop_linewidth=2.5
    )
    assert all(a.get_linewidth() == 2.5 for a in _loop_patches(ax))
    plt.close("all")


def test_plot_graph_self_loop_on_a_single_node():
    import matplotlib.pyplot as plt

    from causalts.plotting import plot_graph

    graph = np.full((1, 1, 3), "", dtype="<U3")
    graph[0, 0, 1] = "-->"
    val = np.zeros(graph.shape)
    val[0, 0, 1] = 0.7
    fig, ax = plot_graph(graph=graph, val_matrix=val, show_self_loops=True)
    assert len(_loop_patches(ax)) == 1
    plt.close("all")


def test_plot_graph_self_loops_join_the_link_colour_scale():
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt

    from causalts.plotting import plot_graph

    # cross-links 0.1-0.2, loops 0.8 and 0.9: loops must not share a colour
    graph = np.full((3, 3, 2), "", dtype="<U3")
    graph[0, 1, 1], graph[1, 2, 1] = "-->", "-->"
    graph[0, 0, 1] = graph[2, 2, 1] = "-->"
    val = np.zeros(graph.shape)
    val[0, 1, 1], val[1, 2, 1], val[0, 0, 1], val[2, 2, 1] = 0.1, 0.2, 0.8, 0.9
    fig, ax = plot_graph(
        graph=graph,
        val_matrix=val,
        show_self_loops=True,
        vmin_edges=None,
        vmax_edges=None,
    )
    assert len({mcolors.to_hex(a.get_edgecolor()) for a in _loop_patches(ax)}) == 2
    plt.close("all")


def test_plot_graph_self_loop_labels_use_lag_array():
    import matplotlib.pyplot as plt

    from causalts.plotting import plot_graph

    graph, val = _plot_graph_with_self_links()
    fig, ax = plot_graph(
        graph=graph, val_matrix=val, show_self_loops=True, lag_array=[0, 10, 20]
    )
    texts = {t.get_text() for t in ax.texts}
    assert "20,10" in texts
    plt.close("all")


def test_plot_graph_self_loops_follow_the_node_transform():
    import matplotlib.pyplot as plt

    from causalts.plotting import plot_graph

    graph, val = _plot_graph_with_self_links()
    fig, ax = plt.subplots()
    node_pos = {
        "x": np.array([0.2, 0.5, 0.8]),
        "y": np.array([0.5, 0.8, 0.5]),
        "transform": ax.transAxes,
    }
    plot_graph(
        graph=graph,
        val_matrix=val,
        show_self_loops=True,
        node_pos=node_pos,
        fig_ax=(fig, ax),
    )
    assert all(a.get_transform() == ax.transAxes for a in _loop_patches(ax))
    plt.close("all")


def test_plot_graph_self_loop_ties_list_the_higher_lag_first():
    import matplotlib.pyplot as plt

    from causalts.plotting import plot_graph

    graph = np.full((2, 2, 3), "", dtype="<U3")
    graph[0, 1, 1] = graph[0, 0, 1] = graph[0, 0, 2] = "-->"
    _, ax = plot_graph(graph=graph, show_self_loops=True)  # all values tie
    assert "2,1" in {t.get_text() for t in ax.texts}
    plt.close("all")


def test_plot_graph_spurious_self_loop_is_grey():
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt

    from causalts.plotting import plot_graph

    graph, val = _plot_graph_with_self_links()
    attribute = np.full(graph.shape, "", dtype=object)
    attribute[0, 0, 2] = "spurious"  # the strongest lag of node 0
    _, ax = plot_graph(
        graph=graph, val_matrix=val, show_self_loops=True, link_attribute=attribute
    )
    colours = {mcolors.to_hex(a.get_edgecolor()) for a in _loop_patches(ax)}
    assert mcolors.to_hex("grey") in colours
    plt.close("all")


@pytest.mark.parametrize("self_links", [False, True])
def test_plot_graph_without_cross_links_and_a_val_matrix(self_links):
    import matplotlib.pyplot as plt

    from causalts.plotting import plot_graph, plot_time_series_graph

    graph = np.full((3, 3, 2), "", dtype="<U3")
    if self_links:
        graph[0, 0, 1] = "-->"
    val = np.where(graph != "", 0.5, 0.0)
    plot_graph(graph=graph, val_matrix=val)
    plot_time_series_graph(graph=graph, val_matrix=val)
    plt.close("all")


def test_plot_graph_spurious_target_self_loop_stays_grey():
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt

    from causalts.plotting import plot_graph

    graph, val = _plot_graph_with_self_links()
    attribute = np.full(graph.shape, "", dtype=object)
    attribute[0, 0, 2] = "spurious"
    _, ax = plot_graph(
        graph=graph,
        val_matrix=val,
        show_self_loops=True,
        link_attribute=attribute,
        target_node=0,
    )
    colours = {mcolors.to_hex(a.get_edgecolor()) for a in _loop_patches(ax)}
    assert mcolors.to_hex("grey") in colours
    plt.close("all")


def test_plot_graph_new_options_come_after_return_pos():
    import inspect

    from causalts.plotting import plot_graph

    names = list(inspect.signature(plot_graph).parameters)
    assert names.index("return_pos") < names.index("show_self_loops")
    assert names.index("title") < names.index("show_self_loops")


def test_plot_graph_loop_only_colour_scale_ignores_the_placeholder():
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt

    from causalts.plotting import plot_graph

    graph = np.full((2, 2, 2), "", dtype="<U3")
    graph[0, 0, 1] = graph[1, 1, 1] = "-->"
    val = np.zeros(graph.shape)
    val[0, 0, 1], val[1, 1, 1] = 0.8, 0.9
    _, ax = plot_graph(
        graph=graph,
        val_matrix=val,
        show_self_loops=True,
        vmin_edges=None,
        vmax_edges=None,
        cmap_edges="viridis",
    )
    colours = {mcolors.to_hex(a.get_edgecolor()) for a in _loop_patches(ax)}
    ends = {mcolors.to_hex(plt.get_cmap("viridis")(x)) for x in (0.0, 1.0)}
    assert colours == ends  # 0.8 and 0.9 span the whole scale
    plt.close("all")


def test_elliptical_loop_endpoints_keep_their_angles():
    import matplotlib.pyplot as plt

    from causalts.plotting._self_loops import draw_loops

    fig, ax = plt.subplots()
    centre, width = np.deg2rad(60), np.deg2rad(80)  # gap 20-100 degrees
    draw_loops(
        ax,
        (0, 0),
        0.2,
        (centre, width),
        [("k", "solid", 1, "", True, 0)],
        node_width=0.8,
    )
    (loop,) = [a for a in ax.get_children() if a.get_gid() == "self-loop"]
    v = loop._path_original.vertices  # the loop as given, not the arrow outline
    for x, y in (v[0], v[-1]):
        angle = np.degrees(np.arctan2(y, x))
        assert 20 < angle < 100
    plt.close("all")


def test_loop_on_a_wide_node_clears_the_node():
    import matplotlib.pyplot as plt

    from causalts.plotting._self_loops import draw_loops

    fig, ax = plt.subplots()
    # pointing right out of a node 0.8 wide: the loop must reach past x=0.4
    draw_loops(
        ax,
        (0, 0),
        0.2,
        (0.0, 2 * np.pi),
        [("k", "solid", 1, "", True, 0)],
        node_width=0.8,
    )
    (loop,) = [a for a in ax.get_children() if a.get_gid() == "self-loop"]
    p0, c1, c2, p3 = loop._path_original.vertices
    apex = (p0 + 3 * c1 + 3 * c2 + p3) / 8
    assert apex[0] > 0.4
    plt.close("all")


def test_self_loops_start_on_an_elliptical_node():
    import matplotlib.pyplot as plt

    from causalts.plotting._self_loops import draw_loops

    fig, ax = plt.subplots()
    # loop pointing right, out of a node 0.8 wide and 0.2 tall at the origin
    draw_loops(
        ax,
        (0, 0),
        0.2,
        (0.0, 2 * np.pi),
        [("k", "solid", 1, "", True, 0)],
        node_width=0.8,
    )
    (loop,) = [a for a in ax.get_children() if a.get_gid() == "self-loop"]
    x, y = loop.get_path().vertices[0]
    assert (x / 0.4) ** 2 + (y / 0.1) ** 2 == pytest.approx(1.0)
    plt.close("all")


@pytest.mark.parametrize(
    "mark, head", [("o-o", "Curve"), ("<->", "CurveFilledAB"), ("-->", "CurveFilledB")]
)
def test_plot_graph_self_loops_keep_the_mark(mark, head):
    import matplotlib.pyplot as plt

    from causalts.plotting import plot_graph

    graph = np.full((2, 2, 2), "", dtype="<U3")
    graph[0, 1, 1] = "-->"
    graph[0, 0, 1] = mark
    (loop,) = _loop_patches(plot_graph(graph=graph, show_self_loops=True)[1])
    assert type(loop.get_arrowstyle()).__name__ == head
    plt.close("all")


@pytest.mark.parametrize("colour", ["#9C27B0", (0.612, 0.153, 0.690)])
def test_plot_graph_self_loop_on_a_target_uses_the_target_colour(colour):
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt

    from causalts.plotting import plot_graph

    graph, val = _plot_graph_with_self_links()
    _, ax = plot_graph(
        graph=graph,
        val_matrix=val,
        show_self_loops=True,
        target_node=0,
        target_between_color=colour,
    )
    colours = {mcolors.to_hex(a.get_edgecolor()) for a in _loop_patches(ax)}
    assert mcolors.to_hex(colour) in colours
    plt.close("all")


def test_plot_graph_self_loops_follow_alpha():
    import matplotlib.pyplot as plt

    from causalts.plotting import plot_graph

    graph, val = _plot_graph_with_self_links()
    _, ax = plot_graph(graph=graph, val_matrix=val, show_self_loops=True, alpha=0.15)
    assert all(a.get_alpha() == 0.15 for a in _loop_patches(ax))
    plt.close("all")


@pytest.mark.parametrize(
    "mark, ends",
    [("o->", ["o"]), ("x-x", ["x", "x"]), ("o-o", ["o", "o"]), ("-->", [])],
)
def test_plot_graph_self_loops_draw_endpoint_symbols(mark, ends):
    import matplotlib.pyplot as plt

    from causalts.plotting import plot_graph

    graph = np.full((2, 2, 2), "", dtype="<U3")
    graph[0, 1, 1] = "-->"
    graph[0, 0, 1] = mark
    _, ax = plot_graph(graph=graph, show_self_loops=True)
    symbols = sorted(
        line.get_marker()
        for line in ax.get_lines()
        if line.get_gid() == "self-loop-end"
    )
    assert symbols == sorted(ends)
    plt.close("all")


def test_plot_graph_loop_space_reserved_without_loops():
    import matplotlib.pyplot as plt

    from causalts.plotting import plot_graph

    with_loop, val = _plot_graph_with_self_links()
    without = with_loop.copy()
    for i in range(3):
        without[i, i, :] = ""
    node_pos = {"x": np.array([0.0, 1.0, 0.5]), "y": np.array([0.0, 0.0, 0.8])}
    limits = []
    for graph in (with_loop, without):
        fig, ax = plot_graph(graph=graph, node_pos=node_pos, show_self_loops=True)
        fig.canvas.draw()
        limits.append((ax.get_xlim(), ax.get_ylim()))
        plt.close("all")
    np.testing.assert_allclose(limits[0], limits[1])


def test_compare_graphs_loops_keep_colour_transparency():
    import matplotlib.pyplot as plt

    from causalts.plotting import compare_graphs

    gt, disc = _self_loop_graphs()
    _, ax = compare_graphs(gt, disc, show_self_loops=True, tp_color="#00800040")
    greens = [
        a
        for a in _loop_patches(ax)
        if a.get_edgecolor()[:3] == pytest.approx((0, 0.502, 0), abs=0.01)
    ]
    assert greens and all(
        a.get_edgecolor()[3] == pytest.approx(0.25, abs=0.01) for a in greens
    )
    plt.close("all")


def test_compare_functions_reject_invalid_policy():
    from causalts.plotting import (
        compare_graphs,
        plot_lag_metrics,
        plot_pvalue_distribution,
    )

    gt = np.zeros((2, 2, 1), dtype=np.int8)
    gt[0, 1, 0] = 1
    disc = _oo_pair()
    pvals = np.full((2, 2, 1), 0.5)

    with pytest.raises(ValueError, match="undirected must be one of"):
        compare_graphs(gt, disc, undirected="bogus")
    with pytest.raises(ValueError, match="conflict must be one of"):
        plot_lag_metrics(gt, disc, conflict="bogus")
    with pytest.raises(ValueError, match="undirected must be one of"):
        plot_pvalue_distribution(pvals, gt, graph_discovered=disc, undirected="bogus")
    with pytest.raises(ValueError, match="undirected must be one of"):
        plot_pvalue_distribution(pvals, gt, undirected="bogus")


@pytest.mark.parametrize(
    "n_lags, wrap",
    [
        (1, lambda g: g[:, :, 0]),
        (1, lambda g: g[None]),
        (1, lambda g: g[..., None]),
        (2, lambda g: g[None]),
        (2, lambda g: g[..., None]),
        (2, lambda g: g[:, None]),
    ],
)
def test_plot_lag_metrics_squeezes_extra_singleton_axes(n_lags, wrap):
    import matplotlib.pyplot as plt

    from causalts.plotting import plot_lag_metrics

    rng = np.random.default_rng(0)
    gt = rng.integers(0, 2, size=(3, 3, n_lags))
    disc = rng.integers(0, 2, size=(3, 3, n_lags))

    _, ax = plot_lag_metrics(gt, disc)
    expected = ax.images[0].get_array()
    _, ax = plot_lag_metrics(wrap(gt), wrap(disc))
    np.testing.assert_array_equal(ax.images[0].get_array(), expected)
    plt.close("all")


# ── corrplot ──────────────────────────────────────────────────────────────────
def _make_frame(n=120, d=4, seed=0):
    import pandas as pd

    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n)
    cols = {f"X{i}": z * (0.5 + 0.2 * i) + rng.standard_normal(n) for i in range(d)}
    return pd.DataFrame(cols)


def test_compute_association_matrix_pearson():
    from causalts.plotting import compute_association_matrix

    df = _make_frame()
    m = compute_association_matrix(df, metric="pearson")
    assert m.shape == (df.shape[1], df.shape[1])
    # symmetric with unit diagonal
    assert np.allclose(m.values, m.values.T)
    assert np.allclose(np.diag(m.values), 1.0)


def test_compute_association_matrix_bad_metric_raises():
    import pytest

    from causalts.plotting import compute_association_matrix

    with pytest.raises(ValueError):
        compute_association_matrix(_make_frame(), metric="not_a_metric")


def test_corrplot_smoke_from_raw_data():
    import matplotlib.pyplot as plt

    from causalts.plotting import corrplot

    fig, ax, matrix = corrplot(_make_frame(), method="circle")
    assert matrix.shape[0] == matrix.shape[1]
    assert ax is not None
    plt.close(fig)


def test_corrplot_invalid_method_raises():
    import pytest

    from causalts.plotting import corrplot

    with pytest.raises(ValueError):
        corrplot(_make_frame(), method="typo")


def test_corrplot_invalid_diag_raises():
    import pytest

    from causalts.plotting import corrplot

    with pytest.raises(ValueError):
        corrplot(_make_frame(), diag="nonsense")


def _glyph_path_count(ax):
    from matplotlib.collections import PatchCollection

    return sum(
        len(c.get_paths()) for c in ax.collections if isinstance(c, PatchCollection)
    )


def test_corrplot_diag_glyph_renders_the_diagonal():
    """diag='glyph' draws the diagonal as an ordinary cell.

    Needed for directed matrices, where the diagonal is real data (a
    self-loop) rather than the trivial 1.0 of a correlation matrix.
    """
    import matplotlib.pyplot as plt

    from causalts.plotting import corrplot

    n = 4

    fig, ax = plt.subplots()
    corrplot(
        _make_frame(), method="color", diag="blank", colorbar=False, fig_ax=(fig, ax)
    )
    without = _glyph_path_count(ax)
    plt.close(fig)

    fig, ax = plt.subplots()
    corrplot(
        _make_frame(), method="color", diag="glyph", colorbar=False, fig_ax=(fig, ax)
    )
    with_diag = _glyph_path_count(ax)
    plt.close(fig)

    assert with_diag == without + n


def test_corrplot_diag_glyph_leaves_split_diagonal_blank():
    """With an upper/lower split, diag="glyph" draws nothing on the diagonal.

    Documented behaviour, not an oversight: a diagonal cell belongs to neither
    half, so there is no method to borrow. Pinned so the blank diagonal cannot
    turn into an arbitrary one (e.g. silently falling back to `method`, which
    the caller never set when upper/lower are given).
    """
    import matplotlib.pyplot as plt

    from causalts.plotting import corrplot

    counts = {}
    for diag in ("blank", "glyph"):
        fig, ax = plt.subplots()
        corrplot(
            _make_frame(),
            upper="circle",
            lower="color",
            diag=diag,
            colorbar=False,
            fig_ax=(fig, ax),
        )
        counts[diag] = _glyph_path_count(ax)
        plt.close(fig)

    assert counts["glyph"] == counts["blank"]


def test_corrplot_grid_border_is_closed():
    """All four edges of the grid border must be drawn.

    An axhline/axvline border at exactly the axis limits puts half of each
    boundary line outside the clip box, so the right and bottom edges
    disappear.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    from causalts.plotting import corrplot

    n = 4
    fig, ax = plt.subplots()
    corrplot(_make_frame(), method="circle", colorbar=False, fig_ax=(fig, ax))

    border = [
        p
        for p in ax.patches
        if isinstance(p, Rectangle)
        and not p.get_fill()
        and np.isclose(p.get_width(), n)
        and np.isclose(p.get_height(), n)
    ]
    assert border, "expected a full-extent unfilled border rectangle"
    assert not border[0].get_clip_on(), "border must not be clipped at the axes edge"
    plt.close(fig)


def test_corrplot_square_raw_ndarray_not_treated_as_precomputed():
    # a non-symmetric square raw matrix (n_samples == n_features) must be
    # correlation-computed, not misread as a precomputed association matrix
    import matplotlib.pyplot as plt

    from causalts.plotting import corrplot

    rng = np.random.default_rng(0)
    raw = rng.standard_normal((5, 5))  # square but not symmetric
    fig, ax, matrix = corrplot(raw)
    # association matrix has unit diagonal; the raw matrix does not
    assert np.allclose(np.diag(matrix.values), 1.0)
    plt.close(fig)


def test_corrplot_precomputed_with_pvalues_and_coefs():
    import matplotlib.pyplot as plt

    from causalts.plotting import compute_association_matrix, corrplot

    df = _make_frame()
    m = compute_association_matrix(df, metric="pearson")
    pvals = np.full(m.shape, 0.01)
    np.fill_diagonal(pvals, 0.0)
    fig, ax, _ = corrplot(
        m, is_corr=True, method="color", pvalues=pvals, add_coef=True, order="hclust"
    )
    plt.close(fig)


@pytest.fixture
def fixed_number_max(monkeypatch):
    """Pin the cell rule to 6 + 4 * magnitude (10 pt at magnitude 1).

    The real rule depends on the drawn cell size; pinning it lets the
    magnitude tests below check exact sizes independent of figure geometry.
    """
    import importlib

    mod = importlib.import_module("causalts.plotting.corrplot")
    monkeypatch.setattr(
        mod, "_cell_rule_fontsize", lambda mag, cell_pt: 6.0 + 4.0 * mag
    )


def _corrplot_number_sizes(matrix, **kwargs):
    """Font size of each coefficient text in a corrplot, keyed by its label."""
    import matplotlib.pyplot as plt
    import pandas as pd

    from causalts.plotting import corrplot

    names = [f"V{k}" for k in range(len(matrix))]
    frame = pd.DataFrame(matrix, index=names, columns=names)
    fig, ax, _ = corrplot(frame, diag="names", colorbar=False, **kwargs)
    sizes = {t.get_text(): t.get_fontsize() for t in ax.texts}
    plt.close(fig)
    return sizes


_SCALE_CORR = np.array([[1.0, 0.9, -0.1], [0.9, 1.0, 0.5], [-0.1, 0.5, 1.0]])
# The overlay mode uses "color" (no glyph size), so both modes follow the cell
# rule that the fixed_number_max fixture pins; circle overlays, which fit their
# glyph instead, are tested separately.
_SCALE_MODES = [{"method": "number"}, {"method": "color", "add_coef": True}]


@pytest.mark.parametrize("mode", _SCALE_MODES)
@pytest.mark.usefixtures("fixed_number_max")
def test_corrplot_numbers_scale_with_magnitude_by_default(mode):
    sizes = _corrplot_number_sizes(_SCALE_CORR, **mode)
    assert sizes["0.90"] > sizes["0.50"] > sizes["-0.10"]


@pytest.mark.parametrize("mode, fixed", list(zip(_SCALE_MODES, (10.0, 8.0))))
def test_corrplot_scale_numbers_false_gives_old_fixed_size(mode, fixed):
    sizes = _corrplot_number_sizes(_SCALE_CORR, scale_numbers=False, **mode)
    assert sizes["0.90"] == sizes["0.50"] == sizes["-0.10"] == fixed


@pytest.mark.parametrize("mode", _SCALE_MODES)
@pytest.mark.usefixtures("fixed_number_max")
def test_corrplot_scaled_numbers_non_corr_relative_to_max(mode):
    # A covariance-like matrix outside [-1, 1] scales by |value| / max |value|,
    # so the same matrix times 10 gets the same sizes, and the largest cell
    # gets the largest size.
    cov = _SCALE_CORR * 4.0
    np.fill_diagonal(cov, 0.0)
    cov[0, 1] = cov[1, 0] = 8.0
    small = _corrplot_number_sizes(cov, number_fmt=".3f", **mode)
    big = _corrplot_number_sizes(cov * 10, number_fmt=".3f", **mode)
    for lo, hi in (("8.000", "80.000"), ("2.000", "20.000"), ("-0.400", "-4.000")):
        assert small[lo] == pytest.approx(big[hi])
    assert small["8.000"] > small["2.000"] > small["-0.400"]
    # the largest cell gets the size a perfect correlation would get
    perfect = _corrplot_number_sizes(np.array([[1.0, 1.0], [1.0, 1.0]]), **mode)
    assert small["8.000"] == pytest.approx(perfect["1.00"])


@pytest.mark.parametrize("mode", _SCALE_MODES)
@pytest.mark.usefixtures("fixed_number_max")
def test_corrplot_scaled_numbers_ignore_hidden_diagonal(mode):
    # A real covariance matrix: large variances on the diagonal (not drawn)
    # must not shrink every covariance; the largest covariance gets the
    # largest size and strong-vs-weak contrast survives.
    cov = np.array([[100.0, 5.0, -1.0], [5.0, 90.0, 2.5], [-1.0, 2.5, 110.0]])
    sizes = _corrplot_number_sizes(cov, **mode)
    perfect = _corrplot_number_sizes(np.array([[1.0, 1.0], [1.0, 1.0]]), **mode)
    assert sizes["5.00"] == pytest.approx(perfect["1.00"])
    assert sizes["5.00"] > sizes["2.50"] > sizes["-1.00"]
    # a col_lim wider than the data doesn't shrink the numbers either
    wide = _corrplot_number_sizes(cov, col_lim=(-500, 500), **mode)
    assert wide["5.00"] == pytest.approx(sizes["5.00"])


@pytest.mark.usefixtures("fixed_number_max")
def test_corrplot_scaled_numbers_include_diagonal_with_diag_glyph():
    # diag="glyph" draws numbers on the diagonal too, so it sets the scale.
    import matplotlib.pyplot as plt

    from causalts.plotting import corrplot

    cov = np.array([[10.0, 5.0], [5.0, 4.0]])
    fig, ax, _ = corrplot(cov, method="number", diag="glyph", colorbar=False)
    sizes = {t.get_text(): t.get_fontsize() for t in ax.texts}
    plt.close(fig)
    assert sizes["10.00"] == pytest.approx(10.0)
    assert sizes["5.00"] == pytest.approx(6.0 + 4.0 * 0.5)


@pytest.mark.parametrize("mode", _SCALE_MODES)
@pytest.mark.usefixtures("fixed_number_max")
def test_corrplot_scaled_numbers_small_non_corr_relative_to_max(mode):
    # A covariance of returns (~1e-4) lies inside [-1, 1] but is not a
    # correlation matrix (diagonal != 1): it scales by its own maximum, the
    # same as after multiplying by 1e4 (crossing the old [-1, 1] boundary).
    cov = np.array([[4e-4, 2e-4, -5e-5], [2e-4, 3e-4, 1e-4], [-5e-5, 1e-4, 5e-4]])
    small = _corrplot_number_sizes(cov * 1e4, **mode)
    tiny = _corrplot_number_sizes(cov, number_fmt=".5f", **mode)
    perfect = _corrplot_number_sizes(np.array([[1.0, 1.0], [1.0, 1.0]]), **mode)
    assert tiny["0.00020"] == pytest.approx(perfect["1.00"])
    for lo, hi in (("0.00020", "2.00"), ("0.00010", "1.00"), ("-0.00005", "-0.50")):
        assert tiny[lo] == pytest.approx(small[hi])


@pytest.mark.parametrize("mode", _SCALE_MODES)
@pytest.mark.usefixtures("fixed_number_max")
def test_corrplot_scaled_numbers_is_corr_false_relative_to_max(mode):
    # is_corr=False (e.g. MI or dcor scores) opts out of the |value| shortcut
    # even with a unit diagonal.
    scores = np.array([[1.0, 0.2, 0.05], [0.2, 1.0, 0.1], [0.05, 0.1, 1.0]])
    sizes = _corrplot_number_sizes(scores, is_corr=False, **mode)
    perfect = _corrplot_number_sizes(np.array([[1.0, 1.0], [1.0, 1.0]]), **mode)
    assert sizes["0.20"] == pytest.approx(perfect["1.00"])
    # auto-detected (unit diagonal, inside [-1, 1]) keeps raw |value| sizing
    auto = _corrplot_number_sizes(scores, **mode)
    assert auto["0.20"] < perfect["1.00"]


@pytest.mark.parametrize("mode", _SCALE_MODES)
@pytest.mark.usefixtures("fixed_number_max")
def test_corrplot_scaled_numbers_peak_ignores_hidden_triangle(mode):
    # Asymmetric (directed) scores: the largest value sits in the lower
    # triangle, which type="upper" hides, so it must not set the scale.
    m = np.array([[0.0, 2.0, 1.0], [9.0, 0.0, 0.5], [9.0, 9.0, 0.0]])
    sizes = _corrplot_number_sizes(m, type="upper", **mode)
    perfect = _corrplot_number_sizes(np.array([[1.0, 1.0], [1.0, 1.0]]), **mode)
    assert "9.00" not in sizes
    assert sizes["2.00"] == pytest.approx(perfect["1.00"])


@pytest.mark.usefixtures("fixed_number_max")
def test_corrplot_scaled_numbers_peak_ignores_insig_blank_cells():
    # insig="blank" drops the largest cell, so the next largest sets the scale.
    m = np.array([[0.0, 8.0, 2.0], [8.0, 0.0, 4.0], [2.0, 4.0, 0.0]])
    pvals = np.array([[0.0, 0.5, 0.01], [0.5, 0.0, 0.01], [0.01, 0.01, 0.0]])
    sizes = _corrplot_number_sizes(m, method="number", pvalues=pvals, insig="blank")
    assert "8.00" not in sizes
    assert sizes["4.00"] == pytest.approx(10.0)
    assert sizes["2.00"] == pytest.approx(8.0)


@pytest.mark.parametrize("mode", _SCALE_MODES)
@pytest.mark.usefixtures("fixed_number_max")
def test_corrplot_scaled_numbers_nan_diagonal_is_still_corr(mode):
    # A correlation matrix with its diagonal masked to NaN keeps raw |r|
    # sizing: a weak peak (0.3) must not be drawn at the |r| = 1 size.
    corr = np.array([[np.nan, 0.3, -0.1], [0.3, np.nan, 0.2], [-0.1, 0.2, np.nan]])
    sizes = _corrplot_number_sizes(corr, **mode)
    ref = _corrplot_number_sizes(
        np.array([[1.0, 0.3, -0.1], [0.3, 1.0, 0.2], [-0.1, 0.2, 1.0]]), **mode
    )
    for label in ("0.30", "0.20", "-0.10"):
        assert sizes[label] == pytest.approx(ref[label])


@pytest.mark.parametrize(
    "diag_value", [0.0, 1.0 + 2e-16], ids=["zero-diagonal", "rounded-diagonal"]
)
@pytest.mark.usefixtures("fixed_number_max")
def test_corrplot_scaled_numbers_corr_variants_keep_raw_sizing(diag_value):
    # A zeroed-out diagonal, or a diagonal rounded just past 1, still counts as
    # a correlation matrix, so a weak peak keeps its raw |r| size.
    base = np.array([[1.0, 0.3, -0.1], [0.3, 1.0, 0.2], [-0.1, 0.2, 1.0]])
    ref = _corrplot_number_sizes(base, method="number")
    corr = base.copy()
    np.fill_diagonal(corr, diag_value)
    sizes = _corrplot_number_sizes(corr, method="number")
    for label in ("0.30", "0.20", "-0.10"):
        assert sizes[label] == pytest.approx(ref[label])


@pytest.mark.parametrize(
    "scores",
    [
        # small non-negative scores with a zeroed diagonal (MI, dcor, |cov|)
        np.array([[0.0, 0.08, 0.02], [0.08, 0.0, 0.04], [0.02, 0.04, 0.0]]),
        # directed edge strengths: asymmetric, signed, zero diagonal
        np.array([[0.0, 0.08, -0.02], [0.0, 0.0, 0.04], [0.01, 0.0, 0.0]]),
    ],
    ids=["nonneg-zero-diag", "asymmetric"],
)
@pytest.mark.usefixtures("fixed_number_max")
def test_corrplot_scaled_numbers_small_score_matrix_relative_to_max(scores):
    # Small score matrices with a zero diagonal are not correlation matrices:
    # the largest shown value gets the largest font instead of ~6 pt.
    sizes = _corrplot_number_sizes(scores, method="number", number_fmt=".3f")
    assert sizes["0.080"] == pytest.approx(10.0)
    assert sizes["0.080"] > sizes["0.040"]


@pytest.mark.usefixtures("fixed_number_max")
@pytest.mark.parametrize("fill", [np.nan, 0.0], ids=["nan", "zero"])
@pytest.mark.parametrize("masked", ["lower", "upper"])
def test_corrplot_scaled_numbers_masked_triangle_is_still_corr(masked, fill):
    # A correlation matrix with one triangle masked to NaN or zero-filled
    # (np.triu / np.tril) keeps raw |r| sizing: its weak peak (0.3) must not
    # get the |r| = 1 size.
    base = np.array([[1.0, 0.3, -0.1], [0.3, 1.0, 0.2], [-0.1, 0.2, 1.0]])
    corr = base.copy()
    hide = np.tril_indices(3, -1) if masked == "lower" else np.triu_indices(3, 1)
    corr[hide] = fill
    shown = "upper" if masked == "lower" else "lower"
    ref = _corrplot_number_sizes(base, method="number", type=shown)
    sizes = _corrplot_number_sizes(corr, method="number", type=shown)
    for label in ("0.30", "0.20", "-0.10"):
        assert sizes[label] == pytest.approx(ref[label])


@pytest.mark.usefixtures("fixed_number_max")
def test_corrplot_scaled_numbers_is_corr_false_applies_to_raw_data():
    # Raw data with a preset metric and is_corr=False scales like the
    # equivalent precomputed matrix with is_corr=False.
    import matplotlib.pyplot as plt

    from causalts.plotting import compute_association_matrix, corrplot

    df = _make_frame()
    sizes = []
    for data in (df, compute_association_matrix(df, metric="pearson")):
        fig, ax, _ = corrplot(data, method="number", is_corr=False, colorbar=False)
        sizes.append(sorted(t.get_fontsize() for t in ax.texts))
        plt.close(fig)
    assert sizes[0] == pytest.approx(sizes[1])
    assert max(sizes[0]) == pytest.approx(10.0)


@pytest.mark.usefixtures("fixed_number_max")
def test_corrplot_empty_sig_level_still_plots():
    # sig_level=[] falls back to 0.05 in _draw_significance; number scaling
    # must not evaluate max([]) and crash.
    import matplotlib.pyplot as plt

    from causalts.plotting import corrplot

    pvals = np.full((3, 3), 0.5)
    fig, _, _ = corrplot(
        _SCALE_CORR, method="number", pvalues=pvals, sig_level=[], colorbar=False
    )
    plt.close(fig)


@pytest.mark.parametrize("scale", [True, False])
def test_corrplot_insig_blank_empty_sig_level_still_plots(scale):
    # insig="blank" with sig_level=[] used to crash on max([]) in the glyph
    # loop; it now falls back to 0.05 like _draw_significance.
    import matplotlib.pyplot as plt

    from causalts.plotting import corrplot

    pvals = np.array([[0.0, 0.5, 0.01], [0.5, 0.0, 0.01], [0.01, 0.01, 0.0]])
    fig, ax, _ = corrplot(
        _SCALE_CORR,
        method="number",
        pvalues=pvals,
        insig="blank",
        sig_level=[],
        scale_numbers=scale,
        colorbar=False,
    )
    shown = {t.get_text() for t in ax.texts}
    plt.close(fig)
    assert "0.90" not in shown  # p=0.5 > 0.05: blanked
    assert {"0.50", "-0.10"} <= shown


_MIN_FONT = 6.0  # corrplot's floor for scaled numbers


def _corrplot_fit_report(n, figsize=None, fig_ax=None, **kwargs):
    """Max number font size and widest text/cell ratio for a perfect-|r| plot."""
    import matplotlib.pyplot as plt

    from causalts.plotting import corrplot

    m = -np.ones((n, n))  # "-1.00" everywhere: the widest correlation label
    np.fill_diagonal(m, 1.0)
    kwargs.setdefault("diag", "blank")
    kwargs.setdefault("colorbar", False)
    fig, ax, _ = corrplot(m, figsize=figsize, fig_ax=fig_ax, **kwargs)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    cell_px = abs(ax.transData.transform((1, 0))[0] - ax.transData.transform((0, 0))[0])
    texts = [t for t in ax.texts if t.get_text() == "-1.00"]
    assert texts
    max_size = max(t.get_fontsize() for t in texts)
    ratio = max(t.get_window_extent(renderer).width for t in texts) / cell_px
    plt.close(fig)
    return max_size, ratio


def _frame_with_pair_corr(d=6, r=0.5, n=4000, seed=0):
    """Raw data whose X0-X1 correlation is close to `r`; the rest are weak."""
    import pandas as pd

    rng = np.random.default_rng(seed)
    cols = rng.standard_normal((n, d))
    cols[:, 1] = r * cols[:, 0] + np.sqrt(1 - r * r) * cols[:, 1]
    return pd.DataFrame(cols, columns=[f"X{i}" for i in range(d)])


@pytest.mark.parametrize("d", [6, 15])
def test_corrplot_number_mode_matches_pairs_panel_rule(d):
    # method="number" at the default size follows pairs_panel's rule on the
    # equivalent panel: for the same data the |r| ~ 0.5 number takes the same
    # share of its cell (font size / drawn cell width) as pairs_panel's text
    # does of its panel, within 10%.
    import warnings

    import matplotlib.pyplot as plt

    from causalts.plotting import corrplot, pairs_panel

    df = _frame_with_pair_corr(d=d)
    fig, ax, matrix = corrplot(df, method="number")
    fig.canvas.draw()
    label = format(matrix.iloc[0, 1], ".2f")
    cell_px = abs(ax.transData.transform((1, 0))[0] - ax.transData.transform((0, 0))[0])
    text = [t for t in ax.texts if t.get_text() == label][0]
    ours = text.get_fontsize() * fig.dpi / 72 / cell_px
    plt.close(fig)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # pairs_panel's wide-data warning
        fig, axes, _ = pairs_panel(df)
    fig.canvas.draw()
    panel = axes[0][1]
    theirs = panel.texts[0].get_fontsize() * fig.dpi / 72 / panel.bbox.width
    plt.close(fig)
    assert abs(float(label)) == pytest.approx(0.5, abs=0.05)
    assert ours == pytest.approx(theirs, rel=0.1)


@pytest.mark.parametrize(
    "n, kwargs",
    [
        (6, {}),
        (15, {}),
        (15, {"figsize": (8, 8)}),  # small cells: the 95% cap is active
        (6, {"number_cex": 2.0}),
    ],
)
def test_corrplot_number_mode_never_overflows_the_cell(n, kwargs):
    size, ratio = _corrplot_fit_report(n, method="number", **kwargs)
    assert size >= _MIN_FONT
    assert ratio <= 1.0


def test_corrplot_number_cex_enlarges_up_to_the_cell():
    # "-1.00" at number_cex=1 already reaches the 90% cap, so compare 0.5 -> 1.
    base, _ = _corrplot_fit_report(
        15, method="number", figsize=(14, 14), number_cex=0.5
    )
    big, ratio = _corrplot_fit_report(15, method="number", figsize=(14, 14))
    assert big > base
    assert ratio <= 1.0


@pytest.mark.parametrize("d", [6, 15])
def test_corrplot_overlay_numbers_fit_inside_their_circles(d):
    # add_coef on circles: each number fits inside its own circle (about 75%
    # of the drawn diameter) when the circle is large enough (|r| >= 0.5).
    # Where that would be under the 6 pt floor (15 small cells), the number
    # keeps 6 pt and runs past the dot; at 6 variables every |r| >= 0.5 fits.
    import matplotlib.pyplot as plt

    from causalts.plotting import corrplot

    rng = np.random.default_rng(1)
    f = rng.standard_normal((300, 3))
    data = f @ rng.uniform(-1.2, 1.2, (3, d)) + 0.6 * rng.standard_normal((300, d))
    shrink = 0.9
    fig, ax, matrix = corrplot(data, method="circle", add_coef=True, shrink=shrink)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    to_px = ax.transData.transform
    cell_px = abs(to_px((1, 0))[0] - to_px((0, 0))[0])
    overlay = [t for t in ax.texts if t.get_zorder() == 6]
    assert overlay
    checked = 0
    for t in overlay:
        j, i = t.get_position()
        r = abs(matrix.iloc[int(round(i)), int(round(j))])
        at_floor = t.get_fontsize() == pytest.approx(_MIN_FONT)
        if r >= 0.5 and not (d > 6 and at_floor):
            cx, cy = to_px((j, i))
            radius_px = max(0.05, r) * shrink / 2 * cell_px
            bb = t.get_window_extent(renderer)
            for x, y in (
                (bb.x0, bb.y0),
                (bb.x0, bb.y1),
                (bb.x1, bb.y0),
                (bb.x1, bb.y1),
            ):
                assert np.hypot(x - cx, y - cy) <= radius_px
            checked += 1
        elif r < 0.1:
            assert at_floor
    plt.close(fig)
    assert checked


@pytest.mark.parametrize("glyph", ["ellipse", "square", "pie"])
def test_corrplot_overlay_numbers_grow_with_r_on_other_glyphs(glyph):
    # Overlays on ellipses (cell rule), squares and pies (glyph size) still
    # give stronger correlations the larger number, never the reverse.
    import matplotlib.pyplot as plt

    from causalts.plotting import corrplot

    corr = np.array([[1.0, 0.95, 0.5], [0.95, 1.0, 0.1], [0.5, 0.1, 1.0]])
    fig, ax, _ = corrplot(corr, method=glyph, add_coef=True, colorbar=False)
    sizes = {t.get_text(): t.get_fontsize() for t in ax.texts if t.get_zorder() == 6}
    plt.close(fig)
    assert sizes["0.95"] > sizes["0.50"] > sizes["0.10"]


def test_corrplot_number_default_figure_grows_with_n():
    # With scale_numbers, plots that show numbers (number-only, or add_coef on
    # glyphs) default to about an inch per cell; glyph plots without numbers
    # and scale_numbers=False keep max(6, 0.6 n).
    import matplotlib.pyplot as plt

    from causalts.plotting import corrplot

    def size(d, **kw):
        fig, _, _ = corrplot(_make_frame(d=d), **kw)
        w, h = fig.get_size_inches()
        plt.close(fig)
        return w, h

    small, big = size(6, method="number"), size(15, method="number")
    assert big[0] - small[0] == pytest.approx(9.0)
    assert small[0] > 6
    for kw in (
        {"upper": "number", "lower": "number"},
        {"method": "circle", "add_coef": True},
        {"method": "color", "add_coef": True},
        {"upper": "number", "lower": "circle", "add_coef": True},
    ):
        assert size(6, **kw) == pytest.approx(small)
    assert size(15, method="circle", add_coef=True) == pytest.approx(big)
    # The side is capped at 20 inches (+ pad) for big matrices.
    assert size(30, method="circle", add_coef=True) == pytest.approx(
        (20 + small[0] - 6, 20 + small[1] - 6)
    )
    for kw in (
        {"method": "circle"},
        {"upper": "number", "lower": "circle"},
        {"method": "number", "scale_numbers": False},
        {"method": "circle", "add_coef": True, "scale_numbers": False},
    ):
        assert size(6, **kw) == pytest.approx((6, 6))
        assert size(15, **kw) == pytest.approx((9, 9))


def test_corrplot_scaled_numbers_fit_user_axes():
    # With fig_ax the fit uses the supplied axes, e.g. one of two subplots.
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    size, ratio = _corrplot_fit_report(6, fig_ax=(fig, axes[0]), method="number")
    assert size > _MIN_FONT and ratio <= 1.0


@pytest.mark.parametrize("layout", ["tight", "constrained"])
def test_corrplot_scaled_numbers_refit_after_later_layout(layout):
    # The common multi-panel pattern: corrplot into fig_ax subplots, then
    # tight_layout() (or a constrained-layout figure). The numbers are refit
    # at draw time to the final cells, and redrawing is stable.
    import io

    import matplotlib.pyplot as plt

    from causalts.plotting import corrplot

    m = np.full((6, 6), -0.5)
    np.fill_diagonal(m, 1.0)
    kw = {"layout": "constrained"} if layout == "constrained" else {}
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), **kw)
    for ax in axes:
        corrplot(m, method="number", fig_ax=(fig, ax), title="t", tl_cex=0.8)
    at_call = axes[0].texts[0].get_fontsize()
    if layout == "tight":
        fig.tight_layout()
    fig.canvas.draw()
    ax = axes[0]
    cell_pt = (
        abs(ax.transData.transform((1, 0))[0] - ax.transData.transform((0, 0))[0])
        * 72.0
        / fig.dpi
    )
    texts = [t for t in ax.texts if t.get_text() == "-0.50"]
    refit = texts[0].get_fontsize()
    assert refit != pytest.approx(at_call)  # the layout changed the cells
    assert refit == pytest.approx((6 + 14 * 0.5) * cell_pt / 56, rel=0.02)
    assert not fig.stale  # the draw-time refit doesn't leave the figure stale
    fig.canvas.draw()
    assert texts[0].get_fontsize() == pytest.approx(refit)
    assert not fig.stale  # a second draw settles: no redraw loop
    fig.savefig(io.BytesIO(), format="png", bbox_inches="tight")
    plt.close(fig)


def test_corrplot_scaled_numbers_keep_locator_axes_bounds():
    # A locator-managed axes (make_axes_locatable) keeps its bounds: the
    # draw-time refit must not reset them via apply_aspect().
    import matplotlib.pyplot as plt
    from mpl_toolkits.axes_grid1 import make_axes_locatable

    from causalts.plotting import corrplot

    bounds = []
    for scale in (True, False):
        fig, parent = plt.subplots(figsize=(6, 6))
        ax = make_axes_locatable(parent).append_axes("right", size="30%", pad=0.1)
        corrplot(
            _SCALE_CORR,
            method="number",
            fig_ax=(fig, ax),
            colorbar=False,
            scale_numbers=scale,
        )
        fig.canvas.draw()
        bounds.append(ax.bbox.bounds)
        plt.close(fig)
    assert bounds[0] == pytest.approx(bounds[1])


@pytest.mark.parametrize("relayout", [False, True])
def test_corrplot_scaled_numbers_respect_caller_font_sizes(relayout):
    # A size the caller sets on a returned number survives later draws
    # (savefig, tight_layout); the refit only updates sizes it set itself.
    import io

    import matplotlib.pyplot as plt

    from causalts.plotting import corrplot

    fig, ax, _ = corrplot(_SCALE_CORR, method="number", colorbar=False)
    numbers = [t for t in ax.texts if t.get_text()[-1].isdigit()]
    numbers[0].set_fontsize(14)
    untouched = numbers[1].get_fontsize()
    if relayout:
        fig.set_size_inches(12, 12)
        fig.tight_layout()
    fig.savefig(io.BytesIO(), format="png")
    assert numbers[0].get_fontsize() == pytest.approx(14)
    if relayout:
        assert numbers[1].get_fontsize() != pytest.approx(untouched)  # refit
    plt.close(fig)


def test_corrplot_scaled_numbers_measure_label_widths_once(monkeypatch):
    # Label widths don't depend on the cell size, so redraws don't remeasure.
    import importlib

    import matplotlib.pyplot as plt

    from causalts.plotting import corrplot

    mod = importlib.import_module("causalts.plotting.corrplot")
    fig, ax, _ = corrplot(_SCALE_CORR, method="circle", add_coef=True)
    calls = []
    monkeypatch.setattr(mod, "_text_ems", lambda artist: calls.append(1) or 2.0)
    fig.canvas.draw()
    fig.canvas.draw()
    plt.close(fig)
    assert calls == []


def test_corrplot_scaled_numbers_keep_min_size_in_tiny_cells():
    # Many variables in a small figure: numbers never drop below the floor.
    import matplotlib.pyplot as plt

    from causalts.plotting import corrplot

    fig, ax, _ = corrplot(
        _make_frame(d=15), method="number", figsize=(3, 3), colorbar=False
    )
    sizes = [t.get_fontsize() for t in ax.texts if t.get_text()[-1].isdigit()]
    plt.close(fig)
    assert sizes and min(sizes) >= _MIN_FONT - 1e-9


def test_corrplot_scale_numbers_keeps_positional_bindings():
    # scale_numbers is keyword-only, so callers that pass addshade (or later
    # options) positionally keep their old bindings.
    import inspect

    from causalts.plotting import corrplot

    params = inspect.signature(corrplot).parameters
    assert params["scale_numbers"].kind is inspect.Parameter.KEYWORD_ONLY
    positional = [
        name
        for name, p in params.items()
        if p.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
    ]
    assert "scale_numbers" not in positional
    assert positional.index("addshade") == positional.index("number_fmt") + 1
    assert positional[-1] == "fig_ax"


@pytest.mark.parametrize("scale", [True, False])
@pytest.mark.parametrize("mode", _SCALE_MODES)
@pytest.mark.usefixtures("fixed_number_max")
def test_corrplot_number_cex_multiplies_number_size(mode, scale):
    base = _corrplot_number_sizes(_SCALE_CORR, scale_numbers=scale, **mode)
    double = _corrplot_number_sizes(
        _SCALE_CORR, scale_numbers=scale, number_cex=2.0, **mode
    )
    for label in ("0.90", "0.50", "-0.10"):
        assert double[label] == pytest.approx(2 * base[label])


@pytest.mark.parametrize(
    "mode", [{"method": "number"}, {"method": "circle", "add_coef": True}]
)
def test_corrplot_scaled_numbers_use_pairs_panel_colours_and_weight(mode):
    # Scaled numbers look like pairs_panel's: blue / vermilion by sign, regular
    # weight. scale_numbers=False keeps the old bold / black look.
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt

    from causalts.plotting import corrplot

    def numbers(**kw):
        fig, ax, _ = corrplot(_SCALE_CORR, colorbar=False, diag="blank", **mode, **kw)
        out = {t.get_text(): t for t in ax.texts}
        plt.close(fig)
        return out

    texts = numbers()
    if mode["method"] == "number":
        assert mcolors.to_hex(texts["0.90"].get_color()) == "#0072b2"
        assert mcolors.to_hex(texts["0.50"].get_color()) == "#0072b2"
    else:
        # Centred on its coloured circle: black, not the sign colour, or
        # white on a dark circle like 0.90's.
        assert texts["0.50"].get_verticalalignment() == "center"
        assert mcolors.to_hex(texts["0.50"].get_color()) == "#000000"
        assert texts["0.90"].get_verticalalignment() == "center"
        assert mcolors.to_hex(texts["0.90"].get_color()) == "#ffffff"
    # -0.10 is on white: in the number cell, or below its small circle.
    assert mcolors.to_hex(texts["-0.10"].get_color()) == "#d55e00"
    assert all(t.get_fontweight() == "normal" for t in texts.values())
    old = numbers(scale_numbers=False)
    if mode["method"] == "number":
        assert all(t.get_fontweight() == "bold" for t in old.values())
    else:
        assert all(mcolors.to_hex(t.get_color()) == "#000000" for t in old.values())


def test_corrplot_explicit_add_coef_col_wins_over_sign_colours():
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt

    from causalts.plotting import corrplot

    fig, ax, _ = corrplot(
        _SCALE_CORR, method="circle", add_coef=True, add_coef_col="green"
    )
    colours = {mcolors.to_hex(t.get_color()) for t in ax.texts if t.get_zorder() == 6}
    plt.close(fig)
    assert colours == {mcolors.to_hex("green")}


@pytest.mark.parametrize("glyph", ["circle", "square"])
def test_corrplot_overlay_numbers_go_beside_small_glyphs(glyph):
    # A number too wide for its glyph is drawn just below it: its box stays
    # inside the cell and clear of the glyph, while large glyphs keep their
    # number centred inside.
    import matplotlib.pyplot as plt

    from causalts.plotting import corrplot

    corr = np.array([[1.0, 0.95, 0.06], [0.95, 1.0, -0.15], [0.06, -0.15, 1.0]])
    shrink = 0.9
    fig, ax, _ = corrplot(corr, method=glyph, add_coef=True, shrink=shrink)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    to_px = ax.transData.transform
    cell = abs(to_px((1, 0))[0] - to_px((0, 0))[0])
    texts = {}
    for t in ax.texts:
        if t.get_zorder() == 6:
            texts.setdefault(t.get_text(), []).append(t)
    for label, r in (("0.06", 0.06), ("-0.15", 0.15)):
        for t in texts[label]:
            bb = t.get_window_extent(renderer)
            j, i = (round(v) for v in t.get_position())
            cx, cy = to_px((j, i))
            # inside the cell (pixel y grows upwards; the data y axis is inverted)
            assert cx - cell / 2 <= bb.x0 and bb.x1 <= cx + cell / 2
            assert cy - cell / 2 <= bb.y0 and bb.y1 <= cy + cell / 2
            # clear of the glyph: entirely below its lowest point
            half = max(0.05, r) * shrink / 2 * cell
            assert bb.y1 < cy - half
    for t in texts["0.95"]:
        bb = t.get_window_extent(renderer)
        cx, cy = to_px(t.get_position())
        assert t.get_verticalalignment() == "center"
        assert bb.x0 < cx < bb.x1 and bb.y0 < cy < bb.y1
    plt.close(fig)


def test_corrplot_diagonal_histograms_have_pairs_panel_edges():
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt

    from causalts.plotting import corrplot, pairs_panel

    df = _make_frame()
    fig, ax, _ = corrplot(df, diag="hist")
    bars = [p for inset in ax.child_axes for p in inset.patches]
    plt.close(fig)
    fig, axes, _ = pairs_panel(df)
    ref = axes[0][0].patches[0]
    plt.close(fig)
    assert bars
    for bar in bars:
        assert mcolors.to_rgba(bar.get_edgecolor()) == mcolors.to_rgba(
            ref.get_edgecolor()
        )
        assert bar.get_linewidth() == pytest.approx(ref.get_linewidth())


def test_corrplot_diagonal_histograms_unoutlined_without_scale_numbers():
    # scale_numbers=False restores the old look, bars without outlines included.
    import matplotlib.pyplot as plt

    from causalts.plotting import corrplot

    fig, ax, _ = corrplot(_make_frame(), diag="hist", scale_numbers=False)
    bars = [p for inset in ax.child_axes for p in inset.patches]
    plt.close(fig)
    assert bars
    for bar in bars:
        assert bar.get_edgecolor()[3] == 0


def _overlay_texts(ax):
    return [t for t in ax.texts if t.get_zorder() == 6]


def test_corrplot_overlay_stays_centred_when_no_room_below():
    # 15 variables of 0.6 in a 6-inch figure: the circles leave no room for a
    # 6 pt number below them, so it stays centred and inside its own cell.
    import matplotlib.pyplot as plt

    from causalts.plotting import corrplot

    n = 15
    corr = np.full((n, n), 0.6)
    np.fill_diagonal(corr, 1.0)
    fig, ax, _ = corrplot(
        corr, is_corr=True, add_coef=True, figsize=(6, 6), colorbar=False
    )
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    to_px = ax.transData.transform
    cell = abs(to_px((1, 0))[0] - to_px((0, 0))[0])
    texts = _overlay_texts(ax)
    assert texts
    for t in texts:
        j, i = (round(v) for v in t.get_position())
        assert tuple(t.get_position()) == (j, i)
        assert t.get_verticalalignment() == "center"
        bb = t.get_window_extent(renderer)
        cx, cy = to_px((j, i))
        assert cy - cell / 2 <= bb.y0 and bb.y1 <= cy + cell / 2
    plt.close(fig)


def test_corrplot_explicit_overlay_colour_stays_on_glyph():
    # An explicit add_coef_col (white here) may not show on the background,
    # so a number too big for its glyph stays centred on it.
    import matplotlib.pyplot as plt

    from causalts.plotting import corrplot

    corr = np.array([[1.0, 0.15, 0.9], [0.15, 1.0, 0.9], [0.9, 0.9, 1.0]])
    fig, ax, _ = corrplot(
        corr,
        is_corr=True,
        add_coef=True,
        add_coef_col="white",
        figsize=(5, 5),
        number_cex=0.5,
    )
    fig.canvas.draw()
    small = [t for t in _overlay_texts(ax) if t.get_text() == "0.15"]
    assert small
    for t in small:
        j, i = (round(v) for v in t.get_position())
        assert tuple(t.get_position()) == (j, i)
        assert t.get_verticalalignment() == "center"
    # Automatic colours still move below the small glyph.
    plt.close(fig)
    fig, ax, _ = corrplot(
        corr, is_corr=True, add_coef=True, figsize=(5, 5), number_cex=0.5
    )
    fig.canvas.draw()
    small = [t for t in _overlay_texts(ax) if t.get_text() == "0.15"]
    assert small and all(t.get_verticalalignment() == "top" for t in small)
    plt.close(fig)


def test_corrplot_dark_explicit_overlay_colour_moves_below_small_glyph():
    # A dark explicit colour shows on white, so like the automatic colours it
    # moves below a small glyph, and keeps its colour there and on the glyph.
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt

    from causalts.plotting import corrplot

    corr = np.array([[1.0, 0.15, 0.9], [0.15, 1.0, 0.9], [0.9, 0.9, 1.0]])
    fig, ax, _ = corrplot(
        corr,
        is_corr=True,
        add_coef=True,
        add_coef_col="navy",
        figsize=(5, 5),
        number_cex=0.5,
    )
    fig.canvas.draw()
    texts = _overlay_texts(ax)
    small = [t for t in texts if t.get_text() == "0.15"]
    assert small and all(t.get_verticalalignment() == "top" for t in small)
    assert {mcolors.to_hex(t.get_color()) for t in texts} == {mcolors.to_hex("navy")}
    plt.close(fig)


def test_corrplot_auto_overlay_colour_follows_placement():
    # Automatic numbers are black (white on 0.9's dark circle, no outline)
    # while centred on a glyph and take their sign colour once moved below one.
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt

    from causalts.plotting import corrplot

    corr = np.array([[1.0, -0.15, 0.9], [-0.15, 1.0, 0.9], [0.9, 0.9, 1.0]])
    fig, ax, _ = corrplot(
        corr, is_corr=True, add_coef=True, figsize=(5, 5), number_cex=0.5
    )
    fig.canvas.draw()
    for t in _overlay_texts(ax):
        assert not t.get_path_effects()
        if t.get_verticalalignment() == "center":
            expected = "#ffffff" if t.get_text() == "0.90" else "#000000"
            assert mcolors.to_hex(t.get_color()) == expected
        else:
            assert t.get_text() == "-0.15"
            assert mcolors.to_hex(t.get_color()) == "#d55e00"
    assert any(t.get_verticalalignment() == "top" for t in _overlay_texts(ax))
    plt.close(fig)


def _corrplot_extra_axes(**kwargs):
    """Axes added to a fresh figure by one corrplot call (1 = colorbar drawn)."""
    import matplotlib.pyplot as plt

    from causalts.plotting import corrplot

    fig, ax = plt.subplots()
    before = len(fig.axes)
    corrplot(_make_frame(), fig_ax=(fig, ax), **kwargs)
    added = len(fig.axes) - before
    plt.close(fig)
    return added


def test_corrplot_colorbar_false_suppresses_for_every_method():
    # 'color' and 'shade' encode magnitude in the fill alone, and still draw no
    # colorbar when the caller passes colorbar=False.
    for method in ("circle", "square", "ellipse", "number", "color", "shade", "pie"):
        assert _corrplot_extra_axes(method=method, colorbar=False) == 0, method


def test_corrplot_colorbar_default_still_draws():
    for method in ("circle", "color", "shade"):
        assert _corrplot_extra_axes(method=method) == 1, method


def test_corrplot_colorbar_false_with_color_only_half():
    assert _corrplot_extra_axes(upper="color", lower="number", colorbar=False) == 0


# ── corr_table / pairs_panel ────────────────────────────────────────────────
def test_corr_table_smoke():
    from causalts.plotting import corr_table

    table = corr_table(_make_frame())
    frame = table.to_frame()
    assert frame.shape[0] == 4
    repr(table)
    table._repr_html_()


def test_corr_table_full_matrix_toggle():
    from causalts.plotting import corr_table

    lower_only = corr_table(_make_frame(), full_matrix=False).to_frame()
    full = corr_table(_make_frame(), full_matrix=True).to_frame()

    def _filled(frame):
        var_cols = frame.columns[-4:] if "M" in frame.columns else frame.columns
        return (frame[var_cols] != "").sum().sum()

    assert _filled(full) > _filled(lower_only)


def test_corr_table_show_n_toggle():
    from causalts.plotting import corr_table

    with_n = corr_table(_make_frame(), show_n=True).to_frame()
    without_n = corr_table(_make_frame(), show_n=False).to_frame()

    assert "M" in with_n.columns and "SD" in with_n.columns
    assert "M" not in without_n.columns


def test_corr_table_dcor_no_stars():
    from causalts.plotting import corr_table

    table = corr_table(_make_frame(), metric="dcor", sig_stars=True)
    assert table.sig_stars is False
    frame = table.to_frame()
    assert not frame.apply(lambda col: col.str.contains(r"\*")).any().any()


def test_corr_table_ci_uses_metric_appropriate_se():
    from causalts.plotting.corrplot import _fisher_ci

    r, n = 0.5, 30
    pearson_ci = _fisher_ci(r, n, metric="pearson")
    spearman_ci = _fisher_ci(r, n, metric="spearman")
    kendall_ci = _fisher_ci(r, n, metric="kendall")

    # Spearman/Kendall have a larger variance than Pearson at the same r, n,
    # so their CIs must be wider, not identical to the Pearson interval.
    assert spearman_ci != pearson_ci
    assert kendall_ci != pearson_ci
    pearson_width = pearson_ci[1] - pearson_ci[0]
    spearman_width = spearman_ci[1] - spearman_ci[0]
    assert spearman_width > pearson_width


def test_corr_table_html_escapes_variable_names():
    import pandas as pd

    from causalts.plotting import corr_table

    df = pd.DataFrame({"A<script>": [1, 2, 3, 4], "B&C": [4, 3, 2, 1]}, dtype=float)
    html = corr_table(df)._repr_html_()

    assert "<script>" not in html
    assert "A&lt;script&gt;" in html
    assert "B&amp;C" in html


def test_corr_table_pvalues_accepts_ndarray():
    import numpy as np
    import pandas as pd

    from causalts.plotting import corr_table

    df = pd.DataFrame({"A": [1.0, 2.0, 3.0, 4.0], "B": [4.0, 3.0, 2.0, 1.0]})
    pvals = np.array([[0.0, 0.01], [0.01, 0.0]])
    table = corr_table(df, pvalues=pvals)
    assert "*" in table.to_frame().loc["2. B", 1]


def test_corr_table_show_ci_ignored_for_unsupported_metric():
    import numpy as np
    import pandas as pd

    from causalts.plotting import corr_table

    df = pd.DataFrame({"A": [1.0, 2.0, 3.0, 4.0], "B": [4.0, 3.0, 2.0, 1.0]})
    corr = df.corr()
    pvals = pd.DataFrame(
        np.array([[0.0, 0.01], [0.01, 0.0]]), index=corr.index, columns=corr.columns
    )
    table = corr_table(df, metric="dcor", pvalues=pvals, show_ci=True)
    assert table.show_ci is False
    assert "CI" not in table._footnote()
    assert "[" not in table.to_frame().to_string()


def test_corr_table_nan_correlation_is_blank_not_literal_nan():
    import pandas as pd

    from causalts.plotting import corr_table

    df = pd.DataFrame({"A": [1.0, 1.0, 1.0, 1.0], "B": [4.0, 3.0, 2.0, 1.0]})
    frame = corr_table(df, show_ci=True).to_frame()
    assert "nan" not in frame.to_string().lower()


def test_corr_table_nan_mean_sd_is_blank_not_literal_nan():
    import numpy as np
    import pandas as pd

    from causalts.plotting import corr_table

    # A single valid observation makes SD (ddof=1) undefined; an all-NaN
    # column makes both M and SD undefined.
    df = pd.DataFrame({"A": [1.0, np.nan, np.nan, np.nan], "B": [4.0, 3.0, 2.0, 1.0]})
    frame = corr_table(df).to_frame()
    assert "nan" not in frame.to_string().lower()

    df_all_nan = pd.DataFrame(
        {"A": [np.nan, np.nan, np.nan, np.nan], "B": [4.0, 3.0, 2.0, 1.0]}
    )
    frame_all_nan = corr_table(df_all_nan).to_frame()
    assert "nan" not in frame_all_nan.to_string().lower()


def test_corr_table_duplicate_column_names_do_not_crash():
    import pandas as pd

    from causalts.plotting import corr_table

    df = pd.DataFrame(
        [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 10.0]], columns=["A", "A", "B"]
    )
    frame = corr_table(df).to_frame()
    assert frame.shape[0] == 3


def test_corr_table_duplicate_column_names_with_explicit_pvalues_df():
    import pandas as pd

    from causalts.plotting import corr_table

    # r's column order after data.corr() may not match a user-supplied
    # pvalues DataFrame's order; with duplicate labels, pandas' own
    # .reindex() raises on that mismatch (label alignment is ambiguous).
    df = pd.DataFrame(
        [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 10.0]], columns=["A", "A", "B"]
    )
    pvals = pd.DataFrame(
        [[0.0, 0.01, 0.02], [0.01, 0.0, 0.03], [0.02, 0.03, 0.0]],
        columns=["B", "A", "A"],
        index=["B", "A", "A"],
    )
    frame = corr_table(df, pvalues=pvals).to_frame()
    assert frame.shape[0] == 3


def test_fisher_ci_rejects_nonfinite_r():
    from causalts.plotting.corrplot import _fisher_ci

    assert _fisher_ci(float("nan"), 30) is None
    assert _fisher_ci(float("inf"), 30) is None


def test_pairs_panel_infinite_value_does_not_crash():
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    from causalts.plotting import pairs_panel

    df = pd.DataFrame(
        {
            "A": [1.0, 2.0, 3.0, np.inf],
            "B": [4.0, 3.0, 2.0, 1.0],
            "C": [1.0, 2.0, 3.0, 4.0],
            "D": [5.0, 4.0, 3.0, 2.0],
        }
    )
    fig, axes, matrix = pairs_panel(df)
    plt.close(fig)


def test_pairs_panel_constant_column_shows_na_not_nan():
    import matplotlib.pyplot as plt
    import pandas as pd

    from causalts.plotting import pairs_panel

    df = pd.DataFrame(
        {
            "A": [1.0, 1.0, 1.0, 1.0],
            "B": [4.0, 3.0, 2.0, 1.0],
            "C": [1.0, 2.0, 1.0, 2.0],
            "D": [5.0, 4.0, 3.0, 2.0],
        }
    )
    fig, axes, matrix = pairs_panel(df)
    upper_texts = [t.get_text() for ax in axes.flat for t in ax.texts if t.get_text()]
    assert not any("nan" in t.lower() for t in upper_texts)
    plt.close(fig)


def test_pairs_panel_smoke():
    import matplotlib.pyplot as plt

    from causalts.plotting import pairs_panel

    fig, axes, matrix = pairs_panel(_make_frame())
    assert axes.shape == (4, 4)
    assert matrix.shape == (4, 4)
    plt.close(fig)


def test_pairs_panel_wide_data_warns():
    import matplotlib.pyplot as plt
    import pandas as pd

    from causalts.plotting import pairs_panel

    rng = np.random.default_rng(0)
    wide = pd.DataFrame(rng.standard_normal((30, 16)))

    with pytest.warns(UserWarning):
        fig, axes, matrix = pairs_panel(wide)
    plt.close(fig)


def test_pairs_panel_density_overlays_kde_line():
    import matplotlib.pyplot as plt

    from causalts.plotting import pairs_panel

    fig, axes, _ = pairs_panel(_make_frame(), density=True)
    diag_lines = sum(len(axes[i, i].lines) for i in range(4))
    plt.close(fig)

    fig, axes, _ = pairs_panel(_make_frame(), density=False)
    diag_lines_off = sum(len(axes[i, i].lines) for i in range(4))
    plt.close(fig)

    assert diag_lines == 4
    assert diag_lines_off == 0


def test_pairs_panel_edgecolor_toggle():
    import matplotlib.pyplot as plt

    from causalts.plotting import pairs_panel

    fig, axes, _ = pairs_panel(_make_frame(), edgecolor="black")
    scatter_ax = axes[1, 0]
    edgecolors_on = scatter_ax.collections[0].get_edgecolors()
    plt.close(fig)

    fig, axes, _ = pairs_panel(_make_frame(), edgecolor=None)
    scatter_ax = axes[1, 0]
    edgecolors_off = scatter_ax.collections[0].get_edgecolors()
    plt.close(fig)

    assert len(edgecolors_on) > 0
    assert len(edgecolors_off) == 0


def test_compare_graphs_legend_best_location():
    from causalts.plotting import compare_graphs

    g = _make_graph()
    fig, ax = compare_graphs(g, g, var_names=["X", "Y", "Z"])
    fig.canvas.draw()
    legend = ax.get_legend().get_window_extent()
    # "best" picks a spot inside the axes clear of the drawn graph
    assert ax.get_window_extent().contains(*legend.p0)
    assert ax.get_window_extent().contains(*legend.p1)
    for t in ax.texts:
        assert not legend.overlaps(t.get_window_extent())


def test_plot_metrics_summary_rejects_scores():
    # It cast to int8 first, so 0.7 was scored as "no edge" (#165).
    from causalts.plotting.compare import plot_metrics_summary

    gt = np.zeros((2, 2, 2), dtype=int)
    gt[0, 1, 1] = 1
    scores = gt * 0.7
    with pytest.raises(ValueError, match="binary graph"):
        plot_metrics_summary(gt, scores)


def _node_label_texts(ax):
    """Return node label strings drawn at node Ellipse centers."""
    from matplotlib.patches import Ellipse

    centers = {
        (round(float(p.center[0]), 6), round(float(p.center[1]), 6))
        for p in ax.patches
        if isinstance(p, Ellipse)
    }
    return {
        t.get_text()
        for t in ax.texts
        if (round(float(t.get_position()[0]), 6), round(float(t.get_position()[1]), 6))
        in centers
    }


def _make_sample_results(include_C=False):
    """Build lightweight CdnotsResult and CedarResult instances for plot tests."""
    import pandas as pd

    from causalts.cdnots.result import CdnotsResult
    from causalts.cedar.result import CedarResult

    df = pd.DataFrame(np.zeros((10, 3)), columns=["X0", "X1", "X2"])
    d_graph = 4 if include_C else 3
    g = np.zeros((d_graph, d_graph, 2), dtype=np.int8)
    g[0, 1, 1] = 1
    g[1, 2, 1] = 1
    if include_C:
        g[3, 0, 1] = 1

    cdnots_res = CdnotsResult(
        graph=None,
        cg_tig=g,
        pvalue_matrix=np.ones_like(g, dtype=float),
        pvals=[],
        var_names=list(df.columns),
        num_lags=1,
        lag_list=None,
        include_C=include_C,
        alpha=0.05,
        priority=1,
        stable=False,
        lag_verify_stats=None,
        df=df,
    )
    g_cedar = g[:3, :3, :]
    cedar_res = CedarResult(
        graph=g_cedar,
        val_matrix=g_cedar.astype(float),
        pvalue_matrix=np.ones_like(g_cedar, dtype=float),
        lag_importance=g_cedar.astype(float),
        lag_pvalues=np.ones_like(g_cedar, dtype=float),
        selected_lags=np.ones((3, 3)),
        var_names=list(df.columns),
        max_lag=1,
        alpha_cond1=0.05,
        alpha_cond2=0.05,
        n_tests=0,
        pruned=True,
        df=df,
    )
    return cdnots_res, cedar_res


@pytest.mark.parametrize("kind", ["cdnots", "cdnots_with_c", "cedar"])
@pytest.mark.parametrize("names_kind", ["index", "ndarray"])
def test_result_plot_accepts_index_and_ndarray_var_names(kind, names_kind):
    # Regression test for https://github.com/bloomberg/causal-ts/issues/207.
    import matplotlib.pyplot as plt
    import pandas as pd
    from matplotlib.figure import Figure

    include_C = kind == "cdnots_with_c"
    cdnots_res, cedar_res = _make_sample_results(include_C=include_C)
    res = cedar_res if kind == "cedar" else cdnots_res

    override = ["A", "B", "D"]
    var_names = (
        pd.DataFrame(columns=override).columns
        if names_kind == "index"
        else np.array(override)
    )

    fig, ax = res.plot(var_names=var_names)
    try:
        assert isinstance(fig, Figure)
        expected = set(override) | ({"C"} if include_C else set())
        assert _node_label_texts(ax) == expected
    finally:
        plt.close(fig)


@pytest.mark.parametrize("kind", ["cdnots", "cdnots_with_c", "cedar"])
@pytest.mark.parametrize("empty_kind", ["none", "list", "index", "ndarray"])
def test_result_plot_empty_and_none_var_names_fall_back(kind, empty_kind):
    import matplotlib.pyplot as plt
    import pandas as pd
    from matplotlib.figure import Figure

    include_C = kind == "cdnots_with_c"
    cdnots_res, cedar_res = _make_sample_results(include_C=include_C)
    res = cedar_res if kind == "cedar" else cdnots_res

    if empty_kind == "none":
        fig, ax = res.plot()
    else:
        empty = (
            []
            if empty_kind == "list"
            else (pd.Index([]) if empty_kind == "index" else np.array([]))
        )
        fig, ax = res.plot(var_names=empty)

    try:
        assert isinstance(fig, Figure)
        expected = set(res.var_names) | ({"C"} if include_C else set())
        assert _node_label_texts(ax) == expected
    finally:
        plt.close(fig)


def test_causal_result_plot_handles_none_and_index_self_var_names():
    import matplotlib.pyplot as plt
    import pandas as pd
    from matplotlib.figure import Figure

    from causalts.result import CausalResult

    res = CausalResult.__new__(CausalResult)
    res.cg_tig = _make_graph()
    res.var_names = None

    fig, ax = res.plot()
    try:
        assert isinstance(fig, Figure)
        assert _node_label_texts(ax) == {"0", "1", "2"}
    finally:
        plt.close(fig)

    res.var_names = pd.Index(["P", "Q", "R"])
    fig, ax = res.plot()
    try:
        assert isinstance(fig, Figure)
        assert _node_label_texts(ax) == {"P", "Q", "R"}
    finally:
        plt.close(fig)


@pytest.mark.parametrize(
    "names_kind",
    ["index", "ndarray", "none", "empty_list", "empty_index", "empty_ndarray"],
)
def test_tigramite_result_plot_marks_accepts_array_like_var_names(names_kind):
    import matplotlib.pyplot as plt
    import pandas as pd
    from matplotlib.figure import Figure

    from causalts.tigramite_result import TigramiteResult

    df = pd.DataFrame(np.zeros((10, 3)), columns=["X0", "X1", "X2"])
    g = _make_graph()
    marks = np.full((3, 3, 2), "", dtype="<U3")
    marks[0, 1, 1] = "-->"
    marks[1, 2, 0] = "o-o"
    marks[2, 1, 0] = "o-o"
    res = TigramiteResult(g, df, {"method": "pcmciplus", "graph_raw": marks})

    override = ["A", "B", "D"]
    if names_kind == "index":
        arg, expected = pd.Index(override), set(override)
    elif names_kind == "ndarray":
        arg, expected = np.array(override), set(override)
    elif names_kind == "none":
        arg, expected = None, {"X0", "X1", "X2"}
    elif names_kind == "empty_list":
        arg, expected = [], {"X0", "X1", "X2"}
    elif names_kind == "empty_index":
        arg, expected = pd.Index([]), {"X0", "X1", "X2"}
    else:
        arg, expected = np.array([]), {"X0", "X1", "X2"}

    fig, ax = res.plot(var_names=arg)
    try:
        assert isinstance(fig, Figure)
        assert _node_label_texts(ax) == expected
    finally:
        plt.close(fig)


@pytest.mark.parametrize(
    "names_kind, expected_x",
    [
        ("index", ["a", "b"]),
        ("ndarray", ["a", "b"]),
        ("none", ["X0", "X1"]),
        ("empty_list", ["X0", "X1"]),
        ("empty_index", ["X0", "X1"]),
        ("empty_ndarray", ["X0", "X1"]),
    ],
)
@pytest.mark.grace
def test_stability_selector_plot_stability_path_var_names(names_kind, expected_x):
    import matplotlib.pyplot as plt
    import pandas as pd
    from matplotlib.figure import Figure

    from causalts.grace.gated_discovery import StabilitySelector

    sel = StabilitySelector(num_vars=2, max_lag=1)
    a = np.zeros((2, 2, 2), dtype=np.int8)
    a[0, 0, 1] = 1
    sel._selections = [a, a, np.zeros_like(a)]
    sel._lambda_values = [0.01, 0.01, 1.0]
    sel._stability_scores = np.mean(sel._selections[:2], axis=0)

    if names_kind == "index":
        arg = pd.Index(["a", "b"])
    elif names_kind == "ndarray":
        arg = np.array(["a", "b"])
    elif names_kind == "none":
        arg = None
    elif names_kind == "empty_list":
        arg = []
    elif names_kind == "empty_index":
        arg = pd.Index([])
    else:
        arg = np.array([])

    fig = sel.plot_stability_path(var_names=arg)
    try:
        assert isinstance(fig, Figure)
        right = fig.axes[1]
        assert [t.get_text() for t in right.get_xticklabels()] == expected_x
        assert [t.get_text() for t in right.get_yticklabels()] == [
            f"{expected_x[1]}_L1"
        ]
    finally:
        plt.close(fig)


@pytest.mark.parametrize("names_kind", ["index", "ndarray"])
@pytest.mark.parametrize("target_node", [0, [0, 2]])
def test_plot_graph_target_node_with_index_or_ndarray_var_names(
    names_kind, target_node
):
    import matplotlib.pyplot as plt
    import pandas as pd
    from matplotlib.figure import Figure

    from causalts.plotting import plot_graph

    g = _make_graph()
    names = ["X", "Y", "Z"]
    var_names = pd.Index(names) if names_kind == "index" else np.array(names)

    fig, ax = plot_graph(g, var_names=var_names, target_node=target_node)
    try:
        assert isinstance(fig, Figure)
        assert _node_label_texts(ax) == set(names)
    finally:
        plt.close(fig)


# ---- plot_lag_metrics styles -------------------------------------------------


def _lag_style_graphs():
    rng = np.random.default_rng(1)
    gt = (rng.random((6, 6, 4)) < 0.25).astype(int)
    disc = gt.copy()
    flip = rng.random(gt.shape) < 0.15
    disc[flip] = 1 - disc[flip]
    return gt, disc


# Values 0.1 .. 1.0 plus a NaN cell (row 1, lag 2) and a zero (row 0, lag 0).
_LAG_GRID = np.array([[0.0, 0.1, 0.2, 0.3], [0.4, 0.6, np.nan, 1.0]])


def _glyph_grid(style, **kwargs):
    import matplotlib.pyplot as plt

    from causalts.plotting.compare import _plot_lag_metric_glyphs

    fig, ax = plt.subplots(figsize=(6, 4))
    _plot_lag_metric_glyphs(_LAG_GRID, ["a", "b"], style, fig_ax=(fig, ax), **kwargs)
    fig.canvas.draw()
    return fig, ax


def _cell_texts(ax):
    """{(row, lag): text artist} for the value labels on a glyph grid."""
    return {
        (round(t.get_position()[1]), round(t.get_position()[0])): t for t in ax.texts
    }


def test_plot_lag_metrics_default_is_the_heatmap():
    import matplotlib.pyplot as plt

    from causalts.plotting import plot_lag_metrics

    gt, disc = _lag_style_graphs()
    _, ax = plot_lag_metrics(gt, disc)
    _, ax_explicit = plot_lag_metrics(gt, disc, style="heatmap")
    for a in (ax, ax_explicit):
        # The heatmap path is unchanged: one image, fixed bold labels, no glyphs.
        assert len(a.images) == 1
        assert not a.collections and not a.patches
        assert len(a.texts) == 3 * 4
        assert {t.get_fontsize() for t in a.texts} == {10}
        assert {t.get_fontweight() for t in a.texts} == {"bold"}
    np.testing.assert_array_equal(
        ax.images[0].get_array(), ax_explicit.images[0].get_array()
    )
    plt.close("all")


def test_plot_lag_metrics_rejects_unknown_style():
    from causalts.plotting import plot_lag_metrics

    gt, disc = _lag_style_graphs()
    with pytest.raises(ValueError, match="style"):
        plot_lag_metrics(gt, disc, style="ellipse")


@pytest.mark.parametrize("style", ["circle", "square", "number"])
def test_plot_lag_metrics_styles_show_the_heatmap_values(style):
    import matplotlib.pyplot as plt

    from causalts.plotting import plot_lag_metrics

    gt, disc = _lag_style_graphs()
    _, heat = plot_lag_metrics(gt, disc)
    expected = heat.images[0].get_array()
    _, ax = plot_lag_metrics(gt, disc, style=style, annotate_numbers=True)
    assert not ax.images
    assert ax.get_aspect() == 1.0
    labels = [t.get_text() for t in ax.get_yticklabels()]
    assert labels == ["Precision", "Recall", "F1"]
    texts = _cell_texts(ax)
    for (row, lag), t in texts.items():
        assert t.get_text() == f"{expected[row, lag]:.2f}"
    if style != "number":
        (collection,) = ax.collections
        colored = expected[expected > 0]
        np.testing.assert_allclose(np.sort(collection.get_array()), np.sort(colored))
    plt.close("all")


@pytest.mark.parametrize("style", ["circle", "square"])
def test_plot_lag_metrics_glyph_area_is_proportional_to_value(style):
    import matplotlib.pyplot as plt

    _, ax = _glyph_grid(style)
    (collection,) = ax.collections
    values = np.asarray(collection.get_array())
    # Zero and NaN cells draw nothing.
    finite = _LAG_GRID[np.isfinite(_LAG_GRID)]
    np.testing.assert_allclose(np.sort(values), np.sort(finite[finite > 0]))
    widths = []
    for path in collection.get_paths():
        ext = path.get_extents()
        widths.append(ext.width)
    widths = np.asarray(widths)
    np.testing.assert_allclose(widths, 0.9 * np.sqrt(values), rtol=1e-6)
    # Colour scale is fixed to [0, 1], as in the heatmap.
    assert collection.norm.vmin == 0 and collection.norm.vmax == 1
    assert not ax.texts
    plt.close("all")


def test_plot_lag_metrics_number_sizes_grow_with_value():
    import matplotlib.pyplot as plt

    from causalts.plotting.corrplot import _MAX_NUMBER_FILL, _cell_width_points

    fig, ax = _glyph_grid("number")
    texts = _cell_texts(ax)
    assert (1, 2) not in texts  # NaN cell blank
    order = sorted(texts, key=lambda k: _LAG_GRID[k])
    sizes = [texts[k].get_fontsize() for k in order]
    assert all(b >= a for a, b in zip(sizes, sizes[1:]))
    assert sizes[-1] > sizes[0]
    # Every number keeps a margin to the cell edge.
    renderer = fig.canvas.get_renderer()
    cell_px = _cell_width_points(ax) * fig.dpi / 72.0
    for t in texts.values():
        assert t.get_window_extent(renderer).width <= _MAX_NUMBER_FILL * cell_px + 0.5
    assert len(fig.axes) == 1  # sign-coloured numbers: no colormap colorbar
    plt.close("all")


def test_plot_lag_metrics_number_scale_opt_out():
    import matplotlib.pyplot as plt

    from causalts.plotting.corrplot import _NUMBER_FONTSIZE_FIXED

    fig, ax = _glyph_grid("number", scale_numbers=False)
    texts = _cell_texts(ax)
    assert len(texts) == np.isfinite(_LAG_GRID).sum()
    assert {t.get_fontsize() for t in texts.values()} == {_NUMBER_FONTSIZE_FIXED}
    assert len(fig.axes) == 2  # coloured by the colormap: colorbar kept
    plt.close("all")


@pytest.mark.parametrize("style", ["circle", "square"])
def test_plot_lag_metrics_annotate_numbers(style):
    import matplotlib.pyplot as plt

    from causalts.plotting.corrplot import _COEF_FONTSIZE_FIXED

    _, ax = _glyph_grid(style, annotate_numbers=True)
    texts = _cell_texts(ax)
    assert (1, 2) not in texts
    assert len(texts) == np.isfinite(_LAG_GRID).sum()
    # Numbers centred on a glyph grow with it (small dots get theirs below).
    centred = sorted(
        (k for k, t in texts.items() if t.get_verticalalignment() == "center"),
        key=lambda k: _LAG_GRID[k],
    )
    assert len(centred) >= 3
    sizes = [texts[k].get_fontsize() for k in centred]
    assert all(b >= a for a, b in zip(sizes, sizes[1:]))
    assert sizes[-1] > sizes[0]
    plt.close("all")

    _, ax = _glyph_grid(style, annotate_numbers=True, scale_numbers=False)
    texts = _cell_texts(ax)
    assert {t.get_fontsize() for t in texts.values()} == {_COEF_FONTSIZE_FIXED}
    plt.close("all")


@pytest.mark.parametrize(
    "style, kwargs", [("number", {}), ("circle", {"annotate_numbers": True})]
)
def test_plot_lag_metrics_scaled_numbers_are_plain_black(style, kwargs):
    # Values are never negative, so no sign colours, and no white outline on
    # the glyphs: black numbers at regular weight, on a glyph or beside it,
    # except white on the darkest glyph (1.0).
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt

    _, ax = _glyph_grid(style, **kwargs)
    cells = _cell_texts(ax)
    texts = cells.values()
    assert texts
    dark = {(1, 3)} if style != "number" else set()
    for k, t in cells.items():
        expected = "#ffffff" if k in dark else "#000000"
        assert mcolors.to_hex(t.get_color()) == expected
    assert all(t.get_fontweight() == "normal" for t in texts)
    assert not any(t.get_path_effects() for t in texts)
    plt.close("all")


def _c_node_fills(**plot_kwargs):
    import matplotlib.pyplot as plt
    from matplotlib.colors import same_color
    from matplotlib.patches import Ellipse

    from causalts import discover_df
    from causalts.plotting._theme import theme_color
    from causalts.synthetic_data.synthetic_datasets import load_dataset

    df = load_dataset("tutorial", seed=7)["df"]
    res = discover_df(
        df,
        algorithm="cdnots",
        ci_test="parcorr",
        max_lag=2,
        include_C=True,
        c_preset="linear",
    )
    fig, ax = res.plot(**plot_kwargs)
    fill = theme_color(None, "c_node")
    nodes = [p for p in ax.patches if isinstance(p, Ellipse)]
    n_c = sum(same_color(p.get_facecolor(), fill) for p in nodes)
    plt.close("all")
    return n_c, len(nodes)


def test_result_plot_fills_c_nodes():
    n_c, n_nodes = _c_node_fills()
    assert n_c == 1 and n_nodes == 7
    assert _c_node_fills(exclude_C=True)[0] == 0
    # A caller's special_nodes replaces the default.
    assert _c_node_fills(special_nodes={("X0", 0): "red"})[0] == 0


def test_result_plot_keys_c_fill_by_name_with_integer_columns(monkeypatch):
    # plot_graph resolves special_nodes keys as names first; with integer
    # column labels an index key could colour a variable instead of C.
    import causalts.plotting._core as core
    from causalts import discover_df
    from causalts.synthetic_data.synthetic_datasets import load_dataset

    df = load_dataset("tutorial", seed=7)["df"]
    df.columns = range(1, df.shape[1] + 1)
    res = discover_df(
        df,
        algorithm="cdnots",
        ci_test="parcorr",
        max_lag=2,
        include_C=True,
        c_preset="linear",
    )
    seen = {}
    monkeypatch.setattr(core, "plot_graph", lambda **kw: seen.update(kw))
    res.plot()
    assert set(seen["special_nodes"]) == {(name, 0) for name in res.c_node_names}


def test_plot_pvalue_distribution_log_scale_warns_on_zero_pvalue():
    import warnings

    from causalts.plotting import plot_pvalue_distribution

    gt = np.zeros((3, 3, 2), dtype=bool)
    gt[0, 1, 1] = True
    pvals = np.full((3, 3, 2), 0.3)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        plot_pvalue_distribution(pvals, gt, log_scale=True)
    pvals[0, 1, 1] = 0.0
    with pytest.warns(UserWarning, match="1 p-value.*exactly 0"):
        _, ax = plot_pvalue_distribution(pvals, gt, log_scale=True)
    # The figure is as before: zeros still drawn at 1e-300.
    assert ax.patches[0].get_x() == pytest.approx(1e-300)
    import matplotlib.pyplot as plt

    plt.close("all")


def test_malformed_plot_inputs_get_clear_errors():
    # Each call below already failed with an IndexError / KeyError /
    # AttributeError / unpacking error; only the message is new.
    from causalts.plotting import (
        compare_graphs,
        corr_table,
        plot_graph,
        plot_lagfuncs,
        plot_pvalue_distribution,
    )

    g = np.zeros((3, 3, 2), dtype=int)
    g[0, 1, 1] = 1
    shape_msg = r"graph must have shape \(N, N\) or \(N, N, tau_max \+ 1\)"
    for bad in ("abc", np.zeros(3), np.zeros((3, 2, 2)), np.ones((2, 3))):
        with pytest.raises(ValueError, match=shape_msg):
            plot_graph(bad)
    with pytest.raises(ValueError, match="node_pos must be"):
        plot_graph(g, node_pos={"x": [0, 1, 2]})
    with pytest.raises(ValueError, match="node_pos must be"):
        plot_graph(g, node_pos={"x": [0, 1], "y": [0, 1]})
    with pytest.raises(ValueError, match=r"val_matrix must have shape"):
        plot_lagfuncs(np.zeros((3, 3)))
    with pytest.raises(ValueError, match="var_names has 1 entries"):
        compare_graphs(g, g, var_names=["a"])
    # Fewer or more variables, or another lag depth: all failed with a NumPy
    # broadcast/indexing error before.
    for bad in ((2, 2, 2), (4, 4, 2), (3, 3, 3), (3, 3, 1)):
        with pytest.raises(ValueError, match="pvalue_matrix has shape"):
            plot_pvalue_distribution(np.zeros(bad), g)
        with pytest.raises(ValueError, match="pvalue_matrix has shape"):
            plot_pvalue_distribution(np.zeros(bad), g, graph_discovered=g)
    X = np.random.default_rng(0).normal(size=(30, 3))
    with pytest.raises(TypeError, match=r"pass pd.DataFrame\(data\)"):
        corr_table(X)
    # Calls that work today keep working.
    compare_graphs(g, g, var_names=list("abcd"))
    plot_pvalue_distribution(np.zeros((3, 3, 2)), g[:, :, :1])
    corr_table(X, metric="dcor")
    corr_table(X, pvalues=np.zeros((3, 3)))
    import matplotlib.pyplot as plt

    plt.close("all")
