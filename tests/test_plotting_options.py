# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for the graph-plot options: label modes and placement, present-only
legends, highlight/fade, per-node colours, latent nodes and node size."""

import itertools

import matplotlib
import pytest

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from causalts.plotting import compare_graphs  # noqa: E402

NAMES8 = ["Temp", "Demand", "Price", "Supply", "Inventory", "Rate", "FX", "C"]


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _crowded8():
    """An 8-node graph with multi-lag, mixed TP/FP/FN and crossing edges."""
    gt = np.zeros((8, 8, 4), dtype=int)
    for i, j, t in [
        (0, 1, 1),
        (0, 1, 2),
        (1, 2, 1),
        (2, 3, 1),
        (3, 4, 2),
        (4, 2, 1),
        (5, 6, 1),
        (6, 2, 3),
        (7, 0, 1),
        (7, 5, 1),
        (1, 4, 0),
        (5, 2, 2),
        (2, 6, 1),
        (3, 1, 3),
        (0, 0, 1),
        (2, 2, 1),
    ]:
        gt[i, j, t] = 1
    disc = gt.copy()
    disc[0, 1, 2], disc[0, 1, 3] = 0, 1  # FN and FP on one pair
    disc[6, 2, 3], disc[6, 2, 1] = 0, 1
    disc[4, 5, 1] = disc[2, 4, 1] = disc[7, 6, 2] = 1  # FP
    disc[3, 4, 2], disc[3, 4, 1] = 0, 1  # wrong lag
    return gt, disc


# A tight layout so that labels collide unless they are moved.
POS8 = {
    "x": np.array([0.9, 0.3, -0.4, -0.6, -0.1, -0.2, -0.8, 0.6]),
    "y": np.array([-0.1, 0.4, 0.0, 0.6, 0.7, -0.7, -0.6, -0.8]),
}


def _labels(ax):
    """Lag-label texts (the bold haloed ones; node names are plain)."""
    return [t for t in ax.texts if t.get_path_effects() and t.get_text()]


# ---------------------------------------------------------------------------
# Item 2: label collisions and modes
# ---------------------------------------------------------------------------


def _overlapping_pairs(fig, labels):
    fig.canvas.draw()
    boxes = [t.get_window_extent() for t in labels]
    return [
        (a.get_text(), b.get_text())
        for (a, ba), (b, bb) in itertools.combinations(zip(labels, boxes), 2)
        if min(ba.x1, bb.x1) - max(ba.x0, bb.x0) > 0
        and min(ba.y1, bb.y1) - max(ba.y0, bb.y0) > 0
    ]


@pytest.mark.parametrize("show_self_loops", [False, True])
def test_compare_graphs_avoid_label_overlap(show_self_loops):
    gt, disc = _crowded8()
    kw = dict(
        var_names=NAMES8,
        node_pos=POS8,
        figsize=(4, 4),
        show_self_loops=show_self_loops,
    )
    fig, ax = compare_graphs(gt, disc, **kw)
    assert _overlapping_pairs(fig, _labels(ax))  # the fixture is crowded
    fig, ax = compare_graphs(gt, disc, avoid_label_overlap=True, **kw)
    labels = _labels(ax)
    assert len(labels) >= 15
    assert _overlapping_pairs(fig, labels) == []


def test_declutter_slides_a_label_along_its_edge_first():
    from causalts.plotting._labels import LabelRecord, declutter_labels

    fig, ax = plt.subplots(figsize=(4, 4))
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.5, 0.5)
    curve = np.column_stack([np.linspace(0, 1, 50), np.zeros(50)])
    a = ax.text(0.5, 0.0, "first", ha="center", va="center")
    b = ax.text(0.5, 0.0, "second", ha="center", va="center")
    declutter_labels(ax, [LabelRecord(a, curve, 0.5), LabelRecord(b, curve, 0.5)])
    assert a.get_position() == pytest.approx((0.5, 0.0))
    x, y = b.get_position()
    assert y == pytest.approx(0.0, abs=1e-9)  # still on its edge
    assert x != pytest.approx(0.5)
    assert _overlapping_pairs(fig, [a, b]) == []


def test_declutter_moves_a_label_off_its_edge_rather_than_onto_a_node():
    # Every spot along this short edge covers the node, so the label is
    # nudged off the edge instead of being left on top of the node.
    from causalts.plotting._labels import LabelRecord, declutter_labels

    fig, ax = plt.subplots(figsize=(4, 4))
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.5, 0.5)
    curve = np.column_stack([np.linspace(0.45, 0.55, 20), np.zeros(20)])
    node = ax.text(0.5, 0.0, "NODE NAME", ha="center", va="center", fontsize=14)
    lab = ax.text(0.5, 0.0, "1", ha="center", va="center")
    fig.canvas.draw()
    declutter_labels(
        ax, [LabelRecord(lab, curve, 0.5)], obstacles=[node.get_window_extent().extents]
    )
    assert _overlapping_pairs(fig, [node, lab]) == []


def _covers_a_node(fig, ax, labels):
    """(label, node name) pairs whose boxes overlap, circles included."""
    fig.canvas.draw()
    names = [t for t in ax.texts if not t.get_path_effects() and t.get_text()]
    nodes = [
        (p, p.get_window_extent()) for p in ax.patches if type(p).__name__ == "Ellipse"
    ]
    nodes += [(t, t.get_window_extent()) for t in names]
    hits = []
    for lab in labels:
        b = lab.get_window_extent()
        for _, nb in nodes:
            if min(b.x1, nb.x1) > max(b.x0, nb.x0) and min(b.y1, nb.y1) > max(
                b.y0, nb.y0
            ):
                hits.append(lab.get_text())
    return hits


@pytest.mark.parametrize("split", [False, True])
def test_compare_graphs_avoid_label_overlap_keeps_labels_off_nodes(split):
    gt, disc = _crowded8()
    fig, ax = compare_graphs(
        gt,
        disc,
        var_names=NAMES8,
        node_pos=POS8,
        figsize=(4, 4),
        split_mixed_labels=split,
        avoid_label_overlap=True,
    )
    labels = _labels(ax)
    assert labels
    assert _overlapping_pairs(fig, labels) == []
    assert _covers_a_node(fig, ax, labels) == []


def test_compare_graphs_callable_labels_use_link_label_font():
    gt, disc = _crowded8()
    kw = dict(var_names=NAMES8, node_pos=POS8, link_label_fontsize=9)
    _, ax = compare_graphs(gt, disc, **kw)
    default = _labels(ax)
    _, ax = compare_graphs(gt, disc, link_labels=lambda e: f"lag {e['label']}", **kw)
    custom = _labels(ax)
    assert custom and all(t.get_text().startswith("lag ") for t in custom)
    assert {t.get_fontsize() for t in custom} == {t.get_fontsize() for t in default}
    assert {t.get_fontweight() for t in custom} == {"normal"}
    assert {t.get_fontweight() for t in default} == {"bold"}


def test_compare_graphs_label_modes():
    gt, disc = _crowded8()
    kw = dict(var_names=NAMES8, node_pos=POS8)
    _, ax = compare_graphs(gt, disc, **kw)
    every = sorted(t.get_text() for t in _labels(ax))
    assert "1✓,3✗" in every

    _, ax = compare_graphs(gt, disc, link_labels="none", **kw)
    assert _labels(ax) == []

    _, ax = compare_graphs(gt, disc, link_labels="errors", **kw)
    errors = sorted(t.get_text() for t in _labels(ax))
    # FP edges (4->5, 2->4, 7->6), FN edges (0->1 lag 2, 6->2 lag 3, 3->4
    # lag 2) and the FP lags of the mixed edges; no TP-only edge.
    assert errors == sorted(["1", "1", "2", "2", "3", "2", "3✗", "1✗"] + ["1✗"])
    assert len(errors) < len(every)

    with pytest.raises(ValueError, match="link_labels"):
        compare_graphs(gt, disc, link_labels="some", **kw)


def test_compare_graphs_split_mixed_labels():
    gt, disc = _crowded8()
    _, ax = compare_graphs(
        gt, disc, var_names=NAMES8, node_pos=POS8, split_mixed_labels=True
    )
    texts = [t.get_text() for t in _labels(ax)]
    assert "1✓" in texts and "3✗" in texts
    assert "1✓,3✗" not in texts


def test_compare_graphs_label_formatter():
    gt, disc = _crowded8()
    seen = []

    def fmt(e):
        seen.append(e)
        if e["fp_lags"] and e["true_lags"]:
            fp = ",".join(map(str, e["fp_lags"]))
            truth = ",".join(map(str, e["true_lags"]))
            return f"lag {fp} ✗ (truth {truth})"
        return None

    _, ax = compare_graphs(gt, disc, var_names=NAMES8, node_pos=POS8, link_labels=fmt)
    texts = sorted(t.get_text() for t in _labels(ax))
    assert "lag 1 ✗ (truth 2)" in texts  # Supply -> Inventory
    assert "lag 3 ✗ (truth 1,2)" in texts  # Temp -> Demand
    assert all(t.startswith("lag ") for t in texts)
    first = next(e for e in seen if (e["i"], e["j"]) == (3, 4) and e["fp_lags"])
    assert (first["source"], first["target"]) == ("Supply", "Inventory")
    assert first["status"] == "mixed" and first["true_lags"] == [2]

    # A list draws several labels along the edge.
    _, ax = compare_graphs(
        gt,
        disc,
        node_pos=POS8,
        link_labels=lambda e: ["a", "b"] if e["i"] == 7 else None,
    )
    assert sorted(t.get_text() for t in _labels(ax)) == ["a"] * 3 + ["b"] * 3


# ---------------------------------------------------------------------------
# Item 3: present-only legend and legend handles
# ---------------------------------------------------------------------------


def _legend_labels(ax):
    return [t.get_text() for t in ax.get_legend().get_texts()]


def test_compare_graphs_legend_lists_only_present_categories():
    gt = np.zeros((3, 3, 2), dtype=int)
    gt[0, 1, 1] = gt[1, 2, 1] = 1
    disc = gt.copy()
    disc[2, 0, 1] = 1  # one FP, no FN
    _, ax = compare_graphs(gt, disc, node_layout="circular")
    assert len(_legend_labels(ax)) == 3  # default unchanged
    _, ax = compare_graphs(gt, disc, node_layout="circular", legend_entries="present")
    assert _legend_labels(ax) == ["TP (correct)", "FP (spurious)"]
    _, ax = compare_graphs(gt, gt, node_layout="circular", legend_entries="present")
    assert _legend_labels(ax) == ["TP (correct)"]
    missed = np.zeros_like(gt)
    _, ax = compare_graphs(gt, missed, node_layout="circular", legend_entries="present")
    assert _legend_labels(ax) == ["FN (missed)"]
    with pytest.raises(ValueError, match="legend_entries"):
        compare_graphs(gt, disc, legend_entries="some")


def test_compare_graphs_present_legend_counts_self_loops_only_when_drawn():
    gt = np.zeros((2, 2, 2), dtype=int)
    gt[0, 1, 1] = gt[0, 0, 1] = 1
    disc = gt.copy()
    disc[0, 0, 1] = 0  # a missed self-link
    kw = dict(node_layout="circular", legend_entries="present")
    _, ax = compare_graphs(gt, disc, **kw)
    assert _legend_labels(ax) == ["TP (correct)"]
    _, ax = compare_graphs(gt, disc, show_self_loops=True, **kw)
    assert _legend_labels(ax) == ["TP (correct)", "FN (missed)"]


def test_compare_graphs_returns_legend_handles_for_a_shared_legend():
    gt, disc = _crowded8()
    fig, axes = plt.subplots(1, 2)
    handles = []
    for ax, graph in zip(axes, (gt, disc)):
        out = compare_graphs(
            gt,
            graph,
            fig_ax=(fig, ax),
            node_pos=POS8,
            show_legend=False,
            legend_entries="present",
            return_legend_handles=True,
            return_pos=True,
        )
        assert len(out) == 4 and out[:2] == (fig, ax)
        assert ax.get_legend() is None
        handles.append(out[3])
    assert [h.get_label() for h in handles[0]] == ["TP (correct)"]
    assert [h.get_label() for h in handles[1]] == [
        "TP (correct)",
        "FP (spurious)",
        "FN (missed)",
    ]
    shared = {h.get_label(): h for hs in handles for h in hs}
    legend = fig.legend(handles=list(shared.values()))
    assert len(legend.get_texts()) == 3
    fig2, ax2, h2 = compare_graphs(gt, disc, node_pos=POS8, return_legend_handles=True)
    assert len(h2) == 3


# ---------------------------------------------------------------------------
# Item 4: highlight and fade
# ---------------------------------------------------------------------------


def _strokes(ax):
    """Visible edge patches (helpers have alpha 0 or 1e-8), self-loops too."""
    from matplotlib.patches import FancyArrowPatch

    return [
        p
        for p in ax.patches + [a for a in ax.artists]
        if isinstance(p, FancyArrowPatch)
        and (p.get_alpha() is None or p.get_alpha() > 1e-6)
    ]


def _ends(arrow):
    """(tail x, head x) of a non-loop arrow, from its patches."""
    return round(arrow.patchA.center[0], 6), round(arrow.patchB.center[0], 6)


def _chain_graph():
    g = np.zeros((4, 4, 3), dtype=int)
    g[0, 1, 1] = g[1, 2, 1] = g[2, 3, 2] = 1
    g[0, 1, 2] = 1
    return g


LINE = {"x": np.array([0.0, 1.0, 2.0, 3.0]), "y": np.array([0.0, 0.3, 0.0, 0.3])}
ABCD = ["A", "B", "C", "D"]


def _alpha(artist):
    a = artist.get_alpha()
    return 1.0 if a is None else a


def _node_alpha(ax):
    from matplotlib.patches import Ellipse

    return {round(p.center[0]): _alpha(p) for p in ax.patches if isinstance(p, Ellipse)}


def _name_alpha(ax, names=ABCD):
    return {t.get_text(): _alpha(t) for t in ax.texts if t.get_text() in names}


def test_plot_graph_highlight_edges_fades_the_rest():
    from causalts.plotting import plot_graph

    _, ax = plot_graph(
        _chain_graph(),
        var_names=ABCD,
        node_pos=LINE,
        highlight_edges=[("B", "C", 1)],
        fade_alpha=0.25,
    )
    by_ends = {_ends(a): _alpha(a) for a in _strokes(ax)}
    assert by_ends == {(0, 1): 0.25, (1, 2): 1.0, (2, 3): 0.25}
    assert _node_alpha(ax) == {0: 0.25, 1: 1.0, 2: 1.0, 3: 0.25}
    assert _name_alpha(ax) == {"A": 0.25, "B": 1.0, "C": 1.0, "D": 0.25}
    labels = {t.get_text(): _alpha(t) for t in _labels(ax)}
    assert labels == {"2,1": 0.25, "1": 1.0, "2": 0.25}

    # A lag the arrow does not carry highlights nothing on it.
    _, ax = plot_graph(
        _chain_graph(), var_names=ABCD, node_pos=LINE, highlight_edges=[(1, 2, 2)]
    )
    assert all(_alpha(a) == 0.2 for a in _strokes(ax))


def test_plot_graph_no_highlight_keeps_full_alpha():
    from causalts.plotting import plot_graph

    _, ax = plot_graph(_chain_graph(), var_names=ABCD, node_pos=LINE)
    assert {_alpha(a) for a in _strokes(ax)} == {1.0}
    assert set(_node_alpha(ax).values()) == {1.0}


def test_plot_graph_target_node_with_highlight_incident():
    from matplotlib.colors import to_rgba

    from causalts.plotting import plot_graph

    _, ax = plot_graph(
        _chain_graph(),
        var_names=ABCD,
        node_pos=LINE,
        target_node="B",
        target_in_color="blue",
        target_out_color="red",
        highlight_incident=True,
    )
    strokes = {_ends(a): a for a in _strokes(ax)}
    # Links of the target keep the target colours, in full.
    assert strokes[(0, 1)].get_facecolor() == to_rgba("blue")
    assert strokes[(1, 2)].get_facecolor() == to_rgba("red")
    assert _alpha(strokes[(0, 1)]) == _alpha(strokes[(1, 2)]) == 1.0
    assert _alpha(strokes[(2, 3)]) == 0.2  # not linked to B
    assert _node_alpha(ax) == {0: 1.0, 1: 1.0, 2: 1.0, 3: 0.2}
    fills = {
        round(p.center[0]): p.get_facecolor() for p in ax.patches if hasattr(p, "width")
    }
    assert fills[1] == to_rgba("#4CAF50")  # the target colour stays


def test_plot_graph_target_highlight_with_integer_names():
    from causalts.plotting import plot_graph

    # Integer names in another order: target_node=0 is index 0, and the
    # highlight must not read that index again as the name 0 (index 3).
    _, ax = plot_graph(
        _chain_graph(),
        var_names=[1, 2, 3, 0],
        node_pos=LINE,
        target_node=0,
        highlight_incident=True,
    )
    by_ends = {_ends(a): _alpha(a) for a in _strokes(ax)}
    assert by_ends == {(0, 1): 1.0, (1, 2): 0.2, (2, 3): 0.2}
    assert _node_alpha(ax) == {0: 1.0, 1: 1.0, 2: 0.2, 3: 0.2}


def test_plot_graph_autodependency_lags_fade_with_their_node():
    from causalts.plotting import plot_graph

    g = _chain_graph()
    g[0, 0, 1] = g[3, 3, 2] = 1
    _, ax = plot_graph(
        g,
        var_names=ABCD,
        node_pos=LINE,
        show_autodependency_lags=True,
        highlight_nodes=["A"],
        fade_alpha=0.0,
    )
    auto = {
        round(t.get_position()[0]): _alpha(t)
        for t in ax.texts
        if t.get_text() and t.get_text() not in ABCD and t.get_zorder() == 5.0
    }
    assert auto[0] == 1.0
    assert auto[3] == 0.0


def test_plot_graph_fade_color_and_self_loops():
    from matplotlib.colors import to_rgba

    from causalts.plotting import plot_graph

    g = _chain_graph()
    g[3, 3, 1] = g[1, 1, 1] = 1
    _, ax = plot_graph(
        g,
        var_names=ABCD,
        node_pos=LINE,
        show_self_loops=True,
        highlight_nodes=["B"],
        highlight_incident=True,
        fade_color="lightgrey",
        fade_alpha=1.0,
    )
    loops = [a for a in _strokes(ax) if a.get_gid() == "self-loop"]
    colours = {round(a.get_path().vertices[0][0]): a.get_edgecolor() for a in loops}
    assert colours[3] == to_rgba("lightgrey")  # D's loop is faded
    assert colours[1] != to_rgba("lightgrey")  # B's loop is incident
    far = next(a for a in _strokes(ax) if _ends(a) == (2, 3))
    assert far.get_facecolor() == to_rgba("lightgrey")


def test_plot_graph_highlight_rejects_unknown_nodes():
    from causalts.plotting import plot_graph

    with pytest.raises(ValueError, match="highlight_nodes"):
        plot_graph(_chain_graph(), var_names=ABCD, node_pos=LINE, highlight_nodes=["Q"])
    with pytest.raises(ValueError, match="highlight_edges"):
        plot_graph(_chain_graph(), node_pos=LINE, highlight_edges=[(0,)])


def test_compare_graphs_highlight_and_fade():
    gt = _chain_graph()
    disc = gt.copy()
    disc[2, 3, 2] = 0  # FN
    disc[3, 0, 1] = 1  # FP
    _, ax = compare_graphs(
        gt, disc, var_names=ABCD, node_pos=LINE, highlight_edges=[("C", "D")]
    )
    by_ends = {_ends(a): _alpha(a) for a in _strokes(ax)}
    assert by_ends == {(0, 1): 0.2, (1, 2): 0.2, (2, 3): 1.0, (3, 0): 0.2}
    assert _node_alpha(ax) == {0: 0.2, 1: 0.2, 2: 1.0, 3: 1.0}
    labels = {t.get_text(): _alpha(t) for t in _labels(ax)}
    assert labels["2"] == 1.0 and labels["1,2"] == 0.2

    _, ax = compare_graphs(
        gt,
        disc,
        var_names=ABCD,
        node_pos=LINE,
        highlight_nodes=["A"],
        highlight_incident=True,
        fade_color="lightgrey",
        fade_alpha=1.0,
    )
    from matplotlib.colors import to_rgba

    colours = {_ends(a): a.get_facecolor() for a in _strokes(ax)}
    assert colours[(1, 2)] == colours[(2, 3)] == to_rgba("lightgrey")
    assert colours[(0, 1)] == to_rgba("green")
    assert colours[(3, 0)] == to_rgba("orange")


# ---------------------------------------------------------------------------
# Item 5: per-node colours in compare_graphs
# ---------------------------------------------------------------------------


def _fills(ax):
    from matplotlib.patches import Ellipse

    return {
        round(p.center[0]): p.get_facecolor()
        for p in ax.patches
        if isinstance(p, Ellipse)
    }


def test_compare_graphs_per_node_colours():
    from matplotlib.colors import to_rgba

    g = _chain_graph()
    _, ax = compare_graphs(
        g, g, var_names=ABCD, node_pos=LINE, node_color={"D": "gold", 0: "pink"}
    )
    fills = _fills(ax)
    assert fills[3] == to_rgba("gold") and fills[0] == to_rgba("pink")
    assert fills[1] == fills[2] == to_rgba("lightgrey")

    colours = ["red", "green", "blue", "black"]
    _, ax = compare_graphs(g, g, node_pos=LINE, node_color=colours)
    assert [_fills(ax)[k] for k in range(4)] == [to_rgba(c) for c in colours]

    _, ax = compare_graphs(g, g, node_pos=LINE, node_color=(0.1, 0.2, 0.3))
    assert set(_fills(ax).values()) == {to_rgba((0.1, 0.2, 0.3))}

    with pytest.raises(ValueError, match="node_color"):
        compare_graphs(g, g, node_pos=LINE, node_color=["red"])
    with pytest.raises(ValueError, match="node_color key"):
        compare_graphs(g, g, var_names=ABCD, node_pos=LINE, node_color={"Q": "red"})


# ---------------------------------------------------------------------------
# Item 6: latent nodes
# ---------------------------------------------------------------------------


def _hidden3():
    """X, Y observed; a hidden H drives both. Discovery finds X -> Y."""
    gt = np.zeros((3, 3, 2), dtype=int)
    gt[2, 0, 1] = gt[2, 1, 1] = 1
    disc = np.zeros((2, 2, 2), dtype=int)
    disc[0, 1, 1] = 1
    return gt, disc


HIDDEN_POS = {"x": np.array([-1.0, 1.0, 0.0]), "y": np.array([0.0, 0.0, 1.0])}


def _node_patch(ax, x):
    from matplotlib.patches import Ellipse

    return next(
        p for p in ax.patches if isinstance(p, Ellipse) and round(p.center[0]) == x
    )


def _is_dashed(artist):
    return artist.get_linestyle() not in ("-", "solid")


def test_plot_graph_latent_nodes_are_dashed():
    from matplotlib.colors import to_rgba

    from causalts.plotting import plot_graph

    gt, _ = _hidden3()
    _, ax = plot_graph(
        gt, var_names=["X", "Y", "H"], node_pos=HIDDEN_POS, latent_nodes=["H"]
    )
    hidden, x = _node_patch(ax, 0), _node_patch(ax, -1)
    assert _is_dashed(hidden) and not _is_dashed(x)
    assert hidden.get_facecolor() == to_rgba("white")
    assert hidden.get_edgecolor() == to_rgba("grey")
    strokes = _strokes(ax)
    assert len(strokes) == 2
    assert all(_is_dashed(a) and a.get_edgecolor() == to_rgba("grey") for a in strokes)
    _, ax = plot_graph(gt, var_names=["X", "Y", "H"], node_pos=HIDDEN_POS)
    assert not any(_is_dashed(a) for a in _strokes(ax))


def test_compare_graphs_latent_edges_are_dashed_and_not_scored():
    from matplotlib.colors import to_rgba

    gt, disc = _hidden3()
    kw = dict(var_names=["X", "Y", "H"], node_pos=HIDDEN_POS, latent_nodes=["H"])
    _, ax, handles = compare_graphs(
        gt, disc, legend_entries="present", return_legend_handles=True, **kw
    )
    assert _is_dashed(_node_patch(ax, 0))
    colours = {_ends(a): a.get_edgecolor() for a in _strokes(ax)}
    # H -> X and H -> Y are latent, not FN; X -> Y stays an FP.
    assert colours[(0, -1)] == colours[(0, 1)] == to_rgba("grey")
    assert all(_is_dashed(a) for a in _strokes(ax) if _ends(a)[0] == 0)
    assert colours[(-1, 1)] == to_rgba("orange")
    labels = [h.get_label() for h in handles]
    assert labels == ["FP (spurious)", "Latent (unobserved, not scored)"]
    assert "FN (missed)" not in labels

    # The same with a full-size discovered graph; without latent_nodes the
    # hidden edges are counted as missed.
    full = np.zeros_like(gt)
    full[:2, :2] = disc
    _, ax2 = compare_graphs(gt, full, **kw)
    assert len(_strokes(ax2)) == 3
    _, ax3, h3 = compare_graphs(
        gt,
        full,
        var_names=["X", "Y", "H"],
        node_pos=HIDDEN_POS,
        legend_entries="present",
        return_legend_handles=True,
    )
    assert "FN (missed)" in [h.get_label() for h in h3]


def test_compare_graphs_latent_shape_mismatch_needs_trailing_latents():
    gt, disc = _hidden3()
    with pytest.raises(ValueError, match="latent_nodes"):
        compare_graphs(gt, disc, node_pos=HIDDEN_POS)
    with pytest.raises(ValueError, match="latent_nodes"):
        compare_graphs(gt, disc, node_pos=HIDDEN_POS, latent_nodes=[0])


# ---------------------------------------------------------------------------
# Item 7: node size fits the labels
# ---------------------------------------------------------------------------


def _node_heights(ax):
    from matplotlib.patches import Ellipse

    return {round(p.height, 9) for p in ax.patches if isinstance(p, Ellipse)}


@pytest.mark.parametrize("loops", [False, True])
def test_plot_graph_node_size_grows_with_label_length(loops):
    from causalts.plotting import plot_graph

    g = _chain_graph()
    sizes = []
    for first in ("A", "ABCDE", "ABCDEFG"):
        _, ax = plot_graph(
            g,
            var_names=[first, "B", "C", "D"],
            node_layout="circular",
            figsize=(12, 12) if loops else (8, 8),  # loops take extra room
            show_self_loops=loops,
        )
        (h,) = _node_heights(ax)
        sizes.append(h)
    assert sizes[0] == pytest.approx(0.2)  # short names keep the old size
    assert sizes[0] < sizes[1] < sizes[2] <= 0.35
    # A long name at a big font hits the maximum (LINE spans 3, so the
    # range scales by 1.5), here just under it: the nodes stop at half the
    # distance between neighbours (sqrt(1 + 0.3**2) apart).
    _, ax = plot_graph(
        g, var_names=["A", "B", "C", "Temperature"], node_pos=LINE, node_label_size=30
    )
    (h,) = _node_heights(ax)
    assert h == pytest.approx(min(0.35 * 1.5, 0.5 * np.hypot(1.0, 0.3)))


@pytest.mark.parametrize("gap, expected", [(0.3, 0.2), (0.5, 0.25)])
def test_auto_node_size_leaves_room_between_close_nodes(gap, expected):
    """Auto-sized nodes grow past 0.2 only up to half the closest distance.

    Close nodes used to grow to fit their labels (up to 0.35) and cover
    each other and the links between them; closer than 0.4 they keep 0.2.
    """
    from matplotlib.patches import Ellipse

    from causalts.plotting import plot_graph

    # Spans 2 (like a computed layout), so the size range stays 0.2-0.35.
    close = {"x": np.array([0.0, gap, 2 * gap, 2.0]), "y": np.zeros(4)}
    _, ax = plot_graph(
        _chain_graph(),
        var_names=["KCRP", "KIAH", "KDFW", "KSPS"],
        node_pos=close,
        node_label_size=14,
    )
    (h,) = _node_heights(ax)
    assert h == pytest.approx(expected)
    # The labels would widen the three close nodes into each other; they
    # stop at half the gap (or at the node height, the narrowest a node gets).
    widths = [
        p.width
        for p in ax.patches
        if isinstance(p, Ellipse) and p.center[0] < 2 * gap + 1e-9
    ]
    assert len(widths) == 3
    assert max(widths) <= max(expected, gap / 2) + 1e-9


def test_auto_node_size_spacing_cap_counts_node_aspect():
    """With node_aspect=2 the width (2 x height) stays within the spacing."""
    from causalts.plotting import plot_graph

    # Closest pair 1.2 apart; span 2.4, so the size range is 0.24-0.42.
    close = {"x": np.array([0.0, 1.2, 2.4, 1.2]), "y": np.array([0, 0, 0, 1.5])}
    _, ax = plot_graph(
        _chain_graph(),
        var_names=["KCRP", "KIAH", "KDFW", "KSPS"],
        node_pos=close,
        node_label_size=20,
        node_aspect=2.0,
    )
    (h,) = _node_heights(ax)
    # Half the spacing over the aspect: 0.6 / 2 (0.42 without the aspect).
    assert h == pytest.approx(0.3)


def test_side_room_counts_only_nodes_level_with_each_node():
    from causalts.plotting._core import _side_room

    pos = {0: (0.0, 0.0), 1: (0.4, 0.05), 2: (0.2, 1.0)}
    # 0 and 1 are level (offset 0.05 < 0.2) and split their 0.4 evenly;
    # 2 sits above both.
    assert _side_room(pos, 0.2, [1, 1, 1]) == pytest.approx([0.2, 0.2, np.inf])
    # A node that wants three times its neighbour's width gets 3/4 of the room.
    assert _side_room(pos, 0.2, [3, 1, 1]) == pytest.approx([0.3, 0.1, np.inf])
    # A neighbour that cannot get narrower than the floor keeps that much.
    assert _side_room(pos, 0.2, [3, 1, 1], floor=0.15) == pytest.approx(
        [0.25, 0.1, np.inf]
    )
    # Positions that are not the nodes 0..n-1 give no limit.
    assert np.all(np.isinf(_side_room({0: (0, 0), 1: (1, 1)}, 0.2, [1] * 4)))


def test_long_label_widens_into_the_room_a_short_neighbour_leaves():
    """'Temperature' next to 'C' widens past its height, within the gap."""
    from matplotlib.patches import Ellipse

    from causalts.plotting import plot_graph

    # Like LINE, with 'Temperature' 2 to the right of 'C'.
    pos = {"x": np.array([0.0, 1.0, 2.0, 4.0]), "y": np.array([0, 0.3, 0, 0.3])}
    _, ax = plot_graph(
        _chain_graph(),
        var_names=["A", "B", "C", "Temperature"],
        node_pos=pos,
        node_label_size=30,
    )
    nodes = sorted(
        (p for p in ax.patches if isinstance(p, Ellipse)), key=lambda p: p.center[0]
    )
    c, temp = nodes[2], nodes[3]
    assert temp.width > temp.height * 1.2  # widened for the label
    # The two still leave half their horizontal distance (2) visible.
    assert c.width / 2 + temp.width / 2 <= 1.0 + 1e-9


def test_spacing_cap_is_half_the_closest_distance():
    from causalts.plotting._core import _spacing_cap

    assert _spacing_cap({0: (0, 0), 1: (3, 4), 2: (10, 0)}) == pytest.approx(2.5)
    # Coincident nodes are ignored; one distinct position has no cap.
    assert _spacing_cap({0: (0, 0), 1: (0, 0), 2: (1, 0)}) == pytest.approx(0.5)
    assert _spacing_cap({0: (1, 1)}) == np.inf


def test_plot_graph_explicit_node_size_is_kept():
    from causalts.plotting import plot_graph

    _, ax = plot_graph(
        _chain_graph(),
        var_names=["A", "B", "C", "Temperature"],
        node_pos=LINE,
        node_size=0.2,
    )
    assert _node_heights(ax) == {0.2}


def test_auto_node_size_fits_the_label_extent():
    from causalts.plotting import plot_graph

    fig, ax = plot_graph(
        _chain_graph(), var_names=["A", "B", "C", "Temp"], node_pos=LINE, figsize=(8, 4)
    )
    fig.canvas.draw()
    label = next(t for t in ax.texts if t.get_text() == "Temp")
    node = next(
        p for p in ax.patches if hasattr(p, "height") and round(p.center[0]) == 3
    )
    assert label.get_window_extent().width < node.get_window_extent().width


# ---------------------------------------------------------------------------
# Review follow-ups
# ---------------------------------------------------------------------------


def _loops(ax):
    return [a for a in _strokes(ax) if a.get_gid() == "self-loop"]


def test_compare_graphs_latent_self_loop_is_drawn_dashed_and_unscored():
    gt, disc = _hidden3()
    gt[2, 2, 1] = 1  # the hidden factor is autoregressive
    _, ax, handles = compare_graphs(
        gt,
        disc,
        var_names=["X", "Y", "H"],
        node_pos=HIDDEN_POS,
        latent_nodes=["H"],
        show_self_loops=True,
        legend_entries="present",
        return_legend_handles=True,
    )
    (loop,) = _loops(ax)
    assert _is_dashed(loop)
    assert loop.get_edgecolor()[:3] == pytest.approx((0.5, 0.5, 0.5), abs=0.01)
    assert "FN (missed)" not in [h.get_label() for h in handles]


def test_compare_graphs_latent_adjacency_claim_is_kept_without_head():
    from matplotlib.patches import ArrowStyle

    gt, _ = _hidden3()
    disc = np.full((3, 3, 2), "", dtype="<U3")
    disc[0, 2, 0] = disc[2, 0, 0] = "o-o"  # X -- H, only an adjacency claim
    _, ax = compare_graphs(
        gt,
        disc,
        var_names=["X", "Y", "H"],
        node_pos=HIDDEN_POS,
        latent_nodes=["H"],
        undirected="adjacency",
    )
    lines = [
        a for a in _strokes(ax) if isinstance(a.get_arrowstyle(), ArrowStyle.Curve)
    ]
    assert len(lines) == 1 and _is_dashed(lines[0])


def test_compare_graphs_formatter_gets_true_lags_of_latent_edges():
    gt, disc = _hidden3()
    seen = []
    compare_graphs(
        gt,
        disc,
        var_names=["X", "Y", "H"],
        node_pos=HIDDEN_POS,
        latent_nodes=["H"],
        link_labels=lambda e: seen.append(e) or None,
    )
    latent = [e for e in seen if e["status"] == "latent"]
    assert latent and all(e["true_lags"] == [1] for e in latent)


def test_plot_graph_latent_bidirected_link_and_self_loop_are_dashed():
    from matplotlib.colors import to_rgba

    from causalts.plotting import plot_graph

    g = np.full((2, 2, 2), "", dtype="<U3")
    g[0, 1, 0] = g[1, 0, 0] = "<->"
    g[1, 1, 1] = "-->"
    _, ax = plot_graph(
        g,
        var_names=["X", "H"],
        node_pos={"x": np.array([0.0, 1.0]), "y": np.zeros(2)},
        latent_nodes=["H"],
        show_self_loops=True,
    )
    strokes = _strokes(ax)
    assert strokes and all(_is_dashed(a) for a in strokes)
    assert all(a.get_edgecolor() == to_rgba("grey") for a in strokes)


def test_compare_graphs_highlights_each_self_loop_on_its_own():
    gt = np.zeros((2, 2, 3), dtype=int)
    gt[0, 1, 1] = gt[0, 0, 1] = gt[0, 0, 2] = 1
    disc = gt.copy()
    disc[0, 0, 2] = 0  # TP loop at lag 1, FN loop at lag 2
    pos = {"x": np.array([0.0, 1.0]), "y": np.zeros(2)}
    _, ax = compare_graphs(
        gt, disc, node_pos=pos, show_self_loops=True, highlight_edges=[(0, 0, 1)]
    )
    alphas = sorted(a.get_edgecolor()[3] for a in _loops(ax))
    assert alphas == pytest.approx([0.2, 1.0])
    labels = {t.get_text(): _alpha(t) for t in _labels(ax) if t.get_text() in "12"}
    assert labels == {"1": 1.0, "2": 0.2}


def test_plot_graph_highlight_lags_follow_lag_array():
    from causalts.plotting import plot_graph

    g = np.zeros((2, 2, 3), dtype=int)
    g[0, 1, 2] = 1  # slot 2, shown as lag 7
    pos = {"x": np.array([0.0, 1.0]), "y": np.zeros(2)}
    kw = dict(node_pos=pos, lag_array=np.array([0, 3, 7]))
    _, ax = plot_graph(g, highlight_edges=[(0, 1, 7)], **kw)
    assert [_alpha(a) for a in _strokes(ax)] == [1.0]
    _, ax = plot_graph(g, highlight_edges=[(0, 1, 2)], **kw)
    assert [_alpha(a) for a in _strokes(ax)] == [0.2]


def test_compare_graphs_split_labels_stay_on_the_open_curve():
    gt = np.zeros((2, 2, 2), dtype=int)
    gt[0, 1, 1] = 1
    pos = {"x": np.array([0.0, 1.0]), "y": np.zeros(2)}
    _, ax = compare_graphs(
        gt, gt, node_pos=pos, curved_radius=0.4, link_labels=lambda e: list("abcde")
    )
    # Every label sits on the drawn arc, none on the chord that would close it.
    from matplotlib.patches import FancyArrowPatch

    (helper,) = [
        a
        for a in ax.patches + ax.artists
        if isinstance(a, FancyArrowPatch) and a.get_alpha() == 0
    ]
    p0, c, p2 = helper.get_path().vertices
    t = np.linspace(0, 1, 400)[:, None]
    arc = (1 - t) ** 2 * p0 + 2 * (1 - t) * t * c + t**2 * p2
    labels = _labels(ax)
    assert len(labels) == 5
    for txt in labels:
        gap = np.min(np.hypot(*(arc - txt.get_position()).T))
        assert gap < 0.03, txt.get_text()


# ---------------------------------------------------------------------------
# Edge cases: latent and lag-0 links
# ---------------------------------------------------------------------------


def test_compare_graphs_lag0_latent_adjacency_is_drawn_once():
    gt = np.zeros((3, 3, 1), dtype=int)
    gt[2, 0, 0] = 1  # H -> X at lag 0, stored in the lower cell
    disc = np.full((3, 3, 1), "", dtype="<U3")
    disc[0, 2, 0] = disc[2, 0, 0] = "o-o"  # X o-o H (canonical upper cell)
    _, ax = compare_graphs(
        gt,
        disc,
        var_names=["X", "Y", "H"],
        node_pos=HIDDEN_POS,
        latent_nodes=["H"],
        undirected="adjacency",
    )
    assert len(_strokes(ax)) == 1


def test_compare_graphs_auto_layout_scores_latent_strokes(monkeypatch):
    import causalts.plotting._layout_search as search

    seen = {}
    real = search.auto_layout

    def spy(G, **kw):
        seen["arcs"] = kw["arcs"]
        return real(G, **kw)

    monkeypatch.setattr(search, "auto_layout", spy)
    gt, disc = _hidden3()
    compare_graphs(
        gt, disc, var_names=["X", "Y", "H"], node_layout="auto", latent_nodes=["H"]
    )
    pairs = {(i, j) for i, j, _ in seen["arcs"]}
    assert {(2, 0), (2, 1), (0, 1)} <= pairs


def test_compare_graphs_node_color_array_from_a_colormap():
    from matplotlib.colors import to_rgba

    g = _chain_graph()
    colours = plt.cm.tab10(np.arange(4))
    _, ax = compare_graphs(g, g, node_pos=LINE, node_color=colours)
    fills = _fills(ax)
    assert [fills[k] for k in range(4)] == [to_rgba(c) for c in colours]


def test_compare_graphs_node_color_rgb_list_is_one_colour():
    from matplotlib.colors import to_rgba

    g = _chain_graph()
    for colour in ([0.8, 0.8, 0.8], [0.1, 0.2, 0.3, 1.0]):
        _, ax = compare_graphs(g, g, node_pos=LINE, node_color=colour)
        assert set(_fills(ax).values()) == {to_rgba(colour)}
    g3 = g[:3, :3]
    pos3 = {"x": LINE["x"][:3], "y": LINE["y"][:3]}
    _, ax = compare_graphs(g3, g3, node_pos=pos3, node_color=[0.8, 0.8, 0.8])
    assert set(_fills(ax).values()) == {to_rgba((0.8, 0.8, 0.8))}
    names = ["red", "green", "blue"]
    _, ax = compare_graphs(g3, g3, node_pos=pos3, node_color=names)
    assert [_fills(ax)[k] for k in range(3)] == [to_rgba(c) for c in names]


# ---------------------------------------------------------------------------
# Edge cases: fading
# ---------------------------------------------------------------------------


def test_plot_graph_faded_latent_self_loop_takes_the_fade_colour():
    from matplotlib.colors import to_rgba

    from causalts.plotting import plot_graph

    gt, _ = _hidden3()
    gt[2, 2, 1] = 1
    _, ax = plot_graph(
        gt,
        var_names=["X", "Y", "H"],
        node_pos=HIDDEN_POS,
        latent_nodes=["H"],
        show_self_loops=True,
        highlight_nodes=["X"],
        fade_color="pink",
    )
    (loop,) = _loops(ax)
    assert loop.get_edgecolor()[:3] == to_rgba("pink")[:3]
    assert _is_dashed(loop)


def test_plot_graph_rgb_fade_colour_with_val_matrix_and_loops():
    from causalts.plotting import plot_graph

    g = _chain_graph()
    g[3, 3, 1] = 1
    val = np.where(g, 0.5, 0.0)
    _, ax = plot_graph(
        g,
        val_matrix=val,
        var_names=ABCD,
        node_pos=LINE,
        show_self_loops=True,
        highlight_nodes=["A"],
        fade_color=(0.5, 0.5, 0.5),
    )
    (loop,) = _loops(ax)
    assert loop.get_edgecolor()[:3] == pytest.approx((0.5, 0.5, 0.5))


def test_compare_graphs_numpy_fade_colour_on_self_loops():
    gt = np.zeros((2, 2, 2), dtype=int)
    gt[0, 1, 1] = gt[0, 0, 1] = 1
    pos = {"x": np.array([0.0, 1.0]), "y": np.zeros(2)}
    _, ax = compare_graphs(
        gt,
        gt,
        node_pos=pos,
        show_self_loops=True,
        highlight_nodes=[1],
        fade_color=np.array([0.5, 0.5, 0.5]),
    )
    (loop,) = _loops(ax)
    assert loop.get_edgecolor()[:3] == pytest.approx((0.5, 0.5, 0.5))


def test_compare_graphs_latent_unoriented_self_claim_is_a_headless_loop():
    from matplotlib.patches import ArrowStyle

    gt, _ = _hidden3()
    disc = np.full((3, 3, 2), "", dtype="<U3")
    disc[2, 2, 1] = "o-o"
    _, ax = compare_graphs(
        gt,
        disc,
        var_names=["X", "Y", "H"],
        node_pos=HIDDEN_POS,
        latent_nodes=["H"],
        undirected="adjacency",
        show_self_loops=True,
    )
    (loop,) = _loops(ax)
    assert _is_dashed(loop)
    assert isinstance(loop.get_arrowstyle(), ArrowStyle.Curve)


def test_plot_graph_faded_endpoint_markers_fade_once():
    from causalts.plotting import plot_graph

    g = np.full((3, 3, 2), "", dtype="<U3")
    g[0, 1, 1] = "o->"
    g[1, 2, 1] = "-->"
    _, ax = plot_graph(g, node_pos=LINE3, highlight_edges=[(1, 2)], fade_alpha=0.2)
    markers = [
        c
        for c in ax.collections
        if c.get_alpha() not in (None, 0) and len(c.get_offsets())
    ]
    assert markers and all(c.get_alpha() == pytest.approx(0.2) for c in markers)


LINE3 = {"x": np.array([0.0, 1.0, 2.0]), "y": np.array([0.0, 0.3, 0.0])}


@pytest.mark.parametrize("plot", ["plot_graph", "compare_graphs"])
def test_self_edge_highlight_without_loops_keeps_its_node(plot):
    from causalts import plotting

    g = _chain_graph()
    g[1, 1, 1] = 1
    args = (g,) if plot == "plot_graph" else (g, g)
    _, ax = getattr(plotting, plot)(
        *args, var_names=ABCD, node_pos=LINE, highlight_edges=[("B", "B", 1)]
    )
    assert _node_alpha(ax) == {0: 0.2, 1: 1.0, 2: 0.2, 3: 0.2}
    assert all(_alpha(a) == 0.2 for a in _strokes(ax))


# ---------------------------------------------------------------------------
# Edge cases: automatic node size
# ---------------------------------------------------------------------------


def test_auto_node_size_measures_mathtext_as_rendered():
    from causalts.plotting import plot_graph

    g = _chain_graph()
    sizes = []
    for names in (["X", "Y", "Z", "W"], [r"$X^0$", r"$X^1$", r"$X^2$", r"$X^3$"]):
        _, ax = plot_graph(g, var_names=names, node_layout="circular", figsize=(8, 8))
        sizes.append(_node_heights(ax))
    assert sizes[0] == sizes[1] == {0.2}


@pytest.mark.parametrize("size", ["small", "x-large", None])
def test_auto_node_size_accepts_named_font_sizes(size):
    from causalts.plotting import plot_graph

    _, ax = plot_graph(
        _chain_graph(), var_names=ABCD, node_layout="circular", node_label_size=size
    )
    (h,) = _node_heights(ax)
    assert 0.2 <= h <= 0.35


@pytest.mark.parametrize("engine", ["tight", "constrained"])
def test_avoid_label_overlap_holds_under_a_layout_engine(engine):
    # The engine moves the axes on the first draw (here also to make room for
    # the legend below), after compare_graphs has placed the labels.
    rng = np.random.default_rng(36)
    g = (rng.random((4, 4, 2)) < 0.35).astype(int)
    g[:, :, 0] = np.triu(g[:, :, 0], 1)
    d = g.copy()
    d[rng.integers(4), rng.integers(4), 1] ^= 1
    fig, ax = plt.subplots(figsize=(4, 2), layout=engine)
    compare_graphs(
        g,
        d,
        fig_ax=(fig, ax),
        node_layout="circular",
        avoid_label_overlap=True,
        legend_loc="below",
        title="t",
    )
    assert _overlapping_pairs(fig, _labels(ax)) == []


def test_compare_graphs_node_color_tuple_of_names_is_per_node():
    from matplotlib.colors import to_rgba

    g = _chain_graph()[:3, :3]
    pos3 = {"x": LINE["x"][:3], "y": LINE["y"][:3]}
    names = ("red", "green", "blue")
    for colours in (names, np.array(names)):
        _, ax = compare_graphs(g, g, node_pos=pos3, node_color=colours)
        assert [_fills(ax)[k] for k in range(3)] == [to_rgba(c) for c in names]
    _, ax = compare_graphs(g, g, node_pos=pos3, node_color=(0.8, 0.8, 0.8))
    assert set(_fills(ax).values()) == {to_rgba((0.8, 0.8, 0.8))}
    with pytest.raises(ValueError, match="not colours"):
        compare_graphs(g, g, node_pos=pos3, node_color=("red", "nope", "blue"))
    with pytest.raises(ValueError, match="not a colour"):
        compare_graphs(g, g, node_pos=pos3, node_color="nope")


def test_compare_graphs_label_callable_may_return_numbers():
    gt = np.zeros((3, 3, 2), dtype=int)
    gt[0, 1, 0] = gt[1, 2, 1] = 1
    pos3 = {"x": LINE["x"][:3], "y": LINE["y"][:3]}

    def first_lag(e):
        return (e["tp_lags"] + e["fp_lags"] + e["fn_lags"])[0]

    _, ax = compare_graphs(gt, gt, node_pos=pos3, link_labels=first_lag)
    assert sorted(t.get_text() for t in _labels(ax)) == ["0", "1"]
    _, ax = compare_graphs(
        gt, gt, node_pos=pos3, link_labels=lambda e: (None, "", e["tp_lags"][0])
    )
    assert sorted(t.get_text() for t in _labels(ax)) == ["0", "1"]


@pytest.mark.parametrize("n", [2, 7, 12])
def test_many_split_labels_get_distinct_spots(n):
    from causalts.plotting._labels import place_along

    for centre in (0.15, 0.5, 0.85):
        fracs = place_along(centre, n)
        assert len(set(np.round(fracs, 9))) == n
        assert min(fracs) >= 0.1 - 1e-12 and max(fracs) <= 0.9 + 1e-12
    gt = np.zeros((2, 2, 2), dtype=int)
    gt[0, 1, 1] = 1
    pos = {"x": np.array([0.0, 1.0]), "y": np.zeros(2)}
    _, ax = compare_graphs(
        gt, gt, node_pos=pos, link_labels=lambda e: [str(k) for k in range(n)]
    )
    spots = {tuple(np.round(t.get_position(), 6)) for t in _labels(ax)}
    assert len(spots) == n


def test_auto_node_size_measures_tex_labels_with_usetex(monkeypatch):
    import matplotlib.textpath as textpath

    from causalts.plotting._core import _auto_node_size

    modes = []
    real = textpath.TextToPath.get_text_width_height_descent

    def spy(self, s, prop, ismath):
        modes.append(ismath)
        return real(self, s, prop, ismath=False)  # no LaTeX needed here

    monkeypatch.setattr(textpath.TextToPath, "get_text_width_height_descent", spy)
    with matplotlib.rc_context({"text.usetex": True}):
        fig, ax = plt.subplots()
        _auto_node_size([r"$\displaystyle X$", "Y"], 12, ax, {0: (0, 0), 1: (1, 1)})
    assert modes and set(modes) == {"TeX"}


def _loop_label(ax):
    return next(t for t in ax.texts if t.get_text() == "1" and t.get_path_effects())


@pytest.mark.parametrize(
    "style, facecolor, text, halo",
    [
        ("halo", "white", "black", "white"),
        ("halo", "black", "white", "black"),
        ("outline", "white", "w", "k"),
    ],
)
def test_plot_graph_loop_labels_follow_the_link_label_style(
    style, facecolor, text, halo
):
    from matplotlib.colors import to_rgba

    from causalts.plotting import plot_graph

    g = np.zeros((2, 2, 2), dtype=int)
    g[0, 0, 1] = 1  # only a self-link, so the only "1" label is the loop's
    fig, ax = plt.subplots()
    ax.set_facecolor(facecolor)
    plot_graph(
        g,
        var_names=["A", "B"],
        fig_ax=(fig, ax),
        node_pos={"x": np.array([0.0, 1.0]), "y": np.zeros(2)},
        show_self_loops=True,
        link_label_style=style,
    )
    txt = _loop_label(ax)
    (effect,) = txt.get_path_effects()
    assert to_rgba(txt.get_color()) == to_rgba(text)
    assert effect._gc["foreground"] == halo


# ---------------------------------------------------------------------------
# Edge cases: hidden confounders
# ---------------------------------------------------------------------------


def _hidden_confounder4():
    g = np.full((4, 4, 2), "", dtype="<U3")
    for i, j in [(3, 0), (3, 1), (0, 2), (1, 2)]:
        g[i, j, 1], g[j, i, 1] = "-->", "<--"
    return g


@pytest.mark.parametrize("loops", [False, True])
@pytest.mark.parametrize("figsize", [None, (4, 3), (3, 6)])
def test_auto_node_size_fits_a_ten_character_latent_label(loops, figsize):
    from matplotlib.patches import Ellipse

    from causalts.plotting import plot_graph

    g = _hidden_confounder4()
    if loops:
        g[3, 3, 1] = "-->"
    fig, ax = plt.subplots(**({"figsize": figsize} if figsize else {}))
    plot_graph(
        g,
        var_names=["A", "B", "Y", "H (hidden)"],
        latent_nodes=[3],
        show_self_loops=loops,
        fig_ax=(fig, ax),
    )
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for name in ["A", "B", "Y", "H (hidden)"]:
        label = next(t for t in ax.texts if t.get_text() == name)
        box = label.get_window_extent(renderer)
        (node,) = [
            p
            for p in ax.patches
            if isinstance(p, Ellipse) and np.allclose(p.center, label.get_position())
        ]
        # at least the label plus a small margin (a quarter character a side)
        margin = 0.5 * label.get_fontsize() * fig.dpi / 72
        assert node.get_window_extent(renderer).width >= box.width + margin
    assert len("H (hidden)") == 10


def test_widened_node_keeps_its_self_loop_ends_outside():
    from matplotlib.patches import Ellipse

    from causalts.plotting import plot_graph

    g = _hidden_confounder4()
    g[3, 3, 1] = "-->"
    fig, ax = plt.subplots(figsize=(4, 3))
    plot_graph(
        g,
        var_names=["A", "B", "Y", "H (hidden)"],
        show_self_loops=True,
        fig_ax=(fig, ax),
    )
    fig.canvas.draw()
    node = next(
        p for p in ax.patches if isinstance(p, Ellipse) and p.width > p.height * 1.5
    )
    (loop,) = _loops(ax)
    ends = loop.get_path().vertices[[0, -1]]
    centre = np.asarray(node.center)
    # normalised ellipse radius of the loop ends: on or outside the boundary
    r = np.hypot(*((ends - centre) / (np.array([node.width, node.height]) / 2)).T)
    assert np.all(r >= 0.98)


def test_auto_node_size_keeps_labels_literal_without_math_parsing():
    from causalts.plotting import plot_graph

    with matplotlib.rc_context({"text.parse_math": False}):
        fig, ax = plot_graph(
            _chain_graph(),
            var_names=[r"$\notacommand$", "Y", "Z", "W"],
            node_pos=LINE,
        )
        fig.canvas.draw()


def test_split_labels_sit_on_their_edge_after_the_aspect_is_final():
    gt = np.zeros((2, 2, 4), dtype=int)
    disc = np.zeros((2, 2, 4), dtype=int)
    gt[0, 1, 1] = disc[0, 1, 1] = 1  # TP at lag 1
    disc[0, 1, 3] = 1  # FP at lag 3
    for avoid in (False, True):
        fig, ax = compare_graphs(
            gt,
            disc,
            var_names=["X", "Y"],
            node_pos={"x": np.array([-1.0, 1.0]), "y": np.zeros(2)},
            figsize=(6, 3),
            curved_radius=0.4,
            split_mixed_labels=True,
            avoid_label_overlap=avoid,
        )
        fig.canvas.draw()
        (arrow,) = [s for s in _strokes(ax) if s.get_gid() != "self-loop"]
        from causalts.plotting._labels import sample_path

        curve_px = ax.transData.transform(sample_path(arrow.get_path()))
        labels = _labels(ax)
        assert sorted(t.get_text() for t in labels) == ["1✓", "3✗"]
        for t in labels:
            xy = ax.transData.transform(t.get_position())
            gap = np.min(np.hypot(*(curve_px - xy).T))
            assert gap < 6, (avoid, t.get_text(), gap)
        plt.close(fig)


def _edge_points_px(ax):
    from causalts.plotting._labels import sample_path

    return np.vstack(
        [
            s.get_transform().transform(sample_path(s.get_path(), n=20))
            for s in _strokes(ax)
        ]
    )


def test_default_legend_moves_off_the_edges_of_a_crowded_graph():
    gt, disc = _crowded8()
    names = [f"X{i}" for i in range(8)]
    for node_pos in (None, POS8):
        fig, ax = compare_graphs(
            gt,
            disc,
            var_names=names,
            node_pos=node_pos,
            link_labels="errors",
            legend_entries="present",
        )
        fig.canvas.draw()
        box = ax.get_legend().get_window_extent()
        pts = _edge_points_px(ax)
        inside = (
            (pts[:, 0] >= box.x0)
            & (pts[:, 0] <= box.x1)
            & (pts[:, 1] >= box.y0)
            & (pts[:, 1] <= box.y1)
        )
        assert not inside.any()
        for t in ax.texts:
            assert not box.overlaps(t.get_window_extent()), t.get_text()
        assert box.y1 <= fig.bbox.y1 and box.y0 >= fig.bbox.y0  # on the figure
        plt.close(fig)


def test_explicit_legend_loc_is_kept():
    gt, disc = _crowded8()
    _, ax = compare_graphs(gt, disc, var_names=NAMES8, legend_loc="upper left")
    assert ax.get_legend()._loc == 2


def test_best_legend_fallback_below_keeps_clear_of_curves():
    # The only edge bulges below the nodes; "best" finds no room inside and
    # falls back below the axes, whose limits must then cover the curve.
    g = np.zeros((3, 3, 2), dtype=int)
    g[0, 2, 1] = 1
    fig, ax = compare_graphs(
        g, g, node_pos={"x": np.array([-1.0, 0.0, 1.0]), "y": np.zeros(3)}
    )
    fig.canvas.draw()
    legend = ax.get_legend().get_window_extent()
    assert legend.y1 <= ax.get_window_extent().y0 + 1  # it did fall back below
    for artist in _strokes(ax) + _labels(ax):
        assert not artist.get_window_extent().overlaps(legend)


@pytest.mark.parametrize("flag", [True, False, np.True_])
def test_bools_are_not_node_indices(flag):
    from causalts.plotting import plot_graph

    with pytest.raises(ValueError, match="neither a variable name nor an index"):
        plot_graph(_chain_graph(), node_pos=LINE, highlight_nodes=[flag])
    with pytest.raises(ValueError, match="neither a variable name nor an index"):
        compare_graphs(
            _chain_graph(), _chain_graph(), node_pos=LINE, latent_nodes=[flag]
        )


@pytest.mark.parametrize("has_set_loc", [True, False])
def test_set_legend_loc_uses_the_public_api_when_present(has_set_loc, monkeypatch):
    from matplotlib.legend import Legend

    from causalts.plotting.compare import _set_legend_loc

    fig, ax = plt.subplots()
    ax.plot([0, 1], label="a")
    legend = ax.legend()
    calls = []
    if has_set_loc:
        monkeypatch.setattr(
            Legend, "set_loc", lambda self, loc: calls.append(loc), raising=False
        )
    else:
        monkeypatch.delattr(Legend, "set_loc", raising=False)
    _set_legend_loc(legend, 3)
    if has_set_loc:
        assert calls == [3]
    else:
        assert legend._loc == 3


@pytest.mark.parametrize("scale", [1.0, 50.0])
def test_auto_node_size_keeps_proportions_for_node_pos_in_any_units(scale):
    from matplotlib.patches import Ellipse

    from causalts.plotting import plot_graph

    pos = {"x": scale * (LINE["x"] - 1.5) / 1.5, "y": scale * LINE["y"] / 1.5}
    _, ax = plot_graph(_chain_graph(), var_names=["X", "Y", "Z", "W"], node_pos=pos)
    nodes = [p for p in ax.patches if isinstance(p, Ellipse)]
    for n in nodes:
        assert n.width / n.height < 1.5  # circles, not flat ellipses
        assert n.height / scale == pytest.approx(0.2, rel=0.05)


def test_compare_graphs_reversed_highlight_matches_only_lag0_adjacency():
    gt = np.zeros((2, 2, 2), dtype=int)
    gt[0, 1, 1] = 1
    disc = np.full((2, 2, 2), "", dtype="<U3")
    disc[0, 1, 1] = "o-o"  # X(t-1) -- Y(t), a lagged adjacency claim
    pos = {"x": np.array([0.0, 1.0]), "y": np.zeros(2)}
    kw = dict(node_pos=pos, undirected="adjacency")
    _, ax = compare_graphs(gt, disc, highlight_edges=[(1, 0, 1)], **kw)
    assert [_alpha(a) for a in _strokes(ax)] == [0.2]  # Y(t-1) -> X(t) is another link
    _, ax = compare_graphs(gt, disc, highlight_edges=[(0, 1, 1)], **kw)
    assert [_alpha(a) for a in _strokes(ax)] == [1.0]
    # At lag 0 the pair is stored once, so either order matches.
    gt0 = np.zeros((2, 2, 1), dtype=int)
    gt0[0, 1, 0] = 1
    disc0 = np.full((2, 2, 1), "", dtype="<U3")
    disc0[0, 1, 0] = disc0[1, 0, 0] = "o-o"
    _, ax = compare_graphs(gt0, disc0, highlight_edges=[(1, 0, 0)], **kw)
    assert [_alpha(a) for a in _strokes(ax)] == [1.0]


@pytest.mark.parametrize("aspect", [0.5, 2.0])
def test_auto_node_size_keeps_node_aspect(aspect):
    from matplotlib.patches import Ellipse

    from causalts.plotting import plot_graph

    g = np.zeros((2, 2, 2), dtype=int)
    g[0, 1, 1] = 1
    _, ax = plot_graph(
        g,
        var_names=["X", "Y"],
        node_pos={"x": np.array([-1.0, 1.0]), "y": np.zeros(2)},
        figsize=(8, 8),
        node_aspect=aspect,
        node_label_size=6,  # the labels fit the narrower node
    )
    for n in (p for p in ax.patches if isinstance(p, Ellipse)):
        assert n.width / n.height == pytest.approx(aspect, rel=0.02)


def test_declutter_rounds_restart_loop_labels_from_their_spot(monkeypatch):
    import causalts.plotting.compare as compare
    from causalts.plotting._labels import LabelRecord

    fig, ax = plt.subplots(layout="tight")
    txt = ax.text(0.5, 0.5, "1")
    starts = []

    def nudge(ax, records, obstacles=()):
        starts.append(records[0].text.get_position())
        x, y = records[0].text.get_position()
        records[0].text.set_position((x + 0.1, y))

    monkeypatch.setattr(compare, "declutter_labels", nudge)
    # Make every round look unsettled, so all rounds run.
    moves = iter(range(100))
    real_execute = fig.get_layout_engine().execute

    def execute(f):
        real_execute(f)
        ax.set_position([0.1, 0.1, 0.5 + 0.01 * next(moves), 0.5])

    monkeypatch.setattr(fig.get_layout_engine(), "execute", execute)
    compare._declutter_settled(ax, [LabelRecord(txt)], [])
    assert len(starts) == 3
    assert all(p == pytest.approx((0.5, 0.5)) for p in starts)


def test_compare_graphs_latent_node_keeps_per_node_colours():
    from matplotlib.colors import to_rgba

    gt, disc = _hidden3()
    colours = plt.cm.tab10(np.arange(3))
    kw = dict(var_names=["X", "Y", "H"], node_pos=HIDDEN_POS, latent_nodes=["H"])
    for node_color in (colours, [tuple(c) for c in colours]):
        _, ax = compare_graphs(gt, disc, node_color=node_color, **kw)
        hidden = _node_patch(ax, 0)
        assert hidden.get_facecolor() == to_rgba(colours[2])
        assert _is_dashed(hidden)
    _, ax = compare_graphs(gt, disc, node_color="lightblue", **kw)
    assert _node_patch(ax, 0).get_facecolor() == to_rgba("white")


# ---------------------------------------------------------------------------
# SubFigure axes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("loops", [False, True])
def test_auto_node_size_works_in_subfigure_axes(loops):
    from matplotlib.patches import Ellipse

    from causalts.plotting import plot_graph

    g = _hidden_confounder4()
    if loops:
        g[3, 3, 1] = "-->"
    names = ["A", "B", "Y", "H (hidden)"]
    fig = plt.figure(figsize=(10, 4))
    left, right = fig.subfigures(1, 2)
    ax = right.subplots()
    plot_graph(
        g, var_names=names, latent_nodes=[3], show_self_loops=loops, fig_ax=(fig, ax)
    )
    compare_graphs(
        _hidden3()[0],
        _hidden3()[1],
        var_names=["X", "Y", "H"],
        node_pos=HIDDEN_POS,
        latent_nodes=["H"],
        fig_ax=(fig, left.subplots()),
    )
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for name in names:
        label = next(t for t in ax.texts if t.get_text() == name)
        (node,) = [
            p
            for p in ax.patches
            if isinstance(p, Ellipse) and np.allclose(p.center, label.get_position())
        ]
        margin = 0.5 * label.get_fontsize() * fig.dpi / 72
        width = node.get_window_extent(renderer).width
        assert width >= label.get_window_extent(renderer).width + margin


def test_axes_size_points_matches_for_figure_and_subfigure():
    from causalts.plotting._core import _axes_size_points

    fig = plt.figure(figsize=(8, 4))
    ax_fig = fig.add_axes([0.5, 0.0, 0.5, 1.0])
    sub = plt.figure(figsize=(8, 4)).subfigures(1, 2)[1]
    ax_sub = sub.add_axes([0.0, 0.0, 1.0, 1.0])
    assert _axes_size_points(ax_fig) == pytest.approx([288.0, 288.0])
    assert _axes_size_points(ax_sub) == pytest.approx(_axes_size_points(ax_fig))


def test_latent_links_render_without_zero_width_dashes():
    # Drawing the figure, not only building it: plot_graph's dashed zero-width
    # helper arrow raised "dash list must be positive" on matplotlib < 3.11.
    # compare_graphs draws its own arrows; it is checked so it doesn't regress.
    from causalts.plotting import compare_graphs, plot_graph

    gt, found = _hidden3()
    fig, ax = plot_graph(
        gt, var_names=["X", "Y", "H"], node_pos=HIDDEN_POS, latent_nodes=["H"]
    )
    fig.canvas.draw()
    for a in ax.patches + ax.artists:
        if a.get_linewidth() == 0:
            assert a.get_linestyle() in ("solid", "-")
    fig, ax = compare_graphs(
        gt, found, var_names=["X", "Y", "H"], node_pos=HIDDEN_POS, latent_nodes=["H"]
    )
    fig.canvas.draw()
    for a in ax.patches + ax.artists:
        if a.get_linewidth() == 0:
            assert a.get_linestyle() in ("solid", "-")
