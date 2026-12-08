# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""
Visual comparison and analysis of discovered causal graphs against ground truth.

Functions:
  - ``compare_graphs`` — overlay discovered vs true graph with TP/FP/FN coloring
  - ``plot_metrics_summary`` — bar chart of Precision / Recall / F1 / SHD
  - ``plot_lag_metrics`` — heatmap (or circles / squares / numbers) of per-lag
    precision / recall / F1
  - ``plot_pvalue_distribution`` — histogram of p-values split by true vs non-edges
"""

import matplotlib.patches as mpatches
import matplotlib.patheffects as PathEffects
import networkx as nx
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.colors import Normalize
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, Rectangle

from ._core import compute_node_positions
from ._self_loops import _self_loop_angle, draw_loops
from .corrplot import (
    _COEF_FONTSIZE_FIXED,
    _NUMBER_FONTSIZE_FIXED,
    _glyph_text_width,
    _NumberSizeFitter,
    _on_glyph_color,
    _track_number,
)

_LATENT_MARK = "<->"
_DAG_MARKS = ("", "-->", "<--")
_POLICIES = ("drop", "bidirected", "adjacency")
_LAG_METRIC_STYLES = ("heatmap", "circle", "square", "number")
# plot_lag_metrics glyph styles: a value of 1 fills this share of the cell width.
_LAG_GLYPH_SHRINK = 0.9
_LAG_GLYPH_INCH = 0.9  # default figure inches per cell for the glyph styles
_LAG_GRID_COLOR = "#d0d0d0"


def _validate_policies(undirected, conflict):
    """Reject unknown ``o-o`` / ``x-x`` policies."""
    if undirected not in _POLICIES:
        raise ValueError(f"undirected must be one of {_POLICIES}, got {undirected!r}")
    if conflict not in _POLICIES:
        raise ValueError(f"conflict must be one of {_POLICIES}, got {conflict!r}")


def _resolve_graph(
    graph, ground_truth=False, undirected="bidirected", conflict="bidirected"
):
    """Resolve edge marks into directed claims and unoriented adjacencies.

    Numeric graphs are returned as directed edges, with no adjacencies.

    String (tigramite edge-mark) graphs: ``"-->"`` / ``"o->"`` are directed
    claims; ``"<--"`` / ``"<-o"`` are reversed claims at lag 0 and forward
    claims at later lags, as in ``tigramite_graph_to_binary``. ``"<->"`` is a
    latent common cause, which asserts there is no direct edge, so it is
    never counted.

    ``"o-o"`` (unoriented) is handled by ``undirected`` and ``"x-x"``
    (conflicting) by ``conflict``:

    - ``"drop"``: omitted.
    - ``"bidirected"``: counted as a directed edge in place, which reproduces
      the historical plotting behaviour (at lag 0, a symmetrically stored
      pair becomes ``i -> j`` and ``j -> i``).
    - ``"adjacency"``: returned in the adjacency mask instead. Lag-0
      adjacencies are canonical -- only the upper triangle is set, so a pair
      stored at both ``[i, j, 0]`` and ``[j, i, 0]`` counts once. At later
      lags the claim stays at its cell, because the mirror is a different
      temporal link.

    With ``ground_truth=True`` the graph must be a DAG: any mark other than
    ``"-->"`` and ``"<--"`` (e.g. ``"o-o"``, ``"x-x"``, ``"<->"``, ``"o->"``)
    raises ``ValueError`` instead of being miscounted.

    Returns
    -------
    directed, adjacency : tuple of ndarray
        Boolean arrays shaped like the input. ``adjacency[i, j, tau]`` is an
        adjacency claim with unknown orientation.
    """
    _validate_policies(undirected, conflict)

    graph = _as_3d(graph)
    if graph.dtype.kind == "O" and all(isinstance(v, str) for v in graph.flat):
        graph = graph.astype(str)  # e.g. marks from a DataFrame or CSV
    directed = np.zeros(graph.shape, dtype=bool)
    adjacency = np.zeros(graph.shape, dtype=bool)
    if graph.dtype.kind not in ("U", "S"):
        return graph.astype(bool), adjacency

    marks = np.char.strip(graph.astype(str))
    if ground_truth:
        found = sorted(set(np.unique(marks)) - set(_DAG_MARKS))
        if found:
            raise ValueError(
                "graph_true must be a DAG (binary, or '-->' / '<--' marks); "
                f"it contains {', '.join(repr(m) for m in found)}"
            )

    for tau in range(marks.shape[2]):
        layer = marks[:, :, tau]
        forward = (layer == "-->") | (layer == "o->")
        reverse = (layer == "<--") | (layer == "<-o")
        directed[:, :, tau] = forward
        if tau == 0:
            directed[:, :, tau] |= reverse.T
        else:
            directed[:, :, tau] |= reverse
        # Keep the historical lenient handling of unrecognised non-empty
        # marks in a discovered graph, but never treat "<->" as an edge.
        known = forward | reverse | np.isin(layer, ("o-o", "x-x", _LATENT_MARK))
        directed[:, :, tau] |= (layer != "") & ~known
        if ground_truth:
            continue
        for mark, policy in (("o-o", undirected), ("x-x", conflict)):
            if policy == "drop":
                continue
            cells = layer == mark
            if policy == "bidirected":
                directed[:, :, tau] |= cells
            elif tau == 0:
                adjacency[:, :, 0] |= np.triu(cells | cells.T, 1)
            else:
                adjacency[:, :, tau] |= cells
    return directed, adjacency


def _to_bool(graph, ground_truth=False):
    """Backward-compatible wrapper around :func:`_resolve_graph`."""
    return _resolve_graph(graph, ground_truth=ground_truth)[0]


def _adjacency_truth(directed):
    """Adjacency truth for matching unoriented claims.

    Lag-0 links are stored in one direction only, so symmetrise that slice;
    at later lags the reverse cell is a different temporal link and must not
    be folded in.
    """
    adjacent = directed.copy()
    adjacent[:, :, 0] |= directed[:, :, 0].T
    return adjacent


def _as_3d(graph, dtype=None):
    """Return *graph* as an ``(N, N, n_lags)`` array.

    Singleton axes are squeezed and a 2-D graph becomes a single lag-0 slice.
    A single-variable ``(1, 1, n_lags)`` graph would squeeze to 1-D or 0-D, so
    its variable axes are restored instead.
    """
    arr = np.asarray(graph, dtype=dtype)
    squeezed = arr.squeeze()
    if squeezed.ndim < 2 and arr.ndim >= 2 and arr.shape[:2] == (1, 1):
        return squeezed.reshape(1, 1, -1)
    if squeezed.ndim == 2:
        squeezed = squeezed[:, :, np.newaxis]
    return squeezed


def _draw_self_loops(
    ax,
    gt,
    disc,
    adj_correct,
    adj_spurious,
    pos,
    node_size,
    edges,
    styles,
    draw_label,
):
    """Draw lagged self-links of each node as loops fanned out in its free gap."""
    n_nodes, _, n_lags = gt.shape
    for i in range(n_nodes):
        lags = range(1, n_lags)
        tp = [t for t in lags if gt[i, i, t] and disc[i, i, t]]
        fp = [t for t in lags if disc[i, i, t] and not gt[i, i, t]]
        fn = [
            t
            for t in lags
            if gt[i, i, t] and not disc[i, i, t] and t not in adj_correct.get(i, [])
        ]
        loops = []  # (style key, label, arrow)
        if tp and fp:
            marks = [f"{t}\u2713" if t in tp else f"{t}\u2717" for t in sorted(tp + fp)]
            loops.append(("fp" if len(fp) > len(tp) else "tp", ",".join(marks), True))
        elif tp or fp:
            loops.append(("tp" if tp else "fp", ",".join(map(str, tp or fp)), True))
        if fn:
            loops.append(("fn", ",".join(map(str, fn)), True))
        if adj_correct.get(i):
            loops.append(("adj", ",".join(map(str, sorted(adj_correct[i]))), False))
        if adj_spurious.get(i):
            loops.append(("fp", ",".join(map(str, sorted(adj_spurious[i]))), False))
        if not loops:
            continue

        draw_loops(
            ax,
            pos[i],
            node_size,
            _self_loop_angle(i, pos, edges),
            [
                (*styles[key], label, arrow, -1 if key == "fn" else 0)
                for key, label, arrow in loops
            ],
            draw_label,
        )


def _next_radius(seen, i, j, curved_radius):
    """Pick and record the arc3 radius of the next stroke from i to j.

    arc3 radii are relative to the direction of travel, so a reverse arc
    with radius r occupies the same physical path as -r here.
    """
    occupied = list(seen.get((i, j), [])) + [-u for u in seen.get((j, i), [])]
    step = np.sign(curved_radius) or 1.0
    candidates = [curved_radius, -curved_radius]
    for k in range(1, len(occupied) + 2):
        r = curved_radius + step * 0.15 * k
        candidates += [r, -r]
    rad = next(r for r in candidates if all(abs(r - u) >= 0.05 for u in occupied))
    seen.setdefault((i, j), []).append(rad)
    return rad


def _stroke_plan(edge_info, adj_correct, adj_spurious):
    """Node pairs of the strokes compare_graphs draws, in drawing order."""
    plan = []
    for (i, j), (lags_tp, lags_fp, lags_fn) in edge_info.items():
        statuses = [bool(lags_tp), bool(lags_fp), bool(lags_fn)]
        if sum(statuses) == 1:
            plan.append((i, j))
        else:  # mixed: one stroke for discovered lags, one for missed lags
            if lags_tp or lags_fp:
                plan.append((i, j))
            if lags_fn:
                plan.append((i, j))
    plan += list(adj_correct) + list(adj_spurious)
    return plan


def compare_graphs(
    graph_true,
    graph_discovered,
    var_names=None,
    fig_ax=None,
    figsize=None,
    node_pos=None,
    node_layout="neato",
    node_size=0.2,
    node_color="lightgrey",
    arrow_linewidth=3,
    label_fontsize=10,
    node_label_size=12,
    link_label_fontsize=10,
    curved_radius=0.2,
    tp_color="green",
    fp_color="orange",
    fp_style="solid",
    fp_linewidth=None,
    fn_color="red",
    fn_style="dashed",
    fn_linewidth=None,
    title=None,
    show_legend=True,
    legend_loc="best",
    legend_fontsize=None,
    legend_framealpha=0.8,
    legend_markerscale=1.0,
    return_pos=False,
    undirected="bidirected",
    conflict="bidirected",
    adjacency_color="tab:blue",
    show_self_loops=False,
    self_loop_linewidth=None,
):
    """Compare a discovered causal graph against ground truth.

    Draws a single plot where edges are colored by classification:
    TP (correctly discovered), FP (spurious), and FN (missed).

    Parameters
    ----------
    graph_true : array-like, shape (N, N, tau_max+1)
        Ground truth DAG. Values are 0/1 or string (``'-->'`` / ``'<--'``);
        any other mark (``'o-o'``, ``'x-x'``, ``'<->'``, ``'o->'``, ...) raises
        ``ValueError``.
    graph_discovered : array-like, shape (N, N, tau_max+1)
        Discovered graph, 0/1 or any tigramite edge mark. ``'<->'`` (latent
        confounder) is never counted as an edge. ``'o-o'`` and ``'x-x'`` are
        resolved according to *undirected* and *conflict*.
    undirected : str, optional
        How to score a discovered ``'o-o'`` (unoriented) mark: ``'drop'``
        omits it (the ``tigramite_graph_to_binary`` default), ``'bidirected'``
        counts it as a directed edge in place (the historical plotting
        behaviour, kept as the default so existing results do not change), and
        ``'adjacency'`` draws it as an undirected line and scores it as a
        correct adjacency with unknown orientation. At lag 0 the pair is
        counted once, in the upper triangle.
    conflict : str, optional
        How to score a discovered ``'x-x'`` (conflicting) mark. Same choices
        as *undirected*.
    adjacency_color : str, optional
        Color for correct adjacency claims when *undirected* or *conflict* is
        ``'adjacency'``. Spurious adjacency claims use *fp_color*. Default
        ``'tab:blue'``.
    show_self_loops : bool, optional
        Draw lagged self-links (``X(t-tau) -> X(t)``) as loops on the nodes,
        coloured TP / FP / FN like the other edges, with their lags as the
        label. Each loop points into the widest gap between the node's other
        edges, so it does not cross them. Default *False*.
    self_loop_linewidth : float, optional
        Line width of TP / adjacency self-loops; FP loops scale with
        *fp_linewidth* the same way, and FN loops use the thinner of this and
        *fn_linewidth*. Default *fn_linewidth* (the missed-edge width), since
        a loop reads much heavier than a straight edge of the same width.
    var_names : list of str, optional
        Variable names. Defaults to ``['0', '1', ...]``.
    fig_ax : tuple (fig, ax), optional
        Existing figure and axes. Created if *None*.
    figsize : tuple, optional
        Figure size when *fig_ax* is *None*.
    node_pos : dict, optional
        ``{'x': array(N,), 'y': array(N,)}`` node positions.
        If *None*, computed from *node_layout*.
    node_layout : str, optional
        Layout algorithm passed to ``compute_node_positions`` (``'neato'``,
        ``'circular'``, ``'spring'``, etc.). Default ``'neato'``; Graphviz
        layouts fall back to ``'circular'`` with a warning when Graphviz is
        unavailable. ``'auto'`` places nodes so the drawn edges cross less and
        keep clear of other nodes (well under a second for small graphs,
        about a second at 40 variables); it works without Graphviz.
    node_size : float, optional
        Node diameter. Default 0.2.
    node_color : str, optional
        Fill color for nodes. Default ``'lightgrey'``.
    arrow_linewidth : float, optional
        Edge width. Default 3.
    label_fontsize : float, optional
        Base font size; the title uses ``label_fontsize + 2`` and the legend
        defaults to ``label_fontsize - 1``. Default 10.
    node_label_size : float, optional
        Font size for node labels. Default 12.
    link_label_fontsize : float, optional
        Font size for edge lag labels; ``0`` hides them. Default 10.
    curved_radius : float, optional
        Curvature of edges. Default 0.2.
    tp_color : str, optional
        Color for true-positive edges. Default ``'green'``.
    fp_color : str, optional
        Color for false-positive edges. Default ``'orange'``.
    fp_style : str, optional
        Line style for FP edges (``'solid'``, ``'dashed'``, ``'dotted'``, …).
        Default ``'solid'``.
    fp_linewidth : float, optional
        Line width for FP edges. Default is ``arrow_linewidth`` (same as TP).
        Set smaller (e.g. ``arrow_linewidth * 0.6``) to visually de-emphasise
        false positives relative to true positives.
    fn_color : str, optional
        Color for false-negative edges. Default ``'red'``.
    fn_style : str, optional
        Line style for FN edges. Default ``'dashed'``.
    fn_linewidth : float, optional
        Line width for FN (missed) edges. Default is ``arrow_linewidth * 0.4``.
    title : str, optional
        Plot title.
    show_legend : bool, optional
        Whether to show the TP / FP / FN legend. Default *True*.
    legend_loc : str, optional
        Legend location (any valid matplotlib ``loc``), or ``'below'`` (alias
        ``'bottom'``) to put
        it under the graph, outside the axes, so it never covers an edge (the
        bottom margin is raised to fit it; with *fig_ax*, save with
        ``bbox_inches="tight"``). With ``'below'`` the axis limits also cover
        curved edges, so panels sharing *node_pos* may differ slightly in
        scale. Default ``'best'``: matplotlib places it where it overlaps the drawn
        graph least.
    legend_fontsize : float, optional
        Font size for legend text. Defaults to ``label_fontsize - 1``.
    legend_framealpha : float, optional
        Opacity of the legend box background. Default ``0.8``. Set to ``0``
        to make the box transparent so it does not obscure graph nodes on
        small figures.
    legend_markerscale : float, optional
        Scale factor for legend marker size. Default ``1.0``.
    return_pos : bool, optional
        If *True*, return ``(fig, ax, node_pos_dict)`` instead of ``(fig, ax)``.

    Returns
    -------
    fig, ax   or   fig, ax, node_pos_dict
    """
    gt = _to_bool(graph_true, ground_truth=True)
    disc, adjacency = _resolve_graph(
        graph_discovered, undirected=undirected, conflict=conflict
    )

    if fn_linewidth is None:
        fn_linewidth = arrow_linewidth * 0.4
    if fp_linewidth is None:
        fp_linewidth = arrow_linewidth
    if legend_fontsize is None:
        legend_fontsize = label_fontsize - 1
    # "bottom" is accepted too, as in the lag-function plots.
    legend_below = legend_loc in ("below", "bottom")

    N = gt.shape[0]
    tau_max = gt.shape[2] - 1

    if var_names is None:
        var_names = [str(i) for i in range(N)]

    # ------------------------------------------------------------------
    # Build a networkx graph for layout computation (union of all edges)
    # ------------------------------------------------------------------
    union = gt | disc | adjacency
    # Ignore self-loops at lag 0
    for i in range(N):
        union[i, i, 0] = False
    net = np.any(union[:, :, :], axis=2)
    # For layout purposes use upper triangle for undirected positioning
    G = nx.Graph()
    G.add_nodes_from(range(N))
    for i in range(N):
        for j in range(N):
            if i != j and net[i, j]:
                G.add_edge(i, j)

    # ------------------------------------------------------------------
    # Classify adjacency claims and the true edges they cover
    # ------------------------------------------------------------------
    # Lag-0 adjacencies are canonical (upper triangle, counted once). A
    # correct adjacency covers the true directed edge, so it is not also
    # reported as missed.
    adj_correct = {}  # (i, j) -> lags
    adj_spurious = {}
    self_adj_correct = {}  # i -> lags of lagged o-o / x-x self-links
    self_adj_spurious = {}
    covered = np.zeros(gt.shape, dtype=bool)
    for i in range(N):
        for j in range(N):
            for tau in range(tau_max + 1):
                if not adjacency[i, j, tau]:
                    continue
                if tau == 0:
                    a, b = (i, j) if i < j else (j, i)
                    already_directed = disc[a, b, 0] or disc[b, a, 0]
                    is_true = gt[a, b, 0] or gt[b, a, 0]
                else:
                    a, b = i, j
                    already_directed = disc[a, b, tau]
                    is_true = gt[a, b, tau]
                if is_true:
                    # A correct adjacency covers the true directed edge even
                    # when a directed claim is also present, so it is not
                    # reported as missed.
                    if tau == 0:
                        covered[a, b, 0] = covered[b, a, 0] = True
                    else:
                        covered[a, b, tau] = True
                if already_directed:
                    # A directed claim at the same cell already draws it.
                    continue
                if a == b:
                    # Self-links are drawn only as loops (show_self_loops).
                    target = self_adj_correct if is_true else self_adj_spurious
                    target.setdefault(a, []).append(tau)
                    continue
                if is_true:
                    adj_correct.setdefault((a, b), []).append(tau)
                else:
                    adj_spurious.setdefault((a, b), []).append(tau)

    # ------------------------------------------------------------------
    # Classify edges per (i, j) pair
    # ------------------------------------------------------------------
    # For each directed pair (i→j), collect per-lag status
    edge_info = {}  # (i,j) -> list of (lag, status)
    for i in range(N):
        for j in range(N):
            if i == j:
                continue
            lags_tp, lags_fp, lags_fn = [], [], []
            for tau in range(0 if i != j else 1, tau_max + 1):
                if tau == 0 and i == j:
                    continue
                in_gt = gt[i, j, tau]
                in_disc = disc[i, j, tau]
                if in_gt and in_disc:
                    lags_tp.append(tau)
                elif in_disc and not in_gt:
                    lags_fp.append(tau)
                elif in_gt and not in_disc and not covered[i, j, tau]:
                    lags_fn.append(tau)
            if lags_tp or lags_fp or lags_fn:
                edge_info[(i, j)] = (lags_tp, lags_fp, lags_fn)

    # ------------------------------------------------------------------
    # Compute positions
    # ------------------------------------------------------------------
    if node_pos is not None:
        pos = {i: (node_pos["x"][i], node_pos["y"][i]) for i in range(N)}
    elif isinstance(node_layout, str) and node_layout.lower().strip() == "auto":
        from ._layout_search import auto_layout

        # Score exactly the strokes drawn below, with the radii they get.
        planned = {}
        arcs = [
            (i, j, _next_radius(planned, i, j, curved_radius))
            for i, j in _stroke_plan(edge_info, adj_correct, adj_spurious)
        ]
        pos = auto_layout(G, seed=42, node_size=node_size, arcs=arcs)
    else:
        pos = compute_node_positions(G, layout=node_layout, seed=42)

    # ------------------------------------------------------------------
    # Set up figure
    # ------------------------------------------------------------------
    own_figure = fig_ax is None
    if fig_ax is None:
        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(111, frame_on=False)
    else:
        fig, ax = fig_ax

    if title:
        ax.set_title(title, fontsize=label_fontsize + 2)

    ax.spines["left"].set_color("none")
    ax.spines["right"].set_color("none")
    ax.spines["bottom"].set_color("none")
    ax.spines["top"].set_color("none")
    ax.set_xticks([])
    ax.set_yticks([])

    # Invisible scatter to fix matplotlib auto-scaling
    ax.scatter(0, 0, zorder=-10, alpha=0)

    # ------------------------------------------------------------------
    # Draw nodes
    # ------------------------------------------------------------------
    node_patches = {}
    for n in range(N):
        c = Ellipse(
            pos[n],
            width=node_size,
            height=node_size,
            clip_on=False,
            facecolor=node_color,
            edgecolor=node_color,
            zorder=2,
        )
        ax.add_patch(c)
        node_patches[n] = c
        ax.text(
            pos[n][0],
            pos[n][1],
            var_names[n],
            fontsize=node_label_size,
            horizontalalignment="center",
            verticalalignment="center",
            zorder=5,
        )

    # ------------------------------------------------------------------
    # Draw edges
    # ------------------------------------------------------------------
    seen = {}  # (i,j) -> list of rad values already used

    def _draw_arrow(ax, i, j, color, linestyle, lw, label_text, zorder=0, arrow=True):
        """Draw a curved arrow from node i to node j."""
        n1 = node_patches[i]
        n2 = node_patches[j]
        coor1 = n1.center
        coor2 = n2.center

        rad = _next_radius(seen, i, j, curved_radius)

        arrowstyle = (
            "Simple, head_width=2, head_length=2, tail_width=1" if arrow else "-"
        )
        e_p = FancyArrowPatch(
            coor1,
            coor2,
            arrowstyle=arrowstyle,
            connectionstyle=f"arc3,rad={rad}",
            mutation_scale=1 * lw,
            # "Simple" arrows are filled (width from mutation_scale); a "-"
            # line has no fill and is drawn only by its stroke.
            lw=lw if not arrow else (0.0 if linestyle == "solid" else lw * 0.3),
            aa=True,
            alpha=1.0,
            linestyle=linestyle,
            color=color,
            clip_on=False,
            patchA=n1,
            patchB=n2,
            shrinkA=0,
            shrinkB=0,
            zorder=zorder,
            capstyle="butt",
        )
        ax.add_artist(e_p)
        if legend_below:
            # Edges are added with add_artist, so autoscaling ignores them. Add
            # the arc's extreme points so a curve bulging past the nodes stays
            # clear of the legend under the axes. Only here: other plots keep
            # node-only limits, so panels sharing node_pos share their scale.
            p0, p2 = np.asarray(coor1, float), np.asarray(coor2, float)
            d = p2 - p0
            p1 = (p0 + p2) / 2 + rad * np.array([d[1], -d[0]])
            denom = p0 - 2 * p1 + p2
            with np.errstate(divide="ignore", invalid="ignore"):
                t_ext = np.where(denom != 0, (p0 - p1) / denom, -1.0)
            extremes = [
                (1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t**2 * p2
                for t in t_ext
                if 0 < t < 1
            ]
            if extremes:
                ax.update_datalim(extremes)

        # Draw label at midpoint of the edge
        if label_text and link_label_fontsize > 0:
            # Use an invisible marker arrow to find the midpoint
            e_marker = FancyArrowPatch(
                coor1,
                coor2,
                arrowstyle="-",
                connectionstyle=f"arc3,rad={rad}",
                mutation_scale=1 * lw,
                lw=0.0,
                alpha=0.0,
                color=color,
                clip_on=False,
                patchA=n1,
                patchB=n2,
                shrinkA=0,
                shrinkB=0,
                zorder=-10,
            )
            ax.add_artist(e_marker)
            # Get rendered curve from the no-arrowhead marker (not the
            # arrow patch, whose polygon includes the arrowhead outline).
            # Then find the point on the rendered curve closest to the
            # middle Bezier control point — same approach as _core.py.
            ctrl = e_marker.get_path().vertices.copy()
            ctrl_mid = ctrl[len(ctrl) // 2]
            polys = e_marker.get_path().to_polygons(transform=None)
            if polys and len(polys[0]) > 2:
                rendered = np.asarray(polys[0])
                dists = np.sum((rendered - ctrl_mid) ** 2, axis=1)
                mid = rendered[np.argmin(dists)]
            else:
                mid = ctrl_mid

            _draw_label(ax, mid, label_text)

    def _draw_label(ax, xy, label_text):
        bg = ax.get_facecolor()  # RGBA tuple
        luminance = 0.299 * bg[0] + 0.587 * bg[1] + 0.114 * bg[2]
        text_color = "black" if luminance > 0.5 else "white"
        stroke_color = "white" if text_color == "black" else "black"
        txt = ax.text(
            xy[0],
            xy[1],
            label_text,
            fontsize=link_label_fontsize,
            verticalalignment="center",
            horizontalalignment="center",
            color=text_color,
            fontweight="bold",
            zorder=3,
        )
        txt.set_path_effects(
            [PathEffects.withStroke(linewidth=3, foreground=stroke_color)]
        )

    for (i, j), (lags_tp, lags_fp, lags_fn) in edge_info.items():
        # Build label and decide color
        has_tp = len(lags_tp) > 0
        has_fp = len(lags_fp) > 0
        has_fn = len(lags_fn) > 0

        # Case 1: Only TP lags — solid green edge
        if has_tp and not has_fp and not has_fn:
            label = ",".join(str(l) for l in sorted(lags_tp))  # noqa: E741
            _draw_arrow(ax, i, j, tp_color, "solid", arrow_linewidth, label, zorder=0)

        # Case 2: Only FP lags
        elif has_fp and not has_tp and not has_fn:
            label = ",".join(str(l) for l in sorted(lags_fp))  # noqa: E741
            _draw_arrow(ax, i, j, fp_color, fp_style, fp_linewidth, label, zorder=0)

        # Case 3: Only FN lags — dashed red edge
        elif has_fn and not has_tp and not has_fp:
            label = ",".join(str(l) for l in sorted(lags_fn))  # noqa: E741
            _draw_arrow(ax, i, j, fn_color, fn_style, fn_linewidth, label, zorder=-1)

        # Case 4: Mixed — build per-lag annotated label
        else:
            disc_lags = sorted(lags_tp + lags_fp)
            if disc_lags:
                # When FP lags outnumber TP, use FP style/width for the combined edge
                fp_dominant = len(lags_fp) > len(lags_tp)
                edge_color = fp_color if fp_dominant else tp_color
                edge_style = fp_style if fp_dominant else "solid"
                edge_lw = fp_linewidth if fp_dominant else arrow_linewidth
                # Build annotated label: lag✓ for TP, lag✗ for FP
                parts = []
                for l in disc_lags:  # noqa: E741
                    if l in lags_tp:
                        parts.append(f"{l}\u2713")
                    else:
                        parts.append(f"{l}\u2717")
                label = ",".join(parts)
                _draw_arrow(ax, i, j, edge_color, edge_style, edge_lw, label, zorder=0)

            # Draw FN part as separate dashed arrow
            if lags_fn:
                fn_label = ",".join(str(l) for l in sorted(lags_fn))  # noqa: E741
                _draw_arrow(
                    ax, i, j, fn_color, fn_style, fn_linewidth, fn_label, zorder=-1
                )

    # Undirected adjacency claims: correct ones in their own colour, spurious
    # ones as false positives. No arrowhead, because orientation is unknown.
    for (i, j), lags in adj_correct.items():
        label = ",".join(str(l) for l in sorted(lags))  # noqa: E741
        _draw_arrow(
            ax,
            i,
            j,
            adjacency_color,
            "solid",
            arrow_linewidth,
            label,
            zorder=0,
            arrow=False,
        )
    for (i, j), lags in adj_spurious.items():
        label = ",".join(str(l) for l in sorted(lags))  # noqa: E741
        _draw_arrow(
            ax,
            i,
            j,
            fp_color,
            fp_style,
            fp_linewidth,
            label,
            zorder=0,
            arrow=False,
        )

    if show_self_loops:
        # Reserve the loop envelope around every node, drawn or not, so the
        # limits depend only on the layout and panels sharing node_pos keep
        # one scale. A loop's control points reach r + 1.3 * node_size, and
        # its label sits a little past the apex.
        pad = node_size * (0.5 + 1.3 + 0.35)
        ax.update_datalim(
            [
                (x + dx, y + dy)
                for x, y in pos.values()
                for dx, dy in ((pad, 0), (-pad, 0), (0, pad), (0, -pad))
            ]
        )
        loop_lw = self_loop_linewidth
        if loop_lw is None:
            loop_lw = fn_linewidth
        _draw_self_loops(
            ax,
            gt,
            disc,
            self_adj_correct,
            self_adj_spurious,
            pos,
            node_size,
            edges=[(a, b, r) for (a, b), rads in seen.items() for r in rads],
            styles={
                "tp": (tp_color, "solid", loop_lw),
                "fp": (
                    fp_color,
                    fp_style,
                    loop_lw
                    * (fp_linewidth / arrow_linewidth if arrow_linewidth else 1.0),
                ),
                "fn": (fn_color, fn_style, min(fn_linewidth, loop_lw)),
                "adj": (adjacency_color, "solid", loop_lw),
            },
            draw_label=_draw_label if link_label_fontsize > 0 else None,
        )

    if show_self_loops or legend_below:
        ax.autoscale_view()
    ax.set_aspect("equal")

    # ------------------------------------------------------------------
    # Legend
    # ------------------------------------------------------------------
    if show_legend:
        legend_handles = [
            mpatches.Patch(
                facecolor=tp_color, edgecolor=tp_color, label="TP (correct)"
            ),
            mpatches.Patch(
                facecolor=fp_color, edgecolor=fp_color, label="FP (spurious)"
            ),
            mpatches.Patch(
                facecolor=fn_color,
                edgecolor=fn_color,
                linestyle="dashed",
                alpha=0.4,
                label="FN (missed)",
            ),
        ]
        if adj_correct or (show_self_loops and self_adj_correct):
            legend_handles.append(
                mpatches.Patch(
                    facecolor=adjacency_color,
                    edgecolor=adjacency_color,
                    label="Adjacency (correct, unoriented)",
                )
            )
        placement = {"loc": legend_loc}
        if legend_below:
            placement = {
                "loc": "upper center",
                "bbox_to_anchor": (0.5, 0.0),
                "ncol": 2,
            }
        legend = ax.legend(
            handles=legend_handles,
            **placement,
            fontsize=legend_fontsize,
            framealpha=legend_framealpha,
            markerscale=legend_markerscale,
        )
        if legend_below:
            # Two columns only if they fit this panel's width; else stack them.
            # get_window_extent() without a renderer works on every backend;
            # apply_aspect() first so the width is the box actually drawn.
            ax.apply_aspect()
            if legend.get_window_extent().width > ax.get_window_extent().width:
                placement["ncol"] = 1
                ax.legend(
                    handles=legend_handles,
                    **placement,
                    fontsize=legend_fontsize,
                    framealpha=legend_framealpha,
                    markerscale=legend_markerscale,
                )
        if legend_below and own_figure:
            # The legend sits outside the axes; raise the bottom margin until
            # it fits. Measure after apply_aspect(): the equal-aspect box, not
            # the subplot slot, is what the legend hangs from.
            pad = 4  # pixels
            for _ in range(4):
                ax.apply_aspect()
                short = (pad - ax.get_legend().get_window_extent().y0) / fig.bbox.height
                if short <= 0:
                    break
                sp = fig.subplotpars
                fig.subplots_adjust(bottom=min(sp.bottom + short, sp.top - 0.05))

    # ------------------------------------------------------------------
    # Return
    # ------------------------------------------------------------------
    node_pos_out = {
        "x": np.array([pos[i][0] for i in range(N)]),
        "y": np.array([pos[i][1] for i in range(N)]),
    }

    if return_pos:
        return fig, ax, node_pos_out
    return fig, ax


# Re-export from canonical location (causalts.cdnots) for backwards compatibility
from ..cdnots.phase3_utils import build_pvalue_matrix  # noqa: E402,F401

# ======================================================================
# Metrics summary bar chart
# ======================================================================


def plot_metrics_summary(
    graph_true,
    graph_discovered,
    metrics=None,
    level="lag",
    exclude_self_loops=False,
    fig_ax=None,
    figsize=None,
    bar_color="steelblue",
    title=None,
):
    """Bar chart of graph evaluation metrics.

    Parameters
    ----------
    graph_true : array-like, shape (N, N, tau_max+1)
        Ground truth graph (0/1).
    graph_discovered : array-like, shape (N, N, tau_max+1)
        Discovered graph (0/1).
    metrics : list of str, optional
        Metric names to show. Default ``["Precision", "Recall", "F1", "SHD"]``.
        Valid names: any key returned by ``evaluate_graph`` — e.g.
        ``"TPR"``, ``"FPR"``, ``"Precision"``, ``"Recall"``, ``"F1"``, ``"SHD"``,
        ``"TP"``, ``"FP"``, ``"FN"``, ``"TN"`` (per-lag) or their ``_pair``
        variants when *level="pair"*.
    level : str, optional
        ``"lag"`` for per-lag metrics, ``"pair"`` for pair-level. Default ``"lag"``.
    exclude_self_loops : bool, optional
        If *True*, exclude autodependencies (self-loops at all lags) from
        per-lag evaluation. Makes per-lag metrics directly comparable with
        pair-level. Default *False*.
    fig_ax : tuple (fig, ax), optional
        Existing figure and axes.
    figsize : tuple, optional
        Figure size.
    bar_color : str, optional
        Bar fill color. Default ``'steelblue'``.
    title : str, optional
        Plot title.

    Returns
    -------
    fig, ax
    """
    from ..utils.helpers import evaluate_graph

    # Uncast, so evaluate_graph rejects scores or marks instead of an int8
    # cast silently scoring them as "no edge".
    results = evaluate_graph(
        graph_discovered, graph_true, exclude_self_loops=exclude_self_loops
    )

    if metrics is None:
        metrics = ["Precision", "Recall", "F1", "SHD"]

    if level == "pair":
        suffix_map = {
            "Precision": "Precision_pair",
            "Recall": "TPR_pair",
            "F1": "F1_pair",
            "SHD": "SHD_pair",
            "TPR": "TPR_pair",
            "FPR": "FPR_pair",
        }
        keys = [suffix_map.get(m, m) for m in metrics]
    else:
        keys = [("Recall" if m == "Recall" else m) for m in metrics]
        keys = [("TPR" if k == "Recall" else k) for k in keys]

    values = [results[k] for k in keys]

    # Identify ratio metrics (0-1) vs count metrics (SHD, TP, etc.)
    ratio_idx = [
        i
        for i, m in enumerate(metrics)
        if m in ("Precision", "Recall", "F1", "TPR", "FPR")
    ]

    if fig_ax is None:
        fig, ax = plt.subplots(figsize=figsize or (6, max(2.5, 0.6 * len(metrics))))
    else:
        fig, ax = fig_ax

    y_pos = np.arange(len(metrics))
    bars = ax.barh(y_pos, values, color=bar_color, edgecolor="white", height=0.6)

    # Annotate bars
    for i, (bar, val) in enumerate(zip(bars, values)):
        fmt = f"{val:.2f}" if i in ratio_idx else f"{val:g}"
        ax.text(
            bar.get_width() + 0.02,
            bar.get_y() + bar.get_height() / 2,
            fmt,
            va="center",
            fontsize=10,
            fontweight="bold",
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(metrics, fontsize=11)
    ax.invert_yaxis()
    ax.set_xlim(0, max(values) * 1.2 if max(values) > 0 else 1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    if title:
        ax.set_title(title, fontsize=13)

    return fig, ax


# ======================================================================
# Per-lag metrics heatmap
# ======================================================================


def plot_lag_metrics(
    graph_true,
    graph_discovered,
    metrics=None,
    fig_ax=None,
    figsize=None,
    cmap="YlGn",
    annotate=True,
    title=None,
    undirected="bidirected",
    conflict="bidirected",
    style="heatmap",
    annotate_numbers=False,
    scale_numbers=True,
):
    """Heatmap (or corrplot-style grid) of precision / recall / F1 by lag.

    Parameters
    ----------
    graph_true : array-like, shape (N, N, tau_max+1)
        Ground truth DAG. Values are 0/1 or string (``'-->'`` / ``'<--'``);
        any other mark (``'o-o'``, ``'x-x'``, ``'<->'``, ``'o->'``, ...) raises
        ``ValueError``.
    graph_discovered : array-like, shape (N, N, tau_max+1)
        Discovered graph, 0/1 or any tigramite edge mark. ``'<->'`` (latent
        confounder) is never counted as an edge. ``'o-o'`` and ``'x-x'`` are
        resolved according to *undirected* and *conflict*.
    metrics : list of str, optional
        Metric rows to show. Default ``["Precision", "Recall", "F1"]``, plus
        the adjacency rows when *undirected* or *conflict* is ``'adjacency'``
        (so every graph scored with that policy gets the same rows).
        Valid names: ``"Precision"``, ``"Recall"``, ``"F1"``, ``"TP"``,
        ``"FP"``, ``"FN"``, ``"SHD"``; unknown names are shown as 0. The
        adjacency variants are ``"Adjacency Precision"``,
        ``"Adjacency Recall"``, ``"Adjacency F1"``, ``"Adjacency TP"``,
        ``"Adjacency FP"``, ``"Adjacency FN"`` and ``"Adjacency SHD"``. The
        colour scale is fixed to [0, 1], so count metrics saturate.
    undirected : str, optional
        ``'drop'``, ``'bidirected'`` or ``'adjacency'`` for discovered
        ``'o-o'`` marks; see :func:`compare_graphs`. Directed metrics exclude
        claims in the adjacency mask, so a true edge found only as an
        adjacency is a directed false negative and an adjacency true
        positive. Default
        ``'bidirected'``.
    conflict : str, optional
        Same choices as *undirected*, for discovered ``'x-x'`` marks.
    fig_ax : tuple (fig, ax), optional
        Existing figure and axes.
    figsize : tuple, optional
        Figure size.
    cmap : str, optional
        Colormap for the cells (all styles but ``'number'`` with
        *scale_numbers*). Default ``'YlGn'``.
    annotate : bool, optional
        Show values in the heatmap cells (``style='heatmap'`` only).
        Default *True*.
    title : str, optional
        Plot title.
    style : {'heatmap', 'circle', 'square', 'number'}, optional
        How each cell shows its value, as in :func:`corrplot`:

        - ``'heatmap'`` (default): a coloured cell, as before.
        - ``'circle'`` / ``'square'``: a glyph coloured like the heatmap whose
          *area* is proportional to the value on the colour scale: its
          diameter (side) is ``0.9 * sqrt(v)`` of a cell, with *v* clipped to
          [0, 1], so a value of 1 fills 90% of the cell width and 0 draws
          nothing. Count metrics saturate at 1, as in colour.
        - ``'number'``: the value alone, its font size growing with the value
          on the same [0, 1] scale by :func:`corrplot`'s rule, kept inside
          the cell with a margin.

        NaN cells are left blank in every style. The glyph and number styles
        draw square cells.
    annotate_numbers : bool, optional
        Also write the value on each circle or square, like
        :func:`corrplot`'s *add_coef*: centred on the glyph, or just below a
        glyph too small to hold it. Ignored by the other styles.
        Default *False*.
    scale_numbers : bool, optional
        For ``style='number'`` and *annotate_numbers*: size each number by its
        value, in regular-weight black (white on a dark glyph; every value
        here is non-negative, so corrplot's sign colours would carry nothing). *False* uses corrplot's
        fixed sizes instead (for ``'number'``, bold in the colormap colour,
        so the colorbar is kept). Default *True*.

    Returns
    -------
    fig, ax
    """
    if style not in _LAG_METRIC_STYLES:
        raise ValueError(
            f"Unknown style {style!r}; use one of {', '.join(_LAG_METRIC_STYLES)}"
        )
    gt = _to_bool(graph_true, ground_truth=True)
    disc, adjacency = _resolve_graph(
        graph_discovered, undirected=undirected, conflict=conflict
    )

    N = gt.shape[0]
    tau_max = gt.shape[2] - 1

    if metrics is None:
        metrics = ["Precision", "Recall", "F1"]
        if "adjacency" in (undirected, conflict):
            metrics = metrics + [
                "Adjacency Precision",
                "Adjacency Recall",
                "Adjacency F1",
            ]

    # Build per-lag mask (exclude self-loops at lag 0)
    mask = np.ones(gt.shape, dtype=bool)
    for i in range(N):
        mask[i, i, 0] = False

    upper = np.triu_indices(N, 1)
    # A directed claim also asserts the adjacency; the mask keeps the two
    # scorings from double-counting the same pair.
    adjacency_claims = disc | adjacency

    # Compute metrics per lag
    data = np.zeros((len(metrics), tau_max + 1))
    for tau in range(tau_max + 1):
        if tau == 0:
            gt_tau = gt[:, :, 0][mask[:, :, 0]]
            disc_tau = disc[:, :, 0][mask[:, :, 0]]
            claimed = (adjacency_claims[:, :, 0] | adjacency_claims[:, :, 0].T)[upper]
            true_adj = (gt[:, :, 0] | gt[:, :, 0].T)[upper]
        else:
            gt_tau = gt[:, :, tau][mask[:, :, tau]]
            disc_tau = disc[:, :, tau][mask[:, :, tau]]
            claimed = adjacency_claims[:, :, tau][mask[:, :, tau]]
            true_adj = gt[:, :, tau][mask[:, :, tau]]

        tp = int(np.sum(gt_tau & disc_tau))
        fp = int(np.sum(~gt_tau & disc_tau))
        # Directed rows stay strict: a true edge found only as an unoriented
        # adjacency is an orientation miss; the adjacency rows credit it.
        fn = int(np.sum(gt_tau & ~disc_tau))
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-12)

        adj_tp = int(np.sum(claimed & true_adj))
        adj_fp = int(np.sum(~true_adj & claimed))
        adj_fn = int(np.sum(true_adj & ~claimed))
        adj_prec = adj_tp / max(adj_tp + adj_fp, 1)
        adj_rec = adj_tp / max(adj_tp + adj_fn, 1)
        adj_f1 = 2 * adj_prec * adj_rec / max(adj_prec + adj_rec, 1e-12)

        metric_map = {
            "Precision": prec,
            "Recall": rec,
            "F1": f1,
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "SHD": fp + fn,
            "Adjacency Precision": adj_prec,
            "Adjacency Recall": adj_rec,
            "Adjacency F1": adj_f1,
            "Adjacency TP": adj_tp,
            "Adjacency FP": adj_fp,
            "Adjacency FN": adj_fn,
            "Adjacency SHD": adj_fp + adj_fn,
        }
        for mi, m in enumerate(metrics):
            data[mi, tau] = metric_map.get(m, 0)

    if style != "heatmap":
        return _plot_lag_metric_glyphs(
            data,
            metrics,
            style,
            fig_ax=fig_ax,
            figsize=figsize,
            cmap=cmap,
            title=title,
            annotate_numbers=annotate_numbers,
            scale_numbers=scale_numbers,
        )

    if fig_ax is None:
        fig, ax = plt.subplots(
            figsize=figsize or (max(4, 1.2 * (tau_max + 1)), max(2, 0.8 * len(metrics)))
        )
    else:
        fig, ax = fig_ax

    im = ax.imshow(data, cmap=cmap, aspect="auto", vmin=0, vmax=1)

    ax.set_xticks(range(tau_max + 1))
    ax.set_xticklabels([str(t) for t in range(tau_max + 1)])
    ax.set_xlabel("Lag", fontsize=11)
    ax.set_yticks(range(len(metrics)))
    ax.set_yticklabels(metrics, fontsize=11)

    if annotate:
        for mi in range(len(metrics)):
            for tau in range(tau_max + 1):
                val = data[mi, tau]
                color = "white" if val > 0.6 else "black"
                ax.text(
                    tau,
                    mi,
                    f"{val:.2f}",
                    ha="center",
                    va="center",
                    fontsize=10,
                    color=color,
                    fontweight="bold",
                )

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    if title:
        ax.set_title(title, fontsize=13)

    return fig, ax


def _plot_lag_metric_glyphs(
    data,
    metrics,
    style,
    fig_ax=None,
    figsize=None,
    cmap="YlGn",
    title=None,
    annotate_numbers=False,
    scale_numbers=True,
):
    """Draw a (metrics x lags) value grid as circles, squares or numbers.

    Cells are one data unit wide with equal aspect, like :func:`corrplot`, so
    its `_NumberSizeFitter` can size the numbers from the drawn cell.
    """
    n_rows, n_cols = data.shape
    cmap = plt.get_cmap(cmap)
    norm = Normalize(vmin=0, vmax=1)
    if fig_ax is None:
        fig, ax = plt.subplots(
            figsize=figsize
            or (
                max(4.0, _LAG_GLYPH_INCH * n_cols + 2.5),
                max(2.5, _LAG_GLYPH_INCH * n_rows + 1.0),
            )
        )
    else:
        fig, ax = fig_ax

    ax.set_aspect("equal")
    ax.set_xlim(-0.5, n_cols - 0.5)
    ax.set_ylim(n_rows - 0.5, -0.5)  # first metric on top, as in the heatmap
    ax.set_xticks(range(n_cols))
    ax.set_xticklabels([str(t) for t in range(n_cols)])
    ax.set_xlabel("Lag", fontsize=11)
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels(metrics, fontsize=11)
    ax.tick_params(length=0)
    for edge in range(n_rows + 1):
        ax.axhline(edge - 0.5, color=_LAG_GRID_COLOR, lw=0.5, zorder=0)
    for edge in range(n_cols + 1):
        ax.axvline(edge - 0.5, color=_LAG_GRID_COLOR, lw=0.5, zorder=0)

    number_texts = {"number": [], "overlay": []}
    patches, values = [], []
    for mi in range(n_rows):
        for tau in range(n_cols):
            val = data[mi, tau]
            if not np.isfinite(val):
                continue  # blank cell
            mag = float(np.clip(norm(val), 0.0, 1.0))
            if style == "number":
                if scale_numbers:
                    # Every value is non-negative, so sign colours would say
                    # nothing: plain black, with the size showing the value.
                    color, weight = "black", "normal"
                else:
                    rgba = cmap(norm(val))
                    lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
                    color, weight = ("black" if lum > 0.5 else rgba), "bold"
                artist = ax.text(
                    tau,
                    mi,
                    f"{val:.2f}",
                    ha="center",
                    va="center",
                    fontsize=_NUMBER_FONTSIZE_FIXED,
                    color=color,
                    fontweight=weight,
                )
                _track_number(
                    number_texts, "number", artist, mag, 1.0 if scale_numbers else None
                )
                continue

            # Area proportional to the value: the side scales with sqrt(v).
            side = np.sqrt(mag) * _LAG_GLYPH_SHRINK
            if side > 0:
                if style == "circle":
                    patches.append(Circle((tau, mi), radius=side / 2))
                else:
                    patches.append(
                        Rectangle((tau - side / 2, mi - side / 2), side, side)
                    )
                values.append(val)
            if annotate_numbers:
                # Black, or white on a dark glyph.
                on_color = (
                    _on_glyph_color(cmap(norm(val)))
                    if scale_numbers and side > 0
                    else "black"
                )
                artist = ax.text(
                    tau,
                    mi,
                    f"{val:.2f}",
                    ha="center",
                    va="center",
                    fontsize=_COEF_FONTSIZE_FIXED,
                    color=on_color,
                    zorder=6,
                )
                if scale_numbers:
                    # The fitter keeps on_color on the glyph and switches to
                    # black when it moves the number below a small one.
                    artist._corrplot_sign_color = "black"
                    artist._corrplot_on_glyph_color = on_color
                _track_number(
                    number_texts,
                    "overlay",
                    artist,
                    mag,
                    1.0 if scale_numbers else None,
                    _glyph_text_width(style, np.sqrt(mag), _LAG_GLYPH_SHRINK),
                )

    mappable = None
    if style != "number":
        collection = PatchCollection(
            patches, cmap=cmap, norm=norm, edgecolor="none", zorder=2
        )
        collection.set_array(np.asarray(values, dtype=float))
        ax.add_collection(collection)
        mappable = collection
    elif not scale_numbers:
        # Fixed-size numbers are coloured by the colormap: keep its scale.
        mappable = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    if mappable is not None:
        fig.colorbar(mappable, ax=ax, fraction=0.046, pad=0.04)

    if title:
        ax.set_title(title, fontsize=13)

    if any(number_texts.values()):
        # Fit now and again at every draw, after any later layout change.
        fitter = _NumberSizeFitter(number_texts, 1.0)
        fitter.fit(ax)
        ax.add_artist(fitter)
    return fig, ax


# ======================================================================
# P-value distribution histogram
# ======================================================================


def plot_pvalue_distribution(
    pvalue_matrix,
    graph_true,
    graph_discovered=None,
    bins=30,
    fig_ax=None,
    figsize=None,
    alpha_line=None,
    true_edge_color="green",
    non_edge_color="grey",
    log_scale=False,
    title=None,
    undirected="bidirected",
    conflict="bidirected",
):
    """Histogram of p-values split by true edges vs non-edges.

    When ``graph_discovered`` is provided, only p-values for edges in the
    discovered graph are shown and the split becomes **TP vs FP** instead
    of "true edges vs non-edges".

    Parameters
    ----------
    pvalue_matrix : array-like, shape (N, N, tau_max+1)
        Matrix of p-values. Use ``NaN`` for untested pairs.
        Also accepts a CausalGraph object with a ``.pvalue_matrix`` attribute.
    graph_true : array-like, shape (N, N, tau_max+1)
        Ground truth DAG. Values are 0/1 or string (``'-->'`` / ``'<--'``);
        any other mark (``'o-o'``, ``'x-x'``, ``'<->'``, ``'o->'``, ...) raises
        ``ValueError``.
    graph_discovered : array-like, shape (N, N, tau_max+1), optional
        Discovered graph, 0/1 or any tigramite edge mark (``'<->'`` is never
        counted as an edge). When given, only edges present in this
        graph are included and the histogram splits into TP vs FP.
        Under the ``'adjacency'`` policy an ``'o-o'`` / ``'x-x'`` pair that
        matches a true edge (in either direction at lag 0, at the same cell at
        later lags) is counted as one TP, using the p-value of the true edge's
        cell, because the orientation is unknown rather than wrong.
    undirected : str, optional
        ``'drop'``, ``'bidirected'`` or ``'adjacency'`` for discovered
        ``'o-o'`` marks; see :func:`compare_graphs`. Default ``'bidirected'``.
    conflict : str, optional
        Same choices as *undirected*, for discovered ``'x-x'`` marks.
    bins : int, optional
        Number of histogram bins. Default 30.
    fig_ax : tuple (fig, ax), optional
        Existing figure and axes.
    figsize : tuple, optional
        Figure size.
    alpha_line : float, optional
        If given, draw a vertical line at this significance level.
    true_edge_color : str, optional
        Histogram color for true edges / TP. Default ``'green'``.
    non_edge_color : str, optional
        Histogram color for non-edges / FP. Default ``'grey'``.
    log_scale : bool, optional
        Use log10 scale for x-axis. Default *False*.
    title : str, optional
        Plot title.

    Returns
    -------
    fig, ax
    """
    # Accept CausalGraph object with .pvalue_matrix attribute
    if hasattr(pvalue_matrix, "pvalue_matrix"):
        pvalue_matrix = pvalue_matrix.pvalue_matrix
    pvals = _as_3d(pvalue_matrix, dtype=float)
    gt = _to_bool(graph_true, ground_truth=True)
    _validate_policies(undirected, conflict)
    if graph_discovered is not None:
        disc, adjacency = _resolve_graph(
            graph_discovered, undirected=undirected, conflict=conflict
        )
    else:
        disc = np.zeros(gt.shape, dtype=bool)
        adjacency = np.zeros(gt.shape, dtype=bool)

    N = gt.shape[0]

    # Mask: valid (not NaN) and not self-loop at lag 0
    valid = ~np.isnan(pvals)
    for i in range(N):
        valid[i, i, 0] = False

    # If discovered graph provided, restrict to discovered edges only
    masked = graph_discovered is not None
    matched_adj = np.zeros(gt.shape, dtype=bool)
    if masked:
        claims = disc.copy()
        if adjacency.any():
            # One p-value per adjacency claim. Lag-0 claims are canonical (upper
            # triangle); prefer the tested cell holding the true edge, else the
            # canonical cell, else its mirror when only that was tested. The
            # pair is scored against the adjacency truth either way.
            adj_cells = adjacency.copy()
            for i, j in zip(*np.nonzero(adjacency[:, :, 0])):
                order = [(i, j), (j, i)]
                if gt[j, i, 0] and not gt[i, j, 0]:
                    order.reverse()
                tested = [c for c in order if valid[c[0], c[1], 0]]
                a, b = tested[0] if tested else (i, j)
                adj_cells[i, j, 0] = False
                adj_cells[a, b, 0] = True
            claims |= adj_cells
            matched_adj = adj_cells & _adjacency_truth(gt)
        valid &= claims

    is_true = gt | matched_adj
    pvals_true = pvals[valid & is_true]
    pvals_non = pvals[valid & ~is_true]

    if fig_ax is None:
        fig, ax = plt.subplots(figsize=figsize or (7, 4))
    else:
        fig, ax = fig_ax

    if log_scale:
        # Replace zeros with small value for log
        pvals_true = np.where(pvals_true == 0, 1e-300, pvals_true)
        pvals_non = np.where(pvals_non == 0, 1e-300, pvals_non)
        all_pv = np.concatenate([pvals_true, pvals_non])
        log_min = (
            np.floor(np.log10(all_pv[all_pv > 0].min()))
            if len(all_pv[all_pv > 0])
            else -10
        )
        bin_edges = np.logspace(log_min, 0, bins + 1)
    else:
        bin_edges = np.linspace(0, 1, bins + 1)

    if masked:
        label_pos = f"TP (n={len(pvals_true)})"
        label_neg = f"FP (n={len(pvals_non)})"
    else:
        label_pos = f"True edges (n={len(pvals_true)})"
        label_neg = f"Non-edges (n={len(pvals_non)})"

    ax.hist(
        pvals_non,
        bins=bin_edges,
        alpha=0.5,
        color=non_edge_color,
        label=label_neg,
        edgecolor="white",
    )
    ax.hist(
        pvals_true,
        bins=bin_edges,
        alpha=0.7,
        color=true_edge_color,
        label=label_pos,
        edgecolor="white",
    )

    if log_scale:
        ax.set_xscale("log")

    if alpha_line is not None:
        ax.axvline(
            alpha_line,
            color="red",
            linestyle="--",
            linewidth=1.5,
            label=f"α = {alpha_line}",
        )

    ax.set_xlabel("p-value" + (" (log scale)" if log_scale else ""), fontsize=11)
    ax.set_ylabel("Count", fontsize=11)
    ax.legend(fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    if title:
        ax.set_title(title, fontsize=13)

    return fig, ax
