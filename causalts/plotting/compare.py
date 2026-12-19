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

import warnings
from functools import partial

import matplotlib.patches as mpatches
import networkx as nx
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.colors import Normalize, is_color_like, to_rgba
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, Rectangle

from .._warnings import external_stacklevel
from ._core import (
    _GRAPHVIZ_LAYOUTS,
    _draw_link_label,
    _root_figure,
    compute_node_positions,
)
from ._highlight import Highlight, resolve_node
from ._labels import (
    LabelRecord,
    curve_fraction,
    curve_point,
    declutter_labels,
    place_along,
    sample_path,
)
from ._self_loops import _self_loop_angle, draw_loops
from ._theme import (
    _contrast_mode,
    contrast_text,
    fade_alphas,
    node_label_color,
    on_background,
    style_colorbar,
    theme_color,
    tweak,
)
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
_LABEL_MODES = ("all", "errors", "none")
_LAG_METRIC_STYLES = ("heatmap", "circle", "square", "number")
# plot_lag_metrics glyph styles: a value of 1 fills this share of the cell width.
_LAG_GLYPH_SHRINK = 0.9
_LAG_GLYPH_INCH = 0.9  # default figure inches per cell for the glyph styles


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


def _check_shape(func, name, shape, ref_name, ref_shape):
    """Compare an input's shape with the reference input's.

    A shape that NumPy cannot broadcast to ``ref_shape`` made the plot fail
    with an IndexError or a broadcasting error: raise a ValueError that names
    both inputs. One that broadcasts (an axis of length 1) is drawn as before,
    with a warning.
    """
    shape, ref_shape = tuple(shape), tuple(ref_shape)
    if shape == ref_shape:
        return
    try:
        fits = np.broadcast_shapes(shape, ref_shape) == ref_shape
    except ValueError:
        fits = False
    if not fits:
        raise ValueError(
            f"{func}: {name} has shape {shape} but {ref_name} has shape "
            f"{ref_shape}; pass graphs over the same variables and lags."
        )
    warnings.warn(
        f"{func}: {name} has shape {shape} but {ref_name} has shape {ref_shape}; "
        "it is broadcast along the length-1 axes.",
        UserWarning,
        stacklevel=external_stacklevel(),
    )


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


def _edge_label_curve(marker):
    """The drawn curve of an edge and its middle, from its label *marker*.

    *marker* is the edge's invisible no-arrowhead twin (the arrow patch's
    polygon would include the arrowhead outline). Its path follows the
    current axes geometry, so call this once the limits and aspect are
    final. Returns ``(curve, mid)``; the middle is the curve point closest
    to the middle Bezier control point, as in plot_graph.
    """
    path = marker.get_path()
    ctrl = path.vertices
    ctrl_mid = ctrl[len(ctrl) // 2]
    polys = path.to_polygons(transform=None)
    if polys and len(polys[0]) > 2:
        coarse = np.asarray(polys[0])
        mid = coarse[np.argmin(np.sum((coarse - ctrl_mid) ** 2, axis=1))]
        # Labels slide along a dense sample of the open arc; the polygon
        # above is coarse and closed by a chord back.
        return sample_path(path), mid
    return np.array([ctrl[0], ctrl[-1]], dtype=float), ctrl_mid


def _place_edge_labels(records):
    """Put edge labels on their edge's curve as currently drawn.

    A single label sits at the middle of the curve; split labels spread
    along it around the middle. Records without a marker (self-loop
    labels) are left alone.
    """
    curves = {}
    for rec in records:
        marker = getattr(rec, "marker", None)
        if marker is None:
            continue
        if id(marker) not in curves:
            curves[id(marker)] = _edge_label_curve(marker)
        curve, mid = curves[id(marker)]
        k, n = rec.slot
        if n == 1:
            frac, xy = curve_fraction(curve, mid), mid
        else:
            frac = place_along(curve_fraction(curve, mid), n)[k]
            xy = curve_point(curve, frac)
        rec.curve, rec.frac = np.asarray(curve, dtype=float), frac
        rec.text.set_position(xy)


def _drawn_obstacles(ax, nodes, records):
    """What a legend inside the axes must not cover, in display space.

    Returns ``(points, boxes)``: points sampled along every visible edge
    and self-loop stroke, and the boxes of the *nodes* and the labels in
    *records*.
    """
    points = []
    for a in list(ax.patches) + list(ax.artists):
        if not isinstance(a, FancyArrowPatch):
            continue
        alpha = a.get_alpha()
        if alpha is not None and alpha <= 1e-6:  # label markers, placeholders
            continue
        points.append(a.get_transform().transform(sample_path(a.get_path(), n=20)))
    boxes = [tuple(p.get_window_extent().extents) for p in nodes]
    boxes += [tuple(r.text.get_window_extent().extents) for r in records]
    points = np.vstack(points) if points else np.empty((0, 2))
    return points, boxes


def _move_legend_clear(legend, obstacles, pad=2.0):
    """Move *legend* to an inside location that covers no *obstacles*.

    Keeps matplotlib's "best" pick if it is clear, else tries the other
    corners and sides. Returns False (the legend left where it was) if
    every location covers an edge, a label or a node.
    """
    points, boxes = obstacles

    def clear():
        x0, y0, x1, y1 = legend.get_window_extent().extents
        x0, y0, x1, y1 = x0 - pad, y0 - pad, x1 + pad, y1 + pad
        inside = (
            (points[:, 0] >= x0)
            & (points[:, 0] <= x1)
            & (points[:, 1] >= y0)
            & (points[:, 1] <= y1)
        )
        if inside.any():
            return False
        return not any(
            min(x1, b[2]) > max(x0, b[0]) and min(y1, b[3]) > max(y0, b[1])
            for b in boxes
        )

    # "best" (0) first, then upper right, upper left, lower left, lower
    # right, right, center left, center right, lower center, upper center.
    def spot(loc):
        _set_legend_loc(legend, loc)
        return legend.get_window_extent().extents

    best = spot(0)
    if clear():
        # "best" is re-chosen at draw time; pin the corner it picked now.
        for loc in range(1, 10):
            if np.allclose(spot(loc), best, atol=1.0):
                return True
        _set_legend_loc(legend, 0)
        return True
    for loc in range(1, 10):
        spot(loc)
        if clear():
            return True
    _set_legend_loc(legend, 0)
    return False


def _set_legend_loc(legend, loc):
    """Move *legend* to matplotlib location code *loc*."""
    set_loc = getattr(legend, "set_loc", None)  # public from matplotlib 3.8
    if set_loc is not None:
        set_loc(loc)
    else:  # matplotlib 3.7
        legend._loc = loc


def _declutter_settled(ax, records, nodes, max_rounds=3):
    """Declutter *records* against the geometry the figure is drawn with.

    A layout engine (``layout="tight"`` / ``"constrained"``) moves the axes
    on every draw, and moved labels can move it again; so lay out, place,
    and repeat until placing no longer changes the axes.
    """
    fig = _root_figure(ax)  # the layout engine lives on the top-level Figure
    engine = fig.get_layout_engine() if hasattr(fig, "get_layout_engine") else None
    # Each round starts from where the labels were drawn, so a label without
    # a curve (a self-loop's) is not nudged again from its last spot.
    homes = [rec.text.get_position() for rec in records]
    for _ in range(max_rounds):
        if engine is not None:
            engine.execute(fig)
        ax.apply_aspect()
        before = ax.get_position().bounds
        for rec, home in zip(records, homes):
            rec.text.set_position(home)
        _place_edge_labels(records)  # the curves follow the final geometry
        declutter_labels(
            ax, records, obstacles=[tuple(p.get_window_extent().extents) for p in nodes]
        )
        if engine is None:
            return
        engine.execute(fig)
        ax.apply_aspect()
        if np.allclose(ax.get_position().bounds, before):
            return


def _queued_label(draw_label, alphas, ax, xy, text):
    draw_label(ax, xy, text, next(alphas, None))


def _default_loop_label(status, tp=(), fp=(), fn=()):
    """The lag list of a loop (``1✓,2✗`` for a mixed one)."""
    if status == "mixed":
        return ",".join(
            f"{t}\u2713" if t in tp else f"{t}\u2717" for t in sorted(tp + fp)
        )
    return ",".join(map(str, sorted(list(tp) + list(fp) + list(fn))))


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
    label_for=None,
    fade=None,
    latent_loops=None,
    latent_adj_loops=None,
):
    """Draw lagged self-links of each node as loops fanned out in its free gap.

    *label_for(i, status, tp=..., fp=..., fn=...)* returns a loop's label
    (None to skip it); by default the lags are listed. *fade(i, lags)*
    returns ``(alpha, colour)`` for one loop, ``(None, None)`` to draw it
    in full; each loop (discovered, missed, adjacency, latent) is decided
    on its own lags. *latent_loops* maps a latent node to the lags of its
    unscored self-link, drawn with the ``"latent"`` style;
    *latent_adj_loops* likewise for unoriented claims (no arrowhead).
    """
    n_nodes, _, n_lags = gt.shape
    latent_loops = latent_loops or {}
    latent_adj_loops = latent_adj_loops or {}
    for i in range(n_nodes):
        lags = range(1, n_lags)
        tp = [t for t in lags if gt[i, i, t] and disc[i, i, t]]
        fp = [t for t in lags if disc[i, i, t] and not gt[i, i, t]]
        fn = [
            t
            for t in lags
            if gt[i, i, t] and not disc[i, i, t] and t not in adj_correct.get(i, [])
        ]
        # (style key, status, tp, fp, fn, arrow)
        loops = []
        if tp and fp:
            key = "fp" if len(fp) > len(tp) else "tp"
            loops.append((key, "mixed", tp, fp, [], True))
        elif tp:
            loops.append(("tp", "tp", tp, [], [], True))
        elif fp:
            loops.append(("fp", "fp", [], fp, [], True))
        if fn:
            loops.append(("fn", "fn", [], [], fn, True))
        if adj_correct.get(i):
            loops.append(("adj", "adj", sorted(adj_correct[i]), [], [], False))
        if adj_spurious.get(i):
            loops.append(("fp", "adj_fp", [], sorted(adj_spurious[i]), [], False))
        if latent_loops.get(i):
            loops.append(("latent", "latent", sorted(latent_loops[i]), [], [], True))
        if latent_adj_loops.get(i):
            lags = sorted(latent_adj_loops[i])
            loops.append(("latent", "latent", lags, [], [], False))
        if not loops:
            continue

        glyphs, label_alphas = [], []
        for key, status, l_tp, l_fp, l_fn, arrow in loops:
            if label_for is None:
                label = _default_loop_label(status, l_tp, l_fp, l_fn)
            else:
                label = label_for(i, status, tp=l_tp, fp=l_fp, fn=l_fn)
            alpha, colour = (None, None)
            if fade is not None:
                alpha, colour = fade(i, list(l_tp) + list(l_fp) + list(l_fn))
            colour = styles[key][0] if colour is None else colour
            if alpha is not None:  # bake the fade into the colour
                colour = to_rgba(colour, alpha * to_rgba(colour)[3])
            if label:
                label_alphas.append(alpha)
            glyphs.append(
                (
                    colour,
                    *styles[key][1:],
                    label,
                    arrow,
                    -1 if key in ("fn", "latent") else 0,
                )
            )

        label_fn = None
        if draw_label is not None:
            # draw_loops labels the loops in order: hand each its own alpha.
            label_fn = partial(_queued_label, draw_label, iter(label_alphas))

        draw_loops(
            ax, pos[i], node_size, _self_loop_angle(i, pos, edges), glyphs, label_fn
        )


def _explicit_fill(node_color, n, var_names):
    """Whether *node_color* sets node *n*'s fill itself (dict or per-node list)."""
    if isinstance(node_color, dict):
        return _has_key(node_color, n, var_names)
    return isinstance(node_color, (list, tuple, np.ndarray)) and not is_color_like(
        node_color
    )


def _has_key(mapping, n, var_names):
    """Whether *mapping* names node *n* by index or name."""
    return n in mapping or var_names[n] in mapping


def _node_fills(node_color, var_names, n):
    """One fill colour per node from a colour, a ``{node: colour}`` dict or a list."""
    if isinstance(node_color, dict):
        fills = [theme_color(None, "node_face")] * n
        for key, colour in node_color.items():
            fills[resolve_node(key, var_names, "node_color key")] = colour
        return fills
    if isinstance(node_color, np.ndarray) and not is_color_like(node_color):
        node_color = list(node_color)  # e.g. plt.cm.tab10(np.arange(n))
    if isinstance(node_color, (list, tuple)) and not is_color_like(node_color):
        # one colour per node; 3 or 4 numbers are one RGB(A) colour, as before
        if len(node_color) != n:
            raise ValueError(f"node_color has {len(node_color)} colours for {n} nodes")
        bad = [c for c in node_color if not is_color_like(c)]
        if bad:
            raise ValueError(f"node_color has entries that are not colours: {bad!r}")
        return list(node_color)
    if not is_color_like(node_color):
        raise ValueError(f"node_color {node_color!r} is not a colour")
    return [node_color] * n


def _pad_latent(disc, adjacency, shape, latent):
    """Give a discovered graph without the latent rows the full *shape*.

    A discovered graph usually covers only the observed variables; when the
    latent nodes are the last rows of *graph_true*, it is padded with empty
    latent rows and columns.
    """
    if disc.shape == shape:
        return disc, adjacency
    n_obs, n = disc.shape[0], shape[0]
    if not latent or latent != list(range(n_obs, n)) or disc.shape[2] != shape[2]:
        raise ValueError(
            f"graph_discovered has shape {disc.shape} but graph_true {shape}; "
            "a smaller discovered graph is accepted only when latent_nodes "
            "are the last rows of graph_true"
        )
    padded = []
    for arr in (disc, adjacency):
        full = np.zeros(shape, dtype=bool)
        full[:n_obs, :n_obs] = arr
        padded.append(full)
    return tuple(padded)


def _self_loop_info(gt, disc, covered):
    """``{(i, i): (tp, fp, fn)}`` lags of the lagged self-links."""
    info = {}
    for i in range(gt.shape[0]):
        lags = range(1, gt.shape[2])
        tp = [t for t in lags if gt[i, i, t] and disc[i, i, t]]
        fp = [t for t in lags if disc[i, i, t] and not gt[i, i, t]]
        fn = [
            t
            for t in lags
            if gt[i, i, t] and not disc[i, i, t] and not covered[i, i, t]
        ]
        if tp or fp or fn:
            info[(i, i)] = (tp, fp, fn)
    return info


def _present_categories(edge_info, adj_spurious, self_adj_spurious):
    """The legend categories (``'tp'``, ``'fp'``, ``'fn'``) drawn at least once."""
    present = set()
    for lags_tp, lags_fp, lags_fn in edge_info.values():
        for key, lags in (("tp", lags_tp), ("fp", lags_fp), ("fn", lags_fn)):
            if lags:
                present.add(key)
    if adj_spurious or self_adj_spurious:
        present.add("fp")
    return present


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


def _stroke_plan(edge_info, adj_correct, adj_spurious, latent=()):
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
    plan += list(adj_correct) + list(adj_spurious) + list(latent)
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
    node_color=None,
    arrow_linewidth=3,
    label_fontsize=10,
    node_label_size=12,
    link_label_fontsize=10,
    curved_radius=0.2,
    tp_color=None,
    fp_color=None,
    fp_style="solid",
    fp_linewidth=None,
    fn_color=None,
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
    adjacency_color=None,
    show_self_loops=False,
    self_loop_linewidth=None,
    link_labels="all",
    split_mixed_labels=False,
    avoid_label_overlap=False,
    legend_entries="all",
    return_legend_handles=False,
    highlight_nodes=None,
    highlight_edges=None,
    highlight_incident=False,
    fade_alpha=None,
    fade_color=None,
    latent_nodes=None,
    latent_color=None,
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
        ``'adjacency'``. Spurious adjacency claims use *fp_color*.
        Default: the theme's ``adjacency`` colour (``'tab:blue'`` in the light theme).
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
        layouts fall back to ``'auto'`` (``'circular'`` above 500 nodes) with a
        warning when Graphviz is unavailable. ``'auto'`` places nodes so the drawn edges cross less and
        keep clear of other nodes (well under a second for small graphs,
        about a second at 40 variables); it works without Graphviz.
    node_size : float, optional
        Node diameter. Default 0.2.
    node_color : color, dict or list, optional
        Fill colour for the nodes. Default: the theme's node fill
        (``'lightgrey'`` in the light theme). A dict maps
        variable names or indices to colours (like ``plot_graph``'s
        *special_nodes*, without the lag); nodes it leaves out get the
        default fill. A list or tuple of colours, or an ``(N, 3)`` /
        ``(N, 4)`` array such as ``plt.cm.tab10(np.arange(N))``, gives one
        colour per node (3 or 4 numbers are read as one RGB(A) colour).
        Latent nodes are filled with the background colour (white in the
        light theme) unless a dict or per-node colours
        set their fill.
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
        Color for true-positive edges. Default: the theme's ``tp`` colour (``'green'`` in the light theme).
    fp_color : str, optional
        Color for false-positive edges. Default: the theme's ``fp`` colour (``'orange'`` in the light theme).
    fp_style : str, optional
        Line style for FP edges (``'solid'``, ``'dashed'``, ``'dotted'``, …).
        Default ``'solid'``.
    fp_linewidth : float, optional
        Line width for FP edges. Default is ``arrow_linewidth`` (same as TP).
        Set smaller (e.g. ``arrow_linewidth * 0.6``) to visually de-emphasise
        false positives relative to true positives.
    fn_color : str, optional
        Color for false-negative edges. Default: the theme's ``fn`` colour (``'red'`` in the light theme).
    fn_style : str, optional
        Line style for FN edges. Default ``'dashed'``.
    fn_linewidth : float, optional
        Line width for FN (missed) edges. Default is ``arrow_linewidth * 0.4``.
    title : str, optional
        Plot title.
    show_legend : bool, optional
        Whether to show the TP / FP / FN legend. Default *True*.
    legend_entries : {'all', 'present'}, optional
        ``'all'`` (default) always lists TP, FP and FN; ``'present'`` lists
        only the categories drawn in this panel. The legend is left out when
        nothing is drawn.
    return_legend_handles : bool, optional
        Also return the legend handles (after *legend_entries* filtering) as
        the last item, e.g. to draw one legend for several panels with
        ``show_legend=False``: collect the handles of each panel, keep one
        per label (``list({h.get_label(): h for h in handles}.values())``) and
        pass them to ``fig.legend``. Default *False*.
    legend_loc : str, optional
        Legend location (any valid matplotlib ``loc``), or ``'below'`` (alias
        ``'bottom'``) to put
        it under the graph, outside the axes, so it never covers an edge (the
        bottom margin is raised to fit it; with *fig_ax*, save with
        ``bbox_inches="tight"``). With ``'below'`` the axis limits also cover
        curved edges, so panels sharing *node_pos* may differ slightly in
        scale. Default ``'best'``: the first spot inside the axes that covers
        no edge, label or node (matplotlib's own pick if it is clear); if
        there is none, the legend goes ``'below'`` on its own figure, and
        stays at matplotlib's pick with *fig_ax* (then pass ``'below'``, or
        ``show_legend=False`` with *return_legend_handles* for a
        figure-level legend).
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
    link_labels : {'all', 'errors', 'none'} or callable, optional
        Which edges get a lag label. ``'all'`` (default) labels every edge;
        ``'errors'`` only FP and FN edges (on a mixed edge, only the FP lags,
        as ``2✗``); ``'none'`` hides all labels. A callable receives one dict
        per drawn edge and returns its label: a string (or a number), a list
        of them (drawn apart along the edge) or None for no label. The dict holds
        ``i``, ``j`` (indices), ``source``, ``target`` (names), ``status``
        (``'tp'``, ``'fp'``, ``'fn'``, ``'mixed'`` for the discovered stroke
        of an edge that also has another status, ``'adj'``, ``'adj_fp'``,
        ``'latent'`` for an edge of a latent node, its lags in ``tp_lags``),
        ``tp_lags``, ``fp_lags``, ``fn_lags`` (the lags of this stroke),
        ``true_lags`` (all lags of i -> j in *graph_true*) and ``label``
        (the default text). Callable labels are drawn at normal weight,
        in *link_label_fontsize*. For example,
        ``lambda e: f"✗ {e['fp_lags'][0]} (true {e['true_lags'][0]})"
        if e["fp_lags"] and e["true_lags"] else e["label"]``.
    split_mixed_labels : bool, optional
        Draw the TP and FP lags of a mixed edge as two labels along the edge
        (``1✓`` and ``2✗``) instead of one (``1✓,2✗``). Default *False*.
    avoid_label_overlap : bool, optional
        Move lag labels that overlap another label or a node (its circle
        or its name): first along their own edge, then sideways. Labels are
        kept apart from each other first, and off the nodes wherever a free
        spot exists.
        Positions are worked out for the figure size at the time of the
        call, so resize the figure before, not after. Default *False*.

    highlight_nodes : list, optional
        Variable names or indices to draw in full; everything that is not
        highlighted is faded (see *fade_alpha*). Nothing fades when neither
        *highlight_nodes* nor *highlight_edges* is given.
    highlight_edges : list of tuple, optional
        Edges to draw in full, as ``(i, j)`` (every lag) or ``(i, j, lag)``,
        with i and j names or indices. ``(i, j, lag)`` highlights the stroke
        that carries *lag* (TP and FP lags share a stroke, FN lags have their
        own); a lag-0 unoriented adjacency matches either order. ``(i, i, lag)``
        is a self-loop (with ``show_self_loops=False`` it keeps only node i
        in full). The end nodes of a highlighted edge stay in full.
    highlight_incident : bool, optional
        Also highlight every edge touching a highlighted node, and the node
        at its other end. Default *False*.
    fade_alpha : float or (float, float, float), optional
        Opacity of faded nodes, edges, labels and loops, or separate
        ``(edges, nodes, labels)`` values. Default: the
        theme's (0.2 in the light theme; the dark theme keeps faded edges
        at 0.4 and nodes and labels at 0.75).
    fade_color : color, optional
        If given, faded edges and nodes are also drawn in this colour (e.g.
        ``'lightgrey'``); use ``fade_alpha=1`` for grey without transparency.
        The legend keeps the TP / FP / FN colours.
    latent_nodes : list, optional
        Names or indices of unobserved (hidden) variables in *graph_true*,
        held as ordinary rows and columns and named in *var_names*. They are
        drawn with a dashed outline on the background fill, and every edge
        touching
        them (self-loops too, with *show_self_loops*) as a dashed line in
        *latent_color*, labelled with its lags; an unoriented adjacency claim
        stays without an arrowhead.
        These edges are not scored as TP / FP / FN. *graph_discovered* may
        have the same shape, or leave the latent rows out when they are the
        last rows of *graph_true* (it is then padded with empty rows). For
        example, a hidden factor H driving X and Y: *graph_true* of shape
        ``(3, 3, tau_max + 1)``, *graph_discovered* of shape
        ``(2, 2, tau_max + 1)``, ``var_names=["X", "Y", "H"]`` and
        ``latent_nodes=["H"]``.
    latent_color : color, optional
        Outline and edge colour for *latent_nodes*. Default: the theme's
        muted colour (``'grey'`` in the light theme).

    Returns
    -------
    fig, ax[, node_pos_dict][, legend_handles]
        *node_pos_dict* with *return_pos*, *legend_handles* (a list of
        matplotlib patches) with *return_legend_handles*.
    """
    if legend_entries not in ("all", "present"):
        raise ValueError(
            f"legend_entries must be 'all' or 'present', got {legend_entries!r}"
        )
    if not callable(link_labels) and link_labels not in _LABEL_MODES:
        raise ValueError(
            f"link_labels must be one of {_LABEL_MODES} or a callable, "
            f"got {link_labels!r}"
        )
    latent_color = theme_color(latent_color, "muted")
    fade_edge, fade_node, fade_label = fade_alphas(fade_alpha)
    tp_color = theme_color(tp_color, "tp")
    fp_color = theme_color(fp_color, "fp")
    fn_color = theme_color(fn_color, "fn")
    adjacency_color = theme_color(adjacency_color, "adjacency")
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
    elif len(var_names) < N:
        raise ValueError(
            f"var_names has {len(var_names)} entries but graph_true has {N} "
            f"variables"
        )

    latent = sorted(
        {resolve_node(n, var_names, "latent_nodes entry") for n in latent_nodes or ()}
    )
    disc, adjacency = _pad_latent(disc, adjacency, gt.shape, latent)

    # ------------------------------------------------------------------
    # Build a networkx graph for layout computation (union of all edges)
    # ------------------------------------------------------------------
    union = gt | disc | adjacency
    # Ignore self-loops at lag 0
    for i in range(N):
        union[i, i, 0] = False

    # Edges touching a latent node are drawn, but never scored.
    gt_true = gt  # the full truth, for the label callback's true_lags
    latent_edges = {}  # (i, j) -> lags, directed
    latent_adjacent = {}  # (i, j) -> lags, unoriented claims
    latent_loops = {}  # i -> lags of a latent node's self-link
    latent_adj_loops = {}  # i -> lags of a latent node's unoriented self-claim
    if latent:
        touch = np.zeros(gt.shape, dtype=bool)
        touch[latent, :, :] = touch[:, latent, :] = True
        for i, j, tau in zip(*np.nonzero((gt | disc) & touch)):
            if i == j:
                if tau > 0:
                    latent_loops.setdefault(int(i), []).append(int(tau))
            else:
                latent_edges.setdefault((int(i), int(j)), []).append(int(tau))
        drawn = gt | disc
        drawn[:, :, 0] |= drawn[:, :, 0].T  # lag-0 adjacency is canonical (upper)
        for i, j, tau in zip(*np.nonzero(adjacency & touch & ~drawn)):
            if i != j:
                latent_adjacent.setdefault((int(i), int(j)), []).append(int(tau))
            elif tau > 0:
                latent_adj_loops.setdefault(int(i), []).append(int(tau))
        gt, disc, adjacency = gt & ~touch, disc & ~touch, adjacency & ~touch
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
    def _planned_arcs():
        # The strokes drawn below, with the radii they get.
        planned = {}
        return [
            (i, j, _next_radius(planned, i, j, curved_radius))
            for i, j in _stroke_plan(
                edge_info,
                adj_correct,
                adj_spurious,
                latent=list(latent_edges) + list(latent_adjacent),
            )
        ]

    lname = node_layout.lower().strip() if isinstance(node_layout, str) else None
    if node_pos is not None:
        pos = {i: (node_pos["x"][i], node_pos["y"][i]) for i in range(N)}
    elif lname == "auto":
        from ._layout_search import auto_layout

        pos = auto_layout(G, seed=42, node_size=node_size, arcs=_planned_arcs())
    elif lname in _GRAPHVIZ_LAYOUTS:
        # Without Graphviz this falls back to 'auto'; score the same strokes.
        pos = compute_node_positions(
            G,
            layout=node_layout,
            seed=42,
            layout_kwargs={"auto": {"node_size": node_size, "arcs": _planned_arcs()}},
        )
    else:
        pos = compute_node_positions(G, layout=node_layout, seed=42)

    highlight = Highlight(
        highlight_nodes, highlight_edges, highlight_incident, var_names
    )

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
    fills = _node_fills(theme_color(node_color, "node_face"), var_names, N)
    node_patches = {}
    node_texts = {}
    for n in range(N):
        c = Ellipse(
            pos[n],
            width=node_size,
            height=node_size,
            clip_on=False,
            facecolor=fills[n],
            edgecolor=fills[n],
            zorder=2,
        )
        if n in latent:
            if not _explicit_fill(node_color, n, var_names):
                c.set_facecolor(theme_color(None, "background"))
            c.set_edgecolor(latent_color)
            c.set_linestyle("--")
            c.set_linewidth(1.5)
        ax.add_patch(c)
        node_patches[n] = c
        node_texts[n] = ax.text(
            pos[n][0],
            pos[n][1],
            var_names[n],
            fontsize=node_label_size,
            horizontalalignment="center",
            verticalalignment="center",
            zorder=5,
            color=node_label_color(c.get_facecolor()),
        )

    # ------------------------------------------------------------------
    # Draw edges
    # ------------------------------------------------------------------
    seen = {}  # (i,j) -> list of rad values already used

    label_records = []  # for avoid_label_overlap
    curve_extremes = []  # arc extreme points, for a legend below the axes

    def _draw_arrow(
        ax,
        i,
        j,
        color,
        linestyle,
        lw,
        labels,
        zorder=0,
        arrow=True,
        lags=(),
        stroked=False,
    ):
        """Draw a curved arrow from node i to node j, with *labels* along it.

        *lags* are the stroke's lags, for *highlight_edges*.
        """
        full = highlight.stroke(i, j, lags, either_way=not arrow)
        stroke_alpha = 1.0 if full else fade_edge
        label_alpha = 1.0 if full else fade_label
        if not full and fade_color is not None:
            color = fade_color
        n1 = node_patches[i]
        n2 = node_patches[j]
        coor1 = n1.center
        coor2 = n2.center

        rad = _next_radius(seen, i, j, curved_radius)

        arrowstyle = (
            "Simple, head_width=2, head_length=2, tail_width=1" if arrow else "-"
        )
        scale, line_width = lw, (
            lw if not arrow else (0.0 if linestyle == "solid" else lw * 0.3)
        )
        if stroked:  # a line with an open head, so dashes show
            arrowstyle = "-|>,head_length=0.5,head_width=0.25"
            scale, line_width = 10, lw
        e_p = FancyArrowPatch(
            coor1,
            coor2,
            arrowstyle=arrowstyle,
            connectionstyle=f"arc3,rad={rad}",
            mutation_scale=scale,
            # "Simple" arrows are filled (width from mutation_scale); a "-"
            # line has no fill and is drawn only by its stroke.
            lw=line_width,
            aa=True,
            alpha=stroke_alpha,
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
        # Edges are added with add_artist, so autoscaling ignores them. Keep
        # the arc's extreme points: with a legend below the axes (asked for,
        # or the "best" fallback) they join the limits, so a curve bulging
        # past the nodes stays clear of it. Only then: other plots keep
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
        curve_extremes.extend(extremes)
        if legend_below and extremes:
            ax.update_datalim(extremes)

        # Draw label at midpoint of the edge
        labels = [t for t in labels or [] if t]
        if labels and link_label_fontsize > 0:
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
            first_label = len(label_records)
            for k, text in enumerate(labels):
                rec = LabelRecord(_draw_label(ax, coor1, text, label_alpha))
                rec.marker, rec.slot = e_marker, (k, len(labels))
                label_records.append(rec)
            # Placed on the curve now and again once the axes are final.
            _place_edge_labels(label_records[first_label:])
            if not full and fade_color is not None:
                for rec in label_records[first_label:]:
                    rec.text.set_color(fade_color)

    def _draw_label(ax, xy, label_text, alpha=None):
        # Same look as plot_graph's lag labels (dark text on a light halo).
        # Free text from a callable is drawn at normal weight: a long bold
        # label reads much heavier than the short lag lists.
        return _draw_link_label(
            ax,
            xy,
            label_text,
            link_label_fontsize,
            alpha=alpha,
            weight="normal" if callable(link_labels) else None,
        )

    def _labels(i, j, status, tp=(), fp=(), fn=()):
        """Label texts for a stroke from i to j, per *link_labels*."""
        tp, fp, fn = sorted(tp), sorted(fp), sorted(fn)

        def join(lags):
            return ",".join(str(t) for t in lags)

        if status == "mixed":
            marks = [f"{t}\u2713" if t in tp else f"{t}\u2717" for t in sorted(tp + fp)]
            default = ",".join(marks)
            parts = [f"{join(lags)}{m}" for lags, m in ((tp, "\u2713"), (fp, "\u2717"))]
            parts = [p for p, lags in zip(parts, (tp, fp)) if lags]
        else:
            default = join(tp + fp + fn)
            parts = [default]
        if link_labels == "none":
            return []
        if callable(link_labels):
            out = link_labels(
                {
                    "i": i,
                    "j": j,
                    "source": var_names[i],
                    "target": var_names[j],
                    "status": status,
                    "tp_lags": tp,
                    "fp_lags": fp,
                    "fn_lags": fn,
                    "true_lags": [
                        int(t)
                        for t in np.flatnonzero(gt_true[i, j])
                        if not (i == j and t == 0)
                    ],
                    "label": default,
                }
            )
            # None or "" means no label; a lag 0 is still a label.
            if not isinstance(out, (list, tuple)):
                out = [out]
            return [str(o) for o in out if o is not None and o != ""]
        if link_labels == "errors":
            if status in ("tp", "adj", "latent"):
                return []
            if status == "mixed":
                return [",".join(f"{t}\u2717" for t in fp)] if fp else []
        if status == "mixed" and split_mixed_labels:
            return parts
        return [default]

    for (i, j), (lags_tp, lags_fp, lags_fn) in edge_info.items():
        has_tp = len(lags_tp) > 0
        has_fp = len(lags_fp) > 0
        has_fn = len(lags_fn) > 0

        # Case 1: Only TP lags — solid green edge
        if has_tp and not has_fp and not has_fn:
            labels = _labels(i, j, "tp", tp=lags_tp)
            _draw_arrow(
                ax, i, j, tp_color, "solid", arrow_linewidth, labels, lags=lags_tp
            )

        # Case 2: Only FP lags
        elif has_fp and not has_tp and not has_fn:
            labels = _labels(i, j, "fp", fp=lags_fp)
            _draw_arrow(
                ax, i, j, fp_color, fp_style, fp_linewidth, labels, lags=lags_fp
            )

        # Case 3: Only FN lags — dashed red edge
        elif has_fn and not has_tp and not has_fp:
            labels = _labels(i, j, "fn", fn=lags_fn)
            _draw_arrow(
                ax,
                i,
                j,
                fn_color,
                fn_style,
                fn_linewidth,
                labels,
                zorder=-1,
                lags=lags_fn,
            )

        # Case 4: Mixed — one stroke for discovered lags, one for missed lags
        else:
            if lags_tp or lags_fp:
                # When FP lags outnumber TP, use FP style/width for the combined edge
                fp_dominant = len(lags_fp) > len(lags_tp)
                edge_color = fp_color if fp_dominant else tp_color
                edge_style = fp_style if fp_dominant else "solid"
                edge_lw = fp_linewidth if fp_dominant else arrow_linewidth
                # Annotated label: lag✓ for TP, lag✗ for FP
                labels = _labels(i, j, "mixed", tp=lags_tp, fp=lags_fp)
                _draw_arrow(
                    ax,
                    i,
                    j,
                    edge_color,
                    edge_style,
                    edge_lw,
                    labels,
                    lags=lags_tp + lags_fp,
                )

            # Draw FN part as separate dashed arrow
            if lags_fn:
                labels = _labels(i, j, "fn", fn=lags_fn)
                _draw_arrow(
                    ax,
                    i,
                    j,
                    fn_color,
                    fn_style,
                    fn_linewidth,
                    labels,
                    zorder=-1,
                    lags=lags_fn,
                )

    # Undirected adjacency claims: correct ones in their own colour, spurious
    # ones as false positives. No arrowhead, because orientation is unknown.
    for (i, j), lags in adj_correct.items():
        _draw_arrow(
            ax,
            i,
            j,
            adjacency_color,
            "solid",
            arrow_linewidth,
            _labels(i, j, "adj", tp=lags),
            zorder=0,
            arrow=False,
            lags=lags,
        )
    for (i, j), lags in adj_spurious.items():
        _draw_arrow(
            ax,
            i,
            j,
            fp_color,
            fp_style,
            fp_linewidth,
            _labels(i, j, "adj_fp", fp=lags),
            zorder=0,
            arrow=False,
            lags=lags,
        )

    # Links of latent (unobserved) nodes: dashed, unscored.
    for (i, j), lags in latent_edges.items():
        _draw_arrow(
            ax,
            i,
            j,
            latent_color,
            "dashed",
            max(fn_linewidth, 1.0),
            _labels(i, j, "latent", tp=lags),
            zorder=-1,
            lags=lags,
            stroked=True,
        )
    for (i, j), lags in latent_adjacent.items():
        _draw_arrow(
            ax,
            i,
            j,
            latent_color,
            "dashed",
            max(fn_linewidth, 1.0),
            _labels(i, j, "latent", tp=lags),
            zorder=-1,
            arrow=False,
            lags=lags,
        )

    def _loop_label(i, status, tp=(), fp=(), fn=()):
        # A loop has room for one label; split parts share it.
        return " ".join(_labels(i, i, status, tp=tp, fp=fp, fn=fn)) or None

    def _draw_loop_label(ax, xy, text, alpha=None):
        txt = _draw_label(ax, xy, text, alpha)
        if alpha is not None and fade_color is not None:  # a faded loop
            txt.set_color(fade_color)
        label_records.append(LabelRecord(txt))

    def _loop_fade(i, lags):
        """``(alpha, colour)`` for node i's loops: (None, None) in full."""
        if highlight.stroke(i, i, lags):
            return None, None
        return fade_edge, fade_color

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
                "latent": (latent_color, "dashed", min(fn_linewidth, loop_lw)),
            },
            draw_label=_draw_loop_label if link_label_fontsize > 0 else None,
            label_for=_loop_label,
            fade=_loop_fade,
            latent_loops=latent_loops,
            latent_adj_loops=latent_adj_loops,
        )

    for n in range(N):
        if not highlight.node(n):
            if fade_color is not None:
                node_patches[n].set_color(fade_color)
                # the label colour was picked for the old fill (dark theme)
                label_color = node_label_color(node_patches[n].get_facecolor())
                if label_color is not None:
                    node_texts[n].set_color(label_color)
            node_patches[n].set_alpha(fade_node)
            node_texts[n].set_alpha(fade_label)

    if show_self_loops or legend_below:
        ax.autoscale_view()
    ax.set_aspect("equal")

    # ------------------------------------------------------------------
    # Legend
    # ------------------------------------------------------------------
    entries = {
        "tp": mpatches.Patch(
            facecolor=tp_color, edgecolor=tp_color, label="TP (correct)"
        ),
        "fp": mpatches.Patch(
            facecolor=fp_color, edgecolor=fp_color, label="FP (spurious)"
        ),
        "fn": mpatches.Patch(
            facecolor=fn_color,
            edgecolor=fn_color,
            linestyle="dashed",
            alpha=tweak("fn_legend_alpha", 0.4),
            label="FN (missed)",
        ),
    }
    if adj_correct or (show_self_loops and self_adj_correct):
        entries["adj"] = mpatches.Patch(
            facecolor=adjacency_color,
            edgecolor=adjacency_color,
            label="Adjacency (correct, unoriented)",
        )
    if (
        latent_edges
        or latent_adjacent
        or (show_self_loops and (latent_loops or latent_adj_loops))
    ):
        entries["latent"] = mpatches.Patch(
            facecolor="none",
            edgecolor=latent_color,
            linestyle="dashed",
            label="Latent (unobserved, not scored)",
        )
    if legend_entries == "present":
        present = _present_categories(
            edge_info, adj_spurious, self_adj_spurious if show_self_loops else {}
        )
        if show_self_loops:
            present |= _present_categories(_self_loop_info(gt, disc, covered), {}, {})
        entries = {
            k: h for k, h in entries.items() if k in present or k in ("adj", "latent")
        }
    legend_handles = list(entries.values())

    if show_legend and legend_handles:
        legend_kw = {
            "handles": legend_handles,
            "fontsize": legend_fontsize,
            "framealpha": legend_framealpha,
            "markerscale": legend_markerscale,
        }
        if not legend_below:
            legend = ax.legend(loc=legend_loc, **legend_kw)
            if legend_loc == "best":
                # "best" only sees the nodes: the edges and labels are added
                # as artists. Find a spot clear of them; failing that, on
                # its own figure, go below the axes. (With fig_ax a legend
                # below could leave the figure or cover another panel.)
                ax.apply_aspect()
                _place_edge_labels(label_records)
                clear = _move_legend_clear(
                    legend, _drawn_obstacles(ax, node_patches.values(), label_records)
                )
                legend_below = not clear and own_figure
                if legend_below:
                    legend.remove()
                    # As with legend_loc="below": the limits cover the
                    # curves, so none runs under the legend.
                    if curve_extremes:
                        ax.update_datalim(curve_extremes)
                    ax.autoscale_view()
        if legend_below:
            placement = {"loc": "upper center", "bbox_to_anchor": (0.5, 0.0), "ncol": 2}
            legend = ax.legend(**placement, **legend_kw)
            # Two columns only if they fit this panel's width; else stack them.
            # get_window_extent() without a renderer works on every backend;
            # apply_aspect() first so the width is the box actually drawn.
            ax.apply_aspect()
            if legend.get_window_extent().width > ax.get_window_extent().width:
                placement["ncol"] = 1
                ax.legend(**placement, **legend_kw)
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

    if avoid_label_overlap:
        # Last, once the limits and margins are final; the nodes and their
        # names are obstacles a label moves off its edge to avoid.
        avoid = list(node_patches.values()) + list(node_texts.values())
        if ax.get_legend() is not None and not legend_below:
            avoid.append(ax.get_legend())  # inside the axes
        _declutter_settled(ax, label_records, avoid)
    else:
        # The edges were sampled before the equal-aspect box was final;
        # put the labels back on the curves as drawn.
        ax.apply_aspect()
        _place_edge_labels(label_records)

    # ------------------------------------------------------------------
    # Return
    # ------------------------------------------------------------------
    node_pos_out = {
        "x": np.array([pos[i][0] for i in range(N)]),
        "y": np.array([pos[i][1] for i in range(N)]),
    }

    out = (fig, ax)
    if return_pos:
        out += (node_pos_out,)
    if return_legend_handles:
        out += (legend_handles,)
    return out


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
    bar_color=None,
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
        ``"TP"``, ``"FP"``, ``"FN"``, ``"TN"`` (per-lag), or the pair-level
        ``"Precision_pair"``, ``"TPR_pair"``, ``"FPR_pair"``, ``"F1_pair"`` and
        ``"SHD_pair"``.
    level : str, optional
        ``"lag"`` for per-lag metrics, ``"pair"`` for pair-level. Default ``"lag"``.
        ``"pair"`` maps ``"Precision"``, ``"Recall"``, ``"F1"``, ``"SHD"``,
        ``"TPR"`` and ``"FPR"`` to their pair-level values; ``"TP"``, ``"FP"``,
        ``"FN"`` and ``"TN"`` have no pair-level version and still show the
        per-lag counts. Any value other than ``"pair"`` is read as ``"lag"``
        (with a warning).
    exclude_self_loops : bool, optional
        If *True*, exclude autodependencies (self-loops at all lags) from
        per-lag evaluation. Makes per-lag metrics directly comparable with
        pair-level. Default *False*.
    fig_ax : tuple (fig, ax), optional
        Existing figure and axes.
    figsize : tuple, optional
        Figure size.
    bar_color : str, optional
        Bar fill color. Default: the theme's ``metrics_bar`` colour (``'steelblue'`` in the light theme).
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

    if level not in ("lag", "pair"):
        warnings.warn(
            f"level={level!r} is not 'lag' or 'pair'; showing per-lag metrics",
            UserWarning,
            stacklevel=2,
        )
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
    bars = ax.barh(
        y_pos,
        values,
        color=theme_color(bar_color, "metrics_bar"),
        edgecolor=theme_color(None, "background"),
        height=0.6,
    )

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
    cmap=None,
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
        *scale_numbers*). Default: the theme's metrics map (``'YlGn'`` in the
        light theme).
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
    cmap = theme_color(cmap, "metrics_cmap")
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
    if disc.shape[:2] != gt.shape[:2] or disc.shape[2] < gt.shape[2]:
        # These used to fail with an IndexError.
        raise ValueError(
            f"plot_lag_metrics: graph_discovered has shape {disc.shape} but "
            f"graph_true has shape {gt.shape}; pass graphs over the same "
            "variables and lags."
        )
    if disc.shape[2] > gt.shape[2]:
        warnings.warn(
            f"plot_lag_metrics: graph_discovered has lags up to "
            f"{disc.shape[2] - 1} but graph_true only up to {tau_max}; the "
            "discovered edges at the extra lags are not scored or shown.",
            UserWarning,
            stacklevel=external_stacklevel(),
        )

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
                if _contrast_mode():
                    color = contrast_text(im.cmap(im.norm(val)))
                else:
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

    style_colorbar(fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04))

    if title:
        ax.set_title(title, fontsize=13)

    return fig, ax


def _plot_lag_metric_glyphs(
    data,
    metrics,
    style,
    fig_ax=None,
    figsize=None,
    cmap=None,
    title=None,
    annotate_numbers=False,
    scale_numbers=True,
):
    """Draw a (metrics x lags) value grid as circles, squares or numbers.

    Cells are one data unit wide with equal aspect, like :func:`corrplot`, so
    its `_NumberSizeFitter` can size the numbers from the drawn cell.
    """
    n_rows, n_cols = data.shape
    cmap = plt.get_cmap(theme_color(cmap, "metrics_cmap"))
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
        ax.axhline(edge - 0.5, color=theme_color(None, "grid"), lw=0.5, zorder=0)
    for edge in range(n_cols + 1):
        ax.axvline(edge - 0.5, color=theme_color(None, "grid"), lw=0.5, zorder=0)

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
                    color, weight = theme_color(None, "foreground"), "normal"
                else:
                    rgba = cmap(norm(val))
                    color, weight = on_background(rgba), "bold"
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
                    else theme_color(None, "foreground")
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
                    artist._corrplot_sign_color = theme_color(None, "foreground")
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
        style_colorbar(fig.colorbar(mappable, ax=ax, fraction=0.046, pad=0.04))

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
    true_edge_color=None,
    non_edge_color=None,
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
        Histogram color for true edges / TP. Default: the theme's ``pvalue_true`` colour (``'green'`` in the light theme).
    non_edge_color : str, optional
        Histogram color for non-edges / FP. Default: the theme's ``pvalue_nonedge`` colour (``'grey'`` in the light theme).
    log_scale : bool, optional
        Use log10 scale for x-axis. Default *False*. P-values of exactly 0
        are drawn at 1e-300 (with a warning), which stretches the bins down
        to 1e-300.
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
    func = "plot_pvalue_distribution"
    _check_shape(func, "graph_true", gt.shape, "pvalue_matrix", pvals.shape)
    if graph_discovered is not None:
        _check_shape(func, "graph_discovered", disc.shape, "pvalue_matrix", pvals.shape)

    N = gt.shape[0]
    # The masks below combine pvals- and gt-shaped arrays element-wise, so any
    # other mismatch fails later with a broadcast or indexing error. A lag-0-only
    # truth (N, N, 1) broadcasts over every lag and works today, so it stays.
    if pvals.shape[:2] != gt.shape[:2] or gt.shape[2] not in (1, pvals.shape[2]):
        raise ValueError(
            f"pvalue_matrix has shape {pvals.shape}, but graph_true has "
            f"{gt.shape}; they need the same (N, N, tau_max + 1) shape"
        )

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
        n_zero = int((pvals_true == 0).sum() + (pvals_non == 0).sum())
        if n_zero:
            warnings.warn(
                f"{n_zero} p-value(s) are exactly 0; log_scale draws them at "
                f"1e-300, so the bins span down to 1e-300 and the other "
                f"p-values fall into a few bins.",
                UserWarning,
                stacklevel=external_stacklevel(),
            )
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
        color=theme_color(non_edge_color, "pvalue_nonedge"),
        label=label_neg,
        edgecolor=theme_color(None, "background"),
    )
    ax.hist(
        pvals_true,
        bins=bin_edges,
        alpha=0.7,
        color=theme_color(true_edge_color, "pvalue_true"),
        label=label_pos,
        edgecolor=theme_color(None, "background"),
    )

    if log_scale:
        ax.set_xscale("log")

    if alpha_line is not None:
        ax.axvline(
            alpha_line,
            color=theme_color(None, "pvalue_alpha"),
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
