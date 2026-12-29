"""
This file has been modified by Mohammad Fesanghary on July 28 2025.

Original Author: Jakob Runge <jakob@jakob-runge.com>
Original Package: tigramite
Original License: GNU General Public License v3.0

This module provides functions and classes for visualizing time series data,
lag functions, scatter plots, density plots, and networks. It is designed
to work with the Tigramite framework for causal inference in time series data.

Features:
- Time series plotting with options for masked samples and mean lines.
- Lag function visualization with customizable matrix setup.
- Scatter plot matrix for pairwise variable relationships.
- Density plot matrix for marginal and joint distributions.
- Network visualization with curved edges and node attributes.

Note:
This code is part of the Tigramite framework and adheres to the GNU General
Public License v3.0. Ensure proper attribution when using or modifying this code.
"""

# SPDX-License-Identifier: GPL-3.0-or-later

import re
import warnings
from copy import copy, deepcopy
from operator import sub
from typing import Any, Callable, Dict, List, Optional, Union

import matplotlib.patches as mpatches
import matplotlib.patheffects as PathEffects
import matplotlib.transforms as transforms

# import matplotlib
import networkx as nx
import numpy as np
from matplotlib import pyplot, ticker

from ._theme import (
    _contrast_mode,
    contrast_text,
    fade_alphas,
    node_label_color,
    style_colorbar,
    theme_cmap,
    theme_color,
    tweak,
)


def _myround(x, base=5, round_mode="updown"):
    """Rounds x to a float with precision base."""

    if round_mode == "updown":
        return base * round(float(x) / base)
    elif round_mode == "down":
        return base * np.floor(float(x) / base)
    elif round_mode == "up":
        return base * np.ceil(float(x) / base)

    return base * round(float(x) / base)


def _check_var_names(var_names, n):
    """Check that var_names has one name for each graph variable."""
    if var_names is None:
        return

    if len(var_names) != n:
        message = (
            f"var_names has {len(var_names)} entries "
            f"but the graph has {n} variables"
        )

        if len(var_names) < n:
            message += (
                ". The graph may include time-index (C) nodes; plot "
                f"graph[:{len(var_names)}, :{len(var_names)}] instead, or add their names"
            )

        raise ValueError(message)


LINK_LABEL_STYLES = ("halo", "outline")


def _label_colors(ax):
    """Text and halo colours for a link label: dark text on light axes."""
    bg = ax.get_facecolor()
    if _contrast_mode():
        return contrast_text(bg), bg
    luminance = 0.299 * bg[0] + 0.587 * bg[1] + 0.114 * bg[2]
    return ("black", "white") if luminance > 0.5 else ("white", "black")


def _draw_link_label(
    ax,
    xy,
    text,
    fontsize,
    style="halo",
    transform=None,
    alpha=None,
    zorder=None,
    weight=None,
):
    """Draw a link (lag) label and return the Text artist.

    ``"halo"``: bold text on a halo, above the edges (zorder 3), black on
    white on a light background; the style of ``compare_graphs``.
    ``"outline"``: the old ``plot_graph`` look, white text with a thin black
    outline, under the edges (zorder 1).
    *weight* overrides the style's font weight.
    """
    if style not in LINK_LABEL_STYLES:
        raise ValueError(
            f"link_label_style must be one of {LINK_LABEL_STYLES}, got {style!r}"
        )
    if style == "outline":
        color, stroke, width, default_weight = "w", "k", 2, "normal"
        zorder = 1 if zorder is None else zorder
    else:
        color, stroke = _label_colors(ax)
        width, default_weight = 3, "bold"
        zorder = 3 if zorder is None else zorder
    txt = ax.text(
        xy[0],
        xy[1],
        text,
        fontsize=fontsize,
        verticalalignment="center",
        horizontalalignment="center",
        color=color,
        fontweight=default_weight if weight is None else weight,
        zorder=zorder,
        transform=ax.transData if transform is None else transform,
        alpha=alpha,
    )
    txt.set_path_effects([PathEffects.withStroke(linewidth=width, foreground=stroke)])
    return txt


def _draw_plot_graph_loops(
    ax,
    G,
    pos,
    self_loops,
    curved_radius,
    lw,
    fontsize,
    mappable,
    default_color,
    transform=None,
    alpha=1.0,
    label_colors=None,
    latent_nodes=(),
    latent_color=None,
    link_label_style="halo",
):
    """Lagged self-links as loops, in the widest gap between each node's edges.

    *self_loops* maps a node to ``(value, label, mark)``; *value* is a number
    coloured with the link colour map (*mappable*), an explicit colour, or
    None for *default_color*; *mark* is the link mark at the shown lag.
    *alpha* is one opacity or a ``{node: alpha}`` dict (missing nodes: 1).
    *label_colors* maps a node to its loop label colour (default black).
    Loops of *latent_nodes* are dashed, in *latent_color*. Labels are drawn
    like the link labels (*link_label_style*, colours from the background),
    but above the loop.
    """
    from ._self_loops import _self_loop_angle, draw_loops

    latent_color = theme_color(latent_color, "muted")
    transform = ax.transData if transform is None else transform
    edges = _drawn_arcs(G, curved_radius)
    sizes = {n: (G.nodes[n]["patch"].width, G.nodes[n]["patch"].height) for n in G}
    if transform == ax.transData:
        # Reserve the loop envelope around every node so the framing depends
        # only on the layout, as for the edges.
        _reserve_loop_room(ax, G, pos)

    alphas = alpha if isinstance(alpha, dict) else {}
    for n, (value, label, mark) in self_loops.items():
        node_alpha = alphas.get(n, 1.0) if isinstance(alpha, dict) else alpha

        def draw_label(ax, xy, text, node_alpha=node_alpha, n=n):
            if fontsize <= 0:
                return
            # Same look as the link labels (style, axes background).
            txt = _draw_link_label(
                ax,
                xy,
                text,
                fontsize,
                style=link_label_style,
                transform=transform,
                alpha=node_alpha,
                zorder=3,
            )
            if n in (label_colors or {}):  # a faded loop
                txt.set_color(label_colors[n])

        if isinstance(value, str) or (value is not None and not np.isscalar(value)):
            color = value  # an explicit colour (target highlighting), str or RGB(A)
        elif mappable is not None and value is not None:
            color = mappable.to_rgba(value)
        else:
            color = default_color
        arrow, ends = _loop_ends(str(mark))
        width, height = sizes[n]
        draw_loops(
            ax,
            pos[n],
            height,
            _self_loop_angle(n, pos, edges),
            [
                (
                    (  # a faded loop keeps its fade colour
                        latent_color
                        if n in latent_nodes and n not in (label_colors or {})
                        else color
                    ),
                    "dashed" if n in latent_nodes else "solid",
                    lw,
                    label,
                    arrow,
                    0,
                    ends,
                )
            ],
            draw_label,
            node_width=width,
            transform=transform,
            alpha=node_alpha,
        )
    ax.autoscale_view()


def _add_under_stroke(ax, patch, on):
    """Draw a thin outline-coloured copy of *patch* under it (dark theme)."""
    outline = theme_color(None, "structure_outline")
    if not on or outline is None:
        return
    under = copy(patch)
    under.set_color(outline)
    under.set_linewidth(patch.get_linewidth() + 1.2)
    under.set_zorder(patch.get_zorder() - 0.01)
    under._causalts_under = True  # fade() hides it when recolouring a link
    ax.add_artist(under)


def _draw_network_with_curved_edges(
    fig,
    ax,
    G,
    pos,
    node_rings,
    node_labels,
    node_label_size=10,
    standard_size=100,
    node_aspect=None,
    standard_cmap="OrRd",
    standard_color_links=None,
    standard_color_nodes=None,
    cmap_links="YlOrRd",
    links_vmin=0.0,
    links_vmax=1.0,
    links_ticks=0.2,
    link_label_fontsize=8,
    curved_radius=0.2,
    label_fontsize=4,
    link_colorbar_label="link",
    tick_label_size=6,
    inner_edge_curved=False,
    show_colorbar=True,
    special_nodes=None,
    autodep_sig_lags=None,
    show_autodependency_lags=False,
    self_loops=None,
    self_loop_linewidth=1.2,
    self_loop_alpha=1.0,
    self_loop_label_colors=None,
    transform="data",
    node_classification=None,
    max_lag=0,
    link_label_style="halo",
    faded_nodes=(),
    fade_alpha=None,
    fade_color=None,
    latent_nodes=(),
    latent_color=None,
    node_widths=None,
    fit_labels=None,
):
    """Function to draw a network from networkx graph instance.
    Various attributes are used to specify the graph's properties.
    This function is just a beta-template for now that can be further
    customized.
    """

    if transform == "data":
        transform = ax.transData
    fade_edge, fade_node, fade_label = (
        fade_alpha if isinstance(fade_alpha, tuple) else fade_alphas(fade_alpha)
    )
    standard_color_links = theme_color(standard_color_links, "foreground")
    standard_color_nodes = theme_color(standard_color_nodes, "node_face")
    latent_color = theme_color(latent_color, "muted")

    from matplotlib.patches import Ellipse, FancyArrowPatch

    ax.spines["left"].set_color("none")
    ax.spines["right"].set_color("none")
    ax.spines["bottom"].set_color("none")
    ax.spines["top"].set_color("none")
    ax.set_xticks([])
    ax.set_yticks([])

    N = len(G)

    # This fixes a positioning bug in matplotlib.
    ax.scatter(0, 0, zorder=-10, alpha=0)

    def draw_edge(
        ax,
        u,
        v,
        d,
        seen,
        arrowstyle="Simple, head_width=2, head_length=2, tail_width=1",
        outer_edge=True,
    ):
        # avoiding attribute error raised by changes in networkx
        if hasattr(G, "node"):
            # works with networkx 1.10
            n1 = G.node[u]["patch"]
            n2 = G.node[v]["patch"]
        else:
            # works with networkx 2.4
            n1 = G.nodes[u]["patch"]
            n2 = G.nodes[v]["patch"]

        # print("+++++++++++++++++++++++==cmap_links ", cmap_links)
        if outer_edge:
            rad = -1.0 * curved_radius
            if cmap_links is not None:
                facecolor = data_to_rgb_links.to_rgba(d["outer_edge_color"])
            else:
                if d["outer_edge_color"] is not None:
                    facecolor = d["outer_edge_color"]
                else:
                    facecolor = standard_color_links

            width = d["outer_edge_width"]
            alpha = d["outer_edge_alpha"]
            if (u, v) in seen:
                rad = seen.get((u, v))
                rad = (rad + np.sign(rad) * 0.1) * -1.0
            arrowstyle = arrowstyle
            # link_edge = d['outer_edge_edge']
            linestyle = "solid"  # d.get("outer_edge_style")

            if d.get("outer_edge_attribute", None) == "spurious":
                facecolor = theme_color(None, "muted")

            if d.get("outer_edge_type") in ["<-o", "<--", "<-x", "<-+"]:
                n1, n2 = n2, n1

            if d.get("outer_edge_type") in [
                "o-o",
                "o--",
                "--o",
                "---",
                "x-x",
                "x--",
                "--x",
                "o-x",
                "x-o",
                # "+->",
                # "<-+",
            ]:
                arrowstyle = "-"
                # linewidth = width*factor
            elif d.get("outer_edge_type") == "<->":
                # arrowstyle = "<->, head_width=0.4, head_length=1"
                arrowstyle = "Simple, head_width=2, head_length=2, tail_width=1"
            elif d.get("outer_edge_type") in [
                "o->",
                "-->",
                "<-o",
                "<--",
                "<-x",
                "x->",
                "+->",
                "<-+",
            ]:
                # arrowstyle = "->, head_width=0.4, head_length=1"
                # arrowstyle = "->, head_width=0.4, head_length=1, width=10"
                arrowstyle = "Simple, head_width=2, head_length=2, tail_width=1"
            else:
                arrowstyle = "Simple, head_width=2, head_length=2, tail_width=1"
                # raise ValueError("edge type %s not valid." %d.get("outer_edge_type"))
        else:
            rad = -1.0 * inner_edge_curved * curved_radius
            if cmap_links is not None:
                facecolor = data_to_rgb_links.to_rgba(d["inner_edge_color"])
            else:
                if d["inner_edge_color"] is not None:
                    facecolor = d["inner_edge_color"]
                else:
                    # print("HERE")
                    facecolor = standard_color_links

            width = d["inner_edge_width"]
            alpha = d["inner_edge_alpha"]

            if d.get("inner_edge_attribute", None) == "spurious":
                facecolor = theme_color(None, "muted")
            # print(d.get("inner_edge_type"))
            if d.get("inner_edge_type") in ["<-o", "<--", "<-x", "<-+"]:
                n1, n2 = n2, n1

            if d.get("inner_edge_type") in [
                "o-o",
                "o--",
                "--o",
                "---",
                "x-x",
                "x--",
                "--x",
                "o-x",
                "x-o",
            ]:
                arrowstyle = "-"
            elif d.get("inner_edge_type") == "<->":
                # arrowstyle = "<->, head_width=0.4, head_length=1"
                arrowstyle = "Simple, head_width=2, head_length=2, tail_width=1"
            elif d.get("inner_edge_type") in [
                "o->",
                "-->",
                "<-o",
                "<--",
                "<-x",
                "x->",
                "+->",
                "<-+",
            ]:
                # arrowstyle = "->, head_width=0.4, head_length=1"
                arrowstyle = "Simple, head_width=2, head_length=2, tail_width=1"
            else:
                arrowstyle = "Simple, head_width=2, head_length=2, tail_width=1"

            #     raise ValueError("edge type %s not valid." %d.get("inner_edge_type"))

            linestyle = "solid"  # d.get("inner_edge_style")

        coor1 = n1.center
        coor2 = n2.center
        # colour from the link colormap (not grey spurious / latent links)
        mapped = cmap_links is not None and not (
            d.get("outer_edge_attribute" if outer_edge else "inner_edge_attribute")
            == "spurious"
        )

        marker_size = width**2
        # figuresize = fig.get_size_inches()

        bidirected = (outer_edge is True and d.get("outer_edge_type") == "<->") or (
            outer_edge is False and d.get("inner_edge_type") == "<->"
        )
        if bidirected and d.get("latent"):
            # A <-> link to an unobserved node: one dashed stroke, two heads.
            e_p = FancyArrowPatch(
                coor1,
                coor2,
                arrowstyle="<|-|>,head_length=0.5,head_width=0.25",
                connectionstyle=f"arc3,rad={rad}",
                mutation_scale=10,
                lw=max(0.5 * width, 1.0),
                aa=True,
                alpha=alpha,
                linestyle="dashed",
                color=latent_color,
                clip_on=False,
                patchA=n1,
                patchB=n2,
                shrinkA=0,
                shrinkB=0,
                capstyle="butt",
                transform=transform,
            )
            ax.add_artist(e_p)
        elif bidirected:
            e_p = FancyArrowPatch(
                coor1,
                coor2,
                arrowstyle=arrowstyle,
                connectionstyle=f"arc3,rad={rad}",
                mutation_scale=1 * width,
                lw=0.0,  # width / 2.,
                aa=True,
                alpha=alpha,
                linestyle=linestyle,
                color=facecolor,
                clip_on=False,
                patchA=n1,
                patchB=n2,
                shrinkA=7,
                shrinkB=0,
                zorder=-1,
                capstyle="butt",
                transform=transform,
            )
            _add_under_stroke(ax, e_p, mapped)
            ax.add_artist(e_p)

            e_p_back = FancyArrowPatch(
                coor2,
                coor1,
                arrowstyle=arrowstyle,
                connectionstyle=f"arc3,rad={-rad}",
                mutation_scale=1 * width,
                lw=0.0,  # width / 2.,
                aa=True,
                alpha=alpha,
                linestyle=linestyle,
                color=facecolor,
                clip_on=False,
                patchA=n2,
                patchB=n1,
                shrinkA=7,
                shrinkB=0,
                zorder=-1,
                capstyle="butt",
                transform=transform,
            )
            _add_under_stroke(ax, e_p_back, mapped)
            ax.add_artist(e_p_back)

        else:
            scale = width
            if arrowstyle == "-":
                lw = 1 * width
            else:
                lw = 0.0
            if d.get("latent"):
                # A link to an unobserved node: a dashed stroke (a filled
                # "Simple" arrow cannot show dashes) in the latent colour.
                facecolor = latent_color
                linestyle = "dashed"
                lw = max(0.5 * width, 1.0)
                if arrowstyle != "-":
                    arrowstyle = "-|>,head_length=0.5,head_width=0.25"
                    scale = 10

            e_p = FancyArrowPatch(
                coor1,
                coor2,
                arrowstyle=arrowstyle,
                connectionstyle=f"arc3,rad={rad}",
                mutation_scale=scale,
                lw=lw,  # width / 2.,
                aa=True,
                alpha=alpha,
                linestyle=linestyle,
                color=facecolor,
                clip_on=False,
                patchA=n1,
                patchB=n2,
                shrinkA=0,
                shrinkB=0,
                # zorder=-1,
                capstyle="butt",
                transform=transform,
            )
            _add_under_stroke(ax, e_p, mapped and not d.get("latent"))
            ax.add_artist(e_p)

        e_p_marker = FancyArrowPatch(
            coor1,
            coor2,
            arrowstyle="-",
            connectionstyle=f"arc3,rad={rad}",
            mutation_scale=1 * width,
            lw=0.0,  # width / 2.,
            aa=True,
            alpha=0.0,
            # invisible path helper: keep it solid, since a dashed zero-width
            # line raises "dash list must be positive" on matplotlib < 3.11
            linestyle="solid",
            color=facecolor,
            clip_on=False,
            patchA=n1,
            patchB=n2,
            shrinkA=0,
            shrinkB=0,
            zorder=-10,
            capstyle="butt",
            transform=transform,
        )
        ax.add_artist(e_p_marker)

        # marker_path = e_p_marker.get_path()
        vertices = e_p_marker.get_path().vertices.copy()
        # vertices = e_p_marker.get_verts()
        # vertices = e_p_marker.get_path().to_polygons(transform=None)[0]
        # print(vertices.shape)
        # m, n = vertices.shape

        # print(vertices)
        start = vertices[0]
        end = vertices[-1]

        # This must be added to avoid rescaling of the plot, when no 'o'
        # or 'x' is added to the graph.
        ax.scatter(
            *start,
            zorder=-10,
            alpha=0,
            transform=transform,
        )

        if outer_edge:
            if d.get("outer_edge_type") in ["o->", "o--"]:
                circle_marker_start = ax.scatter(
                    *start,
                    marker="o",
                    s=marker_size,
                    facecolor=theme_color(None, "background"),
                    linewidths=tweak("endpoint_ring_width"),
                    edgecolor=facecolor,
                    zorder=1,
                    transform=transform,
                )
                ax.add_collection(circle_marker_start)
            elif d.get("outer_edge_type") == "<-o":
                circle_marker_end = ax.scatter(
                    *start,
                    marker="o",
                    s=marker_size,
                    facecolor=theme_color(None, "background"),
                    linewidths=tweak("endpoint_ring_width"),
                    edgecolor=facecolor,
                    zorder=1,
                    transform=transform,
                )
                ax.add_collection(circle_marker_end)
            elif d.get("outer_edge_type") == "--o":
                circle_marker_end = ax.scatter(
                    *end,
                    marker="o",
                    s=marker_size,
                    facecolor=theme_color(None, "background"),
                    linewidths=tweak("endpoint_ring_width"),
                    edgecolor=facecolor,
                    zorder=1,
                    transform=transform,
                )
                ax.add_collection(circle_marker_end)
            elif d.get("outer_edge_type") in ["x--", "x->"]:
                circle_marker_start = ax.scatter(
                    *start,
                    marker="X",
                    s=marker_size,
                    facecolor=theme_color(None, "background"),
                    linewidths=tweak("endpoint_ring_width"),
                    edgecolor=facecolor,
                    zorder=1,
                    transform=transform,
                )
                ax.add_collection(circle_marker_start)
            elif d.get("outer_edge_type") in ["+--", "+->"]:
                circle_marker_start = ax.scatter(
                    *start,
                    marker="P",
                    s=marker_size,
                    facecolor=theme_color(None, "background"),
                    linewidths=tweak("endpoint_ring_width"),
                    edgecolor=facecolor,
                    zorder=1,
                    transform=transform,
                )
                ax.add_collection(circle_marker_start)
            elif d.get("outer_edge_type") == "<-x":
                circle_marker_end = ax.scatter(
                    *start,
                    marker="X",
                    s=marker_size,
                    facecolor=theme_color(None, "background"),
                    linewidths=tweak("endpoint_ring_width"),
                    edgecolor=facecolor,
                    zorder=1,
                    transform=transform,
                )
                ax.add_collection(circle_marker_end)
            elif d.get("outer_edge_type") == "<-+":
                circle_marker_end = ax.scatter(
                    *start,
                    marker="P",
                    s=marker_size,
                    facecolor=theme_color(None, "background"),
                    linewidths=tweak("endpoint_ring_width"),
                    edgecolor=facecolor,
                    zorder=1,
                    transform=transform,
                )
                ax.add_collection(circle_marker_end)
            elif d.get("outer_edge_type") == "--x":
                circle_marker_end = ax.scatter(
                    *end,
                    marker="X",
                    s=marker_size,
                    facecolor=theme_color(None, "background"),
                    linewidths=tweak("endpoint_ring_width"),
                    edgecolor=facecolor,
                    zorder=1,
                    transform=transform,
                )
                ax.add_collection(circle_marker_end)
            elif d.get("outer_edge_type") == "o-o":
                circle_marker_start = ax.scatter(
                    *start,
                    marker="o",
                    s=marker_size,
                    facecolor=theme_color(None, "background"),
                    linewidths=tweak("endpoint_ring_width"),
                    edgecolor=facecolor,
                    zorder=1,
                    transform=transform,
                )
                ax.add_collection(circle_marker_start)
                circle_marker_end = ax.scatter(
                    *end,
                    marker="o",
                    s=marker_size,
                    facecolor=theme_color(None, "background"),
                    linewidths=tweak("endpoint_ring_width"),
                    edgecolor=facecolor,
                    zorder=1,
                    transform=transform,
                )
                ax.add_collection(circle_marker_end)
            elif d.get("outer_edge_type") == "x-x":
                circle_marker_start = ax.scatter(
                    *start,
                    marker="X",
                    s=marker_size,
                    facecolor=theme_color(None, "background"),
                    linewidths=tweak("endpoint_ring_width"),
                    edgecolor=facecolor,
                    zorder=1,
                    transform=transform,
                )
                ax.add_collection(circle_marker_start)
                circle_marker_end = ax.scatter(
                    *end,
                    marker="X",
                    s=marker_size,
                    facecolor=theme_color(None, "background"),
                    linewidths=tweak("endpoint_ring_width"),
                    edgecolor=facecolor,
                    zorder=1,
                    transform=transform,
                )
                ax.add_collection(circle_marker_end)
            elif d.get("outer_edge_type") == "o-x":
                circle_marker_start = ax.scatter(
                    *start,
                    marker="o",
                    s=marker_size,
                    facecolor=theme_color(None, "background"),
                    linewidths=tweak("endpoint_ring_width"),
                    edgecolor=facecolor,
                    zorder=1,
                    transform=transform,
                )
                ax.add_collection(circle_marker_start)
                circle_marker_end = ax.scatter(
                    *end,
                    marker="X",
                    s=marker_size,
                    facecolor=theme_color(None, "background"),
                    linewidths=tweak("endpoint_ring_width"),
                    edgecolor=facecolor,
                    zorder=1,
                    transform=transform,
                )
                ax.add_collection(circle_marker_end)
            elif d.get("outer_edge_type") == "x-o":
                circle_marker_start = ax.scatter(
                    *start,
                    marker="X",
                    s=marker_size,
                    facecolor=theme_color(None, "background"),
                    linewidths=tweak("endpoint_ring_width"),
                    edgecolor=facecolor,
                    zorder=1,
                    transform=transform,
                )
                ax.add_collection(circle_marker_start)
                circle_marker_end = ax.scatter(
                    *end,
                    marker="o",
                    s=marker_size,
                    facecolor=theme_color(None, "background"),
                    linewidths=tweak("endpoint_ring_width"),
                    edgecolor=facecolor,
                    zorder=1,
                    transform=transform,
                )
                ax.add_collection(circle_marker_end)

        else:
            if d.get("inner_edge_type") in ["o->", "o--"]:
                circle_marker_start = ax.scatter(
                    *start,
                    marker="o",
                    s=marker_size,
                    facecolor=theme_color(None, "background"),
                    linewidths=tweak("endpoint_ring_width"),
                    edgecolor=facecolor,
                    zorder=1,
                    transform=transform,
                )
                ax.add_collection(circle_marker_start)
            elif d.get("inner_edge_type") == "<-o":
                circle_marker_end = ax.scatter(
                    *start,
                    marker="o",
                    s=marker_size,
                    facecolor=theme_color(None, "background"),
                    linewidths=tweak("endpoint_ring_width"),
                    edgecolor=facecolor,
                    zorder=1,
                    transform=transform,
                )
                ax.add_collection(circle_marker_end)
            elif d.get("inner_edge_type") == "--o":
                circle_marker_end = ax.scatter(
                    *end,
                    marker="o",
                    s=marker_size,
                    facecolor=theme_color(None, "background"),
                    linewidths=tweak("endpoint_ring_width"),
                    edgecolor=facecolor,
                    zorder=1,
                    transform=transform,
                )
                ax.add_collection(circle_marker_end)
            elif d.get("inner_edge_type") in ["x--", "x->"]:
                circle_marker_start = ax.scatter(
                    *start,
                    marker="X",
                    s=marker_size,
                    facecolor=theme_color(None, "background"),
                    linewidths=tweak("endpoint_ring_width"),
                    edgecolor=facecolor,
                    zorder=1,
                    transform=transform,
                )
                ax.add_collection(circle_marker_start)
            elif d.get("inner_edge_type") in ["+--", "+->"]:
                circle_marker_start = ax.scatter(
                    *start,
                    marker="P",
                    s=marker_size,
                    facecolor=theme_color(None, "background"),
                    linewidths=tweak("endpoint_ring_width"),
                    edgecolor=facecolor,
                    zorder=1,
                    transform=transform,
                )
                ax.add_collection(circle_marker_start)
            elif d.get("inner_edge_type") == "<-x":
                circle_marker_end = ax.scatter(
                    *start,
                    marker="X",
                    s=marker_size,
                    facecolor=theme_color(None, "background"),
                    linewidths=tweak("endpoint_ring_width"),
                    edgecolor=facecolor,
                    zorder=1,
                    transform=transform,
                )
                ax.add_collection(circle_marker_end)
            elif d.get("inner_edge_type") == "<-+":
                circle_marker_end = ax.scatter(
                    *start,
                    marker="P",
                    s=marker_size,
                    facecolor=theme_color(None, "background"),
                    linewidths=tweak("endpoint_ring_width"),
                    edgecolor=facecolor,
                    zorder=1,
                    transform=transform,
                )
                ax.add_collection(circle_marker_end)
            elif d.get("inner_edge_type") == "--x":
                circle_marker_end = ax.scatter(
                    *end,
                    marker="X",
                    s=marker_size,
                    facecolor=theme_color(None, "background"),
                    linewidths=tweak("endpoint_ring_width"),
                    edgecolor=facecolor,
                    zorder=1,
                    transform=transform,
                )
                ax.add_collection(circle_marker_end)
            elif d.get("inner_edge_type") == "o-o":
                circle_marker_start = ax.scatter(
                    *start,
                    marker="o",
                    s=marker_size,
                    facecolor=theme_color(None, "background"),
                    linewidths=tweak("endpoint_ring_width"),
                    edgecolor=facecolor,
                    zorder=1,
                    transform=transform,
                )
                ax.add_collection(circle_marker_start)
                circle_marker_end = ax.scatter(
                    *end,
                    marker="o",
                    s=marker_size,
                    facecolor=theme_color(None, "background"),
                    linewidths=tweak("endpoint_ring_width"),
                    edgecolor=facecolor,
                    zorder=1,
                    transform=transform,
                )
                ax.add_collection(circle_marker_end)
            elif d.get("inner_edge_type") == "x-x":
                circle_marker_start = ax.scatter(
                    *start,
                    marker="X",
                    s=marker_size,
                    facecolor=theme_color(None, "background"),
                    linewidths=tweak("endpoint_ring_width"),
                    edgecolor=facecolor,
                    zorder=1,
                    transform=transform,
                )
                ax.add_collection(circle_marker_start)
                circle_marker_end = ax.scatter(
                    *end,
                    marker="X",
                    s=marker_size,
                    facecolor=theme_color(None, "background"),
                    linewidths=tweak("endpoint_ring_width"),
                    edgecolor=facecolor,
                    zorder=1,
                    transform=transform,
                )
                ax.add_collection(circle_marker_end)
            elif d.get("inner_edge_type") == "o-x":
                circle_marker_start = ax.scatter(
                    *start,
                    marker="o",
                    s=marker_size,
                    facecolor=theme_color(None, "background"),
                    linewidths=tweak("endpoint_ring_width"),
                    edgecolor=facecolor,
                    zorder=1,
                    transform=transform,
                )
                ax.add_collection(circle_marker_start)
                circle_marker_end = ax.scatter(
                    *end,
                    marker="X",
                    s=marker_size,
                    facecolor=theme_color(None, "background"),
                    linewidths=tweak("endpoint_ring_width"),
                    edgecolor=facecolor,
                    zorder=1,
                    transform=transform,
                )
                ax.add_collection(circle_marker_end)
            elif d.get("inner_edge_type") == "x-o":
                circle_marker_start = ax.scatter(
                    *start,
                    marker="X",
                    s=marker_size,
                    facecolor=theme_color(None, "background"),
                    linewidths=tweak("endpoint_ring_width"),
                    edgecolor=facecolor,
                    zorder=1,
                    transform=transform,
                )
                ax.add_collection(circle_marker_start)
                circle_marker_end = ax.scatter(
                    *end,
                    marker="o",
                    s=marker_size,
                    facecolor=theme_color(None, "background"),
                    linewidths=tweak("endpoint_ring_width"),
                    edgecolor=facecolor,
                    zorder=1,
                    transform=transform,
                )
                ax.add_collection(circle_marker_end)

        if d["label"] is not None and outer_edge:

            def closest_node(node, nodes):
                nodes = np.asarray(nodes)
                node = node.reshape(1, 2)
                dist_2 = np.sum((nodes - node) ** 2, axis=1)
                return np.argmin(dist_2)

            # Attach labels of lags
            # trans = None  # patch.get_transform()
            # path = e_p.get_path()
            vertices = e_p_marker.get_path().vertices.copy()
            verts = e_p.get_path().to_polygons(transform=None)[0]
            # print(verts)
            # print(verts.shape)
            # print(vertices.shape)
            # for num, vert in enumerate(verts):
            #     ax.text(vert[0], vert[1], str(num),
            #         transform=transform,)
            # ax.scatter(verts[:,0], verts[:,1])
            # mid_point = np.array([(start[0] + end[0])/2., (start[1] + end[1])/2.])
            # print(start, end, mid_point)
            # ax.scatter(mid_point[0], mid_point[1], marker='x',
            #     s=100, zorder=10, transform=transform,)
            closest_node = closest_node(vertices[int(len(vertices) / 2.0), :], verts)
            # print(closest_node, verts[closest_node])
            # ax.scatter(verts[closest_node][0], verts[closest_node][1], marker='x')

            if len(vertices) > 2:
                # label_vert = vertices[int(len(vertices)/2.),:] #verts[1, :]
                label_vert = verts[closest_node]  # verts[1, :]
                _draw_link_label(
                    ax,
                    label_vert,
                    str(d["label"]),
                    link_label_fontsize,
                    style=link_label_style,
                    transform=transform,
                )

        return rad

    # Collect all edge weights to get color scale
    all_links_weights = []
    placeholder_weights = []  # the invisible no-links stroke
    for u, v, d in G.edges(data=True):
        if u != v:
            target = placeholder_weights if d.get("no_links") else all_links_weights
            if d["outer_edge"] and d["outer_edge_color"] is not None:
                target.append(d["outer_edge_color"])
            if d["inner_edge"] and d["inner_edge_color"] is not None:
                target.append(d["inner_edge_color"])
    # self-loops share the link colour scale
    all_links_weights += [
        value
        for value, *_ in (self_loops or {}).values()
        # explicit colours (target, fade) are not strengths
        if value is not None and np.isscalar(value) and not isinstance(value, str)
    ]
    # The placeholder only sets the scale when nothing visible has a value, so
    # draw_edge still has a mappable for it.
    if not all_links_weights:
        all_links_weights = placeholder_weights

    data_to_rgb_links = None
    if cmap_links is not None and len(all_links_weights) > 0:
        if links_vmin is None:
            links_vmin = np.array(all_links_weights).min()
        if links_vmax is None:
            links_vmax = np.array(all_links_weights).max()
        data_to_rgb_links = pyplot.cm.ScalarMappable(
            norm=None, cmap=pyplot.get_cmap(cmap_links)
        )
        data_to_rgb_links.set_array(np.array(all_links_weights))
        data_to_rgb_links.set_clim(vmin=links_vmin, vmax=links_vmax)
        # Create colorbars for links

        # setup colorbar axes.
        if show_colorbar:
            # bbox_ax = ax.get_position()
            cax_e = ax.inset_axes(
                [
                    0.55,
                    -0.07,
                    0.4,
                    0.07,
                    # bbox_ax.xmax - width*0.45,
                    # bbox_ax.ymin-0.075*height+network_lower_bound-0.15,
                    # width*0.4,
                    # 0.075*height,   #0.025 + (len(all_links_edge_weights) == 0) * 0.035,
                ],
                frameon=False,
            )
            # divider = make_axes_locatable(ax)

            # cax_e = divider.append_axes('bottom', size='5%', pad=0.05, frameon=False,)

            cb_e = pyplot.colorbar(
                data_to_rgb_links, cax=cax_e, orientation="horizontal"
            )
            # try:
            ticks_here = np.arange(
                _myround(links_vmin, links_ticks, "down"),
                _myround(links_vmax, links_ticks, "up") + links_ticks,
                links_ticks,
            )
            cb_e.set_ticks(
                ticks_here[(links_vmin <= ticks_here) & (ticks_here <= links_vmax)]
            )
            # except:
            #     print('no ticks given')

            cb_e.outline.clear()
            style_colorbar(cb_e, outline=False)
            cax_e.set_xlabel(
                link_colorbar_label, labelpad=1, fontsize=label_fontsize, zorder=10
            )
            cax_e.tick_params(axis="both", which="major", labelsize=tick_label_size)

    ##
    # Draw nodes
    ##
    node_sizes = np.zeros((len(node_rings), N))
    for ring in list(node_rings):  # iterate through to get all node sizes
        if node_rings[ring]["sizes"] is not None:
            node_sizes[ring] = node_rings[ring]["sizes"]

        else:
            node_sizes[ring] = standard_size
    # max_sizes = node_sizes.max(axis=1)
    total_max_size = node_sizes.sum(axis=0).max()
    node_sizes /= total_max_size
    node_sizes *= standard_size

    def get_aspect(ax):
        # Total figure size
        figW, figH = ax.get_figure().get_size_inches()
        # print(figW, figH)
        # Axis size on figure
        _, _, w, h = ax.get_position().bounds
        # Ratio of display units
        # print(w, h)
        disp_ratio = (figH * h) / (figW * w)
        # Ratio of data units
        # Negative over negative because of the order of subtraction
        data_ratio = sub(*ax.get_ylim()) / sub(*ax.get_xlim())
        # print(data_ratio, disp_ratio)
        return disp_ratio / data_ratio

    if node_aspect is None:
        node_aspect = 1.0

    # start drawing the outer ring first...
    for ring in list(node_rings)[::-1]:
        #        print ring
        # dictionary of rings: {0:{'sizes':(N,)-array, 'color_array':(N,)-array
        # or None, 'cmap':string, 'vmin':float or None, 'vmax':float or None}}
        if node_rings[ring]["color_array"] is not None:
            color_data = node_rings[ring]["color_array"]
            if node_rings[ring]["vmin"] is not None:
                vmin = node_rings[ring]["vmin"]
            else:
                vmin = node_rings[ring]["color_array"].min()
            if node_rings[ring]["vmax"] is not None:
                vmax = node_rings[ring]["vmax"]
            else:
                vmax = node_rings[ring]["color_array"].max()
            if node_rings[ring]["cmap"] is not None:
                cmap = node_rings[ring]["cmap"]
            else:
                cmap = standard_cmap
            data_to_rgb = pyplot.cm.ScalarMappable(
                norm=None, cmap=pyplot.get_cmap(cmap)
            )
            data_to_rgb.set_array(color_data)
            data_to_rgb.set_clim(vmin=vmin, vmax=vmax)
            colors = [data_to_rgb.to_rgba(color_data[n]) for n in G]

            if node_rings[ring]["colorbar"]:
                # Create colorbars for nodes
                # cax_n = pyplot.axes([.8 + ring*0.11,
                # ax.get_subplotspec().get_position(ax.figure).bounds[1]+0.05, 0.025, 0.35], frameon=False) #
                # setup colorbar axes.
                # setup colorbar axes.
                # bbox_ax = ax.get_position()
                # print(bbox_ax.xmin, bbox_ax.xmax, bbox_ax.ymin, bbox_ax.ymax)
                cax_n = ax.inset_axes(
                    [
                        0.05,
                        -0.07,
                        0.4,
                        0.07,
                        # bbox_ax.xmin + width*0.05,
                        # bbox_ax.ymin-0.075*height+network_lower_bound-0.15,
                        # width*0.4,
                        # 0.075*height,   #0.025 + (len(all_links_edge_weights) == 0) * 0.035,
                    ],
                    frameon=False,
                )
                cb_n = pyplot.colorbar(data_to_rgb, cax=cax_n, orientation="horizontal")
                # try:
                ticks_here = np.arange(
                    _myround(vmin, node_rings[ring]["ticks"], "down"),
                    _myround(vmax, node_rings[ring]["ticks"], "up")
                    + node_rings[ring]["ticks"],
                    node_rings[ring]["ticks"],
                )
                cb_n.set_ticks(ticks_here[(vmin <= ticks_here) & (ticks_here <= vmax)])
                # except:
                #     print ('no ticks given')
                cb_n.outline.clear()
                style_colorbar(cb_n, outline=False)
                # cb_n.set_ticks()
                cax_n.set_xlabel(
                    node_rings[ring]["label"], labelpad=1, fontsize=label_fontsize
                )
                cax_n.tick_params(axis="both", which="major", labelsize=tick_label_size)
        else:
            colors = None
            vmin = None
            vmax = None

        for n in G:
            # if type(node_alpha) == dict:
            #     alpha = node_alpha[n]
            # else:
            #     alpha = 1.0

            if special_nodes is not None:
                if n in special_nodes:
                    color_here = special_nodes[n]
                else:
                    color_here = standard_color_nodes
            else:
                if colors is None:
                    color_here = standard_color_nodes
                else:
                    color_here = colors[n]

            width = node_sizes[: ring + 1].sum(axis=0)[n] * node_aspect
            if node_widths is not None:  # a wide label widens its node
                width = max(width, node_widths[n])
            c = Ellipse(
                pos[n],
                width=width,
                height=node_sizes[: ring + 1].sum(axis=0)[n],
                clip_on=False,
                facecolor=color_here,
                edgecolor=color_here,
                zorder=-ring - 1 + 2,
                transform=transform,
            )
            outline = theme_color(None, "structure_outline")
            if (
                outline is not None
                and colors is not None
                and special_nodes is None  # with special_nodes none is colormapped
            ):
                c.set_edgecolor(outline)  # colormapped node: keep its rim
                c.set_linewidth(0.9)

            # else:
            #     if special_nodes is not None and n in special_nodes:
            #         color_here = special_nodes[n]
            #     else:
            #         color_here = colors[n]
            #     c = Ellipse(
            #         pos[n],
            #         width=node_sizes[: ring + 1].sum(axis=0)[n] * node_aspect,
            #         height=node_sizes[: ring + 1].sum(axis=0)[n],
            #         clip_on=False,
            #         facecolor=colors[n],
            #         edgecolor=colors[n],
            #         zorder=-ring - 1,
            #     )

            if n in latent_nodes:
                if special_nodes is None or n not in special_nodes:
                    c.set_facecolor(theme_color(None, "background"))
                c.set_edgecolor(latent_color)
                c.set_linestyle("--")
                c.set_linewidth(1.5)
            if n in faded_nodes:
                if fade_color is not None:
                    c.set_facecolor(fade_color)
                    c.set_edgecolor(fade_color)
                c.set_alpha(fade_node)
            ax.add_patch(c)

            if node_classification is not None and node_classification[n] in [
                "space_context_last",
                "space_dummy_last",
                "time_dummy_last",
            ]:
                node_height = node_sizes[: ring + 1].sum(axis=0)[n]
                node_width_difference_to_height = node_height * (1 - node_aspect)

                c_wide = mpatches.FancyBboxPatch(
                    (
                        pos[n - max_lag + 1][0] + node_width_difference_to_height / 2,
                        pos[n - max_lag + 1][1],
                    ),
                    (
                        pos[n][0]
                        - pos[n - max_lag + 1][0]
                        - node_width_difference_to_height
                    ),
                    0.0,
                    boxstyle=mpatches.BoxStyle.Round(pad=0.5 * node_height),
                    facecolor=color_here,
                    edgecolor=color_here,
                )

                ax.add_patch(c_wide)

            # avoiding attribute error raised by changes in networkx
            if hasattr(G, "node"):
                # works with networkx 1.10
                G.node[n]["patch"] = c
            else:
                # works with networkx 2.4
                G.nodes[n]["patch"] = c

            if ring == 0:
                ax.text(
                    pos[n][0],
                    pos[n][1],
                    node_labels[n],
                    fontsize=node_label_size,
                    horizontalalignment="center",
                    verticalalignment="center",
                    alpha=fade_label if n in faded_nodes else 1.0,
                    zorder=5.0,
                    transform=transform,
                    color=node_label_color(c.get_facecolor()),
                )
                if show_autodependency_lags:
                    ax.text(
                        pos[n][0],
                        pos[n][1],
                        autodep_sig_lags[n],
                        fontsize=link_label_fontsize,
                        horizontalalignment="center",
                        verticalalignment="center",
                        color=node_label_color(c.get_facecolor())
                        or theme_color(None, "foreground"),
                        alpha=fade_label if n in faded_nodes else 1.0,
                        zorder=5.0,
                        transform=transform,
                    )

    def fade(artists):
        """Fade the visible *artists* (hidden helpers have alpha 0)."""
        for a in artists:
            a_alpha = a.get_alpha()
            if a_alpha is not None and a_alpha <= 1e-6:
                continue
            if fade_color is not None and getattr(a, "_causalts_under", False):
                a.set_visible(False)  # a recoloured under-stroke would widen it
                continue
            factor = fade_label if hasattr(a, "get_text") else fade_edge
            a.set_alpha(factor * (1.0 if a_alpha is None else a_alpha))
            if fade_color is None or isinstance(a, mpatches.Ellipse):
                continue
            if isinstance(a, mpatches.FancyArrowPatch):
                a.set_color(fade_color)
            elif hasattr(a, "get_text"):
                a.set_color(fade_color)
            elif hasattr(a, "set_edgecolor"):
                a.set_edgecolor(fade_color)

    # Draw edges
    seen = {}
    for u, v, d in G.edges(data=True):
        if d.get("no_links"):
            d["inner_edge_alpha"] = 1e-8
            d["outer_edge_alpha"] = 1e-8
        if u != v:
            for kind in ("outer", "inner"):
                if not d[f"{kind}_edge"]:
                    continue
                faded = d.get(f"{kind}_faded")
                before = {id(a) for a in ax.get_children()} if faded else None
                seen[(u, v)] = draw_edge(ax, u, v, d, seen, outer_edge=kind == "outer")
                if faded:
                    # scatter() and add_collection() attach a marker twice
                    new = {id(a): a for a in ax.get_children() if id(a) not in before}
                    fade(new.values())

    if fit_labels is not None and transform == ax.transData:
        # Widen the nodes before the loops, so loops start on the final
        # node boundary.
        ax.set_aspect("equal")
        _fit_node_labels(
            ax, G, *fit_labels, loops_pos=pos if self_loops is not None else None
        )

    if self_loops is not None:
        _draw_plot_graph_loops(
            ax,
            G,
            pos,
            self_loops,
            curved_radius,
            self_loop_linewidth,
            link_label_fontsize,
            data_to_rgb_links,
            standard_color_links,
            transform,
            self_loop_alpha,
            self_loop_label_colors,
            latent_nodes,
            latent_color,
            link_label_style,
        )

    ax.set_aspect("equal")


# ---------- normalization helper ----------


def normalize_positions_to_unit_square(
    pos_dict: Dict[Any, Any],
    target_half_size: float = 1.0,
    keep_aspect: bool = True,
    margin: float = 0.0,
    flip_y: bool = False,
) -> Dict[Any, Any]:
    nodes = list(pos_dict.keys())
    pts = np.array([pos_dict[n] for n in nodes], dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError("pos_dict must map nodes to 2D coordinates (x, y).")

    xy_min = pts.min(axis=0)
    xy_max = pts.max(axis=0)
    center = 0.5 * (xy_min + xy_max)
    pts_centered = pts - center

    span = np.maximum(xy_max - xy_min, 1e-12)
    usable = 2.0 * target_half_size * (1.0 - margin)

    if keep_aspect:
        s = usable / max(span)
        pts_scaled = pts_centered * s
    else:
        sx, sy = usable / span[0], usable / span[1]
        pts_scaled = pts_centered * np.array([sx, sy])

    if flip_y:
        pts_scaled[:, 1] *= -1.0

    pts_scaled = np.clip(pts_scaled, -target_half_size, target_half_size)
    return {n: (float(p[0]), float(p[1])) for n, p in zip(nodes, pts_scaled)}


# ---------- KK enhancements ----------


def kk_positions_packed(
    G: nx.Graph, weight="weight", scale: float = 1.0, seed=None, pad: float = 2.5
):
    """
    Lay out each connected component with KK, then pack components on a grid to avoid overlap.
    pad: spacing multiplier between component boxes.
    """
    G_und = G.to_undirected()
    comps = [G.subgraph(c).copy() for c in nx.connected_components(G_und)]
    rng = np.random.default_rng(seed)  # noqa: F841

    comp_pos, comp_boxes = [], []
    for H in comps:
        pos = nx.kamada_kawai_layout(H, weight=weight, scale=scale)
        xs = np.array([p[0] for p in pos.values()])
        ys = np.array([p[1] for p in pos.values()])
        box = (xs.min(), ys.min(), xs.max(), ys.max())
        comp_pos.append(pos)
        comp_boxes.append(box)

    cols = int(np.ceil(np.sqrt(len(comps))))
    out = {}
    # typical component size for spacing
    widths = [bx[2] - bx[0] for bx in comp_boxes]
    heights = [by[3] - by[1] for by in comp_boxes]
    w = (np.median(widths) if widths else 1.0) * pad
    h = (np.median(heights) if heights else 1.0) * pad

    for idx, (H, pos, box) in enumerate(zip(comps, comp_pos, comp_boxes)):
        r, c = divmod(idx, cols)
        ox, oy = c * w, -r * h  # grid offsets
        minx, miny, _, _ = box
        for n, (x, y) in pos.items():
            out[n] = (x - minx + ox, y - miny + oy)
    return out


def spread_duplicates(pos: Dict[Any, Any], min_sep: float = 1e-2, seed=None):
    """Nudge nodes that share identical (x,y) onto a small ring."""
    rng = np.random.default_rng(seed)  # noqa: F841
    buckets: Dict[tuple, list] = {}
    for n, (x, y) in pos.items():
        key = (round(x, 8), round(y, 8))
        buckets.setdefault(key, []).append(n)

    new_pos = dict(pos)
    for nodes in buckets.values():
        k = len(nodes)
        if k <= 1:
            continue
        angles = np.linspace(0, 2 * np.pi, k, endpoint=False)
        for a, n in zip(angles, nodes):
            dx = min_sep * np.cos(a)
            dy = min_sep * np.sin(a)
            x, y = new_pos[n]
            new_pos[n] = (x + dx, y + dy)
    return new_pos


def relax_with_spring(
    G: nx.Graph,
    pos: Dict[Any, Any],
    iterations: int = 5,
    k: Optional[float] = None,
    seed=None,
):
    """Short spring pass from KK positions to break ties."""
    return nx.spring_layout(
        G, pos=pos, fixed=None, iterations=iterations, k=k, seed=seed
    )


# ---------- per-layout defaults & utils ----------


def _auto_shells(G: nx.Graph, max_shells: int = 3) -> List[List[Any]]:
    if G.number_of_nodes() == 0:
        return [[]]
    deg = dict(G.degree())
    if len(deg) <= max_shells:
        nodes = sorted(deg, key=deg.get, reverse=True)
        return [[n] for n in nodes]
    dvals = np.array(sorted(deg.values()))
    q = np.quantile(dvals, [0.33, 0.66]) if len(dvals) > 2 else dvals.mean()
    inner, mid, outer = [], [], []
    for n, v in deg.items():
        if v >= (q[1] if isinstance(q, np.ndarray) else q):
            inner.append(n)
        elif isinstance(q, np.ndarray) and v >= q[0]:
            mid.append(n)
        else:
            outer.append(n)
    shells = [s for s in [inner, mid, outer] if len(s)]
    return shells if shells else [list(G.nodes())]


_GRAPHVIZ_LAYOUTS = ("graphviz", "neato", "dot", "fdp", "sfdp", "twopi", "circo")
# Above this many nodes the Graphviz fallback stays circular: the 'auto'
# search takes about 1 s at 500 nodes and 10 s at 1000.
_AUTO_FALLBACK_MAX_NODES = 500


def _graphviz_fallback(H, name, layout_kwargs, seed):
    """Positions when Graphviz layout *name* is unavailable."""
    install = (
        'Install pydot (pip install "causalts[graphviz]") or pygraphviz, with '
        "Graphviz installed and on PATH."
    )
    if H.number_of_nodes() > _AUTO_FALLBACK_MAX_NODES:
        warnings.warn(
            f"Graphviz layout {name!r} unavailable; falling back to circular "
            f"layout (more than {_AUTO_FALLBACK_MAX_NODES} nodes). {install}",
            UserWarning,
            stacklevel=3,
        )
        return nx.circular_layout(H)
    from ._layout_search import auto_layout

    warnings.warn(
        f"Graphviz layout {name!r} unavailable; falling back to the 'auto' "
        f"layout. {install}",
        UserWarning,
        stacklevel=3,
    )
    # The plotting functions put the drawn geometry (arcs, node size and
    # aspect) under layout_kwargs["auto"].
    auto_kw = {}
    if isinstance(layout_kwargs, dict) and isinstance(layout_kwargs.get("auto"), dict):
        auto_kw = dict(layout_kwargs["auto"])
    auto_kw.setdefault("seed", 0 if seed is None else seed)
    return auto_layout(H, **auto_kw)


def _default_kwargs_for_layout(
    G: nx.Graph, layout: str, seed: Optional[int]
) -> Dict[str, Any]:
    name = layout.lower()
    n = max(G.number_of_nodes(), 1)
    if name in ("spring", "fr", "fruchterman_reingold"):
        return {
            "k": 1.0 / np.sqrt(n),
            "iterations": 100 if n <= 200 else 50,
            "seed": seed,
        }
    if name in ("kamada_kawai", "kk"):
        return {"weight": "weight"}
    if name == "random":
        # nx.random_layout takes no scale; it draws from [0, 1)^2.
        return {"center": None, "seed": seed}
    if name in ("spectral", "circular", "shell", "spiral", "planar"):
        return {"center": None, "scale": 1.0}
    if name in ("kk_enhanced",):
        return {
            "weight": "weight",
            # "scale": 1.0,
            # "pad": 2.5,
            "min_sep": 1e-2,
            "spring_iterations": 1,
            "spring_k": None,
            "seed": seed,
        }
    if name in _GRAPHVIZ_LAYOUTS:
        return {
            "prog": "neato" if name == "graphviz" else name,
            "args": "-Goverlap=false -Gsplines=true",
        }
    return {}


def _merge_layout_kwargs(
    base: Dict[str, Any],
    user: Optional[Union[Dict[str, Any], Dict[str, Dict[str, Any]]]],
    layout: str,
) -> Dict[str, Any]:
    if user is None:
        return base
    lname = layout.lower()
    if isinstance(user, dict) and lname in user and isinstance(user[lname], dict):
        return {**base, **user[lname]}
    return {**base, **user}


# ---------- main: compute positions + normalization (now with kk_enhanced) ----------


def compute_node_positions(
    G: nx.Graph,
    layout: Union[str, Callable] = "circular",
    node_pos: Optional[Dict[Any, Any]] = None,
    seed: Optional[int] = None,
    prog: str = "neato",
    copy_graph: bool = True,
    layout_kwargs: Optional[Union[Dict[str, Any], Dict[str, Dict[str, Any]]]] = None,
    # normalization controls:
    normalize: Union[bool, str] = "auto",  # True/False/'auto'
    target_half_size: float = 1.0,
    margin: float = 0.0,
    keep_aspect: bool = True,
    flip_y_for_graphviz: bool = False,
    **kwargs,
) -> Dict[Any, Any]:
    """
    Compute node positions for a graph and normalize to [-1,1]^2 when appropriate.

    New layout:
      - 'kk_enhanced' → KK per component + packing + duplicate spread (+ optional spring relax)
                        kw: weight, scale, pad, min_sep, spring_iterations, spring_k, seed
      - 'auto' → edge-aware: neato (if Graphviz is installed) and Kamada-Kawai
                 starts, then a local search that cuts edge crossings and edges
                 passing close to other nodes. kw: curved_radius, node_size,
                 iterations
    """
    if node_pos is not None:
        pos = node_pos
    else:
        H = deepcopy(G) if copy_graph else G

        if callable(layout):
            pos = layout(H, **(layout_kwargs or {}), **kwargs)
        else:
            name = str(layout).lower().strip()
            base = _default_kwargs_for_layout(H, name, seed)
            per_layout = _merge_layout_kwargs(base, layout_kwargs, name)
            per_layout.update(kwargs or {})

            if name == "auto":
                from ._layout_search import auto_layout

                # A seed in layout_kwargs wins over the caller's default.
                per_layout.setdefault("seed", 0 if seed is None else seed)
                pos = auto_layout(H, **per_layout)
            elif name in ("circular", "circle"):
                pos = nx.circular_layout(H, **per_layout)
            elif name in ("spring", "fr", "fruchterman_reingold"):
                pos = nx.spring_layout(H, **per_layout)
            elif name in ("kamada_kawai", "kk"):
                pos = nx.kamada_kawai_layout(H, **per_layout)
            elif name in ("kk_enhanced",):
                w = per_layout.pop("weight", "weight")
                sc = per_layout.pop("scale", 1.0)
                pdm = per_layout.pop("pad", 2.5)
                msp = per_layout.pop("min_sep", 1e-2)
                sit = int(per_layout.pop("spring_iterations", 0) or 0)
                sk = per_layout.pop("spring_k", None)
                sd = per_layout.get("seed", seed)
                pos = kk_positions_packed(H, weight=w, scale=sc, seed=sd, pad=pdm)
                if msp and msp > 0:
                    pos = spread_duplicates(pos, min_sep=msp, seed=sd)
                if sit > 0:
                    pos = relax_with_spring(H, pos, iterations=sit, k=sk, seed=sd)
            elif name in ("spectral",):
                pos = nx.spectral_layout(H, **per_layout)
            elif name in ("shell",):
                if "nlist" not in per_layout or not per_layout["nlist"]:
                    per_layout = {**per_layout, **{"nlist": _auto_shells(H)}}
                pos = nx.shell_layout(H, **per_layout)
            elif name in ("planar",):
                try:
                    pos = nx.planar_layout(H, **per_layout)
                except Exception:
                    sp_base = _default_kwargs_for_layout(H, "spring", seed)
                    pos = nx.spring_layout(
                        H, **_merge_layout_kwargs(sp_base, layout_kwargs, "spring")
                    )
            elif name in ("random",):
                pos = nx.random_layout(H, **per_layout)
            elif name in ("spiral",):
                per_layout.setdefault("resolution", 0.35)
                per_layout.setdefault("equidistant", False)
                pos = nx.spiral_layout(H, **per_layout)
            elif name in _GRAPHVIZ_LAYOUTS:
                prog_to_use = per_layout.pop(
                    "prog", prog if name == "graphviz" else name
                )
                args = per_layout.pop("args", None)
                try:
                    from networkx.drawing.nx_agraph import (
                        graphviz_layout as agraph_layout,
                    )

                    pos = agraph_layout(H, prog=prog_to_use, args=args)
                except Exception:
                    try:
                        from networkx.drawing.nx_pydot import (
                            graphviz_layout as pydot_layout,
                        )

                        # networkx's pydot adapter does not accept the args
                        # parameter supported by its pygraphviz counterpart.
                        pos = pydot_layout(H, prog=prog_to_use)
                    except Exception:
                        pos = _graphviz_fallback(H, name, layout_kwargs, seed)
            else:
                pos = nx.circular_layout(H)

    # --- normalization decision ---
    coords = np.array(list(pos.values()), dtype=float)
    if coords.size == 0:
        return pos
    max_abs = np.abs(coords).max()

    is_graphviz_family = False
    if not callable(layout):
        lname = str(layout).lower().strip()
        is_graphviz_family = lname in _GRAPHVIZ_LAYOUTS

    must_normalize = {
        True: True,
        False: False,
        "auto": bool(is_graphviz_family or (max_abs > target_half_size + 1e-9)),
        "Auto": bool(is_graphviz_family or (max_abs > target_half_size + 1e-9)),
    }.get(normalize, False)

    if must_normalize:
        pos = normalize_positions_to_unit_square(
            pos,
            target_half_size=target_half_size,
            keep_aspect=keep_aspect,
            margin=margin,
            flip_y=bool(flip_y_for_graphviz and is_graphviz_family),
        )

    return pos


_REVERSED_MARKS = ("<-o", "<--", "<-x", "<-+")


NODE_SIZE_RANGE = (0.2, 0.35)


def _label_widths(names, fontsize):
    """Widest line of each label in points, and the font size in points.

    Labels are measured as they are drawn: TeX with ``text.usetex``,
    mathtext ("$X^0$") unless ``text.parse_math`` is off, plain text
    otherwise. *fontsize* may be "small" or None; FontProperties resolves
    it to points.
    """
    from matplotlib import cbook, rcParams
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextToPath

    prop = FontProperties(size=fontsize)
    usetex = bool(rcParams["text.usetex"])
    parse_math = bool(rcParams.get("text.parse_math", True))

    def ismath(line):
        if usetex:
            return "TeX"
        return parse_math and cbook.is_math_text(line)

    to_path = TextToPath()
    widths = [
        max(
            (
                to_path.get_text_width_height_descent(line, prop, ismath=ismath(line))[
                    0
                ]
                for line in str(name).split("\n")
                if line
            ),
            default=0.0,
        )
        for name in names
    ]
    return widths, prop.get_size_in_points()


def _loop_pads(width, height):
    """Room ``(x, y)`` reserved around every node for its self-loop.

    A loop is sized by the node *height* and starts on the node's edge, so
    a node wider than tall needs extra room only sideways.
    """
    return max(width, height) * 0.5 + height * (1.3 + 0.35), height * (0.5 + 1.3 + 0.35)


def _root_figure(ax):
    """The top-level Figure of *ax*, also when it sits in a SubFigure."""
    fig = ax.figure
    while getattr(fig, "figure", fig) is not fig:  # SubFigure.figure is its root
        fig = fig.figure
    return fig


def _axes_size_points(ax):
    """Width and height of the axes box (``get_position``) in points.

    The box is relative to the axes' (sub)figure, so map it to display
    pixels with that panel's transform; a SubFigure has no
    ``get_size_inches``.
    """
    panel = ax.figure
    trans = getattr(panel, "transSubfigure", panel.transFigure)
    box = ax.get_position().transformed(trans)
    return np.array([box.width, box.height]) * 72.0 / _root_figure(ax).dpi


def _data_per_point(ax, pos, height, widths, loops):
    """Data units per point of the equal-aspect plot of nodes at *pos*.

    The limits span the nodes (*height* tall, *widths* wide, one per
    position) or, with *loops*, their self-loop envelopes, widened by the
    axes margins.
    """
    from matplotlib import rcParams

    ax_pt = _axes_size_points(ax)
    widths = np.asarray(widths, dtype=float)
    if widths.size == len(pos):  # one width per node, in node order
        xy = np.array([pos[n] for n in sorted(pos)], dtype=float)
    else:  # placeholder positions: assume the widest node at every one
        xy = np.array(list(pos.values()), dtype=float)
        widths = np.full(len(xy), widths.max())
    if loops:  # the loop envelope _draw_plot_graph_loops reserves
        half = np.tile(_loop_pads(widths.max(), height), (len(xy), 1))
    else:
        half = np.column_stack([widths, np.full(len(xy), height)]) / 2
    span = (xy + half).max(axis=0) - (xy - half).min(axis=0)
    margins = 1 + 2 * np.array([rcParams["axes.xmargin"], rcParams["axes.ymargin"]])
    return float(np.max(span * margins / ax_pt))


def _auto_node_size(
    names,
    fontsize,
    ax,
    pos,
    loops=False,
    size_range=NODE_SIZE_RANGE,
    aspect=1.0,
    spacing=np.inf,
):
    """Node height and per-node widths (data units) that fit the labels.

    Label widths come from the text extent at *fontsize*; the data units
    per point from the axes size and the span of *pos* (plus the room the
    nodes, and with *loops* their self-loops, take), as the equal-aspect
    plot shows them. The height fits the longest label, clipped to
    *size_range*, so short labels keep 0.2. A label too wide for the
    largest node widens its own node into an ellipse instead of growing
    every node. The height grows past the lower end of *size_range* only up
    to *spacing* (see :func:`_spacing_cap`), and a node widens only into the
    room beside it (:func:`_side_room`), so close nodes keep that size (0.2,
    the fixed size up to 0.28.1) instead of covering each other and the
    links between them; their labels overflow instead. Returns
    ``(height, widths)`` with one width per name.
    """
    lo, hi = size_range
    # The wider extent counts: with node_aspect > 1 the width is aspect x height.
    hi = min(hi, max(lo, spacing / max(aspect, 1.0)))
    label_w, font_pt = _label_widths(names, fontsize)
    if max(label_w, default=0.0) == 0.0:
        return lo, [lo * aspect] * len(label_w)
    # Half a character of room either side of the label.
    need = np.array(label_w) + font_pt
    cap = _max_node_width(pos, hi)
    size, widths = lo, np.full(len(need), lo * aspect)
    for _ in range(6):  # the node sizes feed back into the limits
        scale = _data_per_point(ax, pos, size, widths, loops)
        size = float(np.clip(need.max() * scale, lo, hi))
        # At least the requested width (node_aspect); wider only for the
        # label, and only into its share of the room beside the node.
        want = np.maximum(need * scale, size * aspect)
        room = np.minimum(cap, _side_room(pos, size, want, floor=size * aspect))
        widths = np.clip(want, size * aspect, np.maximum(size * aspect, room))
    return size, [float(w) for w in widths]


def _layout_unit(pos):
    """Layout span over 2: 1 for computed layouts (about -1..1)."""
    xy = np.array(list(pos.values()), dtype=float).reshape(-1, 2)
    span = float(np.ptp(xy, axis=0).max()) if len(xy) else 0.0
    return span / 2.0 if span > 0 else 1.0


def _spacing_cap(pos, frac=0.5):
    """Largest node extent that leaves room between the closest two nodes.

    *frac* of the smallest distance from a node to its nearest neighbour
    in *pos* (coincident nodes ignored), so a link between the closest
    pair keeps half their distance visible, room for its arrowhead and lag
    label. ``inf`` with fewer than two distinct positions.
    """
    xy = np.unique(np.array(list(pos.values()), dtype=float).reshape(-1, 2), axis=0)
    if len(xy) < 2:
        return np.inf
    d = np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1))
    np.fill_diagonal(d, np.inf)
    return frac * float(d.min())


def _side_room(pos, height, want, floor=0.0):
    """Widest each node may grow without covering the nodes beside it.

    Two nodes level with each other (a vertical offset below *height*) and
    ``dx`` apart share ``dx`` in proportion to the widths they *want*; a
    long label next to a short one gets most of it. A node's limit is
    ``dx`` minus what its neighbour takes (its share, or *floor*, the
    narrowest a node gets, if that is more), so two neighbours widened this
    far keep half their distance visible, as :func:`_spacing_cap` does for
    the height. The smallest such limit over a node's level neighbours:
    ``inf`` with none, and for every node when *pos* does not hold exactly
    the nodes ``0..len(want)-1``.
    """
    want = np.asarray(want, dtype=float)
    n = len(want)
    if sorted(pos) != list(range(n)):
        return np.full(n, np.inf)
    xy = np.array([pos[i] for i in range(n)], dtype=float).reshape(-1, 2)
    dx = np.abs(xy[:, None, 0] - xy[None, :, 0])
    dy = np.abs(xy[:, None, 1] - xy[None, :, 1])
    beside = (dy < height) & (dx > 0)
    theirs = np.maximum(floor, dx * want[None, :] / (want[:, None] + want[None, :]))
    return np.where(beside, dx - theirs, np.inf).min(axis=1)


def _max_node_width(pos, height):
    """Widest a label may stretch a node: twice the layout span.

    A label wider than that cannot fit next to the rest of the graph; past
    it the label overflows rather than shrink the graph to nothing.
    """
    xy = np.array(list(pos.values()), dtype=float).reshape(-1, 2)
    return max(height, 2 * float(np.ptp(xy, axis=0).max()) if len(xy) else 0.0)


def _reserve_loop_room(ax, G, pos):
    """Grow the data limits by the self-loop envelope around every node."""
    sizes = [(G.nodes[n]["patch"].width, G.nodes[n]["patch"].height) for n in G]
    w_max, h_max = np.max(np.array(sizes, dtype=float), axis=0)
    pad_x, pad_y = _loop_pads(w_max, h_max)
    ax.update_datalim(
        [
            (x + dx, y + dy)
            for x, y in (pos[n] for n in G)
            for dx, dy in ((pad_x, 0), (-pad_x, 0), (0, pad_y), (0, -pad_y))
        ]
    )


def _fit_node_labels(ax, G, label_widths, font_pt, cap=np.inf, loops_pos=None):
    """Widen node patches still narrower than their label on the final plot.

    *label_widths* are in points; *cap* is a width limit in data units, one
    for all nodes or one per node. The equal-aspect limits are settled
    first; widening a node can grow the limits, so this repeats a few
    times. Only ever widens.
    """
    for _ in range(4):
        if loops_pos is not None:
            # The loops are drawn next, around the final node sizes; reserve
            # their room now so widening accounts for it.
            _reserve_loop_room(ax, G, loops_pos)
            ax.autoscale_view()
        ax.apply_aspect()
        to_disp = ax.transData.transform
        pt_per_data = (
            abs(to_disp((1.0, 0.0))[0] - to_disp((0.0, 0.0))[0])
            * 72.0
            / _root_figure(ax).dpi
        )
        if pt_per_data <= 0:
            return
        grew = False
        for n in G:
            patch = G.nodes[n].get("patch")
            if patch is None or not label_widths[n]:
                continue
            limit = cap[n] if np.ndim(cap) else cap
            want = min((label_widths[n] + font_pt) / pt_per_data, limit)
            if patch.width < want * (1 - 1e-3):
                patch.set_width(want)
                x, y = patch.center
                ax.update_datalim([(x - want / 2, y), (x + want / 2, y)])
                grew = True
        if not grew:
            return
        ax.autoscale_view()


def _loop_ends(mark):
    """Arrowheads and endpoint symbols for a self-loop with link *mark*.

    A loop starts and ends on the same node, so a reversed mark (``<-o``) is
    read as its mirror (``o->``). Returns ``(arrow, (tail, head))`` for
    ``draw_loops``: *arrow* True / False / ``"both"``; symbols ``"o"``, ``"x"``,
    ``"+"`` or None.
    """
    if len(mark) != 3:
        return True, (None, None)
    if mark[0] == "<" and mark[2] != ">":
        mark = mark[2] + mark[1] + ">"
    tail_head, head_head = mark[0] == "<", mark[2] == ">"
    arrow = "both" if tail_head and head_head else head_head
    symbol = {"o": "o", "x": "x", "+": "+"}
    return arrow, (symbol.get(mark[0]), symbol.get(mark[2]))


def _drawn_arcs(G, curved_radius):
    """``(u, v, rad)`` strokes as _draw_network_with_curved_edges draws them.

    Lagged (outer) links bend with ``-curved_radius``; contemporaneous
    (inner) links are straight. Only the marks the renderer reverses
    (``<-o``, ``<--``, ``<-x``, ``<-+``) are drawn from v to u.
    """
    arcs = []
    for u, v, d in G.edges(data=True):
        if u == v or d.get("no_links"):  # placeholder strokes are invisible
            continue
        for kind, rad in (("outer", -curved_radius), ("inner", 0.0)):
            if d.get(f"{kind}_edge"):
                mark = str(d.get(f"{kind}_edge_type", ""))
                reverse = mark in _REVERSED_MARKS
                arcs.append((v, u, rad) if reverse else (u, v, rad))
    return arcs


def _with_auto_geometry(user_kwargs, geometry):
    """Put *geometry* under the user's ``auto`` layout kwargs (theirs win)."""
    if not user_kwargs:
        return dict(geometry)
    if isinstance(user_kwargs.get("auto"), dict):
        return {**user_kwargs, "auto": {**geometry, **user_kwargs["auto"]}}
    return {**geometry, **user_kwargs}


def _lag0_asymmetry_message(name, arr, i, j):
    """Error text for a lag-zero entry that differs from its mirror entry."""
    a, b = arr[i, j, 0], arr[j, i, 0]
    try:
        both_nan = bool(np.isnan(a) and np.isnan(b))
    except TypeError:
        both_nan = False
    if both_nan:
        return (
            f"{name}[{i},{j},0] and {name}[{j},{i},0] are both NaN; a lag-zero "
            f"link needs a non-NaN {name} value (NaN never compares equal, so "
            f"it fails the symmetry check). Replace the NaN, e.g. with 0."
        )
    return (
        f"{name} needs to be symmetric for lag-zero, but {name}[{i},{j},0]={a!r} "
        f"and {name}[{j},{i},0]={b!r}"
    )


def plot_graph(
    graph,
    val_matrix=None,
    var_names=None,
    fig_ax=None,
    figsize=None,
    save_name=None,
    link_colorbar_label="MCI",
    node_colorbar_label="auto-MCI",
    link_width=None,
    link_attribute=None,
    node_pos=None,
    node_layout="neato",
    node_layout_kwargs: Optional[
        Union[Dict[str, Any], Dict[str, Dict[str, Any]]]
    ] = None,
    arrow_linewidth=3.0,
    vmin_edges=-1,
    vmax_edges=1.0,
    edge_ticks=0.4,
    cmap_edges="auto",
    vmin_nodes=-1,
    vmax_nodes=1.0,
    node_ticks=0.4,
    cmap_nodes="auto",
    node_size=None,
    node_aspect=None,
    # arrowhead_size=20,
    curved_radius=0.2,
    label_fontsize=10,
    tick_label_size=6,
    alpha=1.0,
    node_label_size=12,
    link_label_fontsize=10,
    lag_array=None,
    # network_lower_bound=0.2,
    show_colorbar=True,
    # inner_edge_style="dashed",
    link_matrix=None,
    special_nodes=None,
    edge_color=None,
    target_node=None,
    target_in_color=None,
    target_out_color=None,
    target_node_color=None,
    target_between_color=None,
    show_autodependency_lags=False,
    title=None,
    return_pos=False,
    show_self_loops=False,
    self_loop_linewidth=None,
    link_label_style="halo",
    highlight_nodes=None,
    highlight_edges=None,
    highlight_incident=False,
    fade_alpha=None,
    fade_color=None,
    latent_nodes=None,
    latent_color=None,
):
    """Creates a network plot.

    The network is defined from links in graph. Nodes
    denote variables, straight links contemporaneous dependencies and curved
    arrows lagged dependencies. The node color denotes the maximal absolute
    auto-dependency and the link color the value at the lag with maximal
    absolute cross-dependency. The link label lists the lags with significant
    dependency in order of absolute magnitude. The network can also be
    plotted over a map drawn before on the same axis. Then the node positions
    can be supplied in appropriate axis coordinates via node_pos.

    Parameters
    ----------
    graph : string or bool array-like
        Either string matrix providing graph or bool array providing only
        adjacencies, of shape (N, N, tau_max+1) or (N, N). Must be of same
        shape as val_matrix.
    val_matrix : array_like, optional (default: None)
        Matrix of shape (N, N, tau_max+1) containing test statistic values.
        If None, links and nodes are drawn without a colormap.
    var_names : list, optional (default: None)
        List of variable names. If None, range(N) is used.
    fig_ax : tuple of figure and axis object, optional (default: None)
        Figure and axes instance. If None they are created.
    figsize : tuple, optional (default: None)
        Size of figure.
    save_name : str, optional (default: None)
        Name of figure file to save figure (at 300 dpi). If given, the figure
        is saved and nothing is returned; if None, ``(fig, ax)`` is returned.
    link_colorbar_label : str, optional (default: 'MCI')
        Test statistic label.
    node_colorbar_label : str, optional (default: 'auto-MCI')
        Test statistic label for auto-dependencies.
    link_width : array-like, optional (default: None)
        Array of val_matrix.shape specifying relative link width with maximum
        given by arrow_linewidth. If None, all links have same width.
    link_attribute : array-like, optional (default: None)
        String array of val_matrix.shape specifying link attributes.
    node_pos : dictionary, optional (default: None)
        Dictionary of node positions in axis coordinates of form
        node_pos = {'x':array of shape (N,), 'y':array of shape(N)}. These
        coordinates could have been transformed before for basemap plots. You can
        also add a key 'transform':ccrs.PlateCarree() in order to plot graphs on
        a map using cartopy. If None, positions are computed from node_layout.
    node_layout : str or callable, optional (default: 'neato')
        Layout passed to ``compute_node_positions`` when node_pos is None
        (e.g. ``'neato'``, ``'circular'``, ``'spring'``, ``'kamada_kawai'``).
        Graphviz layouts fall back to ``'auto'`` (``'circular'`` above 500
        nodes) with a warning when Graphviz is unavailable. ``'auto'`` places nodes so the drawn edges
        cross less and keep clear of other nodes; it works without Graphviz.
    node_layout_kwargs : dict, optional (default: None)
        Extra keyword arguments for the layout function, either flat or keyed
        by layout name.
    arrow_linewidth : float, optional (default: 3.0)
        Linewidth.
    vmin_edges : float, optional (default: -1)
        Link colorbar scale lower bound.
    vmax_edges : float, optional (default: 1.0)
        Link colorbar scale upper bound.
    edge_ticks : float, optional (default: 0.4)
        Link tick mark interval.
    cmap_edges : str or Colormap, optional
        Colormap for links. Default ``'auto'``: the theme's diverging map
        (``'RdBu_r'`` in the light theme).
    vmin_nodes : float, optional (default: -1)
        Node colorbar scale lower bound.
    vmax_nodes : float, optional (default: 1.0)
        Node colorbar scale upper bound.
    node_ticks : float, optional (default: 0.4)
        Node tick mark interval.
    cmap_nodes : str or Colormap, optional
        Colormap for nodes. Default ``'auto'``: the theme's diverging map
        (``'RdBu_r'`` in the light theme).
    node_size : float, optional (default: None)
        Node height in data units. None sizes the nodes to fit their labels
        at *node_label_size*, measured from the text extent for the figure
        size: the height grows from 0.2 to at most 0.35 (in computed
        layouts, which span about -1..1; with a *node_pos* in other units
        this range scales with its span), and a label wider than that
        widens its own node into an ellipse. Short names keep 0.2. The
        height grows past 0.2 only up to half the distance between the two
        closest nodes (divided by *node_aspect* when that is above 1, so the
        wider extent fits), and a node widens for its label only into its
        share of the room beside the nodes level with it. In a tight layout
        the nodes keep 0.2 and the labels overflow, instead of the nodes
        covering each other and their links. Pass ``node_size=0.2`` for the
        fixed size used up to 0.28.1.
    node_aspect : float, optional (default: None)
        Ratio between the height and width of the variable nodes.
    curved_radius : float, optional (default: 0.2)
        Curvature of links. Passed on to FancyArrowPatch object.
    label_fontsize : int, optional (default: 10)
        Fontsize of colorbar labels.
    tick_label_size : int, optional (default: 6)
        Fontsize of tick labels.
    alpha : float, optional (default: 1.0)
        Opacity.
    node_label_size : int, optional (default: 12)
        Fontsize of node labels.
    link_label_fontsize : int, optional (default: 10)
        Fontsize of link labels.
    lag_array : array, optional (default: None)
        Optional specification of lags overwriting np.arange(0, tau_max+1)
    show_colorbar : bool, optional (default: True)
        Whether to show colorbars for links and nodes.
    link_matrix : None
        Deprecated; passing anything other than None raises ``ValueError``.
        Use ``graph`` instead.
    special_nodes : dict, optional (default: None)
        Mapping ``{(var_name_or_index, lag): color}`` of node fill colors.
    edge_color : str, optional
        Default color for edges when no colormap is active (i.e. when
        ``val_matrix`` is *None* or ``target_node`` is set). Accepts any
        matplotlib color specification. Default: the theme's foreground
        (black in the light theme).
    target_node : str, int, or list thereof, optional (default: None)
        Variable name(s) or index(es) to highlight. When set, edges to/from
        these nodes are colored with ``target_in_color`` / ``target_out_color``
        and the nodes themselves are colored with ``target_node_color``.
        Overrides colormap-based coloring. Accepts a single value or a list
        for multi-target highlighting. Per-target colors can be specified by
        passing lists of matching length to the color parameters.
    target_in_color : str or list of str, optional
        Color for edges pointing *into* target node(s). Default: the theme's
        ``highlight_in`` colour (``'#2196F3'`` in the light theme).
    target_out_color : str or list of str, optional
        Color for edges pointing *out of* target node(s). Default: the
        theme's ``highlight_out`` colour (``'#FF9800'`` in the light theme).
    target_node_color : str or list of str, optional
        Fill color for target node(s). Default: the theme's
        ``highlight_target`` colour (``'#4CAF50'`` in the light theme).
    target_between_color : str, optional
        Color for edges connecting two target nodes. Default: the theme's
        ``highlight_between`` colour (``'#9C27B0'`` in the light theme).
    show_autodependency_lags : bool, optional (default: False)
        Shows significant autodependencies for a node.
    title : str, optional (default: None)
        Axes title; only applied when the figure is created (fig_ax is None).
    return_pos : bool, optional (default: False)
        If True, return ``(fig, ax, node_pos)`` where node_pos has the same
        ``{'x': ..., 'y': ...}`` form accepted by the node_pos parameter.
    show_self_loops : bool, optional (default: False)
        Draw each node's lagged self-links (``X(t-tau) -> X(t)``) as a loop,
        coloured like the links (value at the strongest lag) and labelled
        with the lags. The loop points into the widest gap between the
        node's other edges, so it does not cross them.
    self_loop_linewidth : float, optional (default: None)
        Loop line width; defaults to ``0.4 * arrow_linewidth``, since a loop
        reads heavier than a straight link of the same width.
    link_label_style : {'halo', 'outline'}, optional (default: 'halo')
        Look of the lag labels. ``'halo'`` draws bold black text on a white
        halo above the edges, as ``compare_graphs`` does (white on black on
        a dark axes background). ``'outline'`` is the look up to 0.28.1: white
        text with a thin black outline, drawn under the edges.
    highlight_nodes : list, optional (default: None)
        Variable names or indices to draw in full; everything that is not
        highlighted is faded (see *fade_alpha*). Nothing fades when neither
        *highlight_nodes* nor *highlight_edges* is given.
    highlight_edges : list of tuple, optional (default: None)
        Links to draw in full, as ``(i, j)`` (every lag) or ``(i, j, lag)``,
        with i and j names or indices. A lagged link is drawn as one arrow
        for all its lags, so ``(i, j, lag)`` highlights that arrow when it
        carries *lag*; a lag-0 link matches either order. ``(i, i, lag)``
        is a self-loop (with ``show_self_loops=False`` it keeps only node i
        in full). With *lag_array*, *lag* is the shown lag. The end
        nodes of a highlighted link stay in full.
    highlight_incident : bool, optional (default: False)
        Also highlight every link touching a highlighted node, and the node
        at its other end. Without *highlight_nodes* the ``target_node``
        variables are used, so ``plot_graph(g, target_node="Y",
        highlight_incident=True)`` fades everything not linked to Y; the
        target colours still apply.
    fade_alpha : float or (float, float, float), optional
        Opacity factor for faded nodes, links, labels and loops, or separate
        ``(links, nodes, labels)`` values. Default:
        the theme's (0.2 for everything in the light theme; the dark theme
        keeps faded links at 0.4 and nodes and labels at 0.75).
    fade_color : color, optional (default: None)
        If given, faded links and nodes are also redrawn in this colour
        (e.g. ``'lightgrey'``); use ``fade_alpha=1`` for grey without
        transparency.
    latent_nodes : list, optional (default: None)
        Names or indices of unobserved (hidden) variables. The graph holds
        them as ordinary rows and columns, and *var_names* names them; they
        are drawn with a dashed outline on the background fill (white in the
        light theme), and their links as
        dashed lines in *latent_color*. For example, a hidden factor H
        driving X and Y: a ``(3, 3, tau_max + 1)`` graph with
        ``var_names=["X", "Y", "H"]`` and ``latent_nodes=["H"]``.
    latent_color : color, optional
        Outline and link colour for *latent_nodes*. Default: the theme's
        muted colour (grey in the light theme).

    Returns
    -------
    fig, ax : matplotlib Figure and Axes
        Returned when save_name is None (plus node_pos if return_pos is True).
        None when save_name is given.
    """

    if link_label_style not in LINK_LABEL_STYLES:
        raise ValueError(
            f"link_label_style must be one of {LINK_LABEL_STYLES}, "
            f"got {link_label_style!r}"
        )
    if link_matrix is not None:
        raise ValueError(
            "link_matrix is deprecated and replaced by graph array"
            " which is now returned by all methods."
        )

    if fig_ax is None:
        fig = pyplot.figure(figsize=figsize)
        ax = fig.add_subplot(111, frame_on=False)
    else:
        fig, ax = fig_ax
    if title:
        ax.set_title(title)

    graph = np.copy(_squeeze_lags(graph))

    if graph.ndim == 4:
        raise ValueError(
            "This graph (N,N,tau_max+1,tau_max+1) cannot be represented by plot_graph."
            "Use plot_time_series_graph instead."
        )

    if graph.ndim == 2:
        # If a non-time series (N,N)-graph is given, insert a dummy dimension
        graph = np.expand_dims(graph, axis=2)
    if graph.ndim != 3 or graph.shape[0] != graph.shape[1]:
        raise ValueError(
            f"graph must have shape (N, N) or (N, N, tau_max + 1), got "
            f"shape {graph.shape}"
        )
    _check_var_names(var_names, graph.shape[0])

    if val_matrix is None:
        no_coloring = True
        cmap_edges = None
        cmap_nodes = None
    else:
        no_coloring = False

    # Resolve target_node(s) before _check_matrices (needs raw shape)
    cmap_edges = theme_cmap(cmap_edges, "diverging_cmap")
    cmap_nodes = theme_cmap(cmap_nodes, "diverging_cmap")
    target_in_color = theme_color(target_in_color, "highlight_in")
    target_out_color = theme_color(target_out_color, "highlight_out")
    target_node_color = theme_color(target_node_color, "highlight_target")
    target_between_color = theme_color(target_between_color, "highlight_between")
    target_indices = None
    _target_in_colors = {}
    _target_out_colors = {}
    if target_node is not None:
        raw_N = graph.shape[0]
        if var_names is None:
            _var_names_lookup = list(range(raw_N))
        else:
            _var_names_lookup = list(var_names)

        targets = (
            target_node if isinstance(target_node, (list, tuple)) else [target_node]
        )
        node_colors = (
            target_node_color
            if isinstance(target_node_color, (list, tuple))
            else [target_node_color] * len(targets)
        )
        in_colors = (
            target_in_color
            if isinstance(target_in_color, (list, tuple))
            else [target_in_color] * len(targets)
        )
        out_colors = (
            target_out_color
            if isinstance(target_out_color, (list, tuple))
            else [target_out_color] * len(targets)
        )

        name_to_idx = {n: i for i, n in enumerate(_var_names_lookup)}
        target_indices = set()
        if special_nodes is None:
            special_nodes = {}

        for t, nc, ic, oc in zip(targets, node_colors, in_colors, out_colors):
            if isinstance(t, str):
                if t not in name_to_idx:
                    raise ValueError(f"target_node '{t}' not found in var_names")
                idx = name_to_idx[t]
            else:
                idx = int(t)
            target_indices.add(idx)
            _target_in_colors[idx] = ic
            _target_out_colors[idx] = oc
            target_key = (
                t
                if isinstance(t, str)
                else (_var_names_lookup[idx] if var_names is not None else idx)
            )
            special_nodes[(target_key, 0)] = nc

        no_coloring = True
        cmap_edges = None
        cmap_nodes = None

    graph, val_matrix, link_width, link_attribute = _check_matrices(
        graph, val_matrix, link_width, link_attribute
    )

    N, N, dummy = graph.shape
    tau_max = dummy - 1
    # max_lag = tau_max + 1

    if np.count_nonzero(graph != "") == np.count_nonzero(np.diagonal(graph) != ""):
        diagonal = True
    else:
        diagonal = False

    if np.count_nonzero(graph == "") == graph.size or diagonal:
        if N > 1:
            graph[0, 1, 0] = "xxx"  # Workaround, will not be plotted...
        no_links = True
    else:
        no_links = False

    if var_names is None:
        var_names = range(N)

    # Define graph links by absolute maximum (positive or negative like for
    # partial correlation)
    # val_matrix[np.abs(val_matrix) < sig_thres] = 0.

    # Only draw link in one direction among contemp
    # Remove lower triangle
    link_matrix_upper = np.copy(graph)
    link_matrix_upper[:, :, 0] = np.triu(link_matrix_upper[:, :, 0])

    # net = _get_absmax(link_matrix != "")
    net = np.any(link_matrix_upper != "", axis=2)
    G = nx.DiGraph(net)

    # This handles graphs with no links.
    # nx.draw(G, alpha=0, zorder=-10)

    node_color = list(np.zeros(N))

    if show_autodependency_lags:
        autodep_sig_lags = np.full(N, None, dtype="object")
    else:
        autodep_sig_lags = None
    # node -> (colour value, lag label, mark); None unless show_self_loops, so
    # loop space is reserved whenever loops are on, even with none to draw.
    self_loops = {} if show_self_loops else None
    spurious_loops = set()  # nodes whose self-loop is drawn as spurious

    # list of all strengths for color map
    all_strengths = []
    # Add attributes, contemporaneous and lagged links are handled separately
    for u, v, dic in G.edges(data=True):
        dic["no_links"] = no_links
        # average lagfunc for link u --> v ANDOR u -- v
        if tau_max > 0:
            # argmax of absolute maximum where a link exists!
            links = np.where(link_matrix_upper[u, v, 1:] != "")[0]
            if len(links) > 0:
                argmax_links = np.abs(val_matrix[u, v][1:][links]).argmax()
                argmax = links[argmax_links] + 1
            else:
                argmax = 0
        else:
            argmax = 0

        if u != v:
            # For contemp links masking or finite samples can lead to different
            # values for u--v and v--u
            # Here we use the  maximum for the width and weight (=color)
            # of the link
            # Draw link if u--v OR v--u at lag 0 is nonzero
            # dic['inner_edge'] = ((np.abs(val_matrix[u, v][0]) >=
            #                       sig_thres[u, v][0]) or
            #                      (np.abs(val_matrix[v, u][0]) >=
            #                       sig_thres[v, u][0]))
            dic["inner_edge"] = link_matrix_upper[u, v, 0]
            dic["inner_edge_type"] = link_matrix_upper[u, v, 0]
            dic["inner_edge_alpha"] = alpha
            if no_coloring:
                dic["inner_edge_color"] = None
            else:
                dic["inner_edge_color"] = val_matrix[u, v, 0]
            # # value at argmax of average
            # if np.abs(val_matrix[u, v][0] - val_matrix[v, u][0]) > .0001:
            #     print("Contemporaneous I(%d; %d)=%.3f != I(%d; %d)=%.3f" % (
            #           u, v, val_matrix[u, v][0], v, u, val_matrix[v, u][0]) +
            #           " due to conditions, finite sample effects or "
            #           "masking, here edge color = "
            #           "larger (absolute) value.")
            # dic['inner_edge_color'] = _get_absmax(
            #     np.array([[[val_matrix[u, v][0],
            #                    val_matrix[v, u][0]]]])).squeeze()

            if link_width is None:
                dic["inner_edge_width"] = arrow_linewidth
            else:
                dic["inner_edge_width"] = (
                    link_width[u, v, 0] / link_width.max() * arrow_linewidth
                )

            if link_attribute is None:
                dic["inner_edge_attribute"] = None
            else:
                dic["inner_edge_attribute"] = link_attribute[u, v, 0]

            #     # fraction of nonzero values
            dic["inner_edge_style"] = "solid"
            # else:
            # dic['inner_edge_style'] = link_style[
            #         u, v, 0]

            all_strengths.append(dic["inner_edge_color"])

            if tau_max > 0:
                # True if ensemble mean at lags > 0 is nonzero
                # dic['outer_edge'] = np.any(
                #     np.abs(val_matrix[u, v][1:]) >= sig_thres[u, v][1:])
                dic["outer_edge"] = np.any(link_matrix_upper[u, v, 1:] != "")
            else:
                dic["outer_edge"] = False
            # print(u, v, dic["outer_edge"], argmax, link_matrix_upper[u, v, :])

            dic["outer_edge_type"] = link_matrix_upper[u, v, argmax]

            dic["outer_edge_alpha"] = alpha
            if link_width is None:
                # fraction of nonzero values
                dic["outer_edge_width"] = arrow_linewidth
            else:
                dic["outer_edge_width"] = (
                    link_width[u, v, argmax] / link_width.max() * arrow_linewidth
                )

            if link_attribute is None:
                # fraction of nonzero values
                dic["outer_edge_attribute"] = None
            else:
                dic["outer_edge_attribute"] = link_attribute[u, v, argmax]

            # value at argmax of average
            if no_coloring:
                dic["outer_edge_color"] = None
            else:
                dic["outer_edge_color"] = val_matrix[u, v][argmax]
            all_strengths.append(dic["outer_edge_color"])

            # Sorted list of significant lags (only if robust wrt
            # d['min_ensemble_frac'])
            if tau_max > 0:
                lags = np.abs(val_matrix[u, v][1:]).argsort()[::-1] + 1
                sig_lags = (np.where(link_matrix_upper[u, v, 1:] != "")[0] + 1).tolist()
            else:
                lags, sig_lags = [], []
            if lag_array is not None:
                dic["label"] = str(
                    [int(lag_array[la]) for la in lags if la in sig_lags]
                )[1:-1].replace(" ", "")
            else:
                dic["label"] = str([int(la) for la in lags if la in sig_lags])[
                    1:-1
                ].replace(" ", "")
        else:
            # Node color is max of average autodependency
            if no_coloring:
                node_color[u] = None
            else:
                node_color[u] = val_matrix[u, v][argmax]

            self_lags = np.where(link_matrix_upper[u, v, 1:] != "")[0] + 1
            if show_self_loops and self_lags.size:
                # strongest lag first, as in the link labels
                # (ties: higher lag first, as the reversed argsort there gives)
                self_lags = self_lags[
                    np.argsort(np.abs(val_matrix[u, v][self_lags]), kind="stable")[::-1]
                ]
                if lag_array is not None:  # label with displayed lag values
                    self_lags = [int(lag_array[la]) for la in self_lags]
                spurious = (
                    link_attribute is not None
                    and link_attribute[u, v, argmax] == "spurious"
                )
                if spurious:
                    spurious_loops.add(u)
                self_loops[u] = (
                    (
                        theme_color(None, "muted")
                        if spurious
                        else None if no_coloring else val_matrix[u, v][argmax]
                    ),
                    ",".join(map(str, list(self_lags))),
                    link_matrix_upper[u, v, argmax],
                )

            if show_autodependency_lags:
                autodep_sig_lags[u] = "\n\n\n" + ",".join(
                    str(i)
                    for i in (
                        np.where(link_matrix_upper[u, v, 1:] != "")[0] + 1
                    ).tolist()
                )
                # Lags upto tau_max
                # autodep_lags = np.argsort(val_matrix[u, v][1:])[::-1]
                # autodep_lags += 1
                # autodeplags[u] = "\n\n\n" + ",".join(str(i) for i in autodep_lags.tolist())

            dic["inner_edge_attribute"] = None
            dic["outer_edge_attribute"] = None

        # dic['outer_edge_edge'] = False
        # dic['outer_edge_edgecolor'] = None
        # dic['inner_edge_edge'] = False
        # dic['inner_edge_edgecolor'] = None

    if target_indices is not None:
        # a target's self-link is a link between targets
        for u in set(self_loops or {}) & set(target_indices):
            # spurious stays grey, as for links
            if u not in spurious_loops:
                self_loops[u] = (target_between_color, *self_loops[u][1:])
        for u, v, dic in G.edges(data=True):
            if u == v:
                continue
            u_is_target = u in target_indices
            v_is_target = v in target_indices
            if u_is_target and v_is_target:
                color = target_between_color
                dic["inner_edge_color"] = color
                dic["outer_edge_color"] = color
            elif v_is_target:
                color = _target_in_colors[v]
                dic["inner_edge_color"] = color
                dic["outer_edge_color"] = color
            elif u_is_target:
                color = _target_out_colors[u]
                dic["inner_edge_color"] = color
                dic["outer_edge_color"] = color

    from ._highlight import Highlight, resolve_node

    # target_indices are already graph indices: don't resolve them as names
    target_hl = ()
    if highlight_nodes is None and highlight_incident and target_indices:
        target_hl = sorted(target_indices)
    highlight = Highlight(
        highlight_nodes,
        highlight_edges,
        highlight_incident,
        var_names,
        node_indices=target_hl,
    )
    latent = {
        resolve_node(n, var_names, "latent_nodes entry") for n in latent_nodes or ()
    }
    for u, v, dic in G.edges(data=True):
        dic["latent"] = u in latent or v in latent
    loop_alpha = alpha
    loop_label_colors = {}
    faded_nodes = set()

    def shown_lags(slots):
        """The lags shown for lag-axis *slots* (through lag_array)."""
        if lag_array is None:
            return list(slots)
        return [int(lag_array[t]) for t in slots]

    if highlight.active:
        for u, v, dic in G.edges(data=True):
            if dic.get("no_links"):
                continue
            if u == v:
                continue
            if dic["outer_edge"]:
                lags = np.flatnonzero(link_matrix_upper[u, v, 1:] != "") + 1
                dic["outer_faded"] = not highlight.stroke(u, v, shown_lags(lags))
            if dic["inner_edge"]:
                dic["inner_faded"] = not highlight.stroke(
                    u, v, shown_lags([0]), either_way=True
                )
        loop_alpha = {}
        for u in self_loops or {}:
            lags = np.flatnonzero(link_matrix_upper[u, u, 1:] != "") + 1
            full = highlight.stroke(u, u, shown_lags(lags))
            loop_alpha[u] = alpha if full else alpha * fade_alphas(fade_alpha)[0]
            if not full and fade_color is not None:
                self_loops[u] = (fade_color, *self_loops[u][1:])
                loop_label_colors[u] = fade_color
        faded_nodes = {n for n in range(N) if not highlight.node(n)}

    if special_nodes is not None:
        special_nodes_draw = {}
        name_to_idx = {name: idx for idx, name in enumerate(var_names)}
        for node in special_nodes:
            i, tau = node
            if tau >= -tau_max:
                idx = name_to_idx.get(i, i)
                special_nodes_draw[idx] = special_nodes[node]
        special_nodes = special_nodes_draw

    # If no links are present, set value to zero
    if len(all_strengths) == 0:
        all_strengths = [0.0]

    auto_size = node_size is None
    if auto_size:
        # Provisional size for the layout: positions span about [-1, 1].
        node_size, _ = _auto_node_size(
            var_names,
            node_label_size,
            ax,
            {0: (-1.0, -1.0), 1: (1.0, 1.0)},
            loops=show_self_loops,
            aspect=1.0 if node_aspect is None else node_aspect,
        )

    if node_pos is None:
        layout_kwargs = node_layout_kwargs
        lname = node_layout.lower().strip() if isinstance(node_layout, str) else None
        if lname == "auto" or lname in _GRAPHVIZ_LAYOUTS:
            # Score the strokes and nodes as _draw_network_with_curved_edges
            # draws them. Graphviz layouts fall back to 'auto' without
            # Graphviz, so they carry the same geometry under "auto".
            geometry = {
                "arcs": _drawn_arcs(G, curved_radius),
                "node_size": node_size,
                "node_aspect": 1.0 if node_aspect is None else node_aspect,
            }
            if lname == "auto":
                layout_kwargs = _with_auto_geometry(node_layout_kwargs, geometry)
            else:
                user = dict(node_layout_kwargs or {})
                user_auto = user.get("auto")
                user["auto"] = {
                    **geometry,
                    **(user_auto if isinstance(user_auto, dict) else {}),
                }
                layout_kwargs = user
        pos = compute_node_positions(
            G, layout=node_layout, layout_kwargs=layout_kwargs, seed=42
        )
    else:
        pos = {}
        try:
            for i in range(N):
                pos[i] = (node_pos["x"][i], node_pos["y"][i])
        except (KeyError, IndexError) as exc:
            raise ValueError(
                f"node_pos must be {{'x': ..., 'y': ...}} with one position per "
                f"node ({N} nodes); failed at node {i} with "
                f"{type(exc).__name__}: {exc}"
            ) from exc

    node_widths = fit_labels = None
    if node_pos is not None and "transform" in node_pos:
        transform = node_pos["transform"]
        if auto_size:
            node_size = NODE_SIZE_RANGE[0]  # the label extent is in other units
    else:
        transform = ax.transData
        if auto_size:
            # node_pos may be in any units: scale the size range with the
            # layout span (computed layouts span about 2), so the nodes keep
            # their proportions to the graph.
            unit = 1.0 if node_pos is None else _layout_unit(pos)
            aspect = 1.0 if node_aspect is None else node_aspect
            # Nodes stop growing before they cover a close neighbour.
            spacing = _spacing_cap(pos)
            node_size, node_widths = _auto_node_size(
                var_names,
                node_label_size,
                ax,
                pos,
                loops=show_self_loops,
                size_range=(NODE_SIZE_RANGE[0] * unit, NODE_SIZE_RANGE[1] * unit),
                aspect=aspect,
                spacing=spacing,
            )
            # Every node, latent ones included, ends at least as wide as
            # its label plus half a character either side.
            fit_labels = (
                *_label_widths(var_names, node_label_size),
                np.minimum(
                    _max_node_width(pos, node_size),
                    np.maximum(
                        node_size * aspect,
                        _side_room(
                            pos, node_size, node_widths, floor=node_size * aspect
                        ),
                    ),
                ),
            )

    if cmap_nodes is None:
        node_color = None

    node_rings = {
        0: {
            "sizes": None,
            "color_array": node_color,
            "cmap": cmap_nodes,
            "vmin": vmin_nodes,
            "vmax": vmax_nodes,
            "ticks": node_ticks,
            "label": node_colorbar_label,
            "colorbar": show_colorbar,
        }
    }

    _draw_network_with_curved_edges(
        fig=fig,
        ax=ax,
        G=deepcopy(G),
        pos=pos,
        node_rings=node_rings,
        # 'vmin':float or None, 'vmax':float or None, 'label':string or None}}
        node_labels=var_names,
        node_label_size=node_label_size,
        # node_alpha=alpha,
        standard_size=node_size,
        node_aspect=node_aspect,
        node_widths=node_widths,
        fit_labels=fit_labels,
        standard_cmap="OrRd",
        standard_color_nodes=theme_color(None, "node_face"),
        standard_color_links=edge_color,
        # log_sizes=False,
        cmap_links=cmap_edges,
        links_vmin=vmin_edges,
        links_vmax=vmax_edges,
        links_ticks=edge_ticks,
        tick_label_size=tick_label_size,
        # arrowstyle="simple",
        # arrowhead_size=arrowhead_size,
        curved_radius=curved_radius,
        label_fontsize=label_fontsize,
        link_label_fontsize=link_label_fontsize,
        link_colorbar_label=link_colorbar_label,
        # network_lower_bound=network_lower_bound,
        show_colorbar=show_colorbar,
        # label_fraction=label_fraction,
        special_nodes=special_nodes,
        autodep_sig_lags=autodep_sig_lags,
        show_autodependency_lags=show_autodependency_lags,
        self_loops=self_loops,
        self_loop_alpha=loop_alpha,
        self_loop_label_colors=loop_label_colors,
        self_loop_linewidth=(
            0.4 * arrow_linewidth
            if self_loop_linewidth is None
            else self_loop_linewidth
        ),
        transform=transform,
        link_label_style=link_label_style,
        faded_nodes=faded_nodes,
        fade_alpha=fade_alphas(fade_alpha),
        fade_color=fade_color,
        latent_nodes=latent,
        latent_color=latent_color,
    )

    # Convert internal pos dict to node_pos format for reuse
    node_pos_out = {
        "x": np.array([pos[i][0] for i in range(N)]),
        "y": np.array([pos[i][1] for i in range(N)]),
    }

    if save_name is not None:
        pyplot.savefig(save_name, dpi=300)
    else:
        if return_pos:
            return fig, ax, node_pos_out
        return fig, ax


def _reverse_patt(patt):
    """Inverts a link pattern"""

    if patt == "":
        return ""

    left_mark, middle_mark, right_mark = patt[0], patt[1], patt[2]
    if left_mark == "<":
        new_right_mark = ">"
    else:
        new_right_mark = left_mark
    if right_mark == ">":
        new_left_mark = "<"
    else:
        new_left_mark = right_mark

    return new_left_mark + middle_mark + new_right_mark

    # if patt in ['---', 'o--', '--o', 'o-o', '']:
    #     return patt[::-1]
    # elif patt == '<->':
    #     return '<->'
    # elif patt == 'o->':
    #     return '<-o'
    # elif patt == '<-o':
    #     return 'o->'
    # elif patt == '-->':
    #     return '<--'
    # elif patt == '<--':
    #     return '-->'


def _check_matrices(graph, val_matrix, link_width, link_attribute):
    if graph.dtype != "<U3":
        # Transform to new graph data type U3
        old_matrix = np.copy(graph)
        graph = np.zeros(old_matrix.shape, dtype="<U3")
        graph[:] = ""
        for i, j, tau in zip(*np.where(old_matrix)):
            if tau == 0:
                if old_matrix[j, i, 0] == 0:
                    graph[i, j, 0] = "-->"
                    graph[j, i, 0] = "<--"
                else:
                    graph[i, j, 0] = "o-o"
                    graph[j, i, 0] = "o-o"
            else:
                graph[i, j, tau] = "-->"
    if graph.ndim == 4:
        for i, j, taui, tauj in zip(*np.where(graph)):
            if graph[i, j, taui, tauj] not in [
                "---",
                "o--",
                "--o",
                "o-o",
                "o->",
                "<-o",
                "-->",
                "<--",
                "<->",
                "x-o",
                "o-x",
                "x--",
                "--x",
                "x->",
                "<-x",
                "x-x",
                "<-+",
                "+->",
            ]:
                raise ValueError("Invalid graph entry.")
            if graph[i, j, taui, tauj] != _reverse_patt(graph[j, i, tauj, taui]):
                raise ValueError(
                    "graph needs to have consistent entries: "
                    "graph[i, j, taui, tauj] == _reverse_patt(graph[j, i, tauj, taui])"
                )
            if (
                val_matrix is not None
                and val_matrix[i, j, taui, tauj] != val_matrix[j, i, tauj, taui]
            ):
                raise ValueError(
                    "val_matrix needs to have consistent entries: "
                    "val_matrix[i, j, taui, tauj] == val_matrix[j, i, tauj, taui]"
                )
            if (
                link_width is not None
                and link_width[i, j, taui, tauj] != link_width[j, i, tauj, taui]
            ):
                raise ValueError(
                    "link_width needs to have consistent entries: "
                    "link_width[i, j, taui, tauj] == link_width[j, i, tauj, taui]"
                )
            if (
                link_attribute is not None
                and link_attribute[i, j, taui, tauj] != link_attribute[j, i, tauj, taui]
            ):
                raise ValueError(
                    "link_attribute needs to have consistent entries: "
                    "link_attribute[i, j, taui, tauj] == link_attribute[j, i, tauj, taui]"
                )
    else:
        # print(graph[:,:,0])
        # Assert that graph has valid and consistent lag-zero entries
        for i, j, tau in zip(*np.where(graph)):
            if tau == 0:
                if graph[i, j, 0] != _reverse_patt(graph[j, i, 0]):
                    raise ValueError(
                        f"graph needs to have consistent lag-zero links, but "
                        f"graph[{i},{j},0]={graph[i, j, 0]} and graph[{j},{i},0]={graph[j, i, 0]}"
                    )
                for arr_name, arr in (
                    ("val_matrix", val_matrix),
                    ("link_width", link_width),
                    ("link_attribute", link_attribute),
                ):
                    if arr is not None and arr[i, j, 0] != arr[j, i, 0]:
                        raise ValueError(_lag0_asymmetry_message(arr_name, arr, i, j))

            if graph[i, j, tau] not in [
                "---",
                "o--",
                "--o",
                "o-o",
                "o->",
                "<-o",
                "-->",
                "<--",
                "<->",
                "x-o",
                "o-x",
                "x--",
                "--x",
                "x->",
                "<-x",
                "x-x",
                "<-+",
                "+->",
            ]:
                raise ValueError("Invalid graph entry.")

    if val_matrix is None:
        # if graph.ndim == 4:
        #     val_matrix = (graph != "").astype("int")
        # else:
        val_matrix = (graph != "").astype("int")

    if link_width is not None and not np.all(link_width >= 0.0):
        raise ValueError("link_width must be non-negative")

    return graph, val_matrix, link_width, link_attribute


def _squeeze_lags(graph):
    """Drop singleton lag axes, keeping the two variable axes even when N = 1."""
    graph = np.asarray(graph)
    extra = tuple(ax for ax in range(2, graph.ndim) if graph.shape[ax] == 1)
    return graph.squeeze(axis=extra) if extra else graph


def _barycenter_order(graph, max_iter=10):
    """Compute variable ordering that minimizes edge crossings (barycenter heuristic)."""
    graph_bool = graph.astype(bool) if graph.dtype != bool else graph
    if graph_bool.ndim == 2:
        # (N, N, 1) graphs arrive squeezed to (N, N).
        graph_bool = graph_bool[:, :, None]
    elif graph_bool.ndim == 4:
        # Aux graphs (N, N, tau, tau): only adjacency matters here.
        graph_bool = graph_bool.any(axis=3)
    N = graph_bool.shape[0]

    # Build undirected neighbor adjacency (i connects to j if any lag has an edge)
    adj = np.zeros((N, N), dtype=bool)
    for tau in range(graph_bool.shape[2]):
        layer = graph_bool[:, :, tau]
        adj |= layer
        if tau > 0:
            adj |= layer.T
    np.fill_diagonal(adj, False)

    order = list(range(N))
    for _ in range(max_iter):
        pos = {v: i for i, v in enumerate(order)}
        bary = []
        for v in range(N):
            neighbors = np.where(adj[v])[0]
            if len(neighbors) > 0:
                bary.append((v, np.mean([pos[n] for n in neighbors])))
            else:
                bary.append((v, pos[v]))
        new_order = [v for v, _ in sorted(bary, key=lambda x: x[1])]
        if new_order == order:
            break
        order = new_order
    return order


def plot_time_series_graph(
    graph,
    val_matrix=None,
    var_names=None,
    fig_ax=None,
    figsize=None,
    link_colorbar_label="MCI",
    save_name=None,
    link_width=None,
    link_attribute=None,
    arrow_linewidth=4,
    vmin_edges=-1,
    vmax_edges=1.0,
    edge_ticks=0.4,
    cmap_edges="auto",
    order="auto",
    node_size=0.1,
    node_aspect=None,
    # arrowhead_size=20,
    curved_radius=0.2,
    label_fontsize=10,
    node_label_size=10,
    link_label_fontsize=6,
    tick_label_size=6,
    alpha=1.0,
    inner_edge_style="dashed",
    link_matrix=None,
    special_nodes=None,
    node_classification=None,
    # aux_graph=None,
    edge_color=None,
    standard_color_nodes=None,
    lag_array=None,
    title=None,
    title_pad=None,
):
    """Creates a time series graph.

    The time series graph's links are colored by
    val_matrix.

    Parameters
    ----------
    graph : string or bool array-like
        Either string matrix providing graph or bool array providing only adjacencies
        Either of shape (N, N, tau_max + 1) or as auxiliary graph of dims
        (N, N, tau_max+1, tau_max+1) describing auxADMG.
    val_matrix : array_like, optional (default: None)
        Matrix of same shape as graph containing test statistic values.
        If None, links are drawn without a colormap.
    var_names : list, optional (default: None)
        List of variable names. If None, range(N) is used.
    fig_ax : tuple of figure and axis object, optional (default: None)
        Figure and axes instance. If None they are created.
    figsize : tuple, optional (default: None)
        Size of figure.
    save_name : str, optional (default: None)
        Name of figure file to save figure (at 300 dpi). If given, the figure
        is saved and nothing is returned; if None, ``(fig, ax)`` is returned.
    link_colorbar_label : str, optional (default: 'MCI')
        Test statistic label.
    link_width : array-like, optional (default: None)
        Array of val_matrix.shape specifying relative link width with maximum
        given by arrow_linewidth. If None, all links have same width.
    link_attribute : array-like, optional (default: None)
        Array of graph.shape specifying specific in drawing the graph
    order : list or str, optional (default: 'auto')
        Order of variables from top to bottom. ``'auto'`` uses the barycenter
        heuristic to minimize edge crossings. Pass a list of indices for
        manual ordering.
    arrow_linewidth : float, optional (default: 4)
        Linewidth.
    vmin_edges : float, optional (default: -1)
        Link colorbar scale lower bound.
    vmax_edges : float, optional (default: 1.0)
        Link colorbar scale upper bound.
    edge_ticks : float, optional (default: 0.4)
        Link tick mark interval.
    cmap_edges : str or Colormap, optional
        Colormap for links. Default ``'auto'``: the theme's diverging map
        (``'RdBu_r'`` in the light theme).
    node_size : float, optional (default: 0.1)
        Node size.
    node_aspect : float, optional (default: None)
        Ratio between the height and width of the variable nodes.
    lag_array : array-like, optional (default: None)
        Array of actual lag values for column labels. If None, uses
        sequential integers 0, 1, ..., tau_max.
    curved_radius : float, optional (default: 0.2)
        Curvature of links. Passed on to FancyArrowPatch object.
    label_fontsize : int, optional (default: 10)
        Fontsize of colorbar labels.
    alpha : float, optional (default: 1.0)
        Opacity.
    node_label_size : int, optional (default: 10)
        Fontsize of node (variable) labels.
    link_label_fontsize : int, optional (default: 6)
        Fontsize of lag labels on edges.
    tick_label_size : int, optional (default: 6)
        Fontsize of tick labels.
    edge_color : str, optional
        Color for edges/links when no colormap is active (i.e., when
        ``val_matrix`` is *None*). Also sets the node ring colour.
        Default: the theme's foreground (black in the light theme).
    standard_color_nodes : str, optional
        Fill color for nodes not listed in special_nodes. Default: the
        theme's node fill (lightgrey in the light theme).
    title : str, optional (default: None)
        Axes title.
    title_pad : float, optional (default: None)
        Distance in points between the lag-label row (``t``, ``t-1``, …)
        and the title. Defaults to Matplotlib's ``axes.titlepad``. The lag
        labels are top x tick labels, so the title, and a title set later
        with ``ax.set_title``, is placed above them.
    inner_edge_style : string, optional (default: 'dashed')
        Currently unused; accepted for compatibility with tigramite.
    link_matrix : None
        Deprecated; passing anything other than None raises ``ValueError``.
        Use ``graph`` instead.
    special_nodes : dict, optional (default: None)
        Dictionary of format {(i, -tau): 'blue', ...} to color special nodes.
    node_classification : dict or None (default: None)
        Dictionary of format ``{i: 'space_context', ...}`` to classify
        nodes into system, context, or dummy nodes. Keys are from
        ``{0, ..., N-1}``. Values are ``"system"``, ``"time_context"``,
        ``"space_context"``, ``"time_dummy"``, or ``"space_dummy"``.
        Space contexts and dummy nodes are shown as a single node.
        If None, all nodes are treated as system nodes.

    Returns
    -------
    fig, ax : matplotlib Figure and Axes
        Returned when save_name is None; None when save_name is given.
    """

    if link_matrix is not None:
        raise ValueError(
            "link_matrix is deprecated and replaced by graph array"
            " which is now returned by all methods."
        )

    if fig_ax is None:
        fig = pyplot.figure(figsize=figsize)
        ax = fig.add_subplot(111, frame_on=False)
    else:
        fig, ax = fig_ax

    cmap_edges = theme_cmap(cmap_edges, "diverging_cmap")
    if val_matrix is None:
        no_coloring = True
        cmap_edges = None
    else:
        no_coloring = False

    # Save original graph before string conversion for barycenter ordering
    graph_orig = np.copy(_squeeze_lags(graph))

    graph, val_matrix, link_width, link_attribute = _check_matrices(
        graph, val_matrix, link_width, link_attribute
    )

    if graph.ndim == 4:
        N, N, dummy, _ = graph.shape
        tau_max = dummy - 1
        max_lag = tau_max + 1
    else:
        N, N, dummy = graph.shape
        tau_max = dummy - 1
        max_lag = tau_max + 1
    _check_var_names(var_names, N)
    if np.count_nonzero(graph == "") == graph.size:
        if N > 1 and graph.ndim == 4:
            graph[0, 1, 0, 0] = "---"
        elif N > 1:
            graph[0, 1, 0] = "---"
        no_links = True
    else:
        no_links = False

    if var_names is None:
        var_names = range(N)

    if order is None or order == "auto":
        order = _barycenter_order(graph_orig)

    if set(order) != set(range(N)):
        raise ValueError("order must be a permutation of range(N)")

    def translate(row, lag):
        return row * max_lag + lag

    # Define graph links by absolute maximum (positive or negative like for
    # partial correlation)
    tsg = np.zeros((N * max_lag, N * max_lag))
    tsg_val = np.zeros((N * max_lag, N * max_lag))
    tsg_width = np.zeros((N * max_lag, N * max_lag))
    tsg_style = np.zeros((N * max_lag, N * max_lag), dtype=graph.dtype)
    if link_attribute is not None:
        tsg_attr = np.zeros((N * max_lag, N * max_lag), dtype=link_attribute.dtype)

    if graph.ndim == 4:
        # 4-dimensional graphs represent the finite-time window projection of stationary 3-d graphs
        # They are internally created in some classes
        # Only draw link in one direction
        for i, j, taui, tauj in np.column_stack(np.where(graph)):
            tau = taui - tauj
            # if tau <= 0 and j <= i:
            if translate(i, max_lag - 1 - taui) >= translate(j, max_lag - 1 - tauj):
                continue
            # print(max_lag, (i, -taui), (j, -tauj), aux_graph[i, j, taui, tauj])
            # print(translate(i, max_lag - 1 - taui), translate(j, max_lag-1-tauj))
            tsg[translate(i, max_lag - 1 - taui), translate(j, max_lag - 1 - tauj)] = (
                1.0
            )
            tsg_val[
                translate(i, max_lag - 1 - taui), translate(j, max_lag - 1 - tauj)
            ] = val_matrix[i, j, taui, tauj]
            tsg_style[
                translate(i, max_lag - 1 - taui), translate(j, max_lag - 1 - tauj)
            ] = graph[i, j, taui, tauj]
            if link_width is not None:
                tsg_width[
                    translate(i, max_lag - 1 - taui), translate(j, max_lag - 1 - tauj)
                ] = (link_width[i, j, taui, tauj] / link_width.max() * arrow_linewidth)
            if link_attribute is not None:
                tsg_attr[
                    translate(i, max_lag - 1 - taui), translate(j, max_lag - 1 - tauj)
                ] = link_attribute[
                    i, j, taui, tauj
                ]  # 'spurious'
        # print(tsg_style)

    else:
        # Only draw link in one direction
        # Remove lower triangle
        link_matrix_tsg = np.copy(graph)
        link_matrix_tsg[:, :, 0] = np.triu(graph[:, :, 0])

        for i, j, tau in np.column_stack(np.where(link_matrix_tsg)):
            for t in range(max_lag):
                if (
                    0 <= translate(i, t - tau)
                    and translate(i, t - tau) % max_lag <= translate(j, t) % max_lag
                ):
                    tsg[translate(i, t - tau), translate(j, t)] = (
                        1.0  # val_matrix[i, j, tau]
                    )
                    tsg_val[translate(i, t - tau), translate(j, t)] = val_matrix[
                        i, j, tau
                    ]
                    tsg_style[translate(i, t - tau), translate(j, t)] = graph[i, j, tau]
                    if link_width is not None:
                        tsg_width[translate(i, t - tau), translate(j, t)] = (
                            link_width[i, j, tau] / link_width.max() * arrow_linewidth
                        )
                    if link_attribute is not None:
                        tsg_attr[translate(i, t - tau), translate(j, t)] = (
                            link_attribute[i, j, tau]
                        )

    G = nx.DiGraph(tsg)

    if special_nodes is not None:
        special_nodes_tsg = {}
        for node in special_nodes:
            i, tau = node
            if tau >= -tau_max:
                special_nodes_tsg[translate(i, max_lag - 1 + tau)] = special_nodes[node]

        special_nodes = special_nodes_tsg

    if node_classification is None:
        node_classification = {i: "system" for i in range(N)}
    node_classification_tsg = {}
    for node in node_classification:
        for tau in range(max_lag):
            if tau == 0:
                suffix = "_first"
            elif tau == max_lag - 1:
                suffix = "_last"
            else:
                suffix = "_middle"
            node_classification_tsg[translate(node, tau)] = (
                node_classification[node] + suffix
            )

    # node_color = np.zeros(N)
    # list of all strengths for color map
    all_strengths = []
    # Add attributes, contemporaneous and lagged links are handled separately
    for u, v, dic in G.edges(data=True):
        dic["no_links"] = no_links
        if u != v:
            # tau = np.abs((u - v) % max_lag)
            # Determine neighbors in TSG
            i = u // max_lag
            taui = -(max_lag - 1 - (u % max_lag))
            j = v // max_lag
            tauj = -(max_lag - 1 - (v % max_lag))

            if np.abs(i - j) <= 1 and np.abs(tauj - taui) <= 1:
                edge_location = "inner"
                dic["inner_edge"] = True
                dic["outer_edge"] = False
            else:
                edge_location = "outer"
                dic["inner_edge"] = False
                dic["outer_edge"] = True

            dic[f"{edge_location}_edge_type"] = tsg_style[u, v]

            dic[f"{edge_location}_edge_alpha"] = alpha

            if link_width is None:
                # fraction of nonzero values
                dic[f"{edge_location}_edge_width"] = arrow_linewidth
            else:
                dic[f"{edge_location}_edge_width"] = tsg_width[u, v]

            if link_attribute is None:
                dic[f"{edge_location}_edge_attribute"] = None
            else:
                dic[f"{edge_location}_edge_attribute"] = tsg_attr[u, v]

            # value at argmax of average
            if no_coloring:
                dic[f"{edge_location}_edge_color"] = None
            else:
                dic[f"{edge_location}_edge_color"] = tsg_val[u, v]

            all_strengths.append(dic[f"{edge_location}_edge_color"])
            dic["label"] = None

    # If no links are present, set value to zero
    if len(all_strengths) == 0:
        all_strengths = [0.0]

    posarray = np.zeros((N * max_lag, 2))
    for i in range(N * max_lag):
        posarray[i] = np.array([(i % max_lag), (1.0 - i // max_lag)])

    pos_tmp = {}
    for i in range(N * max_lag):
        # for n in range(N):
        #     for tau in range(max_lag):
        #         i = n*N + tau
        pos_tmp[i] = np.array(
            [
                ((i % max_lag) - posarray.min(axis=0)[0])
                / (posarray.max(axis=0)[0] - posarray.min(axis=0)[0]),
                ((1.0 - i // max_lag) - posarray.min(axis=0)[1])
                / (posarray.max(axis=0)[1] - posarray.min(axis=0)[1]),
            ]
        )
        pos_tmp[i][np.isnan(pos_tmp[i])] = 0.0

    # ``order`` lists variables top to bottom; ``row_of[v]`` is the row of v.
    row_of = {v: r for r, v in enumerate(order)}
    pos = {}
    for n in range(N):
        for tau in range(max_lag):
            pos[n * max_lag + tau] = pos_tmp[row_of[n] * max_lag + tau]

    node_rings = {
        0: {
            "sizes": None,
            "color_array": None,
            "label": "",
            "colorbar": False,
        }
    }

    node_labels = ["" for i in range(N * max_lag)]

    if graph.ndim == 4 and val_matrix is None:
        show_colorbar = False
    else:
        show_colorbar = True

    _draw_network_with_curved_edges(
        fig=fig,
        ax=ax,
        G=deepcopy(G),
        pos=pos,
        node_rings=node_rings,
        node_labels=node_labels,
        node_label_size=node_label_size,
        standard_size=node_size,
        node_aspect=node_aspect,
        standard_cmap="OrRd",
        standard_color_nodes=standard_color_nodes,
        standard_color_links=edge_color,
        cmap_links=cmap_edges,
        links_vmin=vmin_edges,
        links_vmax=vmax_edges,
        links_ticks=edge_ticks,
        link_label_fontsize=link_label_fontsize,
        curved_radius=curved_radius,
        label_fontsize=label_fontsize,
        tick_label_size=tick_label_size,
        link_colorbar_label=link_colorbar_label,
        inner_edge_curved=False,
        special_nodes=special_nodes,
        show_colorbar=show_colorbar,
        node_classification=node_classification_tsg,
        max_lag=max_lag,
    )

    for i in range(N):
        trans = transforms.blended_transform_factory(ax.transAxes, ax.transData)
        ax.text(
            0.0,
            pos[order[i] * max_lag][1],
            f"{var_names[order[i]]}",
            fontsize=node_label_size,
            horizontalalignment="right",
            verticalalignment="center",
            transform=trans,
        )

    # Column (lag) labels are top x tick labels rather than free text, so
    # Matplotlib places any axes title above them, including a title set
    # later with ``ax.set_title``.
    col_x, col_labels = [], []
    for tau in np.arange(max_lag - 1, -1, -1):
        lag_val = max_lag - tau - 1
        if tau == max_lag - 1:
            label = r"$t$"
        elif lag_array is not None:
            label = rf"$t-{lag_array[lag_val]}$"
        else:
            label = rf"$t-{lag_val}$"
        col_x.append(pos[tau][0])
        col_labels.append(label)
    xlim = ax.get_xlim()
    ax.xaxis.tick_top()
    ax.set_xticks(col_x, col_labels)
    ax.set_xlim(xlim)
    ax.tick_params(
        axis="x",
        which="both",
        length=0,
        pad=2,
        labelsize=int(label_fontsize * 0.8),
        top=True,
        labeltop=True,
        bottom=False,
        labelbottom=False,
    )

    if title is not None:
        if title_pad is None:
            ax.set_title(title, fontsize=label_fontsize)
        else:
            ax.set_title(title, fontsize=label_fontsize, pad=title_pad)

    if save_name is not None:
        pyplot.savefig(save_name, dpi=300)
    else:
        return fig, ax


# ---------- lag function matrix plots ----------


def _make_nice_axes(ax, where=None, skip=1, color=None):
    """Makes nice axes."""
    if where is None:
        where = ["left", "bottom"]
    if color is None:
        fg = theme_color(None, "foreground")
        color = {"left": fg, "right": fg, "bottom": fg, "top": fg}

    if isinstance(skip, int):
        skip_x = skip_y = skip
    else:
        skip_x = skip[0]
        skip_y = skip[1]

    for loc, spine in ax.spines.items():
        if loc in where:
            spine.set_position(("outward", 5))
            spine.set_color(color[loc])
            if loc in ("left", "right"):
                pyplot.setp(ax.get_yticklines(), color=color[loc])
                pyplot.setp(ax.get_yticklabels(), color=color[loc])
            if loc in ("top", "bottom"):
                pyplot.setp(ax.get_xticklines(), color=color[loc])
        elif loc in [
            item for item in ["left", "bottom", "right", "top"] if item not in where
        ]:
            spine.set_color("none")
        else:
            raise ValueError(f"unknown spine location: {loc}")

    if "top" in where and "bottom" not in where:
        ax.xaxis.set_ticks_position("top")
        if skip_x > 1:
            ax.set_xticks(ax.get_xticks()[::skip_x])
    elif "bottom" in where:
        ax.xaxis.set_ticks_position("bottom")
        if skip_x > 1:
            ax.set_xticks(ax.get_xticks()[::skip_x])
    else:
        ax.xaxis.set_ticks_position("none")
        ax.xaxis.set_ticklabels([])
    if "right" in where and "left" not in where:
        ax.yaxis.set_ticks_position("right")
        if skip_y > 1:
            ax.set_yticks(ax.get_yticks()[::skip_y])
    elif "left" in where:
        ax.yaxis.set_ticks_position("left")
        if skip_y > 1:
            ax.set_yticks(ax.get_yticks()[::skip_y])
    else:
        ax.yaxis.set_ticks_position("none")
        ax.yaxis.set_ticklabels([])

    ax.patch.set_alpha(0.0)


class setup_matrix:
    """Create matrix of lag function panels.

    Parameters
    ----------
    N : int
        Number of variables.
    tau_max : int
        Maximum time lag.
    var_names : list, optional
        Variable names.
    figsize : tuple, optional
        Figure size.
    minimum : float, optional (default: -1.)
        Lower y-axis limit.
    maximum : float, optional (default: 1.)
        Upper y-axis limit.
    label_space_left : float, optional (default: 0.1)
        Fraction of horizontal figure space for left labels.
    label_space_top : float, optional (default: 0.05)
        Fraction of vertical figure space for top labels.
    legend_width : float, optional (default: 0.15)
        Fraction of horizontal figure space for legend.
    x_base : float, optional (default: 1.)
        x-tick interval.
    y_base : float, optional (default: .4)
        y-tick interval.
    plot_gridlines : bool, optional (default: False)
        Whether to show a grid.
    lag_units : str, optional (default: '')
        Units for lag axis label.
    lag_array : array, optional
        Custom lag labels.
    label_fontsize : int, optional (default: 10)
        Fontsize for variable labels.
    """

    def __init__(
        self,
        N,
        tau_max,
        var_names=None,
        figsize=None,
        minimum=-1,
        maximum=1,
        label_space_left=0.1,
        label_space_top=0.05,
        legend_width=0.15,
        legend_fontsize=10,
        x_base=1.0,
        y_base=0.5,
        tick_label_size=6,
        plot_gridlines=False,
        lag_units="",
        lag_array=None,
        label_fontsize=10,
        row_title=None,
        col_title=None,
        legend_loc="right",
        row_label_rotation=0,
        row_label_lines=1,
        lag_label_suffix="",
    ):
        self.tau_max = tau_max
        self.legend_loc = legend_loc
        self.labels = []
        self.lag_units = lag_units
        #: Text after "lag tau" on the x axis (e.g. " of the cause").
        self.lag_label_suffix = lag_label_suffix
        self.lag_array = lag_array
        self.x_base = 1 if x_base is None else x_base
        if lag_array is not None and not (
            float(self.x_base).is_integer() and self.x_base >= 1
        ):
            # With lag_array the ticks are lag indices: only a whole-number step
            # keeps one label per tick.
            raise ValueError(
                f"x_base must be a positive whole number when lag_array is given, "
                f"got {self.x_base!r}."
            )
        self.legend_width = legend_width
        self.legend_fontsize = legend_fontsize
        self.label_space_left = label_space_left
        self.label_space_top = label_space_top
        self.label_fontsize = label_fontsize

        self.fig = pyplot.figure(figsize=figsize)
        self.axes_dict = {}
        fig_w, fig_h = self.fig.get_size_inches()
        if row_title is not None:
            self.fig.text(
                0.05 / fig_w,
                0.5,
                row_title,
                rotation=90,
                fontsize=label_fontsize,
                ha="left",
                va="center",
            )
        if col_title is not None:
            self.fig.text(
                0.55,
                1 - 0.05 / fig_h,
                col_title,
                fontsize=label_fontsize,
                ha="center",
                va="top",
            )

        if var_names is None:
            var_names = range(N)

        plot_index = 1
        for i in range(N):
            for j in range(N):
                self.axes_dict[(i, j)] = self.fig.add_subplot(N, N, plot_index)
                if j == 0:
                    trans = transforms.blended_transform_factory(
                        self.fig.transFigure, self.axes_dict[(i, j)].transAxes
                    )
                    self.axes_dict[(i, j)].text(
                        (
                            0.01
                            if row_title is None
                            else (
                                0.33
                                + (
                                    0.09 * row_label_lines + 0.06
                                    if row_label_rotation
                                    else 0.0
                                )
                            )
                            / fig_w
                        ),
                        0.5,
                        f"{var_names[i]}",
                        fontsize=label_fontsize,
                        horizontalalignment=(
                            "center" if row_label_rotation else "left"
                        ),
                        verticalalignment="center",
                        rotation=row_label_rotation,
                        transform=trans,
                    )
                if i == 0 and col_title is None:
                    trans = transforms.blended_transform_factory(
                        self.axes_dict[(i, j)].transAxes, self.fig.transFigure
                    )
                    self.axes_dict[(i, j)].text(
                        0.5,
                        0.99,
                        rf"${{\to}}$ {var_names[j]}",
                        fontsize=label_fontsize,
                        horizontalalignment="center",
                        verticalalignment="top",
                        transform=trans,
                    )
                elif i == 0:
                    # Bottom-anchored just above the panel, so multi-line
                    # (wrapped) names grow upwards, away from the plots.
                    self.axes_dict[(i, j)].text(
                        0.5,
                        1.12,
                        rf"${{\to}}$ {var_names[j]}",
                        fontsize=label_fontsize,
                        horizontalalignment="center",
                        verticalalignment="bottom",
                        transform=self.axes_dict[(i, j)].transAxes,
                    )

                _make_nice_axes(
                    self.axes_dict[(i, j)], where=["left", "bottom"], skip=(1, 1)
                )
                if x_base is not None:
                    self.axes_dict[(i, j)].xaxis.set_major_locator(
                        ticker.FixedLocator(np.arange(0, self.tau_max + 1, x_base))
                    )
                    if x_base / 2.0 % 1 == 0:
                        self.axes_dict[(i, j)].xaxis.set_minor_locator(
                            ticker.FixedLocator(
                                np.arange(0, self.tau_max + 1, x_base / 2.0)
                            )
                        )
                if y_base is not None:
                    self.axes_dict[(i, j)].yaxis.set_major_locator(
                        ticker.FixedLocator(
                            np.arange(
                                _myround(minimum, y_base, "down"),
                                _myround(maximum, y_base, "up") + y_base,
                                y_base,
                            )
                        )
                    )
                    self.axes_dict[(i, j)].yaxis.set_minor_locator(
                        ticker.FixedLocator(
                            np.arange(
                                _myround(minimum, y_base, "down"),
                                _myround(maximum, y_base, "up") + y_base,
                                y_base / 2.0,
                            )
                        )
                    )
                    self.axes_dict[(i, j)].set_ylim(
                        _myround(minimum, y_base, "down"),
                        _myround(maximum, y_base, "up"),
                    )
                if j != 0:
                    self.axes_dict[(i, j)].get_yaxis().set_ticklabels([])
                self.axes_dict[(i, j)].set_xlim(0, self.tau_max)
                if plot_gridlines:
                    self.axes_dict[(i, j)].grid(
                        True,
                        which="major",
                        color=theme_color(None, "foreground"),
                        linestyle="dotted",
                        dashes=(1, 1),
                        linewidth=0.05,
                        zorder=-5,
                    )
                self.axes_dict[(i, j)].tick_params(
                    axis="both", which="major", labelsize=tick_label_size
                )
                self.axes_dict[(i, j)].tick_params(
                    axis="both", which="minor", labelsize=tick_label_size
                )
                plot_index += 1

    def add_lagfuncs(
        self,
        val_matrix,
        sig_thres=None,
        conf_matrix=None,
        color=None,
        label=None,
        two_sided_thres=True,
        marker=".",
        markersize=5,
        alpha=1.0,
    ):
        """Add lag function plot from val_matrix array.

        Parameters
        ----------
        val_matrix : array_like
            Matrix of shape (N, N, tau_max+1) containing test statistic values.
        sig_thres : array-like, optional
            Significance thresholds of same shape as val_matrix.
        conf_matrix : array-like, optional
            Confidence bounds of shape (N, N, tau_max+1, 2).
        color : str, optional
            Line color; default: the theme's foreground (black in the light
            theme).
        label : str, optional
            Test statistic label.
        two_sided_thres : bool, optional (default: True)
            Whether to draw sig_thres for pos. and neg. values.
        marker : str, optional (default: '.')
            Marker symbol.
        markersize : int, optional (default: 5)
            Marker size.
        alpha : float, optional (default: 1.)
            Opacity.
        """
        color = theme_color(color, "foreground")
        if label is not None:
            self.labels.append((label, color, marker, markersize, alpha))

        for ij in list(self.axes_dict):
            i = ij[0]
            j = ij[1]
            maskedres = np.copy(val_matrix[i, j, 0:])
            self.axes_dict[(i, j)].plot(
                range(0, self.tau_max + 1),
                maskedres,
                linestyle="",
                color=color,
                marker=marker,
                markersize=markersize,
                alpha=alpha,
                clip_on=False,
            )
            if conf_matrix is not None:
                maskedconfres = np.copy(conf_matrix[i, j, 0:])
                self.axes_dict[(i, j)].plot(
                    range(0, self.tau_max + 1),
                    maskedconfres[:, 0],
                    linestyle="",
                    color=color,
                    marker="_",
                    markersize=markersize - 2,
                    alpha=alpha,
                    clip_on=False,
                )
                self.axes_dict[(i, j)].plot(
                    range(0, self.tau_max + 1),
                    maskedconfres[:, 1],
                    linestyle="",
                    color=color,
                    marker="_",
                    markersize=markersize - 2,
                    alpha=alpha,
                    clip_on=False,
                )

            self.axes_dict[(i, j)].plot(
                range(0, self.tau_max + 1),
                np.zeros(self.tau_max + 1 - 0),
                color=theme_color(None, "foreground"),
                linestyle="dotted",
                linewidth=0.1,
            )

            if sig_thres is not None:
                maskedsigres = sig_thres[i, j, 0:]
                self.axes_dict[(i, j)].plot(
                    range(0, self.tau_max + 1),
                    maskedsigres,
                    color=color,
                    linestyle="solid",
                    linewidth=0.1,
                    alpha=alpha,
                )
                if two_sided_thres:
                    self.axes_dict[(i, j)].plot(
                        range(0, self.tau_max + 1),
                        -sig_thres[i, j, 0:],
                        color=color,
                        linestyle="solid",
                        linewidth=0.1,
                        alpha=alpha,
                    )

    def _lag_label(self):
        units = f" [{self.lag_units}]" if self.lag_units else ""
        return f"lag $\\tau${self.lag_label_suffix}{units}"

    def savefig(self, name=None, dpi=None):
        """Save matrix figure.

        Parameters
        ----------
        name : str, optional
            File name. If None, figure is shown in window.
        dpi : float, optional
            Resolution of the saved file; ``None`` uses ``rcParams["savefig.dpi"]``.
        """
        if len(self.labels) > 0:
            axlegend = self.fig.add_subplot(111, frameon=False)
            axlegend.spines["left"].set_color("none")
            axlegend.spines["right"].set_color("none")
            axlegend.spines["bottom"].set_color("none")
            axlegend.spines["top"].set_color("none")
            axlegend.set_xticks([])
            axlegend.set_yticks([])

            for item in self.labels:
                label, color, marker_, markersize_, alpha_ = item
                axlegend.plot(
                    [],
                    [],
                    linestyle="",
                    color=color,
                    marker=marker_,
                    markersize=markersize_,
                    label=label,
                    alpha=alpha_,
                )
            if self.legend_loc == "bottom":
                fig_w, fig_h = self.fig.get_size_inches()
                handles, texts = axlegend.get_legend_handles_labels()
                texts = texts or [""]
                # As many entries per row as fit the width; extra rows push
                # the grid up.
                char_in = 0.0075 * self.legend_fontsize
                entry_in = max(char_in * len(s) for s in texts) + 0.45
                ncol = max(1, min(len(texts), int(0.96 * fig_w // entry_in)))
                extra = (-(-len(texts) // ncol) - 1) * 0.022 * self.legend_fontsize
                self.fig.legend(
                    handles,
                    texts,
                    loc="lower center",
                    ncol=ncol,
                    bbox_to_anchor=(0.5, 0.0),
                    fontsize=self.legend_fontsize,
                    frameon=False,
                )
                self.fig.subplots_adjust(
                    left=self.label_space_left,
                    right=0.98,
                    top=1.0 - self.label_space_top,
                    bottom=(0.95 + extra) / fig_h,
                    hspace=0.35,
                    wspace=0.35,
                )
                pyplot.figtext(
                    0.55,
                    (0.4 + extra) / fig_h,
                    self._lag_label(),
                    horizontalalignment="center",
                    fontsize=self.label_fontsize,
                )
            else:
                axlegend.legend(
                    loc="upper left",
                    ncol=1,
                    bbox_to_anchor=(1.05, 0.0, 0.1, 1.0),
                    borderaxespad=0,
                    fontsize=self.legend_fontsize,
                ).draw_frame(False)

                self.fig.subplots_adjust(
                    left=self.label_space_left,
                    right=1.0 - self.legend_width,
                    top=1.0 - self.label_space_top,
                    hspace=0.35,
                    wspace=0.35,
                )
                pyplot.figtext(
                    0.5,
                    0.01,
                    self._lag_label(),
                    horizontalalignment="center",
                    fontsize=self.label_fontsize,
                )
        else:
            self.fig.subplots_adjust(
                left=self.label_space_left,
                right=0.95,
                top=1.0 - self.label_space_top,
                hspace=0.35,
                wspace=0.35,
            )
            pyplot.figtext(
                0.55,
                0.01,
                self._lag_label(),
                horizontalalignment="center",
                fontsize=self.label_fontsize,
            )

        if self.lag_array is not None:
            assert self.lag_array.shape == np.arange(self.tau_max + 1).shape
            for ij in list(self.axes_dict):
                i = ij[0]
                j = ij[1]
                self.axes_dict[(i, j)].set_xticklabels(
                    self.lag_array[:: int(self.x_base)]
                )

        if name is not None:
            kwargs = {} if dpi is None else {"dpi": dpi}
            self.fig.savefig(name, **kwargs)
        else:
            return self.fig, self.axes_dict


def _wrap(name, width):
    """Break ``name`` into lines of at most ``width`` characters, after
    ``_``, ``-``, ``.`` or spaces where possible."""
    tokens = re.findall(r"[^_\-. ]+[_\-. ]?|[_\-. ]", name)
    lines, cur = [], ""
    for tok in tokens:
        while len(tok.rstrip("_-. ")) > width:  # one long word: hard split
            if cur:
                lines.append(cur)
                cur = ""
            lines.append(tok[:width])
            tok = tok[width:]
        if cur and len(cur) + len(tok.rstrip("_-. ")) > width:
            lines.append(cur)
            cur = ""
        cur += tok
    if cur:
        lines.append(cur)
    return "\n".join(line.rstrip() for line in lines)


def lag_grid_layout(var_names, figsize, wrap_labels=None):
    """``setup_matrix`` arguments for a readable lag-function grid.

    Rows are labelled "causes", columns "targets at time t", the x axis
    "lag tau of the cause", and the legend sits in one row under the grid.
    Names are wrapped at ``wrap_labels`` characters if given; row names longer
    than 4 characters are drawn vertically. Margins are in inches, so they do
    not grow with the figure.
    """
    if wrap_labels is not None and (
        isinstance(wrap_labels, bool)
        or not isinstance(wrap_labels, (int, np.integer))
        or wrap_labels < 1
    ):
        raise ValueError(
            f"wrap_labels must be a positive integer, got {wrap_labels!r}."
        )
    if figsize is None:
        figsize = tuple(pyplot.rcParams["figure.figsize"])
    names = [_wrap(str(n), wrap_labels) if wrap_labels else str(n) for n in var_names]
    longest = max(len(line) for n in names for line in n.split("\n"))
    n_lines = max(n.count("\n") + 1 for n in names)
    rotate = longest > 4
    return dict(
        var_names=names,
        # row title + row names + y tick labels
        label_space_left=(
            0.33 + (0.18 * n_lines + 0.1 if rotate else 0.09 * longest + 0.05) + 0.32
        )
        / figsize[0],
        label_space_top=(0.45 + 0.2 * n_lines) / figsize[1],
        row_title="causes",
        col_title="targets at time t",
        legend_loc="bottom",
        row_label_rotation=90 if rotate else 0,
        row_label_lines=n_lines,
        lag_label_suffix=" of the cause",
        figsize=figsize,
    )


def plot_lagfuncs(
    val_matrix, name=None, setup_args=None, add_lagfunc_args=None, dpi=None
):
    """Wrapper to plot lag functions.

    Parameters
    ----------
    val_matrix : array_like
        Matrix of shape (N, N, tau_max+1) containing test statistic values.
    name : str, optional
        File name. If None, figure is shown in window.
    setup_args : dict, optional
        Arguments for setup_matrix.
    add_lagfunc_args : dict, optional
        Arguments for add_lagfuncs.
    dpi : float, optional
        Resolution of the saved file when ``name`` is given; ``None`` uses
        ``rcParams["savefig.dpi"]``.

    Returns
    -------
    matrix : setup_matrix
        The matrix object (has .fig attribute).
    """
    if setup_args is None:
        setup_args = {}
    if add_lagfunc_args is None:
        add_lagfunc_args = {}

    if np.ndim(val_matrix) != 3:
        raise ValueError(
            f"val_matrix must have shape (N, N, tau_max + 1), got "
            f"shape {np.shape(val_matrix)}"
        )
    N, N, tau_max_plusone = val_matrix.shape
    tau_max = tau_max_plusone - 1

    matrix = setup_matrix(N=N, tau_max=tau_max, **setup_args)
    matrix.add_lagfuncs(val_matrix=val_matrix, **add_lagfunc_args)
    matrix.savefig(name=name, dpi=dpi)

    return matrix
