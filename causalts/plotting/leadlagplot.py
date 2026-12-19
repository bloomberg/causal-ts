# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Plots for per-edge delays: delay trajectories and calendar phase links."""

from __future__ import annotations

import warnings

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cbook

from ._theme import style_colorbar, theme_color, tweak

__all__ = [
    "phase_links_from_lags",
    "phase_links_from_table",
    "plot_lag_path",
    "plot_lag_probability",
    "plot_phase_links",
]

_MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct"]
_MONTHS += ["Nov", "Dec"]


def phase_links_from_lags(
    delays, period: int = 12, start: int = 0, indexed_by: str = "effect"
) -> np.ndarray:
    """Count source-phase to target-phase links from a delay path.

    Parameters
    ----------
    delays : array-like, shape (T,)
        Delay per time step (negative or NaN means undefined).
    period : int
        Number of phases (12 for monthly data with a yearly cycle).
    start : int
        Phase of time index 0.
    indexed_by : {'effect', 'source'}
        ``'effect'`` (default): ``delays[t]`` is the delay of the effect observed at
        ``t``, so its source is at ``t - delays[t]``. This is how
        :func:`causalts.experimental.leadlag.lag_instability` and ``LagProfile.lag_paths`` index their
        paths. ``'source'``: ``delays[t]`` is the delay of the effect of the cause
        observed at ``t`` (STRETCH-style output); its target is at ``t + delays[t]``.

    Returns
    -------
    ndarray, shape (period, period)
        ``links[source_phase, target_phase]`` counts.
    """
    if indexed_by not in {"effect", "source"}:
        raise ValueError("indexed_by must be 'effect' or 'source'")
    d = np.asarray(delays, dtype=float)
    links = np.zeros((period, period))
    for t in np.flatnonzero(np.isfinite(d) & (d >= 0)):
        k = int(d[t])
        src, tgt = (t - k, t) if indexed_by == "effect" else (t, t + k)
        if src < 0 or tgt >= len(d):  # the partner lies outside the observed series
            continue
        links[(start + src) % period, (start + tgt) % period] += 1
    return links


def phase_links_from_table(corr, pvalue=None, alpha: float = 0.05) -> np.ndarray:
    """Phase links from a ``(period, n_lags)`` association table.

    Entry ``[s, L]`` links source phase ``s`` to target phase ``(s + L) % period``
    with weight ``|corr[s, L]|``. With ``pvalue``, only entries with ``p < alpha`` are
    kept. These are associations, not causal timings.

    Column ``L`` is read as lag ``L``, so the first column must be lag 0: pass a
    :func:`~causalts.experimental.leadlag.phase_lag_table` run with the default
    ``min_lag=0``. For a table with ``min_lag > 0``, prepend ``min_lag`` columns of
    NaN to ``corr`` (and to ``pvalue``), e.g.
    ``np.hstack([np.full((tab.period, tab.lags[0]), np.nan), tab.corr])``; NaN
    entries add no link.
    """
    corr = np.asarray(corr, dtype=float)
    period, n_lags = corr.shape
    keep = np.ones_like(corr, dtype=bool)
    if pvalue is not None:
        keep = np.asarray(pvalue) < alpha
    links = np.zeros((period, period))
    for s in range(period):
        for lag in range(n_lags):
            if keep[s, lag] and np.isfinite(corr[s, lag]):
                links[s, (s + lag) % period] += abs(corr[s, lag])
    return links


def plot_phase_links(
    links,
    labels=None,
    order=None,
    source_label: str = "Cause",
    target_label: str = "Effect",
    color: str | None = None,
    ax=None,
    figsize=None,
    layout: str = "rows",
    scale: str = "source",
    cmap=None,
    colorbar: bool = False,
    label_every: int | None = None,
    fontsize: float | None = None,
    inner_radius: float = 0.58,
    ring_labels: str = "auto",
    ring_label_size: float | None = None,
    ring_label_weight: str = "normal",
    arrows: bool = True,
):
    """Diagram of source-phase to target-phase links.

    Each source phase is joined to the target phases it feeds, so the figure shows
    *where* each source's influence lands (for example, a cause acting through
    different delays but always arriving in the same season).

    Parameters
    ----------
    links : ndarray, shape (period, period)
        ``links[source_phase, target_phase]`` nonnegative weights (see
        :func:`phase_links_from_lags` and :func:`phase_links_from_table`).
    labels : list of str, optional
        Phase names; default month names for ``period == 12``.
    order : list of int, optional
        Phase order: left to right for ``'rows'``, clockwise from the top for
        ``'ring'`` (for example to start the year in October; the ring needs a
        rotation of ``range(period)``).
    source_label, target_label : str
        Names of the source and target phases (default ``"Cause"`` and
        ``"Effect"``): row labels for ``'rows'``, ring names for ``'ring'``.
    color : str, optional
        Link colour without ``cmap``; default the theme's line colour.
    ax : matplotlib Axes, optional
        Axes to draw into; default a new figure.
    figsize : tuple, optional
        Size of the new figure; default ``(6, 2)`` for ``'rows'`` and
        ``(6, 5)`` for ``'ring'``. Ignored with ``ax``.
    layout : {'rows', 'ring'}
        ``'rows'``: source phases on a top row, target phases on a bottom row.
        ``'ring'``: source phases on an outer ring and target phases on an inner
        ring, one angle per phase; each link is an arrow that turns clockwise by
        its lag modulo ``period``, so a lag-0 link is radial and the cycle wraps
        around (a lag of a whole period also looks radial: the link matrix keeps
        phases, not lags). Use it only
        for a real cycle: on data without one, every phase gets the same arrows (an
        evenly rotated pattern), which means the lag does not depend on the phase.
        Arrowheads and the gap before each target dot are sized in points for the
        axes size at the time of the call; resizing the figure later changes them.
    scale : {'source', 'global'}
        What line width (and color, with ``cmap``) shows: ``'source'``, the link's
        share of its source phase's total weight; ``'global'``, its weight relative
        to the strongest link (for example ``|corr|`` from
        :func:`phase_links_from_table`).
    cmap : str or Colormap, optional
        Color the links by the scaled weight; default one color (``color``,
        default the theme's line colour, dark blue in the light theme) with
        opacity rising with the weight.
    colorbar : bool
        Add a color bar (with ``cmap``).
    label_every : int, optional
        Label every k-th phase; default every phase for ``'rows'``, and for
        ``'ring'`` every phase up to 12 and fewer above.
    fontsize : float, optional
        Size of the phase labels; default matplotlib's for ``'rows'``, 11 for
        ``'ring'``.
    inner_radius : float
        ``'ring'`` only: radius of the inner (target) ring, the outer ring being 1;
        between 0.15 and 0.85.
    ring_labels : {'auto', 'center', 'curved'}
        ``'ring'`` only: where ``source_label`` and ``target_label`` go.
        ``'center'``: stacked in the middle. ``'curved'``: along the rings, the
        target name just inside the inner ring and the source name outside the
        phase labels, both centred at the top. ``'auto'``: in the middle when both
        fit there, otherwise curved.
    ring_label_size : float, optional
        ``'ring'`` only: size of the two names; default 1.3 times ``fontsize``.
    ring_label_weight : str
        ``'ring'`` only: weight of the two names, for example ``'bold'``.
    arrows : bool
        ``'rows'`` only: draw each link as an arrow from the source phase to the
        target phase (default), so the direction reads at a glance; ``False`` draws
        plain lines. The ring always uses arrows.

    Returns
    -------
    fig, ax
    """
    color = theme_color(color, "line")
    links = np.asarray(links, dtype=float)
    if links.ndim != 2:
        raise ValueError(
            f"links must be a square (period, period) matrix, got {links.ndim} "
            "dimension(s)"
        )
    period = links.shape[0]
    if links.shape != (period, period):
        raise ValueError("links must be a square (period, period) matrix")
    if not np.all(np.isfinite(links)) or np.any(links < 0):
        raise ValueError(
            "links must be finite and nonnegative (weights such as |corr|)"
        )
    if layout not in ("rows", "ring"):
        raise ValueError("layout must be 'rows' or 'ring'")
    if scale not in ("source", "global"):
        raise ValueError("scale must be 'source' or 'global'")
    if labels is None:
        labels = _MONTHS if period == 12 else [str(i) for i in range(period)]
    order = list(range(period)) if order is None else list(order)
    if sorted(order) != list(range(period)):
        raise ValueError("order must be a permutation of range(period)")
    if layout == "ring" and any(
        order[i] != (order[0] + i) % period for i in range(period)
    ):
        raise ValueError("for layout='ring', order must be a rotation of range(period)")
    if layout == "ring" and fontsize is None:
        fontsize = 11.0
    if colorbar and cmap is None:
        warnings.warn("colorbar=True has no effect without cmap", stacklevel=2)
    if not 0.15 <= inner_radius <= 0.85:
        raise ValueError("inner_radius must be between 0.15 and 0.85")
    if ring_labels not in ("auto", "center", "curved"):
        raise ValueError("ring_labels must be 'auto', 'center' or 'curved'")
    if label_every is None:
        label_every = max(1, int(np.ceil(period / 12))) if layout == "ring" else 1
    elif (
        isinstance(label_every, bool)
        or int(label_every) != label_every
        or label_every < 1
    ):
        raise ValueError("label_every must be a positive integer")
    label_every = int(label_every)
    shown = [order[i] for i in range(0, period, label_every)]
    if shown and max(shown) >= len(labels):
        raise ValueError(
            f"labels has {len(labels)} entries, but phase {max(shown)} is labelled; "
            f"pass one label per phase ({period})"
        )
    pos = {phase: i for i, phase in enumerate(order)}
    if ax is None:
        if figsize is None:
            figsize = (6.0, 2.0) if layout == "rows" else (6.0, 5.0)
        fig, ax = plt.subplots(figsize=figsize)
        own_fig = True
    else:
        fig = ax.figure
        own_fig = False
    totals = links.sum(axis=1)
    peak = links.max() if links.size and links.max() > 0 else 1.0
    entries = []
    for s in range(period):
        for t in range(period):
            if links[s, t] > 0:
                v = links[s, t] / (totals[s] if scale == "source" else peak)
                entries.append((float(v), s, t))
    entries.sort()  # strongest drawn last, on top
    cm = plt.get_cmap(cmap) if cmap is not None else None

    def style(v):
        if cm is None:
            lo, hi = tweak("phase_alpha", (0.15, 0.80))
            return color, lo + (hi - lo) * v
        return (
            cm(0.25 + 0.75 * v),
            1.0,
        )  # skip the palest end; opaque, so overlaps stay flat

    # the color bar first: it takes space, and the ring measures text in points
    if cm is not None and colorbar:
        lo, hi = 0.25, 1.0
        from matplotlib.colors import ListedColormap

        sm = plt.cm.ScalarMappable(
            cmap=ListedColormap(cm(np.linspace(lo, hi, 256))),
            norm=plt.Normalize(0, 1),
        )
        cb = fig.colorbar(sm, ax=ax, shrink=0.7, pad=0.02)
        style_colorbar(cb)
        cb.set_label(
            (
                "share of the source's weight"
                if scale == "source"
                else "weight / strongest link"
            ),
            fontsize=None if fontsize is None else fontsize * 0.9,
        )
    if layout == "rows":
        from matplotlib.patches import FancyArrowPatch

        for v, s, t in entries:
            c, a = style(v)
            lw = 0.5 + 6.0 * v
            if not arrows:
                ax.plot(
                    [pos[s], pos[t]],
                    [0.9, 0.0],
                    color=c,
                    linewidth=lw,
                    alpha=a,
                    solid_capstyle="round",
                )
                continue
            # one filled shape (shaft and head), sized in points so the head keeps
            # its shape on any axes; unstroked, so the head has no spikes, and it
            # stops at the edge of the target dot
            ax.add_patch(
                FancyArrowPatch(
                    (pos[s], 0.9),
                    (pos[t], 0.0),
                    arrowstyle=(
                        f"simple,head_length={4.0 + 1.8 * lw:.2f},"
                        f"head_width={3.0 + 1.5 * lw:.2f},tail_width={lw:.2f}"
                    ),
                    mutation_scale=1.0,
                    shrinkA=0.0,
                    shrinkB=4.5,
                    linewidth=0,
                    facecolor=c,
                    alpha=a,
                    zorder=2,
                )
            )
        ax.scatter(
            range(period),
            np.full(period, 0.9),
            color="#bf616a",
            zorder=3,
            alpha=tweak("phase_dot_alpha"),
        )
        ax.scatter(
            range(period),
            np.zeros(period),
            color="#5e81ac",
            zorder=3,
            alpha=tweak("phase_dot_alpha"),
        )
        ticks = list(range(period))[::label_every]
        tick_kw = {} if fontsize is None else {"fontsize": fontsize}
        ax.set_xticks(ticks, [labels[order[i]] for i in ticks], **tick_kw)
        ax.set_yticks([0, 0.9], [target_label, source_label], **tick_kw)
        ax.set_xlim(-0.5, period - 0.5)
        ax.set_ylim(-0.18, 1.08)
        ax.spines[["top", "right", "bottom", "left"]].set_visible(False)
    else:
        _draw_rings(
            ax,
            entries,
            period,
            pos,
            order,
            labels,
            label_every,
            fontsize,
            source_label,
            target_label,
            style,
            inner_radius,
            ring_labels,
            fontsize * 1.3 if ring_label_size is None else ring_label_size,
            ring_label_weight,
            own_fig,
        )
    # leave a figure with its own layout engine (for example constrained) alone:
    # tight_layout would replace it, and raises once a color bar exists
    if layout == "rows" and fig.get_layout_engine() is None:
        fig.tight_layout()
    # the ring was laid out before drawing: its arrow gaps and heads are set in
    # points for the axes size at that moment, so it is not resized afterwards
    return fig, ax


def _draw_rings(
    ax,
    entries,
    period,
    pos,
    order,
    labels,
    label_every,
    fontsize,
    source_label,
    target_label,
    style,
    inner_radius,
    ring_labels,
    name_size,
    name_weight,
    own_fig,
):
    from matplotlib.font_manager import FontProperties
    from matplotlib.patches import Polygon
    from matplotlib.textpath import text_to_path

    r_out, r_in, step = 1.0, inner_radius, 2 * np.pi / period

    def angle(i):  # position 0 at the top, clockwise
        return np.pi / 2 - np.asarray(i) * step

    prop = FontProperties(size=name_size, weight=name_weight)

    def width_pt(text, fp=prop):  # rendered width in points
        # measured without a backend renderer (text_to_path works at 72 dpi), so a
        # bare Figure() or a pdf/svg canvas works too
        math = cbook.is_math_text(text)
        return text_to_path.get_text_width_height_descent(text, fp, ismath=math)[0]

    def layout_limits(top, bottom=1.31):
        lim = 1.42
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-bottom, top)
        bbox = ax.get_window_extent()
        return (
            min(bbox.width / (2 * lim), bbox.height / (bottom + top))
            * 72
            / ax.figure.dpi
        )

    ax.set_aspect("equal")
    ax.axis("off")
    own_fig = own_fig and ax.figure.get_layout_engine() is None
    if own_fig:  # settle the axes size before measuring anything in points
        layout_limits(1.31)
        ax.figure.tight_layout()
    # points per data unit, to stop each arrow at the edge of its target dot
    ppd = layout_limits(1.31)
    names = [n for n in (source_label, target_label) if n]
    chord = 2 * np.sqrt(max(r_in**2 - (0.9 * name_size / ppd) ** 2, 0))
    # a mathtext name ("$\Delta T$") cannot be split into letters: it never triggers
    # curving, and when the other name curves it is written whole on its arc
    curved = ring_labels == "curved" or (
        ring_labels == "auto"
        and any(
            not cbook.is_math_text(n) and width_pt(n) / ppd > 0.85 * chord
            for n in names
        )
    )
    dot = 50 if period <= 12 else 50 * 12 / period
    # a curved target name goes just inside the inner ring when there is room,
    # otherwise outside the phase labels along the bottom
    inside = r_in - (np.sqrt(dot) / 2 + 0.8 * name_size) / ppd >= 0.5 * r_in
    below = curved and bool(target_label) and not inside
    if curved and (source_label or below):  # room beyond the phase labels
        extra = (fontsize * 0.8 + name_size * 1.3) / ppd
        top = 1.31 + extra if source_label else 1.31
        bottom = 1.31 + extra if below else 1.31
        ppd = layout_limits(top, bottom)
        if own_fig:
            ax.figure.tight_layout()
            ppd = layout_limits(top, bottom)
    gap = (np.sqrt(dot) / 2 + 1.5) / ppd
    circle = np.linspace(0, 2 * np.pi, 361)
    for r in (r_out, r_in):
        ax.plot(
            r * np.cos(circle),
            r * np.sin(circle),
            color=theme_color(None, "faint"),
            lw=1,
            zorder=1,
        )
    for v, s, t in entries:
        sweep = (pos[t] - pos[s]) % period
        u = np.linspace(0, 1, 60 + int(np.ceil(240 * sweep / period)))
        th = angle(pos[s]) - u * sweep * step
        rad = r_out + (r_in - r_out) * u
        xy = np.column_stack([rad * np.cos(th), rad * np.sin(th)])
        seg = np.r_[0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]
        c, a = style(v)
        lw = 0.8 + 5.0 * v
        # head and gap are set in points, but capped by the link's length so a short
        # link on a small axes keeps a shaft and never degenerates
        head = min((4.0 + 1.6 * lw) / ppd, 0.4 * seg[-1])
        half = min((1.6 + 0.5 * lw) / ppd, 0.45 * head)
        tip_at = max(seg[-1] - gap, 0.6 * seg[-1])
        base_at = tip_at - head
        tip = np.array(
            [np.interp(tip_at, seg, xy[:, 0]), np.interp(tip_at, seg, xy[:, 1])]
        )
        base = np.array(
            [np.interp(base_at, seg, xy[:, 0]), np.interp(base_at, seg, xy[:, 1])]
        )
        shaft = np.vstack([xy[seg < base_at], base])
        ax.plot(*shaft.T, color=c, alpha=a, lw=lw, solid_capstyle="butt", zorder=2)
        # a filled triangle with no outline: a stroked head grows spikes at its corners
        d = (tip - base) / np.hypot(*(tip - base))
        n = np.array([-d[1], d[0]]) * half
        ax.add_patch(
            Polygon(
                [tip, base + n, base - n],
                closed=True,
                facecolor=c,
                alpha=a,
                edgecolor="none",
                lw=0,
                zorder=2,
            )
        )
    idx = np.arange(period)
    a = angle(idx)
    ax.scatter(
        r_out * np.cos(a),
        r_out * np.sin(a),
        s=dot,
        color="#bf616a",
        zorder=3,
        alpha=tweak("phase_dot_alpha"),
    )
    ax.scatter(
        r_in * np.cos(a),
        r_in * np.sin(a),
        s=dot,
        color="#5e81ac",
        zorder=3,
        alpha=tweak("phase_dot_alpha"),
    )
    for i in idx[::label_every]:
        ax.text(
            1.2 * np.cos(a[i]),
            1.17 * np.sin(a[i]),
            labels[order[i]],
            ha="center",
            va="center",
            fontsize=fontsize,
        )
    if not curved:
        dy = 0.72 * name_size / ppd
        for text, y, color in (
            (source_label, dy, "#bf616a"),
            (target_label, -dy, "#5e81ac"),
        ):
            if text:
                ax.text(
                    0,
                    y,
                    text,
                    ha="center",
                    va="center",
                    color=color,
                    fontproperties=prop,
                )
        return
    dot_r = np.sqrt(dot) / 2 / ppd
    outer_r = 1.17 + (0.8 * fontsize + 0.75 * name_size) / ppd  # beyond the labels
    if target_label and not below:  # just inside the inner ring, at the top
        r_t = max(r_in - dot_r - 0.8 * name_size / ppd, 0.5 * r_in)
        _arc_text(ax, target_label, r_t, prop, "#5e81ac", width_pt, ppd)
    elif target_label:  # no room inside: outside the phase labels, at the bottom
        _arc_text(
            ax, target_label, outer_r, prop, "#5e81ac", width_pt, ppd, bottom=True
        )
    if source_label:  # outside the phase labels
        r = outer_r
        _arc_text(ax, source_label, r, prop, "#bf616a", width_pt, ppd)


def _arc_text(
    ax,
    text,
    radius,
    prop,
    color,
    width_pt,
    ppd,
    max_angle=np.radians(220),
    bottom=False,
):
    """Write ``text`` along a circle of ``radius``, centred at the top (or the
    bottom), one character at a time so each letter follows the curve and reads
    left to right. A name longer than ``max_angle`` of arc is set in a smaller font
    so it does not wrap into itself."""
    span = width_pt(text, prop) / ppd / radius
    if span > max_angle:
        prop = prop.copy()
        prop.set_size(prop.get_size_in_points() * max_angle / span)
    full = width_pt(text, prop)
    if cbook.is_math_text(text):  # letters cannot be placed one by one
        ax.text(
            0,
            -radius if bottom else radius,
            text,
            ha="center",
            va="center",
            color=color,
            fontproperties=prop,
        )
        return
    chars = list(text)
    # advance of each character, from the widths of growing prefixes (keeps spaces)
    ends = np.array(
        [
            width_pt(text[: k + 1].replace(" ", "\u00a0"), prop)
            for k in range(len(chars))
        ]
    )
    ends *= full / ends[-1] if ends[-1] > 0 else 1.0
    starts = np.r_[0.0, ends[:-1]]
    mid = (starts + ends) / 2 / ppd  # data units along the arc
    offset = (full / ppd / 2 - mid) / radius
    theta = -np.pi / 2 - offset if bottom else np.pi / 2 + offset
    for ch, th in zip(chars, theta):
        ax.text(
            radius * np.cos(th),
            radius * np.sin(th),
            ch,
            rotation=np.degrees(th) + (90 if bottom else -90),
            rotation_mode="anchor",
            ha="center",
            va="center",
            color=color,
            fontproperties=prop,
        )


def _per_step(value, n: int, name: str) -> np.ndarray:
    """A number broadcast to ``n`` time steps, or an array that must have ``n``."""
    arr = np.asarray(value, dtype=float)
    if arr.ndim == 0:
        return np.full(n, float(arr))
    if arr.shape != (n,):
        raise ValueError(
            f"{name} must be a number or have one value per time step ({n})"
        )
    return arr


def plot_lag_path(
    path,
    index=None,
    true=None,
    unit: str = "steps",
    title: str | None = None,
    ax=None,
    figsize=(7.0, 2.2),
):
    """Delay (in lag steps) as a function of time for one edge.

    Parameters
    ----------
    path : array-like, shape (T,)
        Estimated delay per time step (negative or NaN entries are left blank).
    index : array-like, optional
        x-axis values (for example a ``DatetimeIndex``); default ``arange(T)``.
    true : float or array-like of shape (T,), optional
        Known delay, drawn dashed for comparison on synthetic data; a number is a
        constant delay.
    unit : str
        Unit of the delay, shown in the y-axis label ``"delay (<unit>)"``.
        Default ``"steps"``.
    title : str, optional
        Axes title.
    ax : matplotlib Axes, optional
        Axes to draw into; default a new figure.
    figsize : tuple
        Size of the new figure; default ``(7.0, 2.2)``. Ignored with ``ax``.

    Returns
    -------
    fig, ax
    """
    path = np.asarray(path, dtype=float)
    x = np.arange(len(path)) if index is None else np.asarray(index)
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    shown = np.where(path >= 0, path, np.nan)
    ax.step(
        x,
        shown,
        where="post",
        color=theme_color(None, "line"),
        linewidth=1.6,
        label="estimated",
    )
    if true is not None:
        ax.step(
            x,
            _per_step(true, len(path), "true"),
            where="post",
            color="#bf616a",
            linestyle="--",
            linewidth=1.2,
            label="true",
        )
        ax.legend(frameon=False, loc="best")
    ax.set_ylabel(f"delay ({unit})")
    ax.set_xlabel("time")
    if title:
        ax.set_title(title)
    ax.spines[["top", "right"]].set_visible(False)
    if fig.get_layout_engine() is None:  # keep a layout engine the caller chose
        fig.tight_layout()
    return fig, ax


def plot_lag_probability(
    prob,
    lags,
    index=None,
    path=None,
    true=None,
    band=None,
    vmax=1.0,
    unit: str = "steps",
    title: str | None = None,
    ax=None,
    figsize=(7.0, 2.6),
    label: str = "probability",
):
    """Heatmap of the probability of each lag over time, with optional overlays.

    Parameters
    ----------
    prob : array-like, shape (T, K)
        Probability of each lag at each time, for example ``peak_prob`` from
        :func:`causalts.experimental.leadlag.tv_distributed_lag` or the lag columns of
        ``posterior`` from :func:`causalts.experimental.leadlag.sticky_hmm_lags`.
    lags : array-like, shape (K,)
        Lag value of each column, strictly increasing; need not be evenly
        spaced (each heatmap row spans halfway to its neighbouring lags).
    index : array-like, optional
        x-axis values; default ``arange(T)``.
    path : array-like, shape (T,), optional
        A point estimate drawn as a solid orange line (NaN gaps are left blank).
    true : float or array-like of shape (T,), optional
        The known delay, drawn dashed; a number is a constant delay.
    band : tuple of array-like, optional
        ``(low, high)`` per time step, drawn as a shaded orange band (for example
        ``LagProfile.plausible_lags``) that covers the heatmap rows of ``low``
        and ``high``.
    vmax : float
        Upper end of the color scale (1 for weights; the largest value for raw
        evidence).
    unit : str
        Unit of the lags, shown in the y-axis label ``"lag (<unit>)"``.
        Default ``"steps"``.
    title : str, optional
        Axes title.
    ax : matplotlib Axes, optional
        Axes to draw into; default a new figure.
    figsize : tuple
        Size of the new figure; default ``(7.0, 2.6)``. Ignored with ``ax``.
    label : str
        Color-bar label (for example ``"relative weight"`` for a normalized
        lag-score surface, which is not a probability).

    Returns
    -------
    fig, ax
    """
    prob = np.asarray(prob, dtype=float)
    lags = np.asarray(lags, dtype=float)
    if prob.ndim != 2 or prob.shape[1] != len(lags):
        raise ValueError("prob must have shape (T, len(lags))")
    x = np.arange(prob.shape[0]) if index is None else np.asarray(index)
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    xs = np.arange(prob.shape[0]) if index is None else np.arange(len(x))
    # column t spans [t, t + 1), like the step="post" paths drawn over it
    x_edges = np.arange(prob.shape[0] + 1, dtype=float)
    gaps = np.diff(lags)
    if np.any(gaps <= 0):
        raise ValueError("lags must be strictly increasing")
    # row k spans halfway to its neighbouring lags (half a step at either end)
    end_gaps = gaps[[0, -1]] if gaps.size else np.ones(2)
    y_edges = np.concatenate(
        [
            [lags[0] - end_gaps[0] / 2],
            (lags[:-1] + lags[1:]) / 2,
            [lags[-1] + end_gaps[1] / 2],
        ]
    )
    if gaps.size == 0 or np.allclose(gaps, gaps[0]):
        mesh = ax.imshow(
            prob.T,
            aspect="auto",
            origin="lower",
            extent=(x_edges[0], x_edges[-1], y_edges[0], y_edges[-1]),
            cmap=theme_color(None, "probability_cmap"),
            vmin=0.0,
            vmax=vmax,
        )
    else:  # uneven lags: imshow would space the rows evenly
        mesh = ax.pcolormesh(
            x_edges,
            y_edges,
            prob.T,
            cmap=theme_color(None, "probability_cmap"),
            vmin=0.0,
            vmax=vmax,
        )
    if band is not None:
        lo, hi = (np.asarray(b, dtype=float) for b in band)
        # widen the band to the heatmap cells of its end lags, so it covers
        # whole rows whatever the lag spacing (half a step between grid lags)
        lo = lo - np.interp(lo, lags, lags - y_edges[:-1])
        hi = hi + np.interp(hi, lags, y_edges[1:] - lags)
        ax.fill_between(xs, lo, hi, step="post", color="#d08c2f", alpha=0.18, lw=0)
    if path is not None:
        p = np.asarray(path, dtype=float)
        ax.step(
            xs,
            np.where(p >= 0, p, np.nan),
            where="post",
            color="#d08c2f",
            linewidth=1.8,
        )
    if true is not None:
        ax.step(
            xs,
            _per_step(true, prob.shape[0], "true"),
            where="post",
            color="#bf616a",
            linestyle="--",
            linewidth=1.2,
        )
    if index is not None:
        ticks = np.linspace(0, len(x) - 1, 5).astype(int)
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(x[i])[:10] for i in ticks])
    ax.set_ylabel(f"lag ({unit})")
    ax.set_xlabel("time")
    style_colorbar(fig.colorbar(mesh, ax=ax, pad=0.01, label=label))
    if title:
        ax.set_title(title)
    return fig, ax
