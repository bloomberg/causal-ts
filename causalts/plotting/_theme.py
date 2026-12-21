# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Light and dark themes for :mod:`causalts.plotting`.

A theme is a set of matplotlib rcParams (figure and axes faces, text, ticks,
grid, legend, saved-figure face) plus a small table of semantic colours that
the plotting functions read at call time wherever they used to hard-code a
colour such as ``"black"`` or ``"lightgrey"``.

The light theme is active by default and its table holds the colours the
functions always used, so default output is unchanged. Until
:func:`set_theme` or :func:`plot_theme` is called, the rcParams are not
touched at all.
"""

import numbers
from contextlib import contextmanager
from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap, to_rgba
from matplotlib.patheffects import withStroke

__all__ = ["Theme", "get_theme", "plot_theme", "set_theme"]

_RC_KEYS = (
    "figure.facecolor",
    "figure.edgecolor",
    "axes.facecolor",
    "axes.edgecolor",
    "axes.labelcolor",
    "axes.titlecolor",
    "text.color",
    "xtick.color",
    "ytick.color",
    "xtick.labelcolor",
    "ytick.labelcolor",
    "grid.color",
    "grid.alpha",
    "legend.facecolor",
    "legend.edgecolor",
    "legend.labelcolor",
    "legend.framealpha",
    "patch.edgecolor",
    "patch.linewidth",
    "savefig.facecolor",
    "savefig.edgecolor",
)


@dataclass(frozen=True, eq=False)
class Theme:
    """A plotting theme: matplotlib rcParams plus semantic colours.

    Attributes
    ----------
    name : str
        ``"light"``, ``"dark"`` or a custom name (see :meth:`derive`).
    rc : Mapping
        rcParams applied by :func:`set_theme` / :func:`plot_theme`, on top of
        the user's own values of the keys themes manage (those of
        ``get_theme("dark").rc``).
        The light theme's is empty: applying it restores the user's rcParams.
    colors : Mapping
        Semantic colours: ``foreground`` (edges, outlines, text drawn in a
        fixed colour), ``background`` (label boxes, halos, blank cells),
        ``muted`` (latent and spurious items, grid lines on glyph grids),
        ``grid`` (light reference lines), ``faint`` (fainter guide lines,
        e.g. the rings of ``plot_phase_links``), ``node_face`` (default node fill),
        ``node_label`` (node-label colour: ``None`` follows
        ``rcParams["text.color"]``, ``"auto"`` picks black or white from the
        node's fill), ``c_node`` (fill of the time-index C nodes in
        :meth:`CausalResult.plot <causalts.result.CausalResult.plot>`),
        ``pos_number`` / ``neg_number`` (positive / negative
        coefficient numbers in corrplot and pairs_panel), ``hist`` (pairs_panel
        histogram fill), ``line`` (default line colour of the lead-lag
        plots) and ``auto_text`` (how automatic black/white text is chosen:
        ``"luminance"``, the light theme's historic rules, or
        ``"contrast"``, the higher WCAG contrast of #111111 and #FFFFFF;
        text kept in its own colour on the background needs 4.5:1).
        Meaningful colours: ``tp`` / ``fp`` / ``fn`` / ``adjacency``
        (compare_graphs), ``highlight_in`` / ``highlight_out`` /
        ``highlight_target`` / ``highlight_between`` (plot_graph's
        *target_node*), ``lag_sig`` / ``lag_self`` / ``lag_true`` /
        ``lag_missed`` (plot_lag_dependence), ``metrics_bar``
        (plot_metrics_summary) and ``pvalue_nonedge`` / ``pvalue_true`` /
        ``pvalue_alpha`` (plot_pvalue_distribution). Colormaps (a name or a
        Colormap): ``diverging_cmap`` (signed values: graph links and nodes,
        corrplot), ``sequential_cmap`` (non-negative corrplot input),
        ``metrics_cmap`` (plot_lag_metrics) and ``probability_cmap``
        (plot_lag_probability). Structure: ``structure_outline`` (``None``,
        or a thin outline around colormapped graph nodes and under
        colormapped links, so near-zero values stay visible on a dark-midpoint
        map), ``glyph_outline`` / ``glyph_outline_width`` (corrplot glyph
        outlines) and ``shade`` (corrplot shade hatching). ``fade_alpha``:
        default opacity of faded ``(links, nodes, labels)`` in highlight mode.
        ``tweaks``: ``None`` (the light look) or a mapping of dark-background
        adjustments (phase-link opacities, lag-dependence shading and marker
        size, imputation band, endpoint ring width, halo widths, colour-bar
        outline and ticks, histogram edges, corrplot rectangles and marks).
    """

    name: str
    rc: Mapping
    colors: Mapping

    def __getitem__(self, key):
        return self.colors[key]

    def derive(self, name=None, colors=None, rc=None):
        """A copy of this theme with some colours and rcParams replaced.

        Parameters
        ----------
        name : str, optional
            Name of the new theme; default this theme's name.
        colors : dict, optional
            Semantic colours to replace (keys of :attr:`colors`).
        rc : dict, optional
            rcParams to replace; only the keys themes manage (those of
            ``get_theme("dark").rc``) are allowed.

        Raises
        ------
        ValueError
            For an unknown colour key or an rcParam the theme does not manage.

        Examples
        --------
        >>> from causalts.plotting import get_theme
        >>> navy = get_theme("dark").derive(
        ...     name="navy", colors={"background": "#0B1A2A"},
        ...     rc={"figure.facecolor": "#0B1A2A", "axes.facecolor": "#0B1A2A"},
        ... )
        """
        _check_keys(colors, rc)
        return Theme(
            name=self.name if name is None else name,
            rc=MappingProxyType({**self.rc, **dict(rc or {})}),
            colors=MappingProxyType({**self.colors, **dict(colors or {})}),
        )


# Dark-theme colormaps. The diverging map uses RdBu's own reds and blues, like the
# light theme's ``RdBu_r``, but runs through near-black at 0 so weak values fade
# into the dark background instead of glowing white; brightness grows with |value|.
_DARK_DIVERGING = LinearSegmentedColormap.from_list(
    "causalts_dark_rdbu",
    [
        "#d1e5f0",
        "#92c5de",
        "#4393c3",
        "#2166ac",
        "#1a3a5c",
        "#262626",
        "#5c1a1f",
        "#b2182b",
        "#d6604d",
        "#f4a582",
        "#fddbc7",
    ],
)
_DARK_METRICS = LinearSegmentedColormap.from_list(
    "causalts_dark_metrics", ["#1E1E1E", "#173C2F", "#1F6F50", "#35A876", "#8ED9B6"]
)
_DARK_PROBABILITY = LinearSegmentedColormap.from_list(
    "causalts_dark_probability",
    ["#1E1E1E", "#17324A", "#235B7A", "#3D8FC2", "#9BD7F2"],
)

_LIGHT = Theme(
    name="light",
    rc=MappingProxyType({}),  # light = the user's own rcParams, unchanged
    colors=MappingProxyType(
        {
            "foreground": "black",
            "background": "white",
            "muted": "grey",
            "grid": "#d0d0d0",
            "faint": "0.88",
            "node_face": "lightgrey",
            "c_node": "#F5D76E",
            "node_label": None,
            "pos_number": "#0072B2",
            "neg_number": "#D55E00",
            "hist": "#56B4E9",
            "line": "#2c5d8a",
            "auto_text": "luminance",
            "tp": "green",
            "fp": "orange",
            "fn": "red",
            "adjacency": "tab:blue",
            "highlight_in": "#2196F3",
            "highlight_out": "#FF9800",
            "highlight_target": "#4CAF50",
            "highlight_between": "#9C27B0",
            "lag_sig": "#D55E00",
            "lag_self": "#999999",
            "lag_true": "#0072B2",
            "lag_missed": "#CC3311",
            "metrics_bar": "steelblue",
            "pvalue_nonedge": "grey",
            "pvalue_true": "green",
            "pvalue_alpha": "red",
            "diverging_cmap": "RdBu_r",
            "sequential_cmap": "viridis",
            "metrics_cmap": "YlGn",
            "probability_cmap": "Blues",
            "structure_outline": None,
            "glyph_outline": "black",
            "glyph_outline_width": 0.5,
            "shade": "white",
            "fade_alpha": (0.2, 0.2, 0.2),
            "tweaks": None,
        }
    ),
)

_DARK_BG = "#1e1e1e"
_DARK_FG = "#ECECEC"

_DARK = Theme(
    name="dark",
    rc=MappingProxyType(
        {
            "figure.facecolor": _DARK_BG,
            "figure.edgecolor": _DARK_BG,
            "axes.facecolor": _DARK_BG,
            "axes.edgecolor": _DARK_FG,
            "axes.labelcolor": _DARK_FG,
            "axes.titlecolor": "auto",
            "text.color": _DARK_FG,
            "xtick.color": _DARK_FG,
            "ytick.color": _DARK_FG,
            "xtick.labelcolor": "inherit",
            "ytick.labelcolor": "inherit",
            "grid.color": "#4C4C4C",
            "grid.alpha": 0.65,
            "legend.facecolor": "#25282B",
            "legend.edgecolor": "#5B6167",
            "legend.labelcolor": "None",
            "legend.framealpha": 0.96,
            "patch.edgecolor": "#4C4C4C",
            "patch.linewidth": 0.6,
            "savefig.facecolor": "auto",  # follow the figure face (derived themes too)
            "savefig.edgecolor": "auto",
        }
    ),
    colors=MappingProxyType(
        {
            "foreground": _DARK_FG,
            "background": _DARK_BG,
            "muted": "#A8A8A8",
            "grid": "#4C4C4C",
            "faint": "#3A3A3A",
            "node_face": "#666B71",
            "c_node": "#6b5600",
            "node_label": "auto",
            "pos_number": "#56B4E9",
            "neg_number": "#E69F00",
            "hist": "#4C9ED9",
            "line": "#8ABBE6",
            "auto_text": "contrast",
            "tp": "#00A67A",
            "fp": "#E69F00",
            "fn": "#EE6677",
            "adjacency": "#56B4E9",
            "highlight_in": "#56B4E9",
            "highlight_out": "#E69F00",
            "highlight_target": "#00A67A",
            "highlight_between": "#CC79A7",
            "lag_sig": "#E69F00",
            "lag_self": "#A8A8A8",
            "lag_true": "#56B4E9",
            "lag_missed": "#EE6677",
            "metrics_bar": "#4C9ED9",
            "pvalue_nonedge": "#6F7479",
            "pvalue_true": "#00A67A",
            "pvalue_alpha": "#EE6677",
            "diverging_cmap": _DARK_DIVERGING,
            "sequential_cmap": "viridis",
            "metrics_cmap": _DARK_METRICS,
            "probability_cmap": _DARK_PROBABILITY,
            "structure_outline": "#A8A8A8",
            "glyph_outline": "#A8A8A8",
            "glyph_outline_width": 0.65,
            "shade": "#A8A8A8",
            "fade_alpha": (0.40, 0.75, 0.75),
            "tweaks": MappingProxyType(
                {
                    # FN legend swatch at full opacity: 0.4 over the dark
                    # background reads as a dull mauve, unlike the FN edges.
                    "fn_legend_alpha": 1.0,
                    "phase_alpha": (0.20, 0.78),
                    "phase_dot_alpha": 0.9,
                    "lag_shade_alpha": 0.65,
                    "lag_shade_edge": 0.8,
                    "lag_sig_markersize": 8,
                    # opacities and widths only; colours come from the
                    # semantic keys (pos_number, line, foreground, neg_number)
                    "imputation": MappingProxyType(
                        {
                            "band_alpha": 0.32,
                            "band_edge_width": 0.9,
                            "mean_width": 1.5,
                            "observed_alpha": 0.8,
                        }
                    ),
                    "endpoint_ring_width": 1.25,
                    "halo_widths": (0.9, 1.2),
                    "colorbar": True,
                    "hist_edge": "#A8A8A88C",
                    "rect_col": "#A8A8A8",
                    "pch_weight": "normal",
                }
            ),
        }
    ),
)

_THEMES = {"light": _LIGHT, "dark": _DARK}
_active = _LIGHT


def _lookup(name):
    try:
        return _THEMES[name]
    except (KeyError, TypeError):
        raise ValueError(
            f"unknown theme {name!r}; choose one of {sorted(_THEMES)}"
        ) from None


def _check_keys(colors, rc):
    """Raise ValueError for colour keys or rcParams a theme does not manage."""
    bad = sorted(set(colors or {}) - set(_LIGHT.colors))
    if bad:
        raise ValueError(
            f"unknown theme colour key(s) {bad}; valid keys: {sorted(_LIGHT.colors)}"
        )
    bad = sorted(set(rc or {}) - set(_RC_KEYS))
    if bad:
        raise ValueError(
            f"rcParams {bad} are not managed by themes; valid keys: {list(_RC_KEYS)}"
        )


def _resolve(theme, colors=None, rc=None):
    """A Theme from a name or a Theme, with optional overrides."""
    if isinstance(theme, Theme):
        _check_keys(theme.colors, theme.rc)
        missing = sorted(set(_LIGHT.colors) - set(theme.colors))
        if missing:
            raise ValueError(
                f"theme {theme.name!r} lacks colour key(s) {missing}; build "
                "custom themes with Theme.derive()"
            )
    else:
        theme = _lookup(theme)
    if colors or rc:
        theme = theme.derive(colors=colors, rc=rc)
    return theme


# The user's own values of the managed rcParams (their matplotlibrc, style,
# or edits); the light theme and keys a theme leaves out fall back to them.
# Captured the first time a theme is applied, then refreshed on every call for
# each key whose current value differs from what a theme last applied (the
# user changed it since, e.g. with plt.style.use).
_user_rc = None
_applied = None  # the managed rcParams a theme last applied


def _full_rc(theme):
    """The theme's rcParams over the user's own, validated as a whole.

    Every value is checked before anything changes, so a bad ``rc=`` override
    raises without leaving matplotlib half themed.
    """
    global _user_rc
    current = {k: mpl.rcParams[k] for k in _RC_KEYS}
    if _user_rc is None or _applied is None:
        # no theme's rcParams in effect: the current values are the user's own
        user = current
    else:
        user = dict(_user_rc)
        for k, v in current.items():
            if v != _applied.get(k):
                user[k] = v
    full = mpl.RcParams({**user, **theme.rc})  # raises before any state changes
    _user_rc = user
    return full


def get_theme(name=None):
    """Return the active :class:`Theme`, or the built-in theme *name*.

    Parameters
    ----------
    name : {"light", "dark"}, optional
        A built-in theme to return instead of the active one, e.g. as the base
        of a custom theme: ``get_theme("dark").derive(colors={...})``.
    """
    return _active if name is None else _lookup(name)


def set_theme(theme, colors=None, rc=None):
    """Switch the plotting theme for the rest of the session.

    Parameters
    ----------
    theme : {"light", "dark"} or Theme
        ``"light"`` is the default look; ``"dark"`` draws light lines and text
        on a dark grey background. A :class:`Theme` (e.g. from
        :meth:`Theme.derive`) is used as given.
    colors : dict, optional
        One-off semantic colour overrides, e.g. ``{"tp": "#1B9E77"}``.
    rc : dict, optional
        One-off overrides of the rcParams a theme manages.

    Notes
    -----
    Updates ``matplotlib.rcParams`` (figure/axes faces, text, ticks, grid,
    legend, patch edges, saved-figure face), so plain matplotlib figures follow
    the theme too. ``set_theme("light")`` puts those keys back to the values
    the user had before the first theme was applied (their matplotlibrc or
    style). Use :func:`plot_theme` to theme a single block.
    """
    global _active, _applied
    theme = _resolve(theme, colors, rc)
    full = _full_rc(theme)
    mpl.rcParams.update(full)
    _applied = dict(full)
    _active = theme


@contextmanager
def plot_theme(theme, colors=None, rc=None):
    """Context manager: use *theme* inside a ``with`` block only.

    Takes the same arguments as :func:`set_theme`. Wraps
    :func:`matplotlib.rc_context`; the rcParams and the active theme are
    restored on exit, also when the block raises. Create the figures inside
    the block: colours are fixed when the artists are made, so a figure
    created there keeps the theme when it is shown or saved later.

    Examples
    --------
    The two plotting examples are not run as doctests, as they draw figures:

    >>> from causalts.plotting import compare_graphs, plot_graph, plot_theme
    >>> with plot_theme("dark"):  # doctest: +SKIP
    ...     plot_graph(graph, var_names=names)
    >>> with plot_theme("dark", colors={"tp": "#1B9E77"}):  # doctest: +SKIP
    ...     compare_graphs(truth, found)
    """
    global _active, _applied, _user_rc
    theme = _resolve(theme, colors, rc)
    previous, previous_applied = _active, _applied
    # rcParams live only inside an outer temporary context must not become the
    # user's own: restore the saved values on exit (a real global edit is still
    # in rcParams afterwards and is picked up again by the next call)
    previous_user = None if _user_rc is None else dict(_user_rc)
    full = _full_rc(theme)
    # Interactive mode is not part of a theme. The inline Jupyter backend turns
    # it on with the first figure, which may be made inside this block; putting
    # back the value from before would leave later cells' figures unshown.
    interactive = None
    try:
        with mpl.rc_context(full):
            _active, _applied = theme, dict(full)
            try:
                yield theme
            finally:
                _active, _applied, _user_rc = previous, previous_applied, previous_user
                interactive = mpl.is_interactive()
    finally:
        if interactive is not None:
            mpl.interactive(interactive)


def theme_color(value, key):
    """*value* if it is not ``None``, else the active theme's colour *key*."""
    return _active.colors[key] if value is None else value


def theme_cmap(value, key):
    """*value*, or the active theme's colormap *key* when it is ``"auto"``."""
    if isinstance(value, str) and value == "auto":
        return _active.colors[key]
    return value


def fade_alphas(value):
    """``(links, nodes, labels)`` fade opacities from a number (all three),
    three numbers, or ``None`` (the theme's defaults)."""
    if value is None:
        value = _active.colors["fade_alpha"]
    if isinstance(value, numbers.Real):
        return (value, value, value)
    value = tuple(value)
    if len(value) != 3:
        raise ValueError(f"fade_alpha must be a number or 3 numbers, got {value!r}")
    return value


def luminance(color):
    """Relative luminance (0-1, Rec. 601 weights) of a matplotlib colour."""
    r, g, b, _ = to_rgba(color)
    return 0.299 * r + 0.587 * g + 0.114 * b


_DARK_TEXT = "#111111"
_LIGHT_TEXT = "#FFFFFF"


def _contrast_mode():
    return _active.colors.get("auto_text") == "contrast"


def _wcag_luminance(color):
    """WCAG 2 relative luminance of an opaque colour."""
    r, g, b = to_rgba(color)[:3]

    def lin(c):
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    return 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b)


def contrast_ratio(a, b):
    """WCAG contrast ratio (1-21) of two opaque colours."""
    la, lb = sorted((_wcag_luminance(a), _wcag_luminance(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def _composite(color, under=None):
    """*color* alpha-composited over *under* (default: the background)."""
    rgba = to_rgba(color)
    bg = to_rgba(_active.colors["background"] if under is None else under)
    a = rgba[3]
    return tuple(a * rgba[i] + (1 - a) * bg[i] for i in range(3))


def contrast_text(fill, background=None):
    """#111111 or #FFFFFF, whichever contrasts more with *fill*.

    A translucent *fill* is composited over *background* (default: the
    theme's background).
    """
    seen = _composite(fill, background)
    dark = contrast_ratio(_DARK_TEXT, seen)
    light = contrast_ratio(_LIGHT_TEXT, seen)
    return _DARK_TEXT if dark >= light else _LIGHT_TEXT


def on_background(color, keep_on_light=False, background=None):
    """*color* for text on the background, or the foreground if it is too faint.

    With ``auto_text="contrast"`` (dark theme) the colour is kept when its
    contrast with *background* (default: the theme's background, e.g.
    corrplot's ``bg=``) is at least 4.5:1; otherwise it becomes the theme's
    foreground, or near-black/white if a custom *background* is too close to
    the foreground too. Otherwise (light theme)
    a colour on the same side of mid-luminance as the background is replaced
    by the theme's foreground; with *keep_on_light* every colour is kept (for
    text that was never swapped in the light theme).
    """
    if _contrast_mode():
        bg = _active.colors["background"] if background is None else background
        if contrast_ratio(_composite(color, bg), bg) >= 4.5:
            return color
        fg = _active.colors["foreground"]
        if background is None or contrast_ratio(_composite(fg, bg), bg) >= 4.5:
            return fg
        return contrast_text(bg)
    light_bg = luminance(_active.colors["background"]) > 0.5
    if light_bg and keep_on_light:
        return color
    if (luminance(color) > 0.5) == light_bg:
        return _active.colors["foreground"]
    return color


def tweak(name, default=None):
    """The active theme's tweak *name*, or *default* without tweaks."""
    tweaks = _active.colors.get("tweaks")
    if not tweaks or name not in tweaks:
        return default
    return tweaks[name]


def style_colorbar(cb, outline=True):
    """Grid-coloured outline and muted ticks on a colour bar (with tweaks)."""
    if not tweak("colorbar"):
        return
    muted = _active.colors["muted"]
    if outline:
        cb.outline.set_edgecolor(_active.colors["grid"])
        cb.outline.set_linewidth(0.7)
    cb.ax.tick_params(colors=muted, labelcolor=muted)


def glyph_text_effects(fontsize=None, background=None):
    """Path effects for foreground-coloured text drawn over glyphs.

    A light foreground (dark theme) gets a thin halo in the background colour
    (*background*, default: the theme's), so it stays readable on pale glyphs
    too; a dark foreground (light theme) gets none, as before.
    """
    if luminance(_active.colors["foreground"]) <= 0.5:
        return []
    small, normal = tweak("halo_widths", (1.5, 1.5))
    width = small if fontsize is not None and fontsize < 8 else normal
    halo = _active.colors["background"] if background is None else background
    return [withStroke(linewidth=width, foreground=halo)]


def node_label_color(face):
    """Colour for a node label drawn on fill *face* (``None``: rcParams).

    A translucent fill is blended with the theme background first.
    """
    mode = _active.colors["node_label"]
    if mode != "auto":
        return mode
    try:
        rgba = to_rgba(face)
    except (TypeError, ValueError):
        return None
    if _contrast_mode():
        return contrast_text(rgba)
    a = rgba[3]
    bg = to_rgba(_active.colors["background"])
    seen = [a * rgba[i] + (1 - a) * bg[i] for i in range(3)]
    return "black" if luminance(seen) > 0.5 else "white"
