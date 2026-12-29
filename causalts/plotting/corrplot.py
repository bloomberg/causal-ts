# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Corrplot: correlation/association matrix visualization.

Inspired by R's corrplot package. Supports arbitrary pairwise metrics
(Pearson, Spearman, dcor, MI, custom callables) with 7 glyph methods,
significance overlays, confidence intervals, and hierarchical ordering.
"""

import html
import math
import warnings

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.cluster.hierarchy as hierarchy
import scipy.spatial.distance as distance
import scipy.stats as stats
from matplotlib.artist import Artist
from matplotlib.collections import PatchCollection
from matplotlib.lines import Line2D
from matplotlib.patches import (
    Circle,
    Ellipse,
    Rectangle,
    Wedge,
)
from matplotlib.textpath import text_to_path

from .._warnings import external_stacklevel
from ._theme import (
    _contrast_mode,
    contrast_text,
    glyph_text_effects,
    on_background,
    style_colorbar,
    theme_color,
    tweak,
)

_VALID_METHODS = ("circle", "square", "ellipse", "number", "color", "shade", "pie")
_VALID_INSIG = ("pch", "p-value", "blank", "n", "label_sig")
_VALID_ORDER = ("original", "hclust", "AOE", "FPC", "alphabet")
_VALID_DIAG = ("names", "values", "blank", "hist", "glyph")
_VALID_PLOT_CI = ("n", "square", "circle", "rect")
_VALID_TL_POS = ("lt", "lb", "ld", "td", "l", "d", "n")
_VALID_CL_POS = ("r", "b", "n")
_VALID_TYPES = ("full", "upper", "lower")


def _compute_pairwise_matrix(data, metric_fn):
    """Compute a symmetric pairwise matrix using pairwise deletion of NaNs."""
    cols = data.columns
    n = len(cols)
    matrix = np.full((n, n), np.nan, dtype=float)
    for i in range(n):
        xi = data.iloc[:, i]
        for j in range(i, n):
            xj = data.iloc[:, j]
            mask = xi.notna() & xj.notna()
            if not mask.any():
                continue
            val = metric_fn(xi[mask].to_numpy(), xj[mask].to_numpy())
            matrix[i, j] = val
            matrix[j, i] = val
    return pd.DataFrame(matrix, index=cols, columns=cols)


def compute_association_matrix(data, metric="pearson"):
    """Compute a pairwise association matrix from raw data.

    All metrics use pairwise deletion for missing values: for each column pair
    ``(i, j)``, rows where either column is missing (``NA`` / ``NaN``) are
    dropped before evaluating the metric. Pairs with no complete observations
    yield ``NaN``. Callable metrics therefore receive compacted arrays with the
    missing rows removed (and no index), so order- or lag-dependent metrics
    will see non-contiguous samples; handle missing data yourself before
    calling if that matters.

    Parameters
    ----------
    data : pd.DataFrame or np.ndarray
        Raw data where columns are variables.
    metric : str or callable
        String preset ('pearson', 'spearman', 'kendall', 'dcor') or
        a callable with signature metric(x, y) -> float.

    Returns
    -------
    pd.DataFrame
        NxN symmetric matrix of pairwise associations.
    """
    if isinstance(data, np.ndarray):
        data = pd.DataFrame(data)

    if isinstance(metric, str):
        if metric in ("pearson", "spearman", "kendall"):
            return data.corr(method=metric)
        elif metric == "dcor":
            from ..utils._dcor import distance_correlation

            return _compute_pairwise_matrix(data, distance_correlation)
        else:
            raise ValueError(
                f"Unknown metric preset '{metric}'. "
                f"Use 'pearson', 'spearman', 'kendall', 'dcor', or a callable."
            )
    elif callable(metric):
        return _compute_pairwise_matrix(data, metric)
    else:
        raise TypeError("metric must be a string preset or callable.")


def _warn_pvalue_label_order(pvalues, matrix):
    """Warn when a p-value DataFrame has the matrix's labels in another order.

    ``corrplot`` matches p-values by position, so such a frame is misaligned.
    """
    if not isinstance(pvalues, pd.DataFrame) or pvalues.shape != matrix.shape:
        return
    for axis, mine, theirs in (
        ("rows", matrix.index, pvalues.index),
        ("columns", matrix.columns, pvalues.columns),
    ):
        # pandas Index methods, not list ==, so missing labels (pd.NA) compare
        # safely; this check only warns and must never abort the plot.
        try:
            reordered = (
                not mine.equals(theirs)
                and mine.is_unique
                and theirs.is_unique
                and bool(mine.isin(theirs).all())
                and bool(theirs.isin(mine).all())
            )
        except (TypeError, ValueError):
            reordered = False
        if reordered:
            warnings.warn(
                f"corrplot: the pvalues DataFrame has the matrix's {axis} in a "
                "different order; p-values are matched by position, not label. "
                "Reindex it first, e.g. pvalues.reindex(index=labels, "
                "columns=labels).",
                UserWarning,
                stacklevel=external_stacklevel(),
            )
            return


def _is_precomputed(data):
    """Check if data looks like a pre-computed square matrix."""
    if isinstance(data, pd.DataFrame):
        if data.shape[0] == data.shape[1]:
            if list(data.index) == list(data.columns):
                return True
    elif isinstance(data, np.ndarray):
        # A square ndarray is only treated as precomputed if it is symmetric;
        # otherwise a raw n_samples == n_features observation matrix would be
        # misread as an association matrix. Pass is_corr=False to force raw
        # handling of a symmetric square input.
        if data.ndim == 2 and data.shape[0] == data.shape[1]:
            return bool(np.allclose(data, data.T, equal_nan=True))
    return False


def _detect_range(matrix, is_corr):
    """Detect value range and whether to use diverging colormap."""
    values = matrix.values if isinstance(matrix, pd.DataFrame) else matrix
    vmin_data = np.nanmin(values)
    vmax_data = np.nanmax(values)

    if is_corr is True:
        return -1.0, 1.0, 0.0, True
    elif is_corr is False:
        return vmin_data, vmax_data, None, False

    if vmin_data >= -1.0 and vmax_data <= 1.0:
        if vmin_data < 0:
            return -1.0, 1.0, 0.0, True
    if vmin_data >= 0:
        return vmin_data, vmax_data, None, False
    return vmin_data, vmax_data, 0.0, True


def _reorder_matrix(matrix, order, hclust_method):
    """Reorder matrix rows/columns based on ordering method."""
    if order == "original":
        return matrix, np.arange(len(matrix))
    elif order == "alphabet":
        idx = np.argsort(matrix.columns.astype(str))
        return matrix.iloc[idx, idx], idx
    elif order == "hclust":
        d = distance.pdist(matrix.values)
        d = np.nan_to_num(d, nan=0.0)
        Y = hierarchy.linkage(d, method=hclust_method)
        Z = hierarchy.dendrogram(Y, no_plot=True)
        idx = Z["leaves"]
        return matrix.iloc[idx, idx], idx
    elif order == "FPC":
        eigvals, eigvecs = np.linalg.eigh(np.nan_to_num(matrix.values))
        idx = np.argsort(eigvecs[:, -1])
        return matrix.iloc[idx, idx], idx
    elif order == "AOE":
        eigvals, eigvecs = np.linalg.eigh(np.nan_to_num(matrix.values))
        e1 = eigvecs[:, -1]
        e2 = eigvecs[:, -2] if eigvecs.shape[1] > 1 else np.zeros_like(e1)
        angles = np.arctan2(e2, e1)
        idx = np.argsort(angles)
        return matrix.iloc[idx, idx], idx
    else:
        raise ValueError(f"Unknown order method '{order}'. Use: {_VALID_ORDER}")


def _get_norm(vmin, vmax, vcenter, diverging):
    """Create matplotlib Normalize or TwoSlopeNorm."""
    if diverging and vcenter is not None:
        return mcolors.TwoSlopeNorm(vmin=vmin, vcenter=vcenter, vmax=vmax)
    return mcolors.Normalize(vmin=vmin, vmax=vmax)


# Coefficient-number font sizes. ``scale_numbers=False`` uses the old fixed
# sizes. ``scale_numbers=True`` sizes each number from the drawn geometry:
# - ``method='number'`` (and overlays on glyphs without a size, e.g. 'color'):
#   `pairs_panel`'s one-inch-panel size ``6 + 14 * magnitude``, scaled by the
#   measured cell over pairs_panel's drawn panel width (same share of the cell);
# - overlays on sized glyphs (circle, square, pie): the number's width is
#   _GLYPH_FILL of the glyph's drawn width; when that would be under the 6 pt
#   floor, the number goes just below the glyph instead at the floor size,
#   or stays centred on it when there is no room below inside the cell or
#   the caller fixed its colour (add_coef_col);
# - every number is capped so it never exceeds _MAX_NUMBER_FILL of the cell.
_NUMBER_FONTSIZE_FIXED = 10.0
_COEF_FONTSIZE_FIXED = 8.0
_MIN_NUMBER_FONTSIZE = 6.0
_CELL_RULE_SLOPE = 14.0  # pt at magnitude 1 in a one-inch pairs_panel panel
# pairs_panel's drawn panel (axes) width per inch of figsize / n (measured
# 55-57 pt at 6, 10 and 15 variables, after its tight_layout).
_PAIRS_PANEL_PT_PER_INCH = 56.0
_GLYPH_FILL = 0.75
# Margin to the cell edge (pairs_panel's widest "-1.00" reaches ~0.95).
_MAX_NUMBER_FILL = 0.90
# A number drawn beside (below) a small glyph: gap to the glyph, and the
# margin it keeps to the cell's bottom edge, in cells.
_BESIDE_GAP = 0.04
_BESIDE_MARGIN = 0.04
# Scaled numbers are coloured by sign like pairs_panel's (the theme's
# pos_number / neg_number: Okabe-Ito blue / vermilion in the light theme,
# readable on white even for small |r|) and use regular weight.
# Numbers centred on a coloured glyph are black instead (sign colours read
# poorly on mid-tone fills).
_ON_GLYPH_NUMBER_COLOR = "black"
# ... or white on a glyph darker than this luminance (e.g. the ends of most
# colormaps), where black would be hard to read.
_DARK_GLYPH_LUMINANCE = 0.3
# An explicit add_coef_col this light can't move off its glyph onto white.
_LIGHT_LUMINANCE = 0.8
# Short labels ("1", "5") count as at least this many ems wide, so they can't
# grow taller than the cell.
_MIN_NUMBER_EMS = 1.5
# Number-only default figure: n inches per side plus this (width, height) pad
# for the labels and the colorbar.
_NUMBER_FIG_PAD = (2.4, 1.6)
# ...with the n-inch side capped here, so big matrices don't get huge figures
# (their numbers shrink to the smaller cells instead).
_MAX_NUMBER_FIG_SIDE = 20.0


def _is_corr_like(values, is_corr, from_raw_preset):
    """Whether |value| is already a [0, 1] magnitude (correlation-type input).

    False for ``is_corr=False`` (checked first, so it also applies to raw
    data); True for ``is_corr=True`` or raw data with a preset metric (all
    bounded association measures). Auto-detected otherwise: every finite
    value in [-1, 1], a symmetric matrix and a unit diagonal, so e.g. a
    covariance of returns (~1e-4), a matrix of MI scores or directed edge
    strengths is not mistaken for a correlation matrix just because its
    values are small. A diagonal masked to NaN or zeroed out (common for
    correlation matrices, but also how score matrices come) is no evidence on
    its own, so it also needs a negative entry. When in doubt the answer is
    False: a misread correlation matrix only gets its peak drawn at the
    largest size, while a misread score matrix would have every number
    squashed. The [-1, 1] bound allows floating-point rounding.
    """
    if is_corr is False:
        return False
    if from_raw_preset or is_corr is True:
        return True
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    if finite.size == 0 or np.any(np.abs(finite) > 1.0 + 1e-8):
        return False
    # Correlation matrices are symmetric; compare only pairs where both
    # entries are finite, so a triangle masked to NaN (for type="upper" /
    # "lower") still counts. With a unit diagonal (already strong evidence), a
    # zero-filled triangle (np.triu / np.tril) is a mask too.
    both = np.isfinite(values) & np.isfinite(values.T)
    diag_all = np.diag(values)
    diag_all = diag_all[np.isfinite(diag_all)]
    if diag_all.size and np.allclose(diag_all, 1.0):
        both &= (values != 0) & (values.T != 0)
    if not np.allclose(values[both], values.T[both]):
        return False
    diag = np.diag(values)
    diag = diag[np.isfinite(diag)]
    if diag.size and np.allclose(diag, 1.0):
        return True
    if diag.size == 0 or np.all(diag == 0.0):
        # masked diagonal: no evidence on its own; require a signed entry too
        return bool(np.any(finite < 0))
    return False


def _visible_method(i, j, method, upper, lower, type_, diag):
    """Glyph method drawn in cell (i, j), or None if the cell is not drawn.

    The single source of the `diag` / `type` / upper-lower split visibility
    rules, shared by the glyph loop, `_draw_coefficients` and
    `_numbered_cells` so the number-scale peak can't drift from what is drawn.
    """
    if i == j and diag != "glyph":
        return None
    if upper is not None and lower is not None:
        return _cell_method(i, j, method, upper, lower)
    if type_ == "upper" and i > j:
        return None
    if type_ == "lower" and i < j:
        return None
    return method


def _sig_threshold(sig_level):
    """Largest significance level; an empty list falls back to 0.05."""
    if isinstance(sig_level, (int, float)):
        return sig_level
    return max(sig_level) if len(sig_level) else 0.05


def _numbered_cells(
    n, method, upper, lower, type_, diag, add_coef, pvalues, sig_level, insig
):
    """Boolean (n, n) mask of the cells that get a coefficient number.

    Mirrors the masks in the glyph loop (``method='number'`` cells) and in
    `_draw_coefficients` (the `add_coef` overlay).
    """
    # Thresholds only matter for the insig modes that drop numbers.
    use_p = (
        pvalues is not None
        and np.shape(pvalues) == (n, n)
        and insig in ("blank", "label_sig")
    )
    threshold = _sig_threshold(sig_level) if use_p else None
    mask = np.zeros((n, n), dtype=bool)
    for i in range(n):
        for j in range(n):
            cell_method = _visible_method(i, j, method, upper, lower, type_, diag)
            if cell_method is None:
                continue
            insig_p = use_p and pvalues[i, j] > threshold
            glyph_number = cell_method == "number" and not (
                insig_p and insig == "blank"
            )
            coef_number = add_coef and not (insig_p and insig == "label_sig")
            mask[i, j] = glyph_number or coef_number
    return mask


def _magnitude_scale(values, mask, corr_like):
    """Denominator that maps |value| to [0, 1] for number font scaling.

    Correlation-like input uses |value| directly; anything else divides by
    the largest |value| among the cells that get a number (`mask`), so the
    largest number drawn gets the largest font.
    """
    if corr_like:
        return 1.0
    shown = np.abs(np.asarray(values, dtype=float)[mask])
    shown = shown[np.isfinite(shown)]
    if shown.size == 0 or shown.max() <= 0:
        return 1.0
    return float(shown.max())


def _track_number(
    number_texts, kind, artist, value, mag_scale, extent=None, movable=True
):
    """Record a number artist for `_NumberSizeFitter`.

    Stores its magnitude (0..1), for overlays on a sized glyph the glyph's
    drawn width in data units (one unit is one cell), and whether a number too
    big for its glyph may move below it (False for an explicit `add_coef_col`,
    which may not contrast with the background).
    """
    if mag_scale is not None and number_texts is not None:
        mag = min(abs(value) / mag_scale, 1.0)
        number_texts[kind].append((artist, mag, extent, movable))


def _glyph_text_width(method, abs_norm, shrink):
    """Horizontal room a glyph gives an overlaid number, in data units.

    None for glyphs that use the cell rule instead: 'color', 'shade' and
    'number' fill the cell or have no size, and a +-45 degree 'ellipse' thins
    as ``|r|`` grows, so its horizontal chord would give the strongest values the
    smallest font.
    """
    if method == "circle":
        return max(0.05, abs_norm) * shrink  # the drawn diameter
    if method == "square":
        return max(0.05, abs_norm) * shrink
    if method == "pie":
        return shrink  # always a full circle
    return None


def _cell_rule_fontsize(mag, cell_pt):
    """`pairs_panel`'s text size, scaled to a cell `cell_pt` points wide.

    `pairs_panel` draws ``6 + 14 * magnitude`` pt in a one-inch panel, whose
    drawn width is about _PAIRS_PANEL_PT_PER_INCH; scaling that by the cell
    width gives a number the same share of its cell as in `pairs_panel`, at
    every magnitude. Never below the 6 pt floor.
    """
    pairs_size = _MIN_NUMBER_FONTSIZE + _CELL_RULE_SLOPE * mag
    return max(_MIN_NUMBER_FONTSIZE, pairs_size * cell_pt / _PAIRS_PANEL_PT_PER_INCH)


def _on_glyph_color(fill):
    """Colour for a number centred on a glyph filled with `fill`."""
    if _contrast_mode():
        return contrast_text(fill)
    r, g, b, _ = mcolors.to_rgba(fill)
    dark = 0.299 * r + 0.587 * g + 0.114 * b < _DARK_GLYPH_LUMINANCE
    return "white" if dark else _ON_GLYPH_NUMBER_COLOR


def _is_light(color):
    """Whether a colour is too light to read on the white cell background
    (luminance at or above _LIGHT_LUMINANCE), e.g. an explicit white
    `add_coef_col`, which must then stay on its glyph."""
    r, g, b, _ = mcolors.to_rgba(color)
    return 0.299 * r + 0.587 * g + 0.114 * b >= _LIGHT_LUMINANCE


def _effects_kw(effects):
    """``path_effects`` kwargs: none when empty, so rcParams still apply."""
    return {"path_effects": list(effects)} if effects else {}


def _number_color(value, bg=None):
    """Sign colour of a scaled coefficient number (as `pairs_panel`).

    In the dark theme a colour too faint on a custom *bg* is swapped for a
    readable one; the light theme keeps it.
    """
    color = theme_color(None, "neg_number" if value < 0 else "pos_number")
    return on_background(color, keep_on_light=True, background=bg)


def _cell_width_points(ax, at_draw=False):
    """Width of one matrix cell in points.

    At draw time the axes has already applied its aspect (and any axes
    locator, e.g. an inset), so the current transform is final and must not
    be disturbed. Before a draw, apply the aspect first, except for
    locator-managed axes: ``apply_aspect()`` would reset them to their
    original bounds (the draw-time refit measures those).
    """
    if not at_draw and ax.get_axes_locator() is None:
        ax.apply_aspect()
    x0 = ax.transData.transform((0.0, 0.0))[0]
    x1 = ax.transData.transform((1.0, 0.0))[0]
    return abs(x1 - x0) * 72.0 / ax.figure.dpi


def _text_ems(artist):
    """Width of a text in ems (layout width / font size), at least 1.5."""
    prop = artist.get_fontproperties()
    width, _, _ = text_to_path.get_text_width_height_descent(
        artist.get_text(), prop, ismath=False
    )
    return max(_MIN_NUMBER_EMS, width / prop.get_size_in_points())


def _text_height_ems(artist):
    """Layout height of a one-line text in ems, as matplotlib lays it out.

    Matplotlib makes a line at least as tall as "lp" (ascender + descender).
    """
    prop = artist.get_fontproperties()
    size = prop.get_size_in_points()
    heights = [
        text_to_path.get_text_width_height_descent(s, prop, ismath=False)[1]
        for s in (artist.get_text(), "lp")
    ]
    return max(heights) / size


class _NumberSizeFitter(Artist):
    """Fits scaled number sizes to the cell size, now and at every draw.

    Added to the axes as an invisible child with the lowest zorder, so the
    axes draws it before the numbers. Each render (after ``tight_layout``,
    constrained layout, ``savefig``, a resize) then sizes them from the final
    cell size, not the one at call time. An overlay that doesn't fit inside
    its circle or square is moved just below it (still inside the cell) if
    it fits there and its colour is automatic; the choice is redone with the
    sizes.
    """

    def __init__(self, number_texts, number_cex):
        super().__init__()
        self._number_cex = number_cex
        # (artist, kind, magnitude, glyph width in data units or None, may
        # move below the glyph, width ems, height ems, cell centre). Label
        # sizes in ems don't depend on the cell size: measure them once.
        self._entries = [
            (
                artist,
                kind,
                mag,
                extent,
                movable,
                _text_ems(artist),
                _text_height_ems(artist),
                artist.get_position(),
            )
            for kind, texts in number_texts.items()
            for artist, mag, extent, movable in texts
        ]
        # The size this fitter last gave each artist; a different current size
        # means the caller set it, and that override is left alone.
        self._last_size = {}
        self.set_zorder(-1e9)
        self.set_in_layout(False)

    def fit(self, ax, at_draw=False):
        """Set scaled number font sizes from the drawn cell size (points)."""
        cell_pt = _cell_width_points(ax, at_draw=at_draw)
        lo = _MIN_NUMBER_FONTSIZE
        cex = self._number_cex
        floor = lo * min(cex, 1.0)
        for artist, kind, mag, extent, movable, ems, h_ems, (x, y) in self._entries:
            current = artist.get_fontsize()
            last = self._last_size.get(artist)
            if last is not None and not math.isclose(
                current, last, rel_tol=1e-5, abs_tol=1e-8
            ):
                continue  # the caller resized it after corrplot returned
            size = _cell_rule_fontsize(mag, cell_pt)
            # number_cex stays a relative knob, but never pushes a number past
            # the cell. The floor still wins in tiny cells, scaled down only if
            # number_cex < 1.
            cap = max(_MAX_NUMBER_FILL * cell_pt / ems, floor)
            if kind == "overlay" and extent is not None:
                glyph_size = _GLYPH_FILL * extent * cell_pt / ems
                if glyph_size >= lo:
                    # Fits inside the glyph with a margin: centred on it.
                    size = min(size, glyph_size)
                    self._place(artist, (x, y), "center", on_glyph=True)
                else:
                    # Too small a dot: just below it, at the floor size (the
                    # numbers inside larger glyphs are all at least that, so
                    # size still grows with |r|), kept off the cell's edge.
                    size = lo
                    top = 0.5 * extent + _BESIDE_GAP
                    room_pt = (0.5 - top - _BESIDE_MARGIN) * cell_pt
                    below_cap = room_pt / h_ems
                    if movable and below_cap >= lo * cex:
                        cap = min(cap, below_cap)
                        self._place(artist, (x, y + top), "top", on_glyph=False)
                    else:
                        # No room below it inside the cell (or an explicit
                        # colour that may not show on the background): stay
                        # centred on the glyph, at the floor size.
                        self._place(artist, (x, y), "center", on_glyph=True)
            size = min(size * cex, cap)
            # Only touch sizes that change by more than 1%: set_fontsize marks
            # the artist stale, and a refit during draw must not trigger an
            # endless redraw loop (constrained layout shifts cells by ~0.03%
            # between draws).
            if not math.isclose(current, size, rel_tol=0.01):
                artist.set_fontsize(size)
            self._last_size[artist] = artist.get_fontsize()

    @staticmethod
    def _place(artist, position, va, on_glyph):
        """Move a number and pick its colour, touching only what changes (to
        keep draws stable). Automatic numbers are black on a glyph and in
        their sign colour on white; explicit colours are left alone."""
        if tuple(artist.get_position()) != tuple(position):
            artist.set_position(position)
        if artist.get_verticalalignment() != va:
            artist.set_verticalalignment(va)
        sign_color = getattr(artist, "_corrplot_sign_color", None)
        if sign_color is not None:
            on_color = getattr(
                artist, "_corrplot_on_glyph_color", _ON_GLYPH_NUMBER_COLOR
            )
            color = on_color if on_glyph else sign_color
            if mcolors.to_rgba(artist.get_color()) != mcolors.to_rgba(color):
                artist.set_color(color)

    def draw(self, renderer):
        if self.get_visible() and self.axes is not None:
            self.fit(self.axes, at_draw=True)
        self.stale = False


def _cell_method(i, j, method, upper, lower):
    """Get the rendering method for a specific cell."""
    if upper is not None and lower is not None:
        if i < j:
            return upper
        elif i > j:
            return lower
        return None
    return method


def corrplot(
    data,
    metric="pearson",
    method="circle",
    lower=None,
    upper=None,
    type="full",
    diag="hist",
    is_corr=None,
    order="original",
    hclust_method="complete",
    addrect=None,
    rect_col=None,
    rect_lwd=2,
    vmin=None,
    vmax=None,
    vcenter=None,
    cmap=None,
    col_lim=None,
    pvalues=None,
    sig_level=0.05,
    insig="pch",
    pch="x",
    pch_col=None,
    pch_cex=3,
    low_ci=None,
    upp_ci=None,
    plot_ci="n",
    add_coef=False,
    add_coef_col=None,
    number_cex=1.0,
    number_fmt=".2f",
    addshade="all",
    shade_lwd=1,
    shade_col=None,
    tl_pos=None,
    tl_cex=1.0,
    tl_col=None,
    tl_srt=45,
    tl_offset=0.4,
    colorbar=True,
    cl_pos=None,
    cl_cex=0.8,
    cl_ratio=0.15,
    cl_label=None,
    grid=True,
    grid_color=None,
    na_label="?",
    na_label_col=None,
    title=None,
    title_fontsize=None,
    figsize=None,
    bg=None,
    outline=True,
    outline_col=None,
    shrink=0.9,
    fig_ax=None,
    *,
    scale_numbers=True,
):
    """Plot a correlation/association matrix with glyph encoding.

    Parameters
    ----------
    data : pd.DataFrame or np.ndarray
        Pre-computed NxN association matrix, or raw data (columns = variables).
        If raw data is passed, the matrix is computed using `metric`.
    metric : str or callable
        Metric for computing association matrix from raw data.
        Presets: 'pearson', 'spearman', 'kendall', 'dcor'.
        Or a callable(x, y) -> float.
    method : str
        Glyph method: 'circle', 'square', 'ellipse', 'number', 'color',
        'shade', 'pie'.
    lower : str or None
        Method for lower triangle (overrides `method` for lower half).
    upper : str or None
        Method for upper triangle (overrides `method` for upper half).
    type : str
        Display type: 'full', 'upper', 'lower'. Ignored when both `upper`
        and `lower` are set (the full matrix is drawn).
    diag : str
        Diagonal display: 'names', 'values', 'blank', 'hist', 'glyph'. Note
        'hist' requires raw data; with a precomputed matrix it renders blank
        (variable names still appear on the tick labels) — use 'names' or
        'values' for precomputed input. Use 'glyph' to draw the diagonal as
        an ordinary cell, with the same `method` and colormap as the rest of
        the matrix; this is the right choice for a *directed* matrix (e.g. a
        cause→effect adjacency or edge-stability matrix) where the diagonal
        is real data — a self-loop — rather than the trivial 1.0 of a
        correlation matrix. Significance markers and confidence-interval
        overlays are still skipped on the diagonal. With an upper/lower split
        the diagonal is left blank instead: it belongs to neither half, so
        there is no "ordinary cell" method to borrow.
    is_corr : bool or None
        If None, auto-detect whether data is correlation-like ([-1, 1]).
        If True, force [-1, 1] range with diverging cmap.
    order : str
        Reordering: 'original', 'hclust', 'AOE', 'FPC', 'alphabet'.
    hclust_method : str
        Linkage method for hierarchical clustering.
    addrect : int or None
        Number of cluster rectangles to draw (requires order='hclust').
    rect_col : str or None
        Cluster rectangle border color. Default: the theme's foreground
        (black in the light theme).
    rect_lwd : float
        Cluster rectangle line width.
    vmin, vmax : float or None
        Value range for color/size mapping. Auto-detected if None.
    vcenter : float or None
        Center value for diverging colormap.
    cmap : str or Colormap or None
        Colormap. Auto-selected if None: the theme's diverging or sequential
        map ('RdBu_r' / 'viridis' in the light theme).
    col_lim : tuple or None
        Alias for (vmin, vmax).
    pvalues : np.ndarray or pd.DataFrame or None
        NxN p-value matrix for significance overlay, matched to the
        variables by position (in the order of ``data``, before ``order``
        reorders them), not by label. A DataFrame with the same labels in
        another order warns.
    sig_level : float or list
        Significance threshold(s). List for multi-level stars [0.001, 0.01, 0.05].
    insig : str
        How to mark insignificant cells: 'pch', 'p-value', 'blank', 'n', 'label_sig'.
    pch : str
        Character for insig='pch' (default 'x').
    pch_col : str or None
        Color for pch character. Default: the theme's foreground (black in
        the light theme).
    pch_cex : float
        Size multiplier for pch character.
    low_ci, upp_ci : np.ndarray or pd.DataFrame or None
        Lower/upper confidence interval bound matrices.
    plot_ci : str
        CI visualization: 'n', 'square', 'circle', 'rect'.
    add_coef : bool
        Overlay coefficient numbers on glyphs.
    add_coef_col : str or None
        Color for coefficient overlay text. None (default) colours each number
        by sign like `pairs_panel` (blue positive, vermilion negative) with
        `scale_numbers`, and in the theme's foreground (black in the light
        theme) without; a colour passed here always wins.
    number_cex : float
        Size multiplier for coefficient numbers.
    number_fmt : str
        Format string for numbers (e.g., '.2f', '.1%').
    addshade : str
        Shade direction for method='shade': 'negative', 'positive', 'all'.
    shade_lwd : float
        Shade line width.
    shade_col : str or None
        Shade line color. Default: the theme's ``shade`` colour (white in the
        light theme).
    tl_pos : str or None
        Label position: 'lt' (left and top), 'lb' (left and bottom), 'td'
        (top), 'l' (left), 'ld' (left and diagonal), 'd' (diagonal) or 'n'
        (none). Diagonal labels sit beside the diagonal cells in the empty
        half of the plot, so 'd' needs ``type='upper'`` or ``type='lower'``
        and 'ld' needs ``type='lower'`` (neither works with an
        `upper`/`lower` split). Auto if None: 'lb' for ``type='lower'``,
        else 'lt'.
    tl_cex : float
        Label font size multiplier.
    tl_col : str or None
        Label color. Default: the theme's foreground (black in the light
        theme).
    tl_srt : float
        Label rotation in degrees.
    tl_offset : float
        Gap between the labels and the matrix, in tens of points (the default
        0.4 is 4 pt).
    colorbar : bool
        Show colorbar.
    cl_pos : str or None
        Colorbar position: 'r' (right), 'b' (bottom), 'n' (none). Auto if
        None: 'b' with diagonal labels on a lower triangle (they rise to the
        right, where long names would reach a right-hand colorbar), else 'r'.
    cl_cex : float
        Colorbar label size.
    cl_ratio : float
        Colorbar width ratio.
    cl_label : str or None
        Colorbar title.
    grid : bool
        Show grid lines between cells.
    grid_color : str or None
        Grid line color. Auto if None.
    na_label : str
        Label for NaN cells ('?' or 'square').
    na_label_col : str or None
        Color for NA labels. Default: the theme's foreground (black in the
        light theme).
    title : str or None
        Plot title.
    title_fontsize : float or None
        Title font size.
    figsize : tuple or None
        Figure size (width, height).
    bg : str or None
        Background color. Default: the theme's background (white in the
        light theme).
    outline : bool
        Draw outline on glyphs.
    outline_col : str or None
        Outline color. Default: the theme's ``glyph_outline`` colour (black in
        the light theme).
    shrink : float
        Maximum glyph size as fraction of cell (0 to 1).
    fig_ax : tuple or None
        (fig, ax) to draw on existing axes.
    scale_numbers : bool
        Scale the font size of coefficient numbers (``method='number'`` and the
        `add_coef` overlay) with the cell's magnitude, so strong values stand
        out and weak ones shrink (like `pairs_panel`'s `scale_text`). The
        magnitude is ``|value|`` for correlation-type input: raw data with a
        preset `metric`, ``is_corr=True``, or (with ``is_corr=None``) a matrix
        whose values lie in [-1, 1], that is symmetric and whose diagonal is 1
        (or all NaN / all 0 with at least one negative value); pass
        ``is_corr=True`` to force it.
        Otherwise (covariances, MI scores, ``is_corr=False`` even for raw data,
        ...) it is ``|value|`` divided by the largest ``|value|`` among the
        cells that get a number, so the largest number drawn gets the largest
        font; hidden cells (the diagonal, the other triangle, insignificant
        blanks) don't count. Sizes follow the drawn geometry, measured once
        the layout is final: ``method='number'`` uses `pairs_panel`'s size
        for a one-inch panel, ``6 + 14 * magnitude`` pt, scaled by the cell
        width over that panel's drawn width (about 56 pt) and kept at 6 pt or
        more, so a number fills the same share of its cell as in
        `pairs_panel`; an `add_coef` overlay on a circle, square or pie fits
        inside its glyph (about 75% of the glyph's drawn width), and when
        that would be under 6 pt (small ``|r|``) it goes just below the glyph,
        inside the cell, at 6 pt (it stays centred on the glyph when the cell
        has no room below it, or when `add_coef_col` is set, since that
        colour may not show on the background); an overlay on 'ellipse',
        'color' or 'shade' uses the cell rule. All sizes are times
        `number_cex`, and no number grows past 90% of the cell width.
        Scaled numbers also take `pairs_panel`'s look: regular weight and
        coloured by sign (blue positive, vermilion negative); an explicit
        `add_coef_col` still sets the overlay colour. It also outlines the
        ``diag='hist'`` bars in black, as in `pairs_panel`, whether or not
        the plot shows numbers.
        The fit is redone at every draw, so it follows later layout changes
        (``tight_layout``, constrained layout, resizing). With
        ``figsize=None``, a plot that shows numbers (``method='number'`` only,
        or any glyph with `add_coef`) defaults to about an inch per cell
        (``n + 2.4`` by ``n + 1.6`` inches, with ``n`` capped at 20), like
        `pairs_panel`; glyph plots
        without numbers keep ``max(6, 0.6 n)``. Set False for the old look:
        fixed size (10 pt / 8 pt times `number_cex`), bold colormap-coloured
        (or black) numbers, black overlays, the old default figure size and
        unoutlined ``diag='hist'`` bars.
        Only the cell
        coefficients scale: the ``diag='values'`` labels, significance marks
        and axis labels keep their fixed sizes (scale ``diag='values'`` with
        `tl_cex`, or use ``diag='glyph'`` to draw the diagonal as scaled
        cells).

    Returns
    -------
    tuple
        (fig, ax, matrix) where matrix is the association matrix (pd.DataFrame).
    """
    # --- Colours left as None come from the active theme ---
    rect_col = rect_col if rect_col is not None else tweak("rect_col")
    rect_col = theme_color(rect_col, "foreground")
    # default-coloured marks over glyphs get a halo in the dark theme
    bg = theme_color(bg, "background")
    pch_effects = glyph_text_effects(8 * pch_cex, bg) if pch_col is None else []
    if pch_col is None:
        pch_col = on_background(
            theme_color(None, "foreground"), keep_on_light=True, background=bg
        )
    shade_col = theme_color(shade_col, "shade")
    tl_col = theme_color(tl_col, "foreground")
    na_label_col = theme_color(na_label_col, "foreground")
    outline_col = theme_color(outline_col, "glyph_outline")

    # --- Argument validation ---
    if method not in _VALID_METHODS:
        raise ValueError(f"Unknown method '{method}'. Use one of: {_VALID_METHODS}")
    for name, val in (("lower", lower), ("upper", upper)):
        if val is not None and val not in _VALID_METHODS:
            raise ValueError(
                f"Unknown {name} method '{val}'. Use one of: {_VALID_METHODS}"
            )
    if insig not in _VALID_INSIG:
        raise ValueError(f"Unknown insig '{insig}'. Use one of: {_VALID_INSIG}")
    if diag not in _VALID_DIAG:
        raise ValueError(f"Unknown diag '{diag}'. Use one of: {_VALID_DIAG}")
    if plot_ci not in _VALID_PLOT_CI:
        raise ValueError(f"Unknown plot_ci '{plot_ci}'. Use one of: {_VALID_PLOT_CI}")
    if type not in _VALID_TYPES:
        raise ValueError(f"Unknown type '{type}'. Use one of: {_VALID_TYPES}")
    if tl_pos is not None and tl_pos not in _VALID_TL_POS:
        raise ValueError(f"Unknown tl_pos '{tl_pos}'. Use one of: {_VALID_TL_POS}")
    if cl_pos is not None and cl_pos not in _VALID_CL_POS:
        raise ValueError(f"Unknown cl_pos '{cl_pos}'. Use one of: {_VALID_CL_POS}")
    if tl_pos in ("ld", "d") and (
        type == "full" or (upper is not None and lower is not None)
    ):
        raise ValueError(
            f"tl_pos='{tl_pos}' draws labels beside the diagonal, which needs "
            "type='upper' or type='lower' (and no upper/lower split); use "
            "diag='names' to show names on the diagonal of a full matrix"
        )
    if tl_pos == "ld" and type == "upper":
        # an upper triangle's diagonal labels sit left of the diagonal, on the
        # same side as the left labels, so every name would be drawn twice
        raise ValueError(
            "tl_pos='ld' needs type='lower'; for type='upper' use tl_pos='d' "
            "(diagonal labels only) or 'lt'"
        )

    # --- Input handling ---
    # A precomputed matrix is used as-is. `is_corr=False` only affects the color
    # range/colormap (sequential vs. diverging), not whether to treat the input
    # as precomputed -- otherwise passing a precomputed non-correlation matrix
    # (e.g. dcor) with is_corr=False would recompute Pearson of its columns.
    # The escape hatch for the raw-vs-matrix ambiguity applies only to a
    # symmetric square ndarray (a labeled DataFrame is always unambiguous).
    force_raw = is_corr is False and isinstance(data, np.ndarray)
    from_raw_preset = False
    if _is_precomputed(data) and not force_raw:
        matrix = pd.DataFrame(data).copy()
    else:
        matrix = compute_association_matrix(data, metric)
        from_raw_preset = isinstance(metric, str)

    if not isinstance(matrix, pd.DataFrame):
        matrix = pd.DataFrame(matrix)
    # Before integer labels are renamed V0, V1, ...: a p-value frame keeps them.
    _warn_pvalue_label_order(pvalues, matrix)
    if matrix.columns.dtype == np.int64:
        matrix.columns = [f"V{i}" for i in range(len(matrix.columns))]
        matrix.index = matrix.columns

    n = len(matrix)

    # --- col_lim alias ---
    if col_lim is not None:
        if vmin is None:
            vmin = col_lim[0]
        if vmax is None:
            vmax = col_lim[1]

    # --- Range detection ---
    auto_vmin, auto_vmax, auto_vcenter, diverging = _detect_range(matrix, is_corr)
    if vmin is None:
        vmin = auto_vmin
    if vmax is None:
        vmax = auto_vmax
    if vcenter is None:
        vcenter = auto_vcenter
    diverging = vcenter is not None

    # --- Colormap ---
    if cmap is None:
        cmap = theme_color(None, "diverging_cmap" if diverging else "sequential_cmap")
    if isinstance(cmap, str):
        cmap = plt.get_cmap(cmap)

    if diverging and (vcenter <= vmin or vcenter >= vmax):
        # matplotlib's TwoSlopeNorm would fail with "vmin, vcenter, and vmax
        # must be in ascending order"; say which value is out of place.
        # Written so NaN limits (e.g. an all-NaN matrix) pass through as before.
        raise ValueError(
            f"corrplot draws a diverging colour scale centred at vcenter="
            f"{vcenter:g}, which must lie strictly between vmin={vmin:g} and "
            f"vmax={vmax:g}"
            + (
                " (vcenter defaults to 0 for this data)"
                if auto_vcenter is not None and vcenter == auto_vcenter
                else ""
            )
            + "; widen the colour limits (vmin, vmax or col_lim) to include it, "
            "or pass a vcenter inside them"
        )
    norm = _get_norm(vmin, vmax, vcenter, diverging)

    # --- Ordering ---
    matrix, order_idx = _reorder_matrix(matrix, order, hclust_method)

    # Reorder p-values and CI matrices to match
    if pvalues is not None:
        pvalues = np.asarray(pvalues)
        if pvalues.shape == (n, n):
            pvalues = pvalues[np.ix_(order_idx, order_idx)]

    if low_ci is not None:
        low_ci = np.asarray(low_ci)[np.ix_(order_idx, order_idx)]
    if upp_ci is not None:
        upp_ci = np.asarray(upp_ci)[np.ix_(order_idx, order_idx)]

    # --- Number font scale (after reordering, so pvalues line up) ---
    mag_scale = None
    number_texts = {"number": [], "overlay": []}
    glyph_extents = {}  # (i, j) -> glyph width in data units, for overlays
    if scale_numbers:
        numbered = _numbered_cells(
            n, method, upper, lower, type, diag, add_coef, pvalues, sig_level, insig
        )
        corr_like = _is_corr_like(matrix.values, is_corr, from_raw_preset)
        mag_scale = _magnitude_scale(matrix.values, numbered, corr_like)

    # --- Figure setup ---
    if fig_ax is not None:
        fig, ax = fig_ax
    else:
        if figsize is None:
            number_only = (
                upper == lower == "number"
                if upper is not None and lower is not None
                else method == "number"
            )
            if scale_numbers and (number_only or add_coef):
                # Plots that show numbers (alone or on glyphs): about an inch
                # per cell (like pairs_panel), plus room for the labels and
                # the colorbar.
                side = min(n * 1.0, _MAX_NUMBER_FIG_SIDE)
                figsize = (side + _NUMBER_FIG_PAD[0], side + _NUMBER_FIG_PAD[1])
            else:
                size = max(6, n * 0.6)
                figsize = (size, size)
        fig, ax = plt.subplots(1, 1, figsize=figsize, facecolor=bg)

    ax.set_facecolor(bg)
    ax.set_aspect("equal")

    # --- Determine render mode ---
    has_split = upper is not None and lower is not None
    labels = list(matrix.columns)

    # --- Default tl_pos ---
    if tl_pos is None:
        if type == "full" or has_split:
            tl_pos = "lt"
        elif type == "lower":
            tl_pos = "lb"  # left + bottom for lower triangle
        elif type == "upper":
            tl_pos = "lt"  # left + top for upper triangle

    # --- Default cl_pos ---
    # ``colorbar=False`` suppresses the colorbar for every glyph method. It used
    # to be ignored for the colour-only methods ('color', 'shade') on the theory
    # that they are unreadable without a scale -- but that silently overrode an
    # explicit argument, so the caller had to reach for ``cl_pos='n'`` instead.
    # Lower-triangle diagonal labels rise up and to the right, so the last
    # ones would run into a colour bar on the right: put it below instead.
    diag_labels_up = tl_pos in ("ld", "d") and type == "lower"
    if cl_pos is None:
        cl_pos = "b" if diag_labels_up else "r"
    if not colorbar:
        cl_pos = "n"

    # --- Default grid_color ---
    if grid_color is None:
        grid_color = theme_color(None, "muted" if method != "color" else "background")

    # --- Glyph rendering ---
    patches = []
    colors = []
    shade_lines = []

    for i in range(n):
        for j in range(n):
            # The diagonal is skipped (handled separately) unless diag="glyph"
            # asks for it to be drawn like any other cell.
            cell_method = _visible_method(i, j, method, upper, lower, type, diag)
            if cell_method is None:
                continue

            value = matrix.iloc[i, j]

            # NA handling
            if np.isnan(value):
                if na_label == "square":
                    patch = Rectangle((j - 0.5, i - 0.5), 1, 1, linewidth=0.5)
                    patch.set_facecolor(na_label_col)
                    patch.set_edgecolor("none")
                    ax.add_patch(patch)
                else:
                    ax.text(
                        j,
                        i,
                        na_label,
                        ha="center",
                        va="center",
                        fontsize=10 * tl_cex,
                        color=na_label_col,
                    )
                continue

            # Handle insig='blank': skip rendering non-significant cells
            if pvalues is not None and insig == "blank":
                if pvalues[i, j] > _sig_threshold(sig_level):
                    continue

            # Normalize value for size encoding
            norm_val = np.clip(norm(value), 0, 1)
            abs_norm = np.clip(abs(norm_val - 0.5) * 2 if diverging else norm_val, 0, 1)

            _render_glyph(
                ax,
                j,
                i,
                value,
                norm_val,
                abs_norm,
                cell_method,
                shrink,
                outline,
                outline_col,
                cmap,
                norm,
                addshade,
                shade_lwd,
                shade_col,
                shade_lines,
                patches,
                colors,
                number_cex,
                number_fmt,
                mag_scale,
                number_texts,
                glyph_extents,
                bg,
            )

    # Add patch collection
    if patches:
        col = PatchCollection(
            patches,
            array=np.array(colors),
            cmap=cmap,
            norm=norm,
            edgecolors=outline_col if outline else "none",
            linewidths=theme_color(None, "glyph_outline_width") if outline else 0,
        )
        ax.add_collection(col)

    # Add shade lines
    for line in shade_lines:
        ax.add_line(line)

    # --- Significance overlay ---
    if pvalues is not None and insig != "n" and insig != "blank":
        _draw_significance(
            ax,
            matrix,
            pvalues,
            sig_level,
            insig,
            pch,
            pch_col,
            pch_cex,
            type,
            upper,
            lower,
            has_split,
            n,
            number_cex,
            number_fmt,
            cmap,
            norm,
            text_effects=pch_effects,
        )

    # --- Confidence interval overlay ---
    if low_ci is not None and upp_ci is not None and plot_ci != "n":
        _draw_ci(
            ax,
            low_ci,
            upp_ci,
            plot_ci,
            n,
            type,
            upper,
            lower,
            has_split,
            shrink,
            norm,
            outline_col,
        )

    # --- Coefficient overlay ---
    if add_coef:
        _draw_coefficients(
            ax,
            matrix,
            n,
            type,
            upper,
            lower,
            has_split,
            add_coef_col,
            number_cex,
            number_fmt,
            pvalues,
            sig_level,
            insig,
            diag,
            mag_scale,
            number_texts,
            glyph_extents,
            cmap,
            norm,
            bg,
        )

    # --- Diagonal ---
    _draw_diagonal(
        ax,
        matrix,
        diag,
        n,
        labels,
        tl_cex,
        tl_col,
        number_fmt,
        data if not _is_precomputed(data) else None,
        order_idx,
        cmap,
        norm,
        shrink,
        hist_edgecolor=(
            tweak("hist_edge", theme_color(None, "foreground"))
            if scale_numbers
            else "none"
        ),
        bg=bg,
    )

    # --- Cluster rectangles ---
    if addrect is not None and order == "hclust":
        _draw_cluster_rects(ax, matrix, addrect, hclust_method, n, rect_col, rect_lwd)

    # --- Grid ---
    if grid:
        _draw_grid(ax, n, type, upper, lower, has_split, grid_color)

    # --- Axis limits ---
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(n - 0.5, -0.5)
    for spine in ax.spines.values():
        spine.set_visible(False)

    # --- Labels via tick labels (always outside axes) ---
    diag_texts = _draw_labels(
        ax,
        labels,
        n,
        tl_pos,
        tl_cex,
        tl_col,
        tl_srt,
        tl_offset,
        type,
        has_split,
    )

    # --- Colorbar ---
    if cl_pos != "n":
        _draw_colorbar(
            ax,
            fig,
            cmap,
            norm,
            cl_pos,
            cl_cex,
            cl_ratio,
            cl_label,
            vmin,
            vmax,
            diverging,
            patches,
            colors,
        )

    # --- Title ---
    if title:
        fontsize = title_fontsize or 14 * tl_cex
        ax.set_title(title, fontsize=fontsize, pad=20)

    # Only auto-layout figures we created; a user-supplied fig_ax may be part of a
    # larger multi-subplot layout that tight_layout would disrupt.
    if fig_ax is None:
        fig.tight_layout()
    if title and diag_labels_up:
        # The title layout only avoids tick labels; lift it above the diagonal
        # labels too. Re-measure after each tight_layout, which rescales cells.
        for _ in range(3 if fig_ax is None else 1):
            rise = _points_above_axes(ax, fig, diag_texts)
            ax.set_title(title, fontsize=fontsize, pad=max(20, rise + 6))
            if fig_ax is None:
                fig.tight_layout()
    # Scaled number sizes depend on the final cell size: fit them now (so the
    # returned artists have sizes) and again at every draw, after any later
    # layout change such as a caller's tight_layout().
    if any(number_texts.values()):
        fitter = _NumberSizeFitter(number_texts, number_cex)
        fitter.fit(ax)
        ax.add_artist(fitter)
    return fig, ax, matrix


def _render_glyph(
    ax,
    x,
    y,
    value,
    norm_val,
    abs_norm,
    method,
    shrink,
    outline,
    outline_col,
    cmap,
    norm,
    addshade,
    shade_lwd,
    shade_col,
    shade_lines,
    patches,
    colors,
    number_cex,
    number_fmt,
    mag_scale=None,
    number_texts=None,
    glyph_extents=None,
    bg=None,
):
    """Render a single glyph at position (x, y)."""
    if glyph_extents is not None:
        glyph_extents[(y, x)] = _glyph_text_width(method, abs_norm, shrink)
    if method == "circle":
        radius = max(0.05, abs_norm) * shrink / 2
        patch = Circle((x, y), radius=radius)
        patches.append(patch)
        colors.append(value)

    elif method == "square":
        side = max(0.05, abs_norm) * shrink
        offset = (1 - side) / 2
        patch = Rectangle((x - 0.5 + offset, y - 0.5 + offset), side, side)
        patches.append(patch)
        colors.append(value)

    elif method == "ellipse":
        rotate = -45 if value >= 0 else 45
        height = shrink - abs_norm * shrink
        height = max(height, 0.05 * shrink)
        patch = Ellipse((x, y), width=1 * shrink, height=height, angle=rotate)
        patches.append(patch)
        colors.append(value)

    elif method == "color":
        patch = Rectangle((x - 0.5, y - 0.5), 1, 1)
        patches.append(patch)
        colors.append(value)

    elif method == "number":
        if mag_scale is not None:
            # scale_numbers: pairs_panel's look (sign colour, regular weight)
            color, weight = _number_color(value, bg), "normal"
        else:
            rgba = cmap(norm(value))
            color = on_background(rgba, background=bg)
            weight = "bold"
        text = format(value, number_fmt)
        artist = ax.text(
            x,
            y,
            text,
            ha="center",
            va="center",
            fontsize=_NUMBER_FONTSIZE_FIXED * number_cex,
            color=color,
            fontweight=weight,
        )
        _track_number(number_texts, "number", artist, value, mag_scale)

    elif method == "shade":
        patch = Rectangle((x - 0.5, y - 0.5), 1, 1)
        patches.append(patch)
        colors.append(value)
        should_shade = (
            addshade == "all"
            or (addshade == "negative" and value < 0)
            or (addshade == "positive" and value >= 0)
        )
        if should_shade:
            n_lines = 4
            for k in range(n_lines):
                frac = (k + 1) / (n_lines + 1)
                if value < 0:
                    x0, y0 = x - 0.5 + frac, y - 0.5
                    x1, y1 = x - 0.5, y - 0.5 + frac
                else:
                    x0, y0 = x - 0.5, y - 0.5 + (1 - frac)
                    x1, y1 = x - 0.5 + frac, y + 0.5
                line = Line2D(
                    [x0, x1],
                    [y0, y1],
                    color=shade_col,
                    linewidth=shade_lwd,
                    solid_capstyle="butt",
                )
                shade_lines.append(line)

    elif method == "pie":
        angle = 360 * abs_norm
        if value >= 0:
            patch1 = Wedge((x, y), shrink / 2, 90 - angle, 90)
            patch2 = Wedge((x, y), shrink / 2, 90, 90 + (360 - angle))
        else:
            patch1 = Wedge((x, y), shrink / 2, 90, 90 + angle)
            patch2 = Wedge((x, y), shrink / 2, 90 + angle, 90 + 360)
        patches.append(patch1)
        colors.append(value)
        patches.append(patch2)
        colors.append(np.nan)


def _draw_significance(
    ax,
    matrix,
    pvalues,
    sig_level,
    insig,
    pch,
    pch_col,
    pch_cex,
    type_,
    upper,
    lower,
    has_split,
    n,
    number_cex,
    number_fmt,
    cmap,
    norm,
    text_effects=(),
):
    """Draw significance markers (*text_effects*: path effects of the text)."""
    if isinstance(sig_level, (int, float)):
        sig_levels = [sig_level]
    else:
        sig_levels = sorted(sig_level)

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if has_split:
                cell_method = _cell_method(i, j, None, upper, lower)
                if cell_method is None:
                    continue
            else:
                if type_ == "upper" and i > j:
                    continue
                if type_ == "lower" and i < j:
                    continue

            p = pvalues[i, j]
            max_sig = sig_levels[-1] if sig_levels else 0.05

            if insig == "pch":
                if p > max_sig:
                    ax.text(
                        j,
                        i,
                        pch,
                        ha="center",
                        va="center",
                        fontsize=8 * pch_cex,
                        color=pch_col,
                        fontweight=tweak("pch_weight", "bold"),
                        zorder=5,
                        **_effects_kw(text_effects),
                    )

            elif insig == "p-value":
                if p > max_sig:
                    ax.text(
                        j,
                        i,
                        format(p, number_fmt),
                        ha="center",
                        va="center",
                        fontsize=7 * number_cex,
                        color=pch_col,
                        zorder=5,
                        **_effects_kw(text_effects),
                    )

            elif insig == "label_sig":
                if p <= max_sig:
                    stars = _get_stars(p, sig_levels)
                    ax.text(
                        j,
                        i,
                        stars,
                        ha="center",
                        va="center",
                        fontsize=8 * pch_cex,
                        color=pch_col,
                        zorder=5,
                        **_effects_kw(text_effects),
                    )


def _get_stars(p, sig_levels):
    """Get significance stars based on p-value and thresholds."""
    sorted_levels = sorted(sig_levels)
    stars = ""
    for level in sorted_levels:
        if p <= level:
            stars += "*"
    return stars if stars else ""


def _draw_ci(
    ax,
    low_ci,
    upp_ci,
    plot_ci,
    n,
    type_,
    upper,
    lower,
    has_split,
    shrink,
    norm,
    outline_col,
):
    """Draw confidence interval overlays."""
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if has_split:
                cell_method = _cell_method(i, j, None, upper, lower)
                if cell_method is None:
                    continue
            else:
                if type_ == "upper" and i > j:
                    continue
                if type_ == "lower" and i < j:
                    continue

            lo = norm(np.clip(low_ci[i, j], norm.vmin, norm.vmax))
            hi = norm(np.clip(upp_ci[i, j], norm.vmin, norm.vmax))
            if np.isnan(lo) or np.isnan(hi):
                continue
            lo_size = np.clip(abs(lo - 0.5) * 2, 0, 1)
            hi_size = np.clip(abs(hi - 0.5) * 2, 0, 1)

            if plot_ci == "circle":
                outer_r = max(0.05, hi_size) * shrink / 2
                inner_r = max(0.02, lo_size) * shrink / 2
                outer = Circle(
                    (j, i),
                    radius=outer_r,
                    fill=False,
                    edgecolor=outline_col,
                    linewidth=1,
                    linestyle="--",
                    zorder=4,
                )
                inner = Circle(
                    (j, i),
                    radius=inner_r,
                    fill=False,
                    edgecolor=outline_col,
                    linewidth=1,
                    linestyle=":",
                    zorder=4,
                )
                ax.add_patch(outer)
                ax.add_patch(inner)

            elif plot_ci == "square":
                outer_s = max(0.05, hi_size) * shrink
                inner_s = max(0.02, lo_size) * shrink
                outer_off = (1 - outer_s) / 2
                inner_off = (1 - inner_s) / 2
                outer = Rectangle(
                    (j - 0.5 + outer_off, i - 0.5 + outer_off),
                    outer_s,
                    outer_s,
                    fill=False,
                    edgecolor=outline_col,
                    linewidth=1,
                    linestyle="--",
                    zorder=4,
                )
                inner = Rectangle(
                    (j - 0.5 + inner_off, i - 0.5 + inner_off),
                    inner_s,
                    inner_s,
                    fill=False,
                    edgecolor=outline_col,
                    linewidth=1,
                    linestyle=":",
                    zorder=4,
                )
                ax.add_patch(outer)
                ax.add_patch(inner)

            elif plot_ci == "rect":
                rect_h = 0.6 * shrink
                rect_w = (hi_size - lo_size) * shrink
                rect_x = j - rect_w / 2
                rect_y = i - rect_h / 2
                rect = Rectangle(
                    (rect_x, rect_y),
                    max(rect_w, 0.05),
                    rect_h,
                    fill=False,
                    edgecolor=outline_col,
                    linewidth=1.5,
                    linestyle="-",
                    zorder=4,
                )
                ax.add_patch(rect)


def _draw_coefficients(
    ax,
    matrix,
    n,
    type_,
    upper,
    lower,
    has_split,
    add_coef_col,
    number_cex,
    number_fmt,
    pvalues,
    sig_level,
    insig,
    diag="names",
    mag_scale=None,
    number_texts=None,
    glyph_extents=None,
    cmap=None,
    norm=None,
    bg=None,
):
    """Overlay coefficient numbers on glyphs."""
    for i in range(n):
        for j in range(n):
            # diag="glyph" draws the diagonal as an ordinary cell, so it gets
            # a coefficient like every other cell. The overlay only needs
            # visibility, not the glyph method, hence the placeholder.
            if _visible_method(i, j, "overlay", upper, lower, type_, diag) is None:
                continue

            # Skip if insig='label_sig' and not significant
            if pvalues is not None and insig == "label_sig":
                if pvalues[i, j] > _sig_threshold(sig_level):
                    continue

            value = matrix.iloc[i, j]
            if np.isnan(value):
                continue

            sign_color = None
            effects = []
            if add_coef_col is not None:
                color = add_coef_col
            elif mag_scale is not None:
                # Black (white on a dark fill) on the coloured glyph; the
                # fitter switches to the sign colour when it moves the number
                # onto white below a small dot.
                sign_color = _number_color(value, bg)
                color = _ON_GLYPH_NUMBER_COLOR
                if cmap is not None and norm is not None:
                    color = _on_glyph_color(plt.get_cmap(cmap)(norm(value)))
            else:
                color = on_background(
                    theme_color(None, "foreground"), keep_on_light=True, background=bg
                )
                effects = glyph_text_effects(_COEF_FONTSIZE_FIXED * number_cex, bg)
            text = format(value, number_fmt)
            artist = ax.text(
                j,
                i,
                text,
                ha="center",
                va="center",
                fontsize=_COEF_FONTSIZE_FIXED * number_cex,
                color=color,
                fontweight="normal",
                zorder=6,
                **_effects_kw(effects),
            )
            artist._corrplot_sign_color = sign_color
            artist._corrplot_on_glyph_color = color
            extent = (glyph_extents or {}).get((i, j))
            _track_number(
                number_texts,
                "overlay",
                artist,
                value,
                mag_scale,
                extent,
                movable=add_coef_col is None or not _is_light(add_coef_col),
            )


def _draw_diagonal(
    ax,
    matrix,
    diag,
    n,
    labels,
    tl_cex,
    tl_col,
    number_fmt,
    raw_data,
    order_idx,
    cmap,
    norm,
    shrink,
    hist_edgecolor="none",
    bg=None,
):
    """Render diagonal cells."""
    # "glyph": the main glyph loop already drew the diagonal as an ordinary
    # cell, so there is nothing to overlay here.
    if diag in ("blank", "glyph"):
        return

    for i in range(n):
        if diag == "names":
            ax.text(
                i,
                i,
                labels[i],
                ha="center",
                va="center",
                fontsize=10 * tl_cex,
                color=tl_col,
                fontweight="bold",
            )
        elif diag == "values":
            value = matrix.iloc[i, i]
            text = format(value, number_fmt)
            color = on_background(cmap(norm(value)), keep_on_light=True, background=bg)
            ax.text(
                i,
                i,
                text,
                ha="center",
                va="center",
                fontsize=9 * tl_cex,
                color=color,
                fontweight="bold",
            )
        elif diag == "hist":
            if raw_data is not None and isinstance(raw_data, pd.DataFrame):
                orig_col_idx = order_idx[i]
                col_data = raw_data.iloc[:, orig_col_idx].dropna().values
                pad = 0.05
                inset_ax = ax.inset_axes(
                    [i - 0.5 + pad, i - 0.5 + pad, 1 - 2 * pad, 1 - 2 * pad],
                    transform=ax.transData,
                )
                # With scale_numbers, bars are outlined as pairs_panel's
                # histograms (same edge colour, default patch line width);
                # without, no outline as before.
                inset_ax.hist(
                    col_data, bins=15, color="steelblue", edgecolor=hist_edgecolor
                )
                inset_ax.set_xticks([])
                inset_ax.set_yticks([])
                for spine in inset_ax.spines.values():
                    spine.set_visible(False)
            # No raw data — leave diagonal blank (names already on tick labels)
            else:
                pass


def _draw_cluster_rects(ax, matrix, addrect, hclust_method, n, rect_col, rect_lwd):
    """Draw rectangles around hierarchical clusters."""
    d = distance.pdist(matrix.values)
    d = np.nan_to_num(d, nan=0.0)
    Y = hierarchy.linkage(d, method=hclust_method)
    clusters = hierarchy.fcluster(Y, t=addrect, criterion="maxclust")

    seen = {}
    for idx, cl in enumerate(clusters):
        if cl not in seen:
            seen[cl] = [idx, idx]
        else:
            seen[cl][0] = min(seen[cl][0], idx)
            seen[cl][1] = max(seen[cl][1], idx)

    for cl, (start, end) in seen.items():
        rect = Rectangle(
            (start - 0.5, start - 0.5),
            end - start + 1,
            end - start + 1,
            fill=False,
            edgecolor=rect_col,
            linewidth=rect_lwd,
            zorder=7,
        )
        ax.add_patch(rect)


def _draw_grid(ax, n, type_, upper, lower, has_split, grid_color):
    """Draw grid lines between cells, clipped to triangle for upper/lower."""
    if type_ == "full" or has_split:
        # Interior lines only. The outer boundary is drawn separately below:
        # axhline/axvline sit exactly on the axis limits, so half their width
        # falls outside the clip box and the right/bottom edges disappear.
        for i in range(1, n):
            ax.axhline(i - 0.5, color=grid_color, linewidth=0.5, zorder=1)
            ax.axvline(i - 0.5, color=grid_color, linewidth=0.5, zorder=1)
        ax.add_patch(
            Rectangle(
                (-0.5, -0.5),
                n,
                n,
                fill=False,
                edgecolor=grid_color,
                linewidth=0.5,
                zorder=1,
                clip_on=False,
            )
        )
    elif type_ == "upper":
        for i in range(n + 1):
            ax.plot(
                [i - 0.5, n - 0.5],
                [i - 0.5, i - 0.5],
                color=grid_color,
                linewidth=0.5,
                zorder=1,
            )
            ax.plot(
                [i - 0.5, i - 0.5],
                [-0.5, i - 0.5],
                color=grid_color,
                linewidth=0.5,
                zorder=1,
            )
    elif type_ == "lower":
        for i in range(n + 1):
            ax.plot(
                [-0.5, i - 0.5],
                [i - 0.5, i - 0.5],
                color=grid_color,
                linewidth=0.5,
                zorder=1,
            )
            ax.plot(
                [i - 0.5, i - 0.5],
                [i - 0.5, n - 0.5],
                color=grid_color,
                linewidth=0.5,
                zorder=1,
            )


def _draw_labels(
    ax,
    labels,
    n,
    tl_pos,
    tl_cex,
    tl_col,
    tl_srt,
    tl_offset,
    type_,
    has_split,
):
    """Draw axis labels using matplotlib tick machinery (always outside axes).

    Diagonal labels ('ld', 'd') are text beside each diagonal cell, in the
    empty half of a triangular plot. Returns those text artists (empty list if
    none).
    """
    base_fontsize = 10 * tl_cex
    ticks = list(range(n))
    pad = 10 * tl_offset  # points; the default tl_offset=0.4 gives 4 pt

    if tl_pos == "n":
        ax.set_xticks([])
        ax.set_yticks([])
        return

    # Left (y-axis) labels
    if tl_pos in ("lt", "l", "lb", "ld"):
        ax.set_yticks(ticks)
        ax.set_yticklabels(labels, fontsize=base_fontsize, color=tl_col)
        ax.tick_params(axis="y", length=0, pad=pad)
    else:
        ax.set_yticks([])

    # Top (x-axis) labels
    if tl_pos in ("lt", "td"):
        ax.set_xticks(ticks)
        ax.xaxis.tick_top()
        ax.set_xticklabels(
            labels,
            rotation=tl_srt,
            ha="left",
            rotation_mode="anchor",
            fontsize=base_fontsize,
            color=tl_col,
        )
        ax.tick_params(axis="x", length=0, pad=pad)
    elif tl_pos == "lb":
        # Bottom x-axis for lower triangle
        ax.set_xticks(ticks)
        ax.xaxis.tick_bottom()
        ax.set_xticklabels(
            labels,
            rotation=tl_srt,
            ha="right",
            rotation_mode="anchor",
            fontsize=base_fontsize,
            color=tl_col,
        )
        ax.tick_params(axis="x", length=0, pad=pad)
    else:
        ax.set_xticks([])

    # Diagonal labels, in the empty half of the triangle: above each diagonal
    # cell (rotated like the column labels) for a lower triangle, left of it
    # for an upper triangle.
    diag_texts = []
    if tl_pos in ("ld", "d"):
        lower_tri = type_ == "lower"
        for i, label in enumerate(labels):
            text = ax.annotate(
                label,
                xy=(i, i - 0.5) if lower_tri else (i - 0.5, i),
                xytext=(0, pad) if lower_tri else (-pad, 0),
                textcoords="offset points",
                rotation=tl_srt if lower_tri else 0,
                rotation_mode="anchor",
                ha="left" if lower_tri else "right",
                va="bottom" if lower_tri else "center",
                fontsize=base_fontsize,
                color=tl_col,
                annotation_clip=False,
            )
            diag_texts.append(text)
    return diag_texts


def _points_above_axes(ax, fig, texts):
    """How far (in points) the highest of ``texts`` reaches above the axes."""
    ax.apply_aspect()  # the equal-aspect box the axes will be drawn in
    top = ax.get_window_extent().y1
    highest = max(t.get_window_extent().y1 for t in texts)
    return max(0.0, highest - top) * 72 / fig.dpi


def _draw_colorbar(
    ax,
    fig,
    cmap,
    norm,
    cl_pos,
    cl_cex,
    cl_ratio,
    cl_label,
    vmin,
    vmax,
    diverging,
    patches,
    colors,
):
    """Draw the color legend."""
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])

    if cl_pos == "r":
        cbar = fig.colorbar(
            sm,
            ax=ax,
            orientation="vertical",
            fraction=cl_ratio,
            pad=0.02,
            shrink=0.8,
        )
    elif cl_pos == "b":
        cbar = fig.colorbar(
            sm,
            ax=ax,
            orientation="horizontal",
            fraction=cl_ratio,
            pad=0.08,
            shrink=0.8,
        )
    else:
        return

    cbar.ax.tick_params(labelsize=9 * cl_cex)
    style_colorbar(cbar)
    if cl_label:
        cbar.set_label(cl_label, fontsize=10 * cl_cex)


_PVALUE_FUNCS = {
    "pearson": stats.pearsonr,
    "spearman": stats.spearmanr,
    "kendall": stats.kendalltau,
}


def _compute_pvalue_matrix(data, metric):
    """Pairwise p-values for a correlation metric, dropping NaNs per pair."""
    func = _PVALUE_FUNCS[metric]
    cols = data.columns
    n = len(cols)
    pmat = np.full((n, n), np.nan)
    for i in range(n):
        pmat[i, i] = 0.0
        for j in range(i + 1, n):
            xi, xj = data.iloc[:, i], data.iloc[:, j]
            mask = xi.notna() & xj.notna()
            if mask.sum() < 3:
                p = np.nan
            else:
                _, p = func(xi[mask].values, xj[mask].values)
            pmat[i, j] = p
            pmat[j, i] = p
    return pd.DataFrame(pmat, index=cols, columns=cols)


def _pairwise_n(data):
    """Pairwise complete-observation counts, for Fisher CI sample sizes."""
    cols = data.columns
    n = len(cols)
    counts = np.zeros((n, n), dtype=int)
    for i in range(n):
        for j in range(i, n):
            mask = data.iloc[:, i].notna() & data.iloc[:, j].notna()
            counts[i, j] = counts[j, i] = mask.sum()
    return pd.DataFrame(counts, index=cols, columns=cols)


def _apa_stars(p):
    """Fixed APA-style significance stars: * p<.05, ** p<.01, *** p<.001."""
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def _fisher_ci(r, n, metric="pearson", level=0.95):
    """Fisher z-transform confidence interval for a correlation coefficient.

    The variance of the z-transform is metric-specific: Pearson uses the
    plain 1/(n-3); Spearman needs the Bonett-Wright correction
    (1 + r^2/2)/(n-3); Kendall's tau uses a different approximate variance,
    0.437/(n-4) (Fieller, Hartley & Pearson 1957). Using the Pearson SE for
    the rank metrics understates their CI width.

    The Kendall variance above is derived for tau-a (no ties); with tied
    ranks, `scipy.stats.kendalltau` reports tau-b, and this interval is
    only approximate for that case.
    """
    if n is None or not np.isfinite(r) or abs(r) >= 1:
        return None
    if metric == "pearson":
        if n < 4:
            return None
        se = 1 / np.sqrt(n - 3)
    elif metric == "spearman":
        if n < 4:
            return None
        se = np.sqrt((1 + r**2 / 2) / (n - 3))
    elif metric == "kendall":
        if n < 5:
            return None
        se = np.sqrt(0.437 / (n - 4))
    else:
        return None
    z = np.arctanh(r)
    z_crit = stats.norm.ppf(1 - (1 - level) / 2)
    return np.tanh(z - z_crit * se), np.tanh(z + z_crit * se)


def _format_p(p):
    """APA-style p-value text, e.g. 'p = .019' or 'p < .001' (no leading 0)."""
    if p is None or np.isnan(p):
        return None
    if p < 0.001:
        return "p < .001"
    return "p = " + f"{p:.3f}".lstrip("0")


def _render_multiline_table(frame):
    """Fixed-width ASCII rendering of a DataFrame whose cells may hold
    multi-line ('\\n'-joined) text, top-aligning each cell's lines within
    the row (`DataFrame.to_string` renders embedded newlines as literal
    '\\n' text instead of a real line break).
    """
    header = [""] + [str(c) for c in frame.columns]
    rows = [[str(idx)] + [str(v) for v in row] for idx, row in frame.iterrows()]

    split_rows = []
    for row in [header] + rows:
        cell_lines = [c.split("\n") for c in row]
        height = max(len(cl) for cl in cell_lines)
        split_rows.append([cl + [""] * (height - len(cl)) for cl in cell_lines])

    n_cols = len(header)
    col_widths = [0] * n_cols
    for cell_lines in split_rows:
        for c in range(n_cols):
            col_widths[c] = max(
                col_widths[c], max((len(x) for x in cell_lines[c]), default=0)
            )

    out_lines = []
    for cell_lines in split_rows:
        for line_idx in range(len(cell_lines[0])):
            parts = [
                cell_lines[0][line_idx].ljust(col_widths[0]),
                *(
                    cell_lines[c][line_idx].rjust(col_widths[c])
                    for c in range(1, n_cols)
                ),
            ]
            out_lines.append("  ".join(parts))
    return "\n".join(out_lines)


class CorrTableResult:
    """APA-style correlation table (see `corr_table`).

    Holds the raw numeric matrix and p-values plus display options, and
    renders on demand via `to_frame()` (formatted strings) or the notebook
    repr hooks (`_repr_html_`, `__repr__`).
    """

    def __init__(
        self,
        r,
        p,
        means,
        sds,
        pairwise_n,
        full_matrix,
        sig_stars,
        show_n,
        show_ci,
        notes,
        number_fmt,
        metric="pearson",
    ):
        self.r = r
        self.p = p
        self.means = means
        self.sds = sds
        self.pairwise_n = pairwise_n
        self.full_matrix = full_matrix
        self.sig_stars = sig_stars
        self.show_n = show_n
        self.show_ci = show_ci
        self.notes = notes
        self.number_fmt = number_fmt
        self.metric = metric

    def to_frame(self):
        """Build the formatted display table (strings, triangle applied).

        When both `show_ci` and `sig_stars` (or just `show_ci`) are set,
        each cell is a 3-line stack (r+stars / CI / p-value), matching
        apaTables' multi-row style for a table that reports both. With
        `show_ci=False`, cells stay a single line (r+stars).
        """
        cols = list(self.r.columns)
        n = len(cols)
        cells = pd.DataFrame("", index=cols, columns=range(1, n + 1))
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                if not self.full_matrix and j >= i:
                    continue
                val = self.r.iloc[i, j]
                if not np.isfinite(val):
                    # e.g. a constant column -> undefined correlation;
                    # leave blank rather than printing the literal "nan".
                    continue
                line1 = f"{val:{self.number_fmt}}"
                if self.sig_stars:
                    line1 += _apa_stars(self.p.iloc[i, j])
                lines = [line1]
                if self.show_ci:
                    pair_n = (
                        self.pairwise_n.iloc[i, j]
                        if self.pairwise_n is not None
                        else None
                    )
                    ci = _fisher_ci(val, pair_n, metric=self.metric)
                    if ci is not None:
                        lines.append(f"[{ci[0]:.2f}, {ci[1]:.2f}]")
                    p_text = _format_p(self.p.iloc[i, j])
                    if p_text is not None:
                        lines.append(p_text)
                cells.iloc[i, j] = "\n".join(lines)

        row_labels = [f"{i + 1}. {c}" for i, c in enumerate(cols)]
        cells.index = row_labels

        if self.show_n:
            # Positional lookup: self.means[c] would return a Series (and
            # fail to format) if two columns share a name.
            def _fmt(series, i):
                v = series.iloc[i]
                return f"{v:.2f}" if np.isfinite(v) else ""

            frame = pd.DataFrame(index=row_labels)
            frame["M"] = [_fmt(self.means, i) for i in range(n)]
            frame["SD"] = [_fmt(self.sds, i) for i in range(n)]
            frame = pd.concat([frame, cells], axis=1)
        else:
            frame = cells
        return frame

    def _footnote(self):
        """Build the footnote, mentioning only columns/markers actually shown."""
        parts = []
        if self.show_n:
            parts.append("M = mean. SD = standard deviation.")
        if self.show_ci:
            parts.append("Values in square brackets indicate the 95% CI.")
        if self.sig_stars:
            parts.append("* p < .05. ** p < .01. *** p < .001.")
        return " ".join(parts)

    def __repr__(self):
        text = _render_multiline_table(self.to_frame())
        if self.notes:
            footnote = self._footnote()
            if footnote:
                text += f"\n\nNote. {footnote}"
        return text

    def _repr_html_(self):
        # escape=False is required so the "<br>" line-break markers below
        # render as real breaks, but that also skips pandas' own escaping
        # of cell/row/column text -- escape everything ourselves first
        # (a variable name containing '<'/'>'/'&' would otherwise corrupt
        # the table or inject markup), then substitute the newline.
        frame = self.to_frame()
        for col in frame.columns:
            frame[col] = (
                frame[col]
                .astype(str)
                .map(lambda s: html.escape(s).replace("\n", "<br>"))
            )
        frame.index = [html.escape(str(idx)) for idx in frame.index]
        frame.columns = [html.escape(str(c)) for c in frame.columns]
        html_str = frame.to_html(escape=False)
        if self.notes:
            footnote = self._footnote()
            if footnote:
                html_str += f"<p><em>Note.</em> {html.escape(footnote)}</p>"
        return html_str


def corr_table(
    data,
    metric="pearson",
    full_matrix=False,
    show_n=True,
    sig_stars=True,
    show_ci=False,
    notes=True,
    pvalues=None,
    number_fmt=".2f",
):
    """APA-style correlation table (inspired by R's apaTables::apa.cor.table).

    Parameters
    ----------
    data : pd.DataFrame
        Raw data where columns are variables.
    metric : str or callable
        String preset ('pearson', 'spearman', 'kendall', 'dcor') or a
        callable with signature metric(x, y) -> float. p-values (and hence
        significance stars/CIs) are only computed automatically for
        'pearson', 'spearman', and 'kendall'; for 'dcor' or a callable,
        pass `pvalues=` explicitly or stars/CIs are silently omitted.
    full_matrix : bool
        If False (default, apaTables style), only the lower triangle is
        filled; the diagonal and upper triangle are left blank. If True,
        both triangles are filled.
    show_n : bool
        If True (default), prepend Mean (M) and SD columns per variable.
    sig_stars : bool
        If True (default), append APA significance stars (``*`` p<.05,
        ``**`` p<.01, ``***`` p<.001) to each cell, when p-values are
        available.
    show_ci : bool
        If True, append a 95% Fisher-z confidence interval to each cell.
        The analytic Fisher-z formula (and its metric-specific standard
        error) is only defined for 'pearson', 'spearman', and 'kendall';
        for 'dcor' or a callable metric, `show_ci=True` is silently
        ignored (no CI, and the footnote won't claim one).
    notes : bool
        If True (default), append a footnote explaining M/SD and stars.
    pvalues : pd.DataFrame, np.ndarray, or None
        Explicit p-value matrix, overriding automatic computation. Required
        for significance stars when `metric` is 'dcor' or a callable (an
        ndarray is aligned positionally to `data`'s columns).
    number_fmt : str
        Format spec for correlation coefficients, e.g. '.2f' (default).

    Returns
    -------
    CorrTableResult
        Notebook-printable table (`_repr_html_`) that also prints cleanly
        in a terminal (`__repr__`).
    """
    r = compute_association_matrix(data, metric=metric)

    if pvalues is not None:
        if isinstance(pvalues, pd.DataFrame) and r.columns.is_unique:
            # Align by label so a correctly-labeled but differently-ordered
            # p-value matrix still lines up with `r`'s cells. Label
            # alignment is ambiguous with duplicate column names (pandas
            # raises), so fall back to positional alignment there.
            p = pvalues.reindex(index=r.index, columns=r.columns)
        elif isinstance(pvalues, pd.DataFrame):
            p = pd.DataFrame(pvalues.to_numpy(), index=r.index, columns=r.columns)
        else:
            p = pd.DataFrame(np.asarray(pvalues), index=r.index, columns=r.columns)
    elif isinstance(metric, str) and metric in _PVALUE_FUNCS:
        if not hasattr(data, "columns"):
            raise TypeError(
                f"corr_table computes {metric} p-values from a DataFrame, got "
                f"{type(data).__name__}; pass pd.DataFrame(data) (or pvalues=)"
            )
        p = _compute_pvalue_matrix(data, metric)
    else:
        p = None

    # The analytic Fisher-z CI (and its metric-specific SE) is only defined
    # for these three metrics -- silently drop show_ci otherwise, same as
    # sig_stars silently drops for an unsupported metric with no pvalues.
    ci_supported = isinstance(metric, str) and metric in _PVALUE_FUNCS
    show_ci = show_ci and ci_supported and p is not None

    pairwise_n = _pairwise_n(data) if show_ci else None
    means = data.mean() if show_n else None
    sds = data.std() if show_n else None

    return CorrTableResult(
        r=r,
        p=p,
        means=means,
        sds=sds,
        pairwise_n=pairwise_n,
        full_matrix=full_matrix,
        sig_stars=sig_stars and p is not None,
        show_n=show_n,
        show_ci=show_ci,
        notes=notes,
        number_fmt=number_fmt,
        metric=metric,
    )
