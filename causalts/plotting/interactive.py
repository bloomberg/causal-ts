# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Interactive graph viewer: a self-contained HTML page built on Cytoscape.js.

:func:`plot_interactive` turns a ``(d, d, max_lag+1)`` graph (binary or
tigramite-style marks) or a discovery result into an :class:`InteractiveGraph`.
It renders inline in Jupyter, saves to one HTML file, and needs no Python
dependency beyond NumPy. The browser loads Cytoscape.js (MIT licence) from a
pinned CDN version checked with a Subresource Integrity hash, or from a local
file or URL given by ``js_source``.
"""

from __future__ import annotations

import base64
import hashlib
import html
import json
import os
import re
import sys
import urllib.request
import uuid
import warnings

import numpy as np

__all__ = [
    "DEFAULT_SETTINGS",
    "InteractiveGraph",
    "fetch_cytoscape",
    "load_positions",
    "plot_interactive",
]

#: Pinned Cytoscape.js build and its SRI hash (sha384 of ``cytoscape.min.js``).
CYTOSCAPE_VERSION = "3.33.1"
CYTOSCAPE_CDN = (
    f"https://cdn.jsdelivr.net/npm/cytoscape@{CYTOSCAPE_VERSION}"
    "/dist/cytoscape.min.js"
)
CYTOSCAPE_SRI = (
    "sha384-lXrzMjLDk3q9l0I/kjqjMcDgfFnHvWTDeWP3DmMqoeOq49/qa8drmlP3OBWN9dQ3"
)

_VALID_MARKS = {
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
}

# Statistics read off a result: attribute -> label shown in the viewer.
_RESULT_STATS = (
    ("val_matrix", "strength"),
    ("edge_strength", "strength"),
    ("pvalue_matrix", "p-value"),
    ("p_matrix", "p-value"),
    ("edge_pvalue", "p-value"),
    ("persistence", "persistence"),
    ("gate_values", "gate"),
    ("stability_scores", "stability"),
    ("lag_importance", "lag importance"),
)

#: Statistics whose *small* values are the strong ones; the threshold slider
#: hides edges *above* the threshold for these.
LOWER_IS_STRONGER = ("p-value",)

# edge_stats names read as p-values when no kind is given: exactly "pval",
# "pvalue", "p-value", "p_value" or "p value", or a plural of one ("pvalues",
# as in statsmodels), in any case. A bare "p" or a
# suffixed name ("p max", "p_corr", "p_edge") is too ambiguous: bootstrap
# persistence is often called P and partial correlations p_corr, all in
# [0, 1] with high meaning strong. Those names (_PVALUE_LIKE) are read as
# strengths, with a warning that points to (array, "pvalue").
_PVALUE_NAME = re.compile(r"^p(vals?|values?|[-_ ]values?)$", re.IGNORECASE)
_PVALUE_LIKE = re.compile(r"^p(vals?|values?|-values?)?($|[^a-z0-9])", re.IGNORECASE)
_STAT_KINDS = {"pvalue": True, "lower": True, "strength": False, "higher": False}

# The causalts package directory: warnings skip every frame inside it.
_PKG_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + os.sep


def _warn(message):
    """``UserWarning`` reported at the first caller outside causalts.

    The same warning is reached through ``plot_interactive`` and through
    ``CausalResult.plot_interactive``; a fixed ``stacklevel`` would point at
    the wrapper in one of them. (``skip_file_prefixes`` needs Python 3.12.)
    """
    level, frame = 2, sys._getframe(1)
    while frame is not None and os.path.abspath(frame.f_code.co_filename).startswith(
        _PKG_DIR
    ):
        frame = frame.f_back
        level += 1
    warnings.warn(message, UserWarning, stacklevel=level)


def _split_stat(label, value):
    """``(array, lower_is_stronger)`` for one ``edge_stats`` entry.

    The entry is an array, or ``(array, kind)`` with ``kind`` one of
    ``"pvalue"`` / ``"lower"`` (small values are strong) or ``"strength"`` /
    ``"higher"``. Without a kind, an exact p-value name means ``"pvalue"``.
    """
    if isinstance(value, tuple) and len(value) == 2 and isinstance(value[1], str):
        arr, kind = value
        if kind not in _STAT_KINDS:
            raise ValueError(
                f"edge_stats[{label!r}] kind must be one of {sorted(_STAT_KINDS)}, "
                f"got {kind!r}"
            )
        return arr, _STAT_KINDS[kind]
    name = label.strip() if isinstance(label, str) else ""
    if not _PVALUE_NAME.match(name):
        if _PVALUE_LIKE.match(name):
            _warn(
                f"edge_stats[{label!r}] is read as a strength (large values are "
                "strong); pass (array, 'pvalue') if it holds p-values"
            )
        return value, False
    # Even an exact p-value name is checked: only values in [0, 1] are read
    # as p-values.
    finite = np.asarray(value, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size and (finite.min() < 0 or finite.max() > 1):
        _warn(
            f"edge_stats[{label!r}] has values outside [0, 1], so it is read as a "
            "strength; pass (array, 'pvalue') to force p-value handling"
        )
        return value, False
    return value, True


# No "%": inside the auto-height page it resolves to a zero-height canvas.
_CSS_LENGTH = re.compile(r"^\d+(\.\d+)?(px|em|rem|vh|vw)$")

#: Default look of the viewer. ``settings=`` (a dict, or a path to the JSON
#: written by the page's "Export settings" button) overrides any of these.
DEFAULT_SETTINGS = {
    "theme": "light",  # "light", "dark" or "auto"
    "node_size": 26.0,  # px
    "label_size": 12.0,  # px
    "label_position": "below",  # "below" (moved clear of edges), "inside", "hidden"
    "edge_width": 2.0,  # px
    "edge_color": "mark",  # "mark", "single" or "stat"
    "edge_color_value": "#555555",  # the colour for edge_color="single"
    "edge_color_stat": None,  # the statistic for edge_color="stat"
    "tooltip_fields": None,  # None (all) or a list of field / statistic names
    "self_loops": True,
    "layout": "keep",  # "keep", "auto" or "refine"
}

_CHOICES = {
    "theme": ("light", "dark", "auto"),
    "label_position": ("below", "inside", "hidden"),
    "edge_color": ("mark", "single", "stat"),
    "layout": ("keep", "auto", "refine"),
}
# The settings-panel sliders use the same bounds (min/max in _PAGE).
_RANGES = {"node_size": (4, 80), "label_size": (4, 36), "edge_width": (0.5, 10)}
_HEX_COLOR = re.compile(r"^#[0-9a-fA-F]{6}$")


def _load_settings(settings):
    """Validated full settings: the defaults updated with ``settings``.

    ``settings`` is None, a dict, or a path to a JSON file holding a dict.
    Unknown keys and bad values raise :class:`ValueError`.
    """
    out = dict(DEFAULT_SETTINGS)
    if settings is None:
        return out
    if isinstance(settings, (str, os.PathLike)):
        with open(settings, encoding="utf-8") as fh:
            settings = json.load(fh)
    if not isinstance(settings, dict):
        raise ValueError(
            f"settings must be a dict or a path to a JSON file, got {settings!r}"
        )
    unknown = sorted(str(k) for k in settings if k not in DEFAULT_SETTINGS)
    if unknown:
        raise ValueError(
            f"unknown settings {unknown}; valid keys are {sorted(DEFAULT_SETTINGS)}"
        )
    for key, value in settings.items():
        if key in _CHOICES:
            if value not in _CHOICES[key]:
                raise ValueError(
                    f"settings[{key!r}] must be one of {list(_CHOICES[key])}, "
                    f"got {value!r}"
                )
        elif key in _RANGES:
            lo, hi = _RANGES[key]
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not lo <= value <= hi
            ):
                raise ValueError(
                    f"settings[{key!r}] must be a number in [{lo}, {hi}], "
                    f"got {value!r}"
                )
            value = float(value)
        elif key == "edge_color_value":
            if not isinstance(value, str) or not _HEX_COLOR.match(value):
                raise ValueError(
                    f"settings['edge_color_value'] must be a colour such as "
                    f"'#555555', got {value!r}"
                )
        elif key == "edge_color_stat":
            if value is not None and not isinstance(value, str):
                raise ValueError(
                    f"settings['edge_color_stat'] must be a statistic name or "
                    f"None, got {value!r}"
                )
        elif key == "tooltip_fields":
            if value is not None and (
                not isinstance(value, (list, tuple))
                or not all(isinstance(v, str) for v in value)
            ):
                raise ValueError(
                    "settings['tooltip_fields'] must be None or a list of "
                    f"field names, got {value!r}"
                )
            value = None if value is None else [str(v) for v in value]
        elif key == "self_loops":
            if not isinstance(value, bool):
                raise ValueError(
                    f"settings['self_loops'] must be True or False, got {value!r}"
                )
        out[key] = value
    return out


def _cache_dir():
    """Per-user cache directory for the downloaded Cytoscape.js."""
    env = os.environ.get("CAUSALTS_CACHE_DIR")
    if env:
        return env
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    elif sys.platform == "darwin":
        base = os.path.expanduser("~/Library/Caches")
    else:
        base = os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
    return os.path.join(base, "causalts")


def _sri(data):
    return "sha384-" + base64.b64encode(hashlib.sha384(data).digest()).decode()


def _download(url, timeout=30):
    """The bytes at ``url`` (a separate function so tests can replace it)."""
    with urllib.request.urlopen(url, timeout=timeout) as resp:  # noqa: S310
        return resp.read()


def fetch_cytoscape(cache_dir=None):
    """Path to a local copy of the pinned Cytoscape.js, downloading it once.

    The file is checked against :data:`CYTOSCAPE_SRI` before it is cached
    (and again whenever it is read from the cache) in ``cache_dir``, by
    default the user cache directory (``$CAUSALTS_CACHE_DIR`` if set).

    Raises
    ------
    RuntimeError
        If the download fails or the file does not match the pinned hash.
    """
    cache_dir = _cache_dir() if cache_dir is None else os.fspath(cache_dir)
    path = os.path.join(cache_dir, f"cytoscape-{CYTOSCAPE_VERSION}.min.js")
    if os.path.isfile(path):
        with open(path, "rb") as fh:
            if _sri(fh.read()) == CYTOSCAPE_SRI:
                return path
    hint = (
        f"Download {CYTOSCAPE_CDN} yourself and pass its path as "
        "js_source='path/to/cytoscape.min.js'."
    )
    try:
        data = _download(CYTOSCAPE_CDN)
    except Exception as exc:  # network errors come in many types
        raise RuntimeError(
            f"could not download Cytoscape.js {CYTOSCAPE_VERSION} for an offline "
            f"page ({exc}). {hint}"
        ) from exc
    if _sri(data) != CYTOSCAPE_SRI:
        raise RuntimeError(
            f"the downloaded Cytoscape.js {CYTOSCAPE_VERSION} does not match its "
            f"pinned SRI hash, so it was not used. {hint}"
        )
    os.makedirs(cache_dir, exist_ok=True)
    tmp = f"{path}.{uuid.uuid4().hex[:8]}.tmp"
    with open(tmp, "wb") as fh:
        fh.write(data)
    os.replace(tmp, path)
    return path


def _check_positions(pos, what):
    if not isinstance(pos, dict):
        raise ValueError(f"{what} must be a dict {{name: [x, y]}}")
    out = {}
    for k, v in pos.items():
        try:
            x, y = (float(c) for c in v)
        except (TypeError, ValueError):
            raise ValueError(f"{what}[{k!r}] must be an [x, y] pair, got {v!r}")
        if not (np.isfinite(x) and np.isfinite(y)):
            raise ValueError(f"{what}[{k!r}] must be finite, got {v!r}")
        out[str(k)] = (x, y)
    return out


def _unit_square(pos):
    """``{name: (x, y)}`` shifted and scaled (one factor) into ``[0, 1]^2``."""
    if not pos:
        return {}
    xy = np.array(list(pos.values()), dtype=float)
    lo = xy.min(axis=0)
    span = float((xy.max(axis=0) - lo).max()) or 1.0
    return {
        k: tuple(float(c) for c in (np.array(v) - lo) / span) for k, v in pos.items()
    }


def load_positions(path, fmt="interactive", var_names=None):
    """Read node positions saved by the viewer's "Export positions" button.

    The file holds ``{name: [x, y]}`` with y up, in the unit square.

    Parameters
    ----------
    path : str or path
        The JSON file.
    fmt : {"interactive", "plot_graph"}
        ``"interactive"`` returns the ``{name: (x, y)}`` dict that
        :func:`plot_interactive` takes as ``layout=``. ``"plot_graph"``
        returns ``{"x": array, "y": array}`` for the ``node_pos`` argument of
        :func:`~causalts.plotting.plot_graph`, mapped to about ``-1..1`` (the
        span of its computed layouts).
    var_names : list of str, optional
        For ``"plot_graph"``: the order of the arrays (default: the file's
        order). Every name must be in the file.

    Returns
    -------
    dict
    """
    with open(path, encoding="utf-8") as fh:
        pos = _check_positions(json.load(fh), "positions file")
    if fmt == "interactive":
        return pos
    if fmt != "plot_graph":
        raise ValueError(f"fmt must be 'interactive' or 'plot_graph', got {fmt!r}")
    names = list(pos) if var_names is None else [str(v) for v in var_names]
    missing = [v for v in names if v not in pos]
    if missing:
        raise ValueError(f"no position for {missing} in {os.fspath(path)!r}")
    unit = _unit_square(pos)
    return {
        "x": np.array([2.0 * unit[v][0] - 1.0 for v in names]),
        "y": np.array([2.0 * unit[v][1] - 1.0 for v in names]),
    }


def _reverse_mark(mark):
    return mark[::-1].translate(str.maketrans("<>", "><"))


def _mark_class(mark):
    """Style class of a mark: one of the four documented ones, or ``other``."""
    return {
        "-->": "directed",
        "o-o": "unresolved",
        "x-x": "conflict",
        "<->": "bidirected",
    }.get(mark, "other")


def _end_shape(char):
    """Cytoscape arrow shape for one end character of a mark."""
    if char in "<>":
        return "triangle"
    if char == "o":
        return "circle"
    if char == "x":
        return "tee"
    return "none"


def _as_marks(graph):
    """``graph`` as a ``<U3`` mark array of shape ``(n, n, L)``."""
    g = np.asarray(graph)
    if g.ndim == 2:
        g = g[:, :, None]
    if g.ndim != 3 or g.shape[0] != g.shape[1]:
        raise ValueError(
            f"graph must have shape (d, d, max_lag+1) or (d, d), got {g.shape}"
        )
    if g.dtype.kind in "US":
        marks = g.astype("<U3")
        bad = sorted({str(m) for m in marks.ravel() if m and m not in _VALID_MARKS})
        if bad:
            raise ValueError(f"invalid graph mark(s): {bad}")
        for i, j in zip(*np.nonzero(marks[:, :, 0])):
            if marks[j, i, 0] != _reverse_mark(str(marks[i, j, 0])):
                raise ValueError(
                    f"graph needs consistent lag-zero links, but graph[{i},{j},0]="
                    f"{marks[i, j, 0]!r} and graph[{j},{i},0]={marks[j, i, 0]!r}"
                )
        return marks
    return _binary_marks(g)


def _binary_marks(graph):
    """Marks of a binary ``(n, n, L)`` graph, read as ``CausalResult.to_marks``
    reads ``cg_tig``: a one-way lag-0 pair is ``-->`` / ``<--``, a symmetric
    one ``o-o``, a lagged edge ``-->``; zero and NaN are no edge."""
    cg = np.nan_to_num(np.asarray(graph).astype(float)) != 0
    marks = np.full(cg.shape, "", dtype="<U3")
    marks[cg] = "-->"
    g0 = cg[:, :, 0]
    marks[:, :, 0][g0 & g0.T] = "o-o"
    marks[:, :, 0][g0.T & ~g0] = "<--"
    return marks


def _is_result(obj):
    return hasattr(obj, "cg_tig") and hasattr(obj, "to_marks")


def _from_result(result):
    """``(marks, names, c_idx, stats, lag_array)`` read off a result.

    ``c_idx`` holds the C nodes' row indices, so renaming keeps them C.
    """
    marks = np.asarray(result.to_marks())
    n = marks.shape[0]
    raw = getattr(result, "var_names", None)
    names = [] if raw is None else [str(v) for v in list(raw)]
    if len(names) < n:
        extra = None
        if hasattr(result, "_c_names_of"):
            extra = result._c_names_of(marks)
        if extra is None:
            k = n - len(names)
            extra = ["C"] if k == 1 else [f"C{i + 1}" for i in range(k)]
        # A generated label may equal an observed column (a custom c_array
        # over columns A, B, C gives "C"): suffix it until it is unique.
        c_idx = set(range(len(names), n))
        names = names + _unique_labels(names, extra)
    else:
        c_idx = set()
    stats = {}
    for attr, label in _RESULT_STATS:
        if label in stats:
            continue
        value = getattr(result, attr, None)
        if value is None:
            continue
        arr = np.asarray(value)
        if arr.ndim == 3 and arr.dtype.kind in "biuf":
            if (
                attr in ("edge_pvalue", "edge_strength")
                and getattr(result, "contemporaneous_result", None) is not None
            ):
                # The shrink (GRACE/REAP) never tests lag 0: its 1.0 / 0.0
                # there mean "not tested", while to_marks() draws the lag-0
                # edges found by the contemporaneous step.
                arr = arr.astype(float, copy=True)
                arr[:, :, 0] = np.nan
            stats[label] = arr
    lag_array = None
    lag_list = getattr(result, "lag_list", None)
    if lag_list is not None:
        lag_array = [0] + [int(v) for v in lag_list]
    if not c_idx:
        # C nodes among the result's own names: only those it declares as
        # generated (internal_var_names, Cedar). c_node_names alone is not
        # enough: a result may keep it after its C rows were dropped
        # (contexts discovery), and an observed column of that name must
        # stay observed.
        internal = getattr(result, "internal_var_names", ()) or ()
        internal = {str(v) for v in internal}
        c_idx = {i for i, v in enumerate(names) if v in internal}
    return marks, names, c_idx, stats, lag_array


def _fit_stat(label, arr, shape, c_idx=()):
    """``arr`` on the graph's axes, NaN-padded for trailing C rows.

    Padding is allowed only for an array over exactly the observed variables
    when the C nodes are the last rows; any other shape raises.
    """
    arr = np.asarray(arr, dtype=float)
    if arr.ndim == 2:
        arr = arr[:, :, None]
    if arr.shape == shape:
        return arr
    n_obs = shape[0] - len(c_idx)
    trailing = set(c_idx) == set(range(n_obs, shape[0]))
    if c_idx and trailing and arr.shape == (n_obs, n_obs, shape[2]):
        out = np.full(shape, np.nan)
        out[:n_obs, :n_obs, :] = arr
        return out
    raise ValueError(f"edge_stats[{label!r}] has shape {arr.shape}, the graph {shape}")


def _num(x):
    x = float(x)
    return x if np.isfinite(x) else None


def _backward(mark):
    return mark.startswith("<") and not mark.endswith(">")


def _stronger(label, a, b, lower=LOWER_IS_STRONGER):
    """Whether value ``a`` of statistic ``label`` is stronger than ``b``."""
    if label in lower:
        return a < b
    return abs(a) > abs(b)


def _cells(marks, stats, c_idx, include_c, lower=LOWER_IS_STRONGER):
    """One record per adjacency: ``(source, target, lag index, mark, stats)``."""
    n, _, n_lag = marks.shape
    out = []
    for k in range(n_lag):
        for i in range(n):
            for j in range(n):
                m = str(marks[i, j, k])
                if not m:
                    continue
                if not include_c and (i in c_idx or j in c_idx):
                    continue
                if k == 0:
                    if i == j:
                        continue
                    # List each lag-0 adjacency once, from the end that
                    # reads it as pointing forward (Y<--X as X-->Y), so it
                    # merges with the same pair's lagged edges.
                    if _backward(m):
                        continue
                    if not _backward(_reverse_mark(m)) and i > j:
                        continue
                # A one-way lag-0 link (-->, o->) is read from its cause's
                # cell only: a NaN there means "not tested" (e.g. a CEDAR
                # required edge) and must stay missing, not borrow the
                # reverse direction's value. An unoriented pair (o-o, x-x,
                # <->) may hold one value per direction: show the stronger.
                pair = k == 0 and not _backward(_reverse_mark(m))
                vals = {}
                for label, arr in stats.items():
                    v = _num(arr[i, j, k])
                    if pair:
                        w = _num(arr[j, i, k])
                        if v is None or (
                            w is not None and _stronger(label, w, v, lower)
                        ):
                            v = w
                    if v is not None:
                        vals[label] = v
                out.append((i, j, k, m, vals))
    return out


def _unique_labels(taken, labels):
    """``labels`` with a ``_2``, ``_3``, ... suffix where one is in ``taken``."""
    taken = set(taken)
    out = []
    for v in (str(v) for v in labels):
        label, k = v, 1
        while label in taken:
            k += 1
            label = f"{v}_{k}"
        taken.add(label)
        out.append(label)
    return out


_SUMMARY_LAYOUTS = ("auto", "circle", "cose", "grid", "concentric", "breadthfirst")
_TS_MAX_SCALE = 3.0  # time-series node/label scale: 41 * 3 < 150 px row pitch
_NODE_GAP = 90.0  # px between packed components and around isolated nodes


def _kamada_kawai(keep, cells, names):
    """Deterministic ``{name: (x, y)}`` positions for the summary graph.

    Each connected component gets its own Kamada-Kawai layout (one call on a
    disconnected graph piles the components on top of each other), scaled
    to its size; the components are then packed in rows, largest first.
    """
    import networkx as nx

    g = nx.Graph()
    g.add_nodes_from(keep)
    g.add_edges_from((i, j) for i, j, *_ in cells if i != j)
    comps = sorted(
        (sorted(c) for c in nx.connected_components(g)), key=lambda c: (-len(c), c)
    )
    boxes = []
    for comp in comps:
        if len(comp) == 1:
            pos = {comp[0]: (0.0, 0.0)}
        elif len(comp) == 2:
            pos = {comp[0]: (-1.0, 0.0), comp[1]: (1.0, 0.0)}
        else:
            pos = nx.kamada_kawai_layout(g.subgraph(comp))
        scale = 70.0 * np.sqrt(len(comp))
        xy = np.array([pos[i] for i in comp], dtype=float) * scale
        xy -= xy.min(axis=0)
        boxes.append((comp, xy, xy[:, 0].max(), xy[:, 1].max()))
    area = sum((w + _NODE_GAP) * (h + _NODE_GAP) for *_, w, h in boxes)
    row_width = max(max(w for *_, w, _ in boxes), 1.3 * np.sqrt(area))
    out, x0, y0, row_h = {}, 0.0, 0.0, 0.0
    for comp, xy, w, h in boxes:
        if x0 > 0 and x0 + w > row_width:
            x0, y0, row_h = 0.0, y0 + row_h + _NODE_GAP, 0.0
        for i, (x, y) in zip(comp, xy):
            # Screen y grows downwards; positions are in maths orientation.
            out[names[i]] = [float(x0 + x), -float(y0 + y)]
        x0 += w + _NODE_GAP
        row_h = max(row_h, h)
    return out


def _edge_aware(keep, cells, names):
    """``{name: (x, y)}`` for a small summary graph (up to 10 nodes).

    The static plot's edge-aware search (:func:`._layout_search.auto_layout`:
    neato where Graphviz is installed, Kamada-Kawai and spring starts, then
    fewer crossings and edges passing close to nodes), scaled to px. A circle
    would cross the edges of a sparse graph and pile its lag labels up in
    the middle. Deterministic.
    """
    import networkx as nx

    from ._layout_search import auto_layout

    g = nx.Graph()
    g.add_nodes_from(keep)
    pairs = sorted({tuple(sorted((i, j))) for i, j, *_ in cells if i != j})
    g.add_edges_from(pairs)
    if len(keep) <= 2 or not pairs:
        # Nothing to untangle: a circle (or a row) is as good.
        pos = nx.circular_layout(g)
    else:
        # Single edges are drawn straight; both directions of a pair bend.
        both = {(i, j) for i, j, *_ in cells}
        arcs = [
            (i, j, 0.15 if (j, i) in both and (i, j) in both else 0.0) for i, j in pairs
        ]
        pos = auto_layout(g, seed=0, arcs=arcs, node_size=0.15)
    scale = 70.0 * np.sqrt(max(len(keep), 3))
    return {
        names[i]: [float(pos[i][0] * scale), float(pos[i][1] * scale)] for i in keep
    }


def _edge_style(mark):
    return {
        "mark": mark,
        "cls": _mark_class(mark),
        "srcArrow": _end_shape(mark[0]),
        "tgtArrow": _end_shape(mark[2]),
        "srcFill": "hollow" if mark[0] == "o" else "filled",
        "tgtFill": "hollow" if mark[2] == "o" else "filled",
    }


def _scale_layout(pos, n):
    """User positions (any units, y up) in px: unit square times the canvas size."""
    side = max(250.0, 120.0 * np.sqrt(max(n, 1)))
    return {k: [x * side, y * side] for k, (x, y) in _unit_square(pos).items()}


def _seed_positions(positions, keep, cells, names):
    """Start positions for the nodes a refine layout was not given.

    Next to the given neighbours' centroid where there are any, else on a
    ring around the given nodes, so the force layout starts untangled.
    """
    placed = {i for i in keep if names[i] in positions}
    xy = np.array([positions[names[i]] for i in placed]) if placed else np.zeros((1, 2))
    centre = xy.mean(axis=0)
    radius = 0.6 * float(np.ptp(xy, axis=0).max()) + 80.0
    nbrs = {i: set() for i in keep}
    for i, j, *_ in cells:
        if i != j and i in nbrs and j in nbrs:
            nbrs[i].add(j)
            nbrs[j].add(i)
    out = dict(positions)
    missing = [i for i in keep if i not in placed]
    for k, i in enumerate(missing):
        near = [positions[names[j]] for j in sorted(nbrs[i] & placed)]
        if near:
            angle = 2.399963 * k  # golden angle: seeds sharing a centroid spread
            base = np.mean(near, axis=0) + 45.0 * np.array(
                [np.cos(angle), np.sin(angle)]
            )
        else:
            angle = 2 * np.pi * k / len(missing)
            base = centre + radius * np.array([np.cos(angle), np.sin(angle)])
        out[names[i]] = [float(base[0]), float(base[1])]
    return out


_TS_ROW = 150.0  # px between time-series rows


def _build_data(
    marks,
    names,
    c_idx,
    stats,
    lag_array,
    mode,
    include_c,
    layout,
    title,
    settings=None,
    pinned=None,
    lower=LOWER_IS_STRONGER,
):
    settings = dict(DEFAULT_SETTINGS) if settings is None else settings
    n, _, n_lag = marks.shape
    lag_array = list(range(n_lag)) if lag_array is None else list(lag_array)
    if len(lag_array) != n_lag:
        raise ValueError(
            f"lag_array has {len(lag_array)} entries, the graph {n_lag} lags"
        )
    # Slot 0 is the contemporaneous slice everywhere (self-loops dropped,
    # pairs listed once); the others are distinct positive lags in any order
    # (a CDNOTS lag_list keeps the order it was given in).
    if (
        any(isinstance(v, bool) or int(v) != v for v in lag_array)
        or lag_array[0] != 0
        or any(v < 1 for v in lag_array[1:])
        or len(set(lag_array)) != len(lag_array)
    ):
        raise ValueError(
            "lag_array must be whole numbers: 0 first, then distinct lags "
            f">= 1, got {lag_array}"
        )
    lag_array = [int(v) for v in lag_array]
    if mode not in ("summary", "time_series"):
        raise ValueError(f"mode must be 'summary' or 'time_series', got {mode!r}")
    cells = _cells(marks, stats, c_idx, include_c, lower)
    keep = [i for i in range(n) if include_c or i not in c_idx]
    # A refine layout may start from a partial dict: the force layout places
    # the rest. Time-series mode has a fixed layout and ignores it.
    refine = mode == "summary" and settings["layout"] == "refine"
    positions = None
    if isinstance(layout, dict):
        given = _check_positions(layout, "layout")
        layout_name = "preset"
        # A partial or misspelt dict would stack the nodes it misses at (0, 0).
        unknown = sorted(set(given) - set(names))
        missing = [names[i] for i in keep if names[i] not in given]
        if unknown or (missing and not refine):
            raise ValueError(
                "layout must give a position for every node shown "
                "(or use layout_refine=True to place the rest): "
                f"missing {missing}, not variables {unknown}"
            )
        if mode == "summary":
            # Any units (e.g. the unit square of "Export positions"): scaled
            # to the canvas, keeping the aspect ratio.
            positions = _scale_layout(
                {k: v for k, v in given.items() if k in names}, len(keep)
            )
            if missing:
                positions = _seed_positions(positions, keep, cells, names)
        else:
            positions = {k: list(v) for k, v in given.items()}
    else:
        # Checked here: in the page an unknown name throws before any control
        # is wired up, and a bare "preset" would stack every node at (0, 0).
        layout_name = str(layout)
        if mode == "time_series" and layout_name != "auto":
            raise ValueError(
                "mode='time_series' uses a fixed layout (one column per time "
                f"slice); layout must be 'auto' or a dict, got {layout!r}"
            )
        if mode == "summary" and layout_name not in _SUMMARY_LAYOUTS:
            raise ValueError(
                f"layout must be one of {list(_SUMMARY_LAYOUTS)} or a dict of "
                f"positions, got {layout!r}"
            )
    pinned = [str(v) for v in (pinned or ())]
    shown = {names[i] for i in keep}
    bad = [v for v in pinned if v not in shown]
    if bad:
        raise ValueError(f"pinned names are not nodes shown: {bad}")
    nodes, edges = [], []
    scale = 1.0
    if mode == "summary":
        if len(keep) > 10:
            auto = _kamada_kawai(keep, cells, names)
        else:
            auto = _edge_aware(keep, cells, names)
        if layout_name == "auto" and auto is not None:
            positions = auto
            layout_name = "preset"
        for i in keep:
            node = {"id": f"n{i}", "label": names[i], "name": names[i]}
            node["isC"] = i in c_idx
            if positions is not None and names[i] in positions:
                x, y = positions[names[i]]
                node["pos"] = {"x": x, "y": -y}
            if auto is not None:
                # What the page's "auto layout" restores.
                node["autoPos"] = {"x": auto[names[i]][0], "y": -auto[names[i]][1]}
            if names[i] in pinned:
                node["pinned"] = True
            nodes.append(node)
        groups = {}
        for i, j, k, m, vals in cells:
            groups.setdefault((i, j, m), []).append(
                {"lag": int(lag_array[k]), "stats": vals}
            )
        for e, ((i, j, m), lags) in enumerate(groups.items()):
            lags.sort(key=lambda r: r["lag"])
            edge = {
                "id": f"e{e}",
                "source": f"n{i}",
                "target": f"n{j}",
                "sourceName": names[i],
                "targetName": names[j],
                "lags": lags,
                "label": ",".join(str(r["lag"]) for r in lags),
                "cpd": 0,
            }
            edge.update(_edge_style(m))
            edges.append(edge)
    else:
        layout_name = "preset"
        max_lag = max(lag_array)
        rows = {i: r for r, i in enumerate(keep)}
        if positions is not None:
            order = sorted(keep, key=lambda i: -positions[names[i]][1])
            rows = {i: r for r, i in enumerate(order)}
        # Many rows zoom the fitted view out; draw nodes, labels and edges
        # larger in proportion so labels stay readable at that zoom. Capped
        # so a node and its label (about 41 * scale px) fit in a row.
        scale = min(_TS_MAX_SCALE, max(1.0, _TS_ROW * (len(keep) - 1) / 950.0))
        # Wider columns for more rows, so the page is not a narrow strip, and
        # room beside each column for the lag-0 arcs.
        dx = max(280.0 * scale, 1.1 * _TS_ROW * (len(keep) - 1) / max(max_lag, 1))
        for i in keep:
            for tau in range(max_lag + 1):
                label = f"{names[i]}(t)" if tau == 0 else f"{names[i]}(t-{tau})"
                nodes.append(
                    {
                        "id": f"n{i}_{tau}",
                        "label": label,
                        "name": names[i],
                        "isC": i in c_idx,
                        "pos": {"x": (max_lag - tau) * dx, "y": rows[i] * _TS_ROW},
                    }
                )
        e = 0
        for i, j, k, m, vals in cells:
            lag = int(lag_array[k])
            gap = abs(rows[i] - rows[j])
            arc = False
            if lag == 0:
                # Lag-0 links join two rows of one column: bend them out to
                # the right of the column, clear of the nodes and labels in
                # between; longer arcs bulge further, so nested arcs separate.
                # The distance is measured to the left of source -> target.
                bulge = min(0.42 * dx, (55.0 + 16.0 * (gap - 1)) * scale)
                cpd = -bulge if rows[j] > rows[i] else bulge
                arc = True
            elif i == j and lag > 1:
                cpd = 30 * (lag - 1)
            else:
                cpd = 0
            for shift in range(max_lag - lag + 1):
                edge = {
                    "id": f"e{e}",
                    "source": f"n{i}_{lag + shift}",
                    "target": f"n{j}_{shift}",
                    "sourceName": names[i],
                    "targetName": names[j],
                    "lags": [{"lag": lag, "stats": vals}],
                    "shift": shift,
                    "label": "",
                    "cpd": cpd,
                }
                if arc:
                    edge["arc"] = True
                edge.update(_edge_style(m))
                edges.append(edge)
                e += 1
    stat_names = list(stats)
    return {
        "mode": mode,
        # One rule for the heading, the PNG band and the page <title>: text,
        # stripped; blank means no title.
        "title": None if title is None else (str(title).strip() or None),
        "layout": layout_name,
        "scale": scale,
        "lags": sorted({int(r["lag"]) for edge in edges for r in edge["lags"]}),
        "stats": stat_names,
        "lowerIsStronger": [s for s in stat_names if s in lower],
        "hasC": any(node["isC"] for node in nodes),
        "settings": settings,
        "cdn": {"src": CYTOSCAPE_CDN, "integrity": CYTOSCAPE_SRI},
        "nodes": nodes,
        "edges": edges,
    }


def _json_for_html(obj):
    """JSON safe inside ``<script>``: ``<``, ``>`` and ``&`` as ``\\u`` escapes.

    So no ``</script>`` or ``<!--`` can appear in the page, whatever the
    variable names hold; ``JSON.parse`` reads the escapes back.
    """
    text = json.dumps(obj, ensure_ascii=True, allow_nan=False)
    return text.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


def _is_url(src):
    return bool(re.match(r"^(https?:)?//", os.fspath(src)))


def _library(js_source):
    """``(src, sri, code)`` for ``js_source``: a URL to load, or the code."""
    if js_source == "cdn":
        return CYTOSCAPE_CDN, CYTOSCAPE_SRI, None
    src = os.fspath(js_source)
    if _is_url(src):
        return src, None, None
    if not os.path.isfile(src):
        raise FileNotFoundError(
            f"js_source must be 'cdn', a URL or an existing file, got {src!r}"
        )
    with open(src, encoding="utf-8") as fh:
        code = fh.read()
    # Inlined: a literal "</script" would end the element early.
    return None, None, re.sub(r"</(script)", r"<\\/\1", code, flags=re.IGNORECASE)


def _script_tag(js_source, uid):
    """The page's ``<script id="lib-<uid>">`` that loads or runs Cytoscape.js.

    "Download HTML" reads it to build a page with the same library.
    """
    src, sri, code = _library(js_source)
    if code is not None:
        return f'<script id="lib-{uid}">\n{code}\n</script>'
    src = html.escape(src, quote=True)
    extra = f' integrity="{sri}" crossorigin="anonymous"' if sri else ""
    return f'<script id="lib-{uid}" src="{src}"{extra}></script>'


def _loader(js_source, uid):
    """Inline in a notebook: the :data:`_LOADER` script for ``js_source``.

    Everything it needs is in its own code, not in other elements' attributes:
    Colab rebuilds each output ``<script>`` from its type and text only, so
    ids and ``data-*`` attributes on scripts do not survive there.
    """
    src, sri, code = _library(js_source)
    values = {
        "UID": uid,
        "SRC": _json_for_html(src),
        "SRI": _json_for_html(sri),
        "CODE": (
            "null"
            if code is None
            else "function (define, module, exports) {\n" + code + "\n}"
        ),
    }
    return re.sub(r"__(UID|SRC|SRI|CODE)__", lambda m: values[m.group(1)], _LOADER)


# Inline in a notebook: load Cytoscape.js once per notebook page and share it
# as a promise. A page with RequireJS (classic Notebook) would register the
# library as an AMD module instead of the global, so `define` is hidden while
# it loads, and inlined code runs with `define`, `module` and `exports`
# undefined. Each viewer records its own library in `__causaltsLibs` for
# "Download HTML", even when another viewer already loaded one.
_LOADER = """<script>(function () {
  var SRC = __SRC__, SRI = __SRI__, CODE = __CODE__;
  (window.__causaltsLibs = window.__causaltsLibs || {})["__UID__"] = { src: SRC, code: CODE };
  if (typeof window.cytoscape === "function" || window.__causaltsCytoscape) { return; }
  var p = new Promise(function (resolve, reject) {
    var amd = typeof window.define === "function" && window.define.amd ? window.define : null;
    function settle() {
      if (amd) { window.define = amd; }
      if (typeof window.cytoscape === "function") { resolve(window.cytoscape); }
      else { reject(new Error("not loaded")); }
    }
    if (amd) { window.define = undefined; }
    if (SRC) {
      var s = document.createElement("script");
      s.src = SRC;
      if (SRI) { s.integrity = SRI; s.crossOrigin = "anonymous"; }
      s.onload = settle; s.onerror = settle;
      document.head.appendChild(s);
    } else {
      try { CODE.call(window); } catch (e) { if (window.console) { console.error(e); } }
      settle();
    }
  });
  window.__causaltsCytoscape = p;
  // After a failure the next viewer (e.g. a re-run with another js_source)
  // tries again. Inline code settles before the assignment above, so the
  // global is cleared here, not in settle().
  p.catch(function () {
    if (window.__causaltsCytoscape === p) { window.__causaltsCytoscape = null; }
  });
})();</script>"""


_WIDTH = re.compile(r"^\d+(\.\d+)?(px|em|rem|vh|vw|%)$")


class InteractiveGraph:
    """An interactive Cytoscape.js view of a causal graph.

    Made by :func:`plot_interactive`. Displays inline in Jupyter (JupyterLab,
    classic Notebook, VS Code) through :meth:`_repr_html_`: one ``<div>``
    whose styles and element ids are scoped to the viewer, not an iframe (a
    nested frame swallows the mouse wheel in VS Code notebooks). Cytoscape.js
    is loaded once per notebook page.

    Attributes
    ----------
    data : dict
        The graph as embedded in the page: ``nodes``, ``edges`` (each with
        its ``mark``, ``lags`` and per-lag ``stats``), the ``lags`` and
        ``stats`` present, ``mode``, ``layout`` and the validated
        ``settings``.
    """

    def __init__(self, data, js_source="cdn", height="600px", width="auto"):
        self.data = data
        if js_source != "cdn" and not _is_url(js_source):
            if not os.path.isfile(os.fspath(js_source)):
                raise FileNotFoundError(
                    "js_source must be 'cdn', a URL or an existing file, "
                    f"got {os.fspath(js_source)!r}"
                )
        self.js_source = js_source
        if isinstance(height, (int, float)) and not isinstance(height, bool):
            height = f"{int(height)}px"
        if not isinstance(height, str) or not _CSS_LENGTH.match(height):
            raise ValueError(
                f"height must be a CSS length such as '600px', got {height!r}"
            )
        self.height = height
        if isinstance(width, (int, float)) and not isinstance(width, bool):
            width = f"{int(width)}px"
        if not isinstance(width, str) or not (width == "auto" or _WIDTH.match(width)):
            raise ValueError(
                "width must be 'auto' or a CSS length such as '700px' or '100%', "
                f"got {width!r}"
            )
        self.width = width

    def _source(self, offline):
        """The js_source to build with: a local file when ``offline``."""
        if not offline:
            return self.js_source
        if self.js_source != "cdn":
            if not _is_url(self.js_source):
                return self.js_source  # a local file: inlined anyway
            raise ValueError(
                "offline=True embeds the pinned Cytoscape.js: use "
                "js_source='cdn' (downloaded once and cached) or a local file, "
                f"not the URL {os.fspath(self.js_source)!r}"
            )
        return fetch_cytoscape()

    def to_html(self, offline=False):
        """The viewer as one self-contained HTML page (a string).

        With ``offline=True`` the page embeds Cytoscape.js (see :meth:`save`).
        """
        return self._page(self._source(offline))

    def _root(self, uid):
        """The viewer itself: one ``<div>`` with its styles and scripts."""
        values = {
            "HEIGHT": self.height,
            "WIDTH": self.width,
            "UID": uid,
            # A JS string literal that the viewer passes to JSON.parse.
            "DATA": _json_for_html(
                json.dumps(self.data, ensure_ascii=True, allow_nan=False)
            ),
        }
        # One pass: substituted text is never scanned again for placeholders.
        return _PLACEHOLDER.sub(lambda m: values[m.group(1)], _ROOT)

    def _page(self, js_source=None):
        uid = uuid.uuid4().hex[:8]
        title = self.data.get("title") or "Causal graph"
        values = {
            "TITLE": html.escape(str(title)),
            "CYTOSCAPE": _script_tag(
                self.js_source if js_source is None else js_source, uid
            ),
            "ROOT": self._root(uid),
        }
        return _PLACEHOLDER.sub(lambda m: values[m.group(1)], _PAGE)

    def _fragment(self, js_source=None):
        """The viewer for embedding in another HTML page: the ``lib-<uid>``
        script that :meth:`_page` puts in the head, then the viewer ``<div>``."""
        uid = uuid.uuid4().hex[:8]
        lib = _script_tag(self.js_source if js_source is None else js_source, uid)
        return lib + "\n" + self._root(uid)

    def save(self, path, offline=False):
        """Write :meth:`to_html` to ``path`` (one file) and return the path.

        ``offline=False`` keeps the page small; it loads Cytoscape.js from
        the pinned CDN build when opened, so it needs internet then. With
        ``offline=True`` the library is embedded: the local ``js_source``
        file if one was given, else the pinned build, downloaded once,
        checked against its SRI hash and cached in the user cache directory
        (see :func:`fetch_cytoscape`). A failed download raises a
        :class:`RuntimeError` that says how to pass a local file instead.
        """
        page = self.to_html(offline=offline)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(page)
        return path

    def _repr_html_(self):
        # Inline, not in an iframe: a nested frame swallows the mouse wheel
        # in VS Code notebooks (it only forwards wheel events from its own
        # output frame), so scrolling over the graph would not scroll the
        # notebook. Everything is scoped by a per-viewer id, and Cytoscape.js
        # is loaded once per notebook page.
        uid = uuid.uuid4().hex[:8]
        return _loader(self.js_source, uid) + self._root(uid)

    def __repr__(self):
        return (
            f"InteractiveGraph(mode={self.data['mode']!r}, "
            f"nodes={len(self.data['nodes'])}, edges={len(self.data['edges'])})"
        )


def plot_interactive(
    graph_or_result,
    var_names=None,
    mode="summary",
    edge_stats=None,
    include_c=True,
    layout="auto",
    filename=None,
    js_source="cdn",
    height="600px",
    *,
    width="auto",
    c_nodes=None,
    lag_array=None,
    title=None,
    theme=None,
    settings=None,
    self_loops=None,
    layout_refine=None,
    pinned=None,
):
    """Interactive view of a causal graph, as HTML or an inline notebook widget.

    ``graph[cause, effect, lag]`` means ``cause(t-lag) -> effect(t)``. The page
    shows hover tooltips (cause, effect, lag, mark and every statistic), drag,
    zoom, click-a-node neighbourhood highlighting (click the background to
    clear), a search box, one checkbox per lag, a slider that hides edges
    past a threshold on a chosen statistic, an on/off toggle for the C nodes,
    a legend and a PNG export.

    The tools sit in a small icon bar over the graph's top-right corner,
    shown while the pointer is over the graph (always on touch screens and
    while a panel is open): download PNG, download HTML (online, or offline
    with Cytoscape.js embedded; both keep the current positions and
    settings), export positions (a JSON file for ``layout=`` or
    :func:`load_positions`) | wheel zoom, drag modes pan / move nodes / box
    select | zoom in, zoom out, fit, reset to the initial view | filters
    (search, lags, threshold, C nodes) and settings.

    Wheel zoom starts off, so scrolling the notebook over the graph scrolls
    the notebook: click the graph or the magnifier to turn it on (the graph
    is outlined), and click again, click outside it or press Esc to turn it
    off. Dragging and hover work throughout. The settings panel holds
    tooltip fields, node and label size, label position, edge width and
    colour (by mark, one colour, or by a statistic: diverging for signed
    ones), self-loops, theme and layout (keep, auto, or refine from the
    current positions), with "Export settings" for ``settings=``. Self-loops
    point into the widest free angle around their node, recomputed as nodes
    are dragged.

    Mark styles (each end is drawn from its character in the mark):

    ======== ===================================================================
    ``-->``  directed: dark grey solid line, arrowhead at the effect
    ``o-o``  unresolved: one orange line with a hollow circle at each end
             (never two arrows)
    ``x-x``  conflict: red dotted line with a bar at each end
    ``<->``  bidirected (latent common cause): blue dashed line, two heads
    other    PAG marks such as ``o->``: grey line, ends drawn per character
    ======== ===================================================================

    C nodes are gold diamonds; observed variables are blue circles.

    Parameters
    ----------
    graph_or_result : ndarray or CausalResult
        A ``(d, d, max_lag+1)`` binary graph or tigramite mark array
        (``"-->"``, ``"o-o"``, ...), or a discovery result. A result passes
        its :meth:`~causalts.result.CausalResult.to_marks`, names, C nodes,
        lag list and every per-edge statistic it holds (``val_matrix`` or
        ``edge_strength`` as *strength*; ``pvalue_matrix``, ``p_matrix`` or
        ``edge_pvalue`` as *p-value*; ``gate_values`` as *gate*;
        ``stability_scores``; ``lag_importance``). Its C nodes stay C nodes
        when ``var_names`` renames them; a generated C label that equals an
        observed name gets a suffix (``C_2``).
    var_names : list of str, optional
        One name per row of the graph. Defaults to ``X0, X1, ...`` (or the
        result's names).
    mode : {"summary", "time_series"}
        ``"summary"``: one node per variable; the lags of one cause-effect
        pair with the same mark merge into one edge labelled ``1,3`` (the
        tooltip lists each lag). Self-loops show autodependence.
        ``"time_series"``: nodes ``X(t-k)`` for ``k = 0..max_lag``, one column
        per time slice, each link repeated over the window.
    edge_stats : dict of str to ndarray, optional
        Extra per-edge statistics, ``{label: array}`` on the graph's axes,
        e.g. ``{"persistence": boot["persistence"]}`` from
        :func:`causalts.bootstrap.temporal_bootstrap`. Added to (and
        overriding) the result's statistics. An array over exactly the
        observed variables is padded for C rows that come last (as in
        CDNOTS results); any other shape raises. NaN means "not available".
        A one-way lag-0 edge shows its cause's cell only (a NaN there stays
        missing); an unoriented lag-0 pair (``o-o``, ``x-x``, ``<->``) shows
        the stronger of its two cells. A value may be ``(array, kind)`` to say
        how to read it: ``"pvalue"`` (or ``"lower"``: small values are strong)
        or ``"strength"`` (or ``"higher"``), e.g. ``{"p max": (pmax,
        "pvalue")}``. Without a kind, only a name that is exactly ``pval``,
        ``pvalue``, ``p-value``, ``p_value`` or ``p value``, or a plural of
        one such as ``pvalues`` (any case), with
        values in [0, 1], is read as a p-value; any other name is a strength.
        A bare ``p`` or a suffixed name (``"p max"``, ``"p_corr"``) is not
        guessed, since persistence and partial correlations are often named
        so: it is read as a strength with a warning. For
        p-values (and other ``"lower"`` statistics) the slider hides values
        *above* the threshold, and an unoriented pair shows the smaller cell.
        It moves on a log scale (so cut-offs such as 1e-6 are reachable)
        when no value is negative, linearly otherwise; colouring by such a
        statistic uses -log10 only for values in [0, 1]. For every other
        statistic the slider hides ``|value|`` *below* the threshold, on a
        linear scale. A lag without the chosen statistic is never hidden by
        the slider.
    include_c : bool, default True
        Keep the C node(s). With ``False`` they and their edges are left out
        of the page entirely; with ``True`` the page has a toggle.
    layout : str or dict, default "auto"
        Summary mode: a Cytoscape layout name (``"circle"``, ``"cose"``,
        ``"grid"``, ``"concentric"``, ``"breadthfirst"``), ``"auto"`` (up to
        10 nodes, the static plot's edge-aware search, which reduces edge
        crossings, with a circle only for 2 or fewer nodes or no edges;
        above that a Kamada-Kawai layout per connected component, packed in
        rows; the same on every call) or ``{name: (x,
        y)}`` positions with y up, in any units (they are scaled to the
        canvas, keeping the aspect ratio), such as the file of the page's
        "Export positions" button read by :func:`load_positions`.
        Time-series mode: ``"auto"``, or a dict whose ``y`` values order the
        rows. A dict must cover every node shown (unless ``layout_refine``)
        and name only variables; any other string raises.
    filename : str or path, optional
        Also save the page there.
    js_source : str or path, default "cdn"
        Where the page loads Cytoscape.js: ``"cdn"`` (pinned version with an
        SRI hash; needs network when viewed), a URL, or a local file whose
        contents are inlined, for fully offline pages.
    height : str or int, default "600px"
        Height of the graph canvas: a CSS length in ``px``, ``em``, ``rem``,
        ``vh`` or ``vw`` (an int is pixels). ``em`` is the viewer's 13px font;
        ``rem`` and ``vh`` / ``vw`` refer to the page or notebook it sits in.
        Percentages are refused: the viewer has no fixed height for them to
        refer to.
    width : str or int, default "auto"
        Width of the viewer. ``"auto"`` sizes it from the laid-out graph's
        bounding box at the canvas height (plus room for labels and
        self-loops), at least 420px for the tool bar and at most the width of
        the notebook output or page, left-aligned. A CSS length (``px``,
        ``em``, ``rem``, ``vh``, ``vw`` or ``%``; an int is pixels) is used as
        given; ``"100%"`` fills the container. The legend wraps to this width.
    c_nodes : list of str or int, optional
        Names or indices of C nodes in a raw graph (a result supplies its own).
    lag_array : list of int, optional
        Actual lag of each lag index, e.g. ``[0, 1, 3]`` for a run with
        ``lag_list=[1, 3]``: 0 first, then distinct whole lags >= 1 (in any
        order); anything else raises.
    title : str, optional
        Shown above the graph, in the PNG export, and as the HTML page's
        ``<title>``.
    theme : {"light", "dark", "auto"}, optional
        Colour theme; ``"auto"`` follows ``prefers-color-scheme`` and, inline
        in JupyterLab or VS Code, the notebook's theme where it can be
        detected. Default: the ``settings`` value, else ``"light"``.
    settings : dict or path, optional
        The viewer's look, as written by its "Export settings" button: a dict
        or the JSON file. Keys (see :data:`DEFAULT_SETTINGS`): ``theme``,
        ``node_size``, ``label_size`` (px), ``label_position`` (``"below"``:
        under the node, or above or beside it when an edge arrives from
        below, so the label never hides an arrowhead; ``"inside"`` the node,
        which grows to fit it; or ``"hidden"``: the name is in the tooltip
        only), ``edge_width``, ``edge_color``
        (``"mark"``, ``"single"`` with ``edge_color_value`` such as
        ``"#555555"``, or ``"stat"`` with ``edge_color_stat`` a statistic
        name; a statistic the graph lacks falls back to mark colours),
        ``tooltip_fields`` (None for all, or a list of ``"cause"``,
        ``"effect"``, ``"lag"``, ``"mark"`` and statistic names),
        ``self_loops`` and ``layout`` (``"keep"`` the positions, re-run
        ``"auto"`` layout, or ``"refine"``; summary mode only). Unknown keys
        and bad values raise :class:`ValueError`. The keyword arguments
        ``theme``, ``self_loops`` and ``layout_refine`` override it.
    self_loops : bool, optional
        Draw self-loops (autodependence). Default: the ``settings`` value,
        else True. The settings panel toggles them too.
    layout_refine : bool, optional
        Summary mode: run the force layout (Cytoscape's ``cose``) starting
        from the ``layout`` positions instead of keeping them. The dict may
        then leave nodes out; they start next to their placed neighbours.
        Default: ``settings["layout"] == "refine"``.
    pinned : list of str, optional
        Names of nodes that keep their position when the page refines or
        re-runs the layout.

    Returns
    -------
    InteractiveGraph
        Has ``to_html()``, ``save(path)`` and renders inline in Jupyter.

    Examples
    --------
    Not run as a doctest, as it renders a figure and writes a file:

    >>> view = plot_interactive(result, mode="summary")        # doctest: +SKIP
    >>> view.save("graph.html")                                 # doctest: +SKIP
    """
    stats = {}
    c_idx = set()
    if _is_result(graph_or_result):
        marks, names, c_idx, stats, res_lags = _from_result(graph_or_result)
        if lag_array is None:
            lag_array = res_lags
        if var_names is not None:
            given = [str(v) for v in var_names]
            n_obs = len(names) - len(c_idx)
            trailing = c_idx == set(range(n_obs, len(names)))
            if c_idx and trailing and len(given) == n_obs:
                # Names for exactly the observed variables: keep the result's
                # C labels, suffixed where one equals a new observed name.
                # Any other length reaches the length check below.
                given = given + _unique_labels(given, names[n_obs:])
            names = given
    else:
        marks = _as_marks(graph_or_result)
        n = marks.shape[0]
        names = (
            [f"X{i}" for i in range(n)]
            if var_names is None
            else [str(v) for v in var_names]
        )
    if len(names) != marks.shape[0]:
        raise ValueError(
            f"var_names has {len(names)} entries but the graph has "
            f"{marks.shape[0]} variables"
        )
    if len(set(names)) != len(names):
        raise ValueError("var_names must be unique")
    if c_nodes is not None:

        def _known(c):
            if isinstance(c, (bool, np.bool_)):
                return False  # a boolean mask, not indices
            if isinstance(c, (int, np.integer)):
                return 0 <= int(c) < len(names)
            return str(c) in names

        unknown = [c for c in c_nodes if not _known(c)]
        if unknown:
            raise ValueError(f"c_nodes not in var_names: {unknown}")
        c_idx = {
            int(c) if isinstance(c, (int, np.integer)) else names.index(str(c))
            for c in c_nodes
        }
    lower = {s for s in stats if s in LOWER_IS_STRONGER}
    user = set()
    for label, value in (edge_stats or {}).items():
        label = str(label)
        if label in _TOOLTIP_FIELDS:
            # These name the tooltip's own columns (and tooltip_fields).
            raise ValueError(
                f"edge_stats label {label!r} is reserved for the tooltip's "
                f"{label} column; choose another name"
            )
        stats[label], is_lower = _split_stat(label, value)
        user.add(label)
        lower.discard(label)
        if is_lower:
            lower.add(label)
    fitted = {}
    for label, arr in stats.items():
        try:
            fitted[label] = _fit_stat(label, arr, marks.shape, c_idx)
        except ValueError:
            if label in user:
                raise
            _warn(f"{label!r} does not match the graph's shape and is not shown")
    cfg = _load_settings(settings)
    overrides = {"theme": theme, "self_loops": self_loops}
    if layout_refine is not None:
        if layout_refine and mode != "summary":
            raise ValueError("layout_refine needs mode='summary'")
        overrides["layout"] = "refine" if layout_refine else "keep"
    overrides = {k: v for k, v in overrides.items() if v is not None}
    checked = _load_settings(overrides)
    cfg.update({k: checked[k] for k in overrides})
    data = _build_data(
        marks,
        names,
        c_idx,
        fitted,
        lag_array,
        mode,
        include_c,
        layout,
        title,
        settings=cfg,
        pinned=pinned,
        lower=lower,
    )
    view = InteractiveGraph(data, js_source=js_source, height=height, width=width)
    if filename is not None:
        view.save(filename)
    return view


_PAGE_EM_PX = 13.0  # body font size set in _PAGE
_PAGE_REM_PX = 16.0  # root font size set in _PAGE

_PLACEHOLDER = re.compile(r"__(TITLE|HEIGHT|WIDTH|CYTOSCAPE|UID|DATA|ROOT)__")
_TOOLTIP_FIELDS = ("cause", "effect", "lag", "mark")

_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>__TITLE__</title>
__CYTOSCAPE__
<style>body { margin: 0; }</style>
</head>
<body>
__ROOT__
</body>
</html>
"""

# The viewer: one <div> holding its styles, markup and scripts. Every rule and
# id is scoped by the per-viewer id, so it can sit inline in a notebook page
# next to other viewers without restyling the host.
_ROOT = r"""<div class="causalts-viewer" id="root-__UID__" data-width="__WIDTH__">
<style>
  #root-__UID__ { --bg: #ffffff; --fg: #222222; --muted: #444444; --line: #dddddd;
          --panel: #f7f7f7; --input-bg: #ffffff; --tip-bg: rgba(255,255,255,0.97);
          --tip-line: #999999; --accent: #2a78d6; --node: #cfe3f5;
          --node-line: #2a78d6; --cnode: #F5D76E; --cnode-line: #a07c00;
          --directed: #333333; --unresolved: #E69F00; --conflict: #D55E00;
          --bidirected: #0072B2; --other: #777777; --icon: #8a8a8a;
          --icon-hover: #2b2b2b; --bar-bg: rgba(255,255,255,0.8);
          color-scheme: light; box-sizing: border-box; max-width: 100%;
          font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
          font-size: 13px; line-height: 1.35; color: var(--fg); background: var(--bg);
          text-align: left; }
  #root-__UID__ *, #root-__UID__ *::before, #root-__UID__ *::after {
          box-sizing: border-box; }
  #root-__UID__ button, #root-__UID__ select, #root-__UID__ input[type=search] {
          font: inherit; color: var(--fg); background: var(--input-bg);
          border: 1px solid var(--line); border-radius: 3px; padding: 1px 6px;
          margin: 0; min-height: 0; line-height: 1.35; }
  #root-__UID__ button { cursor: pointer; }
  #root-__UID__ input[type=checkbox], #root-__UID__ input[type=range] {
          accent-color: var(--accent); margin: 0 3px 0 0; vertical-align: middle; }
  #root-__UID__ label { white-space: nowrap; }
  #wrap-__UID__ { position: relative; overflow: hidden; }
  #wrap-__UID__:focus { outline: none; }
  #wrap-__UID__.zoom-on { outline: 2px solid var(--accent); outline-offset: -2px; }
  #cy-__UID__ { width: 100%; height: __HEIGHT__; }
  /* Corner tool bar (plotly-modebar style): shown while the pointer is over
     the graph, while a panel is open, on keyboard focus and on touch screens. */
  #bar-__UID__ { position: absolute; top: 4px; right: 4px; z-index: 15;
          display: flex; gap: 8px; padding: 2px 3px; border-radius: 3px;
          background: var(--bar-bg); opacity: 0; transition: opacity 0.15s; }
  #wrap-__UID__:hover #bar-__UID__, #bar-__UID__:focus-within,
  #bar-__UID__.show { opacity: 1; }
  @media (hover: none) { #bar-__UID__ { opacity: 1; } }
  #bar-__UID__ .grp { display: flex; gap: 1px; }
  #root-__UID__ #bar-__UID__ button { display: inline-flex; align-items: center;
          justify-content: center; width: 24px; height: 24px; padding: 0;
          border: none; border-radius: 3px; background: transparent;
          color: var(--icon); }
  #root-__UID__ #bar-__UID__ button:hover,
  #root-__UID__ #bar-__UID__ button:focus-visible { color: var(--icon-hover); }
  #root-__UID__ #bar-__UID__ button:disabled { opacity: 0.35; cursor: default; }
  #root-__UID__ #bar-__UID__ button[aria-pressed=true],
  #root-__UID__ #bar-__UID__ button[aria-expanded=true] { color: var(--accent); }
  #bar-__UID__ svg { width: 17px; height: 17px; fill: none; stroke: currentColor;
          stroke-width: 1.8; stroke-linecap: round; stroke-linejoin: round; }
  /* Panels: small cards under the bar at the right edge, inside the canvas. */
  #root-__UID__ .pop { position: absolute; top: 34px; right: 6px; z-index: 20;
          background: var(--panel); border: 1px solid var(--line); border-radius: 4px;
          padding: 8px; box-shadow: 0 2px 8px rgba(0,0,0,0.25); display: flex;
          flex-direction: column; gap: 6px; min-width: 230px;
          max-width: calc(100% - 12px); max-height: calc(100% - 42px); overflow: auto; }
  #root-__UID__ .pop[hidden] { display: none; }
  #root-__UID__ .pop .row { display: flex; align-items: center;
          justify-content: space-between; gap: 8px; white-space: nowrap; }
  #root-__UID__ .pop fieldset { border: 1px solid var(--line); border-radius: 3px;
          margin: 0; padding: 4px 6px; display: flex; flex-wrap: wrap; gap: 2px 10px; }
  #root-__UID__ .pop legend { padding: 0 3px; color: var(--muted); }
  #root-__UID__ .pop .msg { color: var(--muted); white-space: normal; max-width: 260px; }
  #root-__UID__ .pop h4 { margin: 0; font-size: 12px; font-weight: 600; color: var(--muted); }
  #hint-__UID__ { position: absolute; left: 50%; bottom: 10px; z-index: 12;
          transform: translateX(-50%); padding: 3px 9px; border-radius: 3px;
          font-size: 12px; color: #fff; background: rgba(40,40,40,0.85);
          pointer-events: none; opacity: 0; transition: opacity 0.25s; }
  #hint-__UID__.on { opacity: 1; }
  #tip-__UID__ { position: absolute; display: none; pointer-events: none; z-index: 10;
          background: var(--tip-bg); border: 1px solid var(--tip-line);
          border-radius: 4px; padding: 6px 8px;
          max-width: min(480px, calc(100% - 8px)); max-height: calc(100% - 8px);
          overflow: hidden; box-shadow: 0 2px 6px rgba(0,0,0,0.15); }
  #tip-__UID__.pinned { pointer-events: auto; overflow: auto; }
  #tip-__UID__ table { border-collapse: collapse; }
  #tip-__UID__ td { padding: 1px 6px 1px 0; overflow-wrap: anywhere; }
  #tip-__UID__ .head { font-weight: 600; margin-bottom: 3px; }
  #tip-__UID__ .more { color: var(--muted); margin-top: 3px; }
  #root-__UID__ #tip-__UID__ .close { float: right; margin-left: 8px; padding: 0 5px; }
  #legend-__UID__ { display: flex; flex-wrap: wrap; gap: 4px 18px; padding: 4px 8px;
          border-top: 1px solid var(--line); color: var(--muted); }
  #legend-__UID__ > span { display: inline-flex; align-items: center; gap: 5px; }
  #legend-__UID__ code { font-size: 12px; color: inherit; background: none; padding: 0; }
  #scale-bar-__UID__ { display: inline-block; width: 90px; height: 8px;
          border: 1px solid var(--line); }
  #root-__UID__ .s-directed { stroke: var(--directed); }
  #root-__UID__ .f-directed { fill: var(--directed); }
  #root-__UID__ .s-unresolved { stroke: var(--unresolved); }
  #root-__UID__ .s-conflict { stroke: var(--conflict); }
  #root-__UID__ .s-bidirected { stroke: var(--bidirected); }
  #root-__UID__ .f-bidirected { fill: var(--bidirected); }
  #root-__UID__ .f-bg { fill: var(--bg); }
  #root-__UID__ .lg-node { fill: var(--node); stroke: var(--node-line); }
  #root-__UID__ .lg-cnode { fill: var(--cnode); stroke: var(--cnode-line); }
  #err-__UID__ { color: #d33; padding: 8px; display: none; }
  #title-__UID__ { margin: 0; padding: 4px 6px 6px; font-size: 15px; font-weight: 600;
          line-height: 1.3; color: var(--fg); overflow-wrap: anywhere; }
  #title-__UID__[hidden] { display: none; }
</style>
<div id="title-__UID__" hidden></div>
<div id="err-__UID__">Cytoscape.js could not be loaded. Check the network
  connection, or build the page with <code>js_source=</code> a local copy.</div>
<div id="wrap-__UID__" tabindex="-1">
  <div id="cy-__UID__"></div>
  <div id="tip-__UID__"></div>
  <div id="hint-__UID__" role="status" aria-live="polite"></div>
  <div id="bar-__UID__" role="toolbar" aria-label="Graph tools">
    <div class="grp">
      <button id="png-__UID__" type="button" title="Download PNG" aria-label="Download PNG"><svg viewBox="0 0 24 24"><path d="M3 8h4l2-3h6l2 3h4v11H3z"/><circle cx="12" cy="13" r="3.5"/></svg></button>
      <button id="dl-__UID__" type="button" title="Download HTML (online or offline)" aria-label="Download HTML" aria-haspopup="true" aria-expanded="false" aria-controls="dl-pop-__UID__"><svg viewBox="0 0 24 24"><path d="M4 4h12l4 4v12H4z"/><path d="M8 4v5h7V4"/><rect x="7.5" y="13" width="9" height="5"/></svg></button>
      <button id="pos-__UID__" type="button" title="Export node positions (JSON for layout= or load_positions())" aria-label="Export node positions"><svg viewBox="0 0 24 24"><path d="M12 21s-6-6.1-6-10.6a6 6 0 0 1 12 0C18 14.9 12 21 12 21z"/><circle cx="12" cy="10.4" r="2.2"/></svg></button>
    </div>
    <div class="grp">
      <button id="zoom-__UID__" type="button" aria-pressed="false" title="Wheel zoom (off): click to zoom with the mouse wheel, or click the graph; Esc turns it off" aria-label="Wheel zoom"><svg viewBox="0 0 24 24"><circle cx="10.5" cy="10.5" r="6"/><path d="M15 15l5.5 5.5"/></svg></button>
      <button id="mode-pan-__UID__" type="button" aria-pressed="false" title="Drag mode: pan (dragging anywhere moves the view)" aria-label="Pan mode"><svg viewBox="0 0 24 24"><path d="M12 3v18M3 12h18M9.5 5.5L12 3l2.5 2.5M9.5 18.5L12 21l2.5-2.5M5.5 9.5L3 12l2.5 2.5M18.5 9.5L21 12l-2.5 2.5"/></svg></button>
      <button id="mode-move-__UID__" type="button" aria-pressed="true" title="Drag mode: move nodes (dragging a node moves it, the background pans)" aria-label="Move nodes mode"><svg viewBox="0 0 24 24"><circle cx="8" cy="8" r="4.5"/><path d="M11.5 11.5l8.5 3.5-3.8 1.4-1.4 3.8z"/></svg></button>
      <button id="mode-box-__UID__" type="button" aria-pressed="false" title="Box select nodes (drag a box; Esc clears)" aria-label="Box select mode"><svg viewBox="0 0 24 24"><rect x="4" y="5" width="16" height="14" stroke-dasharray="3 2.5"/></svg></button>
    </div>
    <div class="grp">
      <button id="zin-__UID__" type="button" title="Zoom in" aria-label="Zoom in"><svg viewBox="0 0 24 24"><path d="M12 5v14M5 12h14"/></svg></button>
      <button id="zout-__UID__" type="button" title="Zoom out" aria-label="Zoom out"><svg viewBox="0 0 24 24"><path d="M5 12h14"/></svg></button>
      <button id="fit-__UID__" type="button" title="Fit the whole graph in view" aria-label="Fit graph"><svg viewBox="0 0 24 24"><path d="M4 9V4h5M15 4h5v5M20 15v5h-5M9 20H4v-5"/></svg></button>
      <button id="home-__UID__" type="button" title="Reset to the initial positions and zoom" aria-label="Reset view"><svg viewBox="0 0 24 24"><path d="M3.5 11.5L12 4l8.5 7.5"/><path d="M6 10v10h12V10"/></svg></button>
    </div>
    <div class="grp">
      <button id="filter-__UID__" type="button" title="Filters: search, lags, threshold, C nodes" aria-label="Filters" aria-haspopup="true" aria-expanded="false" aria-controls="filter-pop-__UID__"><svg viewBox="0 0 24 24"><path d="M4 5h16l-6.2 7.2V18L10.2 20v-7.8z"/></svg></button>
      <button id="set-__UID__" type="button" title="Settings" aria-label="Settings" aria-haspopup="true" aria-expanded="false" aria-controls="set-pop-__UID__"><svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="2.6"/><circle cx="12" cy="12" r="6.3"/><path d="M12 2.5v3.2M12 18.3v3.2M2.5 12h3.2M18.3 12h3.2M5.3 5.3l2.2 2.2M16.5 16.5l2.2 2.2M5.3 18.7l2.2-2.2M16.5 7.5l2.2-2.2"/></svg></button>
    </div>
  </div>
  <div class="pop" id="dl-pop-__UID__" hidden>
    <h4>Download HTML</h4>
    <button id="dl-online-__UID__" type="button">Online (small, needs internet)</button>
    <button id="dl-offline-__UID__" type="button">Offline (embeds Cytoscape.js)</button>
    <span class="msg" id="dl-msg-__UID__">Keeps the current positions and settings.</span>
  </div>
  <div class="pop" id="filter-pop-__UID__" hidden>
    <h4>Filters</h4>
    <label class="row">Search <input id="search-__UID__" type="search" placeholder="variable"></label>
    <fieldset id="lags-__UID__"><legend>Lags</legend></fieldset>
    <div class="row" id="thr-box-__UID__" style="display:none">
      <select id="stat-__UID__" aria-label="statistic"></select>
      <span id="thr-val-__UID__"></span></div>
    <input id="thr-__UID__" type="range" min="0" max="1000" value="0"
           aria-label="threshold" style="display:none">
    <label class="row" id="c-box-__UID__" style="display:none"><span>C nodes</span>
      <input id="c-__UID__" type="checkbox" checked></label>
  </div>
  <div class="pop" id="set-pop-__UID__" hidden>
    <h4>Settings</h4>
    <div class="row"><span>Theme</span><select id="s-theme-__UID__">
      <option value="light">light</option><option value="dark">dark</option>
      <option value="auto">auto</option></select></div>
    <div class="row"><span>Node size</span>
      <input id="s-node_size-__UID__" type="range" min="4" max="80" step="1"></div>
    <div class="row"><span>Label size</span>
      <input id="s-label_size-__UID__" type="range" min="4" max="36" step="1"></div>
    <div class="row"><span>Labels</span><select id="s-label_position-__UID__">
      <option value="below">below the node (clear of edges)</option>
      <option value="inside">inside the node</option>
      <option value="hidden">hidden (tooltip only)</option></select></div>
    <div class="row"><span>Edge width</span>
      <input id="s-edge_width-__UID__" type="range" min="0.5" max="10" step="0.1"></div>
    <div class="row"><span>Edge colour</span><span>
      <select id="s-edge_color-__UID__"></select>
      <input id="s-edge_color_value-__UID__" type="color" aria-label="edge colour">
    </span></div>
    <label class="row" id="s-loops-row-__UID__"><span>Self-loops</span>
      <input id="s-self_loops-__UID__" type="checkbox"></label>
    <div class="row" id="s-layout-row-__UID__"><span>Layout</span><span>
      <select id="s-layout-__UID__">
        <option value="keep">keep positions</option>
        <option value="auto">auto layout</option>
        <option value="refine">refine (force layout)</option></select>
      <button id="s-run-__UID__" type="button">Run</button></span></div>
    <fieldset id="s-tip-__UID__"><legend>Tooltip shows</legend></fieldset>
    <button id="s-export-__UID__" type="button">Export settings</button>
  </div>
</div>
<div id="legend-__UID__">
  <span><svg width="44" height="12"><line class="s-directed" x1="2" y1="6" x2="34"
    y2="6" stroke-width="2"/><polygon class="f-directed" points="34,1 43,6 34,11"/></svg>
    <code>--&gt;</code> directed</span>
  <span><svg width="44" height="12"><line class="s-unresolved" x1="8" y1="6" x2="36"
    y2="6" stroke-width="2"/><circle class="s-unresolved f-bg" cx="5" cy="6" r="3.5"
    stroke-width="1.5"/><circle class="s-unresolved f-bg" cx="39" cy="6" r="3.5"
    stroke-width="1.5"/></svg> <code>o-o</code> unresolved</span>
  <span><svg width="44" height="12"><line class="s-conflict" x1="3" y1="6" x2="41"
    y2="6" stroke-width="2" stroke-dasharray="2,3"/><line class="s-conflict" x1="3"
    y1="1" x2="3" y2="11" stroke-width="2"/><line class="s-conflict" x1="41" y1="1"
    x2="41" y2="11" stroke-width="2"/></svg> <code>x-x</code> conflict</span>
  <span><svg width="44" height="12"><line class="s-bidirected" x1="10" y1="6" x2="34"
    y2="6" stroke-width="2" stroke-dasharray="6,3"/><polygon class="f-bidirected"
    points="10,1 1,6 10,11"/><polygon class="f-bidirected" points="34,1 43,6 34,11"/>
    </svg> <code>&lt;-&gt;</code> bidirected</span>
  <span><svg width="14" height="14"><circle class="lg-node" cx="7" cy="7" r="6"/></svg>
    variable</span>
  <span id="legend-c-__UID__" style="display:none"><svg width="14" height="14">
    <polygon class="lg-cnode" points="7,0 14,7 7,14 0,7"/></svg> C node</span>
  <span id="scale-__UID__" style="display:none"><span id="scale-name-__UID__"></span>
    <span id="scale-lo-__UID__"></span><span id="scale-bar-__UID__"></span>
    <span id="scale-hi-__UID__"></span></span>
</div>
<script>
(function () {
  "use strict";
  var U = "__UID__";
  function el(id) { return document.getElementById(id + "-" + U); }
  var root = el("root");
  // The viewer as served, before any script changes it: the base that
  // "Download HTML" fills with the current positions and settings.
  var PRISTINE = root.outerHTML;
  // The data is in this script, not an element of its own: Colab drops
  // the ids of output scripts. "Download HTML" swaps it between the markers.
  var DATA = JSON.parse(/*data-__UID__*/__DATA__/*end-data-__UID__*/);
  // The title above the graph (also the page's <title>). Set as text, after
  // PRISTINE, so a downloaded page fills it in the same way.
  var TITLE = DATA.title === null || DATA.title === undefined ? "" : String(DATA.title);
  if (TITLE) { el("title").textContent = TITLE; el("title").hidden = false; }
  function failed() { el("err").style.display = "block"; }
  // In a page the library loaded before this script; inline in a notebook
  // the loader shares one promise for it across viewers.
  if (typeof window.cytoscape === "function") { start(window.cytoscape); }
  else if (window.__causaltsCytoscape) { window.__causaltsCytoscape.then(start, failed); }
  else { failed(); }

  function start(cytoscape) {
  var SUMMARY = DATA.mode === "summary";
  // Listeners outside the viewer remove themselves (and the graph) once the
  // viewer leaves the page, e.g. when its notebook cell is re-run.
  var offs = [], cy = null, hostObs = null;
  function listen(target, type, fn, opts) {
    var g = function (evt) {
      if (!root.isConnected) { teardown(); return; }
      fn(evt);
    };
    if (target.addEventListener) {
      target.addEventListener(type, g, opts);
      offs.push(function () { target.removeEventListener(type, g, opts); });
    } else if (target.addListener) {  // MediaQueryList in older Safari
      target.addListener(g);
      offs.push(function () { target.removeListener(g); });
    }
  }
  function teardown() {
    offs.forEach(function (off) { off(); });
    offs = [];
    if (hostObs) { hostObs.disconnect(); }
    if (cy) { cy.destroy(); cy = null; }
  }

  // Statistic names are user data: look them up in null-prototype maps and
  // with own-property checks, so a name such as "constructor" or "toString"
  // never resolves to an inherited property.
  function own(obj, key) { return Object.prototype.hasOwnProperty.call(obj, key); }
  var lower = Object.create(null);
  DATA.lowerIsStronger.forEach(function (s) { lower[s] = true; });
  function stronger(s, a, b) { return lower[s] ? a < b : Math.abs(a) > Math.abs(b); }

  // Current settings; "Export settings" writes them, settings= reads them.
  var S = JSON.parse(JSON.stringify(DATA.settings));

  // --- themes ---------------------------------------------------------------
  var THEMES = {
    light: { bg: "#ffffff", fg: "#222222", muted: "#444444", line: "#dddddd",
      panel: "#f7f7f7", inputBg: "#ffffff", tipBg: "rgba(255,255,255,0.97)",
      tipLine: "#999999", accent: "#2a78d6", node: "#cfe3f5", nodeLine: "#2a78d6",
      cnode: "#F5D76E", cnodeLine: "#a07c00", match: "#d62a78",
      directed: "#333333", unresolved: "#E69F00", conflict: "#D55E00",
      bidirected: "#0072B2", other: "#777777", icon: "#8a8a8a",
      iconHover: "#2b2b2b", barBg: "rgba(255,255,255,0.8)",
      neg: "#2166ac", mid: "#c8c8c8", pos: "#b2182b" },
    dark: { bg: "#1e1e1e", fg: "#e8e8e8", muted: "#bbbbbb", line: "#4a4a4a",
      panel: "#2a2a2a", inputBg: "#2d2d2d", tipBg: "rgba(40,40,40,0.97)",
      tipLine: "#777777", accent: "#6fa8f0", node: "#1f3d5c", nodeLine: "#7ab3ef",
      cnode: "#6b5600", cnodeLine: "#f5d76e", match: "#ff6fb0",
      directed: "#dddddd", unresolved: "#F0B030", conflict: "#FF6A3D",
      bidirected: "#56B4E9", other: "#9e9e9e", icon: "#b4b4b4",
      iconHover: "#ffffff", barBg: "rgba(30,30,30,0.75)",
      neg: "#5aa0e0", mid: "#666666", pos: "#f06a5f" }
  };
  // The notebook's theme where it can be read: JupyterLab and VS Code mark
  // their <body>; elsewhere (a saved page, classic Notebook) null.
  function readHost() {
    var b = document.body, c = b.classList, jp = b.getAttribute("data-jp-theme-light");
    if (jp === "false" || c.contains("vscode-dark") ||
        c.contains("vscode-high-contrast")) { return "dark"; }
    if (jp === "true" || c.contains("vscode-light")) { return "light"; }
    return null;
  }
  var hostTheme = readHost();
  var dark = window.matchMedia ? window.matchMedia("(prefers-color-scheme: dark)") : null;
  function themeName() {
    if (S.theme !== "auto") { return S.theme; }
    if (hostTheme) { return hostTheme; }
    return dark && dark.matches ? "dark" : "light";
  }
  function T() { return THEMES[themeName()]; }
  function setCssVars() {
    var t = T(), css = root.style;
    Object.keys(t).forEach(function (k) {
      css.setProperty("--" + k.replace(/[A-Z]/g, function (c) {
        return "-" + c.toLowerCase(); }), t[k]);
    });
    css.colorScheme = themeName();
  }

  // --- style ----------------------------------------------------------------
  var FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif';
  var measure = document.createElement("canvas").getContext("2d");
  function textWidth(text, size) {
    measure.font = size + "px " + FONT;
    return measure.measureText(text).width;
  }
  function buildStyle() {
    var t = T(), k = SUMMARY ? 1 : DATA.scale;
    var ns = S.node_size * k, ls = S.label_size * k;
    var ew = S.edge_width * k * (SUMMARY ? 1 : 0.75);
    var st = [
      { selector: "node", style: {
          "label": S.label_position === "hidden" ? "" : "data(label)",
          "font-family": FONT, "background-color": t.node, "border-color": t.nodeLine,
          "border-width": 1.5 * k, "width": ns, "height": ns, "font-size": ls,
          "color": t.fg, "text-valign": "bottom", "text-margin-y": 3 * k,
          "text-background-color": t.bg, "text-background-opacity": 0.8,
          "text-background-padding": 1 } },
      { selector: "node.cnode", style: { "shape": "diamond",
          "background-color": t.cnode, "border-color": t.cnodeLine,
          "width": ns * 30 / 26, "height": ns * 30 / 26 } }
    ];
    if (S.label_position === "below") {
      // A label moved off an edge that arrives from below (labelSide, updateLoops).
      st.push({ selector: "node.lbl-top", style: { "text-valign": "top",
        "text-margin-y": -3 * k } });
      st.push({ selector: "node.lbl-right", style: { "text-valign": "center",
        "text-halign": "right", "text-margin-y": 0, "text-margin-x": 4 * k } });
      st.push({ selector: "node.lbl-left", style: { "text-valign": "center",
        "text-halign": "left", "text-margin-y": 0, "text-margin-x": -4 * k } });
    }
    if (S.label_position === "inside") {
      // The node grows to fit its label.
      var fit = function (n) { return Math.max(ns, textWidth(n.data("label"), ls) + 0.9 * ls); };
      var h = Math.max(ns, 1.7 * ls);
      st.push({ selector: "node", style: { "text-valign": "center",
        "text-margin-y": 0, "text-background-opacity": 0, "width": fit, "height": h } });
      st.push({ selector: "node.cnode", style: {
        "width": function (n) { return 1.8 * fit(n); }, "height": 1.5 * h } });
    }
    st.push({ selector: "edge", style: {
        "curve-style": "bezier", "width": ew, "arrow-scale": 1.1,
        "label": "data(label)", "font-size": 11 * k, "font-weight": 600,
        "font-family": FONT, "color": t.fg,
        "text-background-color": t.bg, "text-background-opacity": 0.9,
        "text-background-padding": 1, "loop-direction": "data(loopDir)",
        "loop-sweep": "-40deg", "control-point-step-size": 30 } });
    st.push({ selector: "edge[cpd != 0]", style: { "curve-style": "unbundled-bezier",
        "control-point-distances": "data(cpd)", "control-point-weights": 0.5 } });
    // Lag-0 arcs of the time-series view: out to the side, along the column
    // and back, so they pass clear of the nodes and labels in between.
    // Drawn wider than the lagged edges, so the long, thin arcs stay visible.
    st.push({ selector: "edge[?arc]", style: { "curve-style": "unbundled-bezier",
        "control-point-distances": "data(cpd2)", "control-point-weights": "0.2 0.8",
        "width": ew * 1.6 } });
    var marks = { directed: t.directed, unresolved: t.unresolved, conflict: t.conflict,
                  bidirected: t.bidirected, other: t.other };
    Object.keys(marks).forEach(function (c) {
      st.push({ selector: "edge.m-" + c, style: { "line-color": marks[c],
        "source-arrow-color": marks[c], "target-arrow-color": marks[c] } });
    });
    var single = S.edge_color === "single" ? S.edge_color_value
               : (colorStat() ? "data(sc)" : null);
    if (single) {
      st.push({ selector: "edge", style: { "line-color": single,
        "source-arrow-color": single, "target-arrow-color": single } });
    }
    st.push({ selector: "edge.m-conflict", style: { "line-style": "dotted" } });
    st.push({ selector: "edge.m-bidirected", style: { "line-style": "dashed" } });
    ["triangle", "circle", "tee", "none"].forEach(function (s) {
      st.push({ selector: "edge.src-" + s, style: { "source-arrow-shape": s } });
      st.push({ selector: "edge.tgt-" + s, style: { "target-arrow-shape": s } });
    });
    st.push({ selector: "edge.srcfill-hollow", style: { "source-arrow-fill": "hollow" } });
    st.push({ selector: "edge.tgtfill-hollow", style: { "target-arrow-fill": "hollow" } });
    st.push({ selector: ".faded", style: { "opacity": 0.12 } });
    st.push({ selector: "node.match", style: { "border-width": 4 * k,
      "border-color": t.match } });
    st.push({ selector: "node:selected", style: { "border-width": 4 * k } });
    return st;
  }

  // --- colour by statistic -----------------------------------------------------
  function colorStat() {
    var s = S.edge_color_stat;
    return S.edge_color === "stat" && s !== null && DATA.stats.indexOf(s) >= 0 ? s : null;
  }
  function hexRgb(h) {
    return [1, 3, 5].map(function (i) { return parseInt(h.substr(i, 2), 16); });
  }
  function mix(a, b, f) {
    var x = hexRgb(a), y = hexRgb(b);
    return "#" + x.map(function (v, i) {
      var c = Math.round(v + f * (y[i] - v)).toString(16);
      return c.length < 2 ? "0" + c : c;
    }).join("");
  }
  // {kind, max}: "div" (signed values, diverging around 0), "seq" (|value|),
  // "log" (-log10 of p-value-like values in [0, 1]) or "low" (other
  // smaller-is-stronger values, linear from the largest to the smallest).
  function scaleInfo(s) {
    var lo = Infinity, hi = -Infinity, minPos = Infinity;
    DATA.edges.forEach(function (d) { d.lags.forEach(function (r) {
      if (!own(r.stats, s)) { return; }
      var v = r.stats[s];
      if (v < lo) { lo = v; }
      if (v > hi) { hi = v; }
      if (v > 0 && v < minPos) { minPos = v; }
    }); });
    if (lo > hi) { return null; }
    if (lower[s] && lo >= 0 && hi <= 1) {
      // Up to the smallest positive p-value, as the slider: an exact 0
      // (common for strong links) would stretch the scale to 1e-300 and wash
      // out every other edge. Zeros get the full colour (clamped in statColor).
      var top = minPos < Infinity ? -Math.log10(minPos) : 1;
      return { kind: "log", max: Math.max(top, 1e-12) };
    }
    if (lower[s]) { return { kind: "low", lo: lo, hi: hi }; }
    if (lo < 0) { return { kind: "div", max: Math.max(-lo, hi, 1e-12) }; }
    return { kind: "seq", max: Math.max(hi, 1e-12) };
  }
  function statColor(info, s, v) {
    var t = T();
    if (info.kind === "log") {
      return mix(t.mid, t.pos, Math.min(1, -Math.log10(Math.max(v, 1e-300)) / info.max));
    }
    if (info.kind === "low") {
      return mix(t.mid, t.pos, info.hi > info.lo ? (info.hi - v) / (info.hi - info.lo) : 1);
    }
    if (info.kind === "seq") { return mix(t.mid, t.pos, Math.min(1, Math.abs(v) / info.max)); }
    return v < 0 ? mix(t.mid, t.neg, Math.min(1, -v / info.max))
                 : mix(t.mid, t.pos, Math.min(1, v / info.max));
  }
  function showScale(s, info) {
    var box = el("scale");
    if (!s || !info) { box.style.display = "none"; return; }
    var t = T();
    box.style.display = "";
    el("scale-name").textContent = "colour: " + s;
    var f = function (v) { return Number(v.toPrecision(2)).toString(); };
    if (info.kind === "div") {
      el("scale-lo").textContent = f(-info.max); el("scale-hi").textContent = f(info.max);
      el("scale-bar").style.background =
        "linear-gradient(to right," + t.neg + "," + t.mid + "," + t.pos + ")";
    } else if (info.kind === "low") {
      // Weak (mid colour) on the left, as for the other kinds.
      el("scale-lo").textContent = f(info.hi); el("scale-hi").textContent = f(info.lo);
      el("scale-bar").style.background =
        "linear-gradient(to right," + t.mid + "," + t.pos + ")";
    } else {
      el("scale-lo").textContent = info.kind === "log" ? "1" : "0";
      el("scale-hi").textContent = info.kind === "log"
        ? Math.pow(10, -info.max).toExponential(0) : f(info.max);
      el("scale-bar").style.background =
        "linear-gradient(to right," + t.mid + "," + t.pos + ")";
    }
  }

  // --- elements and the graph ---------------------------------------------------
  var elements = [];
  DATA.nodes.forEach(function (n) {
    var e = { group: "nodes", data: n, classes: n.isC ? "cnode" : "" };
    if (n.pos) { e.position = { x: n.pos.x, y: n.pos.y }; }
    elements.push(e);
  });
  DATA.edges.forEach(function (d) {
    d.loopDir = "-45deg"; d.sc = "#888888";  // set by updateLoops / apply
    if (d.arc) { d.cpd2 = d.cpd + " " + d.cpd; }
    elements.push({ group: "edges", data: d,
      classes: ["m-" + d.cls, "src-" + d.srcArrow, "tgt-" + d.tgtArrow,
                "srcfill-" + d.srcFill, "tgtfill-" + d.tgtFill].join(" ") });
  });
  setCssVars();
  cy = cytoscape({ container: el("cy"), elements: elements, style: buildStyle(),
                       userZoomingEnabled: false,
                       layout: { name: DATA.layout === "preset" ? "preset" : "circle",
                                 padding: 40 } });
  function restyle() { setCssVars(); cy.style(buildStyle()); apply(); }

  // --- layouts --------------------------------------------------------------------
  function runLayout(kind) {
    var pin = cy.nodes("[?pinned]");
    var shown = cy.elements(":visible");
    var opts;
    if (kind === "auto" && cy.nodes().filter(function (n) {
          return !n.data("autoPos"); }).length === 0) {
      cy.nodes().not(pin).forEach(function (n) { n.position(n.data("autoPos")); });
      cy.fit(undefined, 40);
      return;
    }
    if (kind === "auto") {
      opts = { name: "circle", padding: 40 };
    } else if (kind === "refine") {
      opts = { name: "cose", randomize: false, animate: false, padding: 40,
               nodeRepulsion: function () { return 8000; },
               idealEdgeLength: function () { return 90; } };
    } else if (kind === "initial") {
      opts = DATA.layout === "auto"
        ? (cy.nodes().length <= 10 ? { name: "circle", padding: 40 }
           : { name: "cose", randomize: false, animate: false, padding: 40,
               nodeRepulsion: function () { return 8000; },
               idealEdgeLength: function () { return 90; } })
        : { name: DATA.layout, padding: 40, animate: false };
    } else {
      return;
    }
    // Pinned nodes keep their place: locked nodes are not moved by layouts.
    pin.lock();
    var run = shown.layout(opts);
    run.one("layoutstop", function () { pin.unlock(); scheduleLoops(); });
    run.run();
  }
  if (SUMMARY && DATA.layout !== "preset") { runLayout("initial"); }
  if (SUMMARY && S.layout !== "keep") { runLayout(S.layout); }

  // --- filters ----------------------------------------------------------------------
  var lagOn = {};
  DATA.lags.forEach(function (lag) {
    lagOn[lag] = true;
    var lab = document.createElement("label");
    var box = document.createElement("input");
    box.type = "checkbox"; box.checked = true;
    box.addEventListener("change", function () { lagOn[lag] = box.checked; apply(); });
    lab.appendChild(box);
    lab.appendChild(document.createTextNode(" " + lag));
    el("lags").appendChild(lab);
  });

  var statSel = el("stat"), thr = el("thr"), thrVal = el("thr-val");
  var ranges = Object.create(null);
  DATA.stats.forEach(function (s) {
    // A loop, not Math.min.apply: large graphs exceed the argument limit.
    // minPos: the smallest positive value, the far end of a log-scale slider.
    var lo = Infinity, hi = -Infinity, minPos = Infinity;
    DATA.edges.forEach(function (d) { d.lags.forEach(function (r) {
      if (!own(r.stats, s)) { return; }
      var v = lower[s] ? r.stats[s] : Math.abs(r.stats[s]);
      if (v < lo) { lo = v; }
      if (v > hi) { hi = v; }
      if (v > 0 && v < minPos) { minPos = v; }
    }); });
    if (lo > hi) { return; }
    ranges[s] = [lo, hi, minPos];
    var o = document.createElement("option");
    o.value = s; o.textContent = (lower[s] ? "max " : "min |") + s + (lower[s] ? "" : "|");
    statSel.appendChild(o);
  });
  if (statSel.options.length) { el("thr-box").style.display = ""; thr.style.display = ""; }
  function threshold() {
    var s = statSel.value, r = ranges[s];
    if (!r) { return null; }
    var f = Number(thr.value) / 1000;
    var from = lower[s] ? r[1] : r[0], to = lower[s] ? r[0] : r[1];
    // Exact at the ends: rounding must not hide the strongest edge.
    if (f <= 0) { return from; }
    if (f >= 1) { return to; }
    // Only for non-negative values: a negative one (the strongest) has no log.
    if (lower[s] && r[0] >= 0 && from > 0 && r[2] < from) {
      // p-values span orders of magnitude: move in log space from the
      // largest value down to the smallest positive one, so cut-offs such as
      // 1e-4 or 1e-6 are reachable (the last step still gives the exact
      // minimum, which may be 0).
      var a = Math.log(from), b = Math.log(r[2]);
      return Math.exp(a + f * (b - a));
    }
    return from + f * (to - from);
  }
  function passes(rec) {
    if (!lagOn[rec.lag]) { return false; }
    var s = statSel.value, t = threshold();
    if (t === null || !own(rec.stats, s)) { return true; }
    var v = rec.stats[s];
    return lower[s] ? v <= t : Math.abs(v) >= t;
  }
  var cOn = true;
  if (DATA.hasC) {
    el("c-box").style.display = ""; el("legend-c").style.display = "";
  }
  function apply() {
    var t = threshold(), cs = colorStat(), info = cs ? scaleInfo(cs) : null;
    thrVal.textContent = t === null ? "" : Number(t.toPrecision(3)).toString();
    cy.batch(function () {
      cy.nodes().forEach(function (n) {
        n.style("display", (!cOn && n.data("isC")) ? "none" : "element");
      });
      cy.edges().forEach(function (e) {
        var shown = e.data("lags").filter(passes);
        if (SUMMARY) {
          e.data("label", shown.map(function (r) { return r.lag; }).join(","));
        }
        if (e.isLoop() && !S.self_loops) { shown = []; }
        e.style("display", shown.length ? "element" : "none");
        if (info) {
          // The strongest value among the lags shown.
          var best = null;
          shown.forEach(function (r) {
            if (own(r.stats, cs) && (best === null || stronger(cs, r.stats[cs], best))) {
              best = r.stats[cs];
            }
          });
          e.data("sc", best === null ? T().other : statColor(info, cs, best));
        }
      });
    });
    showScale(cs, info);
    scheduleLoops();
  }
  statSel.addEventListener("change", function () { thr.value = 0; apply(); });
  thr.addEventListener("input", apply);
  el("c").addEventListener("change", function () { cOn = el("c").checked; apply(); });

  // --- self-loops: into the widest free angle around their node ----------------------
  // Port of causalts.plotting._self_loops._self_loop_angle: the centre and
  // width (radians) of the widest gap between the given edge directions;
  // straight up when there are none.
  function widestGap(angles) {
    if (!angles.length) { return [-Math.PI / 2, 2 * Math.PI]; }
    angles = angles.slice().sort(function (a, b) { return a - b; });
    var best = -1, at = 0;
    for (var i = 0; i < angles.length; i++) {
      var next = i + 1 < angles.length ? angles[i + 1] : angles[0] + 2 * Math.PI;
      if (next - angles[i] > best) { best = next - angles[i]; at = i; }
    }
    return [angles[at] + best / 2, best];
  }
  // --- node labels: below the node unless an edge arrives from below -----------
  // An arrowhead entering from below would sit under the label (drawn over
  // it), so the label takes the first side, in this order, that no edge comes
  // within 50 degrees of, else the side farthest from every edge. Angles are
  // on screen (y down): below is pi/2.
  var LABEL_SIDES = [["bottom", Math.PI / 2], ["top", -Math.PI / 2],
                     ["right", 0], ["left", Math.PI]];
  function labelSide(angles) {
    var tau = 2 * Math.PI, clear = 50 * Math.PI / 180, best = null, bestGap = -1;
    for (var i = 0; i < LABEL_SIDES.length; i++) {
      var a = LABEL_SIDES[i][1], gap = Math.PI;
      for (var j = 0; j < angles.length; j++) {
        var d = Math.abs((((angles[j] - a + Math.PI) % tau) + tau) % tau - Math.PI);
        if (d < gap) { gap = d; }
      }
      if (gap >= clear) { return LABEL_SIDES[i]; }
      if (gap > bestGap) { bestGap = gap; best = LABEL_SIDES[i]; }
    }
    return best;
  }
  // Labels (both views), then self-loops (summary view: into the widest gap
  // left by the edges and the label), for every node; rerun when nodes move
  // or edges are filtered.
  function updateLoops() {
    cy.batch(function () {
      cy.nodes().forEach(function (n) {
        var loops = n.connectedEdges().filter(function (e) {
          return e.isLoop() && e.visible(); });
        // Nothing to place: the lbl-* rules exist only for "below", and
        // switching back to it reruns this for every node.
        var below = S.label_position === "below";
        if (!below && (!SUMMARY || !loops.length)) { return; }
        var c = n.position(), angles = [];
        n.connectedEdges().forEach(function (e) {
          if (e.isLoop() || !e.visible()) { return; }
          // Where the edge meets this node: the direction it leaves in,
          // curved or not.
          var p = e.source().same(n) ? e.sourceEndpoint() : e.targetEndpoint();
          if (!p || !isFinite(p.x) || !isFinite(p.y)) { return; }
          if (Math.abs(p.x - c.x) + Math.abs(p.y - c.y) < 1e-6) { return; }
          angles.push(Math.atan2(p.y - c.y, p.x - c.x));
        });
        var want = "";
        if (below) {
          var side = labelSide(angles);
          if (side[0] !== "bottom") { want = "lbl-" + side[0]; }
          angles.push(side[1]);  // a self-loop keeps clear of the label
        }
        // Toggling to the current state is a no-op, so a node is restyled
        // only when its label changes side, not on every drag frame.
        n.toggleClass("lbl-top", want === "lbl-top");
        n.toggleClass("lbl-right", want === "lbl-right");
        n.toggleClass("lbl-left", want === "lbl-left");
        if (!SUMMARY || !loops.length) { return; }  // self-loops: summary view only
        var g = widestGap(angles), m = loops.length;
        var step = Math.min(80 * Math.PI / 180, g[1] / m);
        loops.forEach(function (e, j) {
          var phi = g[0] + (j - (m - 1) / 2) * step;
          // Cytoscape measures loop-direction clockwise from straight up.
          e.data("loopDir", (Math.round((phi + Math.PI / 2) * 1800 / Math.PI) / 10) + "deg");
        });
      });
    });
  }
  var loopFrame = null;
  function scheduleLoops() {
    if (loopFrame !== null) { return; }
    var raf = window.requestAnimationFrame || function (f) { return setTimeout(f, 16); };
    loopFrame = raf(function () { loopFrame = null; updateLoops(); });
  }
  cy.on("position", "node", scheduleLoops);

  // --- transient hint ---------------------------------------------------------
  var hintTimer = null;
  function hint(text) {
    var h = el("hint");
    h.textContent = text; h.classList.add("on");
    clearTimeout(hintTimer);
    hintTimer = setTimeout(function () { h.classList.remove("on"); }, 1600);
  }

  // --- wheel zoom: off until the graph or the magnifier is clicked -------------
  // While it is off, Cytoscape leaves wheel events alone (no preventDefault),
  // so the wheel scrolls the notebook or page.
  var wrap = el("wrap"), zoomOn = false, mode = "move";
  function setZoom(on) {
    // Box-select mode turns panning off, and Cytoscape's wheel zoom needs
    // panning: wheel zoom stays off there (the magnifier is disabled).
    if (on && mode === "box") { return; }
    if (on === zoomOn || !cy) { return; }
    zoomOn = on;
    cy.userZoomingEnabled(on);
    wrap.classList.toggle("zoom-on", on);
    var b = el("zoom");
    b.setAttribute("aria-pressed", on ? "true" : "false");
    b.title = on ? "Wheel zoom (on): the wheel zooms the graph; click, Esc or click " +
                   "outside to turn it off"
                 : "Wheel zoom (off): click to zoom with the mouse wheel, or click the " +
                   "graph; Esc turns it off";
    hint(on ? "Wheel zoom on. Esc or click outside to stop"
            : "Wheel zoom off");
    // Focus the graph while zoom is on: Esc then reaches it, and a click
    // anywhere else (also outside a notebook's output frame) blurs it.
    if (on && document.activeElement !== wrap) { wrap.focus({ preventScroll: true }); }
  }
  el("zoom").addEventListener("click", function () { setZoom(!zoomOn); });
  // A click on the magnifier must not move the focus off the graph: the
  // graph's blur would turn zoom off just before the click turns it on again.
  el("zoom").addEventListener("mousedown", function (evt) { evt.preventDefault(); });
  wrap.addEventListener("wheel", function () {
    if (!zoomOn) { hint("Click the graph or the magnifier to zoom with the wheel"); }
  }, { passive: true });

  // --- panels: one open at a time, under the bar ---------------------------------
  var PANELS = { dl: "dl-pop", filter: "filter-pop", set: "set-pop" };
  function openPanel(key) {
    Object.keys(PANELS).forEach(function (k) {
      el(PANELS[k]).hidden = k !== key;
      el(k).setAttribute("aria-expanded", k === key ? "true" : "false");
    });
    el("bar").classList.toggle("show", key !== null);
  }
  function openKey() {
    var keys = Object.keys(PANELS).filter(function (k) { return !el(PANELS[k]).hidden; });
    return keys.length ? keys[0] : null;
  }
  Object.keys(PANELS).forEach(function (k) {
    el(k).addEventListener("click", function () { openPanel(openKey() === k ? null : k); });
  });

  listen(document, "keydown", function (evt) {
    if (evt.key === "Escape") {
      setZoom(false); openPanel(null); unpin();
      if (cy) { cy.nodes(":selected").unselect(); }
    }
  });
  listen(document, "mousedown", function (evt) {
    if (!root.contains(evt.target)) { setZoom(false); openPanel(null); return; }
    var k = openKey();
    if (k && !el(PANELS[k]).contains(evt.target) && !el(k).contains(evt.target)) {
      openPanel(null);
    }
  });
  listen(window, "blur", function () { setZoom(false); });
  wrap.addEventListener("blur", function () { setZoom(false); });

  // --- drag modes ------------------------------------------------------------------------
  var ZOOM_TITLE = el("zoom").title;
  function setMode(m) {
    if (m === "box") { setZoom(false); }
    mode = m;
    var zb = el("zoom");
    zb.disabled = m === "box";
    zb.title = m === "box" ? "Wheel zoom is off in box-select mode (use + and -)"
                           : zoomOn ? zb.title : ZOOM_TITLE;
    // pan: a drag that starts on a node moves the view, not the node
    cy.autoungrabify(m === "pan");
    if (m === "pan") { cy.nodes().panify(); } else { cy.nodes().unpanify(); }
    cy.boxSelectionEnabled(m === "box");  // box: dragging the background selects
    cy.userPanningEnabled(m !== "box");
    ["pan", "move", "box"].forEach(function (k) {
      el("mode-" + k).setAttribute("aria-pressed", k === m ? "true" : "false");
    });
    if (m !== "box") { cy.nodes(":selected").unselect(); }
  }
  ["pan", "move", "box"].forEach(function (k) {
    el("mode-" + k).addEventListener("click", function () { setMode(k); });
  });

  // --- highlight: search, neighbourhood and box selection ---------------------------------
  function clearFade() { cy.elements().removeClass("faded match"); }
  function focus(coll) {
    clearFade();
    cy.elements().not(coll).addClass("faded");
  }
  el("search").addEventListener("input", function () {
    var q = this.value.trim().toLowerCase();
    if (!q) { clearFade(); return; }
    var hit = cy.nodes().filter(function (n) {
      return n.data("name").toLowerCase().indexOf(q) >= 0;
    });
    focus(hit.union(hit.edgesWith(hit)));
    hit.addClass("match");
  });
  // Box selection: the selected nodes and the edges among them stand out.
  var selFrame = null;
  cy.on("select unselect", "node", function () {
    if (mode !== "box" || selFrame !== null) { return; }
    selFrame = setTimeout(function () {
      selFrame = null;
      var sel = cy.nodes(":selected");
      if (sel.length) { focus(sel.union(sel.edgesWith(sel))); } else { clearFade(); }
    }, 0);
  });
  cy.on("tap", "node", function (evt) {
    if (mode !== "box") { focus(evt.target.closedNeighborhood()); }
    if (!zoomOn) { setZoom(true); }
  });
  cy.on("tap", function (evt) {
    if (evt.target === cy) { clearFade(); unpin(); setZoom(!zoomOn); }
  });

  // --- view: zoom buttons, fit, home ----------------------------------------------------
  var MAX_FIT_ZOOM = 1.6;  // a few nodes are not blown up to fill the canvas
  function fitView() {
    cy.fit(cy.elements(":visible"), 40);
    if (cy.zoom() > MAX_FIT_ZOOM) { cy.zoom(MAX_FIT_ZOOM); cy.center(cy.elements(":visible")); }
  }
  function zoomBy(f) {
    var c = el("cy");
    cy.zoom({ level: cy.zoom() * f,
              renderedPosition: { x: c.clientWidth / 2, y: c.clientHeight / 2 } });
  }
  el("zin").addEventListener("click", function () { zoomBy(1.25); });
  el("zout").addEventListener("click", function () { zoomBy(1 / 1.25); });
  el("fit").addEventListener("click", fitView);
  var home = null;
  function saveHome() {
    var pos = {};
    cy.nodes().forEach(function (n) { pos[n.id()] = { x: n.position("x"), y: n.position("y") }; });
    home = { pos: pos, zoom: cy.zoom(), pan: { x: cy.pan().x, y: cy.pan().y } };
  }
  el("home").addEventListener("click", function () {
    clearFade(); unpin(); el("search").value = "";
    if (!home) { fitView(); return; }
    cy.batch(function () {
      cy.nodes().forEach(function (n) { if (home.pos[n.id()]) { n.position(home.pos[n.id()]); } });
    });
    cy.viewport({ zoom: home.zoom, pan: home.pan });
  });

  // --- width: "auto" follows the graph's shape -------------------------------------------
  // The width that shows the graph at the zoom that fits the canvas height,
  // plus padding; at least the tool bar's width, at most the container's.
  function autoWidth(bw, bh, H, avail) {
    var zoom = bh > 0 ? Math.min((H - 80) / bh, MAX_FIT_ZOOM) : 1;
    var w = Math.ceil(Math.max(bw, 1) * Math.max(zoom, 0.05) + 110);
    w = Math.max(w, 420);
    return avail > 0 ? Math.min(w, avail) : w;
  }
  function sizeCanvas() {
    var w = root.getAttribute("data-width");
    if (w !== "auto") { root.style.width = w; cy.resize(); return; }
    var bb = cy.elements(":visible").boundingBox({ includeLabels: true });
    var parent = root.parentNode;
    var avail = parent && parent.clientWidth ? parent.clientWidth : 0;
    root.style.width = autoWidth(bb.w, bb.h, el("cy").clientHeight, avail) + "px";
    cy.resize();
  }
  var resizeTimer = null;
  listen(window, "resize", function () {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(function () { if (cy) { sizeCanvas(); } }, 150);
  });

  // --- downloads ----------------------------------------------------------------------------
  function download(name, text, mime) {
    var a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([text], { type: mime }));
    a.download = name; document.body.appendChild(a); a.click(); a.remove();
    setTimeout(function () { URL.revokeObjectURL(a.href); }, 10000);
  }
  function savePng(url) {
    var a = document.createElement("a");
    a.href = url;
    a.download = "causal_graph.png"; document.body.appendChild(a); a.click(); a.remove();
  }
  // Greedy word wrap to maxW; a word wider than maxW is cut where it fits.
  function wrapTitle(ctx, text, maxW) {
    var lines = [], line = "";
    function fits(s) { return ctx.measureText(s).width <= maxW; }
    text.split(/\s+/).forEach(function (word) {
      while (word.length > 1 && !fits(word)) {
        var lo = 1, hi = word.length - 1;
        while (lo < hi) {
          var mid = (lo + hi + 1) >> 1;
          if (fits(word.slice(0, mid))) { lo = mid; } else { hi = mid - 1; }
        }
        if (line) { lines.push(line); line = ""; }
        lines.push(word.slice(0, lo)); word = word.slice(lo);
      }
      var trial = line ? line + " " + word : word;
      if (line && !fits(trial)) { lines.push(line); line = word; } else { line = trial; }
    });
    if (line) { lines.push(line); }
    return lines;
  }
  // The PNG carries the title as a band above the graph, as plot() does,
  // wrapped to the graph's width (at least 320 px) so a long title cannot
  // widen the image past what browsers will export.
  el("png").addEventListener("click", function () {
    var url = cy.png({ full: true, scale: 2, bg: T().bg });
    if (!TITLE) { savePng(url); return; }
    var img = new Image();
    img.onload = function () {
      var k = 2, fs = 15 * k, pad = 8 * k, lh = Math.round(fs * 1.3);
      var c = document.createElement("canvas"), ctx = c.getContext("2d");
      var font = "600 " + fs + "px " + FONT;
      ctx.font = font;
      var w = Math.max(img.width, 320 * k);
      var lines = wrapTitle(ctx, TITLE, w - 2 * pad);
      var band = lines.length * lh + 2 * pad;
      c.width = w;
      c.height = img.height + band;
      ctx.fillStyle = T().bg; ctx.fillRect(0, 0, c.width, c.height);
      ctx.fillStyle = T().fg; ctx.font = font; ctx.textBaseline = "top";
      lines.forEach(function (ln, i) { ctx.fillText(ln, pad, pad + i * lh); });
      ctx.drawImage(img, Math.round((c.width - img.width) / 2), band);
      savePng(c.toDataURL("image/png"));
    };
    img.onerror = function () { savePng(url); };
    img.src = url;
  });
  // {name: [x, y]} with y up, shifted and scaled (one factor) into the unit
  // square: the layout= format of plot_interactive. A null-prototype map:
  // a variable named "__proto__" must become an own key, not hit the setter.
  function unitPositions(list) {
    var x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    var out = Object.create(null);
    list.forEach(function (p) {
      x0 = Math.min(x0, p[1]); x1 = Math.max(x1, p[1]);
      y0 = Math.min(y0, -p[2]); y1 = Math.max(y1, -p[2]);
    });
    var span = Math.max(x1 - x0, y1 - y0) || 1;
    var r = function (v) { return Math.round(v * 1e6) / 1e6; };
    list.forEach(function (p) { out[p[0]] = [r((p[1] - x0) / span), r((-p[2] - y0) / span)]; });
    return out;
  }
  if (!SUMMARY) { el("pos").style.display = "none"; }
  el("pos").addEventListener("click", function () {
    var list = cy.nodes().map(function (n) {
      return [n.data("name"), n.position("x"), n.position("y")]; });
    download("causal_graph_positions.json",
             JSON.stringify(unitPositions(list), null, 1), "application/json");
  });
  function currentSettings() { return JSON.parse(JSON.stringify(S)); }
  el("s-export").addEventListener("click", function () {
    download("causal_graph_settings.json",
             JSON.stringify(currentSettings(), null, 2), "application/json");
  });
  var D0 = "/*data-" + U + "*/", D1 = "/*end-data-" + U + "*/";
  function pageWith(libTag) {
    var d = JSON.parse(JSON.stringify(DATA));
    d.nodes.forEach(function (n) {
      var p = cy.getElementById(n.id).position();
      n.pos = { x: p.x, y: p.y };
    });
    d.edges.forEach(function (e) { delete e.loopDir; delete e.cpd2; delete e.sc; });
    d.layout = "preset";
    d.settings = currentSettings();
    d.settings.layout = "keep";
    var json = JSON.stringify(JSON.stringify(d)).replace(/</g, "\\u003c").replace(/>/g, "\\u003e")
                                .replace(/&/g, "\\u0026");
    var body = PRISTINE.slice(0, PRISTINE.indexOf(D0) + D0.length) + json +
      PRISTINE.slice(PRISTINE.lastIndexOf(D1));
    // The same page as InteractiveGraph.to_html(), wherever this viewer runs.
    return '<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n<title>' +
      esc(DATA.title || "Causal graph") + "</title>\n" + libTag +
      "\n<style>body { margin: 0; }</style>\n</head>\n<body>\n" + body +
      "\n</body>\n</html>\n";
  }
  function esc(t) {
    return String(t).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
                    .replace(/"/g, "&quot;");
  }
  // Inline in a notebook the loader records this viewer's library (a URL,
  // or the code as a function); in a page it is the script lib-<uid>.
  var LIB = (window.__causaltsLibs || {})[U];
  if (LIB) { delete window.__causaltsLibs[U]; }  // kept in this viewer's closure only
  var lib = document.getElementById("lib-" + U), msg = el("dl-msg");
  function libSrc() {
    if (LIB) { return LIB.src; }
    return lib ? lib.getAttribute("src") : null;
  }
  function libCode() {
    if (LIB) {
      var t = LIB.code ? String(LIB.code) : "";
      return t ? t.slice(t.indexOf("{\n") + 2, t.lastIndexOf("\n}")) : "";
    }
    return lib && !libSrc() ? lib.textContent : "";
  }
  el("dl-online").addEventListener("click", function () {
    var src = libSrc() || DATA.cdn.src;
    var sri = src === DATA.cdn.src
      ? ' integrity="' + DATA.cdn.integrity + '" crossorigin="anonymous"' : "";
    download("causal_graph.html", pageWith('<script id="lib-' + U + '" src="' + esc(src) +
                                           '"' + sri + '><\/script>'), "text/html");
  });
  el("dl-offline").addEventListener("click", function () {
    var src = libSrc();
    if (!src && libCode().trim()) {
      download("causal_graph.html", pageWith('<script id="lib-' + U + '">\n' +
        libCode().trim() + '\n<\/script>'), "text/html");
      return;
    }
    src = src || DATA.cdn.src;
    msg.textContent = "Fetching Cytoscape.js...";
    var opts = src === DATA.cdn.src ? { integrity: DATA.cdn.integrity } : {};
    fetch(src, opts).then(function (r) {
      if (!r.ok) { throw new Error("HTTP " + r.status); }
      return r.text();
    }).then(function (code) {
      code = code.replace(/<\/(script)/gi, "<\\/$1");
      download("causal_graph.html", pageWith('<script id="lib-' + U + '">\n' + code +
                                            '\n<\/script>'), "text/html");
      msg.textContent = "Saved with Cytoscape.js embedded.";
    }).catch(function (err) {
      msg.textContent = "Could not fetch Cytoscape.js (" + err.message + "). Use " +
        "view.save(path, offline=True) in Python, or the online page.";
    });
  });

  // --- settings panel -----------------------------------------------------------------------
  var FIELDS = ["cause", "effect", "lag", "mark"].concat(DATA.stats);
  function tipOn(f) { return S.tooltip_fields === null || S.tooltip_fields.indexOf(f) >= 0; }
  el("s-theme").value = S.theme;
  el("s-theme").addEventListener("change", function () { S.theme = this.value; restyle(); });
  ["node_size", "label_size", "edge_width"].forEach(function (key) {
    var inp = el("s-" + key);
    inp.value = S[key];
    inp.addEventListener("input", function () { S[key] = Number(inp.value); restyle(); });
  });
  el("s-label_position").value = S.label_position;
  el("s-label_position").addEventListener("change", function () {
    S.label_position = this.value; restyle(); });
  var colorSel = el("s-edge_color"), colorInp = el("s-edge_color_value");
  [["mark", "by mark"], ["single", "one colour"]].concat(DATA.stats.map(function (s) {
    return ["stat:" + s, "by " + s]; })).forEach(function (o) {
    var opt = document.createElement("option");
    opt.value = o[0]; opt.textContent = o[1]; colorSel.appendChild(opt);
  });
  colorSel.value = colorStat() ? "stat:" + S.edge_color_stat
                 : (S.edge_color === "single" ? "single" : "mark");
  colorInp.value = S.edge_color_value;
  colorInp.style.display = S.edge_color === "single" ? "" : "none";
  colorSel.addEventListener("change", function () {
    var v = this.value;
    if (v.indexOf("stat:") === 0) { S.edge_color = "stat"; S.edge_color_stat = v.slice(5); }
    else { S.edge_color = v; }
    colorInp.style.display = v === "single" ? "" : "none";
    restyle();
  });
  colorInp.addEventListener("input", function () { S.edge_color_value = this.value; restyle(); });
  el("s-self_loops").checked = S.self_loops;
  el("s-self_loops").addEventListener("change", function () {
    S.self_loops = this.checked; apply(); });
  if (!SUMMARY) {
    el("s-loops-row").style.display = "none"; el("s-layout-row").style.display = "none";
  }
  el("s-layout").value = S.layout;
  el("s-layout").addEventListener("change", function () {
    S.layout = this.value; runLayout(S.layout); });
  el("s-run").addEventListener("click", function () { runLayout(S.layout); });
  FIELDS.forEach(function (f) {
    var lab = document.createElement("label"), box = document.createElement("input");
    box.type = "checkbox"; box.checked = tipOn(f);
    box.addEventListener("change", function () {
      var on = FIELDS.filter(function (g) { return g === f ? box.checked : tipOn(g); });
      S.tooltip_fields = on.length === FIELDS.length ? null : on;
    });
    lab.appendChild(box); lab.appendChild(document.createTextNode(" " + f));
    el("s-tip").appendChild(lab);
  });

  // --- theme from the notebook (theme="auto") ---------------------------------------------
  if (window.MutationObserver) {
    hostObs = new MutationObserver(function () {
      if (!root.isConnected) { teardown(); return; }
      var t = readHost();
      if (t !== hostTheme) { hostTheme = t; if (S.theme === "auto") { restyle(); } }
    });
    hostObs.observe(document.body,
      { attributes: true, attributeFilter: ["class", "data-jp-theme-light"] });
  }
  if (dark) {
    var onScheme = function () {
      if (cy && S.theme === "auto" && !hostTheme) { restyle(); } };
    listen(dark, "change", onScheme);
  }

  // --- tooltips (built with textContent: names are user data) ------------------------------
  var tip = el("tip");
  function fmt(s, v) {
    if (lower[s] && v !== 0 && v < 1e-4) { return v.toExponential(2); }
    return Number(v.toPrecision(3)).toString();
  }
  function row(tbody, cells) {
    var tr = document.createElement("tr");
    cells.forEach(function (c) {
      var td = document.createElement("td"); td.textContent = c; tr.appendChild(td);
    });
    tbody.appendChild(tr);
  }
  function lagged(name, lag) { return lag ? name + "(t-" + lag + ")" : name + "(t)"; }
  // Down-right of the pointer; flip left/up where it would leave the frame,
  // then clamp so the whole box stays inside (the tip is capped to the frame).
  function tipPos(x, y, w, h, W, H) {
    var g = 14, m = 4;
    var left = x + g + w <= W - m ? x + g : x - g - w;
    var top = y + g + h <= H - m ? y + g : y - g - h;
    left = Math.max(m, Math.min(left, W - m - w));
    top = Math.max(m, Math.min(top, H - m - h));
    return [left, top];
  }
  var pinned = false;
  function unpin() { pinned = false; tip.classList.remove("pinned"); tip.style.display = "none"; }
  function showTip(evt, build) {
    while (tip.firstChild) { tip.removeChild(tip.firstChild); }
    build(tip);
    var p = evt.renderedPosition, box = el("wrap");
    tip.style.left = "0px"; tip.style.top = "0px";
    tip.style.display = "block";  // measure only once it is laid out
    var at = tipPos(p.x, p.y, tip.offsetWidth, tip.offsetHeight,
                    box.clientWidth, box.clientHeight);
    tip.style.left = at[0] + "px"; tip.style.top = at[1] + "px";
  }
  // Hover shows the lags passing the filters, at most MAX_ROWS of them; a
  // click on the edge pins a scrollable tooltip with every lag.
  var MAX_ROWS = 12;
  function edgeTip(evt, all) {
    var d = evt.target.data();
    showTip(evt, function (box) {
      if (all) {
        var x = document.createElement("button");
        x.type = "button"; x.className = "close"; x.textContent = "\u00d7";
        x.setAttribute("aria-label", "Close"); x.addEventListener("click", unpin);
        box.appendChild(x);
      }
      var h = document.createElement("div"); h.className = "head";
      h.textContent = d.sourceName + " " + d.mark + " " + d.targetName;
      box.appendChild(h);
      var cols = FIELDS.filter(tipOn);
      if (!cols.length) { return; }
      var table = document.createElement("table"), tb = document.createElement("tbody");
      row(tb, cols);
      tb.firstChild.style.fontWeight = "600";
      // Time-series copies sit `shift` slices back: show their own endpoints.
      var sh = d.shift || 0;
      var lags = d.lags.filter(passes);
      if (!lags.length) { lags = d.lags; }
      if (all) { lags = d.lags; }
      var rest = all ? 0 : Math.max(0, lags.length - MAX_ROWS);
      lags.slice(0, all ? lags.length : MAX_ROWS).forEach(function (r) {
        row(tb, cols.map(function (f) {
          if (f === "cause") { return lagged(d.sourceName, r.lag + sh); }
          if (f === "effect") { return lagged(d.targetName, sh); }
          if (f === "lag") { return String(r.lag); }
          if (f === "mark") { return d.mark; }
          return own(r.stats, f) ? fmt(f, r.stats[f]) : "–";
        }));
      });
      table.appendChild(tb); box.appendChild(table);
      if (rest) {
        var more = document.createElement("div"); more.className = "more";
        more.textContent = "... " + rest + " more lag" + (rest > 1 ? "s" : "") +
          ": click the edge to list all";
        box.appendChild(more);
      }
    });
  }
  cy.on("mouseover", "edge", function (evt) { if (!pinned) { edgeTip(evt, false); } });
  cy.on("tap", "edge", function (evt) {
    pinned = false; edgeTip(evt, true); pinned = true; tip.classList.add("pinned");
  });
  cy.on("mouseover", "node", function (evt) {
    if (pinned) { return; }
    var n = evt.target;
    showTip(evt, function (box) {
      var h = document.createElement("div"); h.className = "head";
      h.textContent = n.data("label") + (n.data("isC") ? " (C node)" : "");
      box.appendChild(h);
      var info = document.createElement("div");
      // Count from the endpoint marks, not Cytoscape's source/target order:
      // o-o, x-x, <-> and PAG marks such as o-> assign no direction at n.
      var inCount = 0, outCount = 0, otherCount = 0;
      var head = function (c) { return c === "<" || c === ">"; };
      n.connectedEdges().forEach(function (e) {
        if (e.isLoop()) { return; }
        var m = e.data("mark"), atSrc = e.source().same(n);
        var here = atSrc ? m.charAt(0) : m.charAt(2);
        var there = atSrc ? m.charAt(2) : m.charAt(0);
        if (here === "-" && head(there)) { outCount += 1; }
        else if (head(here) && there === "-") { inCount += 1; }
        else { otherCount += 1; }
      });
      info.textContent = inCount + " in, " + outCount + " out" +
        (otherCount ? ", " + otherCount + " undirected/bidirected" : "");
      box.appendChild(info);
    });
  });
  cy.on("mouseout", "node, edge", function () { if (!pinned) { tip.style.display = "none"; } });
  cy.on("pan zoom drag", function () { if (!pinned) { tip.style.display = "none"; } });
  if (!SUMMARY) { el("mode-box").style.display = "none"; }
  apply();
  sizeCanvas();
  fitView();
  saveHome();
  }
})();
</script>
</div>
"""
