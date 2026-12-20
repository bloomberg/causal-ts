# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Convert causal-ts graphs to and from other tools' graph formats.

Every exporter takes either a result (any :class:`~causalts.result.CausalResult`,
read through :meth:`~causalts.result.CausalResult.to_marks`) or a bare
``(d, d, max_lag+1)`` array: a binary ``cg_tig`` or a tigramite string array of
edge marks. ``result.to(fmt, **kw)`` is the same as ``to_format(result, fmt, **kw)``.

=================  ====================================  ==============================
``fmt``            returns                               importer
=================  ====================================  ==============================
``"networkx"``     ``networkx.DiGraph`` (a DAG)          :func:`from_networkx`
``"tigramite"``    ``<U3`` mark array                    :func:`from_tigramite`
``"causallearn"``  causal-learn ``GeneralGraph``         :func:`from_causallearn`
``"dot"``          Graphviz DOT text                     none
``"graphml"``      GraphML text (Gephi, yEd, networkx)   none
``"edges"``        ``pandas.DataFrame``, one row a link  :func:`from_edges`
``"json"``         JSON text of the edge table           :func:`from_json`
=================  ====================================  ==============================

Every importer returns an :class:`ImportedGraph`: it unpacks as
``cg_tig, var_names = from_x(...)``, and its ``marks`` attribute holds the edge
marks it read, so an external graph can be scored with
:func:`~causalts.utils.helpers.evaluate_graph`.

Lagged to static mapping
------------------------
A causal-ts graph is a window: ``cg_tig[cause, effect, lag]`` means
``cause(t-lag) -> effect(t)``, and the marks array holds the same cells as
tigramite strings (``"-->"``, ``"o-o"``, ``"x-x"``, ``"<->"``, ``"o->"``, ...).
A static graph has one node per variable and time slice.

* **Nodes.** Every variable at every slice ``t, t-1, ..., t-max_lag``, whether
  or not it has an edge. ``"causallearn"``, ``"dot"`` and ``"graphml"`` name
  them ``X(t)``, ``X(t-1)``, ...; ``"networkx"`` keeps the names of
  :func:`~causalts.effects.graph_bridge.graph_to_networkx` (``X``, ``X_lag1``,
  ...), so the DiGraph can go straight to DoWhy.
* **Edges.** Transition form: each link is one edge into slice ``t``, from
  ``cause(t-lag)`` to ``effect(t)``. A lag-0 adjacency, which the marks array
  stores twice (``"-->"`` at ``[i, j, 0]``, ``"<--"`` at ``[j, i, 0]``), is one
  edge, written in its arrow's direction (from the first variable when it has
  none). ``networkx`` also offers ``mode="unrolled"``.
* **Lags** are real lags: a CDNOTS result with a gapped ``lag_list`` (``[1, 5]``
  keeps lag 5 in slot 2) is exported over lags ``0..5``, the ones in between
  empty. An unsorted ``lag_list`` keeps its slot order (``[3, 1]``: slot 1 is
  lag 3).
* **C nodes.** The nonstationarity node(s) of CDNOTS (``include_C=True``,
  trailing dimensions of ``cg_tig``) and Cedar's generated time-index nodes
  (:attr:`~causalts.result.CausalResult.internal_var_names`) are left out by
  default, with their edges, as in ``graph_to_networkx``. ``include_c=True``
  keeps them as ordinary nodes named as :meth:`~causalts.result.CausalResult.plot`
  names them (``C``, ``C_lin``, ...); for a bare array the extra dimensions need
  ``c_names``; a last variable named ``"C"`` stays a variable unless
  ``c_names`` declares it.
  For a result, ``c_names`` names the dimensions beyond ``var_names``, or
  declares trailing entries of ``var_names`` as C nodes (left out like Cedar's
  unless ``include_c=True``); names that are not trailing raise. Which
  dimensions are C is fixed by the result: a ``var_names`` relabelling names
  each of its variables (or those plus its C nodes) and cannot turn a variable
  into a C node or back. Names shared by two exported nodes raise.
* **Marks per format.**

  - ``"tigramite"``, ``"edges"``, ``"json"``: every mark, unchanged.
  - ``"dot"``, ``"graphml"``: every mark, as a ``mark`` attribute, plus one edge
    style per mark type (DOT: arrowheads ``normal`` / ``none`` / ``odot`` /
    ``tee`` for ``>`` / ``-`` / ``o`` / ``x`` and a line style; GraphML: an
    ``edge_type`` attribute, every edge written cause to effect).
  - ``"causallearn"``: endpoints. ``-`` is ``TAIL``, ``>``/``<`` is ``ARROW``,
    ``o`` is ``CIRCLE``. ``"o-o"`` means "unoriented": a CPDAG's undirected edge
    is ``TAIL``-``TAIL`` in causal-learn (CDNOTS, PCMCI+) and a PAG's is
    ``CIRCLE``-``CIRCLE`` (LPCMCI); ``unoriented="auto"`` picks circles when
    the graph holds PAG marks (``o->``, ``<-o``, ``<->``) and tails otherwise.
    Reading back, both are ``"o-o"``.
  - ``"networkx"``: a DAG holds only ``"-->"``. With any other mark present the
    export raises unless ``undirected="drop"`` or ``"bidirected"`` says how to
    render ``"o-o"`` (and ``conflict`` ``"x-x"``). Other marks then follow
    the graph's binary form, with a warning listing what each became: for a
    bare array :func:`~causalts.tigramite_discovery.tigramite_graph_to_binary`
    (``"o->"`` as ``"-->"``, ``"<->"`` left out), for a result its
    ``to_binary`` (a PAG's ``"o->"`` may be left out).

* **What a format cannot represent raises.** A conflict (``x`` endpoint) in
  causal-learn raises unless ``conflict="arrow"`` writes it as ``ARROW``, the
  way causal-learn's own conflict marking does; read it back with
  ``arrow_arrow="x-x"``, since ``ARROW``-``ARROW`` otherwise means ``"<->"``. A
  mark with an unknown endpoint raises in causal-learn, and so does a lagged
  mark with an arrowhead on the earlier node only (``"<--"``, ``"<-o"``),
  which causal-learn reads as pointing back in time. A lag-0 pair whose two
  cells disagree (``"-->"`` without the mirrored ``"<--"``) raises everywhere.
  A lag-0 self-loop is skipped with a warning.
* **Importers** build the marks, then ``cg_tig`` by
  :func:`~causalts.tigramite_discovery.tigramite_graph_to_binary` with
  ``undirected`` and ``conflict`` (both ``"drop"`` by default). Marks it does
  not know are rendered too, never dropped: at a lag every mark but ``"<->"``
  is the forward link; at lag 0 ``"---"`` follows ``undirected``, a mark with
  an ``x`` end follows ``conflict``, and ``"--o"`` is a link from its tail end.
  A mark that is not ``<end>-<end>`` (ends ``-``, ``<``/``>``, ``o``, ``x``)
  raises. An edge that is not one stationary link into the window raises:
  pointing back in time (in causal-learn, an arrowhead on the earlier node
  only), deeper than ``max_lag``, or a copy between past slices with no
  matching slice-``t`` link. Lags must be non-negative integers.
"""

from __future__ import annotations

import json
import math
import numbers
import re
import warnings
from typing import NamedTuple
from xml.sax.saxutils import escape, quoteattr

import numpy as np
import pandas as pd

from ._warnings import external_stacklevel

FORMATS = ("networkx", "tigramite", "causallearn", "dot", "graphml", "edges", "json")

_DIRECTED = ("", "-->", "<--")
_PAG_MARKS = ("o->", "<-o", "<->")
_LEFT = "-<ox"
_RIGHT = "->ox"
_SWAP = {"<": ">", ">": "<"}


# ----------------------------------------------------------------------
# Imported graphs
# ----------------------------------------------------------------------


class _ImportedPair(NamedTuple):
    cg_tig: np.ndarray
    var_names: list


class ImportedGraph(_ImportedPair):
    """What every ``from_*`` importer returns.

    Unpacks as ``cg_tig, var_names``. ``cg_tig`` is the binary
    ``(d, d, max_lag+1)`` graph that :func:`~causalts.utils.helpers.evaluate_graph`
    scores; :attr:`marks` holds the tigramite edge marks of the same shape, so
    unoriented and conflicting links survive the import.
    """

    marks: np.ndarray


def _duplicates(names) -> list:
    seen, dup = set(), []
    for n in names:
        if n in seen and n not in dup:
            dup.append(n)
        seen.add(n)
    return dup


def _check_import_names(names) -> None:
    dup = _duplicates(names)
    if dup:
        raise ValueError(
            f"var_names {dup[:5]} appear more than once: each variable needs its "
            "own name, or its edges would land on only one of the axes."
        )


def _imported(marks, names, undirected, conflict, binary=None) -> ImportedGraph:
    _check_import_names(names)
    if binary is None:
        binary = _render(marks, undirected, conflict)
    out = ImportedGraph(np.asarray(binary), list(names))
    out.marks = marks
    return out


# ----------------------------------------------------------------------
# Marks helpers
# ----------------------------------------------------------------------


def _mirror(mark: str) -> str:
    """The same lag-0 link read from its other end (``"o->"`` -> ``"<-o"``)."""
    if not mark:
        return ""
    return _SWAP.get(mark[2], mark[2]) + mark[1] + _SWAP.get(mark[0], mark[0])


# Marks tigramite_graph_to_binary renders itself, at every lag.
_TIGRAMITE_MARKS = frozenset({"-->", "<--", "o->", "<-o", "o-o", "x-x", "<->"})


def _render(marks, undirected="drop", conflict="drop") -> np.ndarray:
    """Binary ``cg_tig`` of a marks array.

    :func:`~causalts.tigramite_discovery.tigramite_graph_to_binary` for the
    marks tigramite writes; it skips every other mark, so those are rendered
    here rather than lost. At a lag, time order fixes the direction: any mark
    but ``"<->"`` is the forward link (as CDNOTS renders lagged links). At lag
    0, ``"---"`` follows ``undirected`` like ``"o-o"``, a mark with an ``x``
    end follows ``conflict`` like ``"x-x"``, and ``"--o"`` is a link from its
    tail end (the tail end is an ancestor of the circle end).
    """
    from .tigramite_discovery import tigramite_graph_to_binary

    cg = tigramite_graph_to_binary(marks, undirected=undirected, conflict=conflict)
    for i, j, k in zip(*np.nonzero(marks != "")):
        m = str(marks[i, j, k])
        if m in _TIGRAMITE_MARKS:
            continue
        if k > 0:
            cg[i, j, k] = 1
        elif "x" in (m[0], m[2]):
            cg[i, j, 0] = cg[j, i, 0] = int(conflict == "bidirected")
        elif m == "---":
            cg[i, j, 0] = cg[j, i, 0] = int(undirected == "bidirected")
        elif m == "--o":
            cg[i, j, 0] = 1
        elif m == "o--":
            cg[j, i, 0] = 1
    return cg


def _valid_mark(mark: str) -> bool:
    return len(mark) == 3 and mark[0] in _LEFT and mark[1] == "-" and mark[2] in _RIGHT


def _binary_to_marks(cg) -> np.ndarray:
    """The reconstruction :meth:`CausalResult.to_marks` applies to ``cg_tig``."""
    cg = np.asarray(cg) == 1
    marks = np.full(cg.shape, "", dtype="<U3")
    marks[cg] = "-->"
    g0 = cg[:, :, 0]
    marks[:, :, 0][g0 & g0.T] = "o-o"
    marks[:, :, 0][g0.T & ~g0] = "<--"
    return marks


def _binary_graph(arr) -> np.ndarray:
    """``arr`` as an int 0/1 graph; anything but 0/1 (or bool) raises."""
    arr = np.asarray(arr)
    if arr.dtype.kind == "b":
        return arr.astype(int)
    if arr.dtype.kind not in "iuf":
        raise ValueError(
            f"a numeric graph must hold 0/1 (or bool) values, got dtype {arr.dtype}."
        )
    bad = ~np.isin(arr, (0, 1))
    if bad.any():
        vals = sorted({repr(v) for v in arr[bad].tolist()})
        raise ValueError(
            f"a numeric graph must hold only 0/1 (or bool) values, found "
            f"{', '.join(vals[:5])}. Pass string edge marks for anything else."
        )
    return arr.astype(int)


def _graph_array(arr):
    """Normalize a graph array: ``("marks", <str marks>)`` or ``("binary", <0/1>)``.

    An object array is binary when every entry is a number or bool and marks
    when every entry is a string (``None`` reads as no edge); mixed raises.
    """
    arr = np.asarray(arr)
    if arr.dtype.kind in "SU":
        marks = arr.astype(str)
        marks[marks == "None"] = ""
        return "marks", marks
    if arr.dtype.kind == "O":
        vals = arr.ravel().tolist()
        if all(v is None or isinstance(v, str) for v in vals):
            marks = np.array(["" if v is None else v for v in vals], dtype=str)
            return "marks", marks.reshape(arr.shape)
        if all(
            isinstance(v, (bool, np.bool_, numbers.Real)) and not isinstance(v, str)
            for v in vals
        ):
            return "binary", _binary_graph(arr.astype(float))
        raise ValueError(
            "an object graph array must hold either all edge-mark strings or all "
            "0/1 numbers."
        )
    return "binary", _binary_graph(arr)


def _binary_policy(cg, undirected):
    cg = np.array(cg, copy=True)
    if undirected == "drop":
        g0 = cg[:, :, 0] == 1
        cg[:, :, 0][g0 & g0.T] = 0
    return cg


def _node(name: str, lag: int) -> str:
    return f"{name}(t)" if lag == 0 else f"{name}(t-{lag})"


# DOTALL + fullmatch: a variable name may hold a newline.
_NODE = re.compile(r"(.*)\(t(?:-([1-9]\d*))?\)", re.S)
# graph_bridge._LAG_NAME, newline-safe for the same reason.
_LAG_NODE = re.compile(r"(.+)_lag[1-9]\d*", re.S)


def _parse_node(node: str) -> tuple[str, int]:
    m = _NODE.fullmatch(node)
    if m is None:
        return node, 0
    return m.group(1), int(m.group(2) or 0)


def _check_mark_grammar(marks: np.ndarray) -> None:
    bad_marks = sorted({str(m) for m in marks.flat if m and not _valid_mark(str(m))})
    if bad_marks:
        raise ValueError(
            f"unknown edge mark(s) {bad_marks[:5]}: a mark is <cause end>-<effect "
            "end>, each end '-' (tail), '<'/'>' (arrowhead), 'o' (circle) or 'x' "
            "(conflict), e.g. '-->', 'o-o', 'o->', '<->', 'x-x'."
        )


def _check_marks(marks: np.ndarray) -> None:
    if marks.ndim != 3 or marks.shape[0] != marks.shape[1]:
        raise ValueError(f"graph must have shape (d, d, max_lag+1), got {marks.shape}.")
    _check_mark_grammar(marks)
    g0 = marks[:, :, 0]
    bad = [
        (int(i), int(j))
        for i, j in zip(*np.nonzero(g0 != np.vectorize(_mirror, otypes=["<U3"])(g0.T)))
        if i < j
    ]
    if bad:
        i, j = bad[0]
        raise ValueError(
            f"{len(bad)} lag-0 pair(s) whose two cells disagree, e.g. "
            f"[{i}, {j}, 0] = {marks[i, j, 0]!r} but [{j}, {i}, 0] = "
            f"{marks[j, i, 0]!r}: a lag-0 link is stored from both ends, the "
            f"second the mirror of the first ({marks[i, j, 0]!r} -> "
            f"{_mirror(marks[i, j, 0])!r})."
        )


def _warn_selfloops(marks: np.ndarray):
    """Warn about lag-0 self-loops, which no exporter writes; return their indices."""
    selfloops = [int(i) for i in range(marks.shape[0]) if marks[i, i, 0]]
    if selfloops:
        warnings.warn(
            f"{len(selfloops)} lag-0 self-loop(s) (variable indices {selfloops[:5]}) "
            "are not links and are left out.",
            UserWarning,
            stacklevel=external_stacklevel(),
        )
    return selfloops


def _links(marks: np.ndarray):
    """Each link once: ``(cause, effect, lag, mark)``, lag 0 in its arrow's direction."""
    _warn_selfloops(marks)
    for lag in range(marks.shape[2]):
        for i, j in zip(*np.nonzero(marks[:, :, lag])):
            i, j, m = int(i), int(j), str(marks[i, j, lag])
            if lag == 0:
                if i >= j:
                    continue
                if (m[0] == "<" and m[2] != ">") or m == "o--":
                    # Written from the arrow's tail end, or for o-- from the
                    # tail end (the cause, as _render reads it).
                    i, j, m = j, i, _mirror(m)
            yield i, j, lag, m


# ----------------------------------------------------------------------
# Input resolution
# ----------------------------------------------------------------------


class _Resolved:
    """A graph ready to export: marks and names over the kept nodes."""

    def __init__(self, marks, names, binary, scores, keep, method=None):
        self.marks = marks
        self.names = names
        self._binary = binary
        self._keep = keep
        self.scores = scores
        self.method = method

    @property
    def max_lag(self) -> int:
        return self.marks.shape[2] - 1

    def binary(self, undirected=None, conflict=None) -> np.ndarray:
        g = np.asarray(self._binary(undirected, conflict))
        return g[np.ix_(self._keep, self._keep)]


def _is_result(graph) -> bool:
    return hasattr(graph, "cg_tig") and hasattr(graph, "to_marks")


def _resolve(graph, var_names=None, include_c=False, c_names=None) -> _Resolved:
    if _is_result(graph):
        g = _resolve_result(graph, var_names, include_c, c_names)
    else:
        g = _resolve_array(graph, var_names, include_c, c_names)
    dup = _duplicates(g.names)
    if dup:
        # Two nodes of one name (e.g. an observed "C_lin" next to the generated
        # C node) would merge into one in every format.
        raise ValueError(
            f"node name(s) {dup[:5]} name more than one exported node (with "
            "include_c=True, a C node may share an observed variable's name). "
            "Pass distinct var_names= or c_names=, or include_c=False."
        )
    return g


def _lag_window(res, n_slots):
    """The real lag of each slot of a result's lag axis, or ``None`` if slot == lag.

    CDNOTS / CDNOTS+ with ``lag_list=[1, 5]`` store lag 5 in slot 2.
    """
    lag_list = getattr(res, "lag_list", None)
    if lag_list is None:
        return None
    window = [0] + [int(k) for k in lag_list]
    if len(window) != n_slots:
        raise ValueError(
            f"the result's lag_list {list(lag_list)} gives {len(window)} slots "
            f"(with lag 0) but its graph has {n_slots}."
        )
    # Discovery keeps an unsorted lag_list's order (lag_list=[3, 1] stores lag
    # 3 in slot 1), so only distinct positive lags are required.
    if any(k <= 0 for k in window[1:]) or len(set(window)) != len(window):
        raise ValueError(
            f"the result's lag_list {list(lag_list)} must hold distinct positive lags."
        )
    if window == list(range(n_slots)):
        return None
    return window


def _to_real_lags(arr, window, fill):
    """Spread a slot-indexed ``(d, d, slots)`` array over lags ``0..max(window)``."""
    arr = np.asarray(arr)
    out = np.full(arr.shape[:2] + (max(window) + 1,), fill, dtype=arr.dtype)
    out[:, :, window] = arr
    return out


def _resolve_result(res, var_names, include_c, c_names) -> _Resolved:
    marks = np.asarray(res.to_marks()).astype(str)
    _check_marks(marks)
    slots = marks.shape
    window = _lag_window(res, marks.shape[2])
    if window is not None:
        marks = _to_real_lags(marks, window, "")
    d = marks.shape[0]
    # Which dimensions are C is fixed by the result's own schema: those beyond
    # res.var_names (CDNOTS), plus its internal_var_names (Cedar). A var_names
    # relabelling renames them, it does not move that boundary.
    own = [str(n) for n in res.var_names]
    n_extra = d - len(own)
    if n_extra < 0:
        raise ValueError(
            f"the result's graph has {d} variables but var_names gives {len(own)}."
        )
    names, extra_labels = own, None
    if var_names is not None:
        names = [str(n) for n in var_names]
        if len(names) == d and n_extra:
            # Also labels the C dimension(s) beyond the result's variables.
            names, extra_labels = names[: len(own)], names[len(own) :]
        elif len(names) != len(own):
            raise ValueError(
                f"var_names gives {len(names)} name(s) but the result has "
                f"{len(own)} variables"
                + (f" ({d} with its C node(s))" if n_extra else "")
                + "; a relabelling must name each one."
            )
    internal_own = set(getattr(res, "internal_var_names", ()) or ())
    internal_idx = {i for i, n in enumerate(own) if n in internal_own}
    if c_names is not None:
        c = [str(n) for n in c_names]
        if n_extra and len(c) != n_extra:
            raise ValueError(
                f"c_names gives {len(c)} name(s) for the {n_extra} dimension(s) "
                "beyond var_names."
            )
        if not n_extra:
            # The C nodes are listed in var_names (as Cedar lists them): they
            # must be its trailing entries, and are then C like the result's own.
            if not c or names[len(names) - len(c) :] != c:
                raise ValueError(
                    f"c_names {c} are not the trailing entries of var_names "
                    f"{names}: C nodes are the graph's last dimensions."
                )
            internal_idx |= set(range(len(names) - len(c), len(names)))
    if include_c:
        if n_extra:
            extra = c_names if c_names is not None else extra_labels
            if extra is None:
                extra = res._c_names_of(marks)
            if extra is None or len(extra) != n_extra:
                raise ValueError(
                    f"the graph has {n_extra} dimension(s) beyond var_names that "
                    "the result does not name; pass c_names= with one name each, "
                    "or include_c=False to leave them out."
                )
            names = names + [str(n) for n in extra]
        keep = list(range(d))
    else:
        keep = [i for i in range(len(names)) if i not in internal_idx]
    scores = {}
    for key, attrs in (
        ("score", ("val_matrix",)),
        ("pvalue", ("pvalue_matrix", "p_matrix")),
    ):
        for attr in attrs:
            arr = getattr(res, attr, None)
            if arr is not None and np.shape(arr) == slots:
                arr = np.asarray(arr, dtype=float)
                if window is not None:
                    arr = _to_real_lags(arr, window, np.nan)
                scores[key] = arr[np.ix_(keep, keep)]
                break

    def binary(undirected, conflict):
        if undirected is None and conflict is None:
            out = res.cg_tig
        else:
            out = res.to_binary(undirected=undirected, conflict=conflict)
        return out if window is None else _to_real_lags(out, window, 0)

    method = getattr(res, "method", None)
    return _Resolved(
        marks[np.ix_(keep, keep)],
        [names[i] for i in keep],
        binary,
        scores,
        keep,
        method=method,
    )


def _check_unique_names(names, what) -> None:
    seen, dup = set(), []
    for n in names:
        if n in seen and n not in dup:
            dup.append(n)
        seen.add(n)
    if dup:
        raise ValueError(
            f"{what} must be unique, but {dup} appear more than once; rename "
            "the duplicates so every variable has its own name."
        )


def _schema_names(d, names, include_c, c_names) -> list:
    """Names of the variables a bare ``d``-variable array keeps.

    The trailing C dimensions are stripped: those ``c_names`` declares, or a
    single extra dimension beyond ``names`` (with a warning). With
    ``include_c=True`` every dimension needs a name.
    """
    _check_unique_names(names, "var_names")
    if c_names is not None:
        c_names = [str(n) for n in c_names]
        _check_unique_names(c_names, "c_names")
    shown = ", ".join(map(str, names))
    mismatch = (
        f"the graph has d={d} variables but var_names give {len(names)} ({shown})"
    )
    if len(names) > d:
        raise ValueError(f"{mismatch}; pass a graph over these variables.")
    if len(names) == d:
        if c_names and not include_c:
            k = d - len(c_names)
            if k < 0 or names[k:] != c_names:
                raise ValueError(
                    f"c_names {c_names} do not match the last variables "
                    f"{names[max(k, 0):]}; with include_c=False the C nodes must "
                    "be the graph's trailing dimensions. Pass include_c=True to "
                    "keep them as observed variables."
                )
            return names[:k]
        return names
    extra = d - len(names)
    if include_c:
        raise ValueError(
            f"include_c=True, but {mismatch}: name every dimension (c_names= "
            "for the C nodes)."
        )
    if c_names is not None:
        if len(c_names) != extra:
            raise ValueError(
                f"{mismatch}, and c_names declares {len(c_names)} C node(s) "
                f"({', '.join(c_names)}) for {extra} extra dimension(s); pass "
                "c_names= naming every extra dimension."
            )
    elif extra == 1:
        warnings.warn(
            f"{mismatch}; the extra last dimension is assumed to be the CDNOTS "
            "nonstationarity node C and left out. Pass c_names= to declare it "
            "and silence this.",
            UserWarning,
            stacklevel=external_stacklevel(),
        )
    else:
        raise ValueError(
            f"{mismatch}; pass c_names= if the extra dimensions are C nodes, or "
            f"slice the graph to the observed variables (graph[:{len(names)}, "
            f":{len(names)}, :])."
        )
    return names


def _resolve_array(graph, var_names, include_c, c_names) -> _Resolved:
    arr = np.asarray(graph)
    if arr.ndim != 3 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"graph must have shape (d, d, max_lag+1), got {arr.shape}.")
    kind, arr = _graph_array(arr)
    if kind == "marks":
        marks = arr

        def binary(undirected, conflict):
            return _render(marks, undirected or "drop", conflict or "drop")

    else:
        marks = _binary_to_marks(arr)

        def binary(undirected, conflict):
            return _binary_policy(arr, undirected)

    _check_marks(marks)
    d = marks.shape[0]
    n_c = 0 if c_names is None else len(c_names)
    if var_names is None:
        names = [f"X{i}" for i in range(d - n_c)]
    else:
        names = [str(n) for n in var_names]
    if include_c and c_names is not None and len(names) < d:
        # The C nodes are kept as ordinary nodes: name them for the schema check.
        names = names + [str(n) for n in c_names]
    # C nodes of a bare array are declared only (dimensions beyond var_names,
    # or c_names=), as for a result: a last variable that happens to be named
    # "C" is not guessed to be one.
    guessed = len(names) == d and c_names is None
    kept = _schema_names(d, names, include_c or guessed, c_names)
    keep = list(range(len(kept)))
    return _Resolved(marks[np.ix_(keep, keep)], list(kept), binary, {}, keep)


# ----------------------------------------------------------------------
# Exporters
# ----------------------------------------------------------------------


def to_format(graph, fmt: str, **kw):
    """Convert ``graph`` (a result or an array) to ``fmt``; see :data:`FORMATS`."""
    try:
        fn = _EXPORTERS[fmt]
    except (KeyError, TypeError):
        raise ValueError(f"fmt must be one of {FORMATS}, got {fmt!r}") from None
    return fn(graph, **kw)


def to_networkx(
    graph,
    var_names=None,
    *,
    mode="transition",
    include_c=False,
    c_names=None,
    cycle_resolution="error",
    horizon=None,
    undirected=None,
    conflict=None,
):
    """The graph as a NetworkX DAG, via
    :func:`~causalts.effects.graph_bridge.graph_to_networkx`.

    ``mode``, ``cycle_resolution`` and ``horizon`` are passed through. A DAG
    holds directed edges only: if the marks hold anything else, ``undirected``
    (``"drop"`` or ``"bidirected"``) must say how to render ``"o-o"``;
    ``conflict`` renders ``"x-x"`` and defaults to ``undirected``. A
    ``"bidirected"`` pair is a lag-0 cycle, which ``cycle_resolution`` then
    resolves. Other marks follow the graph's binary form (a result's
    ``to_binary``, else
    :func:`~causalts.tigramite_discovery.tigramite_graph_to_binary`), with a
    warning that lists what each became.
    """
    from .effects.graph_bridge import graph_to_networkx

    g = _resolve(graph, var_names, include_c, c_names)
    selfloops = _warn_selfloops(g.marks)
    lag0 = np.zeros(g.marks.shape, dtype=bool)
    lag0[:, :, 0] = True
    unresolved = (lag0 & ~np.isin(g.marks, _DIRECTED)) | (
        ~lag0 & ~np.isin(g.marks, ("", "-->"))
    )
    unresolved[selfloops, selfloops, 0] = False
    if unresolved.any():
        cells = [
            f"{g.names[i]}-{g.names[j]}@lag{k} {g.marks[i, j, k]!r}"
            for i, j, k in zip(*np.nonzero(unresolved))
            if k > 0 or i < j
        ]
        if undirected is None:
            raise ValueError(
                f"{len(cells)} link(s) a DAG cannot hold ({', '.join(cells[:5])}"
                f"{', ...' if len(cells) > 5 else ''}). Pass undirected='drop' to "
                "leave unoriented links out, or undirected='bidirected' with "
                "cycle_resolution='drop' or 'first' to keep them; conflict= sets "
                "the same for 'x-x'. Use to('tigramite') or to('edges') to keep "
                "every mark."
            )
        binary = g.binary(undirected, conflict or undirected)
        # Report what the DAG holds for each such link, read from the binary
        # actually used: a result with stored marks renders them its own way
        # (a PAG's 'o->' is not a cg_tig edge), a bare array as
        # tigramite_graph_to_binary does.
        other = []
        for i, j, k in zip(*np.nonzero(unresolved)):
            m = str(g.marks[i, j, k])
            if not (k > 0 or i < j) or (k == 0 and m in ("o-o", "x-x")):
                continue
            a, b = g.names[i], g.names[j]
            if binary[i, j, k]:
                held = f"{a} -> {b}"
            elif k == 0 and binary[j, i, 0]:
                held = f"{b} -> {a}"
            else:
                held = "left out"
            other.append(f"{a}-{b}@lag{k} {m!r}: {held}")
        if other:
            warnings.warn(
                f"{len(other)} link(s) a DAG cannot hold as marked, rendered as "
                f"the graph's binary form renders them: {'; '.join(other[:5])}"
                f"{'; ...' if len(other) > 5 else ''}.",
                UserWarning,
                stacklevel=external_stacklevel(),
            )
    else:
        binary = g.binary()
    if selfloops:
        binary = np.array(binary, copy=True)
        binary[selfloops, selfloops, 0] = 0
    dag = graph_to_networkx(
        binary,
        g.names,
        mode=mode,
        include_c=True,
        cycle_resolution=cycle_resolution,
        horizon=horizon,
    )
    # Schema for from_networkx, so a variable named like a lag node ("A_lag1")
    # reads back as itself. JSON text, so write_graphml / write_gml keep it.
    dag.graph[_NX_VAR_NAMES] = json.dumps(g.names)
    dag.graph[_NX_MAX_LAG] = g.max_lag
    return dag


_NX_VAR_NAMES = "causalts_var_names"
_NX_MAX_LAG = "causalts_max_lag"


def to_tigramite(graph, var_names=None, *, include_c=False, c_names=None):
    """The graph as a tigramite ``<U3`` mark array, ``(d, d, max_lag+1)``.

    For a result this is :meth:`~causalts.result.CausalResult.to_marks` (for
    CDNOTS, :func:`~causalts.cdnots.phase3_utils.cdnots_to_tigramite_marks`),
    restricted to the kept nodes. Lossless.
    """
    return _resolve(graph, var_names, include_c, c_names).marks.copy()


def _causallearn_endpoints(g: _Resolved, unoriented: str, conflict: str):
    from causallearn.graph.Endpoint import Endpoint

    if unoriented not in ("auto", "tail", "circle"):
        raise ValueError(
            f"unoriented must be 'auto', 'tail' or 'circle', got {unoriented!r}"
        )
    if conflict not in ("raise", "arrow"):
        raise ValueError(f"conflict must be 'raise' or 'arrow', got {conflict!r}")
    if unoriented == "auto":
        pag = g.method == "lpcmci" or bool(np.isin(g.marks, _PAG_MARKS).any())
        unoriented = "circle" if pag else "tail"
    left = {"-": Endpoint.TAIL, "<": Endpoint.ARROW, "o": Endpoint.CIRCLE}
    right = {"-": Endpoint.TAIL, ">": Endpoint.ARROW, "o": Endpoint.CIRCLE}
    if conflict == "arrow":
        left["x"] = right["x"] = Endpoint.ARROW

    def endpoints(mark, where):
        if mark == "o-o":
            e = Endpoint.TAIL if unoriented == "tail" else Endpoint.CIRCLE
            return e, e
        if (
            len(mark) != 3
            or mark[1] != "-"
            or mark[0] not in _LEFT
            or (mark[2] not in _RIGHT)
        ):
            raise ValueError(f"mark {mark!r} at {where} has no causal-learn endpoints.")
        if "x" in (mark[0], mark[2]) and conflict == "raise":
            raise ValueError(
                f"conflicting mark {mark!r} at {where}: causal-learn has no conflict "
                "endpoint. Pass conflict='arrow' to write it as ARROW, as "
                "causal-learn's own conflict marking does (read it back with "
                "from_causallearn(..., arrow_arrow='x-x')), or resolve it first."
            )
        return left[mark[0]], right[mark[2]]

    return endpoints


def to_causallearn(
    graph,
    var_names=None,
    *,
    include_c=False,
    c_names=None,
    unoriented="auto",
    conflict="raise",
):
    """The graph as a causal-learn ``GeneralGraph`` over time-indexed nodes.

    Nodes ``X(t)``, ``X(t-1)``, ... for every variable and lag; one edge per
    link, endpoints mapped from the marks (see the module docstring).

    Parameters
    ----------
    unoriented : {"auto", "tail", "circle"}
        Endpoints of ``"o-o"``: ``TAIL``-``TAIL`` (a CPDAG's undirected edge)
        or ``CIRCLE``-``CIRCLE`` (a PAG's). ``"auto"`` picks circles for an
        LPCMCI result or marks holding ``o->``, ``<-o`` or ``<->``.
    conflict : {"raise", "arrow"}
        An ``x`` endpoint (``"x-x"``, ``"x->"``) raises, or with ``"arrow"`` is
        written as ``ARROW``.
    """
    from causallearn.graph.Edge import Edge
    from causallearn.graph.GeneralGraph import GeneralGraph
    from causallearn.graph.GraphNode import GraphNode

    g = _resolve(graph, var_names, include_c, c_names)
    endpoints = _causallearn_endpoints(g, unoriented, conflict)
    nodes = {
        (i, lag): GraphNode(_node(n, lag))
        for lag in range(g.max_lag + 1)
        for i, n in enumerate(g.names)
    }
    out = GeneralGraph(list(nodes.values()))
    for i, j, lag, mark in _links(g.marks):
        where = f"{_node(g.names[i], lag)} - {_node(g.names[j], 0)}"
        e1, e2 = endpoints(mark, where)
        if lag > 0 and e1.name == "ARROW" and e2.name != "ARROW":
            # An arrowhead on the earlier node only points back in time in
            # causal-learn (from_causallearn rejects it), while cg_tig reads the
            # same lagged mark as the forward link.
            raise ValueError(
                f"mark {mark!r} at {where} puts an arrowhead on the earlier node "
                "only, which causal-learn reads as pointing back in time. Orient "
                "it forward first, or use to('tigramite') / to('edges')."
            )
        a, b = nodes[(i, lag)], nodes[(j, 0)]
        if out.add_edge(Edge(a, b, e1, e2)) is False:
            # GeneralGraph.add_edge refuses some endpoint orders (CIRCLE-TAIL,
            # ARROW-TAIL, ARROW-CIRCLE); the same edge read from its other end
            # is accepted.
            if out.add_edge(Edge(b, a, e2, e1)) is False:
                raise ValueError(f"causal-learn refused the edge {mark!r} at {where}.")
    return out


_KINDS = {
    "-->": "directed",
    "o-o": "unoriented",
    "<->": "bidirected",
    "o->": "partially_directed",
    "--o": "partially_directed",
}


def _kind(mark: str) -> str:
    if "x" in mark:
        return "conflict"
    return _KINDS.get(mark, "other")


_DOT_STYLE = {
    "directed": 'style=solid, color="black"',
    "unoriented": 'style=dashed, color="gray40"',
    "bidirected": 'style=dashed, color="blue"',
    "partially_directed": 'style=solid, color="gray40"',
    "conflict": 'style=dotted, color="red"',
    "other": 'style=dotted, color="gray40"',
}
_DOT_HEAD = {">": "normal", "<": "normal", "-": "none", "o": "odot", "x": "tee"}


def _dot_id(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def to_dot(
    graph, var_names=None, *, include_c=False, c_names=None, name="causal_graph"
):
    """The graph as Graphviz DOT text (no Graphviz needed to write it).

    One node per variable and slice (``X(t-1)``), one edge per link with
    ``mark`` and ``lag`` attributes. The line style and the arrowhead at each
    end follow the mark: ``-->`` solid, ``o-o`` dashed grey, ``<->`` dashed
    blue, ``o->`` solid grey, a conflict (``x``) dotted red; ends ``>``
    ``normal``, ``-`` ``none``, ``o`` ``odot``, ``x`` ``tee``.
    """
    g = _resolve(graph, var_names, include_c, c_names)
    lines = [f"digraph {_dot_id(name)} {{", "  rankdir=LR;", "  node [shape=ellipse];"]
    for lag in range(g.max_lag, -1, -1):
        slice_ = " ".join(_dot_id(_node(n, lag)) + ";" for n in g.names)
        lines.append(f"  {{ rank=same; {slice_} }}")
    for i, j, lag, mark in _links(g.marks):
        attrs = (
            f"mark={_dot_id(mark)}, lag={lag}, dir=both, "
            f"arrowtail={_DOT_HEAD.get(mark[0], 'none')}, "
            f"arrowhead={_DOT_HEAD.get(mark[-1], 'none')}, "
            f"{_DOT_STYLE[_kind(mark)]}"
        )
        lines.append(
            f"  {_dot_id(_node(g.names[i], lag))} -> "
            f"{_dot_id(_node(g.names[j], 0))} [{attrs}];"
        )
    lines.append("}")
    return "\n".join(lines) + "\n"


def _fmt_float(x) -> str | None:
    if x is None or not math.isfinite(float(x)):
        return None
    return repr(float(x))


def to_graphml(graph, var_names=None, *, include_c=False, c_names=None):
    """The graph as GraphML text, for Gephi, yEd or ``networkx.read_graphml``.

    Nodes carry ``variable`` and ``time_lag``; edges carry ``mark``, ``lag``,
    ``edge_type`` (``directed``, ``unoriented``, ``bidirected``,
    ``partially_directed``, ``conflict`` or ``other``) and, where the result
    has them, ``score`` and ``pvalue``. Every edge is written directed, from
    cause to effect: GraphML readers such as networkx refuse a graph mixing
    directed and undirected edges, so ``edge_type`` carries the difference.
    """
    g = _resolve(graph, var_names, include_c, c_names)
    keys = [
        ("v", "node", "variable", "string"),
        ("t", "node", "time_lag", "int"),
        ("m", "edge", "mark", "string"),
        ("l", "edge", "lag", "int"),
        ("k", "edge", "edge_type", "string"),
    ]
    keys += [(s, "edge", s, "double") for s in ("score", "pvalue") if s in g.scores]
    out = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<graphml xmlns="http://graphml.graphdrawing.org/xmlns">',
    ]
    for kid, for_, attr, typ in keys:
        out.append(
            f'  <key id="{kid}" for="{for_}" attr.name="{attr}" attr.type="{typ}"/>'
        )
    out.append('  <graph id="G" edgedefault="directed">')
    for lag in range(g.max_lag + 1):
        for n in g.names:
            out.append(
                f"    <node id={quoteattr(_node(n, lag))}>"
                f'<data key="v">{escape(n)}</data><data key="t">{lag}</data></node>'
            )
    for i, j, lag, mark in _links(g.marks):
        data = [
            f'<data key="m">{escape(mark)}</data>',
            f'<data key="l">{lag}</data>',
            f'<data key="k">{_kind(mark)}</data>',
        ]
        for s in ("score", "pvalue"):
            if s in g.scores:
                v = _fmt_float(g.scores[s][i, j, lag])
                if v is not None:
                    data.append(f'<data key="{s}">{v}</data>')
        out.append(
            f"    <edge source={quoteattr(_node(g.names[i], lag))} "
            f"target={quoteattr(_node(g.names[j], 0))}>"
            f"{''.join(data)}</edge>"
        )
    out += ["  </graph>", "</graphml>"]
    return "\n".join(out) + "\n"


def to_edges(graph, var_names=None, *, include_c=False, c_names=None):
    """The graph as a tidy ``DataFrame``: one row per link.

    Columns ``cause``, ``effect``, ``lag``, ``mark``, plus ``score`` (tigramite
    ``val_matrix``) and ``pvalue`` (``pvalue_matrix`` / ``p_matrix``) where
    the result has them. A lag-0 link is one row, ``cause`` at its tail or
    circle; an unoriented one starts at the earlier variable.
    """
    g = _resolve(graph, var_names, include_c, c_names)
    rows = []
    for i, j, lag, mark in _links(g.marks):
        row = {"cause": g.names[i], "effect": g.names[j], "lag": lag, "mark": mark}
        for s in ("score", "pvalue"):
            if s in g.scores:
                row[s] = float(g.scores[s][i, j, lag])
        rows.append(row)
    cols = ["cause", "effect", "lag", "mark"] + [
        s for s in ("score", "pvalue") if s in g.scores
    ]
    df = pd.DataFrame(rows, columns=cols)
    df["lag"] = df["lag"].astype(int)
    df.attrs["var_names"] = list(g.names)
    df.attrs["max_lag"] = g.max_lag
    return df


def to_json(graph, var_names=None, *, include_c=False, c_names=None, indent=None):
    """The edge table of :func:`to_edges` as JSON text.

    ``{"var_names": [...], "max_lag": L, "edges": [{"cause", "effect", "lag",
    "mark", ...}, ...]}``; a missing score is ``null``. :func:`from_json` reads
    it back.
    """
    df = to_edges(graph, var_names, include_c=include_c, c_names=c_names)
    edges = [
        {
            k: (None if isinstance(v, float) and not math.isfinite(v) else v)
            for k, v in rec.items()
        }
        for rec in df.to_dict("records")
    ]
    for e in edges:
        e["lag"] = int(e["lag"])
    doc = {
        "var_names": df.attrs["var_names"],
        "max_lag": df.attrs["max_lag"],
        "edges": edges,
    }
    return json.dumps(doc, indent=indent)


_EXPORTERS = {
    "networkx": to_networkx,
    "tigramite": to_tigramite,
    "causallearn": to_causallearn,
    "dot": to_dot,
    "graphml": to_graphml,
    "edges": to_edges,
    "json": to_json,
}


# ----------------------------------------------------------------------
# Importers
# ----------------------------------------------------------------------


class _MarkBuilder:
    """Collects links into a marks array, refusing contradictions."""

    def __init__(self, names, max_lag):
        self.idx = {n: i for i, n in enumerate(names)}
        self.marks = np.full((len(names), len(names), max_lag + 1), "", dtype="<U3")

    def add(self, cause, effect, lag, mark, where):
        i, j = self.idx[cause], self.idx[effect]
        if lag < 0 or lag >= self.marks.shape[2]:
            raise ValueError(
                f"{where}: lag {lag} is outside 0..{self.marks.shape[2] - 1}; pass "
                "a larger max_lag."
            )
        if lag == 0 and i == j:
            raise ValueError(f"{where}: a lag-0 self-loop is not a link.")
        cells = [(i, j, lag, mark)]
        if lag == 0:
            cells.append((j, i, 0, _mirror(mark)))
        for a, b, k, m in cells:
            have = self.marks[a, b, k]
            if have and have != m:
                raise ValueError(
                    f"{where}: mark {mark!r} contradicts {have!r} already read "
                    "for the same link."
                )
            self.marks[a, b, k] = m


def _check_policy(undirected, conflict):
    for what, v in (("undirected", undirected), ("conflict", conflict)):
        if v not in ("drop", "bidirected"):
            raise ValueError(f"{what} must be 'drop' or 'bidirected', got {v!r}")


def _check_node_clash(parsed):
    """Raise if distinct nodes (keys) parse to the same ``(variable, lag)``."""
    by_key = {}
    for node, key in parsed.items():
        by_key.setdefault(key, []).append(node)
    clash = [nodes for nodes in by_key.values() if len(nodes) > 1]
    if clash:
        # e.g. integer 1 and string "1", or "X" and "X(t)": merging them would
        # silently fuse two variables' edges.
        raise ValueError(
            f"distinct nodes {[repr(n) for n in clash[0]]} read as the same "
            "time-indexed variable; relabel them to distinct names first."
        )


def _names_from(found, var_names):
    """``var_names`` if given (every found name in it), else names in order seen."""
    found = list(dict.fromkeys(found))
    if var_names is None:
        return found
    names = [str(n) for n in var_names]
    _check_import_names(names)
    unknown = [n for n in found if n not in names]
    if unknown:
        raise ValueError(f"variable(s) {unknown[:5]} are not in var_names.")
    return names


def from_tigramite(graph, var_names=None, *, undirected="drop", conflict="drop"):
    """Import a tigramite graph: a ``(d, d, tau_max+1)`` string mark array.

    A numeric array is read as a binary ``cg_tig`` (marks reconstructed as
    :meth:`~causalts.result.CausalResult.to_marks` does). ``undirected`` and
    ``conflict`` render ``"o-o"`` and ``"x-x"`` in ``cg_tig`` (see
    :func:`~causalts.tigramite_discovery.tigramite_graph_to_binary`).
    """
    _check_policy(undirected, conflict)
    arr = np.asarray(graph)
    if arr.ndim != 3 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"graph must have shape (d, d, tau_max+1), got {arr.shape}.")
    names = (
        [f"X{i}" for i in range(arr.shape[0])] if var_names is None else list(var_names)
    )
    if len(names) != arr.shape[0]:
        raise ValueError(
            f"var_names has {len(names)} names for a graph over {arr.shape[0]} "
            "variables."
        )
    kind, arr = _graph_array(arr)
    if kind == "marks":
        marks = arr
        _check_marks(marks)
        return _imported(marks.astype("<U3"), names, undirected, conflict)
    marks = _binary_to_marks(arr)
    return _imported(
        marks, names, undirected, conflict, binary=_binary_policy(arr, undirected)
    )


def from_networkx(dag, var_names=None, max_lag=None, *, undirected="drop"):
    """Import a NetworkX DiGraph named as ``graph_to_networkx`` names nodes.

    Works for both modes: current-time nodes are the variables (``X``), lagged
    nodes are ``X_lag<k>``. Every edge must be a stationary link (an unrolled
    copy matches its slice-``t`` link); one that is not raises.
    ``var_names`` and ``max_lag`` default to the schema :func:`to_networkx`
    stores in ``dag.graph``, else to what the nodes show: without a schema,
    ``X_lag<k>`` is the lag-``k`` copy of ``X`` only when ``X`` is a node too
    (``graph_to_networkx`` always adds it), otherwise a variable of that name.
    For an unrolled DAG (edges between past slices)
    ``max_lag`` defaults to the deepest link into slice ``t``, since its nodes
    reach down to the unroll horizon; empty lags at the end of the window
    survive only through the schema. A plain DAG with no lag nodes imports as
    a lag-0 graph. An undirected ``nx.Graph`` raises ``TypeError``: its edge
    order is arbitrary, so it cannot give causal directions.

    See also
    --------
    causalts.effects.networkx_to_graph : the older importer, for a DAG
        built by ``graph_to_networkx``; it needs ``var_names`` and
        ``max_lag`` and does not reject an edge that runs back in time.
    """
    _check_policy(undirected, "drop")
    if not dag.is_directed():
        raise TypeError(
            "from_networkx needs a directed graph (nx.DiGraph): an undirected "
            "graph's edge order is arbitrary, so it cannot give causal directions. "
            "For unoriented links, build marks and use from_tigramite or from_edges."
        )
    if var_names is None and _NX_VAR_NAMES in dag.graph:
        var_names = json.loads(dag.graph[_NX_VAR_NAMES])
    if max_lag is None and _NX_MAX_LAG in dag.graph:
        max_lag = int(dag.graph[_NX_MAX_LAG])
    if var_names is not None:
        var_names = [str(n) for n in var_names]
        known = set(var_names)
    else:
        known = {str(n) for n in dag.nodes}

    def parse(node):
        node = str(node)
        m = _LAG_NODE.fullmatch(node)
        if m is None or (var_names is not None and node in known):
            return node, 0
        if var_names is None and m.group(1) not in known:
            return node, 0
        return m.group(1), int(node[len(m.group(1)) + 4 :])

    parsed = {n: parse(n) for n in dag.nodes}
    _check_node_clash(parsed)
    found = [b for b, k in parsed.values() if k == 0] + [b for b, _ in parsed.values()]
    names = _names_from(found, var_names)
    if max_lag is None:
        if any(parsed[dst][1] > 0 for _, dst in dag.edges()):
            # Unrolled: nodes reach the horizon, the links into t the window.
            max_lag = max(
                [parsed[src][1] for src, dst in dag.edges() if parsed[dst][1] == 0]
                + [0]
            )
        else:
            max_lag = max([k for _, k in parsed.values()] + [0])
    # Built from the parsed nodes, not by re-parsing names: a variable whose
    # own name ends in "_lag<k>" (listed in var_names) stays a variable.
    idx = {n: i for i, n in enumerate(names)}
    out = np.zeros((len(names), len(names), int(max_lag) + 1), dtype=int)
    for src, dst in dag.edges():
        (bs, ls), (bd, ld) = parsed[src], parsed[dst]
        if ld == 0 and 0 <= ls <= max_lag:
            out[idx[bs], idx[bd], ls] = 1
    unexplained = []
    for src, dst in dag.edges():
        (bs, ls), (bd, ld) = parsed[src], parsed[dst]
        lag = ls - ld
        if not (0 <= lag <= max_lag) or out[idx[bs], idx[bd], lag] != 1:
            unexplained.append(f"{src} -> {dst}")
    if unexplained:
        raise ValueError(
            f"{len(unexplained)} edge(s) are not a stationary link into the window "
            f"(pointing back in time, deeper than max_lag={max_lag}, or an "
            f"unrolled copy with no slice-t edge): {', '.join(unexplained[:5])}"
            f"{', ...' if len(unexplained) > 5 else ''}."
        )
    return from_tigramite(out, names, undirected=undirected)


def from_causallearn(
    graph,
    var_names=None,
    max_lag=None,
    *,
    arrow_arrow="<->",
    undirected="drop",
    conflict="drop",
):
    """Import a causal-learn graph (``GeneralGraph``, or anything with ``G``).

    Node names ``X(t)``, ``X(t-1)``, ... give variable and slice; any other
    name is a variable at lag 0, so a static graph imports as lag 0. Each edge
    becomes a link from its earlier node; an arrowhead on the earlier node only
    (pointing back in time) raises, and an edge between two past slices must
    copy a slice-``t`` link with the same mark. ``TAIL``-``TAIL`` and
    ``CIRCLE``-``CIRCLE`` read as ``"o-o"``, ``ARROW``-``ARROW`` as
    ``arrow_arrow`` (``"<->"`` or ``"x-x"``). ``undirected`` and ``conflict``
    render ``"o-o"`` and ``"x-x"`` in ``cg_tig``.
    """
    _check_policy(undirected, conflict)
    if arrow_arrow not in ("<->", "x-x"):
        raise ValueError(f"arrow_arrow must be '<->' or 'x-x', got {arrow_arrow!r}")
    graph = getattr(graph, "G", graph)
    nodes = graph.get_nodes()
    parsed = {n.get_name(): _parse_node(n.get_name()) for n in nodes}
    if len(parsed) != len(nodes):
        raise ValueError("the graph has two nodes of one name; relabel them first.")
    _check_node_clash(parsed)
    found = [b for b, k in parsed.values() if k == 0] + [b for b, _ in parsed.values()]
    names = _names_from(found, var_names)
    if max_lag is None:
        max_lag = max([k for _, k in parsed.values()] + [0])
    left = {"TAIL": "-", "ARROW": "<", "CIRCLE": "o"}
    right = {"TAIL": "-", "ARROW": ">", "CIRCLE": "o"}
    build = _MarkBuilder(names, max_lag)
    copies = []  # edges between two past slices: checked against slice t below
    for edge in graph.get_graph_edges():
        n1, n2 = edge.get_node1().get_name(), edge.get_node2().get_name()
        e1, e2 = edge.get_endpoint1().name, edge.get_endpoint2().name
        (b1, k1), (b2, k2) = parsed[n1], parsed[n2]
        if k1 < k2:  # node2 is earlier: read the edge from it
            (b1, k1, e1), (b2, k2, e2) = (b2, k2, e2), (b1, k1, e1)
        if e1 not in left or e2 not in right:
            raise ValueError(
                f"edge {n1} - {n2} has endpoints ({e1}, {e2}), which no "
                "tigramite mark represents."
            )
        if (e1, e2) == ("ARROW", "ARROW"):
            mark = arrow_arrow
        elif e1 == e2:
            mark = "o-o"
        else:
            mark = left[e1] + "-" + right[e2]
        if k1 > k2 and e1 == "ARROW" and e2 != "ARROW":
            raise ValueError(
                f"edge {n1} - {n2} has an arrowhead on its earlier node only: it "
                "points back in time, which no stationary link into the window "
                "represents."
            )
        if k2 > 0:
            copies.append((b1, b2, k1 - k2, mark, f"edge {n1} - {n2}"))
            continue
        build.add(b1, b2, k1 - k2, mark, f"edge {n1} - {n2}")
    for b1, b2, lag, mark, where in copies:
        i, j = build.idx[b1], build.idx[b2]
        if lag > max_lag or build.marks[i, j, lag] != mark:
            raise ValueError(
                f"{where}: an edge between two past slices must copy a link into "
                f"slice t, but {b1} -> {b2} at lag {lag} has "
                f"{(build.marks[i, j, lag] if lag <= max_lag else '') or 'no'} "
                f"mark there, not {mark!r}."
            )
    return _imported(build.marks, names, undirected, conflict)


def from_edges(
    edges, var_names=None, max_lag=None, *, undirected="drop", conflict="drop"
):
    """Import an edge table (a ``DataFrame`` or a list of dicts).

    Columns ``cause`` and ``effect``; ``lag`` defaults to 0 and ``mark`` to
    ``"-->"``. ``var_names`` defaults to ``edges.attrs["var_names"]`` (set by
    :func:`to_edges`) or the names in order of appearance; ``max_lag`` to
    ``edges.attrs["max_lag"]`` or the deepest lag. A lag-0 link may be listed
    from either end, or from both if the marks mirror each other.
    """
    _check_policy(undirected, conflict)
    attrs = getattr(edges, "attrs", {}) or {}
    df = pd.DataFrame(edges)
    missing = {"cause", "effect"} - set(df.columns)
    if missing:
        raise ValueError(f"edges needs columns 'cause' and 'effect'; missing {missing}")
    df = df.copy()
    # The defaults fill missing cells too (a list of dicts where only some
    # rows give a lag or mark), not only a missing column.
    df["lag"] = (
        df["lag"].astype(object).where(df["lag"].notna(), 0) if "lag" in df else 0
    )
    df["mark"] = (
        df["mark"].astype(object).where(df["mark"].notna(), "-->")
        if "mark" in df
        else "-->"
    )
    raw = set(df["cause"]) | set(df["effect"])
    _check_node_clash({n: (str(n), 0) for n in raw})
    df["cause"] = df["cause"].astype(str)
    df["effect"] = df["effect"].astype(str)
    if var_names is None:
        var_names = attrs.get("var_names")
    found = list(df["cause"]) + list(df["effect"])
    names = _names_from(found, var_names)
    lags = []
    for x in df["lag"]:
        try:
            ok = float(x).is_integer() and float(x) >= 0
        except (TypeError, ValueError):
            ok = False
        if not ok:
            raise ValueError(f"lag must be a non-negative integer, got {x!r}.")
        lags.append(int(float(x)))
    if max_lag is None:
        max_lag = attrs.get("max_lag", max(lags + [0]))
    build = _MarkBuilder(names, int(max_lag))
    for row, lag in zip(df.itertuples(index=False), lags):
        mark = str(row.mark)
        if not _valid_mark(mark):
            raise ValueError(
                f"edge {row.cause} -> {row.effect}: unknown mark {mark!r} (each end "
                "'-', '<'/'>', 'o' or 'x', e.g. '-->', 'o-o', 'x-x')."
            )
        build.add(row.cause, row.effect, lag, mark, f"edge {row.cause}->{row.effect}")
    return _imported(build.marks, names, undirected, conflict)


def from_json(text, *, undirected="drop", conflict="drop"):
    """Import the JSON written by :func:`to_json`."""
    doc = json.loads(text)
    edges = pd.DataFrame(doc.get("edges", []), columns=None)
    if edges.empty:
        edges = pd.DataFrame(columns=["cause", "effect", "lag", "mark"])
    return from_edges(
        edges,
        var_names=doc.get("var_names"),
        max_lag=doc.get("max_lag"),
        undirected=undirected,
        conflict=conflict,
    )


__all__ = [
    "FORMATS",
    "ImportedGraph",
    "from_causallearn",
    "from_edges",
    "from_json",
    "from_networkx",
    "from_tigramite",
    "to_causallearn",
    "to_dot",
    "to_edges",
    "to_format",
    "to_graphml",
    "to_json",
    "to_networkx",
    "to_tigramite",
]
