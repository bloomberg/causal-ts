# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""One-file HTML report of a discovery run.

:func:`write_report` writes a single self-contained HTML file: the run
settings, the data-health facts from :func:`~causalts.inspection.inspect_df`
(when the data are given), the graph figure, an edge table and, when p-values
exist, a p-value histogram. Figures are embedded as base64 PNG and, by
default, there is no external CSS or JavaScript, so the file can be mailed or
attached as is. With ``interactive=`` the page also embeds the
:func:`~causalts.plotting.interactive.plot_interactive` viewer.

:meth:`causalts.result.CausalResult.report` and ``causal-ts discover
--report`` call it.
"""

from __future__ import annotations

import base64
import html
import io
import json
import math
import numbers
import os
from datetime import datetime

import numpy as np

from .convert import _check_mark_grammar, _graph_array
from .plotting.interactive import _binary_marks, _reverse_mark

__all__ = ["write_report", "report_edges"]

# Marks that name an adjacency without an orientation, the same from either end.
_SYMMETRIC = {"o-o", "x-x", "<->"}

# Settings shown first, in this order, with their labels.
_SETTING_LABELS = [
    ("algorithm", "Algorithm"),
    ("ci_test", "CI test"),
    ("alpha", "alpha"),
    ("max_lag", "max_lag"),
    ("lag_list", "lag_list"),
    ("c_preset", "C preset"),
    ("include_C", "include_C"),
    ("causalts_version", "causalts version"),
    ("runtime_seconds", "Runtime (s)"),
]

_CSS = """
:root { --ink: #1b2430; --navy: #0b2545; --navy2: #1d3a63; --gold: #a8843a;
        --muted: #5f6b7a; --rule: #d9dfe7; --zebra: #f4f6f9; --soft: #eef2f7; }
* { box-sizing: border-box; }
html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body { margin: 0; background: #e8ecf1; color: var(--ink); font-size: 14px;
       line-height: 1.5;
       font-family: "Helvetica Neue", "Segoe UI", Helvetica, Arial, sans-serif; }
.page { max-width: 1000px; margin: 28px auto; background: #fff;
        box-shadow: 0 1px 6px rgba(11, 37, 69, .14); }
header.cover { background: var(--navy); color: #fff; padding: 34px 44px 26px;
               border-bottom: 4px solid var(--gold); }
.kicker { text-transform: uppercase; letter-spacing: .16em; font-size: 11px;
          color: #b9c6d8; }
header.cover h1 { font-family: Georgia, "Times New Roman", serif;
                  font-weight: normal; font-size: 31px; margin: 6px 0 2px; }
header.cover .sub { color: #d5deea; font-size: 14px; }
dl.meta { display: grid; grid-template-columns: repeat(4, 1fr); gap: 2px 24px;
          margin: 22px 0 0; padding-top: 14px;
          border-top: 1px solid rgba(255, 255, 255, .18); }
dl.meta dt { text-transform: uppercase; letter-spacing: .1em; font-size: 10px;
             color: #93a6c1; }
dl.meta dd { margin: 0 0 4px; font-size: 13px; color: #fff; }
main { padding: 6px 44px 30px; counter-reset: sec; }
.kpis { display: grid; grid-auto-flow: column; grid-auto-columns: 1fr;
        gap: 12px; margin: 26px 0 14px; }
.kpi { border: 1px solid var(--rule); border-top: 3px solid var(--navy2);
       padding: 10px 14px 8px; }
.kpi .v { font-family: Georgia, serif; font-size: 25px; color: var(--navy);
          font-variant-numeric: tabular-nums; line-height: 1.2; }
.kpi .l { text-transform: uppercase; letter-spacing: .08em; font-size: 10px;
          color: var(--muted); }
p.lead { font-size: 15px; margin: 6px 0 18px; padding-left: 14px;
         border-left: 3px solid var(--gold); }
nav.toc { background: var(--soft); padding: 12px 18px; margin: 0 0 8px; }
nav.toc .h { text-transform: uppercase; letter-spacing: .12em; font-size: 10.5px;
             color: var(--muted); margin-bottom: 4px; }
nav.toc ol { margin: 0; padding-left: 20px; columns: 2; column-gap: 32px; }
nav.toc li { font-size: 13px; }
nav.toc a { color: var(--navy2); text-decoration: none; }
nav.toc a:hover { text-decoration: underline; }
section.sec { counter-increment: sec; margin-top: 30px; }
section.sec > h2 { font-family: Georgia, "Times New Roman", serif;
                   font-weight: normal; font-size: 21px; color: var(--navy);
                   margin: 0 0 12px; padding-bottom: 6px;
                   border-bottom: 1px solid var(--navy); }
section.sec > h2::before { content: counter(sec) "."; margin-right: .45em; color: var(--gold); }
h3 { font-size: 11.5px; text-transform: uppercase; letter-spacing: .1em;
     color: var(--navy2); margin: 18px 0 6px; }
.grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 0 28px; }
.grid2 > div { min-width: 0; }
.scroll { overflow-x: auto; }
table.rpt { border-collapse: collapse; width: 100%; font-size: 12.5px;
            margin: 2px 0 12px; }
table.rpt th, table.rpt td { padding: 5px 10px; border: 0;
         border-bottom: 1px solid var(--rule); text-align: left;
         vertical-align: top; }
table.rpt thead th { background: var(--navy); color: #fff; font-weight: 600;
         font-size: 10.5px; text-transform: uppercase; letter-spacing: .06em;
         border-bottom: 0; white-space: nowrap; }
table.rpt tbody tr:nth-child(even) > * { background: var(--zebra); }
table.rpt td.num, table.rpt th.num, table.data td { text-align: right;
         font-variant-numeric: tabular-nums; white-space: nowrap; }
table.data tbody th { font-weight: 600; }
table.kv th { width: 44%; font-weight: normal; color: var(--muted); }
table.kv td { font-variant-numeric: tabular-nums; overflow-wrap: anywhere; }
table.kv tr.grp > th { background: none; color: var(--navy2); font-weight: 600;
         font-size: 10.5px; text-transform: uppercase; letter-spacing: .08em;
         padding-top: 12px; border-bottom: 1px solid var(--navy2); }
/* The embedded viewer's heading repeats the report title. */
section#s-interactive div[id^='title-'] { display: none !important; }
table.edges code { background: none; padding: 0; font-weight: 600;
                   color: var(--navy); }
figure.fig { margin: 4px 0 14px; border: 1px solid var(--rule); padding: 14px; }
figure.fig img { display: block; margin: 0 auto; max-width: 100%; height: auto; }
figcaption { font-size: 12px; color: var(--muted); margin-top: 10px;
             padding-top: 8px; border-top: 1px solid var(--rule); }
figcaption strong { color: var(--navy); }
img.rpt { max-width: 100%; height: auto; }
code { font-family: SFMono-Regular, Menlo, Consolas, monospace; font-size: .9em;
       background: var(--soft); padding: 1px 5px; border-radius: 3px; }
.muted, .note { color: var(--muted); font-size: 12.5px; }
.callout { border-left: 4px solid var(--gold); background: #faf6ec;
           padding: 9px 14px; margin: 10px 0; font-size: 13px; }
.callout.warnbox { border-color: #b4541e; background: #fcf1ea; }
.callout ul { margin: 4px 0 0; padding-left: 18px; }
.warn { color: #9a4312; }
footer { padding: 14px 44px 22px; font-size: 11.5px; color: var(--muted);
         border-top: 1px solid var(--rule); }
@media screen and (max-width: 760px) {
  .kpis { grid-auto-flow: row; grid-template-columns: repeat(auto-fit, minmax(120px, 1fr)); }
  .grid2, dl.meta { grid-template-columns: 1fr 1fr; }
  .grid2 { grid-template-columns: 1fr; }
  main, header.cover, footer { padding-left: 18px; padding-right: 18px; }
  nav.toc ol { columns: 1; }
}
@page { size: A4; margin: 15mm 13mm 17mm;
  @bottom-right { content: "Page " counter(page) " of " counter(pages);
                  font: 8pt Helvetica, Arial, sans-serif; color: #5f6b7a; } }
@media print {
  body { background: #fff; font-size: 10pt; }
  .page { margin: 0; max-width: none; box-shadow: none; }
  header.cover { padding: 20px 24px 16px; }
  main { padding: 0 2px; }
  footer { padding: 10px 2px 0; }
  .no-print { display: none !important; }
  a { color: inherit; text-decoration: none; }
  section.sec > h2, h3 { break-after: avoid; page-break-after: avoid; }
  figure, .kpis, .callout, nav.toc, table.kv, tr { break-inside: avoid;
                                                  page-break-inside: avoid; }
  thead { display: table-header-group; }
  .scroll { overflow: visible; }
}
"""


def _esc(value) -> str:
    return html.escape(str(value), quote=True)


def _fmt(value) -> str:
    """Readable text for a setting or fact value (not yet escaped)."""
    if value is None:
        return "—"
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, numbers.Integral):
        return str(int(value))
    if isinstance(value, numbers.Real):
        v = float(value)
        if not math.isfinite(v):
            return str(v)
        return f"{v:.4g}"
    if isinstance(value, (list, tuple)):
        if not value:
            return "none"
        if all(not isinstance(v, (dict, list, tuple)) for v in value):
            return ", ".join(_fmt(v) for v in value)
    if isinstance(value, dict) and not value:
        return "none"
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, default=str)
    return str(value)


def _fmt_pvalue(p) -> str:
    if p is None:
        return "—"
    if p == 0:
        return "0"
    if p < 1e-3:
        return f"{p:.2e}"
    return f"{p:.4f}"


def _as_marks(graph) -> np.ndarray:
    """Tigramite marks for ``graph``: string marks as given, binary converted.

    A binary graph is read as :meth:`CausalResult.to_marks` reads ``cg_tig``:
    a one-way lag-0 pair is ``-->`` / ``<--``, a symmetric one ``o-o``, and a
    lagged edge ``-->``.
    Numeric (or all-numeric object) input must be 0/1 or bool, and string
    marks must follow the mark grammar; anything else raises ``ValueError``.
    """
    g = np.asarray(graph)
    if g.ndim != 3:
        raise ValueError(f"graph must be 3-D (n, n, L+1), got shape {g.shape}")
    kind, arr = _graph_array(g)
    if kind == "marks":
        _check_mark_grammar(arr)
        return arr.astype("<U3")
    return _binary_marks(arr)


def _resolve_nodes(var_names, n, c_nodes=None):
    """``(labels, c_rows)`` for an ``n``-node graph: one label per node and the
    row indices of the C nodes.

    With one name per node (or no names: ``X0``, ``X1``, ...), ``c_nodes``
    picks C rows by index or by name. With fewer names than nodes, the rows past
    ``var_names`` are the C nodes and ``c_nodes`` must declare each of them
    exactly once: an index names its row, and the strings label the remaining
    rows in order (a label that is already taken gets a ``_1``, ``_2``, ...
    suffix, as :func:`~causalts.inspection.c_node_labels` does).
    """
    if var_names is None:
        names = [f"X{k}" for k in range(n)]
    else:
        names = [str(v) for v in var_names]
    if len(names) > n:
        raise ValueError(
            f"var_names has {len(names)} names but the graph has {n} nodes"
        )
    entries = [] if c_nodes is None else list(c_nodes)
    if any(
        isinstance(c, (bool, np.bool_)) or not isinstance(c, (str, numbers.Integral))
        for c in entries
    ):
        raise ValueError(
            "c_nodes entries are row indices or names, not booleans or floats"
        )
    if len(names) == n:
        rows = set()
        for c in entries:
            if isinstance(c, numbers.Integral) and not isinstance(c, bool):
                if not 0 <= int(c) < n:
                    raise ValueError(f"c_nodes index {c} is not a row of the graph")
                rows.add(int(c))
            elif str(c) in names:
                rows.add(names.index(str(c)))
            # A name that is not a node is skipped: a result can keep its
            # c_node_names after a later stage trimmed the C rows away.
        return names, rows
    extra = list(range(len(names), n))
    if len(entries) != len(extra):
        raise ValueError(
            f"var_names has {len(names)} names but the graph has {n} nodes; "
            "pass one name per node, or declare each extra row exactly once in "
            f"c_nodes ({len(entries)} declared for {len(extra)} rows)"
        )
    ints = [
        int(c)
        for c in entries
        if isinstance(c, numbers.Integral) and not isinstance(c, bool)
    ]
    if len(set(ints)) != len(ints) or not set(ints) <= set(extra):
        raise ValueError(
            f"c_nodes indices {sorted(ints)} must be distinct rows past var_names "
            f"(rows {extra})"
        )
    given = iter(str(c) for c in entries if not isinstance(c, numbers.Integral))
    taken = set(names)
    labels = {}
    # Named rows first, so a default label never takes a name the caller chose.
    named = [r for r in extra if r not in ints]
    for row in named + [r for r in extra if r in ints]:
        if row in ints:
            k = extra.index(row)
            base = "C" if len(extra) == 1 else f"C{k + 1}"
        else:
            base = next(given)
        label, i = base, 0
        while label in taken:
            i += 1
            label = f"{base}_{i}"
        taken.add(label)
        labels[row] = label
    names.extend(labels[row] for row in extra)
    return names, set(extra)


def _pvalue(pvalue_matrix, i, j, k, symmetric):
    if pvalue_matrix is None:
        return None
    # The listed cell's own value; an unoriented lag-0 pair falls back to its
    # mirror cell when only that one was recorded.
    cells = [(i, j, k)] + ([(j, i, k)] if symmetric else [])
    for c in cells:
        try:
            v = float(pvalue_matrix[c])
        except (IndexError, TypeError, ValueError):
            continue
        if math.isfinite(v):
            return v
    return None


def report_edges(
    graph, var_names=None, pvalue_matrix=None, lag_array=None, c_nodes=None
):
    """One record per adjacency of ``graph``, as the report's edge table lists it.

    Parameters
    ----------
    graph : array-like, shape (n, n, L+1)
        Binary ``[cause, effect, lag]`` graph or tigramite marks.
    var_names : list of str, optional
        One name per node (default ``X0``, ``X1``, ...). With fewer names,
        the extra rows must be declared in ``c_nodes``; otherwise a
        different count raises ``ValueError``.
    pvalue_matrix : array-like, optional
        P-values on the same cells; non-finite entries read as missing.
    lag_array : sequence of int, optional
        The lag each slot of the last axis stands for (``[0] + lag_list``).
    c_nodes : sequence of int or str, optional
        The C-node rows past ``var_names``, each declared once (an index, or
        a name that labels the next undeclared row), e.g.
        ``res.c_node_names`` with ``res.to_marks()`` and ``res.var_names``.

    Returns
    -------
    list of dict
        ``{"source", "target", "lag", "mark", "pvalue"}``, ordered by lag,
        then source, then target. A lag-0 adjacency is listed once: a
        ``<--`` cell is listed from its other end, a symmetric mark (``o-o``,
        ``x-x``, ``<->``) from its first variable.
    """
    marks = _as_marks(graph)
    names, _ = _resolve_nodes(var_names, marks.shape[0], c_nodes)
    pv = None if pvalue_matrix is None else np.asarray(pvalue_matrix, dtype=float)
    rows = []
    for i, j, k in zip(*np.nonzero(marks != "")):
        m = str(marks[i, j, k])
        sym = m in _SYMMETRIC
        if k == 0 and i != j:
            # One row per lag-0 pair, whatever its marks (o-x / x-o, ---, ...):
            # prefer the cell without an arrowhead at its source, else the
            # first variable's; a lone '<..' cell is read from its other end.
            mirror = str(marks[j, i, 0])
            if mirror:
                if m.startswith("<") != mirror.startswith("<"):
                    if m.startswith("<"):
                        continue
                elif i > j:
                    continue
            elif m.startswith("<"):
                i, j, m = j, i, _reverse_mark(m)
            sym = True  # the p-value may sit in either cell
        lag = int(lag_array[k]) if lag_array is not None else int(k)
        rows.append(
            {
                "source": names[i],
                "target": names[j],
                "lag": lag,
                "mark": m,
                "pvalue": _pvalue(pv, i, j, k, sym and k == 0),
            }
        )
    order = {n: idx for idx, n in enumerate(names)}
    rows.sort(key=lambda r: (r["lag"], order[r["source"]], order[r["target"]]))
    return rows


def _pvalue_source(result):
    """The p-values a result records and the level they were compared with.

    Returns ``(pvalue_matrix, alpha)``, either may be ``None``:

    - ``pvalue_matrix`` (CDNOTS family, CEDAR) or tigramite's ``p_matrix``;
      ``alpha`` is CEDAR's ``alpha_cond1`` (its matrix holds the Cond1
      p-values) or else the result's ``alpha``. CEDAR's placeholder 1.0
      cells are returned as NaN (see ``_cedar_pvalues``). Tigramite writes 1.0 in the
      cells its run never considered (outside ``searched_mask``: ``tau_min``,
      ``link_assumptions``); they are returned as NaN (untested).
    - REAP's ``edge_pvalue`` (a ``GraceResult`` with ``refine="shrink"``),
      compared with ``shrink_alpha``. Its lag-0 cells are 1.0 because the
      shrink does not test lag 0, and so are the cells the run never
      considered (outside ``searched_mask``) and the ones outside the final
      shrink candidates (``skeleton``); all are returned as NaN (untested,
      see ``_reap_pvalues``).
    """
    pv = getattr(result, "pvalue_matrix", None)
    if pv is not None and getattr(result, "alpha_cond1", None) is not None:
        pv = _cedar_pvalues(
            pv, getattr(result, "cg_tig", None), getattr(result, "searched_mask", None)
        )
    if pv is None and getattr(result, "p_matrix", None) is not None:
        pv = _mask_unsearched(result.p_matrix, getattr(result, "searched_mask", None))
    if pv is None and getattr(result, "edge_pvalue", None) is not None:
        pv = _reap_pvalues(
            result.edge_pvalue,
            getattr(result, "searched_mask", None),
            getattr(result, "skeleton", None),
        )
    return pv, _threshold_of(result)[1]


def _result_alpha(result):
    """The run's significance level: ``result.alpha``, else tigramite's.

    A tigramite result keeps it in ``info``: ``alpha_level`` (the level PCMCI
    tests at), else ``pc_alpha``.
    """
    alpha = getattr(result, "alpha", None)
    if alpha is None:
        info = getattr(result, "info", None) or {}
        alpha = info.get("alpha_level")
        if alpha is None:
            alpha = info.get("pc_alpha")
    return alpha


def _threshold_of(result):
    """``(settings key, value)`` of the level the recorded p-values are cut at.

    ``"alpha_cond1"`` for CEDAR (its matrix holds the Cond1 p-values),
    ``"shrink_alpha"`` for REAP's ``edge_pvalue``, else ``"alpha"``
    (``_result_alpha``).
    """
    has_pv = (
        getattr(result, "pvalue_matrix", None) is not None
        or getattr(result, "p_matrix", None) is not None
    )
    if has_pv and getattr(result, "alpha_cond1", None) is not None:
        return "alpha_cond1", result.alpha_cond1
    if not has_pv and getattr(result, "edge_pvalue", None) is not None:
        return "shrink_alpha", getattr(result, "shrink_alpha", None)
    return "alpha", _result_alpha(result)


def _ci_test_of(result):
    """The CI test a result records: ``ci_test`` (a name, or its class name),
    else a tigramite result's ``info["ci_test"]["name"]``; ``None`` if neither."""
    ci = getattr(result, "ci_test", None)
    if ci is None:
        info = getattr(result, "info", None)
        rec = info.get("ci_test") if isinstance(info, dict) else None
        ci = rec.get("name") if isinstance(rec, dict) else rec
    if ci is not None and not isinstance(ci, str):
        ci = type(ci).__name__
    return ci


def _c_preset_of(result):
    """The C preset a result records: ``c_preset``, else the one its
    ``c_node_names`` identify exactly (CDNOTS's ``_c_preset``); ``None`` if
    neither (CEDAR labels a custom ``c_array`` like a preset, so it is not
    inferred there)."""
    preset = getattr(result, "c_preset", None)
    if preset is None and callable(getattr(result, "_c_preset", None)):
        try:
            preset = result._c_preset()
        except Exception:
            preset = None
    return preset


def _report_settings(result, lag_array, settings=None):
    """``(settings, threshold)`` for :meth:`CausalResult.report`: what the
    result records, overridden by ``settings``, and the level the p-value
    histogram draws its line at."""
    found = {
        "algorithm": getattr(result, "algorithm", None)
        or getattr(result, "method", None),
        "ci_test": _ci_test_of(result),
        "alpha": _result_alpha(result),
        "max_lag": max(lag_array) if lag_array else result._max_lag(),
        "c_preset": _c_preset_of(result),
        "include_C": getattr(result, "include_C", None),
        "runtime_seconds": getattr(result, "runtime", None),
    }
    if lag_array is not None:
        found["lag_list"] = list(lag_array[1:])
    for extra in ("alpha_cond1", "alpha_cond2", "shrink_alpha"):
        if getattr(result, extra, None) is not None:
            found[extra] = getattr(result, extra)
    if found["alpha"] is None and "alpha_cond1" in found:
        found["alpha"] = "not used (CEDAR: alpha_cond1, alpha_cond2)"
    found.update(settings or {})
    # The histogram's cutoff, after the overrides, so it matches the table.
    key, line = _threshold_of(result)
    if settings and key in settings:
        line = settings[key]
    return found, line


def _reap_pvalues(edge_pvalue, searched_mask=None, candidates=None):
    """REAP's ``edge_pvalue`` with untested cells set to NaN.

    ``edge_pvalue`` holds 1.0 in the lag-0 cells (the shrink does not test lag
    0), outside ``searched_mask`` (never considered, see
    ``GraceResult.searched_mask``) and outside ``candidates``, the final
    skeleton the shrink refined (``GraceResult.skeleton``): a pair the grow
    rounds tested but did not add is searched yet has no shrink p-value. All
    of these are set to NaN. Candidates whose test was undefined still hold
    1.0.
    """
    pv = _mask_unsearched(edge_pvalue, searched_mask)
    if candidates is not None and np.shape(candidates) == pv.shape:
        pv[np.asarray(candidates) == 0] = np.nan
    if pv.ndim == 3:
        pv[:, :, 0] = np.nan
    return pv


def _cedar_pvalues(pvalue_matrix, graph=None, searched_mask=None):
    """CEDAR's ``pvalue_matrix`` with the cells it holds no p-value for set to NaN.

    CEDAR starts from a matrix of 1.0 and writes a p-value only for the edges
    it keeps (and the ones MCI pruning removes). So a cell outside
    ``searched_mask`` (never considered) and a cell without an edge in
    ``graph`` that still holds exactly 1.0 (a placeholder, not a test result)
    read as untested.
    """
    pv = _mask_unsearched(pvalue_matrix, searched_mask)
    if graph is not None and np.shape(graph) == pv.shape:
        g = np.asarray(graph)
        # A "<--" cell is the other end's arrow seen from here, not an edge.
        no_edge = np.isin(g, ["", "<--"]) if g.dtype.kind in "US" else g == 0
        pv[no_edge & (pv == 1.0)] = np.nan
    return pv


def _mask_unsearched(pvalue_matrix, searched_mask=None):
    """A float copy of ``pvalue_matrix`` with the cells outside ``searched_mask``
    (never considered by the run) set to NaN. Unchanged without a mask of the
    same shape."""
    pv = np.array(pvalue_matrix, dtype=float, copy=True)
    if searched_mask is not None and np.shape(searched_mask) == pv.shape:
        pv[~np.asarray(searched_mask, dtype=bool)] = np.nan
    return pv


def _png(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _close(fig):
    try:
        import matplotlib.pyplot as plt

        plt.close(fig)
    except Exception:  # pragma: no cover - a figure outside pyplot
        pass


def _pvalue_figure(pvalue_matrix, marks, alpha=None):
    """Log-x histogram of the finite p-values: kept adjacencies vs the rest.

    Returns ``None`` when there is no finite p-value off the lag-0 diagonal.
    """
    from matplotlib.figure import Figure

    pv = np.asarray(pvalue_matrix, dtype=float)
    if pv.ndim != 3 or pv.shape[:2] != marks.shape[:2]:
        return None
    L = min(pv.shape[2], marks.shape[2])
    pv = np.array(pv[:, :, :L], copy=True)
    kept = marks[:, :, :L] != ""
    # A lag-0 pair is one adjacency, as in the edge table: count it once, in
    # its i < j cell, with the mirror cell's p-value when only that one holds
    # one, and as kept when either cell has a mark.
    p0 = pv[:, :, 0]
    pv[:, :, 0] = np.where(np.isfinite(p0), p0, p0.T)
    kept[:, :, 0] |= kept[:, :, 0].T
    valid = np.isfinite(pv)
    valid[:, :, 0] &= np.triu(np.ones(pv.shape[:2], dtype=bool), k=1)
    if not valid.any():
        return None
    p_kept = pv[valid & kept]
    p_rest = pv[valid & ~kept]
    all_p = np.concatenate([p_kept, p_rest])
    positive = all_p[all_p > 0]
    floor = 10.0 ** np.floor(np.log10(positive.min())) if positive.size else 1e-16
    if isinstance(alpha, numbers.Real) and 0 < float(alpha) < 1:
        # keep the threshold line inside the axis
        floor = min(floor, 10.0 ** np.floor(np.log10(float(alpha))))
    floor = min(max(floor, 1e-300), 1e-3)
    bins = np.logspace(np.log10(floor), 0, 31)

    fig = Figure(figsize=(7, 3.6))
    ax = fig.subplots()
    ax.hist(
        np.clip(p_rest, floor, 1),
        bins=bins,
        color="#9e9e9e",
        alpha=0.6,
        label=f"no edge kept (n={p_rest.size})",
        edgecolor="white",
    )
    ax.hist(
        np.clip(p_kept, floor, 1),
        bins=bins,
        color="#1f77b4",
        alpha=0.75,
        label=f"edge kept (n={p_kept.size})",
        edgecolor="white",
    )
    ax.set_xscale("log")
    ax.set_xlim(floor, 1)
    if isinstance(alpha, numbers.Real) and 0 < float(alpha) < 1:
        ax.axvline(float(alpha), color="#c62828", linestyle="--", linewidth=1.3)
        ax.text(
            float(alpha),
            ax.get_ylim()[1] * 0.97,
            f"alpha={float(alpha):g} ",
            color="#c62828",
            ha="right",
            va="top",
            fontsize=9,
        )
    ax.set_xlabel("recorded p-value (log scale; 0 shown at the left edge)")
    ax.set_ylabel("cells")
    ax.set_title("Recorded p-values per (cause, effect, lag) cell")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    return fig


def _kv_table(rows, missing=None) -> str:
    out = ["<table class='rpt kv'><tbody>"]
    for k, v in rows:
        if v is _GROUP:
            out.append(f"<tr class='grp'><th colspan='2'>{_esc(k)}</th></tr>")
            continue
        text = missing if v is None and missing is not None else _fmt(v)
        out.append(f"<tr><th>{_esc(k)}</th><td>{_esc(text)}</td></tr>")
    out.append("</tbody></table>")
    return "\n".join(out)


def _kv_columns(rows, missing=None, min_split=7) -> str:
    """A key/value table, split over two columns when it is long."""
    rows = list(rows)
    if len(rows) < min_split:
        return _kv_table(rows, missing)
    half = (len(rows) + 1) // 2
    return (
        "<div class='grid2'><div>"
        + _kv_table(rows[:half], missing)
        + "</div><div>"
        + _kv_table(rows[half:], missing)
        + "</div></div>"
    )


def _figure(png, alt, number, caption) -> str:
    return (
        "<figure class='fig'>"
        f"<img class='rpt' alt='{_esc(alt)}' src='data:image/png;base64,{png}'>"
        f"<figcaption><strong>Figure {number}.</strong> {caption}</figcaption></figure>"
    )


def _flatten(d, prefix=""):
    for k, v in d.items():
        key = f"{prefix}{k}"
        if (
            isinstance(v, dict)
            and v
            and all(not isinstance(x, dict) for x in v.values())
        ):
            if key.endswith("missing_by_col"):
                yield key, ", ".join(f"{c}: {f:.1%}" for c, f in v.items())
                continue
            yield from _flatten(v, key + ".")
        elif isinstance(v, dict) and v:
            yield from _flatten(v, key + ".")
        else:
            yield key, v


_GROUP = object()  # a _kv_table row value: the label is a group heading

# inspect_df field -> label, per table. Fields not listed get _pretty_key.
_DATA_LABELS = {
    "n_rows": "Rows",
    "n_vars": "Variables",
    "missing_by_col": "Missing values by column",
    "constant_cols": "Constant columns",
    "discrete_cols": "Discrete columns",
}
_FACT_GROUPS = {
    "linearity": "Linearity",
    "stationarity": "Stationarity",
    "latent_factor": "Latent-factor structure",
    "variance_dependence": "Variance dependence",
}
_FACT_LABELS = {
    "suggested_max_lag": "Suggested max lag",
    "linearity.fraction_nonlinear": "Share of pairs flagged nonlinear (RESET)",
    "linearity.is_nonlinear": "Nonlinear",
    "linearity.n_tested": "Pairs tested",
    "linearity.global_pvalue": "Global nonlinearity test p-value",
    "linearity.strongest": "Most significant nonlinear pair",
    "linearity.max_lag": "Highest lag tested",
    "linearity.control_lag": "Lags of linear past controlled for",
    "stationarity.fraction_nonstationary": "Share of columns nonstationary",
    "stationarity.nonstationary_cols": "Nonstationary columns",
    "stationarity.form": "Trend form",
    "latent_factor.detected": "Detected",
    "latent_factor.spectral_ratio": "Top-2 eigenvalue share",
    "latent_factor.tau": "Detection threshold",
    "variance_dependence.detected": "Detected",
    "variance_dependence.n_pairs": "Pairs flagged",
    "variance_dependence.pairs": "Flagged pairs (up to 5)",
    "variance_dependence.reason": "Why not checked",
}
_REC_LABELS = {
    "algorithm": "Recommended algorithm",
    "ci_test": "Recommended CI test",
    "refine": "Recommended refinement",
    "refine_params.contemporaneous": "Refinement re-adds lag-0 edges",
    "include_C": "Recommended include_C",
    "c_preset": "Recommended C preset",
    "max_lag": "Recommended max lag",
    "params": "Recommended parameters",
    "rationale": "Rationale",
}


def _pretty_key(key) -> str:
    """``a.b_c_pvalue`` -> ``B c p-value``: the last part, in words."""
    words = str(key).rsplit(".", 1)[-1].replace("_", " ").replace("pvalue", "p-value")
    return words[:1].upper() + words[1:]


def _health_value(key, v):
    if isinstance(v, (bool, np.bool_)):
        return "Yes" if v else "No"
    if v is None and str(key).endswith(".detected"):
        return "not checked"  # None means the check did not run, not "no"
    return v


def _health_rows(d, labels, prefix=""):
    """``(label, value)`` rows of an ``inspect_df`` block, flattened."""
    return [
        (labels.get(k, _pretty_key(k)), _health_value(k, v))
        for k, v in _flatten(d, prefix)
        # A check that ran has no reason it did not run.
        if not (str(k).endswith(".reason") and v is None)
    ]


def _fact_rows(facts):
    """Top-level facts first, then each fact group under its heading."""
    rows = _health_rows(
        {k: v for k, v in facts.items() if not isinstance(v, dict)}, _FACT_LABELS
    )
    for k, v in facts.items():
        if isinstance(v, dict) and v:
            rows.append((_FACT_GROUPS.get(k, _pretty_key(k)), _GROUP))
            rows += _health_rows(v, _FACT_LABELS, prefix=f"{k}.")
    return rows


def _data_health_html(df, max_lag=None) -> str:
    from .inspection import inspect_df

    try:
        rep = inspect_df(df, max_lag=max_lag)
    except Exception as e:  # report what failed rather than no report
        return (
            "<p class='warn'>The data-health inspection failed: "
            f"{_esc(type(e).__name__)}: {_esc(e)}</p>"
        )
    data = dict(rep.get("data", {}))
    data.pop("var_names", None)
    parts = [
        "<div class='grid2'><div><h3>Data</h3>",
        _kv_table(_health_rows(data, _DATA_LABELS)),
        "</div><div><h3>Facts</h3>",
        _kv_table(_fact_rows(rep.get("facts", {}))),
        "</div></div>",
    ]
    rec = dict(rep.get("recommendation", {}))
    if rec:
        parts += [
            "<h3>Recommended configuration</h3>",
            "<p class='note'>What <code>inspect</code> would suggest for these "
            "data; the run above may have used other settings.</p>",
            _kv_columns(_health_rows(rec, _REC_LABELS)),
        ]
    if rep.get("cost_class") is not None:
        parts.append(f"<p>Cost class: <b>{_esc(rep['cost_class'])}</b></p>")
    warns = rep.get("warnings") or []
    if warns:
        parts.append("<div class='callout warnbox'><h3>Warnings</h3><ul>")
        parts += [f"<li>{_esc(w)}</li>" for w in warns]
        parts.append("</ul></div>")
    return "\n".join(parts)


def _index_span(df) -> str:
    """``first … last, n rows`` of the index (a time span for a dated index)."""
    n = len(df)
    if n == 0:
        return "0 rows"
    first, last = df.index[0], df.index[-1]
    return f"{_fmt(first)} … {_fmt(last)}, {n} rows"


def _data_summary_html(df, preview=False) -> str:
    """The index span and ``describe()`` per variable; with ``preview``, the
    first and last 5 rows as pandas prints them (columns truncated past 12).

    ``describe`` is aggregates only, so the default report holds no raw rows;
    the preview does.
    """
    import pandas as pd

    parts = [f"<p class='note'>Index: {_esc(_index_span(df))}</p>"]
    num = df.select_dtypes("number")
    if num.shape[1]:
        stats = num.describe().T
        stats["count"] = stats["count"].astype(int)
        parts.append(
            stats.to_html(
                classes="rpt data",
                float_format=lambda v: f"{v:.4g}",
                border=0,
                escape=True,
            )
        )
    other = [c for c in df.columns if c not in num.columns]
    if other:
        parts.append(
            "<p class='note'>Not summarised (not numeric): "
            f"{_esc(', '.join(map(str, other)))}</p>"
        )
    if preview:
        with pd.option_context("display.precision", 4):
            table = df.to_html(
                classes="rpt data",
                max_rows=10,
                max_cols=12,
                show_dimensions=True,
                border=0,
                escape=True,
            )
        parts += [
            "<h3>First and last rows</h3>",
            f"<div class='scroll'>{table}</div>",
        ]
    return "\n".join(parts)


def _edge_table_html(rows) -> str:
    if not rows:
        return "<p>The graph has no edges.</p>"
    out = [
        "<table class='rpt edges'>",
        "<thead><tr><th class='num'>#</th><th>source</th><th>target</th>"
        "<th class='num'>lag</th><th>mark</th><th class='num'>p-value</th>"
        "</tr></thead><tbody>",
    ]
    for n, r in enumerate(rows, 1):
        out.append(
            "<tr>"
            f"<td class='num'>{n}</td>"
            f"<td>{_esc(r['source'])}</td>"
            f"<td>{_esc(r['target'])}</td>"
            f"<td class='num'>{_esc(r['lag'])}</td>"
            f"<td><code>{_esc(r['mark'])}</code></td>"
            f"<td class='num'>{_esc(_fmt_pvalue(r['pvalue']))}</td>"
            "</tr>"
        )
    out.append("</tbody></table>")
    return "\n".join(out)


def _viewer_js(interactive):
    """The ``js_source`` the embedded viewer uses, or ``None`` for no viewer.

    ``"offline"`` / ``True`` resolve to the cached pinned Cytoscape.js file
    (downloaded once), which is inlined; there is no fallback to the CDN.
    """
    if interactive is None or interactive is False:
        return None
    if interactive is True or (
        isinstance(interactive, str) and interactive == "offline"
    ):
        from .plotting.interactive import CYTOSCAPE_CDN, fetch_cytoscape

        try:
            return fetch_cytoscape()
        except RuntimeError as e:
            raise RuntimeError(
                f"interactive='offline' inlines Cytoscape.js, which is not "
                f"cached and could not be downloaded ({e.__cause__ or e}). "
                f"Download {CYTOSCAPE_CDN} yourself and pass its path as "
                "interactive='path/to/cytoscape.min.js' (CLI: "
                "--report-interactive path/to/cytoscape.min.js), or use "
                "interactive='cdn' to load it from the CDN when the page is "
                "opened."
            ) from e
    if isinstance(interactive, str) and interactive == "cdn":
        return "cdn"
    if isinstance(interactive, (str, os.PathLike)):
        src = os.fspath(interactive)
        if os.path.isfile(src):
            return src
        raise FileNotFoundError(
            f"interactive={src!r} is neither 'offline', 'cdn' nor an existing "
            "file (a local copy of cytoscape.min.js)"
        )
    raise TypeError(
        "interactive must be False, True, 'offline', 'cdn' or the path of a "
        f"local cytoscape.min.js, got {interactive!r}"
    )


def _default_viewer(marks, names, c_idx, lag_array, pvalue_matrix, title):
    """:func:`plot_interactive` of the report's graph, names and p-values."""
    from .plotting.interactive import plot_interactive

    stats = None
    if pvalue_matrix is not None and np.shape(pvalue_matrix) == marks.shape:
        stats = {"p-value": (np.asarray(pvalue_matrix, dtype=float), "pvalue")}
    return plot_interactive(
        marks,
        var_names=names,
        edge_stats=stats,
        c_nodes=sorted(c_idx),
        lag_array=None if lag_array is None else [int(v) for v in lag_array],
        title=title,
    )


def write_report(
    path,
    graph,
    var_names=None,
    *,
    pvalue_matrix=None,
    settings=None,
    df=None,
    title=None,
    lag_array=None,
    figure=None,
    alpha=None,
    c_nodes=None,
    interactive=False,
    viewer=None,
    preview=False,
):
    """Write a one-file HTML report of a discovery run.

    Parameters
    ----------
    path : str or path-like
        Output file (overwritten).
    graph : array-like, shape (n, n, L+1)
        The discovered graph, binary ``[cause, effect, lag]`` or tigramite marks.
    var_names : list of str, optional
        Node names (default ``X0``, ``X1``, ...). Fewer names than nodes
        only when ``c_nodes`` declares C nodes: the rows past them then get
        C labels (``c_nodes``' names where given). Otherwise the count must
        match, or ``ValueError`` is raised.
    pvalue_matrix : array-like, optional
        P-values on the graph's cells. Adds a p-value column and a histogram.
    settings : dict, optional
        Run settings. ``algorithm``, ``ci_test``, ``alpha``, ``max_lag``,
        ``lag_list``, ``c_preset``, ``include_C``, ``causalts_version`` and
        ``runtime_seconds`` are listed first (``not recorded`` when missing);
        other keys follow as given.
    df : pandas.DataFrame, optional
        The data the run used. Adds a data summary (the index span and
        ``describe()`` per numeric column: aggregates only, no raw rows) and
        the data-health facts of :func:`~causalts.inspection.inspect_df`.
    title : str, optional
        Page title (default ``"Causal discovery report"``).
    lag_array : sequence of int, optional
        The lag each slot of the last axis stands for (``[0] + lag_list``).
    figure : matplotlib.figure.Figure, optional
        The graph figure; drawn with
        :func:`~causalts.plotting.plot_graph` when not given. Closed after
        embedding.
    alpha : float, optional
        Where the p-value histogram draws its threshold line: the level the
        recorded p-values were compared with (CEDAR's ``alpha_cond1``, REAP's
        ``shrink_alpha``). Defaults to ``settings["alpha"]``.
    c_nodes : list of str or int, optional
        The C (nonstationarity) nodes: filled with the theme's ``c_node``
        colour in the drawn figure and shown as C nodes in the viewer. With
        one name per node, by name or row index; with fewer names, the rows
        past ``var_names``, each declared once (see :func:`report_edges`).
        Default: none.
    interactive : bool, str or path-like, default False
        Also embed the interactive viewer of
        :func:`~causalts.plotting.interactive.plot_interactive` (the static
        figure stays, for printing). ``False``: no viewer, no JavaScript.
        ``True`` or ``"offline"``: Cytoscape.js is inlined, so the report
        stays one file that needs no network when opened; the pinned build is
        downloaded once and cached (see
        :func:`~causalts.plotting.interactive.fetch_cytoscape`). ``"cdn"``:
        the page loads Cytoscape.js from the pinned CDN build when opened. A
        path to a local ``cytoscape.min.js``: that file is inlined.
    viewer : InteractiveGraph, optional
        The viewer to embed when ``interactive`` is set; built from ``graph``,
        the names, ``c_nodes``, ``lag_array`` and ``pvalue_matrix`` when not
        given. Its own ``js_source`` is ignored: ``interactive`` decides.
    preview : bool, default False
        With ``df``, also show its first and last 5 rows as pandas prints
        them (columns truncated past 12). Off by default: the preview puts
        raw values in a file meant for sharing.

    Returns
    -------
    str
        ``path`` as a string.

    Raises
    ------
    RuntimeError
        ``interactive="offline"`` (or ``True``) when Cytoscape.js is neither
        cached nor downloadable; the message says how to pass a local copy.
        Nothing is written then.
    """
    from . import __version__

    # First, so a missing library fails before anything is drawn or written.
    js = _viewer_js(interactive)
    marks = _as_marks(graph)
    names, c_idx = _resolve_nodes(var_names, marks.shape[0], c_nodes)
    settings = dict(settings or {})
    settings.setdefault("causalts_version", __version__)
    title = title or "Causal discovery report"
    rows = report_edges(marks, names, pvalue_matrix, lag_array)

    sections = []  # (anchor, heading, html, printable)

    def add(anchor, heading, parts, printable=True):
        sections.append((anchor, heading, "\n".join(parts), printable))

    figures = []  # figure numbers in page order

    def add_fig(png, alt, caption):
        figures.append(alt)
        return _figure(png, alt, len(figures), caption)

    # Settings
    known = [k for k, _ in _SETTING_LABELS]
    # lag_list is only shown for a run that used one (contiguous lags otherwise).
    srows = [
        (label, settings.get(k))
        for k, label in _SETTING_LABELS
        if not (k == "lag_list" and settings.get(k) is None)
    ]
    srows += [(k, v) for k, v in settings.items() if k not in known]
    srows += [
        ("Nodes in graph", marks.shape[0]),
        ("Edges (adjacencies listed below)", len(rows)),
    ]
    add("settings", "Run settings", [_kv_columns(srows, missing="not recorded")])

    # Data
    if df is not None:
        ml = settings.get("max_lag")
        ml = int(ml) if isinstance(ml, numbers.Integral) and ml >= 0 else None
        add("data-summary", "Data summary", [_data_summary_html(df, preview=preview)])
        add("data-health", "Data health", [_data_health_html(df, ml)])

    # Graph figure
    legend = (
        "Marks: <code>--&gt;</code> directed, <code>o-o</code> unoriented, "
        "<code>x-x</code> conflicting, <code>&lt;-&gt;</code> latent common "
        "cause, <code>o-&gt;</code> possible cause."
    )
    part = []
    fig = figure
    try:
        if fig is None:
            from .plotting._core import plot_graph

            kw = {} if lag_array is None else {"lag_array": np.asarray(lag_array)}
            if c_idx:
                from .plotting._theme import theme_color

                # As CausalResult.plot fills the C nodes.
                fill = theme_color(None, "c_node")
                kw["special_nodes"] = {(names[i], 0): fill for i in sorted(c_idx)}
            drawn = plot_graph(marks, var_names=names, **kw)
            fig = drawn[0] if isinstance(drawn, tuple) else drawn
        part.append(
            add_fig(_png(fig), "Discovered graph", "Discovered graph. " + legend)
        )
    except Exception as e:  # keep the rest of the report
        part.append(
            "<p class='warn'>The graph figure could not be drawn: "
            f"{_esc(type(e).__name__)}: {_esc(e)}</p>"
        )
        part.append(f"<p class='note'>{legend}</p>")
    finally:
        if fig is not None:
            _close(fig)
    add("graph", "Graph", part)

    # Interactive viewer (screen only: the static figure is the printed one)
    if js is not None:
        try:
            if viewer is None:
                viewer = _default_viewer(
                    marks, names, c_idx, lag_array, pvalue_matrix, title
                )
            part = [
                viewer._fragment(js),
                "<p class='note'>Drag, zoom, hover an edge for its marks and "
                "statistics; the static figure above is the printable "
                "version.</p>",
            ]
        except Exception as e:  # keep the rest of the report
            part = [
                "<p class='warn'>The interactive viewer could not be built: "
                f"{_esc(type(e).__name__)}: {_esc(e)}</p>"
            ]
        add("interactive", "Interactive graph", part, printable=False)

    # Edge table
    part = [_edge_table_html(rows)]
    if rows:
        part.append(
            "<p class='note'>One row per adjacency: <code>source(t-lag) "
            "mark target(t)</code>. A lag-0 pair is listed once.</p>"
        )
    add("edges", "Edges", part)

    # P-values
    if pvalue_matrix is not None:
        part = []
        try:
            line = settings.get("alpha") if alpha is None else alpha
            pfig = _pvalue_figure(pvalue_matrix, marks, line)
        except Exception as e:
            pfig = None
            part.append(
                "<p class='warn'>The p-value plot could not be drawn: "
                f"{_esc(type(e).__name__)}: {_esc(e)}</p>"
            )
        if pfig is not None:
            part.append(
                add_fig(
                    _png(pfig),
                    "P-value histogram",
                    "Recorded p-values per (cause, effect, lag) cell. What "
                    "that value is depends on the algorithm: CDNOTS, for one, "
                    "keeps the largest p-value over the conditioning sets it "
                    "tried, so a kept edge sits at or below alpha and an edge "
                    "the skeleton removed sits above it; a non-edge below "
                    "alpha was removed by a later step (lag check, "
                    "orientation, MCI). Kept edges close to alpha are the "
                    "ones most sensitive to its choice.",
                )
            )
        elif not part:
            part.append("<p>No finite p-values were recorded.</p>")
        add("pvalues", "P-value diagnostics", part)

    # Cover, headline figures, summary line, contents
    generated = datetime.now().isoformat(timespec="seconds").replace("T", " ")
    alg, cit = settings.get("algorithm"), settings.get("ci_test")
    sub = " · ".join(_esc(_fmt(v)) for v in (alg, cit) if v is not None)
    meta = [
        ("Generated", generated),
        ("Algorithm", alg),
        ("CI test", cit),
        ("causalts", settings["causalts_version"]),
    ]
    cover = (
        "<header class='cover'><div class='kicker'>Causal discovery</div>"
        f"<h1>{_esc(title)}</h1>"
        + (f"<div class='sub'>{sub}</div>" if sub else "")
        + "<dl class='meta'>"
        + "".join(
            f"<div><dt>{_esc(k)}</dt>"
            f"<dd>{_esc('not recorded' if v is None else _fmt(v))}</dd></div>"
            for k, v in meta
        )
        + "</dl></header>"
    )

    n_vars = marks.shape[0] - len(c_idx)
    marks_seen = {}
    for r in rows:
        marks_seen[r["mark"]] = marks_seen.get(r["mark"], 0) + 1
    directed = marks_seen.get("-->", 0)
    max_lag = settings.get("max_lag")
    if max_lag is None:
        max_lag = (
            max(int(v) for v in lag_array)
            if lag_array is not None
            else marks.shape[2] - 1
        )
    kpis = [("Variables", n_vars)]
    if c_idx:
        kpis.append(("C nodes", len(c_idx)))
    if df is not None:
        kpis.append(("Observations", len(df)))
    kpis += [
        ("Adjacencies", len(rows)),
        ("Directed", directed),
        ("Not oriented", len(rows) - directed),
        ("Max lag", max_lag),
    ]
    kpi_html = (
        "<div class='kpis'>"
        + "".join(
            f"<div class='kpi'><div class='v'>{_esc(_fmt(v))}</div>"
            f"<div class='l'>{_esc(k)}</div></div>"
            for k, v in kpis
        )
        + "</div>"
    )

    kinds = {
        "-->": "directed",
        "o-o": "unoriented",
        "o->": "partially oriented",
        "<->": "latent common cause",
        "x-x": "conflicting",
    }
    split = [f"{marks_seen[m]} {kinds[m]}" for m in kinds if marks_seen.get(m)]
    other = len(rows) - sum(marks_seen.get(m, 0) for m in kinds)
    if other:
        split.append(f"{other} other")
    who = _esc(_fmt(alg)) if alg is not None else "The run"
    lead = (
        f"{who} found <strong>{len(rows)}</strong> "
        f"adjacenc{'y' if len(rows) == 1 else 'ies'} among {n_vars} "
        f"variable{'' if n_vars == 1 else 's'}"
        + (f" and {len(c_idx)} C node{'' if len(c_idx) == 1 else 's'}" if c_idx else "")
        + (f": {_esc(', '.join(split))}." if split else ".")
    )

    toc = (
        "<nav class='toc'><div class='h'>Contents</div><ol>"
        + "".join(
            "<li"
            + ("" if pr else " class='no-print'")
            + ">"
            + f"<a href='#s-{a}'>{_esc(h)}</a></li>"
            for a, h, _, pr in sections
        )
        + "</ol></nav>"
    )
    body = [kpi_html, f"<p class='lead'>{lead}</p>", toc]
    for a, h, sec_html, pr in sections:
        cls = "sec" if pr else "sec no-print"
        body.append(
            f"<section class='{cls}' id='s-{a}'><h2>{_esc(h)}</h2>\n{sec_html}</section>"
        )

    if js == "cdn":
        footer = (
            "Report written by <code>causalts.report.write_report</code>; its "
            "interactive viewer loads Cytoscape.js from the CDN when opened."
        )
    else:
        footer = (
            "Self-contained report written by "
            "<code>causalts.report.write_report</code>."
        )
    footer += f" Generated {_esc(generated)} by causalts {_esc(settings['causalts_version'])}."
    doc = (
        "<!DOCTYPE html>\n<html lang='en'>\n<head>\n<meta charset='utf-8'>\n"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>\n"
        f"<title>{_esc(title)}</title>\n<style>{_CSS}</style>\n</head>\n<body>\n"
        f"<div class='page'>\n{cover}\n<main>\n"
        + "\n".join(body)
        + f"\n</main>\n<footer>{footer}</footer>\n</div>\n</body>\n</html>\n"
    )
    path = str(path)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(doc)
    return path
