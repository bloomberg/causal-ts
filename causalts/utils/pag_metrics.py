# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Score a PAG *as a PAG*, endpoint by endpoint.

:func:`~causalts.utils.helpers.evaluate_graph` compares binary adjacency
matrices, which is the right thing for a DAG and the wrong thing for a PAG: it
cannot see the difference between ``X --> Y`` ("X causes Y") and ``X <-> Y``
("something unmeasured drives both, and there is no direct edge"), because the
binary rendering drops the second one entirely. Scoring PAG output that way
measures everything except the part that makes it a PAG.

A PAG's content lives in its **endpoint marks**. Each edge has two ends, and
each end is one of:

===========  ======  =======================================================
mark         symbol  meaning at that end
===========  ======  =======================================================
tail         ``-``   this endpoint is an ancestor of the other
arrowhead    ``<``   / ``>``   this endpoint is *not* an ancestor of the other
circle       ``o``   undetermined -- both are consistent with the data
conflict     ``x``   the orientation rules disagreed
===========  ======  =======================================================

So the informative metrics are arrowhead and tail precision/recall (Colombo &
Maathuis's convention), plus how much was left as circles -- a method that
resolves nothing scores no false arrowheads, and that should be visible rather
than flattering.

.. warning::

   **Ground truth must be a PAG, not a DAG, when latents are present.**
   Projecting a DGP's full DAG (latents included) to the true MAG/PAG over the
   observed variables is *not implemented here*. Pass a binary DAG as truth and
   a correct ``<->`` counts as an error, because the DAG has no way to express
   it. That penalises exactly the behaviour the PAG path exists for, so treat
   binary-truth numbers as a lower bound.
"""

from __future__ import annotations

import numpy as np

#: Endpoint symbol at the *first* variable's end (position 0 of the mark).
_LEFT = {"-": "tail", "<": "arrow", "o": "circle", "x": "conflict"}
#: ...and at the second variable's end (position 2).
_RIGHT = {"-": "tail", ">": "arrow", "o": "circle", "x": "conflict"}


def binary_to_marks(graph: np.ndarray) -> np.ndarray:
    """Render a binary ``[cause, effect, lag]`` graph as edge marks.

    A DAG is a PAG with nothing undetermined, so every edge becomes ``'-->'``
    (tail at the cause, arrowhead at the effect); a symmetric lag-0 pair, which
    a DAG should not contain, becomes ``'o-o'``. Matches
    :meth:`causalts.result.CausalResult.to_marks` so the two agree.

    Read the module warning before using this on a latent-confounded DGP.
    """
    g = np.asarray(graph).astype(bool)
    marks = np.full(g.shape, "", dtype="<U3")
    marks[g] = "-->"
    g0 = g[:, :, 0]
    sym, rev = g0 & g0.T, g0.T & ~g0
    marks[:, :, 0][sym] = "o-o"
    marks[:, :, 0][rev] = "<--"
    return marks


def _as_marks(x) -> np.ndarray:
    a = np.asarray(x)
    return a.astype("<U3") if a.dtype.kind == "U" else binary_to_marks(a)


def _cells(d: int, max_lag: int):
    """Each edge slot exactly once.

    Tigramite stores a contemporaneous edge from both endpoints' point of view,
    so lag 0 is counted from the upper triangle only. Lagged edges are stored
    once already.
    """
    for k in range(max_lag + 1):
        for i in range(d):
            for j in range(d):
                if k == 0 and i >= j:
                    continue
                if k > 0 and i == j:
                    continue  # lagged self-loops: never scored here (evaluate_graph
                    # scores them unless exclude_self_loops=True)
                yield i, j, k


def _ends(mark: str):
    """``(left, right)`` endpoint kinds, or ``None`` when there is no edge."""
    if not mark or len(mark) != 3:
        return None
    return _LEFT.get(mark[0], "circle"), _RIGHT.get(mark[2], "circle")


def _prf(tp: int, fp: int, fn: int) -> dict:
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"TP": tp, "FP": fp, "FN": fn, "Precision": prec, "TPR": rec, "F1": f1}


def evaluate_pag(est, true) -> dict:
    """Compare two PAGs endpoint by endpoint.

    Parameters
    ----------
    est, true : np.ndarray
        ``(d, d, max_lag + 1)``. Either ``<U3`` edge marks, or a binary graph
        (converted with :func:`binary_to_marks` -- see the module warning).
        ``true`` may be smaller in ``d`` or lag only if you slice it yourself;
        shapes must match.

    Returns
    -------
    dict
        ``adjacency`` -- TP/FP/FN/Precision/TPR/F1 over edge *presence*, the
        metric a DAG-oriented reader will recognise.

        ``arrowhead``, ``tail`` -- the same fields over endpoint marks, scored
        only where the estimate and truth agree an edge exists. An arrowhead
        placed on an edge that should not be there is already counted as an
        adjacency FP; counting it again here would punish it twice and make
        the endpoint numbers track adjacency instead of orientation.

        ``circle_rate`` -- fraction of the estimate's endpoints (on correctly
        found edges) still undetermined. Low arrowhead recall with a high
        circle rate means "did not resolve"; with a low circle rate it means
        "resolved wrongly". Those are different failures.

        ``SHD_marks`` -- endpoint positions differing between the two graphs,
        two per edge slot. A missing edge costs 2.

        ``n_edges_est``, ``n_edges_true``.

    Examples
    --------
    >>> import numpy as np
    >>> g = np.zeros((2, 2, 2), dtype=int); g[0, 1, 1] = 1
    >>> evaluate_pag(g, g)["adjacency"]["F1"]
    1.0
    """
    est, true = _as_marks(est), _as_marks(true)
    if est.shape != true.shape:
        raise ValueError(
            f"est and true must have the same shape, got {est.shape} and "
            f"{true.shape}"
        )
    d, max_lag = est.shape[0], est.shape[2] - 1

    adj = dict(tp=0, fp=0, fn=0)
    counts = {
        "arrow": dict(tp=0, fp=0, fn=0),
        "tail": dict(tp=0, fp=0, fn=0),
    }
    shd = 0
    n_circle = n_endpoints = 0

    for i, j, k in _cells(d, max_lag):
        e, t = _ends(str(est[i, j, k])), _ends(str(true[i, j, k]))
        if e and t:
            adj["tp"] += 1
        elif e:
            adj["fp"] += 1
        elif t:
            adj["fn"] += 1

        if e is None and t is None:
            continue
        if e is None or t is None:
            shd += 2  # both endpoints of a wholly missing/spurious edge
            continue

        for ee, tt in zip(e, t):
            if ee != tt:
                shd += 1
            n_endpoints += 1
            if ee == "circle":
                n_circle += 1
            for kind in ("arrow", "tail"):
                if ee == kind and tt == kind:
                    counts[kind]["tp"] += 1
                elif ee == kind:
                    counts[kind]["fp"] += 1
                elif tt == kind:
                    counts[kind]["fn"] += 1

    return {
        "adjacency": _prf(adj["tp"], adj["fp"], adj["fn"]),
        "arrowhead": _prf(**counts["arrow"]),
        "tail": _prf(**counts["tail"]),
        "circle_rate": (n_circle / n_endpoints) if n_endpoints else 0.0,
        "SHD_marks": shd,
        "n_edges_est": adj["tp"] + adj["fp"],
        "n_edges_true": adj["tp"] + adj["fn"],
    }
