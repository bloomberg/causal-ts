# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for scoring a PAG as a PAG.

``evaluate_graph`` compares adjacency and so cannot tell ``X --> Y`` from
``X <-> Y``. These cover the endpoint-level metrics that can, and in particular
the case that motivates them: a method resolving nothing scores no *false*
arrowheads, and ``circle_rate`` has to make that visible.
"""

import numpy as np
import pytest

from causalts.utils.pag_metrics import binary_to_marks, evaluate_pag


def _marks(d=3, max_lag=1):
    return np.full((d, d, max_lag + 1), "", dtype="<U3")


def _truth():
    """X0 -> X1 at lag 0 and lag 1; X1 -> X2 at lag 1."""
    t = _marks()
    t[0, 1, 0], t[1, 0, 0] = "-->", "<--"
    t[0, 1, 1] = "-->"
    t[1, 2, 1] = "-->"
    return t


# ------------------------------------------------------------------ basics


def test_identical_scores_perfect():
    t = _truth()
    r = evaluate_pag(t, t)
    assert r["adjacency"]["F1"] == 1.0
    assert r["arrowhead"]["F1"] == 1.0
    assert r["tail"]["F1"] == 1.0
    assert r["SHD_marks"] == 0
    assert r["circle_rate"] == 0.0


def test_shape_mismatch_raises():
    with pytest.raises(ValueError, match="same shape"):
        evaluate_pag(np.zeros((2, 2, 2), dtype=int), np.zeros((3, 3, 2), dtype=int))


def test_edge_counts():
    t = _truth()
    r = evaluate_pag(t, t)
    assert r["n_edges_est"] == r["n_edges_true"] == 3


# ---------------------------------------------------- endpoint sensitivity


def test_flipped_orientation_keeps_adjacency_but_loses_arrowheads():
    """The failure evaluate_graph is blind to at lag >= 1."""
    t = _truth()
    e = t.copy()
    e[0, 1, 1] = "<--"
    r = evaluate_pag(e, t)
    assert r["adjacency"]["F1"] == 1.0
    assert r["arrowhead"]["FP"] == 1
    assert r["arrowhead"]["FN"] == 1
    assert r["SHD_marks"] == 2  # both endpoints of that edge moved


def test_bidirected_instead_of_directed_costs_a_tail():
    """'<->' says 'no direct edge, latent confounder' - a different claim."""
    t = _truth()
    e = t.copy()
    e[0, 1, 1] = "<->"
    r = evaluate_pag(e, t)
    assert r["adjacency"]["F1"] == 1.0
    assert r["tail"]["FN"] == 1
    assert r["arrowhead"]["FP"] == 1
    assert r["SHD_marks"] == 1  # only the tail end changed


def test_resolving_nothing_is_visible_as_circles_not_as_precision():
    """A method that answers 'don't know' everywhere must not look accurate."""
    t = _truth()
    e = t.copy()
    e[0, 1, 1] = "o-o"
    e[1, 2, 1] = "o-o"
    r = evaluate_pag(e, t)
    assert r["adjacency"]["F1"] == 1.0
    assert r["arrowhead"]["FP"] == 0  # no *wrong* arrowheads...
    assert r["arrowhead"]["TPR"] < 0.5  # ...because it made no calls
    assert r["circle_rate"] > 0.5  # and this is what exposes it


def test_endpoint_metrics_ignore_edges_that_are_not_there():
    """A spurious edge is an adjacency FP; its endpoints are not scored again."""
    t = _truth()
    e = t.copy()
    e[0, 2, 1] = "-->"
    r = evaluate_pag(e, t)
    assert r["adjacency"]["FP"] == 1
    assert r["arrowhead"]["FP"] == 0
    assert r["SHD_marks"] == 2  # a whole spurious edge costs both endpoints


def test_missing_edge_costs_two_endpoints():
    t = _truth()
    e = t.copy()
    e[1, 2, 1] = ""
    r = evaluate_pag(e, t)
    assert r["adjacency"]["FN"] == 1
    assert r["SHD_marks"] == 2


# ------------------------------------------------------------- lag-0 pairs


def test_lag0_edge_counted_once_not_twice():
    """Tigramite stores contemporaneous edges from both ends."""
    t = _marks()
    t[0, 1, 0], t[1, 0, 0] = "-->", "<--"
    r = evaluate_pag(t, t)
    assert r["n_edges_est"] == 1


def test_lag0_orientation_disagreement_detected():
    t = _marks()
    t[0, 1, 0], t[1, 0, 0] = "-->", "<--"
    e = _marks()
    e[0, 1, 0], e[1, 0, 0] = "<--", "-->"
    r = evaluate_pag(e, t)
    assert r["adjacency"]["F1"] == 1.0
    assert r["SHD_marks"] == 2


# ------------------------------------------------------------ binary input


def test_binary_input_is_converted():
    g = np.zeros((3, 3, 2), dtype=int)
    g[0, 1, 1] = 1
    assert binary_to_marks(g)[0, 1, 1] == "-->"
    assert evaluate_pag(g, g)["adjacency"]["F1"] == 1.0


def test_binary_truth_penalises_a_correct_bidirected_mark():
    """The documented limitation, pinned so it cannot regress silently.

    A binary DAG cannot express ``<->``, so scoring a latent-confounded
    estimate against one under-credits it. The module docstring says binary
    truth gives a lower bound; this is that statement as a test.
    """
    g = np.zeros((2, 2, 2), dtype=int)
    g[0, 1, 1] = 1
    e = binary_to_marks(g)
    e[0, 1, 1] = "<->"
    r = evaluate_pag(e, g)
    assert r["adjacency"]["F1"] == 1.0  # adjacency still found
    assert r["tail"]["FN"] == 1  # but the mark is scored as wrong


def test_self_loops_are_not_scored():
    g = np.zeros((2, 2, 2), dtype=int)
    g[0, 0, 1] = 1  # autodependency
    assert evaluate_pag(g, g)["n_edges_est"] == 0
