# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for regime graph aggregation."""

import numpy as np
import pytest

from causalts.regime.aggregation import aggregate_majority, aggregate_weighted


@pytest.mark.parametrize(
    ("n_regimes", "n_votes", "threshold", "kept"),
    [(25, 7, 0.28, 1), (25, 6, 0.28, 0), (6, 5, 5 / 6, 1), (6, 4, 5 / 6, 0)],
)
def test_majority_threshold_boundary(n_regimes, n_votes, threshold, kept):
    graphs = {
        regime: np.array([[[int(regime < n_votes)]]], dtype=np.int8)
        for regime in range(n_regimes)
    }

    result = aggregate_majority(graphs, threshold=threshold)

    assert result[0, 0, 0] == kept


@pytest.mark.parametrize("n_regimes", range(1, 13))
def test_weighted_keeps_edges_found_in_every_regime(n_regimes):
    # Six shares of 1/6 add up to 0.9999999999999999, below threshold=1.0.
    graphs = {r: np.ones((2, 2, 1), dtype=int) for r in range(n_regimes)}
    weights = {r: 1.0 for r in range(n_regimes)}
    assert aggregate_weighted(graphs, weights, threshold=1.0).all()


@pytest.mark.parametrize(
    "n_regimes, n_votes, threshold, kept",
    [(10, 7, 0.7, 1), (10, 8, 0.8, 1), (10, 6, 0.7, 0), (6, 5, 5 / 6, 1)],
)
def test_weighted_matches_majority_for_equal_weights(
    n_regimes, n_votes, threshold, kept
):
    graphs = {
        r: np.full((1, 1, 1), int(r < n_votes), dtype=int) for r in range(n_regimes)
    }
    weights = {r: 250.0 for r in range(n_regimes)}
    out = aggregate_weighted(graphs, weights, threshold=threshold)
    assert out[0, 0, 0] == kept
    assert (out == aggregate_majority(graphs, threshold=threshold)).all()
