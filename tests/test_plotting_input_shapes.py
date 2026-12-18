# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Comparison plots check their input shapes.

Shapes that used to fail with an IndexError or a NumPy broadcasting error now
raise a ValueError naming both inputs; shapes that used to be drawn (extra
lags in ``plot_lag_metrics``, length-1 axes broadcast in
``plot_pvalue_distribution``) are drawn as before, with a warning.
"""

import warnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from causalts.plotting.compare import (  # noqa: E402
    plot_lag_metrics,
    plot_pvalue_distribution,
)


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


def _gt(shape=(3, 3, 2)):
    g = np.zeros(shape, dtype=int)
    g[0, 1, -1] = 1
    return g


def _p(*shape):
    return np.random.default_rng(0).uniform(size=shape)


@pytest.mark.parametrize("shape", [(4, 4, 2), (2, 2, 2), (3, 3, 1)])
def test_plot_lag_metrics_mismatch_raises_valueerror(shape):
    with pytest.raises(ValueError, match="graph_discovered has shape"):
        plot_lag_metrics(_gt(), _gt(shape))


def test_plot_lag_metrics_extra_lags_warn_and_draw_the_same():
    disc = _gt((3, 3, 3))
    disc[1, 2, 2] = 1
    with pytest.warns(UserWarning, match="extra lags are not scored"):
        _, ax = plot_lag_metrics(_gt(), disc)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _, ax_same = plot_lag_metrics(_gt(), disc[:, :, :2])
    assert [t.get_text() for t in ax.texts] == [t.get_text() for t in ax_same.texts]


@pytest.mark.parametrize(
    "pvals, gt, disc, name",
    [
        (_p(3, 3, 3), _gt(), None, "graph_true"),
        (_p(3, 3, 1), _gt(), None, "graph_true"),
        (_p(4, 4, 2), _gt(), None, "graph_true"),
        (_p(2, 2, 2), _gt(), None, "graph_true"),
        (_p(3, 3, 2), _gt(), _gt((3, 3, 3)), "graph_discovered"),
        (_p(3, 3, 2), _gt(), _gt((4, 4, 2)), "graph_discovered"),
    ],
)
def test_plot_pvalue_distribution_mismatch_raises_valueerror(pvals, gt, disc, name):
    with pytest.raises(ValueError, match=f"{name} has shape"):
        plot_pvalue_distribution(pvals, gt, disc)


@pytest.mark.parametrize(
    "gt, disc",
    [(np.zeros((3, 3, 1), dtype=int), None), (_gt(), np.zeros((3, 3, 1), dtype=int))],
)
def test_plot_pvalue_distribution_broadcast_warns(gt, disc):
    with pytest.warns(UserWarning, match="broadcast along the length-1 axes"):
        plot_pvalue_distribution(_p(3, 3, 2), gt, disc)


def test_plot_pvalue_distribution_matching_shapes_do_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        plot_pvalue_distribution(_p(3, 3, 2), _gt(), _gt())
