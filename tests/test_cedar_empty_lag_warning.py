# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Cedar warns when lag selection keeps no lagged pair (e.g. strongly trending data)."""

import numpy as np
import pandas as pd
import pytest

from causalts.cedar import run_cedar
from causalts.ci_tests import ParCorr


def _ci():
    return ParCorr(np.zeros((2, 2)), device="cpu")


def _ar_df(seed, T=400, trend=False):
    """X0 -> X1 at lag 1, X2 independent; optionally plus strong linear trends."""
    rng = np.random.default_rng(seed)
    x = np.zeros((T, 3))
    for k in range(1, T):
        x[k, 0] = 0.6 * x[k - 1, 0] + 0.1 * rng.standard_normal()
        x[k, 1] = 0.6 * x[k - 1, 1] + 0.5 * x[k - 1, 0] + 0.1 * rng.standard_normal()
        x[k, 2] = 0.6 * x[k - 1, 2] + 0.1 * rng.standard_normal()
    if trend:
        x = x + np.outer(np.arange(T), [0.05, 0.1, 0.15])
    return pd.DataFrame(x, columns=["X0", "X1", "X2"])


def test_warns_when_lag_selection_keeps_nothing():
    with pytest.warns(UserWarning, match="kept no lagged pair") as rec:
        res = run_cedar(_ar_df(0, trend=True), _ci(), max_lag=3, n_permutations=50)
    assert res.n_tests == 0
    assert any("runs no CI test" in str(w.message) for w in rec)


def test_no_warning_on_stationary_data(recwarn):
    res = run_cedar(_ar_df(0), _ci(), max_lag=3, n_permutations=50)
    assert not any("kept no lagged pair" in str(w.message) for w in recwarn)
    assert res.cg_tig[0, 1, 1]


def test_warning_with_c_node_does_not_claim_an_empty_graph():
    """With include_C, C -> X candidates still run."""
    with pytest.warns(UserWarning, match="kept no lagged pair") as rec:
        res = run_cedar(
            _ar_df(0, trend=True), _ci(), max_lag=3, n_permutations=50, include_C=True
        )
    assert res.n_tests > 0
    msg = " ".join(str(w.message) for w in rec if "lagged pair" in str(w.message))
    assert "runs no CI test" not in msg
    assert "detrending" not in msg  # C is already on; suggest something that applies


def test_warning_does_not_deny_required_edges():
    """Required edges are kept even when selection is empty."""
    with pytest.warns(UserWarning, match="kept no lagged pair") as rec:
        res = run_cedar(
            _ar_df(0, trend=True),
            _ci(),
            max_lag=3,
            n_permutations=50,
            required=[("X0", "X1", 1)],
        )
    assert res.cg_tig[0, 1, 1]
    msg = " ".join(str(w.message) for w in rec if "lagged pair" in str(w.message))
    assert "beyond the required= ones" in msg
    assert "runs no CI test" not in msg


def test_warning_with_c_node_and_required_edges():
    with pytest.warns(UserWarning, match="kept no lagged pair") as rec:
        run_cedar(
            _ar_df(0, trend=True),
            _ci(),
            max_lag=3,
            n_permutations=50,
            include_C=True,
            required=[("X0", "X1", 1)],
        )
    msg = " ".join(str(w.message) for w in rec if "lagged pair" in str(w.message))
    assert "C -> X" in msg and "beyond the required= ones" in msg


def test_warning_points_at_the_caller():
    with pytest.warns(UserWarning, match="kept no lagged pair") as rec:
        run_cedar(_ar_df(0, trend=True), _ci(), max_lag=3, n_permutations=50)
    w = next(w for w in rec if "lagged pair" in str(w.message))
    assert w.filename == __file__


def test_no_warning_on_independent_stationary_series(recwarn):
    """An empty selection is correct for independent series, and the warning's
    trend advice would be wrong there."""
    rng = np.random.default_rng(1)
    T, d = 400, 3
    x = np.zeros((T, d))
    for k in range(1, T):
        x[k] = 0.6 * x[k - 1] + rng.standard_normal(d)
    df = pd.DataFrame(x, columns=["X0", "X1", "X2"])
    res = run_cedar(df, _ci(), max_lag=3, n_permutations=50)
    assert not res.cg_tig[:3, :3, 1:][~np.eye(3, dtype=bool)].any()
    assert not any("kept no lagged pair" in str(w.message) for w in recwarn)
