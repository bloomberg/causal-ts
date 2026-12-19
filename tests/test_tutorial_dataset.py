# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""The ``"tutorial"`` dataset: shape, determinism, and a ground truth that
matches the equations that generate the data."""

import numpy as np
import pytest
from statsmodels.tsa.stattools import adfuller

from causalts.synthetic_data.synthetic_datasets import load_dataset, tutorial_system


def test_bundle_layout():
    b = load_dataset("tutorial")
    assert b["df"].shape == (500, 6)
    assert list(b["df"].columns) == [f"X{i}" for i in range(6)]
    assert b["var_names"] == list(b["df"].columns)
    assert b["max_lag"] == 2
    assert b["ground_truth"].shape == (6, 6, 3)
    assert b["weights"].shape == (6, 6, 3)
    assert b["c_targets"] == ["X4"]
    assert np.isfinite(b["df"].to_numpy()).all()
    # One lag-0 link, and the weights mark exactly the true links.
    assert int(b["ground_truth"][:, :, 0].sum()) == 1
    assert ((b["weights"] != 0) == (b["ground_truth"] == 1)).all()


def test_planted_effect_is_the_true_coefficient():
    b = load_dataset("tutorial")
    eff = b["effect"]
    i, j = (
        b["var_names"].index(eff["treatment"]),
        b["var_names"].index(eff["outcome"]),
    )
    assert b["ground_truth"][i, j, eff["lag"]] == 1
    assert b["weights"][i, j, eff["lag"]] == eff["value"]
    # No other path from X0(t-1) into X1(t): X1's only other parent is itself.
    parents = {(int(p), int(lag)) for p, lag in np.argwhere(b["ground_truth"][:, j, :])}
    assert parents == {(i, eff["lag"]), (j, 1)}


def test_seed_determinism():
    a = tutorial_system(seed=3)["df"]
    b = tutorial_system(seed=3)["df"]
    c = tutorial_system(seed=4)["df"]
    assert a.equals(b)
    assert not a.equals(c)


def _design(x, t0, cols):
    return np.column_stack([np.ones(len(x) - t0)] + [c[t0:] for c in cols])


def test_ground_truth_matches_the_equations():
    """Regress each variable on its true parents (and the trend and cosine
    terms) on a long sample: the fitted coefficients match ``weights``, and a
    non-parent added to each regression gets a coefficient near zero."""
    T = 20000
    b = tutorial_system(seed=11, T=T)
    x = b["df"].to_numpy()
    G, W = b["ground_truth"], b["weights"]
    L = b["max_lag"]
    s = np.arange(T) / T

    def lagged(i, lag):
        return (
            np.concatenate([np.full(lag, np.nan), x[: T - lag, i]]) if lag else x[:, i]
        )

    for j in range(6):
        parents = [(int(i), int(lag)) for i, lag in np.argwhere(G[:, j, :])]
        cols = []
        for i, lag in parents:
            v = lagged(i, lag)
            cols.append(np.cos(v) if np.isnan(W[i, j, lag]) else v)
        if b["var_names"][j] in b["c_targets"]:
            cols.append(s)
        # A non-parent at lag 1 as a control on the truth.
        k = next(k for k in range(6) if k != j and G[k, j, 1] == 0)
        cols.append(lagged(k, 1))
        X = _design(x, L, cols)
        beta, *_ = np.linalg.lstsq(X, x[L:, j], rcond=None)
        for (i, lag), coef in zip(parents, beta[1:]):
            want = 1.2 if np.isnan(W[i, j, lag]) else W[i, j, lag]
            assert coef == pytest.approx(want, abs=0.05), (j, i, lag)
        assert abs(beta[-1]) < 0.05, (j, k)


@pytest.mark.filterwarnings("ignore::FutureWarning")  # adfuller return type
def test_parts_without_the_trend_are_stationary():
    b = tutorial_system(seed=5, trend=0.0)
    assert b["c_targets"] == []
    for col in b["df"]:
        assert adfuller(b["df"][col], regression="c")[1] < 0.01, col


def test_trend_shifts_the_mean_of_x4():
    x4 = tutorial_system(seed=5)["df"]["X4"].to_numpy()
    flat = tutorial_system(seed=5, trend=0.0)["df"]["X4"].to_numpy()
    # Same noise: the difference is the trend's (filtered) ramp, rising over time.
    diff = x4 - flat
    assert diff[-50:].mean() - diff[:50].mean() > 2.0
