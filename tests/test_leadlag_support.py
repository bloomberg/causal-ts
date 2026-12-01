# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Sample support, saturating windows, input validation and the lag path."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from causalts.experimental.leadlag import lag_evidence, lead_lag_profile
from causalts.experimental.leadlag.core import huber_weights, prewhiten_same


def _lag1_pair(seed=15, n=30):
    rng = np.random.default_rng(seed)
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = 0.8 * x[t - 1] + rng.normal()
    eps = rng.normal(size=n)
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = 0.5 * y[t - 1] + 0.8 * x[t - 1] + 0.8 * eps[t]
    return x, y


def test_prewhitening_warmup_zeros_are_not_data():
    c, e = prewhiten_same(*_lag1_pair(), order=2)
    lags, ev = lag_evidence(
        c, e, max_lag=6, window=8, evidence="pearson", penalized=True, warmup=2
    )
    assert lags[ev.sum(axis=0).argmax()] == 1


@pytest.mark.parametrize("ev", ["pearson", "poly", "partial", "auto"])
def test_rows_before_the_longest_lag_do_not_count(ev):
    # common support: every lag is scored on the rows where the longest lag (and
    # the own lags) exist, so the first samples of the effect never enter a fit;
    # the scores are scale-free, so the unit scaling does not matter either
    rng = np.random.default_rng(1)
    x, y = rng.normal(size=400), rng.normal(size=400)
    y[2:] += 0.5 * x[:-2]
    y2 = y.copy()
    y2[:3] = 50.0
    a = lag_evidence(x, y, 6, 60, evidence=ev, penalized=True)[1]
    b = lag_evidence(x, y2, 6, 60, evidence=ev, penalized=True)[1]
    assert np.allclose(a, b, atol=1e-6)


@pytest.mark.parametrize(
    "ev,need", [("pearson", 6), ("poly", 8), ("partial", 9), ("auto", 11)]
)
def test_saturating_windows_are_rejected(ev, need):
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=200), rng.normal(size=200)
    with pytest.raises(ValueError, match="too small"):
        lag_evidence(x, y, 3, need - 1, evidence=ev)
    lags, s = lag_evidence(x, y, 3, need, evidence=ev, penalized=True)
    assert np.isfinite(s).all()


def test_lag_evidence_validates_its_inputs():
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=100), rng.normal(size=100)
    with pytest.raises(ValueError, match="same length"):
        lag_evidence(x, y[:-1], 3, 20)
    bad = x.copy()
    bad[-1] = np.inf  # never used at min_lag=1, still rejected
    with pytest.raises(ValueError, match="NaN or Inf"):
        lag_evidence(bad, y, 3, 20)
    with pytest.raises(ValueError, match="max_lag"):
        lag_evidence(x, y, 2.5, 20)
    with pytest.raises(ValueError, match="order"):
        prewhiten_same(x, y, order=1.9)


def test_huber_weights_survive_a_zero_mad():
    x = np.zeros(300)
    x[::3] = 1.0
    y = np.zeros(300)
    y[150] = 100.0  # most residuals are exactly zero
    w = huber_weights(x, y, 1, 30, evidence="pearson")
    assert w[150] < 0.1


def _graph_result(df, g, **extra):
    return SimpleNamespace(
        cg_tig=g, var_names=list(df.columns), c_node_names=[], _df=df, **extra
    )


def test_malformed_lag_list_raises():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(300, 2)), columns=["a", "b"])
    g = np.zeros((2, 2, 4), dtype=int)
    g[0, 1, 2] = 1
    with pytest.raises(ValueError, match="lag_list"):
        lead_lag_profile(_graph_result(df, g, lag_list=[1, 3]))
    with pytest.raises(ValueError, match="lag_list"):
        lead_lag_profile(_graph_result(df, g, lag_list=[1, 3, 3]))
    prof = lead_lag_profile(_graph_result(df, g, lag_list=[1, 3, 7]), max_lag=7)
    assert prof.table.iloc[0]["graph_lags"] == [3]


def test_conditioning_that_interpolates_the_effect_raises():
    rng = np.random.default_rng(0)
    n, d = 60, 12
    df = pd.DataFrame(rng.normal(size=(n, d)), columns=[f"v{i}" for i in range(d)])
    g = np.zeros((d, d, 4), dtype=int)
    g[:, 0, 1:] = 1  # every variable at every lag is a parent of v0
    g[0, 0] = 0
    with pytest.raises(ValueError, match="conditional=False"):
        lead_lag_profile(_graph_result(df, g), max_lag=3, window=20)
    lead_lag_profile(_graph_result(df, g), max_lag=3, window=20, conditional=False)


def _switching_pair(n=1200, block=60, seed=0, on_off=False):
    rng = np.random.default_rng(seed)
    x = np.zeros(n)
    e = rng.normal(size=n)
    for t in range(1, n):
        x[t] = 0.3 * x[t - 1] + e[t]
    y = rng.normal(size=n)
    true = np.full(n, np.nan)
    for t in range(4, n):
        b = (t // block) % 2
        if on_off and b:
            continue
        k = 2 if on_off else (1 if b == 0 else 4)
        y[t] += 1.0 * x[t - k]
        true[t] = k
    df = pd.DataFrame({"a": x, "b": y})
    g = np.zeros((2, 2, 7), dtype=int)
    g[0, 1, 2] = 1
    return _graph_result(df, g), true


def test_path_follows_a_lag_that_switches_faster_than_the_window():
    res, true = _switching_pair()
    prof = lead_lag_profile(res, max_lag=6)  # default window 120 > 60-step blocks
    path = prof.lag_paths[("a", "b")]
    mid = np.zeros(len(path), bool)
    mid[150:-150] = True
    com = mid & np.isfinite(path)
    assert com.sum() / mid.sum() > 0.6
    assert np.mean(path[com] == true[com]) > 0.9


def test_path_abstains_where_the_edge_is_off():
    res, true = _switching_pair(block=200, on_off=True)
    path = lead_lag_profile(res, max_lag=6).lag_paths[("a", "b")]
    off = np.isnan(true)
    off[:150] = off[-150:] = False
    on = ~np.isnan(true)
    assert np.isfinite(path[off]).mean() < 0.2
    assert np.isfinite(path[on]).mean() > 0.6
