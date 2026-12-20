# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Rank-aware local fits and the split robust options."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from causalts.experimental.leadlag import lag_evidence, lead_lag_profile
from causalts.experimental.leadlag.core import _lsq, step_emissions


def test_lsq_counts_identifiable_columns():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(60, 3))
    y = rng.normal(size=60)
    full = x.T @ x
    assert _lsq(full[None], (x.T @ y)[None])[1][0] == 3
    x[:, 2] = 2.0 * x[:, 0]  # collinear
    beta, rank = _lsq((x.T @ x)[None], (x.T @ y)[None])
    assert rank[0] == 2 and np.all(np.isfinite(beta))
    x[:, 1] = 0.0  # a column that is zero in the window
    assert _lsq((x.T @ x)[None], (x.T @ y)[None])[1][0] == 1


def _binary_pair(n=1500, seed=0, coup=0.8):
    rng = np.random.default_rng(seed)
    x = rng.integers(0, 2, size=n).astype(float)
    y = rng.normal(size=n)
    y[2:] += coup * x[:-2]
    return x, y


@pytest.mark.parametrize("ev", ["poly", "auto", "partial_poly"])
def test_binary_cause_pays_for_one_term_not_three(ev):
    # with a binary cause the squared and cubed Hermite terms are collinear with the
    # linear term and the intercept, so the penalty counts one identifiable column
    x, y = _binary_pair()
    _, pen = lag_evidence(x, y, 4, 150, evidence=ev, penalized=True)
    _, raw = lag_evidence(x, y, 4, 150, evidence=ev, penalized=False)
    mid = slice(200, 1300)
    paid = (raw - pen)[mid]
    logn = 0.5 * np.log(150)  # one term (auto: unpenalized is on the one-term scale)
    assert np.allclose(paid, logn, atol=1e-6)
    if ev == "auto":  # raw - pen is q1 * logn by construction; check the cubic penalty
        _, part = lag_evidence(x, y, 4, 150, evidence="partial", penalized=True)
        np.testing.assert_allclose(pen[mid], part[mid], rtol=1e-6, atol=1e-6)
    lags = np.arange(1, 5)
    assert lags[pen.sum(axis=0).argmax()] == 2


def test_binary_cause_step_scores_use_the_effective_rank():
    # with a binary cause the cubic model identifies only the linear column, so the
    # auto step scores equal the one-column partial scores (same own lags); with
    # nominal counting they would carry two extra penalty terms
    x, y = _binary_pair(coup=0.3)
    _, auto = step_emissions(x, y, 4, 150, evidence="auto")
    _, part = step_emissions(x, y, 4, 150, evidence="partial")
    np.testing.assert_allclose(auto[200:1300], part[200:1300], rtol=1e-6, atol=1e-8)


def test_constant_cause_in_a_window_adds_no_evidence():
    rng = np.random.default_rng(1)
    n = 800
    x = rng.normal(size=n)
    x[300:500] = 0.0  # the cause is switched off
    y = rng.normal(size=n)
    _, ev = lag_evidence(x, y, 3, 60, evidence="pearson", penalized=True)
    assert np.allclose(ev[360:440], 0.0)


def _graph(df):
    g = np.zeros((2, 2, 3), dtype=int)
    g[0, 1, 2] = 1
    return SimpleNamespace(cg_tig=g, var_names=list(df.columns))


def _spiky(n=1200, seed=2):
    rng = np.random.default_rng(seed)
    x = rng.standard_t(2.5, size=n)
    y = rng.normal(size=n)
    y[2:] += 0.5 * x[:-2]
    y[rng.choice(n, n // 50, replace=False)] += 12.0
    return pd.DataFrame({"a": x, "b": y})


def test_robust_is_the_two_options_together():
    df = _spiky()
    both = lead_lag_profile(_graph(df), df, max_lag=4, robust=True)
    split = lead_lag_profile(_graph(df), df, max_lag=4, normal_scores=True, huber=True)
    np.testing.assert_allclose(
        both.lag_surfaces[("a", "b")][1], split.lag_surfaces[("a", "b")][1]
    )
    assert both.params["normal_scores"] and both.params["huber"]
    assert both.params["robust"] and split.params["robust"]  # same run, same record


def test_the_options_can_be_set_separately():
    df = _spiky()
    surf = {}
    for kw in (
        {},
        {"normal_scores": True},
        {"huber": True},
        {"robust": True, "huber": False},
    ):
        prof = lead_lag_profile(_graph(df), df, max_lag=4, **kw)
        surf[tuple(sorted(kw.items()))] = prof.lag_surfaces[("a", "b")][1]
        assert prof.params["normal_scores"] == kw.get(
            "normal_scores", kw.get("robust", False)
        )
        # params records what ran: robust only when both options were on
        assert prof.params["robust"] == (
            prof.params["normal_scores"] and prof.params["huber"]
        )
    plain, ns, hub, ns_only = surf.values()
    assert not np.allclose(plain, ns) and not np.allclose(plain, hub)
    np.testing.assert_allclose(ns, ns_only)  # robust=True, huber=False == scores only


@pytest.mark.parametrize("kernel", ["boxcar", "gaussian"])
@pytest.mark.parametrize("ev", ["pearson", "partial", "poly", "auto"])
def test_switched_off_cause_pays_no_penalty_with_either_kernel(kernel, ev):
    # FFT round-off of the Gaussian kernel must not make a vanished cause look live
    rng = np.random.default_rng(3)
    n = 1500
    x = rng.normal(size=n)
    x[200:1300] = 0.0
    y = rng.normal(size=n)
    _, pen = lag_evidence(x, y, 3, 40, evidence=ev, penalized=True, kernel=kernel)
    _, raw = lag_evidence(x, y, 3, 40, evidence=ev, penalized=False, kernel=kernel)
    mid = slice(600, 900)
    np.testing.assert_allclose(raw[mid], 0.0, atol=1e-8)
    np.testing.assert_allclose(pen[mid], 0.0, atol=1e-8)


def test_pearson_evidence_ignores_the_level_of_the_cause():
    rng = np.random.default_rng(4)
    n = 1000
    x = rng.normal(size=n)
    y = rng.normal(size=n)
    y[2:] += 0.6 * x[:-2]
    _, ev0 = lag_evidence(x, y, 4, 100, evidence="pearson", penalized=True)
    _, ev1 = lag_evidence(x + 1e5, y, 4, 100, evidence="pearson", penalized=True)
    # the level must not make every window look constant and zero its evidence; what
    # remains is round-off of the one-pass centring
    np.testing.assert_allclose(ev1[200:800], ev0[200:800], rtol=1e-3, atol=1e-2)


@pytest.mark.parametrize("ev", ["pearson", "partial", "poly", "auto"])
def test_evidence_of_every_kind_ignores_the_levels(ev):
    # every local model has an intercept; an offset 1e4 times the spread must not
    # push the cause or the own lags below the rank cut-off
    rng = np.random.default_rng(5)
    n = 1000
    x = rng.normal(size=n)
    y = rng.normal(size=n)
    y[2:] += 0.6 * x[:-2]
    _, ev0 = lag_evidence(x, y, 4, 100, evidence=ev, penalized=True)
    _, ev1 = lag_evidence(x + 1e4, y - 3e4, 4, 100, evidence=ev, penalized=True)
    np.testing.assert_allclose(ev1, ev0, rtol=1e-6, atol=1e-6)


def test_step_scores_ignore_the_levels():
    x, y = _binary_pair(coup=0.4)
    rng = np.random.default_rng(6)
    y = y + 0.1 * rng.normal(size=y.size)
    _, s0 = step_emissions(x, y, 4, 150, evidence="partial")
    _, s1 = step_emissions(x + 1e4, y + 1e4, 4, 150, evidence="partial")
    np.testing.assert_allclose(s1, s0, rtol=1e-6, atol=1e-6)
