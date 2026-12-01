# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Partial evidence, horizon scoring, purging and lag aliases."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from causalts.experimental.leadlag import (
    blocked_lag_selection,
    lag_evidence,
    lead_lag_profile,
)
from causalts.experimental.leadlag.baselines import _horizon_score
from causalts.experimental.leadlag.core import _unit


def _pair(n=600, seed=0, lag=3):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    y = 0.3 * rng.normal(size=n)
    y[lag:] += x[:-lag]
    return x, y


def test_partial_evidence_takes_its_own_lags_from_the_supplied_history():
    x, y = _pair()
    rng = np.random.default_rng(1)
    other = y + 0.5 * rng.normal(size=len(y))
    _, plain = lag_evidence(x, y, 6, 80, evidence="partial", degree=2)
    _, same = lag_evidence(x, y, 6, 80, evidence="partial", degree=2, history=y)
    _, mixed = lag_evidence(x, y, 6, 80, evidence="partial", degree=2, history=other)
    assert np.allclose(plain, same)
    assert not np.allclose(plain, mixed)


def test_partial_bootstrap_scores_samples_against_the_fitted_history():
    """With the history held fixed, the effect itself can change but own lags cannot."""
    x, y = _pair(seed=2)
    c, e = _unit(x - x.mean()), _unit(y - y.mean())
    rng = np.random.default_rng(3)
    boot = e + 0.2 * rng.normal(size=len(e))
    _, a = lag_evidence(c, boot, 6, 80, evidence="partial", degree=2, history=e)
    _, b = lag_evidence(c, boot, 6, 80, evidence="partial", degree=2)
    assert not np.allclose(a, b)  # history is used, not the bootstrap effect's own


def test_horizon_score_never_reads_realized_outcomes_after_the_origin():
    n, k, n_ar = 60, 1, 2
    rng = np.random.default_rng(4)
    design = rng.normal(size=(n, k + n_ar))
    y = rng.normal(size=n)
    means = np.zeros((n, k + n_ar))
    covs = np.stack([np.eye(k + n_ar)] * n)
    clean = _horizon_score(
        design, y, (means, covs), np.full(k + n_ar, 1e-4), n - 1, k, n_ar
    )
    leaky = design.copy()
    for t in range(1, n):  # own-lag entries that point after the origin (index 0)
        for j in range(1, n_ar + 1):
            if t - j > 0:
                leaky[t, k + j - 1] = np.nan
    out = _horizon_score(
        leaky, y, (means, covs), np.full(k + n_ar, 1e-4), n - 1, k, n_ar
    )
    assert np.isfinite(clean) and np.isfinite(out) and np.isclose(clean, out)


def test_short_series_still_cross_fit_after_purging():
    x, y = _pair(60)
    chosen, scores = blocked_lag_selection(x, y, 3, window=18, n_folds=2)
    assert len(chosen) == 2 and np.isfinite(scores).all()
    df = pd.DataFrame({"a": x, "b": y})
    g = np.zeros((2, 2, 4), dtype=int)
    g[0, 1, 3] = 1
    res = SimpleNamespace(cg_tig=g, var_names=["a", "b"], c_node_names=[], _df=df)
    row = lead_lag_profile(res, cross_fit=True).table.iloc[0]
    assert np.isfinite(row["cf_lag_score"])


def test_periodic_cause_is_flagged_as_lag_ambiguous():
    from causalts.experimental.leadlag.profile import _lag_alias

    rng = np.random.default_rng(0)
    n = 3000
    t = np.arange(n)
    periodic = np.sin(2 * np.pi * t / 24) + 0.3 * rng.normal(size=n)
    shift, r = _lag_alias(periodic, 30)
    assert shift == 12.0 and r < -0.8  # half period, sign-flipped
    assert np.all(np.isnan(_lag_alias(rng.normal(size=n), 30)))
    # a persistent AR(1) has no peak: neighbouring lags blur, they do not alias
    ar = np.zeros(n)
    e = rng.normal(size=n)
    for i in range(1, n):
        ar[i] = 0.9 * ar[i - 1] + e[i]
    assert np.isnan(_lag_alias(ar, 30)[0])
    # an oscillating AR(2) (period about 8) aliases at the half period with acf < 0
    osc = np.zeros(n)
    for i in range(2, n):
        osc[i] = 1.34 * osc[i - 1] - 0.9 * osc[i - 2] + e[i]
    shift, r = _lag_alias(osc, 6)
    assert shift == 4.0 and r < -0.5


def test_local_levels_are_not_lag_evidence():
    from causalts.experimental.leadlag import lag_evidence, lag_instability

    rng = np.random.default_rng(0)
    n = 2000
    lvl = np.where(np.arange(n) < n // 2, -3.0, 3.0)  # shared level, no dependence
    c, e = lvl + rng.normal(size=n), lvl + rng.normal(size=n)
    for ev, deg in (("pearson", 3), ("poly", 3), ("partial", 2)):
        _, evid = lag_evidence(c, e, 6, 200, evidence=ev, degree=deg)
        assert evid[500].max() < 6.0, ev  # about 0.5 * chi-square noise, not 0.5*n*r2
        res = lag_instability(
            c, e, max_lag=6, window=200, n_boot=39, evidence=ev, degree=deg, seed=1
        )
        assert res.tail_probability > 0.05, ev


def test_profile_rejects_a_range_below_the_graph_lag_and_a_bad_step():
    x, y = _pair(400)
    df = pd.DataFrame({"a": x, "b": y})
    g = np.zeros((2, 2, 6), dtype=int)
    g[0, 1, 5] = 1
    res = SimpleNamespace(cg_tig=g, var_names=["a", "b"], c_node_names=[], _df=df)
    with pytest.raises(ValueError, match="smaller than the largest discovered lag"):
        lead_lag_profile(res, max_lag=2)
    # unused slots above the discovered lags do not bind the range
    wide = np.zeros((2, 2, 13), dtype=int)
    wide[0, 1, 3] = wide[1, 1, 12] = 1  # a lag-12 self-loop is not profiled
    res_w = SimpleNamespace(cg_tig=wide, var_names=["a", "b"], c_node_names=[], _df=df)
    assert lead_lag_profile(res_w, max_lag=6).table.iloc[0]["graph_lags"] == [3]
    for bad in (0.0, -1.0, float("nan")):
        with pytest.raises(ValueError, match="step"):
            lead_lag_profile(res, step=bad)


def test_alias_is_measured_on_the_scored_columns():
    from causalts.experimental.leadlag.profile import _scored_alias

    rng = np.random.default_rng(0)
    n, e = 3000, rng.normal(size=3000)
    osc = np.zeros(n)
    for i in range(2, n):
        osc[i] = 1.34 * osc[i - 1] - 0.9 * osc[i - 2] + e[i]
    # prewhitening removes the oscillation from the linear term ...
    assert np.isnan(_scored_alias(osc, 6, True, "pearson")[0])
    # ... but not from the squared term, which the polynomial kinds also score
    shift, r = _scored_alias(osc, 6, True, "auto")
    assert shift == 4.0 and r < -0.5
    # without prewhitening the raw oscillation shows
    assert _scored_alias(osc, 6, False, "pearson")[0] == 4.0
