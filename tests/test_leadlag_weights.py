# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Weighted and auto step scores, segment splitting at the window check,
phase-table edge cases and input validation."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from causalts.experimental.leadlag import lead_lag_profile, phase_lag_table
from causalts.experimental.leadlag.core import (
    huber_weights,
    lag_evidence,
    lag_instability,
    step_emissions,
)
from causalts.experimental.leadlag.profile import _committed_segments


def _pair(n=600, lag=2, coup=0.6, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    y = rng.normal(size=n)
    y[lag:] += coup * x[:-lag]
    return x, y


@pytest.mark.parametrize("ev", ["pearson", "poly", "auto"])
def test_step_scores_do_not_depend_on_the_weight_scale(ev):
    x, y = _pair()
    w = np.random.default_rng(1).uniform(0.2, 1.0, size=x.size)
    _, a = step_emissions(x, y, 4, 60, evidence=ev, sample_weight=w)
    _, b = step_emissions(x, y, 4, 60, evidence=ev, sample_weight=1000.0 * w)
    np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-9)


def test_unit_weights_match_the_unweighted_step_scores():
    x, y = _pair()
    _, a = step_emissions(x, y, 4, 60, evidence="auto")
    _, b = step_emissions(x, y, 4, 60, evidence="auto", sample_weight=np.ones(x.size))
    np.testing.assert_allclose(a, b, rtol=1e-8, atol=1e-10)


def test_auto_step_scores_track_the_auto_window_score():
    # summed over a window, the per-step auto scores should be close to the auto
    # window score (first order); without the entropy term they sit above it
    x, y = _pair(n=2000, coup=0.3)
    w = 100
    lags, em = step_emissions(x, y, 4, w, evidence="auto")
    _, surf = lag_evidence(x, y, 4, w, evidence="auto", penalized=True)
    mid = np.arange(400, 1600)
    window_sum = np.array([em[t - w // 2 : t + w // 2].sum(axis=0) for t in mid])
    gap = (window_sum - surf[mid]).mean(axis=0)
    assert np.all(np.abs(gap) < 0.3)


def test_off_stretch_splits_the_segment_and_leaves_no_margin():
    # one lag on, off, on again: the off steps fail the window check, so the two
    # on stretches are committed separately and the off stretch carries nothing
    n, lags = 300, np.array([1, 2, 3])
    em = np.zeros((n, 3))
    em[:, 1] = 0.5
    em[100:200, 1] = 0.01  # weak, but Viterbi keeps the lag through it
    ok = np.ones((n, 3), bool)
    ok[100:200] = False
    committed, gap, low, high = _committed_segments(
        em, lags, penalty=5.0, margin=3.0, window_ok=ok
    )
    assert np.all(committed[:100] == 2) and np.all(committed[200:] == 2)
    off = slice(100, 200)
    assert np.isnan(committed[off]).all() and np.isnan(gap[off]).all()
    assert np.isnan(low[off]).all() and np.isnan(high[off]).all()
    assert gap[0] == pytest.approx(0.5 * 100)


def test_margins_are_nan_wherever_the_path_abstains():
    rng = np.random.default_rng(3)
    n = 1500
    x, y = rng.normal(size=n), rng.normal(size=n)
    y[1:][600:900] += 0.8 * x[:-1][600:900]  # on only in the middle
    g = np.zeros((2, 2, 4), dtype=int)
    g[0, 1, 1] = 1
    res = SimpleNamespace(cg_tig=g, var_names=["a", "b"])
    prof = lead_lag_profile(res, pd.DataFrame({"a": x, "b": y}), max_lag=3)
    key = ("a", "b")
    path = prof.lag_paths[key]
    low, high = prof.plausible_lags[key]
    off = np.isnan(path)
    assert np.isnan(prof.segment_gap[key][off]).all()
    assert np.isnan(low[off]).all() and np.isnan(high[off]).all()
    assert np.isfinite(prof.segment_gap[key][~off]).all()


def test_phase_table_drops_an_incomplete_final_cycle():
    rng = np.random.default_rng(0)
    T = 12 * 40 + 5
    x = rng.normal(size=T)
    y = np.r_[0.0, 0.7 * x[:-1]] + rng.normal(size=T)
    a = phase_lag_table(x, y, max_lag=3, n_perm=50)
    b = phase_lag_table(x[: 12 * 40], y[: 12 * 40], max_lag=3, n_perm=50)
    np.testing.assert_allclose(a.corr, b.corr, equal_nan=True)
    np.testing.assert_allclose(a.pvalue_fwer, b.pvalue_fwer, equal_nan=True)


def test_phase_table_with_no_finite_cell_does_not_crash():
    tab = phase_lag_table(np.ones(240), np.ones(240), max_lag=2, n_perm=20)
    assert np.isnan(tab.corr).all() and np.isnan(tab.pvalue_fwer).all()
    assert tab.n_null == 0


@pytest.mark.parametrize(
    "kw", [{"period": 12.5}, {"max_lag": 2.5}, {"n_perm": 9.9}, {"min_shift": 1.5}]
)
def test_phase_table_rejects_non_integer_options(kw):
    x = np.random.default_rng(0).normal(size=240)
    with pytest.raises(ValueError, match="integer"):
        phase_lag_table(x, x, **kw)


def test_profile_rejects_a_non_integer_max_lag():
    x, y = _pair(n=400)
    g = np.zeros((2, 2, 3), dtype=int)
    g[0, 1, 2] = 1
    res = SimpleNamespace(cg_tig=g, var_names=["a", "b"])
    with pytest.raises(ValueError, match="max_lag"):
        lead_lag_profile(res, pd.DataFrame({"a": x, "b": y}), max_lag=6.5)


def test_robust_with_instability_warns():
    x, y = _pair(n=400)
    g = np.zeros((2, 2, 3), dtype=int)
    g[0, 1, 2] = 1
    res = SimpleNamespace(cg_tig=g, var_names=["a", "b"])
    with pytest.warns(UserWarning, match="held fixed"):
        lead_lag_profile(
            res,
            pd.DataFrame({"a": x, "b": y}),
            max_lag=3,
            robust=True,
            instability=True,
            n_boot=5,
        )


@pytest.mark.parametrize("ev", ["pearson", "auto"])
def test_weighted_step_scores_track_the_weighted_window_score(ev):
    # the penalty is spread by each step's normalized share of the window's fit
    # weight, so heterogeneous weights do not over-allocate it
    x, y = _pair(n=2000, coup=0.3)
    sw = np.random.default_rng(5).uniform(0.1, 1.0, size=x.size)
    w = 100
    _, em = step_emissions(x, y, 4, w, evidence=ev, sample_weight=sw)
    _, surf = lag_evidence(x, y, 4, w, evidence=ev, penalized=True, sample_weight=sw)
    mid = np.arange(400, 1600)
    window_sum = np.array([em[t - w // 2 : t + w // 2].sum(axis=0) for t in mid])
    assert np.all(np.abs((window_sum - surf[mid]).mean(axis=0)) < 0.5)


@pytest.mark.parametrize("scale", [1e-12, 1e12])
def test_polynomial_evidence_does_not_depend_on_the_weight_scale(scale):
    x, y = _pair()
    sw = np.random.default_rng(2).uniform(0.2, 1.0, size=x.size)
    _, a = lag_evidence(x, y, 4, 60, evidence="poly", sample_weight=sw)
    _, b = lag_evidence(x, y, 4, 60, evidence="poly", sample_weight=scale * sw)
    np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-8)


def test_huber_weights_do_not_depend_on_the_data_scale():
    x, y = _pair()
    a = huber_weights(x, y, None, 60, "poly")
    b = huber_weights(x, 1e8 * y, None, 60, "poly")
    np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-9)


def test_instability_does_not_depend_on_the_weight_scale():
    x, y = _pair(n=500)
    sw = np.random.default_rng(4).uniform(0.2, 1.0, size=x.size)
    kw = dict(max_lag=4, n_boot=19, evidence="poly", seed=0)
    a = lag_instability(x, y, sample_weight=sw, **kw)
    b = lag_instability(x, y, sample_weight=1e9 * sw, **kw)
    assert a.best_lag == b.best_lag
    assert a.tail_probability == pytest.approx(b.tail_probability)


def test_phase_table_reports_dropped_samples_and_checks_ranges():
    x = np.random.default_rng(0).normal(size=12 * 20 + 7)
    tab = phase_lag_table(x, x, max_lag=2, n_perm=10)
    assert (tab.n_used, tab.n_dropped) == (240, 7)
    with pytest.raises(ValueError, match="phase0"):
        phase_lag_table(x, x, phase0=12)
    with pytest.raises(ValueError, match="max_lag"):
        phase_lag_table(x, x, max_lag=12 * 18)
    with pytest.raises(ValueError, match="seed"):
        phase_lag_table(x, x, seed=1.5)


def _clean_pair(n=600, seed=0):
    # low noise, so residual sums are small and absolute floors would bite
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    y = 1e-3 * rng.normal(size=n)
    y[2:] += 0.9 * x[:-2]
    return x, y


@pytest.mark.parametrize("ev", ["pearson", "poly", "partial", "auto"])
@pytest.mark.parametrize("scale", [1e-12, 1e12])
def test_weight_scale_leaves_evidence_unchanged_on_a_clean_pair(ev, scale):
    x, y = _clean_pair()
    sw = np.random.default_rng(6).uniform(0.2, 1.0, size=x.size)
    _, a = lag_evidence(x, y, 4, 60, evidence=ev, penalized=True, sample_weight=sw)
    _, b = lag_evidence(
        x, y, 4, 60, evidence=ev, penalized=True, sample_weight=scale * sw
    )
    np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("ev", ["pearson", "poly", "auto"])
@pytest.mark.parametrize("scale", [1e-12, 1e12])
def test_weight_scale_leaves_step_scores_unchanged_on_a_clean_pair(ev, scale):
    x, y = _clean_pair()
    sw = np.random.default_rng(7).uniform(0.2, 1.0, size=x.size)
    _, a = step_emissions(x, y, 4, 60, evidence=ev, sample_weight=sw)
    _, b = step_emissions(x, y, 4, 60, evidence=ev, sample_weight=scale * sw)
    np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-6)


def test_auto_instability_does_not_depend_on_the_weight_scale():
    x, y = _pair(n=500)
    sw = np.random.default_rng(8).uniform(0.2, 1.0, size=x.size)
    kw = dict(max_lag=4, n_boot=19, evidence="auto", seed=0)
    a = lag_instability(x, y, sample_weight=sw, **kw)
    b = lag_instability(x, y, sample_weight=1e-12 * sw, **kw)
    assert a.best_lag == b.best_lag
    assert a.tail_probability == pytest.approx(b.tail_probability)


@pytest.mark.parametrize("kernel", ["boxcar", "gaussian"])
def test_a_remote_large_weight_does_not_change_a_local_window(kernel):
    from causalts.experimental.leadlag.core import _Win

    n, window = 400, 40
    valid = np.ones(n)
    flat = _Win(n, window, kernel, np.ones(n)).size(valid)
    w = np.ones(n)
    w[5] = 1e12  # far outside the window centred on 200
    remote = _Win(n, window, kernel, w).size(valid)
    assert remote[200] == pytest.approx(flat[200], rel=1e-6)
    if kernel == "boxcar":
        assert flat[200] == pytest.approx(window)
