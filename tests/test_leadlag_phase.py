# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Phase-indexed lead-lag table."""

import numpy as np
import pytest

from causalts.experimental.leadlag import phase_lag_table


def _gated(n_years=120, seed=0):
    """Cause in any month Jan-Jun drives the effect in June only (lag 5..0)."""
    rng = np.random.default_rng(seed)
    T = 12 * n_years
    x = rng.normal(size=T)
    y = rng.normal(size=T)
    for t in range(T):
        if t % 12 == 5:  # June
            y[t] += 0.4 * x[t - 5 : t + 1].sum() if t >= 5 else 0.0
    return x, y


def test_calendar_gated_lag_lands_in_june():
    x, y = _gated()
    tab = phase_lag_table(x, y, period=12, max_lag=11, n_perm=199, seed=1)
    best = {s: (tgt, lag, p) for s, tgt, lag, _, p in tab.best()}
    for s in range(6):  # Jan..Jun sources all land in June
        assert best[s][0] == 5 and best[s][1] == 5 - s and best[s][2] < 0.05


def test_no_dependence_gives_no_small_pvalues_beyond_chance():
    rng = np.random.default_rng(3)
    x, y = rng.normal(size=1200), rng.normal(size=1200)
    tab = phase_lag_table(x, y, period=12, max_lag=5, n_perm=99, seed=0)
    assert np.nanmean(tab.pvalue < 0.01) < 0.05


def test_inputs_are_validated():
    with pytest.raises(ValueError):
        phase_lag_table(np.zeros(10), np.zeros(9))
    with pytest.raises(ValueError):
        phase_lag_table(np.r_[np.nan, np.zeros(9)], np.zeros(10))
    tab = phase_lag_table(*_gated(10), n_perm=0)
    assert np.isnan(tab.pvalue).all() and np.isfinite(tab.corr).any()


def test_phase_table_reports_bh_adjusted_pvalues():
    from causalts.experimental.leadlag import phase_lag_table

    rng = np.random.default_rng(0)
    x, y = rng.normal(size=600), rng.normal(size=600)
    t = phase_lag_table(x, y, period=12, max_lag=4, n_perm=99)
    ok = np.isfinite(t.pvalue)
    assert t.qvalue.shape == t.pvalue.shape
    assert np.all(t.qvalue[ok] >= t.pvalue[ok] - 1e-12)


def test_phase_table_qvalues_match_scipy_bh():
    stats = pytest.importorskip("scipy.stats")
    if not hasattr(stats, "false_discovery_control"):
        pytest.skip("scipy < 1.11")
    rng = np.random.default_rng(1)
    t = phase_lag_table(
        rng.normal(size=480), rng.normal(size=480), max_lag=3, n_perm=49
    )
    ok = np.isfinite(t.pvalue)
    ref = stats.false_discovery_control(t.pvalue[ok], method="bh")
    assert np.allclose(t.qvalue[ok], ref)


def _persistent(n_years, seed, phi=0.97):
    rng = np.random.default_rng(seed)
    out = np.zeros(12 * n_years)
    for t in range(1, out.size):
        out[t] = phi * out[t - 1] + rng.normal()
    return out - out.mean()


def test_shift_null_controls_familywise_errors_under_persistence():
    # independent but strongly persistent series: shuffling single years would make
    # many cells look significant; one whole-cycle shift for the whole table does not
    hits = 0
    for s in range(30):
        t = phase_lag_table(
            _persistent(50, 2 * s), _persistent(50, 2 * s + 1), max_lag=4
        )
        hits += bool(np.nanmin(t.pvalue_fwer) < 0.05)
    assert hits <= 4  # nominal 5% of 30 = 1.5; binomial slack


def test_gated_lag_survives_the_familywise_correction():
    x, y = _gated(300)
    t = phase_lag_table(x, y, period=12, max_lag=11)
    assert t.n_null == 300 - 2 * 2 + 1
    for s in range(6):
        assert t.pvalue_fwer[s, 5 - s] < 0.05
