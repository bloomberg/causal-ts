# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Distributed-lag and sticky-HMM baselines for a time-varying lag."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from causalts.experimental.leadlag import (
    blocked_lag_selection,
    lag_evidence,
    lead_lag_profile,
    sticky_hmm_lags,
    tv_distributed_lag,
)


def _drift_pair(n=1500, seed=0, lags=(2, 5), noise=0.3):
    """Lag is lags[0] in the first half and lags[1] in the second."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    y = noise * rng.normal(size=n)
    half = n // 2
    for t in range(8, n):
        k = lags[0] if t < half else lags[1]
        y[t] += x[t - k]
    return x, y


def test_dlr_tracks_a_switching_lag():
    x, y = _drift_pair()
    res = tv_distributed_lag(x, y, max_lag=8, n_ar=1)
    first = res.peak_path[200:650]
    second = res.peak_path[850:1450]
    assert np.mean(first == 2) > 0.8
    assert np.mean(second == 5) > 0.8
    assert res.peak_prob.shape == res.coef.shape
    assert np.allclose(res.peak_prob[res.warmup :].sum(axis=1), 1.0)
    assert np.isnan(res.coef[: res.warmup]).all()


def test_dlr_is_scale_invariant():
    x, y = _drift_pair(800)
    a = tv_distributed_lag(x, y, max_lag=6, q=1e-4)
    b = tv_distributed_lag(1000 * x + 3, 0.01 * y - 2, max_lag=6, q=1e-4)
    assert np.allclose(a.coef, b.coef, atol=1e-6, equal_nan=True)


def test_dlr_ignores_changing_target_persistence():
    """Fixed lag 3, effect AR coefficient changes: the peak stays at 3."""
    rng = np.random.default_rng(1)
    n = 3000
    x = rng.normal(size=n)
    y = np.zeros(n)
    for t in range(3, n):
        a = 0.1 if t < n // 2 else 0.9
        y[t] = a * y[t - 1] + x[t - 3] + 0.3 * rng.normal()
    res = tv_distributed_lag(x, y, max_lag=8, n_ar=2)
    assert np.mean(res.peak_path[100:] == 3) > 0.9


def test_dlr_validation():
    x, y = _drift_pair(200)
    with pytest.raises(ValueError, match="max_lag"):
        tv_distributed_lag(x, y, max_lag=100)
    with pytest.raises(ValueError, match="same length"):
        tv_distributed_lag(x, y[:-1], max_lag=3)
    with pytest.raises(ValueError, match="n_ar"):
        tv_distributed_lag(x, y, max_lag=3, n_ar=-1)


def test_hmm_recovers_both_regimes_and_probabilities_sum_to_one():
    x, y = _drift_pair()
    res = sticky_hmm_lags(x, y, max_lag=8, prewhiten=False)
    assert np.allclose(res.posterior[res.warmup :].sum(axis=1), 1.0)
    assert np.mean(res.viterbi_path[200:650] == 2) > 0.9
    assert np.mean(res.viterbi_path[850:1450] == 5) > 0.9
    assert res.posterior.shape == (len(x), 9)


def test_hmm_picks_null_state_for_independent_series():
    rng = np.random.default_rng(2)
    x, y = rng.normal(size=1200), rng.normal(size=1200)
    res = sticky_hmm_lags(x, y, max_lag=5, prewhiten=False)
    assert np.mean(res.thresholded_path[res.warmup :] == -1) > 0.5


def test_hmm_validation():
    x, y = _drift_pair(200)
    with pytest.raises(ValueError, match="stay"):
        sticky_hmm_lags(x, y, max_lag=3, stay=0.3)
    with pytest.raises(ValueError, match="max_lag"):
        sticky_hmm_lags(x, y, max_lag=3, min_lag=5)


def test_cross_fit_score_removes_selection_bias_on_noise():
    """On independent series the in-sample best-lag score is inflated, held-out is not."""
    rng = np.random.default_rng(5)
    inflated, held = [], []
    for _ in range(20):
        x, y = rng.normal(size=1200), rng.normal(size=1200)
        _, ev = lag_evidence(x, y, 8, 120)
        inflated.append(ev.sum(axis=0).max() / (1200 * 120))
        held.append(blocked_lag_selection(x, y, 8, 120, prewhiten=False)[1].mean())
    assert np.mean(held) < np.mean(inflated)


def test_cross_fit_finds_the_stable_lag_and_validates():
    x, y = _drift_pair(1500, lags=(3, 3))
    chosen, score = blocked_lag_selection(x, y, 8, prewhiten=False, n_folds=3)
    assert chosen == [3, 3, 3] and score.shape == (3,) and score.min() > 0.1
    with pytest.raises(ValueError, match="n_folds"):
        blocked_lag_selection(x, y, 8, n_folds=1)
    with pytest.raises(ValueError, match="too few"):
        blocked_lag_selection(x[:100], y[:100], 8, window=80, n_folds=2)


def test_profile_cross_fit_columns():
    x, y = _drift_pair(1500, lags=(3, 3))
    df = pd.DataFrame({"a": x, "b": y})
    g = np.zeros((2, 2, 7), dtype=int)
    g[0, 1, 3] = 1
    res = SimpleNamespace(cg_tig=g, var_names=["a", "b"], c_node_names=[], _df=df)
    row = lead_lag_profile(res, cross_fit=True).table.iloc[0]
    assert (
        row["best_predictive_lag"] == 3
        and row["cf_agree"] == 1.0
        and row["cf_lag_score"] > 0.05
    )


def test_hmm_one_state_loglik_does_not_depend_on_stay():
    x, y = _drift_pair(400)
    a = sticky_hmm_lags(x, y, max_lag=3, min_lag=3, null_state=False, stay=0.6)
    b = sticky_hmm_lags(x, y, max_lag=3, min_lag=3, null_state=False, stay=0.99)
    assert np.isclose(a.loglik, b.loglik, rtol=1e-6)


def test_hmm_thresholded_path_is_separate_from_viterbi():
    rng = np.random.default_rng(2)
    x, y = rng.normal(size=1200), rng.normal(size=1200)
    res = sticky_hmm_lags(x, y, max_lag=5, prewhiten=False)
    w = res.warmup
    assert (res.viterbi_path[:w] == -2).all() and np.isnan(res.posterior[:w]).all()
    assert np.mean(res.viterbi_path[w:] == -1) < np.mean(res.thresholded_path[w:] == -1)


def test_dlr_wald_separates_effect_from_noise_and_allows_static_model():
    rng = np.random.default_rng(4)
    x = rng.normal(size=1000)
    noise = rng.normal(size=1000)
    res = tv_distributed_lag(x, noise, max_lag=4, n_ar=0, n_draws=0)
    assert res.peak_prob is None
    assert np.median(res.wald_p[res.warmup :]) > 0.05
    assert 0.0 in (res.q, res.q_other)
    xx, yy = _drift_pair(1000, lags=(3, 3))
    on = tv_distributed_lag(xx, yy, max_lag=4, n_ar=0, n_draws=0)
    assert np.median(on.wald_p[on.warmup :]) < 1e-6


def test_dlr_validation_extra():
    x, y = _drift_pair(300)
    with pytest.raises(ValueError, match="q_grid"):
        tv_distributed_lag(x, y, max_lag=3, q_grid=())
    with pytest.raises(ValueError, match="n_draws"):
        tv_distributed_lag(x, y, max_lag=3, n_draws=-1)
    with pytest.raises(ValueError, match="finite"):
        tv_distributed_lag(x, y, max_lag=3, controls=np.full(300, np.nan))


def test_cross_fit_window_is_sized_per_fold_and_needs_a_complete_window():
    x, y = _drift_pair(400, lags=(3, 3))
    # full-series default window (64) would exceed a 50-sample fold
    chosen, scores = blocked_lag_selection(
        x[:200], y[:200], 8, n_folds=4, prewhiten=False
    )
    assert len(chosen) == 4 and np.isfinite(scores).all()
    # a window equal to the fold leaves no complete position: refuse, never NaN
    with pytest.raises(ValueError, match="too few"):
        blocked_lag_selection(x, y, 8, window=200, n_folds=2)
    df = pd.DataFrame({"a": x[:200], "b": y[:200]})
    g = np.zeros((2, 2, 9), dtype=int)
    g[0, 1, 3] = 1
    res = SimpleNamespace(cg_tig=g, var_names=["a", "b"], c_node_names=[], _df=df)
    row = lead_lag_profile(res, cross_fit=True, n_folds=4).table.iloc[0]
    assert np.isfinite(row["cf_lag_score"])


def test_explicit_zero_max_lag_is_rejected_not_replaced():
    x, y = _drift_pair(300, lags=(3, 3))
    df = pd.DataFrame({"a": x, "b": y})
    g = np.zeros((2, 2, 5), dtype=int)
    g[0, 1, 3] = 1
    res = SimpleNamespace(cg_tig=g, var_names=["a", "b"], c_node_names=[], _df=df)
    with pytest.raises(ValueError):
        lead_lag_profile(res, max_lag=0)


def test_profile_validates_positions_up_front_and_uses_the_score_window():
    x, y = _drift_pair(1200, lags=(3, 3))
    df = pd.DataFrame({"a": x, "b": y})
    g = np.zeros((2, 2, 7), dtype=int)
    g[0, 1, 3] = 1
    res = SimpleNamespace(cg_tig=g, var_names=["a", "b"], c_node_names=[], _df=df)
    with pytest.raises(ValueError, match="no coordinates"):
        lead_lag_profile(res, positions={"a": (0.0, 0.0)})
    row = lead_lag_profile(res, cross_fit=True, window=80).table.iloc[0]
    _, scores = blocked_lag_selection(x, y, 6, window=80)
    assert np.isclose(row["cf_lag_score"], scores.mean(), rtol=0.2)


def test_profile_records_the_cross_fit_window():
    x, y = _drift_pair(200, lags=(3, 3))
    df = pd.DataFrame({"a": x, "b": y})
    g = np.zeros((2, 2, 9), dtype=int)
    g[0, 1, 3] = 1
    res = SimpleNamespace(cg_tig=g, var_names=["a", "b"], c_node_names=[], _df=df)
    prof = lead_lag_profile(res, cross_fit=True, n_folds=2)
    assert prof.params["cf_window"] == min(prof.params["window"], 2 * (100 - 8) // 3)


def test_conditioning_includes_directed_lag0_parents():
    rng = np.random.default_rng(8)
    n = 3000
    x = rng.normal(size=n)
    z = np.zeros(n)
    z[4:] = 2.0 * x[:-4] + 0.2 * rng.normal(size=n - 4)  # X(t-4) -> Z(t)
    y = 0.3 * rng.normal(size=n)
    y[2:] += x[:-2]  # X(t-2) -> Y(t)
    y += 3.0 * z  # Z(t) -> Y(t), contemporaneous
    df = pd.DataFrame({"x": x, "z": z, "y": y})
    g = np.zeros((3, 3, 7), dtype=int)
    g[0, 2, 2] = 1
    g[0, 1, 4] = 1
    g[1, 2, 0] = 1
    res = SimpleNamespace(cg_tig=g, var_names=["x", "z", "y"], c_node_names=[], _df=df)
    cond = lead_lag_profile(res, conditional=True).table
    row = cond[(cond.cause == "x") & (cond.effect == "y")].iloc[0]
    assert row["best_predictive_lag"] == 2


def test_cedar_context_node_that_shares_a_data_column_name():
    x, y = _drift_pair(600, lags=(3, 3))
    df = pd.DataFrame({"a": x, "C_lin": y})
    g = np.zeros((3, 3, 5), dtype=int)
    g[0, 1, 3] = 1
    res = SimpleNamespace(
        cg_tig=g,
        var_names=["a", "C_lin", "C_lin"],  # Cedar appended its own C_lin node
        c_node_names=["C_lin"],
        _df=df,
    )
    row = lead_lag_profile(res).table.iloc[0]
    assert (row["cause"], row["effect"], row["best_predictive_lag"]) == (
        "a",
        "C_lin",
        3,
    )


def test_cross_fit_selection_ignores_the_held_out_block():
    from causalts.experimental.leadlag.core import fit_ar, prewhiten_same

    x, y = _drift_pair(1800, lags=(3, 3))
    rng = np.random.default_rng(11)
    x2, y2 = x.copy(), y.copy()
    x2[:600] = np.cumsum(rng.normal(size=600))  # wrecks the autocorrelation of fold 0
    y2[:600] = rng.normal(size=600)
    a, _ = blocked_lag_selection(x, y, 8, window=100, n_folds=3)
    b, _ = blocked_lag_selection(x2, y2, 8, window=100, n_folds=3)
    assert a[0] == b[0]  # fold 0 is chosen on folds 1 and 2 with their own filter
    coef = fit_ar([x[600:1200], x[1200:]])
    c1, _ = prewhiten_same(x[:600], y[:600], coef=coef)
    c2, _ = prewhiten_same(x2[:600], y2[:600], coef=coef)
    assert not np.allclose(c1, c2)  # the supplied filter, not a refit, was applied
    with pytest.raises(ValueError, match="coef"):
        prewhiten_same(x, y, coef=np.zeros(5))


def test_cross_fit_purge_drops_training_samples_next_to_the_held_out_block():
    x, y = _drift_pair(1800, lags=(3, 3))
    # contaminate the end of fold 0 and the start of fold 2 around held-out fold 1
    x2, y2 = x.copy(), y.copy()
    rng = np.random.default_rng(12)
    x2[560:600], y2[560:600] = rng.normal(size=40), rng.normal(size=40)
    _, sc = blocked_lag_selection(x, y, 8, window=100, n_folds=3, purge=60)
    _, sd = blocked_lag_selection(x2, y2, 8, window=100, n_folds=3, purge=60)
    assert np.allclose(sc[1], sd[1])  # purged: the edge samples are never used
    with pytest.raises(ValueError, match="purge"):
        blocked_lag_selection(x, y, 8, window=100, n_folds=3, purge=-1)
    with pytest.raises(ValueError, match="purging"):
        blocked_lag_selection(x, y, 8, window=100, n_folds=3, purge=550)


def test_dlr_horizon_tuning_is_valid_and_not_larger_than_marginal_on_a_static_lag():
    x, y = _drift_pair(1500, lags=(3, 3))
    a = tv_distributed_lag(x, y, max_lag=6, n_draws=0)
    b = tv_distributed_lag(x, y, max_lag=6, n_draws=0, tune="horizon", horizon=40)
    assert b.q <= a.q + 1e-12
    assert np.mean(b.peak_path[b.warmup :] == 3) > 0.95
    with pytest.raises(ValueError, match="tune"):
        tv_distributed_lag(x, y, max_lag=6, tune="cv")
    with pytest.raises(ValueError, match="horizon"):
        tv_distributed_lag(x, y, max_lag=6, tune="horizon", horizon=0)


def test_cross_fit_controls_are_fitted_on_training_blocks_only():
    rng = np.random.default_rng(14)
    x, y = _drift_pair(1800, lags=(3, 3))
    z = rng.normal(size=1800)
    y = y + 2.0 * z
    y2 = y.copy()
    y2[:600] += 40.0 * z[:600]  # held-out fold 0 relates to z far more strongly
    a, _ = blocked_lag_selection(x, y, 8, window=100, n_folds=3, controls=z)
    b, sb = blocked_lag_selection(x, y2, 8, window=100, n_folds=3, controls=z)
    assert a[0] == b[0] == 3  # chosen on folds 1 and 2 with their own coefficient
    with pytest.raises(ValueError, match="controls"):
        blocked_lag_selection(x, y, 8, window=100, n_folds=3, controls=z[:-1])


def test_partial_evidence_ignores_changing_target_persistence_but_sees_drift():
    from causalts.experimental.leadlag import GENERATORS, lag_instability

    persist, drift = [], []
    for seed in range(6):
        x, y, _ = GENERATORS["changing_persistence"].func(3000, seed)
        persist.append(
            lag_instability(x, y, max_lag=8, n_boot=39, evidence="partial", seed=seed)
        )
        x, y, _ = GENERATORS["drift"].func(3000, seed)
        drift.append(
            lag_instability(x, y, max_lag=8, n_boot=39, evidence="partial", seed=seed)
        )
    plain = lag_instability(
        *GENERATORS["changing_persistence"].func(3000, 0)[:2], max_lag=8, n_boot=9
    )
    assert np.mean([r.tail_probability < 0.05 for r in persist]) <= 0.2
    assert np.mean([r.tail_probability < 0.05 for r in drift]) == 1.0
    assert (
        np.median([r.instability_per_n for r in persist])
        < plain.instability_per_n + 1e-9
    )


def test_partial_evidence_is_scale_invariant_and_rejects_unknown_names():
    from causalts.experimental.leadlag import lag_evidence

    x, y = _drift_pair(600, lags=(3, 3))
    _, a = lag_evidence(x, y, 6, 100, evidence="partial", degree=2)
    _, b = lag_evidence(40 * x, 0.01 * y, 6, 100, evidence="partial", degree=2)
    assert np.allclose(a, b, atol=1e-6)
    assert a.sum(axis=0).argmax() + 1 == 3
    with pytest.raises(ValueError, match="evidence"):
        lag_evidence(x, y, 6, 100, evidence="nope")


def test_partial_evidence_is_zero_for_a_constant_effect():
    from causalts.experimental.leadlag import lag_evidence

    rng = np.random.default_rng(21)
    cause = rng.normal(size=400)
    _, ev = lag_evidence(cause, np.zeros(400), 6, 40, evidence="partial", degree=2)
    assert np.all(np.isfinite(ev)) and ev.max() < 1e-6
    chosen, scores = blocked_lag_selection(
        cause, np.zeros(400), 6, window=40, n_folds=2, evidence="partial", degree=2
    )
    assert scores.max() < 1e-6


def test_hmm_skips_the_prewhitening_start_up_rows():
    from causalts.experimental.leadlag import sticky_hmm_lags

    rng = np.random.default_rng(10)
    x = rng.normal(size=60)
    y = 0.1 * rng.normal(size=60)
    y[3:] += x[:-3]
    on = sticky_hmm_lags(x, y, max_lag=8)
    off = sticky_hmm_lags(x, y, max_lag=8, prewhiten=False)
    assert on.warmup == 10 and off.warmup == 8
    assert np.isnan(on.posterior[:10]).all() and np.isfinite(on.posterior[10:]).all()
    assert (on.viterbi_path[:10] == -2).all()
