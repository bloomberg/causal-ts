# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Input validation, window semantics and reporting of the delay module."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from causalts.experimental.leadlag import (
    GENERATORS,
    best_lag,
    calibrate,
    lag_evidence,
    lag_instability,
    lead_lag_profile,
    run_validation_suite,
)
from causalts.experimental.leadlag.core import _window_bounds
from causalts.experimental.leadlag.validation import _clopper_pearson
from causalts.plotting import phase_links_from_lags


def _pair(n=600, seed=0, lag=3):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    y = 0.3 * rng.normal(size=n)
    y[lag:] += x[:-lag]
    return x, y


def _fake(df, edges, max_lag=6):
    d = df.shape[1]
    g = np.zeros((d, d, max_lag + 1), dtype=int)
    for i, j, k in edges:
        g[i, j, k] = 1
    return SimpleNamespace(
        cg_tig=g, var_names=list(df.columns), c_node_names=[], _df=df
    )


def test_window_has_exactly_window_samples_in_the_interior():
    lo, hi = _window_bounds(100, 20)
    interior = slice(10, 90)
    assert np.all((hi - lo)[interior] == 20)
    assert (hi - lo)[0] < 20 and (hi - lo)[-1] < 20  # shrinks at the edges


def test_parameter_validation():
    x, y = _pair(100)
    with pytest.raises(ValueError, match="smaller than the series"):
        best_lag(x, y, max_lag=100)
    with pytest.raises(ValueError, match="min_lag"):
        lag_evidence(x, y, max_lag=2, window=20, min_lag=5)
    with pytest.raises(ValueError, match="window"):
        lag_evidence(x, y, max_lag=3, window=101)
    with pytest.raises(ValueError, match="window"):
        lag_evidence(x, y, max_lag=3, window=1)
    with pytest.raises(ValueError, match="block"):
        lag_instability(x, y, max_lag=3, block=0, n_boot=5)
    with pytest.raises(ValueError, match="n_boot"):
        lag_instability(x, y, max_lag=3, n_boot=-1)
    with pytest.raises(ValueError, match="penalty"):
        lag_instability(x, y, max_lag=3, penalty=-1.0, n_boot=5)


def test_drift_result_records_window():
    x, y = _pair(400)
    res = lag_instability(x, y, max_lag=5, window=40, n_boot=9)
    assert res.window == 40


def test_lag_score_is_roughly_window_invariant():
    x, y = _pair(1500)
    df = pd.DataFrame({"a": x, "b": y})
    res = _fake(df, [(0, 1, 3)])
    s_small = lead_lag_profile(res, window=60).table["lag_score"].iloc[0]
    s_large = lead_lag_profile(res, window=240).table["lag_score"].iloc[0]
    assert s_small > 0
    assert abs(s_small - s_large) / s_large < 0.2


def test_profile_keeps_parameters_and_rejects_mismatched_columns():
    x, y = _pair(400)
    df = pd.DataFrame({"a": x, "b": y})
    res = _fake(df, [(0, 1, 3)])
    prof = lead_lag_profile(res, window=50, seed=7)
    assert prof.params["window"] == 50 and prof.params["seed"] == 7
    assert prof.params["n_samples"] == 400
    # same width, different names: positional match is allowed
    renamed = df.rename(columns={"a": "u", "b": "v"})
    with pytest.warns(UserWarning, match="matching by position"):
        assert lead_lag_profile(res, renamed).table["best_predictive_lag"].iloc[0] == 3
    # wider frame without the graph variables: refuse to guess
    wide = renamed.assign(extra=0.0)
    with pytest.raises(ValueError, match="cannot match the graph variables"):
        lead_lag_profile(res, wide)


def test_duplicate_column_labels_are_matched_by_position():
    """Cedar accepts repeated labels; df[names] would expand them and misalign edges."""
    rng = np.random.default_rng(3)
    n = 800
    first, second = rng.normal(size=n), rng.normal(size=n)
    target = 0.3 * rng.normal(size=n)
    target[2:] += second[:-2]  # depends on the SECOND column labelled "a", lag 2
    df = pd.DataFrame(np.column_stack([first, second, target]), columns=["a", "a", "c"])
    g = np.zeros((3, 3, 4), dtype=int)
    g[1, 2, 2] = 1
    res = SimpleNamespace(cg_tig=g, var_names=["a", "a", "c"], c_node_names=[], _df=df)
    row = lead_lag_profile(res).table.iloc[0]
    assert row["best_predictive_lag"] == 2 and row["lag_score"] > 0.05
    # a wider frame with duplicate labels cannot be matched safely
    with pytest.raises(ValueError, match="duplicate labels"):
        lead_lag_profile(res, df.assign(extra=0.0))


def test_source_indexed_links_skip_targets_beyond_the_series():
    links = phase_links_from_lags([1, 1, 1], period=4, indexed_by="source")
    assert links.sum() == 2  # the last sample would land at t=3, outside the series


def test_clopper_pearson_interval_is_exact_and_ordered():
    low, high = _clopper_pearson(0, 80)
    assert low == 0.0 and 0.03 < high < 0.06
    low, high = _clopper_pearson(5, 100)
    assert low < 0.05 < high
    assert _clopper_pearson(100, 100)[1] == 1.0


def test_calibrate_reports_binomial_interval():
    out = calibrate("reference", n=400, n_seeds=4, n_boot=9)
    assert out["rate_low"] <= out["rejection_rate"] <= out["rate_high"]


def test_limitation_generators_are_flagged_and_skipped_by_default():
    limits = [k for k, g in GENERATORS.items() if g.limitation]
    assert {"changing_persistence", "changing_lag_weights"} <= set(limits)
    default = run_validation_suite(n=400, n_seeds=2, n_boot=9, generators=["drift"])
    assert list(default.generator) == ["drift"]
    full = run_validation_suite(
        n=400,
        n_seeds=2,
        n_boot=9,
        generators=["changing_persistence"],
        include_limitations=True,
    )
    assert pd.isna(full["passes"].iloc[0])
    assert full["limitation"].iloc[0] != ""


def test_huber_weights_per_step_lag_matches_constant_and_spares_lag_changes():
    from causalts.experimental.leadlag.core import huber_weights

    rng = np.random.default_rng(3)
    n = 1200
    x = rng.normal(size=n)
    y = 0.3 * rng.normal(size=n)
    y[1:600] += x[:599]  # lag 1, then lag 4
    y[600:] += x[596:-4]
    y[[100, 900]] += 25.0  # two spikes
    w1 = huber_weights(x, y, 1, 120, evidence="pearson")
    assert np.allclose(w1, huber_weights(x, y, np.full(n, 1), 120, evidence="pearson"))
    lag_t = np.where(np.arange(n) < 600, 1, 4)
    w = huber_weights(x, y, lag_t, 120, evidence="pearson")
    assert w[100] < 0.2 and w[900] < 0.2  # spikes lose influence
    # with the per-step lag the samples after the change are explained
    late = slice(700, 1100)
    assert np.median(w[late]) == 1.0 and np.mean(w[late]) > np.mean(w1[late])


def test_huber_weights_include_own_lags_where_the_evidence_does():
    from causalts.experimental.leadlag.core import huber_weights

    rng = np.random.default_rng(5)
    n = 2000
    x = rng.normal(size=n)
    y = np.zeros(n)
    for t in range(1, n):  # persistent target: AR(0.95) plus a lag-2 edge
        y[t] = 0.95 * y[t - 1] + rng.normal()
    y[2:] += 0.3 * x[:-2]
    for ev in ("partial", "partial_poly", "auto"):
        w = huber_weights(x, y, 2, 200, evidence=ev)
        w0 = huber_weights(x, y, 2, 200, evidence=ev, n_own=0)
        # with own lags in the fit, persistence the evidence explains is no longer
        # down-weighted as if it were outliers
        assert np.mean(w < 1) < 0.17 < np.mean(w0 < 1)
        assert w.mean() > w0.mean()
    # pearson and a basis-filtered 'auto' have no own lags in their evidence
    wp = huber_weights(x, y, 2, 200, evidence="pearson")
    assert np.array_equal(wp, huber_weights(x, y, 2, 200, evidence="pearson", n_own=0))


def test_repeated_labels_keep_one_surface_and_path_per_edge():
    rng = np.random.default_rng(5)
    n = 800
    first, second = rng.normal(size=n), rng.normal(size=n)
    target = 0.3 * rng.normal(size=n)
    target[1:] += first[:-1]
    target[3:] += second[:-3]
    df = pd.DataFrame(np.column_stack([first, second, target]), columns=["a", "a", "c"])
    g = np.zeros((3, 3, 4), dtype=int)
    g[0, 2, 1] = g[1, 2, 3] = 1
    res = SimpleNamespace(cg_tig=g, var_names=["a", "a", "c"], c_node_names=[], _df=df)
    prof = lead_lag_profile(res)
    assert list(prof.table["cause"]) == ["a[0]", "a[1]"]
    assert (
        set(prof.lag_surfaces) == set(prof.lag_paths) == {("a[0]", "c"), ("a[1]", "c")}
    )
    assert list(prof.table["best_predictive_lag"]) == [1, 3]


def test_cross_fitted_score_uses_the_huber_weights():
    from causalts.experimental.leadlag.core import blocked_lag_selection

    rng = np.random.default_rng(6)
    n = 1200
    x = rng.normal(size=n)
    y = 0.5 * rng.normal(size=n)
    y[2:] += 0.6 * x[:-2]
    y[rng.choice(n, 30, replace=False)] += 25.0  # spikes no lag explains
    kw = dict(max_lag=4, window=150, penalized=True)
    plain = blocked_lag_selection(x, y, **kw)
    ones = blocked_lag_selection(x, y, sample_weight=np.ones(n), **kw)
    np.testing.assert_allclose(plain[1], ones[1])
    with pytest.raises(ValueError, match="one value per sample"):
        blocked_lag_selection(x, y, sample_weight=np.ones(n - 1), **kw)
    df = pd.DataFrame({"x": x, "y": y})
    g = np.zeros((2, 2, 5), dtype=int)
    g[0, 1, 2] = 1
    res = SimpleNamespace(cg_tig=g, var_names=["x", "y"], c_node_names=[], _df=df)
    on = lead_lag_profile(res, cross_fit=True, huber=True).table.iloc[0]
    off = lead_lag_profile(res, cross_fit=True, huber=False).table.iloc[0]
    assert on["cf_lag_score"] != pytest.approx(off["cf_lag_score"])
    assert on["cf_lag_score"] > off["cf_lag_score"]


def test_generated_labels_do_not_collide_with_existing_names():
    from causalts.experimental.leadlag.profile import _edge_labels

    labels = _edge_labels(["a", "a", "a[1]", "y"])
    assert labels == ["a[0]", "a[1]'", "a[1]", "y"]
    assert len(set(labels)) == len(labels)


@pytest.mark.parametrize("evidence", ["pearson", "partial", "auto", "poly"])
def test_default_window_fits_the_evidence_model_on_short_series(evidence):
    from causalts.experimental.leadlag import best_lag

    rng = np.random.default_rng(8)
    n = 80
    x = rng.normal(size=n)
    y = 0.5 * rng.normal(size=n)
    y[1:] += x[:-1]
    lag, _ = best_lag(x, y, max_lag=1, prewhiten=False, evidence=evidence)
    assert lag == 1
    df = pd.DataFrame({"x": x, "y": y})
    g = np.zeros((2, 2, 2), dtype=int)
    g[0, 1, 1] = 1
    res = SimpleNamespace(cg_tig=g, var_names=["x", "y"], c_node_names=[], _df=df)
    prof = lead_lag_profile(res, evidence=evidence, prewhiten=False)
    assert prof.table.iloc[0]["best_predictive_lag"] == 1


def test_alias_scan_stays_inside_a_short_filtered_series():
    rng = np.random.default_rng(9)
    n = 80
    x = rng.normal(size=n)
    y = 0.5 * rng.normal(size=n)
    y[1:] += x[:-1]
    df = pd.DataFrame({"x": x, "y": y})
    g = np.zeros((2, 2, 2), dtype=int)
    g[0, 1, 1] = 1
    res = SimpleNamespace(cg_tig=g, var_names=["x", "y"], c_node_names=[], _df=df)
    row = lead_lag_profile(res, max_lag=78, window=79).table.iloc[0]
    assert row["graph_lags"] == [1]


def test_short_cross_fit_folds_keep_scored_training_samples():
    from causalts.experimental.leadlag.core import blocked_lag_selection

    rng = np.random.default_rng(11)
    n = 100
    x = rng.normal(size=n)
    y = 0.01 * rng.normal(size=n)
    y[3:] += x[:-3]
    chosen, _ = blocked_lag_selection(x, y, max_lag=20, window=20)
    assert chosen == [3, 3]


def test_profile_cross_fit_names_the_fold_size_it_needs():
    rng = np.random.default_rng(16)
    n = 60
    x = rng.normal(size=n)
    y = 0.3 * rng.normal(size=n)
    y[12:] += x[:-12]
    df = pd.DataFrame({"x": x, "y": y})
    g = np.zeros((2, 2, 13), dtype=int)
    g[0, 1, 12] = 1
    res = SimpleNamespace(cg_tig=g, var_names=["x", "y"], c_node_names=[], _df=df)
    with pytest.raises(ValueError, match="cross_fit needs folds of at least"):
        lead_lag_profile(res, cross_fit=True)
    assert len(lead_lag_profile(res).table) == 1  # without cross_fit it runs
