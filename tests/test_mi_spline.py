# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""mi_impute(model="spline") and the nonlinear MI path end to end."""

import warnings

import numpy as np
import pandas as pd
import pytest

import causalts.imputation._spline as spl
from causalts.cdnots.phase3_utils import run_cdnots
from causalts.cedar.discovery import run_cedar
from causalts.ci_tests.mi_pooled import MIPooledCIT
from causalts.ci_tests.parcorr_gpu import ParCorrGPU
from causalts.ci_tests.pyRcot_gpu import RCOTGPU
from causalts.imputation import mi_impute
from causalts.tigramite_discovery import run_pcmciplus

FAST = {"m": 3, "seed": 1, "n_sweeps": 4}


def _quiet(fn, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*a, **k)


def _golden_df():
    rng = np.random.default_rng(7)
    T = 80
    z = rng.standard_normal(T)
    x = 0.8 * z + rng.standard_normal(T)
    y = np.roll(x, 1) * 0.5 + rng.standard_normal(T)
    X = np.column_stack([x, y, z])
    X[rng.random(T) < 0.3, 2] = np.nan
    X[rng.random(T) < 0.1, 0] = np.nan
    return pd.DataFrame(X, columns=list("xyz"))


def _nonlin(seed, T=150, rate=0.3):
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(T)
    x = np.tanh(2 * z) + 0.5 * rng.standard_normal(T)
    y = 0.6 * (z**2 - 1) + 0.5 * rng.standard_normal(T)
    obs = np.column_stack([x, y, z])
    obs[rng.random(T) < rate, 2] = np.nan
    return pd.DataFrame(obs, columns=list("xyz"))


# ------------------------------------------------------------ VAR unchanged


def test_var_default_unchanged():
    df = _golden_df()
    a = mi_impute(df, m=3, seed=11, n_lags=2)
    b = mi_impute(df, m=3, seed=11, n_lags=2, model="var", n_sweeps=50)
    for fa, fb in zip(a, b):
        pd.testing.assert_frame_equal(fa, fb)
        assert "mi_spline" not in fa.attrs
    # values from the BVAR imputer before the spline option, same call
    want = [-60.125912503339364, -54.44123301097268, -55.4931150283242]
    got = [float(f.to_numpy().sum()) for f in a]
    assert got == pytest.approx(want, rel=1e-10)


# --------------------------------------------------------------- the model


def test_ns_basis_is_linear_beyond_the_boundary_knots():
    knots = np.array([-1.0, -0.3, 0.0, 0.4, 1.2])
    for x in (np.linspace(1.5, 9.0, 20), np.linspace(-9.0, -1.5, 20)):
        B = spl._ns_nonlin(x, knots)
        assert B.shape == (20, 3)
        np.testing.assert_allclose(np.diff(B, n=2, axis=0), 0.0, atol=1e-8)
    # and genuinely nonlinear inside
    inside = spl._ns_nonlin(np.linspace(-0.9, 1.1, 20), knots)
    assert np.abs(np.diff(inside, n=2, axis=0)).max() > 1e-4


def test_spline_keeps_observed_cells_and_is_seeded():
    df = _nonlin(0)
    a = _quiet(mi_impute, df, m=3, seed=5, n_lags=1, n_sweeps=5, model="spline")
    b = _quiet(mi_impute, df, m=2, seed=5, n_lags=1, n_sweeps=5, model="spline")
    c = _quiet(mi_impute, df, m=2, seed=6, n_lags=1, n_sweeps=5, model="spline")
    obs = ~df.isna().to_numpy()
    for f in a:
        assert not f.isna().any().any()
        np.testing.assert_array_equal(f.to_numpy()[obs], df.to_numpy()[obs])
        assert f.attrs["mi_spline"]["sweeps"] == 5
    # copy k depends on (seed, k) only, not on m
    for fa, fb in zip(a, b):
        pd.testing.assert_frame_equal(fa, fb)
    assert not np.array_equal(a[0].to_numpy(), c[0].to_numpy())
    assert not np.array_equal(a[0].to_numpy(), a[1].to_numpy())


def test_spline_default_sweeps():
    df = _nonlin(1, T=60)
    f = _quiet(mi_impute, df, m=2, seed=0, n_lags=1, model="spline")
    assert f[0].attrs["mi_spline"]["sweeps"] == 100


def test_spline_extrapolates_linearly_into_the_tail():
    # y = 2x; y missing wherever x is in its top 15% (beyond the upper knot of
    # the observed range): the draws continue the line, not a flat tail
    rng = np.random.default_rng(3)
    T = 300
    x = rng.standard_normal(T)
    y = 2.0 * x + 0.1 * rng.standard_normal(T)
    obs = np.column_stack([x, y])
    tail = x > np.quantile(x, 0.85)
    obs[tail, 1] = np.nan
    df = pd.DataFrame(obs, columns=["x", "y"])
    fr = _quiet(mi_impute, df, m=4, seed=0, n_lags=0, n_sweeps=30, model="spline")
    imputed = np.mean([f["y"].to_numpy()[tail] for f in fr], axis=0)
    slope = np.polyfit(x[tail], imputed, 1)[0]
    assert slope == pytest.approx(2.0, abs=0.3)
    assert np.abs(imputed - 2.0 * x[tail]).mean() < 0.3


def test_spline_uses_exog():
    rng = np.random.default_rng(4)
    T = 150
    C = np.linspace(0, 1, T)
    x = 4.0 * C + 0.3 * rng.standard_normal(T)
    y = rng.standard_normal(T)
    obs = np.column_stack([x, y])
    gap = rng.random(T) < 0.3
    obs[gap, 0] = np.nan
    df = pd.DataFrame(obs, columns=["x", "y"])
    fr = _quiet(
        mi_impute, df, m=3, seed=0, n_lags=1, n_sweeps=20, exog=C, model="spline"
    )
    imputed = np.mean([f["x"].to_numpy()[gap] for f in fr], axis=0)
    assert np.corrcoef(imputed, C[gap])[0, 1] > 0.9


def test_forced_linear_spline_matches_var(monkeypatch):
    # With every input linear the spline model is a Gaussian VAR (DAG
    # factorisation): its posterior predictive of the gaps matches "var".
    monkeypatch.setattr(spl, "_SPLINE_NL_MAXLAG", -1)
    rng = np.random.default_rng(8)
    T = 200
    z = np.zeros(T)
    for t in range(1, T):
        z[t] = 0.6 * z[t - 1] + rng.standard_normal()
    x = 0.8 * z + 0.6 * rng.standard_normal(T)
    obs = np.column_stack([x, z])
    gap = rng.random(T) < 0.4
    obs[gap, 1] = np.nan
    df = pd.DataFrame(obs, columns=["x", "z"])
    kw = {"m": 30, "seed": 0, "n_lags": 1}
    lin = np.stack(
        [f["z"].to_numpy()[gap] for f in _quiet(mi_impute, df, **kw, model="spline")]
    )
    var = np.stack([f["z"].to_numpy()[gap] for f in _quiet(mi_impute, df, **kw)])
    assert np.corrcoef(lin.mean(0), var.mean(0))[0, 1] > 0.95
    assert lin.std(0).mean() == pytest.approx(var.std(0).mean(), rel=0.15)


def test_forced_linear_spline_calibration_matches_var(monkeypatch):
    # Small conditional-independence null (x _||_ y | z, 40% gaps in z),
    # pooled ParCorr: the linear-only spline rejects like the VAR imputer.
    monkeypatch.setattr(spl, "_SPLINE_NL_MAXLAG", -1)
    rej = {"var": 0, "spline": 0}
    R = 30
    for r in range(R):
        rng = np.random.default_rng(1000 + r)
        T = 120
        z = rng.standard_normal(T)
        X = np.column_stack([z + rng.standard_normal(T), z + rng.standard_normal(T), z])
        obs = X.copy()
        obs[rng.random(T) < 0.4, 2] = np.nan
        df = pd.DataFrame(obs)
        for model in rej:
            fr = _quiet(mi_impute, df, m=5, seed=r, n_lags=1, n_sweeps=30, model=model)
            w = MIPooledCIT(ParCorrGPU(np.zeros((4, 3)), device="cpu"), m=5)
            w.set_mi_data(obs, [f.to_numpy() for f in fr])
            rej[model] += w(0, 1, [2])[0] < 0.05
    assert rej["spline"] <= 4 and rej["var"] <= 4
    assert abs(rej["spline"] - rej["var"]) <= 3


def test_gaps_in_the_first_rows_have_a_proper_prior():
    # x is white noise unrelated to anything, missing in rows 0..p-1: its
    # descendants carry no information, so the draws follow the pre-sample
    # prior N(VAR-EM fill, 1) instead of wandering (an improper target).
    rng = np.random.default_rng(9)
    T = 200
    obs = np.column_stack([rng.standard_normal(T), rng.standard_normal(T)])
    obs[:2, 0] = np.nan
    obs[rng.random(T) < 0.2, 0] = np.nan
    df = pd.DataFrame(obs, columns=["x", "y"])
    fr = _quiet(mi_impute, df, m=40, seed=0, n_lags=2, n_sweeps=40, model="spline")
    head = np.array([f["x"].to_numpy()[:2] for f in fr])
    assert np.isfinite(head).all()
    assert np.abs(head.mean(axis=0)).max() < 0.6
    assert 0.6 < head.std(axis=0).min() and head.std(axis=0).max() < 1.6
    assert fr[0].attrs["mi_spline"]["head_missing"] == 2


def test_spline_single_column():
    # a VAR needs two variables, so a single series starts from interpolation
    df = pd.DataFrame({"x": [0.0, 1.0, None, 2.0, 3.0, 4.0, 5.0, 6.0]})
    fr = _quiet(mi_impute, df, model="spline", m=2, n_lags=1, n_sweeps=2)
    assert len(fr) == 2 and all(np.isfinite(f["x"]).all() for f in fr)
    assert all(f["x"].drop(index=2).equals(df["x"].drop(index=2)) for f in fr)
    # AR(1) draws centre near the truth at the gaps
    rng = np.random.default_rng(3)
    x = np.zeros(300)
    for t in range(1, 300):
        x[t] = 0.7 * x[t - 1] + rng.standard_normal()
    miss = rng.random(300) < 0.3
    obs = pd.DataFrame({"x": np.where(miss, np.nan, x)})
    fr = _quiet(mi_impute, obs, model="spline", m=10, n_lags=1, seed=1, n_sweeps=30)
    mean = np.mean([f["x"].to_numpy()[miss] for f in fr], axis=0)
    assert np.mean((mean - x[miss]) ** 2) < 0.6 * x.var()


def test_order_option_and_diagnostics():
    df = _nonlin(5, T=100)
    df.iloc[3:9, 0] = np.nan  # x: a 6-row gap, z: the most missing
    kw = {"m": 2, "seed": 0, "n_lags": 1, "n_sweeps": 4, "model": "spline"}
    a = _quiet(mi_impute, df, **kw)
    info = a[0].attrs["mi_spline"]
    assert info["order"] == ["z", "x", "y"]
    assert info["max_gap"]["x"] >= 6 and info["max_gap"]["y"] == 0
    assert set(info["acceptance"]) == {"x", "z"}
    for acc in info["acceptance"].values():
        assert 0 <= acc["independence"] <= 1 and 0 <= acc["random_walk"] <= 1
    assert set(info["outside_knots"]) == {"x", "z"}
    assert all(0 <= f <= 1 for f in info["outside_knots"].values())
    for order, want in [
        ("least_missing", ["y", "x", "z"]),
        ("given", ["x", "y", "z"]),
        (["y", "z", "x"], ["y", "z", "x"]),
        ([2, 0, 1], ["z", "x", "y"]),
    ]:
        b = _quiet(mi_impute, df, **kw, order=order)
        assert b[0].attrs["mi_spline"]["order"] == want
    # order changes the model, so the draws differ
    c = _quiet(mi_impute, df, **kw, order="given")
    assert not np.array_equal(a[0].to_numpy(), c[0].to_numpy())
    with pytest.raises(ValueError, match="order"):
        mi_impute(df, **{**kw, "order": "random"})
    with pytest.raises(ValueError, match="every column"):
        mi_impute(df, **{**kw, "order": ["x", "y"]})
    with pytest.raises(ValueError, match="applies to model"):
        mi_impute(df, m=2, order="given")


# -------------------------------------------------------------- validation


def test_bad_model_raises():
    df = _nonlin(0, T=40)
    with pytest.raises(ValueError, match="model must be"):
        mi_impute(df, m=2, model="rf")


@pytest.mark.parametrize(
    "kw",
    [
        {"model": "spline"},
        {"model": "var"},
        {"order": "given"},
        {"model": "spline", "order": ["y", "x"]},
    ],
)
def test_discovery_rejects_spline_and_points_to_standalone(kw):
    """The spline imputer is standalone only: impute='mi' takes no model/order."""
    from causalts.cdnots.phase3_utils import _mi_settings

    with pytest.raises(ValueError, match="standalone"):
        _mi_settings(kw, max_lag=1)


@pytest.mark.parametrize("runner", ["cdnots", "cedar", "pcmciplus"])
def test_discovery_entry_points_reject_spline(runner):
    if runner == "pcmciplus":
        pytest.importorskip("tigramite")
    df = _nonlin(2, T=80, rate=0.2)
    rcot = RCOTGPU(np.zeros((10, 3)), device="cpu")
    kw = {**FAST, "model": "spline", "pooling": "d2"}
    with pytest.raises(ValueError, match="standalone"):
        if runner == "cdnots":
            run_cdnots(df, rcot, num_lags=1, impute="mi", impute_kwargs=kw)
        elif runner == "cedar":
            run_cedar(df, rcot, max_lag=1, impute="mi", impute_kwargs=kw)
        else:
            run_pcmciplus(df, tau_max=1, ci_test=rcot, impute="mi", impute_kwargs=kw)


def test_standalone_spline_warns_experimental():
    from causalts.imputation import ExperimentalImputationWarning

    df = _nonlin(1, T=60, rate=0.2)
    for _ in range(2):  # shown every time, not only once per session
        with pytest.warns(ExperimentalImputationWarning, match="experimental"):
            mi_impute(df, model="spline", m=2, n_sweeps=2)


def test_spline_falls_back_when_var_em_start_cannot_fit():
    """A long gap leaves VAR-EM unfittable; the spline must still return copies
    (VAR-EM is only its starting value), as model='var' does."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": [0.1] + [np.nan] * 18 + [0.2], "y": rng.normal(size=20)})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        copies = mi_impute(df, model="spline", m=2, n_lags=2, n_sweeps=2)
    assert len(copies) == 2
    assert all(np.isfinite(c.to_numpy()).all() for c in copies)
    for c in copies:
        assert c.loc[0, "x"] == 0.1 and c.loc[19, "x"] == 0.2
        assert c.attrs["mi_spline"]["init"] == "interpolation (VAR-EM failed)"
    with pytest.warns(UserWarning, match="starting fill failed"):
        mi_impute(df, model="spline", m=2, n_lags=2, n_sweeps=2)
