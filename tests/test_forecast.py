# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Behaviour tests for graph-informed forecasting (causalts.effects.forecast)."""

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor

from causalts.effects.forecast import (
    CausalForecaster,
    _ARWrapper,
    _build_feature_matrix,
    _detect_seasonal_period,
    _fit_auto_ets,
    get_causal_parents,
)


def _var_data(T=400, seed=0):
    """x(t) = 0.5 x(t-1) + e;  y(t) = 0.8 x(t-1) - 0.3 y(t-1) + 0.1 e."""
    rng = np.random.default_rng(seed)
    x = np.zeros(T)
    y = np.zeros(T)
    for t in range(1, T):
        x[t] = 0.5 * x[t - 1] + rng.standard_normal()
        y[t] = 0.8 * x[t - 1] - 0.3 * y[t - 1] + 0.1 * rng.standard_normal()
    graph = np.zeros((2, 2, 2), dtype=np.int8)
    graph[0, 0, 1] = 1  # x(t-1) -> x(t)
    graph[0, 1, 1] = 1  # x(t-1) -> y(t)
    graph[1, 1, 1] = 1  # y(t-1) -> y(t)
    return graph, pd.DataFrame({"x": x, "y": y})


# ---------------------------------------------------------------------------
# get_causal_parents
# ---------------------------------------------------------------------------


def test_get_causal_parents_by_index_and_name():
    g = np.zeros((3, 3, 3), dtype=int)
    g[0, 2, 1] = 1
    g[1, 2, 0] = 1
    g[2, 2, 2] = 1  # lagged self-loop is a real parent
    g[2, 2, 0] = 1  # lag-0 self-loop is not
    names = ["a", "b", "c"]

    expected = [("a", 1), ("b", 0), ("c", 2)]
    assert get_causal_parents(g, 2, names) == expected
    assert get_causal_parents(g, "c", names) == expected
    assert get_causal_parents(g, 0, names) == []


def test_get_causal_parents_default_names():
    g = np.zeros((2, 2, 2), dtype=int)
    g[0, 1, 1] = 1
    assert get_causal_parents(g, 1) == [("X0", 1)]
    assert get_causal_parents(g, "X1") == [("X0", 1)]
    with pytest.raises(ValueError):
        get_causal_parents(g, "missing")


def test_get_causal_parents_max_lag_zero():
    g = np.zeros((2, 2, 1), dtype=int)
    g[0, 1, 0] = 1
    assert get_causal_parents(g, 1, ["a", "b"]) == [("a", 0)]


# ---------------------------------------------------------------------------
# _build_feature_matrix
# ---------------------------------------------------------------------------


def test_build_feature_matrix_columns_and_alignment():
    df = pd.DataFrame(
        {"x": np.arange(6.0), "y": np.arange(6.0) * 10, "e": -np.arange(6.0)}
    )
    X, y = _build_feature_matrix(df, [("x", 2), ("y", 0)], "y", ["e"])

    assert list(X.columns) == ["x_lag2", "y", "exog_e"]
    assert len(X) == len(y) == 4  # first two rows lost to the lag-2 shift
    np.testing.assert_array_equal(X["x_lag2"], [0.0, 1.0, 2.0, 3.0])
    np.testing.assert_array_equal(y, [20.0, 30.0, 40.0, 50.0])
    np.testing.assert_array_equal(X["exog_e"], [-2.0, -3.0, -4.0, -5.0])


def test_build_feature_matrix_drops_rows_with_nan_target():
    df = pd.DataFrame({"x": np.arange(5.0), "y": [0.0, 1.0, np.nan, 3.0, 4.0]})
    X, y = _build_feature_matrix(df, [("x", 1)], "y")
    np.testing.assert_array_equal(y, [1.0, 3.0, 4.0])
    np.testing.assert_array_equal(X["x_lag1"], [0.0, 2.0, 3.0])


def test_build_feature_matrix_requires_predictors():
    df = pd.DataFrame({"y": np.arange(5.0)})
    with pytest.raises(ValueError, match="No causal parents found for 'y'"):
        _build_feature_matrix(df, [], "y")


# ---------------------------------------------------------------------------
# Univariate fallback helpers
# ---------------------------------------------------------------------------


def test_detect_seasonal_period_finds_planted_period():
    t = np.arange(240)
    rng = np.random.default_rng(0)
    y = np.sin(2 * np.pi * t / 12) + 0.05 * rng.standard_normal(240)
    assert _detect_seasonal_period(y) == 12


def test_detect_seasonal_period_none_for_noise_and_short_series():
    rng = np.random.default_rng(1)
    assert _detect_seasonal_period(rng.standard_normal(300)) is None
    assert _detect_seasonal_period(np.arange(9.0)) is None


@pytest.mark.parametrize("y", [np.arange(60.0), np.full(60, 3.0)])
def test_detect_seasonal_period_none_for_constant_differences(y):
    """Constant differences give a NaN ACF: no season, not an IndexError."""
    with np.errstate(invalid="ignore", divide="ignore"):
        assert _detect_seasonal_period(y) is None


# T = 34, so the candidate periods are 4..11. The ACF of the differences is
# exactly 5/12 at lags 6 and 12; statsmodels' FFT ACF puts lag 12 one ulp
# above lag 6, and the old detector (global argmax, then the range check)
# returned None for it.
SEASONAL_TIE = np.array(
    [0.0, 1, 2, 3, 4, 4, 6, 7, 8, 9, 9, 9, 11, 11, 12, 13, 14, 14, 16, 18, 19]
    + [20, 21, 22, 24, 25, 26, 27, 28, 28, 30, 31, 32, 33],
    dtype=float,
)


def _bumped_acf(monkeypatch, lag):
    """Make the ACF at ``lag`` one ulp larger, as an FFT ACF can."""
    from causalts.utils import _tsa

    real = _tsa.acf

    def acf(x, nlags):
        ac = real(x, nlags=nlags)
        ac[lag] = np.nextafter(ac[lag], np.inf)
        return ac

    monkeypatch.setattr(_tsa, "acf", acf)


def test_detect_seasonal_period_ignores_last_bit_acf_differences(monkeypatch):
    assert _detect_seasonal_period(SEASONAL_TIE) == 6
    # An out-of-range multiple one ulp above the period is a tie, not a peak.
    _bumped_acf(monkeypatch, 12)
    assert _detect_seasonal_period(SEASONAL_TIE) == 6


@pytest.mark.parametrize(
    "lag,ac_lag,expected",
    [
        (9, np.nextafter(0.3, 1.0), 6),  # near ties: the smallest lag
        (9, 0.3 * (1 + 1e-13), 6),
        (9, 0.3 * (1 + 1e-9), 9),  # a real peak
        (15, np.nextafter(0.3, 1.0), 6),  # out of range (T // 3 = 13) but tied
        (15, 0.3 * (1 + 1e-9), None),  # out of range and larger: no season
        (3, 0.3 * (1 - 1e-13), 6),  # a tied lag below 4 does not hide 6
        (3, np.nextafter(0.3, 1.0), 6),
        (3, 0.3 * (1 + 1e-9), None),  # a real peak below 4: no season
        (9, 0.3 * (1 + 0.9e-12), 6),  # either side of the 1e-12 boundary
        (9, 0.3 * (1 + 1.1e-12), 9),
    ],
)
def test_detect_seasonal_period_tie_rule(monkeypatch, lag, ac_lag, expected):
    from causalts.utils import _tsa

    def acf(x, nlags):
        ac = np.zeros(nlags + 1)
        ac[0], ac[6], ac[lag] = 1.0, 0.3, ac_lag
        return ac

    monkeypatch.setattr(_tsa, "acf", acf)
    assert _detect_seasonal_period(np.arange(40.0)) == expected


def test_detect_seasonal_period_threshold_applies_to_the_returned_lag(monkeypatch):
    # Lag 15 (out of range) reaches the threshold; lag 6 ties with it but sits
    # just below the threshold, so there is no season.
    from causalts.utils import _tsa

    def acf(x, nlags):
        ac = np.zeros(nlags + 1)
        ac[0], ac[6], ac[15] = 1.0, 0.2 * (1 - 5e-13), 0.2
        return ac

    monkeypatch.setattr(_tsa, "acf", acf)
    assert _detect_seasonal_period(np.arange(40.0)) is None


@pytest.mark.parametrize("max_period", [0, 1])
def test_detect_seasonal_period_without_candidate_lags(max_period):
    y = np.random.default_rng(0).standard_normal(40).cumsum()
    assert _detect_seasonal_period(y, max_period=max_period) is None


@pytest.mark.parametrize("bump", [False, True])
def test_seasonal_tie_selects_the_seasonal_ets_end_to_end(monkeypatch, bump):
    # Without a period the fallback picks a non-seasonal model; with the
    # period 6 the additive-seasonal ETS wins, whichever ACF breaks the tie.
    from causalts.utils._ets import HoltWintersResult

    y = SEASONAL_TIE
    assert getattr(_fit_auto_ets(y, None), "seasonal_period", None) is None
    if bump:
        _bumped_acf(monkeypatch, 12)
    g = np.zeros((2, 2, 2), dtype=int)
    g[0, 1, 1] = 1  # x is a parentless root: univariate fallback
    df = pd.DataFrame({"x": y, "y": np.random.default_rng(0).standard_normal(34)})
    model = CausalForecaster(g, var_names=["x", "y"]).fit(df).exog_models_["x"]
    assert isinstance(model, HoltWintersResult)
    assert model.seasonal_period == 6


def test_fit_auto_ets_extrapolates_linear_trend():
    rng = np.random.default_rng(2)
    t = np.arange(120.0)
    y = 0.5 * t + 0.1 * rng.standard_normal(120)
    model = _fit_auto_ets(y)
    fc = np.asarray(model.forecast(10))
    truth = 0.5 * np.arange(120.0, 130.0)
    assert fc.shape == (10,)
    np.testing.assert_allclose(fc, truth, atol=1.0)


def test_fit_auto_ets_short_series_falls_back_to_ar1():
    y = np.array([1.0, 2.0, 1.5, 2.5, 2.0])
    model = _fit_auto_ets(y)
    assert isinstance(model, _ARWrapper)
    assert np.isfinite(model.aic)
    fv = model.fittedvalues
    assert fv.shape == (5,)
    assert np.isnan(fv[0]) and np.isfinite(fv[1:]).all()
    assert np.isfinite(model.forecast(3)).all()


# ---------------------------------------------------------------------------
# CausalForecaster: fitting and in-sample behaviour
# ---------------------------------------------------------------------------


def test_fit_recovers_var_coefficients():
    graph, df = _var_data()
    fc = CausalForecaster(graph, var_names=df.columns).fit(df)

    assert set(fc.models_) == {"x", "y"}
    assert fc.parents_["y"] == [("x", 1), ("y", 1)]
    np.testing.assert_allclose(fc.models_["y"].coef_, [0.8, -0.3], atol=0.05)
    np.testing.assert_allclose(fc.models_["x"].coef_, [0.5], atol=0.1)

    imp = fc.feature_importance("y")
    assert list(imp.columns) == ["parent", "lag", "importance"]
    assert list(imp["parent"]) == ["x", "y"]  # sorted by |coef|, descending
    assert list(imp["lag"]) == [1, 1]
    np.testing.assert_allclose(imp["importance"], [0.8, 0.3], atol=0.05)


def test_predict_beats_persistence_out_of_sample():
    graph, df = _var_data(T=500, seed=3)
    train, test = df.iloc[:400], df.iloc[400:]
    fc = CausalForecaster(graph, var_names=df.columns).fit(train)

    pred = fc.predict(test, targets=["y"])
    assert list(pred.columns) == ["y"]
    assert pred.index.equals(test.index)
    assert np.isnan(pred["y"].iloc[0])  # no lag available for the first row

    y_true = test["y"].to_numpy()[1:]
    mse_model = np.mean((pred["y"].to_numpy()[1:] - y_true) ** 2)
    mse_naive = np.mean((test["y"].to_numpy()[:-1] - y_true) ** 2)
    assert mse_model < 0.1 * mse_naive

    scores = fc.score(test)
    assert scores["y"] > 0.9
    assert 0.0 < scores["x"] < 0.6  # AR(1) with phi=0.5: R^2 ~ 0.25


def test_default_targets_and_univariate_fallback():
    rng = np.random.default_rng(4)
    T = 200
    x = np.zeros(T)
    for t in range(1, T):
        x[t] = 0.8 * x[t - 1] + rng.standard_normal()
    y = np.r_[0.0, 1.5 * x[:-1]] + 0.1 * rng.standard_normal(T)
    df = pd.DataFrame({"x": x, "y": y})
    g = np.zeros((2, 2, 2), dtype=int)
    g[0, 1, 1] = 1  # only y has a parent

    fc = CausalForecaster(g, var_names=["x", "y"]).fit(df)
    assert list(fc.models_) == ["y"]
    assert list(fc.exog_models_) == ["x"]  # parentless root gets AR/ETS
    assert repr(fc) == "CausalForecaster(causal=1, exog_ets=1, model=LinearRegression)"

    pred = fc.predict(df)
    assert list(pred.columns) == ["x", "y"]
    assert pred["x"].notna().sum() > T // 2
    assert fc.score(df)["x"] > 0.4  # AR(1) with phi=0.8: R^2 ~ 0.64

    no_fb = CausalForecaster(g, var_names=["x", "y"], exog_fallback=False).fit(df)
    assert no_fb.exog_models_ == {}
    with pytest.raises(ValueError, match="No model fitted for 'x'"):
        no_fb.predict(df, targets=["x"])


def test_fallback_skips_series_shorter_than_four():
    g = np.zeros((2, 2, 2), dtype=int)
    g[0, 1, 1] = 1
    df = pd.DataFrame(
        {"x": [1.0, np.nan, 2.0, np.nan, np.nan, 3.0], "y": np.arange(6.0)}
    )
    fc = CausalForecaster(g, var_names=["x", "y"]).fit(df)
    assert "x" not in fc.exog_models_


def test_include_contemp_false_drops_lag0_parents():
    rng = np.random.default_rng(5)
    x = rng.standard_normal(100)
    df = pd.DataFrame({"x": x, "y": 2.0 * x, "z": np.r_[0.0, x[:-1]]})
    g = np.zeros((3, 3, 2), dtype=int)
    g[0, 1, 0] = 1  # x(t) -> y(t), contemporaneous only
    g[0, 2, 1] = 1  # x(t-1) -> z(t)

    with_c = CausalForecaster(g, var_names=["x", "y", "z"], exog_fallback=False)
    with_c.fit(df)
    assert with_c.parents_["y"] == [("x", 0)]
    np.testing.assert_allclose(with_c.models_["y"].coef_, [2.0])

    no_c = CausalForecaster(
        g, var_names=["x", "y", "z"], include_contemp=False, exog_fallback=False
    ).fit(df)
    assert "y" not in no_c.models_
    assert no_c.parents_["z"] == [("x", 1)]


def test_model_template_is_cloned_not_fitted():
    graph, df = _var_data(T=150)
    template = LinearRegression()
    fc = CausalForecaster(graph, var_names=df.columns, model=template).fit(df)
    assert not hasattr(template, "coef_")
    assert fc.models_["x"] is not fc.models_["y"]
    assert fc.models_["x"] is not template


def test_feature_importance_tree_and_unsupported_models():
    graph, df = _var_data(T=150)
    rf = CausalForecaster(
        graph,
        var_names=df.columns,
        model=RandomForestRegressor(n_estimators=10, random_state=0),
    ).fit(df)
    imp = rf.feature_importance("y")
    assert set(imp["parent"]) == {"x", "y"}
    assert imp["importance"].sum() == pytest.approx(1.0)
    # x(t-1) carries most of the signal for y(t).
    assert imp["parent"].iloc[0] == "x"

    knn = CausalForecaster(
        graph, var_names=df.columns, model=KNeighborsRegressor(n_neighbors=3)
    ).fit(df)
    imp = knn.feature_importance("y")
    assert len(imp) == 2
    assert imp["importance"].isna().all()

    with pytest.raises(ValueError, match="No model fitted for 'nope'"):
        knn.feature_importance("nope")


# ---------------------------------------------------------------------------
# CausalForecaster: multi-step forecasting
# ---------------------------------------------------------------------------


def test_forecast_horizon_requires_lagged_only_models():
    graph, df = _var_data(T=100)
    graph[0, 1, 0] = 1  # x(t) -> y(t)
    fc = CausalForecaster(graph, var_names=df.columns).fit(df)
    with pytest.raises(ValueError, match=r"x -> y.*include_contemp=False"):
        fc.forecast_horizon(df, horizon=3)


def test_forecast_horizon_default_include_contemp_with_lagged_graph():
    # include_contemp=True is the default; a graph without lag-0 edges has
    # nothing contemporaneous, so the class docstring example must run.
    graph, df = _var_data(T=300, seed=6)
    default = CausalForecaster(graph, var_names=df.columns).fit(df)
    lagged = CausalForecaster(graph, var_names=df.columns, include_contemp=False)
    lagged.fit(df)
    pd.testing.assert_frame_equal(
        default.forecast_horizon(df, horizon=4), lagged.forecast_horizon(df, horizon=4)
    )


@pytest.mark.parametrize(
    "horizon,exc", [(0, ValueError), (-1, ValueError), (1.5, TypeError)]
)
def test_forecast_horizon_validates_horizon_up_front(horizon, exc):
    """Every model, not only univariate fallbacks, refuses a bad horizon."""
    graph, df = _var_data(T=300, seed=6)
    fc = CausalForecaster(graph, var_names=df.columns, include_contemp=False)
    fc.fit(df)
    with pytest.raises(exc, match="horizon"):
        fc.forecast_horizon(df, horizon=horizon)
    assert fc.forecast_horizon(df, horizon=np.int64(2)).shape[0] == 2


def test_forecast_horizon_ignores_lag0_edges_into_unfitted_targets():
    graph, df = _var_data(T=200, seed=3)
    graph[0, 1, 0] = 1  # x(t) -> y(t), but only x is fitted
    fc = CausalForecaster(graph, var_names=df.columns, exog_fallback=False)
    fc.fit(df, targets=["x"])
    assert fc.forecast_horizon(df, horizon=2).shape == (2, 1)


def test_forecast_horizon_continues_datetime_index():
    graph, df = _var_data(T=300)
    df.index = pd.date_range("2024-01-01", periods=len(df), freq="D", name="date")
    fc = CausalForecaster(graph, var_names=df.columns).fit(df)
    out = fc.forecast_horizon(df, horizon=3)
    expected = pd.date_range("2024-10-27", periods=3, freq="D", name="date")
    pd.testing.assert_index_equal(out.index, expected)


def test_forecast_horizon_infers_datetime_freq():
    # Dates read from a CSV carry no freq; a regular spacing is inferred,
    # an irregular one falls back to positions.
    graph, df = _var_data(T=300)
    df.index = pd.DatetimeIndex(
        pd.bdate_range("2024-01-01", periods=len(df)).tolist(), name="date"
    )
    assert df.index.freq is None
    fc = CausalForecaster(graph, var_names=df.columns).fit(df)
    out = fc.forecast_horizon(df, horizon=3)
    last = df.index[-1]
    expected = pd.bdate_range(last, periods=4, name="date")[1:]
    pd.testing.assert_index_equal(out.index, expected, check_exact=True)

    dates = df.index.tolist()
    dates[5] = dates[5] + pd.Timedelta(hours=1)
    df.index = pd.DatetimeIndex(dates, name="date")
    with pytest.warns(UserWarning, match="no set or inferable frequency"):
        out = fc.forecast_horizon(df, horizon=3)
    pd.testing.assert_index_equal(out.index, pd.RangeIndex(3, name="date"))


def test_forecast_horizon_continues_period_index():
    graph, df = _var_data(T=300)
    df.index = pd.period_range("2000-01", periods=len(df), freq="M", name="month")
    fc = CausalForecaster(graph, var_names=df.columns).fit(df)
    out = fc.forecast_horizon(df, horizon=2)
    expected = pd.period_range("2025-01", periods=2, freq="M", name="month")
    pd.testing.assert_index_equal(out.index, expected)


def test_forecast_horizon_continues_range_index_step():
    graph, df = _var_data(T=300)
    df.index = pd.RangeIndex(10, 10 + 5 * len(df), 5, name="t")
    fc = CausalForecaster(graph, var_names=df.columns).fit(df)
    out = fc.forecast_horizon(df, horizon=3)
    pd.testing.assert_index_equal(out.index, pd.RangeIndex(1510, 1525, 5, name="t"))

    df.index = pd.RangeIndex(len(df))
    out = fc.forecast_horizon(df, horizon=3)
    assert list(out.index) == [300, 301, 302]

    # Downsampling leaves a stop that is not the next value.
    sub = df.reset_index(drop=True).iloc[::7]
    assert (sub.index[-1], sub.index.stop) == (294, 300)
    out = fc.forecast_horizon(sub, horizon=2)
    assert list(out.index) == [301, 308]


def test_forecast_horizon_positions_for_other_indexes():
    graph, df = _var_data(T=300)
    df.index = pd.Index([f"r{i}" for i in range(len(df))], name="row")
    fc = CausalForecaster(graph, var_names=df.columns).fit(df)
    out = fc.forecast_horizon(df, horizon=3)
    pd.testing.assert_index_equal(out.index, pd.RangeIndex(3, name="row"))


def test_forecast_horizon_iterates_fitted_equations():
    graph, df = _var_data(T=300, seed=6)
    fc = CausalForecaster(graph, var_names=df.columns, include_contemp=False)
    fc.fit(df)

    out = fc.forecast_horizon(df, horizon=4)
    assert out.shape == (4, 2)
    assert list(out.columns) == ["x", "y"]

    # Reproduce the recursion by hand from the fitted coefficients.
    mx, my = fc.models_["x"], fc.models_["y"]
    x_prev, y_prev = df["x"].iloc[-1], df["y"].iloc[-1]
    for h in range(4):
        x_new = mx.intercept_ + mx.coef_[0] * x_prev
        y_new = my.intercept_ + my.coef_[0] * x_prev + my.coef_[1] * y_prev
        assert out["x"].iloc[h] == pytest.approx(x_new)
        assert out["y"].iloc[h] == pytest.approx(y_new)
        x_prev, y_prev = x_new, y_new


def test_forecast_horizon_subset_of_targets_matches_full_forecast():
    # y depends on x, so forecasting only y must still roll x forward.
    graph, df = _var_data(T=300, seed=6)
    fc = CausalForecaster(graph, var_names=df.columns, include_contemp=False)
    fc.fit(df)
    full = fc.forecast_horizon(df, horizon=4)
    only_y = fc.forecast_horizon(df, horizon=4, targets=["y"])
    assert list(only_y.columns) == ["y"]
    assert np.isfinite(only_y["y"]).all()
    np.testing.assert_allclose(only_y["y"], full["y"])


def test_forecast_horizon_uses_univariate_fallback_for_roots():
    rng = np.random.default_rng(7)
    T = 300
    x = np.zeros(T)
    for t in range(1, T):
        x[t] = 0.7 * x[t - 1] + rng.standard_normal()
    df = pd.DataFrame({"x": x})
    g = np.zeros((1, 1, 2), dtype=int)  # no parents at all
    fc = CausalForecaster(g, var_names=["x"], include_contemp=False).fit(df)
    assert fc.models_ == {}
    assert list(fc.exog_models_) == ["x"]

    out = fc.forecast_horizon(df, horizon=20)
    assert out.shape == (20, 1)
    expected = np.asarray(fc.exog_models_["x"].forecast(20))
    np.testing.assert_allclose(out["x"].to_numpy(), expected)
    assert np.isfinite(expected).all()


def test_forecast_horizon_nan_when_history_shorter_than_lag():
    g = np.zeros((2, 2, 4), dtype=int)
    g[0, 1, 3] = 1
    rng = np.random.default_rng(8)
    df = pd.DataFrame({"x": rng.standard_normal(50), "y": rng.standard_normal(50)})
    fc = CausalForecaster(
        g, var_names=["x", "y"], include_contemp=False, exog_fallback=False
    ).fit(df)
    out = fc.forecast_horizon(df.iloc[:2], horizon=1)
    assert np.isnan(out["y"].iloc[0])


# ---------------------------------------------------------------------------
# Exogenous regressors
# ---------------------------------------------------------------------------


def _exog_data(T=200, seed=9):
    rng = np.random.default_rng(seed)
    e = rng.standard_normal(T)
    x = rng.standard_normal(T)
    y = np.r_[0.0, x[:-1]] + 2.0 * e + 0.05 * rng.standard_normal(T)
    g = np.zeros((2, 2, 2), dtype=int)
    g[0, 1, 1] = 1  # x(t-1) -> y(t)
    return g, pd.DataFrame({"x": x, "y": y}), pd.DataFrame({"e": e})


def test_exog_fit_predict_and_score():
    g, df, exog = _exog_data()
    fc = CausalForecaster(g, var_names=["x", "y"]).fit(df, exog=exog)

    # With exog every variable gets a regression model; no AR/ETS fallback.
    assert set(fc.models_) == {"x", "y"}
    assert fc.exog_models_ == {}
    assert fc.exog_cols_ == ["e"]
    assert "exog_features=1" in repr(fc)
    np.testing.assert_allclose(fc.models_["y"].coef_, [1.0, 2.0], atol=0.05)
    imp = fc.feature_importance("y")
    assert imp["parent"].iloc[0] == "exog_e"
    assert imp["lag"].iloc[0] == 0

    assert fc.score(df, exog=exog)["y"] > 0.99
    pred = fc.predict(df, exog=exog)
    np.testing.assert_allclose(pred["y"].iloc[1:], df["y"].iloc[1:], atol=0.25)

    with pytest.raises(ValueError, match="provide exog= to predict"):
        fc.predict(df)
    with pytest.raises(ValueError, match="provide exog= to score"):
        fc.score(df)


def test_exog_forecast_horizon_uses_future_values():
    g, df, exog = _exog_data()
    fc = CausalForecaster(g, var_names=["x", "y"], include_contemp=False)
    fc.fit(df, exog=exog)

    with pytest.raises(ValueError, match="provide exog_future"):
        fc.forecast_horizon(df, horizon=2)
    with pytest.raises(ValueError, match="at least 3 rows"):
        fc.forecast_horizon(df, horizon=3, exog_future=pd.DataFrame({"e": [1.0]}))

    future = pd.DataFrame({"e": [1.0, -1.0, 0.0]})
    out = fc.forecast_horizon(df, horizon=3, exog_future=future)
    # y(T+1) = x(T) + 2 e(T+1); x has no parents so its forecast is its mean ~ 0.
    assert out["y"].iloc[0] == pytest.approx(df["x"].iloc[-1] + 2.0, abs=0.15)
    assert out["y"].iloc[1] == pytest.approx(-2.0, abs=0.3)
    assert out["y"].iloc[2] == pytest.approx(0.0, abs=0.3)

    # exog enters at lag 0 by design; it must not trip the lag-0 guard.
    fc_default = CausalForecaster(g, var_names=["x", "y"]).fit(df, exog=exog)
    pd.testing.assert_frame_equal(
        fc_default.forecast_horizon(df, horizon=3, exog_future=future), out
    )


def test_predict_stays_aligned_after_interior_nan():
    # Regression: predictions were written as one contiguous block after
    # dropping NaN rows, shifting every prediction after a gap by one row.
    rng = np.random.default_rng(10)
    x = rng.standard_normal(60)
    df = pd.DataFrame({"x": x, "y": np.r_[0.0, 2.0 * x[:-1]]})
    g = np.zeros((2, 2, 2), dtype=int)
    g[0, 1, 1] = 1
    fc = CausalForecaster(g, var_names=["x", "y"], exog_fallback=False).fit(df)

    gappy = df.copy()
    gappy.loc[10, "x"] = np.nan  # x(10) feeds y(11) only
    gappy.loc[30, "y"] = np.nan  # an unknown target value needs no feature
    pred = fc.predict(gappy, targets=["y"])["y"].to_numpy()

    assert np.flatnonzero(np.isnan(pred)).tolist() == [0, 11]
    ok = ~np.isnan(pred)
    np.testing.assert_allclose(pred[ok], df["y"].to_numpy()[ok], atol=1e-8)


def test_fit_auto_ets_fits_every_ar_candidate(monkeypatch):
    # Every AR candidate must fit; the try/except in _fit_auto_ets would otherwise
    # hide a break in the AR fit.
    from causalts.utils import _tsa

    real = _tsa.ar_fit
    fitted_lags = []

    def spy(y, p):
        res = real(y, p)
        fitted_lags.append(p)
        return res

    monkeypatch.setattr(_tsa, "ar_fit", spy)
    _fit_auto_ets(np.random.default_rng(0).standard_normal(120))
    # The best_model-is-None fallback only uses lags=1, so 2 and 3 prove the
    # candidate loop itself fitted.
    assert {1, 2, 3} <= set(fitted_lags)


def test_fit_auto_ets_warns_when_every_ar_candidate_fails(monkeypatch):
    from causalts.utils import _tsa

    real = _tsa.ar_fit

    def broken(y, p):
        if len(y) < 120:  # candidates fit on the training split
            raise TypeError("simulated break")
        return real(y, p)

    monkeypatch.setattr(_tsa, "ar_fit", broken)
    with pytest.warns(RuntimeWarning, match="every AR candidate failed"):
        _fit_auto_ets(np.random.default_rng(0).standard_normal(120))


def _noisy_seasonal(seed=924, T=120):
    t = np.arange(T)
    rng = np.random.default_rng(seed)
    return 2 * np.sin(2 * np.pi * t / 12) + 0.03 * t + 0.5 * rng.normal(size=T)


def test_fit_auto_ets_keeps_the_seasonal_winner():
    """The seasonal candidate wins the held-out comparison by far here; its full
    refit stopped on a failed line search (SciPy 1.17), was dropped, and an AR
    model came back without a warning. statsmodels kept the seasonal fit."""
    import warnings

    from causalts.utils._ets import HoltWintersResult

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = _fit_auto_ets(_noisy_seasonal(), 12)
    assert isinstance(model, HoltWintersResult) and model.seasonal_period == 12


@pytest.mark.parametrize("scale", [1.0, 1e200])
def test_fit_auto_ets_warns_when_the_winner_fails_to_refit(monkeypatch, scale):
    """A winner that cannot be refitted on the full series is reported (with a
    finite held-out RMSE, also at extreme scale), and the runner-up (not
    whichever candidate happened to be refitted earlier) is used."""
    from causalts.utils import _ets

    real = _ets.fit_holt_winters
    y = _noisy_seasonal() * scale

    def refit_fails(series, **cfg):
        if len(series) == len(y) and cfg.get("seasonal_period"):
            raise _ets.ETSConvergenceError("simulated refit failure")
        return real(series, **cfg)

    monkeypatch.setattr(_ets, "fit_holt_winters", refit_fails)
    with pytest.warns(
        RuntimeWarning, match=r"ETS\(trend, season 12\).*failed to refit"
    ) as rec:
        model = _fit_auto_ets(y, 12)
    msg = str(next(w.message for w in rec if "failed to refit" in str(w.message)))
    rmse = float(msg.split("held-out RMSE ")[1].split(")")[0])
    assert np.isfinite(rmse) and 0 < rmse / scale < 10
    # The runner-up of this series is AR(1) (held-out MSE ~3 vs ~6 for SES).
    assert isinstance(model, _ARWrapper)
    assert model.forecast(3).shape == (3,)


def test_fit_auto_ets_lists_every_failed_refit(monkeypatch):
    """Several failed refits are all reported, and the model actually used is
    named (not called the "next best" when it is third or later)."""
    from causalts.utils import _ets, _tsa

    real_ets, real_ar = _ets.fit_holt_winters, _tsa.ar_fit
    y = _noisy_seasonal()

    def ets_fails(series, **cfg):
        if len(series) == len(y) and cfg.get("seasonal_period"):
            raise _ets.ETSConvergenceError("simulated seasonal failure")
        return real_ets(series, **cfg)

    def ar_fails(series, p):
        if len(series) == len(y) and p == 1:
            raise ValueError("simulated AR(1) failure")
        return real_ar(series, p)

    monkeypatch.setattr(_ets, "fit_holt_winters", ets_fails)
    monkeypatch.setattr(_tsa, "ar_fit", ar_fails)
    with pytest.warns(RuntimeWarning, match="2 best univariate candidates") as rec:
        model = _fit_auto_ets(y, 12)
    msg = str(next(w.message for w in rec if "failed to refit" in str(w.message)))
    assert "ETS(trend, season 12)" in msg and "AR(1)" in msg
    used = msg.rsplit("using ", 1)[1]
    assert "next best" not in msg
    if isinstance(model, _ARWrapper):
        assert used.startswith("AR(")
    else:
        assert used.startswith("ETS(")


def test_fit_auto_ets_scores_series_above_2_pow_1023():
    """For max |y| >= 2**1023 the scoring unit was 2**1024 = inf: every
    candidate scored 0, the first scored (AR(1)) won, and NumPy's overflow
    warning reached the user."""
    import warnings

    y = _noisy_seasonal()
    ref = _fit_auto_ets(y, 12)
    big = y * (1.5e308 / np.max(np.abs(y)))
    assert np.max(np.abs(big)) >= 2.0**1023
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = _fit_auto_ets(big, 12)
    assert type(model) is type(ref)
    assert getattr(model, "seasonal_period", None) == getattr(
        ref, "seasonal_period", None
    )


def _choose_among_fake_ets(monkeypatch, y, preds):
    """_fit_auto_ets with the AR candidates failing on the training split and
    the three non-seasonal ETS candidates replaced by fakes forecasting
    ``preds[i]``; returns the chosen fake's index (or the model if not a fake)."""
    from causalts.utils import _ets, _tsa

    class Fake:
        def __init__(self, i):
            self.i = i

        def forecast(self, h):
            return np.asarray(preds[self.i], dtype=float)[:h]

    index = {(): 0, ("trend",): 1, ("damped", "trend"): 2}
    real_ar = _tsa.ar_fit

    def fake_fit(series, **cfg):
        return Fake(index[tuple(sorted(k for k, v in cfg.items() if v))])

    def ar_train_fails(series, p):
        if len(series) < len(y):
            raise ValueError("AR candidates off")
        return real_ar(series, p)

    monkeypatch.setattr(_ets, "fit_holt_winters", fake_fit)
    monkeypatch.setattr(_tsa, "ar_fit", ar_train_fails)
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = _fit_auto_ets(y, None)
    return getattr(model, "i", model)


def test_fit_auto_ets_scores_are_per_candidate_under_mixed_range(monkeypatch):
    """A 1e200 value early in the series set a series-wide scoring unit under
    which held-out errors of 1e-150 squared to 0 for every candidate, so the
    first (4x the MSE of the second) won the tie."""
    T = 30
    y = np.full(T, 1e-140)
    y[0] = 1e200
    yv = y[-5:]
    preds = [yv + 2e-150, yv + 1e-150, yv + 1e-120]
    assert _choose_among_fake_ets(monkeypatch, y, preds) == 1


def test_fit_auto_ets_scores_opposite_sign_extremes(monkeypatch):
    """y_val - pred overflowed for opposite-sign values near the float limit,
    so these candidates were dropped as failures instead of ranked."""
    big = np.finfo(float).max
    y = np.ones(30)
    y[-5:] = big
    preds = [np.full(5, -big), np.full(5, -big / 2), np.full(5, -0.75 * big)]
    assert _choose_among_fake_ets(monkeypatch, y, preds) == 1


def test_log_rms_error():
    from causalts.effects.forecast import _log_rms_error

    yv = np.array([1.0, 2.0, 3.0])
    pred = np.array([1.5, 2.0, 2.0])
    expected = 0.5 * np.log(np.mean((yv - pred) ** 2))
    assert _log_rms_error(yv, pred) == pytest.approx(expected, rel=1e-12)
    assert _log_rms_error(yv, yv) == -np.inf
    assert _log_rms_error(np.zeros(3), np.zeros(3)) == -np.inf
    big = np.finfo(float).max
    assert _log_rms_error(np.full(2, big), np.full(2, -big)) == pytest.approx(
        np.log(2.0) + np.log(big)
    )
    with pytest.raises(FloatingPointError):
        _log_rms_error(yv, np.array([1.0, np.nan, 3.0]))


def test_fit_auto_ets_int64_series_with_the_minimum_value():
    # abs() of int64's minimum stays negative; the series is scored as floats.
    y = (np.cumsum(np.random.default_rng(0).normal(size=60)) * 1e17).astype(np.int64)
    y[0] = np.iinfo(np.int64).min
    model = _fit_auto_ets(y)
    ref = _fit_auto_ets(y.astype(float))
    assert type(model) is type(ref)
    np.testing.assert_allclose(model.forecast(3), ref.forecast(3))


def test_fit_auto_ets_every_refit_failing_raises_one_error(monkeypatch):
    """Every candidate fits on the training split but every full-series refit,
    AR(1) included, fails: the AR(1) fallback was announced in a warning and
    then raised. Now nothing is announced and one error lists every failure."""
    import warnings

    from causalts.utils import _ets, _tsa

    y = _noisy_seasonal()
    real_ets, real_ar = _ets.fit_holt_winters, _tsa.ar_fit

    def ets_full_fails(series, **cfg):
        if len(series) == len(y):
            raise _ets.ETSConvergenceError("simulated ETS refit failure")
        return real_ets(series, **cfg)

    def ar_full_fails(series, p):
        if len(series) == len(y):
            raise ValueError(f"simulated AR({p}) refit failure")
        return real_ar(series, p)

    monkeypatch.setattr(_ets, "fit_holt_winters", ets_full_fails)
    monkeypatch.setattr(_tsa, "ar_fit", ar_full_fails)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        with pytest.raises(
            RuntimeError, match="and so did the AR\\(1\\) fallback"
        ) as err:
            _fit_auto_ets(y, 12)
    msg = str(err.value)
    for label in ("AR(1)", "AR(2)", "AR(3)", "ETS(level)", "ETS(trend, season 12)"):
        assert label in msg
    assert not any("instead" in str(w.message) for w in rec)


def test_fit_auto_ets_falls_back_to_ar1_after_it_has_fitted(monkeypatch):
    # T=10 leaves no AR candidate; every ETS refit fails, the AR(1) fallback fits.
    from causalts.utils import _ets

    y = np.array([1.0, 2.0, 1.5, 2.5, 2.0, 3.0, 2.5, 3.5, 3.0, 4.0])
    real = _ets.fit_holt_winters

    def full_fails(series, **cfg):
        if len(series) == len(y):
            raise _ets.ETSConvergenceError("simulated refit failure")
        return real(series, **cfg)

    monkeypatch.setattr(_ets, "fit_holt_winters", full_fails)
    with pytest.warns(RuntimeWarning, match="using the univariate AR\\(1\\) fallback"):
        model = _fit_auto_ets(y)
    assert isinstance(model, _ARWrapper)


def test_fit_auto_ets_short_series_keeps_ets_candidates():
    """T=7 leaves two training points: statsmodels fitted every ETS candidate
    there (simple smoothing won), while the in-house fit required more and the
    fallback silently dropped to AR(1) on the full series."""
    from causalts.utils._ets import HoltWintersResult

    y = np.array([0.0, 1.0, 0.5, 0.2, 0.8, 0.4, 0.6])
    model = _fit_auto_ets(y)
    assert isinstance(model, HoltWintersResult)
    assert not model.has_trend
    assert np.isfinite(model.forecast(3)).all()


@pytest.mark.parametrize("scale", [1e-200, 1e200])
def test_fit_auto_ets_choice_is_scale_invariant(scale):
    """Held-out squared errors underflowed to 0 (the first candidate won) or
    overflowed to inf (no candidate won) at extreme scales."""
    y = _noisy_seasonal(seed=1)
    ref = _fit_auto_ets(y, 12)
    model = _fit_auto_ets(scale * y, 12)
    assert type(model) is type(ref)
    assert getattr(model, "seasonal_period", None) == getattr(
        ref, "seasonal_period", None
    )
    np.testing.assert_allclose(model.forecast(12) / scale, ref.forecast(12), rtol=1e-3)


def _pinned_series(kind, seed, T=120):
    rng = np.random.default_rng(seed)
    t = np.arange(T)
    if kind == "rw":
        return np.cumsum(rng.normal(size=T)), None
    if kind == "trend":
        return 0.3 * t + rng.normal(size=T), None
    if kind == "ar":
        e = rng.normal(size=T)
        y = np.zeros(T)
        for i in range(1, T):
            y[i] = 0.7 * y[i - 1] + e[i]
        return y, None
    return _noisy_seasonal(seed, T), 12


@pytest.mark.parametrize(
    "kind, seed, expected",
    [
        ("rw", 0, (True, True, None)),
        ("rw", 1, "AR"),
        ("rw", 5, (False, False, None)),
        ("trend", 0, (True, False, None)),
        ("trend", 3, "AR"),
        ("ar", 0, "AR"),
        ("ar", 4, (True, True, None)),
        ("seas", 0, (True, False, 12)),
    ],
)
def test_fit_auto_ets_pinned_choices(kind, seed, expected):
    """The fallback's choice (AR, or ETS as (trend, damped, period)) on seeded
    series, equal to the statsmodels-based selector's choice before the in-house
    ETS (statsmodels 0.14.6; generator and comparison script kept with the
    dependency audit notes). A change here changes users' forecasts."""
    import warnings

    y, period = _pinned_series(kind, seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = _fit_auto_ets(y, period)
    if isinstance(model, _ARWrapper):
        got = "AR"
    else:
        got = (model.has_trend, model.damped, model.seasonal_period)
    assert got == expected


def test_ar_fallback_forecast_steps_must_be_a_positive_integer():
    model = _fit_auto_ets(np.array([1.0, 2.0, 1.5, 2.5, 2.0]))
    assert isinstance(model, _ARWrapper)
    for steps in (0, -1, 1.5):
        with pytest.raises((TypeError, ValueError), match="steps must"):
            model.forecast(steps)


def test_fit_auto_ets_picks_native_ets_without_statsmodels(monkeypatch):
    # The ETS candidates are in-house: with statsmodels unimportable a seasonal
    # series still gets an ETS model, and nothing warns about a missing package.
    import sys
    import warnings

    from causalts.utils._ets import HoltWintersResult

    monkeypatch.setitem(sys.modules, "statsmodels", None)
    monkeypatch.setitem(sys.modules, "statsmodels.tsa.holtwinters", None)
    t = np.arange(240.0)
    rng = np.random.default_rng(0)
    y = 0.05 * t + 3 * np.sin(2 * np.pi * t / 12) + 0.3 * rng.standard_normal(240)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = _fit_auto_ets(y, _detect_seasonal_period(y))
    assert isinstance(model, HoltWintersResult)
    assert model.seasonal_period == 12
    assert model.fittedvalues.shape == (240,)
    truth = 0.05 * np.arange(240.0, 252.0) + 3 * np.sin(
        2 * np.pi * np.arange(240, 252) / 12
    )
    np.testing.assert_allclose(model.forecast(12), truth, atol=1.0)


# ---------------------------------------------------------------------------
# C-node graphs (#145)
# ---------------------------------------------------------------------------


def _c_node_graph_data():
    """Two variables plus a C (time-index) node as the last row/column."""
    df = pd.DataFrame(
        np.random.default_rng(0).normal(size=(300, 2)).cumsum(0) * 0.1,
        columns=["x", "y"],
    )
    Gc = np.zeros((3, 3, 2), int)
    Gc[0, 1, 1] = 1  # x(t-1) -> y(t)
    Gc[2, 0, 0] = 1  # C node edge, dropped with the C row/column
    return Gc, df


def test_c_node_name_count_mismatch_raises():
    Gc, _ = _c_node_graph_data()
    with pytest.raises(ValueError, match="C node"):
        CausalForecaster(Gc, var_names=["x", "y"])


def test_c_node_name_missing_from_data_raises():
    Gc, df = _c_node_graph_data()
    fc = CausalForecaster(Gc, var_names=["x", "y", "C"])
    with pytest.raises(ValueError, match="missing columns.*'C'"):
        fc.fit(df)


@pytest.mark.parametrize("names", [["x", "y"], ["x", "y", "C"]])
def test_exclude_c_fits_and_predicts(names):
    Gc, df = _c_node_graph_data()
    fc = CausalForecaster(Gc, var_names=names, exclude_C=True).fit(df)
    assert fc.var_names == ["x", "y"]
    assert fc.graph.shape == (2, 2, 2)
    pred = fc.predict(df)
    assert list(pred.columns) == ["x", "y"]
    assert pred["y"].notna().sum() > 100


def test_exclude_c_default_names():
    Gc, _ = _c_node_graph_data()
    fc = CausalForecaster(Gc, exclude_C=True)
    assert fc.var_names == ["X0", "X1"]
    assert fc.graph.shape == (2, 2, 2)


def test_non_square_or_non_3d_graph_raises():
    with pytest.raises(ValueError, match="square 3-D"):
        CausalForecaster(np.zeros((2, 3, 2), int))
    with pytest.raises(ValueError, match="square 3-D"):
        CausalForecaster(np.zeros((2, 2), int))


def test_multi_c_graph_hint_names_slice():
    # Multi-C presets append several C columns; exclude_C drops only one.
    G = np.zeros((4, 4, 2), int)
    with pytest.raises(ValueError, match=r"2 more node\(s\).*graph\[:2, :2, :\]\.$"):
        CausalForecaster(G, var_names=["x", "y"])


@pytest.mark.parametrize("n_c", [1, 2])
def test_wrapped_graph_forecast_drops_c_nodes(n_c):
    # wrap_graph(result.cg_tig, df).forecast() on an include_C=True result.
    from causalts.effects import wrap_graph

    Gc, df = _c_node_graph_data()
    G = np.zeros((2 + n_c, 2 + n_c, 2), int)
    G[:3, :3] = Gc
    fc = wrap_graph(G, df).forecast()
    assert fc.var_names == ["x", "y"] and fc.graph.shape == (2, 2, 2)


def test_exclude_c_recognises_cedar_preset_names():
    # Cedar names its time node after the preset (e.g. "C_lin"), not "C".
    Gc, df = _c_node_graph_data()
    fc = CausalForecaster(Gc, var_names=["x", "y", "C_lin"], exclude_C=True).fit(df)
    assert fc.var_names == ["x", "y"]
    with pytest.raises(ValueError, match="time-index"):
        CausalForecaster(Gc, var_names=["x", "y", "C_lin"]).fit(df)


def test_fit_auto_ets_warns_when_every_ets_candidate_fails(monkeypatch):
    """A broken ETS fit must not silently turn the fallback into AR-only."""
    from causalts.effects.forecast import _ARWrapper
    from causalts.utils import _ets

    def broken(*a, **k):
        raise RuntimeError("numba compile failure")

    monkeypatch.setattr(_ets, "fit_holt_winters", broken)
    y = np.cumsum(np.random.default_rng(0).standard_normal(120))
    with pytest.warns(RuntimeWarning, match="every ETS candidate failed"):
        assert isinstance(_fit_auto_ets(y, 12), _ARWrapper)


def test_fit_auto_ets_skips_unconverged_ets_candidates(monkeypatch):
    """An optimiser that stops without converging (but with an improved, finite
    iterate) fails the candidate instead of being accepted as a fit."""
    from causalts.effects.forecast import _ARWrapper
    from causalts.utils import _ets

    real = _ets.minimize

    def unconverged(fun, x0, **kw):
        res = real(fun, x0, **kw)
        res.success, res.status = False, 2
        res.message = "ABNORMAL_TERMINATION_IN_LNSRCH"
        return res

    monkeypatch.setattr(_ets, "minimize", unconverged)
    y = np.cumsum(np.random.default_rng(0).standard_normal(120))
    with pytest.warns(RuntimeWarning, match="ETSConvergenceError"):
        assert isinstance(_fit_auto_ets(y, 12), _ARWrapper)


def test_fit_auto_ets_counts_value_errors_other_than_too_short(monkeypatch):
    """Only the too-short refusal is an expected skip; any other ValueError
    (e.g. LinAlgError from the initial-state fit) counts as a failure."""
    from causalts.effects.forecast import _ARWrapper
    from causalts.utils import _ets

    def broken(*a, **k):
        raise np.linalg.LinAlgError("singular initial-state fit")

    monkeypatch.setattr(_ets, "fit_holt_winters", broken)
    y = np.cumsum(np.random.default_rng(1).standard_normal(120))
    with pytest.warns(RuntimeWarning, match="every ETS candidate failed"):
        assert isinstance(_fit_auto_ets(y, 12), _ARWrapper)
