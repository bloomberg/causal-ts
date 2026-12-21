# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Regression tests for observed-data (non)stationarity form detection.

These exercise the *detectors* on crafted series (unlike test_recommend, which
feeds hand-built facts). Motivated by a real bug where an ACF/spike heuristic
mislabeled plain trends and AR processes as "seasonal", flipping the C-preset.
"""

import numpy as np
import pandas as pd
import pytest

from causalts.utils.stationarity import check_stationarity_observed, detect_trend_form


def _ar_cols(T=400, d=3, seed=0):
    r = np.random.default_rng(seed)
    a = r.standard_normal((T, d))
    for t in range(1, T):
        for i in range(1, d):
            a[t, i] += 0.6 * a[t - 1, i - 1]
    return a


def _df(x0, seed=0):
    T = len(x0)
    a = _ar_cols(T, 3, seed)
    a[:, 0] = x0
    return pd.DataFrame(a, columns=["X0", "X1", "X2"])


def test_trend_is_trend_not_seasonal():
    T = 400
    t = np.arange(T)
    # test across several noise seeds — the old bug was seed-dependent
    for seed in range(5):
        x0 = 0.05 * t + np.random.default_rng(seed).standard_normal(T)
        assert detect_trend_form(_df(x0, seed)) == "trend"


def test_seasonal_is_seasonal():
    T = 400
    t = np.arange(T)
    x0 = (
        5 * np.sin(2 * np.pi * t / 50)
        + 0.05 * t
        + np.random.default_rng(1).standard_normal(T)
    )
    assert detect_trend_form(_df(x0)) == "seasonal"


def test_curved_is_curved():
    T = 400
    t = np.arange(T)
    x0 = 0.0008 * t**2 + np.random.default_rng(2).standard_normal(T)
    assert detect_trend_form(_df(x0)) == "curved"


def test_stationary_ar_not_flagged_nonstationary():
    # AR(0.6) is stationary — ADF+KPSS should not flag it wholesale
    df = pd.DataFrame(_ar_cols(400, 3, 7), columns=["X0", "X1", "X2"])
    res = check_stationarity_observed(df)
    assert res["fraction_nonstationary"] < 0.5


def test_trend_detected_nonstationary():
    T = 400
    t = np.arange(T)
    x0 = 0.1 * t + np.random.default_rng(0).standard_normal(T)
    df = _df(x0)
    res = check_stationarity_observed(df)
    assert "X0" in res["nonstationary_cols"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


def test_adfuller_asks_for_plain_tuple_when_supported(monkeypatch):
    """statsmodels >= 0.15 warns unless result_object is given; we pass False."""
    import statsmodels.tsa.stattools as st

    real = st.adfuller
    seen = []

    def fake_adfuller(x, maxlag=None, regression="c", autolag="AIC", store=False,
                      regresults=False, result_object=None):  # fmt: skip
        seen.append(result_object)
        return real(x, maxlag=maxlag, regression=regression, autolag=autolag)

    monkeypatch.setattr(st, "adfuller", fake_adfuller)
    rng = np.random.default_rng(0)
    check_stationarity_observed(pd.DataFrame(rng.standard_normal((200, 2))))
    assert seen == [False, False]


def test_check_stationarity_no_future_warning():
    import warnings

    rng = np.random.default_rng(0)
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        out = check_stationarity_observed(pd.DataFrame(rng.standard_normal((200, 3))))
    # adfuller runs inside try/except, so an escalated warning would show up as NaN
    assert all(np.isfinite(r["adf_pvalue"]) for r in out["results"])


def _single_series_cases():
    t = np.arange(400)
    seasonal = (
        5 * np.sin(2 * np.pi * t / 50)
        + 0.05 * t
        + np.random.default_rng(1).standard_normal(400)
    )
    return [
        pytest.param(
            np.random.default_rng(0).normal(size=300).cumsum(),
            None,
            id="random_walk",
        ),
        pytest.param(
            0.05 * t + np.random.default_rng(0).standard_normal(400),
            "trend",
            id="trend",
        ),
        pytest.param(seasonal, "seasonal", id="seasonal"),
        pytest.param(
            0.0008 * t**2 + np.random.default_rng(2).standard_normal(400),
            "curved",
            id="curved",
        ),
        pytest.param(
            np.random.default_rng(3).standard_normal(400),
            None,
            id="stationary",
        ),
    ]


@pytest.mark.parametrize("vals, expected_form", _single_series_cases())
def test_single_series_matches_one_col_dataframe(vals, expected_form):
    ref_df = pd.DataFrame({"price": vals})
    ref_stat = check_stationarity_observed(ref_df)
    ref_form = detect_trend_form(ref_df)
    ref_row = {k: v for k, v in ref_stat["results"][0].items() if k != "col"}

    if expected_form is not None:
        assert ref_form == expected_form

    variants = [
        pd.Series(vals, name="price"),
        pd.Series(vals),
        np.asarray(vals),
    ]
    for variant in variants:
        stat = check_stationarity_observed(variant)
        assert stat["fraction_nonstationary"] == ref_stat["fraction_nonstationary"]
        assert len(stat["results"]) == 1
        row = {k: v for k, v in stat["results"][0].items() if k != "col"}
        assert row["is_nonstationary"] == ref_row["is_nonstationary"]
        assert row["adf_pvalue"] == pytest.approx(ref_row["adf_pvalue"])
        assert row["kpss_pvalue"] == pytest.approx(ref_row["kpss_pvalue"])
        assert detect_trend_form(variant) == ref_form


def test_single_series_column_labels():
    vals = np.random.default_rng(0).normal(size=300).cumsum()
    cases = [
        (pd.DataFrame({"price": vals}), "price"),
        (pd.Series(vals, name="price"), "price"),
        (pd.Series(vals, name=0), 0),
        (pd.Series(vals), "X0"),
        (vals, "X0"),
        (vals[:, None], "X0"),
    ]
    for data, expected_col in cases:
        res = check_stationarity_observed(data)
        assert [r["col"] for r in res["results"]] == [expected_col]
        assert res["nonstationary_cols"] == [expected_col]


@pytest.mark.parametrize("func", [check_stationarity_observed, detect_trend_form])
@pytest.mark.parametrize(
    "bad_input",
    [1.0, np.array(1.0), np.zeros((10, 2, 3))],
    ids=["scalar", "0d_array", "3d_array"],
)
def test_rejects_non_1d_or_2d_inputs(func, bad_input):
    with pytest.raises(ValueError, match=r"\(T, N\)"):
        func(bad_input)
