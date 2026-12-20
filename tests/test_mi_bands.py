# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""mi_bands and plot_imputation."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from causalts.imputation import mi_bands, mi_impute  # noqa: E402
from causalts.plotting import plot_imputation  # noqa: E402


def _ar_with_gaps(seed=0, T=120, rate=0.3):
    rng = np.random.default_rng(seed)
    x = np.zeros(T)
    for t in range(1, T):
        x[t] = 0.7 * x[t - 1] + rng.standard_normal()
    y = 0.5 * x + rng.standard_normal(T)
    full = pd.DataFrame({"x": x, "y": y})
    obs = full.copy()
    obs.loc[rng.random(T) < rate, "x"] = np.nan
    return full, obs


def test_mi_bands_values_and_observed_cells():
    idx = pd.date_range("2026-01-01", periods=3)
    a = pd.DataFrame({"u": [1.0, 2.0, 3.0]}, index=idx)
    b = pd.DataFrame({"u": [1.0, 4.0, 3.0]}, index=idx)
    c = pd.DataFrame({"u": [1.0, 6.0, 3.0]}, index=idx)
    fill, lower, upper = mi_bands([a, b, c], q=(0.0, 1.0))
    assert fill["u"].tolist() == [1.0, 4.0, 3.0]
    assert lower["u"].tolist() == [1.0, 2.0, 3.0]
    assert upper["u"].tolist() == [1.0, 6.0, 3.0]
    assert fill.index.equals(idx)
    # plotting position q (m + 1): clamped to [min, max] for 3 copies
    res = mi_bands([a, b, c])
    assert res.lower["u"].iloc[1] == 2.0 and res.upper["u"].iloc[1] == 6.0


def test_mi_bands_predictive_coverage_is_nominal():
    # copies and a new draw exchangeable: the 90% band covers it 90% of the time
    rng = np.random.default_rng(0)
    m, R = 50, 4000
    draws = rng.standard_normal((m + 1, R))
    copies = [pd.DataFrame({"u": d}) for d in draws[:m]]
    _, lo, hi = mi_bands(copies)
    new = draws[m]
    cov = ((new >= lo["u"].to_numpy()) & (new <= hi["u"].to_numpy())).mean()
    assert cov == pytest.approx(0.90, abs=0.015)


def test_mi_bands_on_imputed_copies():
    _, obs = _ar_with_gaps()
    copies = mi_impute(obs, m=8, seed=0, n_lags=1, n_sweeps=10)
    fill, lower, upper = mi_bands(copies)
    seen = obs.notna().to_numpy()
    for f in (fill, lower, upper):
        np.testing.assert_array_equal(f.to_numpy()[seen], obs.to_numpy()[seen])
    gap = ~seen
    width = (upper - lower).to_numpy()
    assert (width[seen] == 0).all() and (width[gap] > 0).all()
    assert (lower.to_numpy() <= fill.to_numpy()).all()
    assert (fill.to_numpy() <= upper.to_numpy()).all()


def test_mi_bands_validation():
    a = pd.DataFrame({"u": [1.0, 2.0]})
    with pytest.raises(ValueError, match="at least 2"):
        mi_bands([a])
    with pytest.raises(ValueError, match="q"):
        mi_bands([a, a], q=(0.9, 0.1))
    with pytest.raises(ValueError, match="share"):
        mi_bands([a, a.rename(columns={"u": "v"})])
    with pytest.raises(ValueError, match="NaN"):
        mi_bands([a, pd.DataFrame({"u": [1.0, np.nan]})])


def test_plot_imputation_smoke():
    full, obs = _ar_with_gaps(1)
    copies = mi_impute(obs, m=4, seed=0, n_lags=1, n_sweeps=5)
    fig, axes = plot_imputation(obs, copies, true_values=full)
    assert len(axes) == 1 and axes[0].get_ylabel() == "x"
    labels = axes[0].get_legend_handles_labels()[1]
    assert {
        "observed",
        "imputed mean",
        "pointwise MI range (5%-95%)",
        "true value",
    } <= set(labels)
    plt.close(fig)
    fig, ax = plt.subplots(2, 1)
    out_fig, out_axes = plot_imputation(obs, copies, cols=["x", "y"], ax=ax)
    assert out_fig is fig and len(out_axes) == 2
    with pytest.raises(ValueError, match="axes"):
        plot_imputation(obs, copies, cols=["x"], ax=ax)
    with pytest.raises(ValueError, match="unknown"):
        plot_imputation(obs, copies, cols=["z"])
    plt.close("all")


def _copies3(m=3):
    idx = pd.RangeIndex(4)
    return [pd.DataFrame({"a": [1.0, 2.0 + k, 3.0, 4.0]}, index=idx) for k in range(m)]


def test_mi_bands_rejects_inf_and_checks_observed():
    import warnings

    c = _copies3()
    bad = [x.copy() for x in c]
    bad[1].iloc[1, 0] = np.inf
    with pytest.raises(ValueError, match="finite"):
        mi_bands(bad)
    obs = pd.DataFrame({"a": [1.0, np.nan, 3.0, np.nan]})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fill, lo, hi = mi_bands(c, observed=obs)
    # cell 3 equals in every copy but is missing in `observed`: not forced exact
    assert lo["a"][1] < hi["a"][1]
    with pytest.raises(ValueError):
        mi_bands(c, observed=obs.iloc[:3])


def test_mi_bands_warns_when_quantiles_unattainable():
    with pytest.warns(UserWarning, match="not attainable"):
        mi_bands(_copies3(10))


def test_plot_imputation_rejects_empty_cols():
    from causalts.plotting import plot_imputation

    obs = pd.DataFrame({"a": [1.0, np.nan, 3.0, 4.0]})
    with pytest.raises(ValueError, match="cols is empty"):
        plot_imputation(obs, _copies3(), cols=[])


def test_mi_bands_observed_array_forms():
    import warnings

    c = _copies3()
    arr = np.array([[1.0], [np.nan], [3.0], [np.nan]])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, lo, hi = mi_bands(c, observed=arr)
        _, lo2, hi2 = mi_bands(c, observed=~np.isnan(arr))
    assert lo["a"][1] < hi["a"][1]
    pd.testing.assert_frame_equal(lo, lo2)
    with pytest.raises(ValueError, match="dtype"):
        mi_bands(c, observed=np.zeros((4, 1), dtype=int))


def test_mi_bands_rejects_an_observed_mask_that_hides_the_gaps():
    # A 0/1 float mask or a completed frame has no NaN, so every cell would be
    # "observed" and the band would collapse to copy 0 without an error.
    import warnings

    c = _copies3()
    mask01 = np.array([[1.0], [0.0], [1.0], [1.0]])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match="differ at cells"):
            mi_bands(c, observed=mask01)
        with pytest.raises(ValueError, match="differ at cells"):
            mi_bands(c, observed=c[0])
        # a pandas nullable boolean mask is read as a mask, not as "no NaN"
        nullable = pd.DataFrame({"a": [True, False, True, True]}, dtype="boolean")
        _, lo, hi = mi_bands(c, observed=nullable)
        assert lo["a"][1] < hi["a"][1] and lo["a"][0] == hi["a"][0]
        with pytest.raises(ValueError, match="NA"):
            mi_bands(
                c,
                observed=pd.DataFrame(
                    {"a": [True, pd.NA, True, True]}, dtype="boolean"
                ),
            )


def test_plot_imputation_accepts_nullable_observations():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from causalts.imputation import mi_impute
    from causalts.plotting import plot_imputation

    rng = np.random.default_rng(14)
    df = pd.DataFrame(rng.standard_normal((100, 2)), columns=["a", "b"])
    df = df.astype("Float64")
    df.iloc[[5, 6, 50], 0] = pd.NA
    fig, axes = plot_imputation(df, mi_impute(df, m=2, n_sweeps=2))
    plt.close(fig)


def _small_frames():
    df = pd.DataFrame({"a": [1.0, np.nan, 3.0, 4.0], "b": [1.0, 2.0, 3.0, 4.0]})
    return df, [df.fillna(2.0), df.fillna(2.5)]


@pytest.mark.parametrize(
    "kwargs, err, match",
    [
        ({"copies": "frame"}, TypeError, "copies must be a list of DataFrames"),
        ({"copies": "numpy"}, TypeError, r"element\(s\) of type \['ndarray'\]"),
        ({"true_values": "numpy"}, TypeError, "true_values must be a DataFrame"),
        ({"df": "numpy"}, TypeError, "df must be a pandas DataFrame"),
        ({"q": 0.5}, ValueError, "q must be two quantiles"),
        ({"q": (0.1,)}, ValueError, "q must be two quantiles"),
    ],
)
def test_plot_imputation_malformed_inputs_are_named(kwargs, err, match):
    """These failed with AttributeError or 'truth value ... ambiguous'."""
    df, copies = _small_frames()
    args = {"df": df, "copies": copies, "q": (0.05, 0.95)}
    for key, value in kwargs.items():
        if value == "frame":
            args[key] = copies[0]
        elif value == "numpy":
            args[key] = (
                [c.to_numpy() for c in copies]
                if key == "copies"
                else (df if key == "df" else copies[0]).to_numpy()
            )
        else:
            args[key] = value
    with pytest.raises(err, match=match):
        plot_imputation(**args)
    plt.close("all")


def test_plot_imputation_accepts_a_tuple_of_copies():
    df, copies = _small_frames()
    with pytest.warns(UserWarning, match="not attainable"):
        plot_imputation(df, tuple(copies))
    plt.close("all")
