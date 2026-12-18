# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for causalts.imputation: var_em_impute and iterative_causal_impute."""

import warnings

import numpy as np
import pandas as pd
import pytest

from causalts.imputation import (
    _initial_fill,
    _markov_blanket_from_tigramite,
    iterative_causal_impute,
    var_em_impute,
)


def _make_var1_data(T=100, K=3, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.uniform(-0.3, 0.3, (K, K))
    data = np.zeros((T, K))
    data[0] = rng.standard_normal(K)
    for t in range(1, T):
        data[t] = A @ data[t - 1] + 0.5 * rng.standard_normal(K)
    return pd.DataFrame(data, columns=[f"X{i}" for i in range(K)])


def _mask_nan(df, frac=0.10, seed=0):
    rng = np.random.default_rng(seed)
    arr = df.values.copy()
    original = arr.copy()
    mask = rng.random(arr.shape) < frac
    arr[mask] = np.nan
    return pd.DataFrame(arr, columns=df.columns), original, mask


def test_initial_fill_no_nans():
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]})
    result = _initial_fill(df)
    pd.testing.assert_frame_equal(result, df)


def test_initial_fill_preserves_non_nan():
    df = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": [np.nan, 5.0, 6.0]})
    result = _initial_fill(df)
    assert result["a"].iloc[0] == 1.0
    assert result["a"].iloc[2] == 3.0
    assert result["b"].iloc[1] == 5.0
    assert result["b"].iloc[2] == 6.0
    assert not result.isna().any().any()


def test_var_em_no_nans():
    df = _make_var1_data(T=60, K=3)
    result = var_em_impute(df)
    pd.testing.assert_frame_equal(result, df)


@pytest.mark.parametrize("with_nan", [False, True], ids=["no_gaps", "gaps"])
def test_var_em_rejects_duplicate_column_names(with_nan):
    df = _make_var1_data(T=60, K=3)
    df.columns = ["X0", "X0", "X2"]
    if with_nan:
        df.iloc[5, 0] = np.nan
    with pytest.raises(
        ValueError,
        match=r"^var_em_impute: duplicate column name\(s\) \['X0'\]; "
        r"rename them before imputing\.$",
    ):
        var_em_impute(df)


def test_var_em_no_nans_in_output():
    df, _, _ = _mask_nan(_make_var1_data(T=100, K=3), frac=0.10)
    result = var_em_impute(df, p=1, max_iter=10)
    assert not result.isna().any().any()


def test_var_em_preserves_non_nan_positions():
    df_clean = _make_var1_data(T=100, K=3)
    df_masked, original, mask = _mask_nan(df_clean, frac=0.10)
    result = var_em_impute(df_masked, p=1, max_iter=10)
    result_arr = result.values
    for t in range(result_arr.shape[0]):
        for k in range(result_arr.shape[1]):
            if not mask[t, k]:
                orig_val = df_masked.values[t, k]
                assert result_arr[t, k] == orig_val


def test_var_em_rmse_reasonable():
    df_clean = _make_var1_data(T=150, K=3, seed=7)
    df_masked, original, mask = _mask_nan(df_clean, frac=0.08, seed=7)
    result = var_em_impute(df_masked, p=1, max_iter=20)
    result_arr = result.values
    rmse = np.sqrt(np.mean((result_arr[mask] - original[mask]) ** 2))
    col_stds = df_clean.std().values.mean()
    assert rmse < 2.0 * col_stds


def test_var_em_warns_on_too_few_obs():
    df, _, _ = _mask_nan(
        pd.DataFrame(np.random.randn(5, 4), columns=list("ABCD")), frac=0.2
    )
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        result = var_em_impute(df, p=3, max_iter=10)
    assert any("too few observations" in str(warning.message) for warning in w)
    assert not result.isna().any().any()


@pytest.mark.parametrize("with_constant", [False, True], ids=["alone", "plus_constant"])
def test_var_em_one_varying_column_falls_back_to_mean(with_constant):
    df = _make_var1_data(T=60, K=1)
    df.iloc[[5, 20, 41], 0] = np.nan
    if with_constant:
        df["C"] = np.nan
        df.loc[[3, 30], "C"] = 0.1
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        result = var_em_impute(df)
    msgs = [x for x in w if "at least two non-constant columns" in str(x.message)]
    assert len(msgs) == 1
    assert msgs[0].filename == __file__  # warning points at the caller
    expected = df.copy()
    expected["X0"] = df["X0"].fillna(df["X0"].mean())
    if with_constant:
        expected["C"] = 0.1
    pd.testing.assert_frame_equal(result, expected)


def test_var_em_impute_docstring_example():
    import doctest

    from causalts.imputation import _single

    results = doctest.testmod(_single, verbose=False)
    assert results.attempted > 0
    assert results.failed == 0


@pytest.mark.parametrize("T", [60, 6], ids=["var_fit", "too_few_obs"])
def test_var_em_all_nan_column_raises(T):
    df = _make_var1_data(T=T, K=3)
    df.iloc[[1, 3], 0] = np.nan
    df["X2"] = np.nan
    with pytest.raises(ValueError, match=r"no observed values.*'X2'"):
        var_em_impute(df)


def _with_column(df, name, values):
    return df.assign(**{name: values})


@pytest.mark.parametrize(
    "name, values",
    [
        ("date", lambda T: pd.date_range("2020-01-01", periods=T)),
        ("sector", lambda T: np.where(np.arange(T) % 2, "tech", "energy")),
        ("flag", lambda T: np.arange(T) % 2 == 0),
        ("z", lambda T: np.arange(T, dtype=float) * (1 + 1j)),
    ],
    ids=["datetime", "text", "boolean", "complex"],
)
@pytest.mark.parametrize("with_gaps", [True, False], ids=["gaps", "no_gaps"])
def test_var_em_rejects_columns_that_are_not_continuous_numeric(
    name, values, with_gaps
):
    df = _make_var1_data(T=80, K=3)
    if with_gaps:
        df.iloc[[10, 30], 1] = np.nan
    df = _with_column(df, name, values(len(df)))
    with pytest.raises(ValueError, match=rf"^var_em_impute: column\(s\) \['{name}'\]"):
        var_em_impute(df)


def test_var_em_rejects_columns_names_every_bad_column_and_suggests_a_fix():
    df = _make_var1_data(T=80, K=3)
    df.iloc[[10, 30], 1] = np.nan
    df = df.assign(date=pd.date_range("2020-01-01", periods=len(df)), sector="tech")
    with pytest.raises(ValueError) as excinfo:
        var_em_impute(df)
    message = str(excinfo.value)
    assert message.startswith("var_em_impute:")
    assert "'date'" in message and "'sector'" in message
    assert 'df.set_index("date")' in message


def test_var_em_accepts_integer_and_float_columns():
    df = _make_var1_data(T=80, K=3)
    df["X0"] = (df["X0"] * 10).astype(int)
    df.iloc[[10, 30], 1] = np.nan
    filled = var_em_impute(df)
    assert not filled.isna().any().any()


def test_var_em_fully_observed_constant_column():
    df = _make_var1_data(T=80, K=3)
    df.iloc[[5, 20, 41], 0] = np.nan
    expected = var_em_impute(df)
    df["C"] = 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = var_em_impute(df)
    assert list(result.columns) == list(df.columns)
    assert result["C"].eq(1.0).all()
    pd.testing.assert_frame_equal(result[expected.columns], expected)


@pytest.mark.parametrize("observed_rows", [[7], [3, 30, 50]], ids=["one", "three"])
def test_var_em_constant_column_with_gaps(observed_rows):
    df = _make_var1_data(T=80, K=3)
    df.iloc[[5, 20, 41], 0] = np.nan
    expected = var_em_impute(df)
    df.insert(1, "C", np.nan)
    df.loc[observed_rows, "C"] = 0.1
    result = var_em_impute(df)
    assert list(result.columns) == list(df.columns)
    assert result["C"].eq(0.1).all()
    pd.testing.assert_frame_equal(result[expected.columns], expected)


def test_var_em_only_constant_columns_have_gaps():
    df = pd.DataFrame(
        {
            "a": [1.0, np.nan, 1.0, 1.0],
            "b": [0.5, -1.0, 2.0, 0.0],
            "c": [np.nan, 0.1, 0.1, np.nan],
        }
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = var_em_impute(df)
    expected = df.assign(a=1.0, c=0.1)
    pd.testing.assert_frame_equal(result, expected)
    assert df["a"].isna().any()  # input not modified


def test_markov_blanket_basic():
    N, L = 3, 1
    cg_tig = np.zeros((N, N, L + 1), dtype=int)
    cg_tig[0, 1, 1] = 1
    cg_tig[2, 1, 0] = 1
    mb = _markov_blanket_from_tigramite(cg_tig, var_idx=1, num_vars=3)
    assert mb == {(0, -1), (2, 0)}


def test_markov_blanket_includes_parents_of_children():
    N, L = 3, 1
    cg_tig = np.zeros((N, N, L + 1), dtype=int)
    cg_tig[0, 1, 0] = 1
    cg_tig[2, 1, 1] = 1
    mb = _markov_blanket_from_tigramite(cg_tig, var_idx=0, num_vars=3)
    # child X1(t), and X1's other parent X2 at t-1
    assert mb == {(1, 0), (2, -1)}


def test_markov_blanket_excludes_C():
    N_with_C, num_vars, L = 4, 3, 1
    cg_tig = np.zeros((N_with_C, N_with_C, L + 1), dtype=int)
    cg_tig[3, 0, 0] = 1
    mb = _markov_blanket_from_tigramite(cg_tig, var_idx=0, num_vars=num_vars)
    assert all(var != 3 for var, _ in mb)


def test_markov_blanket_empty():
    N, L = 3, 1
    cg_tig = np.zeros((N, N, L + 1), dtype=int)
    mb = _markov_blanket_from_tigramite(cg_tig, var_idx=1, num_vars=3)
    assert mb == set()


def test_markov_blanket_keeps_lags_of_parents_children_and_spouses():
    N, L = 3, 2
    cg_tig = np.zeros((N, N, L + 1), dtype=int)
    cg_tig[1, 1, 1] = 1  # own lag: X1(t-1) -> X1(t)
    cg_tig[0, 1, 2] = 1  # parent: X0(t-2) -> X1(t)
    cg_tig[1, 2, 1] = 1  # child: X1(t-1) -> X2(t), so X2(t+1)
    cg_tig[0, 2, 0] = 1  # spouse: X0(t') -> X2(t'), t' = t+1
    mb = _markov_blanket_from_tigramite(cg_tig, var_idx=1, num_vars=3)
    # the self-lag edge also makes X1(t+1) a child, whose parent X0(t-1) is a spouse
    assert mb == {(1, -1), (0, -2), (1, 1), (2, 1), (0, 1), (0, -1)}
    assert (1, 0) not in mb


def test_markov_blanket_maps_lag_slots_to_lag_list():
    # lag_list=[2, 5]: slot 1 is lag 2, slot 2 is lag 5
    cg_tig = np.zeros((3, 3, 3), dtype=int)
    cg_tig[0, 1, 1] = 1  # X0(t-2) -> X1(t)
    cg_tig[1, 2, 2] = 1  # X1(t-5) -> X2(t), so X2(t+5)
    cg_tig[0, 2, 1] = 1  # X0(t-2) -> X2(t), so X0(t+3) is a spouse
    mb = _markov_blanket_from_tigramite(cg_tig, 1, 3, lags=[0, 2, 5])
    assert mb == {(0, -2), (2, 5), (0, 3)}


def test_iterative_causal_impute_stepped_lag_list():
    from causalts.ci_tests import ParCorr

    rng = np.random.default_rng(7)
    x = rng.normal(size=300)
    y = np.r_[0.0, 0.0, 2 * x[:-2]] + rng.normal(scale=0.01, size=300)
    clean = pd.DataFrame({"X": x, "Y": y})
    df = clean.copy()
    missing = np.arange(20, 280, 9)
    df.loc[missing, "Y"] = np.nan

    ci = ParCorr(np.zeros((2, 2)), device="cpu")
    out = iterative_causal_impute(
        df, ci, lag_list=[2], include_C=False, n_iter=1, var_em_kwargs={"max_iter": 10}
    )
    rmse = np.sqrt(np.mean((out.loc[missing, "Y"] - clean.loc[missing, "Y"]) ** 2))
    assert rmse < 0.05


def test_iterative_causal_impute_uses_lagged_regressors():
    # Y(t) = 2 X(t-1): regressing Y on X(t) instead of X(t-1) wrecked the
    # VAR warm start (RMSE 0.0103 -> 2.37 on this seed).
    from causalts.ci_tests import ParCorr

    rng = np.random.default_rng(2026)
    x = rng.normal(size=200)
    y = np.r_[0.0, 2 * x[:-1]] + rng.normal(scale=0.01, size=200)
    clean = pd.DataFrame({"X": x, "Y": y})
    df = clean.copy()
    missing = np.arange(20, 180, 8)
    df.loc[missing, "Y"] = np.nan

    ci = ParCorr(np.zeros((2, 2)), device="cpu")
    out = iterative_causal_impute(
        df,
        ci,
        num_lags=1,
        include_C=False,
        n_iter=1,
        var_em_kwargs={"max_iter": 10},
    )
    rmse = np.sqrt(np.mean((out.loc[missing, "Y"] - clean.loc[missing, "Y"]) ** 2))
    assert rmse < 0.05
    pd.testing.assert_frame_equal(out.drop(index=missing), clean.drop(index=missing))


def test_cdnots_discovery_impute_var_em():
    from causalts.cdnots.phase3_utils import run_cdnots
    from causalts.ci_tests import ParCorr

    rng = np.random.default_rng(0)
    T, K = 80, 3
    data = np.cumsum(rng.standard_normal((T, K)), axis=0)
    df = pd.DataFrame(data, columns=["A", "B", "C"])
    mask = rng.random(df.shape) < 0.05
    arr_masked = df.values.copy()
    arr_masked[mask] = np.nan
    df_masked = pd.DataFrame(arr_masked, columns=df.columns)

    ci = ParCorr(data=np.zeros((2, 2)), device="cpu")
    res = run_cdnots(
        df=df_masked,
        indep_test=ci,
        num_lags=1,
        include_C=False,
        alpha=0.05,
        impute="var_em",
        impute_kwargs={"p": 1, "max_iter": 5},
    )
    assert res.cg_tig is not None
    assert res.cg_tig.shape[0] == K
    assert not np.isnan(res.cg_tig).any()


def test_cdnots_discovery_warns_no_nans():
    from causalts.cdnots.phase3_utils import run_cdnots
    from causalts.ci_tests import ParCorr

    rng = np.random.default_rng(1)
    df = pd.DataFrame(rng.standard_normal((60, 3)), columns=["A", "B", "C"])
    ci = ParCorr(data=np.zeros((2, 2)), device="cpu")

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        run_cdnots(df=df, indep_test=ci, num_lags=1, include_C=False, impute="var_em")
    assert any("no NaN" in str(warning.message) for warning in w)


def test_cli_bad_impute_kwargs(tmp_path):
    from click.testing import CliRunner

    from causalts.cli import main

    df = pd.DataFrame(np.random.randn(30, 2), columns=["X", "Y"])
    csv_path = tmp_path / "data.csv"
    df.to_csv(csv_path, index=False)

    runner = CliRunner()
    result = runner.invoke(
        main,
        [
            "discover",
            str(csv_path),
            "--algorithm",
            "cdnots",
            "--impute",
            "var_em",
            "--impute-kwargs",
            "not-valid-json",
        ],
    )
    assert result.exit_code != 0


def _nullable_frame():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(80, 3)), columns=["a", "b", "c"])
    df.iloc[5, 0] = np.nan
    return df


@pytest.mark.parametrize("cols", [["a", "b", "c"], ["b"]])
def test_var_em_impute_nullable_float_names_columns(cols):
    """statsmodels' "cast to numpy dtype of object" became a named error."""
    df = _nullable_frame()
    df[cols] = df[cols].astype("Float64")
    with pytest.raises(ValueError, match=r"extension dtypes.*astype\(\"float64\"\)"):
        var_em_impute(df)
    # The NumPy-float frame imputes.
    assert not var_em_impute(df.astype("float64")).isna().any().any()


def test_var_em_impute_nullable_int_mean_fill_names_column():
    """pandas' "Invalid value ... for dtype 'Int64'" became a named error."""
    df = pd.DataFrame(
        {
            "a": pd.array([1, 2, None, 4] * 20, dtype="Int64"),
            "b": np.random.default_rng(1).normal(size=80),
        }
    )
    with pytest.raises(TypeError, match="column 'a' of dtype Int64"):
        var_em_impute(df)


def test_var_em_impute_single_nullable_column_still_fills():
    """The column-mean fallback already worked for one Float64 column; unchanged."""
    df = _nullable_frame()[["a"]].astype("Float64")
    with pytest.warns(UserWarning, match="at least two non-constant columns"):
        out = var_em_impute(df)
    assert not out.isna().any().any()


@pytest.mark.parametrize("bad_test", ["parcorr", object()])
def test_iterative_causal_impute_rejects_a_non_causalts_test_clearly(bad_test):
    # A tigramite test (or a name) failed with an AttributeError on the first
    # cache clear; now a TypeError says what to pass.
    df = pd.DataFrame({"X": [0.0, 1.0, np.nan, 3.0] * 10, "Y": np.arange(40.0)})
    with pytest.raises(TypeError, match="needs a causal-ts CI test instance"):
        iterative_causal_impute(df, bad_test, n_iter=1)


def test_iterative_causal_impute_rejects_a_tigramite_test_clearly():
    tig = pytest.importorskip("tigramite.independence_tests.parcorr")
    df = pd.DataFrame({"X": [0.0, 1.0, np.nan, 3.0] * 10, "Y": np.arange(40.0)})
    with pytest.raises(TypeError, match="ParCorr, which has no pvalue_cache"):
        iterative_causal_impute(df, tig.ParCorr(), n_iter=1)


def test_iterative_causal_impute_without_missing_values_accepts_any_test():
    # Unchanged: with nothing to impute the test is never used.
    df = pd.DataFrame({"X": np.arange(10.0), "Y": np.arange(10.0) ** 2})
    out = iterative_causal_impute(df, "parcorr")
    pd.testing.assert_frame_equal(out, df)
