# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for inspect_df — the JSON contract and data-health warnings."""

import numpy as np
import pandas as pd
import pytest

from causalts.inspection import inspect_df

_COST_CLASSES = {"cheap", "moderate", "expensive"}


def _linear_var(T=300, d=4, seed=0):
    rng = np.random.default_rng(seed)
    data = rng.standard_normal((T, d))
    for t in range(1, T):
        data[t, 1] += 0.6 * data[t - 1, 0]
        data[t, 2] += 0.5 * data[t - 1, 1]
    return pd.DataFrame(data, columns=[f"X{i}" for i in range(d)])


def test_schema_shape():
    report = inspect_df(_linear_var())
    for key in (
        "schema_version",
        "data",
        "facts",
        "recommendation",
        "cost_class",
        "warnings",
    ):
        assert key in report
    assert report["schema_version"] == 1
    assert report["cost_class"] in _COST_CLASSES
    d = report["data"]
    assert d["n_vars"] == 4 and d["n_rows"] == 300
    assert set(
        ("algorithm", "ci_test", "include_C", "c_preset", "max_lag", "rationale")
    ) <= set(report["recommendation"])
    facts = report["facts"]
    assert "linearity" in facts and "stationarity" in facts
    assert facts["stationarity"]["form"] in {"seasonal", "curved", "trend", "none"}


def test_missing_column_warns():
    df = _linear_var()
    df.loc[df.index[: len(df) // 2], "X3"] = np.nan  # 50% missing
    report = inspect_df(df)
    assert any("X3" in w for w in report["warnings"])
    assert "X3" in report["data"]["missing_by_col"]


def test_constant_column_warns():
    df = _linear_var()
    df["X0"] = 1.0  # constant
    report = inspect_df(df)
    assert "X0" in report["data"]["constant_cols"]
    assert any("Constant" in w or "constant" in w for w in report["warnings"])


def test_non_numeric_column_is_skipped_with_a_warning():
    """A date column made discrete detection fail on strings."""
    df = _linear_var()
    df["date"] = pd.date_range("2020-01-01", periods=len(df)).astype(str)
    df["label"] = np.where(np.arange(len(df)) % 2, "up", "down")
    report = inspect_df(df)
    assert report["data"]["n_vars"] == 4
    assert any("date" in w and "label" in w for w in report["warnings"])
    assert report["recommendation"] == inspect_df(_linear_var())["recommendation"]


def test_timedelta_column_is_flagged():
    df = _linear_var()
    df["dur"] = pd.to_timedelta(np.arange(len(df)), unit="s")
    report = inspect_df(df)
    assert report["data"]["n_vars"] == 4
    assert any("Non-numeric" in w and "dur" in w for w in report["warnings"])


def _nonlinear_var(T=400, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((T, 3))
    x[1:, 1] += 2.0 * np.sin(2.0 * x[:-1, 0])
    x[1:, 2] += x[:-1, 1] ** 2
    return pd.DataFrame(x, columns=["a", "b", "c"])


def test_missing_values_keep_nonlinearity_detection():
    """One NaN per column made every RESET p-value NaN, read as linear."""
    df = _nonlinear_var()
    full = inspect_df(df)["facts"]["linearity"]
    assert full["is_nonlinear"] and full["global_pvalue"] < 1e-4
    rng = np.random.default_rng(1)
    for c in df.columns:
        df.loc[rng.choice(len(df), 4, replace=False), c] = np.nan
    lin = inspect_df(df)["facts"]["linearity"]
    assert lin["fraction_nonlinear"] == pytest.approx(
        full["fraction_nonlinear"], abs=0.1
    )
    assert lin["is_nonlinear"] and lin["global_pvalue"] < 1e-4


def test_max_lag_override():
    report = inspect_df(_linear_var(), max_lag=7)
    assert report["facts"]["suggested_max_lag"] == 7
    assert report["recommendation"]["max_lag"] == 7


def test_json_serialisable():
    import json

    report = inspect_df(_linear_var())
    json.dumps(report, default=str)  # must not raise


# ── facts["latent_factor"] ───────────────────────────────────────────────────
# Positive-evidence-only diagnostic: it can assert that a pervasive factor IS
# present, but "not detected" never means "no confounding" (a confounder touching
# two or three variables leaves no dominant eigenvalue). The tests below pin that
# asymmetry, not just the happy path.
def _pervasive(T=600, d=8, n_factors=2, seed=0):
    """Low-rank innovations: a few latent factors drive every variable."""
    rng = np.random.default_rng(seed)
    factors = rng.standard_normal((T, n_factors))
    loadings = rng.standard_normal((n_factors, d))
    data = 2.0 * (factors @ loadings)
    data[1:, 1] += 0.6 * data[:-1, 0]
    data += 0.3 * rng.standard_normal((T, d))
    return pd.DataFrame(data, columns=[f"X{i}" for i in range(d)])


def test_latent_factor_detected_on_pervasive_data():
    lf = inspect_df(_pervasive())["facts"]["latent_factor"]
    assert lf["detected"] is True
    assert lf["spectral_ratio"] > lf["tau"]


def test_latent_factor_not_detected_on_full_rank_data():
    lf = inspect_df(_linear_var(T=600, d=8))["facts"]["latent_factor"]
    assert lf["detected"] is False
    assert lf["spectral_ratio"] <= lf["tau"]


@pytest.mark.parametrize(
    "df",
    [
        pytest.param(
            pd.DataFrame(
                np.where(
                    np.random.default_rng(1).random((300, 6)) < 0.3,
                    np.nan,
                    np.random.default_rng(0).standard_normal((300, 6)),
                ),
                columns=[f"X{i}" for i in range(6)],
            ),
            id="mostly_missing_values",
        ),
        pytest.param(
            pd.DataFrame({"X0": np.random.default_rng(0).standard_normal(300)}),
            id="single_column",
        ),
        pytest.param(
            pd.DataFrame(
                np.random.default_rng(0).standard_normal((6, 8)),
                columns=[f"X{i}" for i in range(8)],
            ),
            id="underdetermined_T_lt_d",
        ),
    ],
)
def test_latent_factor_guards_report_none_not_false(df):
    """The VAR(1) least-squares fit behind the statistic cannot run on these.

    ``None`` (not ``False``) is required: "could not check" must never be
    readable as "checked and found nothing".
    """
    import json

    report = inspect_df(df)
    lf = report["facts"]["latent_factor"]
    assert lf == {"detected": None, "spectral_ratio": None, "tau": None}
    json.dumps(report, default=str)  # stays serialisable


def test_deconfound_nudge_only_fires_on_positive_detection():
    assert "deconfound" in inspect_df(_pervasive())["recommendation"]["rationale"]
    rec = inspect_df(_linear_var(T=600, d=8))["recommendation"]
    assert "deconfound" not in rec["rationale"]


def test_latent_factor_does_not_change_algorithm_choice():
    """LUCID is orthogonal post-processing, not a discovery-algorithm alternative."""
    pervasive, plain = _pervasive(d=8), _linear_var(T=600, d=8)
    a = inspect_df(pervasive)["recommendation"]
    b = inspect_df(plain)["recommendation"]
    assert a["algorithm"] == b["algorithm"]
    assert a["include_C"] == b["include_C"]


def test_latent_factor_block_unavailable_when_threshold_unreachable():
    # With T_eff = T - d - 2 the auto threshold can reach 1 on narrow-but-short
    # panels; the top-2 trace share cannot exceed 1, so the check cannot fire there.
    from causalts.inspection import _latent_factor_block

    for d, T in [(2, 5000), (3, 300), (4, 60), (10, 13), (10, 22), (20, 23), (20, 28)]:
        out = _latent_factor_block(np.random.default_rng(0).normal(size=(T, d)))
        assert out == {"detected": None, "spectral_ratio": None, "tau": None}
    ok = _latent_factor_block(np.random.default_rng(0).normal(size=(200, 10)))
    assert ok["detected"] is False and ok["tau"] < 1


def test_variance_dependence_fact_and_recommendation():
    rng = np.random.default_rng(0)
    T, d = 600, 4
    x = np.zeros((T, d))
    for t in range(1, T):
        scale = np.ones(d)
        scale[3] = np.exp(0.6 * x[t - 1, 0])
        x[t] = 0.4 * x[t - 1] + scale * rng.normal(size=d)
    report = inspect_df(pd.DataFrame(x, columns=["a", "b", "c", "z"]))
    vd = report["facts"]["variance_dependence"]
    assert vd["detected"] is True and "a -> z" in vd["pairs"]
    assert report["recommendation"]["ci_test"] == "rcot"
    assert report["recommendation"]["refine"] == "grace"


def test_contemporaneous_only_skips_variance_check_and_refinement():
    df = pd.DataFrame(np.random.default_rng(0).normal(size=(200, 3)))
    out = inspect_df(df, max_lag=0)
    assert out["facts"]["variance_dependence"]["detected"] is None
    assert out["recommendation"]["refine"] is None


def test_variance_check_skipped_above_budget(monkeypatch):
    import causalts.inspection as ins

    monkeypatch.setattr(ins, "_VARIANCE_CHECK_BUDGET", 100)
    df = pd.DataFrame(np.random.default_rng(0).normal(size=(200, 3)))
    out = inspect_df(df, max_lag=1)
    vd = out["facts"]["variance_dependence"]
    assert vd["detected"] is None and vd["reason"] == "too_large"
    assert "check skipped" in out["recommendation"]["rationale"]


def test_variance_check_not_applicable_for_one_variable():
    df = pd.DataFrame({"x": np.random.default_rng(0).normal(size=200)})
    out = inspect_df(df, max_lag=1)
    assert out["facts"]["variance_dependence"]["reason"] == "not_applicable"
    assert "variance-dependence check" not in out["recommendation"]["rationale"]


# --- variance-dependence and latent-factor checks with missing values (#261) --


def _variance_parent_frame(T=300, seed=0):
    """x(t-1) sets the noise scale of y(t)."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=T)
    y = np.r_[0, np.exp(x[:-1])] * rng.normal(size=T)
    return pd.DataFrame({"x": x, "y": y})


def _latent_factor_frame(T=500, d=6, seed=0):
    """One latent factor behind every series."""
    rng = np.random.default_rng(seed)
    F = rng.normal(size=T)
    return pd.DataFrame({f"v{i}": 0.9 * F + 0.4 * rng.normal(size=T) for i in range(d)})


def _with_nan(df, cells):
    out = df.copy()
    for row, col in cells:
        out.iloc[row, col] = np.nan
    return out


def _check_outcome(report):
    facts, rec = report["facts"], report["recommendation"]
    return (
        facts["variance_dependence"]["detected"],
        facts["latent_factor"]["detected"],
        rec["ci_test"],
        rec["refine"],
    )


@pytest.mark.parametrize(
    "make, expected",
    [
        (_variance_parent_frame, (True, None, "rcot", "grace")),
        (_latent_factor_frame, (False, True, "parcorr", "reap")),
    ],
    ids=["variance_parent", "latent_factor"],
)
@pytest.mark.parametrize(
    "cells",
    [
        [(100, 0)],
        # A few gaps, at both ends of the series too.
        [(0, 1), (50, 1), (51, 1), (52, 1), (-1, 1), (200, 0)],
    ],
    ids=["one_gap", "few_gaps"],
)
def test_a_few_missing_values_keep_the_variance_and_latent_factor_checks(
    make, expected, cells
):
    complete = inspect_df(make(), max_lag=1)
    assert _check_outcome(complete) == expected
    assert not any("interpolated" in w for w in complete["warnings"])

    gappy = inspect_df(_with_nan(make(), cells), max_lag=1)
    assert _check_outcome(gappy) == expected
    assert gappy["facts"]["variance_dependence"]["reason"] is None
    (note,) = [w for w in gappy["warnings"] if "interpolated" in w]
    assert "variance-dependence" in note
    assert ("latent-factor" in note) == (expected[1] is not None)
    # The missing values are still reported and imputed for discovery.
    assert gappy["recommendation"]["params"] == {"impute": "var_em"}


@pytest.mark.parametrize(
    "make_missing",
    [
        # More than 20 % of all values.
        lambda df: df.mask(np.random.default_rng(1).random(df.shape) < 0.3),
        # One column more than half missing (under 20 % overall).
        lambda df: df.assign(v0=df["v0"].mask(np.arange(len(df)) < 0.6 * len(df))),
    ],
    ids=["overall_share", "one_column"],
)
def test_mostly_missing_data_keeps_both_checks_unchecked(make_missing):
    df = make_missing(_latent_factor_frame())
    out = inspect_df(df, max_lag=1)
    vd, lf = out["facts"]["variance_dependence"], out["facts"]["latent_factor"]
    assert vd["detected"] is None and vd["reason"] == "unavailable"
    assert lf == {"detected": None, "spectral_ratio": None, "tau": None}
    assert not any("interpolated" in w for w in out["warnings"])
    # The rationale names missingness as a reason the check could not run.
    rationale = out["recommendation"]["rationale"]
    assert "variance-dependence check could not run (too few rows" in rationale
    assert "or too many missing values: over" in rationale
    assert "over 20% of all values or 50% of a column" in rationale


def test_clustered_gaps_do_not_create_variance_only_parents():
    """Null case: interpolated stretches are noise-free lines, which must not
    read as a scale effect. Homoskedastic VAR(1) with whole-row outages, and
    with one long interior gap near the per-column cap."""
    rng = np.random.default_rng(0)
    T, d = 500, 6
    A = 0.4 * np.eye(d)
    A[1, 0] = 0.3  # a mean link, not a variance one
    x = np.zeros((T, d))
    for t in range(1, T):
        x[t] = A @ x[t - 1] + rng.normal(size=d)
    base = pd.DataFrame(x, columns=[f"V{i}" for i in range(d)])
    outages = base.copy()
    for s in range(20, T - 20, 55):
        outages.iloc[s : s + 10, :] = np.nan
    long_gap = base.copy()
    long_gap.iloc[140:360, 0] = np.nan
    for df in (outages, long_gap):
        vd = inspect_df(df, max_lag=1)["facts"]["variance_dependence"]
        assert vd["detected"] is False


def test_an_infinity_keeps_both_checks_unchecked():
    df = _with_nan(_latent_factor_frame(), [(10, 2)])
    df.iloc[100, 0] = np.inf
    # The infinity is named in a warning and in the report's warnings;
    # the facts are unchanged
    with pytest.warns(UserWarning, match=r"column\(s\) \['v0'\] hold infinite"):
        out = inspect_df(df, max_lag=1)
    assert out["facts"]["variance_dependence"]["reason"] == "unavailable"
    assert out["facts"]["latent_factor"]["detected"] is None
    assert sum("['v0'] hold infinite" in w for w in out["warnings"]) == 1
    assert not any("interpolated" in w for w in out["warnings"])


def test_gap_filled_interpolates_inside_and_drops_the_ends():
    from causalts.inspection import _gap_filled

    arr = np.array([[np.nan, 1.0], [2.0, np.nan], [np.nan, 5.0], [6.0, np.nan]])
    with pytest.MonkeyPatch.context() as mp:
        # The toy array is 50 % missing; lift the cut-off to look at the fill.
        mp.setattr("causalts.inspection._GAP_FILL_MAX_MISSING", 1.0)
        filled, done = _gap_filled(arr)
    assert done
    # Row 0 precedes column 0's first value and row 3 follows column 1's last.
    np.testing.assert_allclose(filled, [[2, 3], [4, 5]])
    assert np.isnan(arr).sum() == 4  # the input is left untouched
    complete = np.ones((3, 2))
    out, done = _gap_filled(complete)
    assert out is complete and not done


def test_a_late_starting_series_is_not_held_flat():
    """A column that starts late (a long leading gap, within the caps) keeps
    the checks running on the rows where it is observed, with no flat run."""
    from causalts.inspection import _gap_filled

    df = _latent_factor_frame()
    T = len(df)
    lead = int(0.4 * T)
    df.iloc[:lead, 0] = np.nan
    filled, done = _gap_filled(df.to_numpy(dtype=float))
    assert done and filled.shape == (T - lead, df.shape[1])
    np.testing.assert_allclose(filled[:, 0], df.iloc[lead:, 0].to_numpy())
    out = inspect_df(df, max_lag=1)
    assert out["facts"]["latent_factor"]["detected"] is not None
    (note,) = [w for w in out["warnings"] if f"{lead} of {T} rows" in w]
    assert "interpolated" not in note  # only the leading rows were left out


def test_ends_dropped_in_different_columns_can_leave_too_little():
    """Trimming adds up across columns: a late start in one and an early end in
    another pass both caps but keep only the middle rows, so both checks stay
    unchecked."""
    from causalts.inspection import _gap_filled

    df = _latent_factor_frame()
    T = len(df)
    df.iloc[: int(0.45 * T), 0] = np.nan
    df.iloc[T - int(0.45 * T) :, 1] = np.nan
    arr = df.to_numpy(dtype=float)
    out_arr, done = _gap_filled(arr)
    assert not done and out_arr is arr
    out = inspect_df(df, max_lag=1)
    assert out["facts"]["variance_dependence"]["reason"] == "unavailable"
    assert out["facts"]["latent_factor"]["detected"] is None
    assert not any("interpolated" in w for w in out["warnings"])


def test_one_numeric_column_does_not_warn_about_untestable_linearity():
    """A date + value frame leaves one column: no pair to test, no failure."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=200).astype(str),
            "x": rng.normal(size=200),
        }
    )
    out = inspect_df(df, max_lag=1)
    assert out["facts"]["linearity"]["n_tested"] == 0
    assert not any("Linearity could not be tested" in w for w in out["warnings"])
    rationale = out["recommendation"]["rationale"]
    assert "fewer than two numeric columns" in rationale
    assert "approximately linear" not in rationale
    assert "linearity could not be tested" not in rationale


def _bool_variance_panel(T=600, seed=0):
    """A Boolean b that only moves the noise scale of y one step later."""
    rng = np.random.default_rng(seed)
    b = rng.random(T) < 0.5
    y = np.r_[0.0, np.where(b[:-1], 3.0, 0.3)] * rng.normal(size=T)
    return pd.DataFrame({"b": b, "y": y, "z": rng.normal(size=T)})


def test_boolean_columns_reach_the_variance_check():
    out = inspect_df(_bool_variance_panel(), max_lag=1)
    vd = out["facts"]["variance_dependence"]
    assert vd["detected"] is True and "b -> y" in vd["pairs"]
    assert out["data"]["discrete_cols"] == ["b"]


def test_discover_df_accepts_boolean_columns():
    from causalts.inspection import discover_df

    df = _bool_variance_panel(T=200)
    res = discover_df(df, ci_test="cmiknn-mixed-gpu", max_lag=1)
    assert np.asarray(res.cg_tig).shape[:2] == (3, 3)


def test_object_true_false_column_with_blank_is_numeric():
    """read_csv leaves True/False with a blank cell as an object column."""
    from causalts.inspection import numeric_frame

    df = _bool_variance_panel(T=200)
    col = df["b"].astype(object)
    col.iloc[3] = None
    df["b"] = col
    out = numeric_frame(df)
    assert out["b"].dtype == np.float64 and np.isnan(out["b"].iloc[3])
    assert inspect_df(df, max_lag=1)["data"]["discrete_cols"] == ["b"]


def test_numeric_categorical_column_is_numeric():
    """parquet/feather keep a category dtype; numeric categories are a number."""
    from causalts.inspection import non_numeric_columns, numeric_frame

    df = pd.DataFrame(
        {
            "x": [0.1, 0.2, 0.3, 0.4],
            "c": pd.Categorical([0, 1, None, 1]),
            "s": pd.Categorical(["a", "b", "a", "b"]),
        }
    )
    out = numeric_frame(df)
    assert out["c"].dtype == np.float64
    assert out["c"].tolist()[:2] == [0.0, 1.0] and np.isnan(out["c"].iloc[2])
    assert non_numeric_columns(out) == ["s"]


def test_any_missing_value_warns_and_imputes():
    df = pd.DataFrame(
        np.random.default_rng(0).normal(size=(120, 3)), columns=list("abc")
    )
    df.iloc[5, 1] = np.nan
    out = inspect_df(df, max_lag=1)
    assert any("b has missing values" in w for w in out["warnings"])
    assert out["recommendation"]["refine_params"].get("impute") == "var_em"


def test_merge_lag0_restores_candidate_contemporaneous_edges():
    from causalts.inspection import merge_lag0

    refined = np.zeros((3, 3, 2))
    refined[0, 1, 1] = 1
    candidate = np.zeros((2, 2, 2))
    candidate[0, 1, 0] = 1
    candidate[1, 0, 1] = 1  # lagged edges of the candidate are not copied
    g = merge_lag0(refined, candidate)
    assert g[0, 1, 0] == 1 and g[0, 1, 1] == 1 and g[1, 0, 1] == 0
    assert g.shape == refined.shape and refined[0, 1, 0] == 0


def test_no_numeric_columns_raises():
    """Numbers parsed as strings left a normal-looking report for d=0."""
    df = pd.DataFrame({"a": ["1,000", "2,000"] * 50, "b": ["3,000", "4,000"] * 50})
    with pytest.raises(ValueError, match="no numeric columns.*'a', 'b'"):
        inspect_df(df)


def test_untestable_linearity_is_reported():
    """Columns observed on disjoint rows: no RESET test can run."""
    df = _linear_var(T=300, d=3)
    rows = np.arange(len(df))
    for i, c in enumerate(df.columns):
        df.loc[rows % 3 != i, c] = np.nan
    report = inspect_df(df)
    lin = report["facts"]["linearity"]
    assert lin["n_tested"] == 0
    assert any("Linearity could not be tested" in w for w in report["warnings"])
    rationale = report["recommendation"]["rationale"]
    assert "approximately linear" not in rationale
    assert "linearity could not be tested" in rationale


def test_cli_inspect_no_numeric_columns_is_a_clean_error(tmp_path):
    from click.testing import CliRunner

    from causalts.cli import main

    path = tmp_path / "d.csv"
    pd.DataFrame({"a": ["1,000", "2,000"] * 50}).to_csv(path, index=False)
    res = CliRunner().invoke(main, ["inspect", str(path)])
    assert res.exit_code != 0
    assert "no numeric columns" in res.output
    assert not isinstance(res.exception, ValueError)


def test_check_linearity_max_lag_beyond_series_length():
    """A lag longer than the series leaves nothing to test instead of raising."""
    from causalts.utils.linearity import check_linearity

    data = np.random.default_rng(0).standard_normal((20, 2))
    res = check_linearity(data, max_lag=30)
    assert res["n_tested"] == len(res["results"]) > 0
    assert all(r["lag"] <= 10 for r in res["results"])


# --- edges_from_graph / diagnostics_from_graph with appended C nodes ---------


def _repro_graph():
    # [A, C2, C]: A(t-1) -> C2(t), and the C node points to A and C2 at lag 0.
    g = np.zeros((3, 3, 2), dtype=int)
    g[0, 1, 1] = 1
    g[2, 0, 0] = 1
    g[2, 1, 0] = 1
    return g


def test_edges_from_graph_without_c_names_is_unchanged():
    from causalts.inspection import diagnostics_from_graph, edges_from_graph

    g = _repro_graph()
    pv = np.full(g.shape, np.nan)
    pv[0, 1, 1] = 0.01
    assert edges_from_graph(g, ["A", "C2"], pv) == [
        {"source": "A", "target": "C2", "lag": 1, "pvalue": 0.01},
        {"source": "C2", "target": "A", "lag": 0, "pvalue": None},
        {"source": "C2", "target": "C2", "lag": 0, "pvalue": None},
    ]
    d = diagnostics_from_graph(g, ["A", "C2"], 0.1)
    assert d["n_edges"] == 3 and d["contemporaneous"] == 2 and d["saturated"]
    assert "nonstationary_vars" not in d


def test_c_node_edges_are_named_and_flagged():
    from causalts.inspection import edges_from_graph

    g = _repro_graph()
    pv = np.arange(g.size, dtype=float).reshape(g.shape) / 100
    edges = edges_from_graph(g, ["A", "C2"], pv, c_names=["C_lin"])
    assert edges == [
        {"source": "A", "target": "C2", "lag": 1, "pvalue": pv[0, 1, 1]},
        {
            "source": "C_lin",
            "target": "A",
            "lag": 0,
            "pvalue": pv[2, 0, 0],
            "c_node": True,
        },
        {
            "source": "C_lin",
            "target": "C2",
            "lag": 0,
            "pvalue": pv[2, 1, 0],
            "c_node": True,
        },
    ]
    # No recorded names: the plot's fallback label.
    assert edges_from_graph(g, ["A", "C2"], c_names=[])[1]["source"] == "C"


def test_diagnostics_cover_observed_block_with_c_names():
    from causalts.inspection import diagnostics_from_graph

    d = diagnostics_from_graph(_repro_graph(), ["A", "C2"], c_names=["C_lin"])
    assert d == {
        "n_edges": 1,
        "density": 0.125,
        "self_loops": 0,
        "contemporaneous": 0,
        "lagged": 1,
        "max_in_degree": 1,
        "hub": "C2",
        "empty": False,
        "saturated": False,
        "nonstationary_vars": ["A", "C2"],
    }


def test_empty_c_names_on_a_graph_without_c_rows():
    from causalts.inspection import diagnostics_from_graph, edges_from_graph

    g = _repro_graph()[:2, :2]
    d = diagnostics_from_graph(g, ["A", "C2"], c_names=[])
    assert d["n_edges"] == 1 and d["nonstationary_vars"] == []
    assert [e["source"] for e in edges_from_graph(g, ["A", "C2"], c_names=[])] == ["A"]


def test_c_only_links_give_empty_diagnostics():
    from causalts.inspection import diagnostics_from_graph, edges_from_graph

    g = _repro_graph()
    g[0, 1, 1] = 0
    d = diagnostics_from_graph(g, ["x", "y"], c_names=["C_lin"])
    assert d["empty"] is True and d["n_edges"] == 0 and d["hub"] is None
    assert d["nonstationary_vars"] == ["x", "y"]
    edges = edges_from_graph(g, ["x", "y"], c_names=["C_lin"])
    assert len(edges) == 2 and all(e["c_node"] for e in edges)


def test_c_node_names_never_clash_with_columns():
    from causalts.inspection import c_node_labels, edges_from_graph

    assert c_node_labels(["A", "C_lin"], 1, ["C_lin"]) == ["C_lin_1"]
    assert c_node_labels(["C_lin", "C_lin_1"], 2, ["C_lin", "C_sin"]) == [
        "C_lin_2",
        "C_sin",
    ]
    # Fallback labels for unnamed C columns, also made unique.
    assert c_node_labels(["C1"], 2) == ["C1_1", "C2"]
    assert c_node_labels(["C"], 1) == ["C_1"]
    # Multi-column preset: each C column keeps its own name.
    g = np.zeros((4, 4, 2), dtype=int)
    g[2, 0, 0] = g[3, 1, 0] = g[1, 3, 1] = 1
    edges = edges_from_graph(g, ["C_lin", "C_sin"], c_names=["C_lin", "C_sin"])
    assert [(e["source"], e["target"]) for e in edges] == [
        ("C_sin", "C_sin_1"),
        ("C_lin_1", "C_lin"),
        ("C_sin_1", "C_sin"),
    ]
    assert all(e["c_node"] for e in edges)


def test_finite_data_gives_no_infinity_warning():
    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = inspect_df(_latent_factor_frame(), max_lag=1)
    assert not any("infinite" in str(w.message) for w in caught)
    assert not any("infinite" in w for w in out["warnings"])


def test_discover_df_names_a_text_column():
    # A text column used to fail with numpy's isnan TypeError (CDNOTS)
    # or "could not convert string to float" (others); the error now names it
    # and is still both a TypeError and a ValueError.
    from causalts.inspection import NonNumericColumnsError, discover_df

    df = pd.DataFrame(np.random.default_rng(0).normal(size=(60, 2)), columns=["a", "b"])
    df["label"] = ["x", "y", "z"] * 20
    df["cat"] = pd.Categorical(["u", "v"] * 30)
    with pytest.raises(NonNumericColumnsError, match=r"\['label', 'cat'\]") as e:
        discover_df(df, max_lag=1)
    assert isinstance(e.value, TypeError) and isinstance(e.value, ValueError)


def test_discover_df_leaves_dates_and_numeric_strings_alone():
    from causalts.inspection import _raise_unreadable_columns

    df = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
    df["when"] = pd.date_range("2020", periods=3)
    df["s"] = pd.Series(["1.5", "2", None], dtype=object)
    _raise_unreadable_columns(df)  # no error: some algorithms accept these


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


def test_inspect_df_duplicate_names_and_bad_max_lag_get_clear_errors():
    X = np.random.default_rng(0).normal(size=(200, 3))
    with pytest.raises(ValueError, match=r"unique column names; duplicated: \['a'\]"):
        inspect_df(pd.DataFrame(X, columns=["a", "a", "b"]))
    with pytest.raises(TypeError, match="max_lag must be a non-negative integer"):
        inspect_df(pd.DataFrame(X, columns=list("abc")), max_lag="2")
    # A numeric and a label column sharing a name, and two object (True/False
    # read from a file) columns sharing one, failed inside numeric_frame.
    df = pd.DataFrame(X, columns=list("abc"))
    df.insert(3, "a", "lbl", allow_duplicates=True)
    with pytest.raises(ValueError, match=r"duplicated: \['a'\]"):
        inspect_df(df)
    df = pd.DataFrame(X, columns=list("abc"))
    flags = pd.Series([True, False] * 100, dtype=object)
    df.insert(3, "f", flags)
    df.insert(4, "f", flags, allow_duplicates=True)
    with pytest.raises(ValueError, match=r"duplicated: \['f'\]"):
        inspect_df(df)
    # Duplicated non-numeric columns are dropped before the check, as before.
    df = pd.DataFrame(X, columns=list("abc"))
    dates = pd.date_range("2020", periods=200)
    df.insert(3, "d", dates)
    df.insert(4, "d", dates, allow_duplicates=True)
    assert "facts" in inspect_df(df)
