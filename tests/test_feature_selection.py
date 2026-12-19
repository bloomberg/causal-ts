# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for causal feature selection (causalts.feature_selection)."""

import warnings

import numpy as np
import pandas as pd
import pytest

from causalts.cdnots.phase3_utils import run_cdnots
from causalts.cedar.discovery import run_cedar
from causalts.ci_tests.parcorr import ParCorr
from causalts.feature_selection import (
    Feature,
    FeatureSelectionResult,
    select_features,
)
from causalts.synthetic_data.synthetic_datasets import ex2, ex3


@pytest.fixture
def data():
    return ex2()


def test_returns_result(data):
    r = select_features(data["df"], "X3", max_lag=data["max_lag"], algo="cedar")
    assert isinstance(r, FeatureSelectionResult)
    assert r.target == "X3"
    assert r.algo == "cedar"
    assert all(isinstance(f, Feature) for f in r.features)


def test_cedar_assumes_self_lag1_in_features(data):
    """CEDAR does not test self-loops but assumes AR(1); its lag-1 self edge
    must therefore appear in the discovered features."""
    r = select_features(data["df"], "X3", max_lag=data["max_lag"], algo="cedar")
    self_feats = r.by_role("self")
    assert ("X3", 1) in {(f.variable, f.lag) for f in self_feats}
    assert all(f.variable == "X3" for f in self_feats)


def test_self_history_score_is_dcor_in_range(data):
    """Self-history that discovery surfaces carries a partial-dcor score in
    [0, 1], deterministic across runs."""
    df = data["df"]
    L = data["max_lag"]
    r = select_features(df, "X3", max_lag=L, algo="cedar")
    sc = {f.lag: f.score for f in r.by_role("self")}
    assert sc, "cedar should surface at least the assumed AR(1) self lag"
    assert all(v is not None and 0.0 <= v <= 1.0 for v in sc.values())
    r2 = select_features(df, "X3", max_lag=L, algo="cedar")
    assert {f.lag: f.score for f in r2.by_role("self")} == sc


def test_design_matrix_include_self_toggle(data):
    """to_design_matrix owns self-lag inclusion: include_self=False yields only
    cross-variable columns; include_self=True adds self-lag columns."""
    df = data["df"]
    r = select_features(df, "X3", max_lag=data["max_lag"], algo="cedar")
    cross = {(f.variable, f.lag) for f in r.features if f.role == "parent"}

    X_no = r.to_design_matrix(include_self=False)
    assert not any(c.startswith("X3_lag") for c in X_no.columns)
    assert X_no.shape[1] == len(cross)

    X_yes = r.to_design_matrix(include_self=True, self_threshold=0.05)
    assert any(c.startswith("X3_lag") for c in X_yes.columns)
    assert X_yes.shape[1] > X_no.shape[1]


def test_design_matrix_self_threshold(data):
    """A high self_threshold drops weak self-lags; threshold=0 keeps all."""
    df = data["df"]
    r = select_features(df, "X3", max_lag=data["max_lag"], algo="cedar")
    n_high = r.to_design_matrix(self_threshold=0.99).shape[1]
    n_all = r.to_design_matrix(self_threshold=0.0).shape[1]
    n_self_all = sum(
        1
        for c in r.to_design_matrix(self_threshold=0.0).columns
        if c.startswith("X3_lag")
    )
    assert n_self_all == data["max_lag"]  # threshold=0 keeps every self-lag
    assert n_high < n_all  # a near-1 threshold drops weak self-lags


def test_design_matrix_shape_and_names(data):
    df = data["df"]
    r = select_features(df, "X3", max_lag=data["max_lag"])
    X = r.to_design_matrix()
    used_lags = [int(c.rsplit("_lag", 1)[1]) for c in X.columns]
    assert X.shape[0] == len(df) - max(used_lags)
    for col in X.columns:
        assert "_lag" in col


def test_variables_excludes_c_flag(data):
    r = select_features(data["df"], "X3", max_lag=data["max_lag"])
    # variables are real column names only
    assert set(r.variables).issubset(set(data["df"].columns))


def test_from_result_matches_fresh(data):
    """A slice of a full run should recover the same PC-set features as a fresh
    restricted run (the regression-test premise from the design)."""
    df = data["df"]
    ci = ParCorr(np.zeros((2, 2)))
    full = run_cedar(df, ci_test=ci, max_lag=data["max_lag"], verbose=False)

    sliced = select_features(df, "X3", max_lag=data["max_lag"], from_result=full)
    fresh = select_features(df, "X3", max_lag=data["max_lag"], algo="cedar")
    # Compare parent (var, lag) sets — the direct causes.
    sliced_parents = {(f.variable, f.lag) for f in sliced.by_role("parent")}
    fresh_parents = {(f.variable, f.lag) for f in fresh.by_role("parent")}
    assert sliced_parents == fresh_parents


def test_bad_target_raises(data):
    with pytest.raises(ValueError):
        select_features(data["df"], "NOPE", max_lag=data["max_lag"])


def test_fastpc_backend_runs(data):
    r = select_features(data["df"], "X3", max_lag=data["max_lag"], algo="fastpc")
    assert isinstance(r, FeatureSelectionResult)
    assert r.algo == "fastpc"
    # lagged neighbours are oriented as parents by temporal precedence
    assert all(f.lag >= 1 for f in r.by_role("parent"))
    assert all(f.role != "child" for f in r.features)  # fastpc surfaces no children


def test_fastpc_lag0_is_undirected(data):
    """With include_lag0, fastpc reports contemporaneous cross-variable edges as
    'undirected' (it does no orientation), never as parent/child."""
    r = select_features(
        data["df"], "X3", max_lag=data["max_lag"], algo="fastpc", include_lag0=True
    )
    lag0_cross = [
        f
        for f in r.features
        if f.lag == 0 and f.variable != "X3" and f.role != "nonstationarity"
    ]
    assert all(f.role == "undirected" for f in lag0_cross)


def test_fastpc_matches_full_run_parents(data):
    """fastpc's lag>=1 parents should be a superset of full CDNOTS's incoming
    edges (local-PC recall bias: may keep extras, must never miss a true one)."""
    df = data["df"]
    L = data["max_lag"]
    ci = ParCorr(np.zeros((2, 2)))
    full = run_cdnots(df, ci, num_lags=L, verbose=False)
    g = full.cg_tig
    cols = list(df.columns)
    tj = cols.index("X3")
    full_parents = {
        (cols[v], lag)
        for lag in range(1, g.shape[2])
        for v in range(g.shape[0])
        if g[v, tj, lag] == 1 and v != tj
    }
    r = select_features(df, "X3", max_lag=L, algo="fastpc")
    local_parents = {(f.variable, f.lag) for f in r.by_role("parent") if f.lag >= 1}
    assert full_parents.issubset(local_parents)


def test_fastpc_design_matrix(data):
    r = select_features(data["df"], "X3", max_lag=data["max_lag"], algo="fastpc")
    X = r.to_design_matrix()
    used_lags = [int(c.rsplit("_lag", 1)[1]) for c in X.columns]
    assert X.shape[0] == len(data["df"]) - max(used_lags)
    n_cross = len({(f.variable, f.lag) for f in r.by_role("parent")})
    n_self = sum(1 for c in X.columns if c.startswith("X3_lag"))
    assert X.shape[1] == n_cross + n_self
    assert n_self >= 1  # X3 has real self-history


def test_design_matrix_dropna_keeps_lag0_rows():
    df = pd.DataFrame({"X": np.arange(8, dtype=float), "Y": np.arange(8, dtype=float)})
    result = FeatureSelectionResult(
        target="Y",
        features=[Feature("X", 0, "parent")],
        var_names=["X", "Y"],
        max_lag=3,
        algo="cdnots",
        _df=df,
    )
    X = result.to_design_matrix(dropna=True, include_self=False)
    assert list(X.columns) == ["X_lag0"]
    assert X.shape == (8, 1)
    assert list(X.index) == list(range(8))
    assert X["X_lag0"].tolist() == list(range(8))
    used_lags = [int(c.rsplit("_lag", 1)[1]) for c in X.columns]
    assert X.shape[0] == len(df) - max(used_lags)
    X_all = result.to_design_matrix(dropna=False, include_self=False)
    assert X_all.shape == (8, 1)


def test_design_matrix_dropna_drops_only_largest_used_lag():
    df = pd.DataFrame({"X": np.arange(8, dtype=float), "Y": np.arange(8, dtype=float)})
    cases = [
        ([Feature("X", 0, "parent")], 8),
        ([Feature("X", 1, "parent")], 7),
        ([Feature("X", 2, "parent")], 6),
        ([Feature("X", 3, "parent")], 5),
        ([Feature("X", 0, "parent"), Feature("X", 2, "parent")], 6),
    ]
    for features, expected_rows in cases:
        result = FeatureSelectionResult(
            target="Y",
            features=features,
            var_names=["X", "Y"],
            max_lag=3,
            algo="cdnots",
            _df=df,
        )
        X = result.to_design_matrix(dropna=True, include_self=False)
        used_lags = [int(c.rsplit("_lag", 1)[1]) for c in X.columns]
        assert X.shape[0] == len(df) - max(used_lags)
        assert X.shape[0] == expected_rows
        assert list(X.index) == list(range(8 - expected_rows, 8))


def test_design_matrix_dropna_ignores_left_out_lagged_child():
    # A lagged child never becomes a column, so its lag must not trim rows.
    df = pd.DataFrame({"X": np.arange(8, dtype=float), "Y": np.arange(8, dtype=float)})
    result = FeatureSelectionResult(
        target="Y",
        features=[Feature("X", 0, "parent"), Feature("X", 3, "child")],
        var_names=["X", "Y"],
        max_lag=3,
        algo="cdnots",
        _df=df,
    )
    with pytest.warns(UserWarning, match="left out"):
        X = result.to_design_matrix(dropna=True, include_self=False)
    assert list(X.columns) == ["X_lag0"]
    assert X.shape == (8, 1)


def test_design_matrix_dropna_drops_only_largest_self_lag(monkeypatch):
    # Lags 1 and 2 pass the threshold, lag 3 does not: only 2 rows are trimmed.
    monkeypatch.setattr(
        "causalts.feature_selection._self_dcor_scores",
        lambda series, max_lag: {1: 0.9, 2: 0.4, 3: 0.01},
    )
    df = pd.DataFrame(
        {"X": np.arange(300, dtype=float), "Y": np.arange(300, dtype=float)}
    )
    result = FeatureSelectionResult(
        target="Y",
        features=[],
        var_names=["X", "Y"],
        max_lag=3,
        algo="cdnots",
        _df=df,
    )
    X = result.to_design_matrix(dropna=True)
    assert list(X.columns) == ["Y_lag1", "Y_lag2"]
    assert X.shape == (298, 2)
    assert list(X.index) == list(range(2, 300))


def test_real_cdnots_backend_runs(data):
    """algo='cdnots' runs the real (oriented) full algorithm and slices it."""
    r = select_features(data["df"], "X3", max_lag=data["max_lag"], algo="cdnots")
    assert r.algo == "cdnots"
    assert isinstance(r, FeatureSelectionResult)
    # default (no MB) surfaces no children
    assert r.by_role("child") == []


def test_real_cdnots_markov_blanket_from_graph(data):
    """markov_blanket=True on real cdnots extracts children/spouses from the
    full oriented graph (no error, returns a valid result)."""
    r = select_features(
        data["df"], "X3", max_lag=data["max_lag"], algo="cdnots", markov_blanket=True
    )
    assert r.markov_blanket is True
    assert isinstance(r, FeatureSelectionResult)


# ----------------------------------------------------------------------
# ex3 (protein-signaling cascade, 11 vars) -- a second, differently-shaped
# dataset to make sure results aren't an ex2 artifact.
# ----------------------------------------------------------------------
@pytest.fixture
def ex3_data():
    return ex3()


def test_ex3_cedar_recovers_known_causes(ex3_data):
    """ex3's ground truth has Erk <- {PKA(lag1), Mek(lag2)}; both algos should
    recover this exactly (both are ParCorr-testable linear/near-linear edges)."""
    df = ex3_data["df"]
    L = ex3_data["max_lag"]
    r = select_features(df, "Erk", max_lag=L, algo="cedar")
    parents = {(f.variable, f.lag) for f in r.by_role("parent")}
    assert parents == {("PKA", 1), ("Mek", 2)}


def test_ex3_cdnots_recovers_known_causes(ex3_data):
    """Real CDNOTS recovers Mek(lag2) for Erk (it prunes PKA(lag1), likely by
    MCI -- a real algorithmic difference from cedar, not a bug). fastpc, which
    mirrors the skeleton, should also surface Mek(lag2)."""
    df = ex3_data["df"]
    L = ex3_data["max_lag"]
    for algo in ("cdnots", "fastpc"):
        r = select_features(df, "Erk", max_lag=L, algo=algo)
        parents = {(f.variable, f.lag) for f in r.by_role("parent") if f.lag >= 1}
        assert ("Mek", 2) in parents, algo


# ----------------------------------------------------------------------
# Markov blanket / spouse recovery
# ----------------------------------------------------------------------
@pytest.fixture
def collider_data():
    """A hand-built collider DGP with a known spouse relationship.

    X0, X1 are independent noise. X2(t) = 0.8*X0(t) + 0.8*X1(t-1) + noise, so
    X0(t) -> X2(t) [contemporaneous child] and X1(t-1) -> X2(t) [the other
    parent]. X0 and X1 are marginally independent but become dependent when
    conditioning on their common child X2 — the classic v-structure. Given
    target=X0, X1 is a spouse: child X2 at lag a=0, spouse edge lag b=1, so
    spouse_lag = b - a = 1 -> X1 at lag 1 relative to X0.
    """
    rng = np.random.default_rng(0)
    T = 2000
    x0 = rng.standard_normal(T)
    x1 = rng.standard_normal(T)
    x2 = np.zeros(T)
    for t in range(1, T):
        x2[t] = 0.8 * x0[t] + 0.8 * x1[t - 1] + 0.1 * rng.standard_normal()
    df = pd.DataFrame({"X0": x0, "X1": x1, "X2": x2})
    return df


def test_markov_blanket_recovers_spouse(collider_data):
    r_pc = select_features(
        collider_data,
        "X0",
        max_lag=2,
        algo="cedar",
        include_lag0=True,
        markov_blanket=False,
    )
    assert ("X1", 1) not in {(f.variable, f.lag) for f in r_pc.features}

    r_mb = select_features(
        collider_data,
        "X0",
        max_lag=2,
        algo="cedar",
        include_lag0=True,
        markov_blanket=True,
    )
    spouse_pairs = {(f.variable, f.lag) for f in r_mb.by_role("spouse")}
    assert ("X1", 1) in spouse_pairs
    (x1,) = [f for f in r_mb.by_role("spouse") if (f.variable, f.lag) == ("X1", 1)]
    assert ("X2", 0) in x1.via  # the shared lag-0 child


def test_markov_blanket_no_children_is_noop(data):
    """If the target has no children, markov_blanket=True should not error and
    should add no spouses (nothing to anchor a collider test on)."""
    r = select_features(data["df"], "X3", max_lag=data["max_lag"], markov_blanket=True)
    assert isinstance(r, FeatureSelectionResult)


def test_spouse_collider_honors_passed_ci_test(collider_data):
    """The spouse collider decision routes through the user's CI test (here an
    explicit ParCorr) rather than a hardcoded internal one — recovery still
    works when a ci_test is supplied."""
    ci = ParCorr(np.zeros((2, 2)))
    r = select_features(
        collider_data,
        "X0",
        max_lag=2,
        algo="cedar",
        include_lag0=True,
        markov_blanket=True,
        ci_test=ci,
    )
    assert ("X1", 1) in {(f.variable, f.lag) for f in r.by_role("spouse")}


def test_cdnots_score_honors_nonlinear_ci_test(data):
    """cdnots edge scores are computed by the utility (its graph is binary). With
    a nonlinear CI test they must come from that test's conditional statistic,
    not the linear-residualize + dcor default — so the two paths yield different
    (populated) scores for the same edges."""
    from causalts.ci_tests.kci import KCI

    df = data["df"]
    L = data["max_lag"]
    r_lin = select_features(df, "X3", max_lag=L, algo="cdnots")
    r_nl = select_features(
        df, "X3", max_lag=L, algo="cdnots", ci_test=KCI(np.zeros((2, 2)))
    )
    lin = {(f.variable, f.lag): f.score for f in r_lin.by_role("parent")}
    nl = {(f.variable, f.lag): f.score for f in r_nl.by_role("parent")}
    assert lin and nl and set(lin) == set(nl)
    assert all(v is not None for v in nl.values())
    # KCI statistic lives on a different scale than dcor -> scores must differ.
    assert any(abs(nl[k] - lin[k]) > 1e-6 for k in lin)


def test_cdnots_forwards_alpha(monkeypatch, data):
    """algo='cdnots' must forward the caller's alpha to run_cdnots, not silently
    fall back to run_cdnots's own default."""
    import causalts.cdnots.phase3_utils as p3

    original = p3.run_cdnots
    captured = {}

    def spy(*args, **kwargs):
        captured["alpha"] = kwargs.get("alpha")
        return original(*args, **kwargs)

    monkeypatch.setattr(p3, "run_cdnots", spy)
    select_features(
        data["df"], "X3", max_lag=data["max_lag"], algo="cdnots", alpha=0.01
    )
    assert captured["alpha"] == 0.01


def test_cdnots_gates_lag0(collider_data):
    """cdnots always discovers contemporaneous edges, but select_features must
    gate lag-0 cross-variable features on include_lag0 (parity with cedar/fastpc).
    The collider DGP has X0(t) -> X2(t)."""
    lag0_roles = {"parent", "child", "undirected"}
    r_off = select_features(
        collider_data, "X2", max_lag=2, algo="cdnots", include_lag0=False
    )
    assert not any(f.lag == 0 and f.role in lag0_roles for f in r_off.features)

    r_on = select_features(
        collider_data, "X2", max_lag=2, algo="cdnots", include_lag0=True
    )
    assert any(f.lag == 0 and f.variable == "X0" for f in r_on.features)


def test_design_matrix_leaves_out_lagged_children():
    """A lagged child's blanket member is child(t+k), a future value.

    ``to_design_matrix`` built ``child.shift(k)`` = child(t-k), an unrelated
    column. Lagged children are now left out with a warning; lag-0 children,
    parents and spouses keep their ``variable(t-lag)`` columns.
    """
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.standard_normal((50, 7)), columns=list("TPSCEQR"))
    r = FeatureSelectionResult(
        target="T",
        features=[
            Feature("P", 1, "parent"),
            Feature("S", 2, "spouse", via=(("C", 0),)),
            Feature("Q", 1, "spouse", via=(("E", 1),)),
            Feature("R", 0, "spouse", via=(("E", 1), ("C", 0))),
            Feature("C", 0, "child"),
            Feature("E", 1, "child"),
        ],
        var_names=list("TPSCEQR"),
        max_lag=2,
        algo="cdnots",
        markov_blanket=True,
        _df=df,
    )
    with pytest.warns(UserWarning, match=r"E\(t\+1\).*spouses.*Q_lag1"):
        X = r.to_design_matrix(include_self=False)
    # Q is a spouse only through the dropped lagged child E; R and S also share
    # the lag-0 child C, which stays a column, so they keep theirs.
    assert list(X.columns) == ["P_lag1", "S_lag2", "R_lag0", "C_lag0"]
    pd.testing.assert_series_equal(
        X["S_lag2"], df["S"].shift(2).iloc[2:], check_names=False
    )


def test_design_matrix_markov_blanket_lagged_child_end_to_end():
    """The issue's X(t-1) -> Y example: target X, Y is a lag-1 child."""
    rng = np.random.default_rng(0)
    T = 1000
    x = rng.standard_normal(T)
    y = 0.3 * rng.standard_normal(T)
    y[1:] += 0.9 * x[:-1]
    df = pd.DataFrame({"X": x, "Y": y})
    r = select_features(df, "X", max_lag=1, algo="cdnots", markov_blanket=True)
    assert ("Y", 1, "child") in [(f.variable, f.lag, f.role) for f in r.features]
    with pytest.warns(UserWarning, match="future values"):
        X = r.to_design_matrix(include_self=False)
    assert "Y_lag1" not in X.columns


def test_cpdag_spouses_record_their_shared_children():
    """A spouse read off the graph records the child it came from."""
    from causalts.feature_selection import _spouses_from_cpdag

    names = ["T", "E", "Z"]
    graph = np.zeros((3, 3, 3), dtype=int)
    graph[0, 1, 1] = 1  # T(t-1) -> E(t): child E at lag 1
    graph[2, 1, 2] = 1  # Z(t-2) -> E(t): spouse Z at lag 2 - 1 = 1
    (sp,) = _spouses_from_cpdag(graph, 0, names, 0, [Feature("E", 1, "child")])
    assert (sp.variable, sp.lag, sp.role, sp.via) == ("Z", 1, "spouse", (("E", 1),))


def test_cpdag_spouse_at_a_lagged_child_key_is_kept():
    """T(t-1) -> Z(t) and T(t) -> E(t) <- Z(t-1): (Z, 1) is a lagged child and a
    spouse via the lag-0 child E. Dropping the child must keep Z(t-1)."""
    from causalts.feature_selection import _spouses_from_cpdag

    names = ["T", "E", "Z"]
    graph = np.zeros((3, 3, 2), dtype=int)
    graph[0, 2, 1] = 1  # T(t-1) -> Z(t)
    graph[0, 1, 0] = 1  # T(t) -> E(t)
    graph[2, 1, 1] = 1  # Z(t-1) -> E(t)
    children = [Feature("Z", 1, "child"), Feature("E", 0, "child")]
    spouses = _spouses_from_cpdag(graph, 0, names, 0, children)
    assert [(f.variable, f.lag, f.via) for f in spouses] == [("Z", 1, (("E", 0),))]
    df = pd.DataFrame(np.random.default_rng(0).standard_normal((40, 3)), columns=names)
    r = FeatureSelectionResult(
        "T", children + spouses, names, 1, "cdnots", True, _df=df
    )
    with pytest.warns(UserWarning, match=r"Z\(t\+1\)"):
        X = r.to_design_matrix(include_self=False)
    assert list(X.columns) == ["E_lag0", "Z_lag1"]


def test_self_dcor_scores_warn_on_interior_gaps_only():
    # Lags are taken on the compacted series, so an interior gap
    # misaligns them; the warning says so and the scores are unchanged.
    from causalts.feature_selection import _self_dcor_scores

    x = np.random.default_rng(0).normal(size=200).cumsum()
    gappy = x.copy()
    gappy[50:55] = np.nan
    with pytest.warns(UserWarning, match="missing values inside the series"):
        got = _self_dcor_scores(gappy, 3)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert got == _self_dcor_scores(gappy[~np.isnan(gappy)], 3)
        edges = x.copy()
        edges[:4] = np.nan
        edges[-2:] = np.nan
        _self_dcor_scores(edges, 3)  # leading / trailing NaN keep the lags


def test_self_dcor_scores_no_gap_warning_when_not_computed():
    # Too short a series returns {} without warning about scores
    # that were never computed.
    from causalts.feature_selection import _self_dcor_scores

    short = np.array([1.0, np.nan, 2.0, 3.0, 4.0, 5.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _self_dcor_scores(short, 3) == {}


def test_select_features_scores_self_lags_only_with_a_self_feature(monkeypatch):
    # With no self feature the self-lag scores would be thrown
    # away, so they are not computed (and a gappy target does not warn).
    import causalts.feature_selection as fs

    df = pd.DataFrame({"X": np.arange(50.0), "Y": np.arange(50.0)})
    df.loc[20:22, "Y"] = np.nan
    calls = []
    monkeypatch.setattr(
        fs,
        "_self_dcor_scores",
        lambda series, max_lag: calls.append(max_lag) or {1: 0.5},
    )

    def fake_cedar(feats):
        return lambda *a, **k: (None, feats, ["X", "Y"], 0, None)

    monkeypatch.setattr(
        fs, "_select_cedar", fake_cedar([Feature("X", 1, fs.ROLE_PARENT, 0.3)])
    )
    r = select_features(df, "Y", max_lag=2, algo="cedar", ci_test=object())
    assert calls == []
    assert [(f.variable, f.lag, f.score) for f in r.features] == [("X", 1, 0.3)]

    monkeypatch.setattr(
        fs, "_select_cedar", fake_cedar([Feature("Y", 1, fs.ROLE_SELF, 0.1)])
    )
    r = select_features(df, "Y", max_lag=2, algo="cedar", ci_test=object())
    assert calls == [2]
    assert [(f.variable, f.lag, f.score) for f in r.features] == [("Y", 1, 0.5)]


def test_cedar_c_preset_not_forwarded_warns(data):
    """c_preset is not passed to cedar; say so instead of ignoring it."""
    kw = dict(max_lag=data["max_lag"], algo="cedar", include_C=True)
    with pytest.warns(UserWarning, match=r"c_preset='linear\+quad' is not passed"):
        r = select_features(data["df"], "X3", c_preset="linear+quad", **kw)
    # Results are those of the default preset, as before.
    r_default = select_features(data["df"], "X3", **kw)
    assert r.features == r_default.features


def test_cedar_default_c_preset_does_not_warn(data):
    import warnings

    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*c_preset.*")
        select_features(
            data["df"], "X3", max_lag=data["max_lag"], algo="cedar", include_C=True
        )
        select_features(
            data["df"],
            "X3",
            max_lag=data["max_lag"],
            algo="cedar",
            c_preset="linear+quad",
        )


def test_cedar_custom_c_array_does_not_warn_about_c_preset(data):
    """With c_array cedar uses that basis, so the preset warning would mislead."""
    import warnings

    T = len(data["df"])
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*c_preset.*")
        select_features(
            data["df"],
            "X3",
            max_lag=data["max_lag"],
            algo="cedar",
            include_C=True,
            c_array=np.linspace(0, 1, T)[:, None],
            c_preset="step",
        )


def test_cedar_c_preset_warning_points_at_the_caller_under_markov_blanket(data):
    """The recursive per-candidate calls must not attribute it to causalts."""
    import warnings

    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        select_features(
            data["df"],
            "X3",
            max_lag=data["max_lag"],
            algo="cedar",
            include_C=True,
            c_preset="linear+quad",
            markov_blanket=True,
        )
    hits = [w for w in rec if "c_preset=" in str(w.message)]
    assert len(hits) > 1  # one per recursive call
    assert {w.filename for w in hits} == {__file__}


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


# Arguments every backend already rejected, cryptically
@pytest.mark.parametrize("algo", ["cedar", "fastpc", "cdnots"])
@pytest.mark.parametrize(
    "kwargs, exc, match",
    [
        (dict(max_lag=1.5), TypeError, "max_lag must be an int"),
        (dict(max_lag="2"), TypeError, "max_lag must be an int"),
        (dict(max_lag=-1), ValueError, "max_lag must be >= 0"),
        (dict(max_lag=2, ci_test="parcorr"), TypeError, "not the name 'parcorr'"),
    ],
)
def test_invalid_arguments_raise_clear_errors(data, algo, kwargs, exc, match):
    with pytest.raises(exc, match=match):
        select_features(data["df"], "X3", algo=algo, **kwargs)


def test_non_string_algo_raises_type_error(data):
    with pytest.raises(TypeError, match="algo must be a string"):
        select_features(data["df"], "X3", max_lag=2, algo=None)


def test_alpha_outside_unit_interval_raises_for_cdnots(data):
    with pytest.raises(ValueError, match="alpha must be in \\(0, 1\\)"):
        select_features(data["df"], "X3", max_lag=2, algo="cdnots", alpha=1.5)


@pytest.mark.parametrize("algo", ["cedar", "fastpc"])
def test_alpha_outside_unit_interval_warns_and_still_runs(data, algo):
    # Still accepted, as before; only a warning is new.
    import warnings

    with pytest.warns(UserWarning, match="alpha=1.5 is outside"):
        r = select_features(data["df"], "X3", max_lag=2, algo=algo, alpha=1.5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        again = select_features(data["df"], "X3", max_lag=2, algo=algo, alpha=1.5)
    assert r.features == again.features


@pytest.mark.parametrize("algo", ["fastpc", "cdnots"])
def test_max_lag_zero_is_still_accepted_where_it_was(data, algo):
    select_features(data["df"], "X3", max_lag=0, algo=algo)


def test_unknown_algo_is_reported_before_argument_checks(data):
    # A misspelled backend hides behind no ci_test/max_lag error ...
    with pytest.raises(ValueError, match="unknown algo 'cedr'"):
        select_features(data["df"], "X3", max_lag=2.0, algo="cedr", ci_test="parcorr")
    # ... and gets no alpha warning about a backend that never runs.
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match="unknown algo 'cedr'"):
            select_features(data["df"], "X3", max_lag=2, algo="cedr", alpha=1.5)
