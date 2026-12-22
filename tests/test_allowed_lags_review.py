# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Regressions for the allowed_lags redesign: self-lag effects, the CLI
search-domain view, the CDNOTS structural domain, the p-value contract in
every engine, pair-level scoring, the lag_list migration errors and the
collider step over knowledge-removed pairs."""

import json
import warnings

import numpy as np
import pandas as pd
import pytest

from causalts.cdnots.ancestral import CausalKnowledge
from causalts.cdnots.phase3_utils import run_cdnots, run_cdnots_plus
from causalts.ci_tests.parcorr_gpu import ParCorrGPU
from causalts.result import CausalResult
from causalts.utils.helpers import evaluate_graph
from tests._dsep_oracle import DSepOracle


def _nan_cells(m):
    """Where the p-values are NaN: outside the domain, except that a lag-0
    pair keeps its (single) adjacency test unless both directions are out."""
    drop = ~m
    drop[:, :, 0] &= drop[:, :, 0].T
    return drop


def _ci():
    return ParCorrGPU(np.zeros((2, 2)), device="cpu")


def _lagged(T=800, seed=0, lag=3):
    """X0(t-lag) -> X1(t), X2 noise; X0 and X1 autocorrelated."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((T, 3))
    for t in range(lag, T):
        x[t, 0] += 0.5 * x[t - 1, 0]
        x[t, 1] += 0.4 * x[t - 1, 1] + 0.8 * x[t - lag, 0]
    return pd.DataFrame(x, columns=["X0", "X1", "X2"])


# --- 2. effects: a forbidden self-lag is flagged ------------------------------


def test_effect_warns_at_a_knowledge_forbidden_self_lag():
    pytest.importorskip("dowhy")
    kn = CausalKnowledge().forbid_edge("X0", "X0", lags=1)
    res = run_cdnots(_lagged(), _ci(), num_lags=3, include_C=False, knowledge=kn)
    assert not res.search_domain_mask[0, 0, 1]
    with pytest.warns(UserWarning, match=r"X0\(t-1\) -> X0\(t\).*indirect"):
        est = res.estimate_effect("X0", "X0", treatment_lag=1)
    assert np.isfinite(est.value)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        # a searched self-lag: no warning
        CausalResult._check_treatment_lag(res, "X0", "X0", 2)


def test_cli_effect_guard_warns_at_a_forbidden_self_lag(tmp_path):
    from causalts.cli import _warn_excluded_lag

    np.save(tmp_path / "estimated_graph.npy", np.zeros((2, 2, 3)))
    kn = CausalKnowledge().forbid_edge("A", "A", lags=1)
    summary = {
        "output_files": {"graph": "estimated_graph.npy"},
        "var_names": ["A", "B"],
        "max_lag": 2,
        "knowledge": kn.to_dict(),
    }
    (tmp_path / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    graph = str(tmp_path / "estimated_graph.npy")
    with pytest.warns(UserWarning, match="covers only indirect paths"):
        _warn_excluded_lag(graph, "A", "A", 1)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        _warn_excluded_lag(graph, "A", "A", 2)
        _warn_excluded_lag(graph, "A", "A", 0)  # not an effect: the effect code


def test_effect_warns_at_a_lag_the_algorithm_did_not_search():
    from causalts.cedar.discovery import run_cedar

    res = run_cedar(_lagged(lag=1), _ci(), max_lag=2, include_lag0=False)
    assert not res.search_domain_mask[:, :, 0].any()
    with pytest.warns(UserWarning, match=r"X0\(t-0\) -> X1\(t\).*algorithm's"):
        CausalResult._check_treatment_lag(res, "X0", "X1", 0)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        CausalResult._check_treatment_lag(res, "X0", "X1", 1)


def test_cli_effect_guard_reads_the_saved_search_domain(tmp_path):
    from click.testing import CliRunner

    from causalts.cli import _warn_excluded_lag, main

    csv = tmp_path / "data.csv"
    _lagged(lag=1).to_csv(csv, index=False)
    res = CliRunner().invoke(
        main,
        ["-q", "-s", "0", "-o", str(tmp_path / "o"), "discover", str(csv)]
        + ["--no-plot", "-a", "cedar", "--max-lag", "2"],
    )
    assert res.exit_code == 0, res.output
    (outdir,) = (tmp_path / "o").glob("discover_*")
    summary = json.loads((outdir / "summary.json").read_text(encoding="utf-8"))
    assert summary["output_files"]["search_domain_mask"] == "search_domain_mask.npy"
    graph = str(outdir / "estimated_graph.npy")
    # no --knowledge: lag 0 is outside the domain by Cedar's settings alone
    with pytest.warns(UserWarning, match="algorithm's settings"):
        _warn_excluded_lag(graph, "X0", "X1", 0)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        _warn_excluded_lag(graph, "X0", "X1", 1)


# --- 3. CLI: the search-domain view uses the result's own mask -----------------


def test_aligned_domain_crops_and_pads_with_false():
    from causalts.cli import _aligned_domain

    mask = np.ones((3, 3, 2), dtype=bool)  # 2 observed + 1 C row
    mask[0, 1, 1] = False
    out = _aligned_domain(mask, (2, 2, 4))
    assert out.shape == (2, 2, 4)
    assert not out[0, 1, 1] and out[1, 0, 1]
    assert not out[:, :, 2:].any()  # lags the run never had


def test_cli_search_domain_metrics_follow_cedar_without_lag0(tmp_path):
    from click.testing import CliRunner

    from causalts.cli import main

    csv = tmp_path / "data.csv"
    _lagged(lag=1).to_csv(csv, index=False)
    gt = np.zeros((3, 3, 2), dtype=int)
    gt[0, 1, 1] = 1
    gt[2, 1, 0] = 1  # a lag-0 edge: Cedar without --include-lag0 cannot search it
    np.save(tmp_path / "gt.npy", gt)
    res = CliRunner().invoke(
        main,
        ["-q", "-s", "0", "-o", str(tmp_path / "o"), "discover", str(csv)]
        + ["--no-plot", "-a", "cedar", "--allowed-lags", "1"]
        + ["--ground-truth", str(tmp_path / "gt.npy")],
    )
    assert res.exit_code == 0, res.output
    (outdir,) = (tmp_path / "o").glob("discover_*")
    full = json.loads((outdir / "metrics.json").read_text(encoding="utf-8"))
    dom = json.loads(
        (outdir / "metrics_search_domain.json").read_text(encoding="utf-8")
    )
    assert full["FN"] >= 1
    assert dom["FN"] == full["FN"] - 1  # the lag-0 miss is outside the domain


@pytest.mark.parametrize("algo, emitted", [("cedar", True), ("cdnots", False)])
def test_cli_search_domain_metrics_without_knowledge(tmp_path, algo, emitted):
    # Cedar's settings alone (no lag 0) narrow the domain; CDNOTS's do not.
    from click.testing import CliRunner

    from causalts.cli import main

    csv = tmp_path / "data.csv"
    _lagged(T=300, lag=1).to_csv(csv, index=False)
    gt = np.zeros((3, 3, 2), dtype=int)
    gt[0, 1, 1] = 1
    gt[2, 1, 0] = 1
    np.save(tmp_path / "gt.npy", gt)
    res = CliRunner().invoke(
        main,
        ["-q", "-s", "0", "-o", str(tmp_path / "o"), "discover", str(csv)]
        + ["--no-plot", "-a", algo, "--max-lag", "1"]
        + ["--ground-truth", str(tmp_path / "gt.npy")],
    )
    assert res.exit_code == 0, res.output
    (outdir,) = (tmp_path / "o").glob("discover_*")
    path = outdir / "metrics_search_domain.json"
    assert path.exists() == emitted
    if emitted:
        full = json.loads((outdir / "metrics.json").read_text(encoding="utf-8"))
        dom = json.loads(path.read_text(encoding="utf-8"))
        assert dom["FN"] == full["FN"] - 1  # the lag-0 miss is outside


def test_search_domain_ignores_a_data_driven_searched_mask():
    # GRACE's searched mask comes from its data-driven candidate skeleton. A
    # true edge the data pruned must stay inside search_domain_mask (so
    # evaluate_graph and the CLI's metrics_search_domain count it as a miss);
    # only priors (knowledge, allowed_lags, settings) may leave out cells.
    from causalts.cli import _metrics_domain
    from causalts.grace.result import GraceResult

    names = ["X0", "X1", "X2"]
    kn = CausalKnowledge().allowed_lags([1])
    searched = np.zeros((3, 3, 3), dtype=bool)
    searched[0, 1, 1] = True  # the skeleton kept only X0 -> X1 at lag 1

    res = GraceResult.__new__(GraceResult)
    res.cg_tig = np.zeros((3, 3, 3), dtype=int)
    res.var_names = names
    res.searched_mask = searched
    res.searches_lag0 = False
    res.knowledge_plan = kn.compile(names, range(3))
    dom = res.search_domain_mask
    assert dom[2, 0, 1]  # pruned by the data: still scored
    assert not dom[2, 1, 2]  # lag 2: allowed_lags excludes it
    assert not dom[:, :, 0].any()  # lag 0: GRACE's settings did not search it
    assert (_metrics_domain(res, kn, names, 2, (3, 3, 3)) == dom).all()

    gt = np.zeros((3, 3, 3), dtype=int)
    gt[0, 1, 1] = gt[2, 0, 1] = 1
    m = evaluate_graph(gt * searched, gt, search_domain_mask=dom)
    assert m["FN"] == 1  # the pruned true edge is a miss, not left out


# --- 4. CDNOTS: C cells outside the structural domain -------------------------


def test_cdnots_domain_excludes_structural_c_cells():
    links = np.zeros((2, 2, 4), dtype=int)
    links[0, 1, 1] = 1
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.standard_normal((200, 2)), columns=["X0", "X1"])
    res = run_cdnots(
        df,
        DSepOracle(links, 3, c_children=(0,)),
        num_lags=3,
        include_C=True,
        allowed_lags=[1, 3],
        return_pvals=True,
    )
    m = res.search_domain_mask
    assert m.shape == (3, 3, 4)
    assert not m[0, 2, 0]  # X -> C: C has no parents
    assert not m[2, 0, 2]  # C(t-2) -> X(t): lagged C edges are not searched
    assert not m[2, 2, 1]  # C -> C
    assert m[2, 0, 0] and m[2, 1, 0]  # C -> X at lag 0
    assert not m[0, 1, 2] and m[0, 1, 3]  # allowed_lags
    assert np.isnan(res.pvalue_matrix[_nan_cells(m)]).all()


# --- 5. CDNOTS+: the refinement fast path keeps the NaN contract ---------------


def test_cdnots_plus_refinement_keeps_nan_outside_the_domain():
    links = np.zeros((2, 2, 2), dtype=int)
    links[0, 1, 0] = links[0, 1, 1] = 1
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.standard_normal((200, 2)), columns=["X0", "X1"])
    kn = CausalKnowledge().forbid_edge("X1", "X0", lags=0)
    res = run_cdnots_plus(
        df,
        DSepOracle(links, 1),
        num_lags=1,
        include_C=False,
        knowledge=kn,
        addback_alpha=1e-4,
        return_pvals=True,
    )
    m = res.search_domain_mask
    assert not m[1, 0, 0]
    assert np.isnan(res.pvalue_matrix[_nan_cells(m)]).all()


def test_mask_pvalues_outside_domain_finalizer():
    class R(CausalResult):
        def __init__(self):
            self.cg_tig = np.zeros((2, 2, 2))
            self.var_names = ["A", "B"]
            self.pvalue_matrix = np.full((2, 2, 2), 0.01)

    r = R()
    r.knowledge_plan = (
        CausalKnowledge().forbid_edge("A", "B", lags=1).compile(["A", "B"], range(2))
    )
    r._mask_pvalues_outside_domain()
    assert np.isnan(r.pvalue_matrix[0, 1, 1]) and np.isnan(r.pvalue_matrix[0, 0, 0])
    assert r.pvalue_matrix[1, 0, 1] == 0.01


# --- 6. Cedar and PCMCI+ p-values are NaN outside the domain -------------------


def test_cedar_pvalues_nan_outside_the_domain():
    from causalts.cedar.discovery import run_cedar

    kn = CausalKnowledge().allowed_lags([1, 3])
    res = run_cedar(_lagged(), _ci(), 3, include_C=False, knowledge=kn)
    m = res.search_domain_mask
    assert not m[0, 1, 2]
    assert np.isnan(res.pvalue_matrix[~m]).all()
    assert np.isfinite(res.pvalue_matrix[0, 1, 3])


def test_pcmciplus_pvalues_nan_outside_the_domain():
    pytest.importorskip("tigramite")
    from causalts.tigramite_result import run_tigramite_algorithm

    kn = CausalKnowledge().allowed_lags([1, 3])
    res = run_tigramite_algorithm("pcmciplus", _lagged(), max_lag=3, knowledge=kn)
    m = res.search_domain_mask
    assert not m[0, 1, 2]
    assert np.isnan(res.p_matrix[~m]).all()
    assert res.info["p_matrix"] is res.p_matrix


# --- 7. evaluate_graph: pairs with no searched lag count nowhere ---------------


def test_evaluate_graph_pair_mask_follows_the_domain():
    truth = np.zeros((3, 3, 2), dtype=int)
    est = np.zeros_like(truth)
    est[0, 1, 1] = 1
    domain = np.zeros(truth.shape, dtype=bool)
    domain[0, 1, 1] = True
    out = evaluate_graph(est, truth, search_domain_mask=domain)
    assert out["FPR"] == 1.0
    assert out["FPR_pair"] == 1.0  # the five excluded pairs are not negatives


# --- 8. Tigramite: one-sided lag-0 link assumptions keep their implied cell ---


def _xy(T=200, seed=19):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(T)
    return pd.DataFrame({"X": x, "Y": 2 * x + 0.1 * rng.standard_normal(T)})


@pytest.mark.parametrize("mark", ["<?-", "o?o"])
def test_tigramite_one_sided_lag0_assumption_keeps_the_implied_cell(mark):
    pytest.importorskip("tigramite")
    from causalts.tigramite_discovery import run_pcmciplus

    df = _xy()
    la = {0: {(1, 0): mark}, 1: {}}
    G, info = run_pcmciplus(df, tau_max=1, link_assumptions=la)
    res = run_pcmciplus(df, tau_max=1, link_assumptions=la, return_result=True)
    assert la == {0: {(1, 0): mark}, 1: {}}  # the caller's dict is untouched
    m = res.search_domain_mask
    # X -?> Y at lag 0 is implied by the reverse entry: eligible and tested
    assert m[0, 1, 0]
    assert res.p_matrix[0, 1, 0] == info["p_matrix"][0, 1, 0]
    assert np.isfinite(res.p_matrix[0, 1, 0])
    if mark == "<?-":
        assert res.cg_tig[0, 1, 0] == 1  # oriented by the assumption
    # "<?-" rules out Y -> X at lag 0; "o?o" leaves it eligible
    assert m[1, 0, 0] == (mark == "o?o")
    assert res.p_matrix[1, 0, 0] == res.p_matrix[0, 1, 0]  # one adjacency test
    assert np.isnan(res.p_matrix[_nan_cells(m)]).all()


def test_tigramite_one_sided_lag0_knowledge_with_allowed_lags_still_masks():
    pytest.importorskip("tigramite")
    from causalts.tigramite_discovery import run_pcmciplus

    # knowledge= and link_assumptions are exclusive; knowledge builds the
    # one-sided "<?-" entry itself
    kn = CausalKnowledge().allowed_lags([1]).forbid_edge("Y", "X", lags=0)
    res = run_pcmciplus(_xy(), tau_max=2, knowledge=kn, return_result=True)
    m = res.search_domain_mask
    assert m[0, 1, 0] and np.isfinite(res.p_matrix[0, 1, 0])
    assert not m[1, 0, 0] and res.p_matrix[1, 0, 0] == res.p_matrix[0, 1, 0]
    assert m[0, 1, 1] and np.isfinite(res.p_matrix[0, 1, 1])
    assert not m[0, 1, 2] and np.isnan(res.p_matrix[0, 1, 2])  # allowed_lags
    assert np.isnan(res.p_matrix[_nan_cells(m)]).all()


# --- 9. check_knowledge: allowed_lags expands over the result window ---------


def _verdict(out, label):
    for bucket in ("satisfied", "violated", "unresolved", "not_evaluated"):
        for c in getattr(out, bucket):
            if c.constraint == label:
                return bucket, c.lags, c.detail
    raise AssertionError(f"{label} not in the check")


def test_check_knowledge_allowed_lags_ignores_a_wider_explicit_lag():
    res = run_cdnots(_lagged(lag=1), _ci(), num_lags=2, include_C=False)
    assert res.cg_tig.shape[2] == 3
    plain = CausalKnowledge().allowed_lags([1, 2])
    wide = CausalKnowledge().allowed_lags([1, 2]).forbid_edge("X0", "X1", lags=5)
    label = "allowed_lags([1, 2])"
    # forbid_edge(lags=5) widens the audit's compile domain to 0..5; the
    # allowed_lags sugar must still expand over the result's own 0..2
    assert _verdict(res.check_knowledge(wide), label) == _verdict(
        res.check_knowledge(plain), label
    )
    assert _verdict(res.check_knowledge(plain), label)[0] == "satisfied"


def test_allowed_lags_compiles_over_the_default_window():
    # an audit compiles over the window plus explicit lags (0..5 here); the
    # sugar's excluded lags come from the window (0..2), not that domain
    kn = CausalKnowledge().allowed_lags([1]).forbid_edge("X0", "X1", lags=5)
    plan = kn.compile(["X0", "X1"], range(6), default_lags=range(3))
    sugar = {c for c in plan.forbidden if c != (0, 1, 5)}
    assert sugar == {(0, 1, 2), (1, 0, 2)}
    with pytest.raises(ValueError, match="exceed max_lag=5"):
        CausalKnowledge().allowed_lags([1, 7]).compile(
            ["X0", "X1"], range(6), default_lags=range(3)
        )


# --- 10. lag_list's old positional slot ----------------------------------------


def _guarded():
    from causalts.cdnots.phase3_utils import cdnots_discovery
    from causalts.imputation import iterative_causal_impute

    return [run_cdnots, run_cdnots_plus, cdnots_discovery, iterative_causal_impute]


@pytest.mark.parametrize("i", range(4))
def test_a_list_in_the_old_lag_list_slot_raises(i):
    fn = _guarded()[i]
    with pytest.raises(TypeError, match=r"positional argument 4 was lag_list"):
        fn(_lagged(T=60), _ci(), 3, [1, 3])


@pytest.mark.parametrize("i", range(4))
def test_none_in_the_old_slot_and_keyword_allowed_lags_work(i):
    fn = _guarded()[i]
    df = _lagged(T=300)
    # old lag_list=None, then include_C positionally
    out = fn(df, _ci(), 3, None, False)
    assert out is not None
    # an explicit lag_list=None (forwarded defaults) requested nothing
    assert fn(df, _ci(), 3, lag_list=None, include_C=False) is not None
    out = fn(df, _ci(), 3, allowed_lags=[1, 3], include_C=False)
    if hasattr(out, "allowed_lags"):
        assert out.allowed_lags == [1, 3]


# --- 11. lag-0 p-values are adjacency-level for one-way forbids ---------------


def _contemp(T=600, seed=2):
    """X0(t) -> X1(t) strongly, X1(t-1) -> X2(t); X0, X1, X2 autocorrelated."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((T, 3))
    for t in range(1, T):
        x[t, 0] += 0.4 * x[t - 1, 0]
        x[t, 1] += 0.3 * x[t - 1, 1] + 0.8 * x[t, 0]
        x[t, 2] += 0.6 * x[t - 1, 1]
    return pd.DataFrame(x, columns=["X0", "X1", "X2"])


def _check_lag0_contract(pm, m):
    # X0 exogenous: X1 -> X0 at lag 0 is outside the domain, X0 -> X1 is in
    assert not m[1, 0, 0] and m[0, 1, 0]
    assert np.isfinite(pm[0, 1, 0]) and pm[1, 0, 0] == pm[0, 1, 0]
    # a lag-0 pair forbidden both ways stays NaN
    assert not m[1, 2, 0] and not m[2, 1, 0]
    assert np.isnan(pm[1, 2, 0]) and np.isnan(pm[2, 1, 0])
    # allowed_lags exclusion at a positive lag stays NaN
    assert not m[0, 1, 2] and np.isnan(pm[0, 1, 2])
    assert np.isnan(np.diagonal(pm[:, :, 0])).all()  # lag-0 self-loops


def _lag0_knowledge():
    return (
        CausalKnowledge()
        .exogenous("X0")
        .forbid_edge("X1", "X2", lags=0)
        .forbid_edge("X2", "X1", lags=0)
        .allowed_lags([1, 3])
    )


def test_cdnots_one_way_lag0_forbid_keeps_the_pair_pvalue():
    res = run_cdnots(
        _contemp(),
        _ci(),
        num_lags=3,
        include_C=False,
        knowledge=_lag0_knowledge(),
        return_pvals=True,
    )
    _check_lag0_contract(res.pvalue_matrix, res.search_domain_mask)


def _raw_lag0_knowledge(include_C=False):
    """_lag0_knowledge's cells that the contract checks, as raw causal-learn
    knowledge (no ConstraintPlan)."""
    from causalts.cdnots.phase3_utils import make_background_knowledge

    return make_background_knowledge(
        ["X0", "X1", "X2"],
        num_lags=3,
        include_C=include_C,
        forbidden=[
            ("X1", "X0", 0, 0),
            ("X1", "X2", 0, 0),
            ("X2", "X1", 0, 0),
            ("X0", "X1", 2, 0),
        ],
    )


def test_raw_background_knowledge_narrows_the_domain():
    res = run_cdnots(
        _contemp(),
        _ci(),
        num_lags=3,
        include_C=False,
        background_knowledge=_raw_lag0_knowledge(),
        return_pvals=True,
    )
    assert res.knowledge_plan is None  # raw knowledge only
    _check_lag0_contract(res.pvalue_matrix, res.search_domain_mask)
    with pytest.warns(UserWarning, match=r"X0\(t-2\) -> X1\(t\) was excluded"):
        res._check_treatment_lag("X0", "X1", 2)


@pytest.mark.parametrize("include_C", [False, True])
def test_cdnots_plus_raw_background_knowledge_narrows_the_domain(include_C):
    res = run_cdnots_plus(
        _contemp(),
        _ci(),
        num_lags=3,
        include_C=include_C,
        background_knowledge=_raw_lag0_knowledge(include_C),
    )
    m = res.search_domain_mask
    assert not m[0, 1, 2] and np.isnan(res.pvalue_matrix[0, 1, 2])
    assert not m[1, 0, 0] and m[0, 1, 0]  # one-way at lag 0
    assert not m[1, 2, 0] and not m[2, 1, 0]
    assert m[0, 1, 1] and m[0, 1, 3]  # the other lags are untouched
    if include_C:
        assert m[3, 0, 0] and not m[3, 0, 1]  # C -> X at lag 0 only


def test_pcmciplus_one_way_lag0_forbid_keeps_the_pair_pvalue():
    pytest.importorskip("tigramite")
    from causalts.tigramite_result import run_tigramite_algorithm

    res = run_tigramite_algorithm(
        "pcmciplus", _contemp(), max_lag=3, knowledge=_lag0_knowledge()
    )
    _check_lag0_contract(res.p_matrix, res.search_domain_mask)
    assert res.info["p_matrix"] is res.p_matrix


def test_cedar_one_way_lag0_forbid_stays_directional():
    from causalts.cedar.discovery import run_cedar

    kn = CausalKnowledge().exogenous("X0")
    res = run_cedar(
        _contemp(), _ci(), 3, include_C=False, include_lag0=True, knowledge=kn
    )
    m = res.search_domain_mask
    assert not m[1, 0, 0] and m[0, 1, 0]
    # Cedar never tested X1 -> X0 at lag 0
    assert np.isnan(res.pvalue_matrix[1, 0, 0])


# --- 12. objects pickled from an older gapped lag_list run --------------------


@pytest.fixture(scope="module")
def _prefix_and_result():
    df = _lagged(T=300)
    prefix = run_cdnots_plus(df, _ci(), num_lags=3, include_C=False, return_prefix=True)
    res = run_cdnots(df, _ci(), num_lags=3, include_C=False)
    return prefix, res


def _stale(obj, lag_list, lags=None):
    import copy
    import pickle

    obj = copy.copy(obj)
    if lag_list is not None:
        obj.__dict__["lag_list"] = lag_list
    if lags is not None:
        obj.__dict__["lags"] = lags
    return pickle.dumps(obj)


@pytest.mark.parametrize(
    "lag_list, lags", [([1, 5, 10], [0, 1, 5, 10]), ([1, 5, 10], None), (None, [0, 2])]
)
def test_finish_refuses_a_slot_indexed_prefix(_prefix_and_result, lag_list, lags):
    import pickle

    from causalts.cdnots.phase3_utils import finish_cdnots_plus

    state = pickle.loads(_stale(_prefix_and_result[0], lag_list, lags))
    with pytest.raises(ValueError, match="window slots, not lags"):
        finish_cdnots_plus(state)


@pytest.mark.parametrize("lag_list", [[1, 2, 3], None])
def test_finish_accepts_a_contiguous_or_absent_lag_list(_prefix_and_result, lag_list):
    import pickle

    from causalts.cdnots.phase3_utils import finish_cdnots_plus

    lags = None if lag_list is None else [0, 1, 2, 3]
    state = pickle.loads(_stale(_prefix_and_result[0], lag_list, lags))
    assert finish_cdnots_plus(state).cg_tig.shape[2] == 4


def test_unpickling_a_slot_indexed_result_raises(_prefix_and_result):
    import pickle

    blob = _stale(_prefix_and_result[1], [1, 5, 10])
    with pytest.raises(ValueError, match="window slots, not lags"):
        pickle.loads(blob)


@pytest.mark.parametrize("lag_list", [[1, 2, 3], None])
def test_unpickling_a_contiguous_or_absent_lag_list_result_works(
    _prefix_and_result, lag_list
):
    import copy
    import pickle

    res = _prefix_and_result[1]
    back = pickle.loads(_stale(res, lag_list))
    np.testing.assert_array_equal(back.cg_tig, res.cg_tig)
    assert "lag_list" not in vars(back)  # the stale field is dropped
    copy.deepcopy(back)  # __setstate__ also serves copies


def test_unpickling_a_genuine_old_result_rebuilds_its_domain():
    """A state written by the old class: no searched_mask, no knowledge_plan,
    C rows, a contiguous lag_list and finite p-values everywhere."""
    import pickle

    from causalts.cdnots.result import CdnotsResult

    d, n, L = 2, 3, 2  # X0, X1 and one C row; lags 0..2
    state = {
        "graph": None,
        "cg_tig": np.zeros((n, n, L + 1), dtype=int),
        "pvalue_matrix": np.full((n, n, L + 1), 0.5),
        "pvals": [],
        "var_names": ["X0", "X1"],
        "num_lags": L,
        "lag_list": [1, 2],
        "include_C": True,
        "alpha": 0.05,
        "priority": 2,
        "stable": True,
        "lag_verify_stats": None,
        "_df": None,
        "num_c_cols": 1,
        "c_node_names": ["C"],
        "undirected_policy": "bidirected",
        "lag0_orientations": None,
        "_scm_cache": {},
    }
    old = CdnotsResult.__new__(CdnotsResult)
    old.__dict__.update(state)
    back = pickle.loads(pickle.dumps(old))
    assert "lag_list" not in vars(back)
    m = back.search_domain_mask
    assert m[:d, :d, 1:].all() and m[0, 1, 0] and not m[0, 0, 0]
    assert m[2, :d, 0].all()  # C -> observed at lag 0
    assert not m[2, :, 1:].any()  # no lagged C edge
    assert not m[:, 2, :].any()  # nothing into C
    pm, drop = back.pvalue_matrix, _nan_cells(m)
    assert np.isnan(pm[drop]).all() and (pm[~drop] == 0.5).all()
    assert np.isnan(pm[2, :, 1:]).all()  # lagged C cells lose their p-value


# --- 13. allowed_lags with background_knowledge -------------------------------


def _bk():
    from causalts.cdnots.phase3_utils import make_background_knowledge

    return make_background_knowledge(
        ["X0", "X1", "X2"], 3, include_C=False, forbidden=[("X2", "X1", 1, 0)]
    )


def _entry_points():
    from causalts.cdnots.phase3_utils import cdnots_discovery
    from causalts.imputation import iterative_causal_impute

    def impute(df, ci, **kw):
        d = df.copy()
        d.iloc[5, 0] = np.nan  # a gap, so the CDNOTS step runs
        bk = kw.pop("background_knowledge", None)
        extra = {} if bk is None else {"background_knowledge": bk}
        if "knowledge" in kw:
            extra["knowledge"] = kw.pop("knowledge")
        return iterative_causal_impute(d, ci, n_iter=1, cdnots_kwargs=extra, **kw)

    return {
        "run_cdnots": run_cdnots,
        "run_cdnots_plus": run_cdnots_plus,
        "cdnots_discovery": cdnots_discovery,
        "iterative_causal_impute": impute,
    }


@pytest.mark.parametrize(
    "name",
    ["run_cdnots", "run_cdnots_plus", "cdnots_discovery", "iterative_causal_impute"],
)
def test_allowed_lags_with_background_knowledge_names_both(name):
    fn = _entry_points()[name]
    with pytest.raises(ValueError, match=r"allowed_lags.*background_knowledge"):
        fn(
            _lagged(T=300),
            _ci(),
            num_lags=3,
            allowed_lags=[1, 3],
            include_C=False,
            background_knowledge=_bk(),
        )


@pytest.mark.parametrize(
    "name",
    ["run_cdnots", "run_cdnots_plus", "cdnots_discovery", "iterative_causal_impute"],
)
def test_allowed_lags_with_knowledge_or_bk_alone_work(name):
    fn = _entry_points()[name]
    df = _lagged(T=300)
    kn = CausalKnowledge().forbid_edge("X2", "X1", lags=1)
    fn(df, _ci(), num_lags=3, allowed_lags=[1, 3], include_C=False, knowledge=kn)
    fn(df, _ci(), num_lags=3, include_C=False, background_knowledge=_bk())


# --- 14. knowledge-removed pairs are no separation for the collider step ------


def _knowledge_collider_case(T=400):
    # V(t-1), V(t-2) -> V(t) -> Z(t). allowed_lags=[1] removes V(t-2) - Z(t)
    # untested; its empty sepset must not make V(t-2) -> V(t) <- Z(t).
    links = np.zeros((2, 2, 3), dtype=int)
    links[0, 0, 1] = links[0, 0, 2] = links[0, 1, 0] = 1
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.standard_normal((T, 2)), columns=["V", "Z"])
    return links, df


@pytest.mark.parametrize("stable", [True, False])
def test_knowledge_removed_pair_makes_no_sepset_collider(stable):
    from causalts.cdnots.phase3_utils import cdnots_discovery

    links, df = _knowledge_collider_case()
    res = cdnots_discovery(
        df,
        DSepOracle(links, 2),
        num_lags=2,
        allowed_lags=[1],
        include_C=False,
        stable=stable,
        contemp_collider_rule=None,
        show_progress=False,
    )[0]
    marks = np.asarray(res.to_marks())
    assert marks[1, 0, 0] != "-->"  # never Z(t) -> V(t)
    # Meek R1 off V(t-1) -> V(t) - Z(t), V(t-1) and Z(t) separated by V(t).
    assert marks[0, 1, 0] == "-->"
