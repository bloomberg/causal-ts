# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""``result.explain_edge``: why an edge is in or out and how it was oriented."""

import json
import warnings

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from causalts.cdnots.ancestral import CausalKnowledge
from causalts.cdnots.phase3_utils import run_cdnots, run_cdnots_plus
from causalts.ci_tests import ParCorr
from causalts.cli import main
from causalts.explain import EdgeExplanation, EdgeExplanations, parse_edge_spec
from causalts.result import CausalResult


def _ci():
    return ParCorr(np.zeros((2, 2)), device="cpu")


def _structured(T=600, seed=0):
    """A(t-1) -> X; X -> Z <- Y (collider); Z -> W (Meek R1); all else noise."""
    rng = np.random.default_rng(seed)
    A = rng.normal(size=T)
    X = rng.normal(size=T)
    X[1:] += 0.8 * A[:-1]
    Y = rng.normal(size=T)
    Z = X + Y + 0.5 * rng.normal(size=T)
    W = Z + 0.5 * rng.normal(size=T)
    return pd.DataFrame(dict(A=A, X=X, Y=Y, Z=Z, W=W))


def _run(fn, df, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(df, _ci(), num_lags=1, include_C=False, return_pvals=True, **kw)


@pytest.fixture(scope="module")
def df():
    return _structured()


@pytest.fixture(scope="module")
def res(df):
    return _run(run_cdnots, df)


@pytest.fixture(scope="module")
def res_plus(df):
    return _run(run_cdnots_plus, df)


def test_edge_removed_by_known_separating_set(res):
    ex = res.explain_edge("X", "W", 0)
    assert not ex.present and ex.mark == ""
    test = ex.removal["test"]
    assert test["cond_set"] == ["Z"]
    assert test["p"] > test["alpha"] == res.alpha
    assert test["ci_test"] == "ParCorr"
    assert "independent given {Z}" in str(ex)


def test_collider_orientation(res):
    ex = res.explain_edge("X", "Z", 0)
    assert ex.present and ex.mark == "-->"
    assert ex.orientation["oriented"]
    assert ex.orientation["step"] == "collider"
    assert ex.orientation["third"] == "Y"
    # CDNOTS's default majority rule: the vote, not the skeleton union.
    n_y, n_sep = ex.orientation["votes"]
    assert n_y < n_sep / 2
    assert "majority rule found Z in only" in ex.orientation["reason"]
    assert "is in none" not in ex.orientation["reason"]
    assert "collider X -> Z <- Y" in str(ex)


def test_meek_orientation(res):
    ex = res.explain_edge("Z", "W", 0)
    assert ex.mark == "-->"
    assert ex.orientation["step"] == "Meek R1"
    assert ex.orientation["witness"][1:] == ["Z", "W"]
    # Read from the other end, the same edge and the same rule.
    back = res.explain_edge("W", "Z", 0)
    assert back.mark == "<--" and back.orientation["step"] == "Meek R1"


def test_lagged_edge_oriented_by_time(res):
    ex = res.explain_edge("A", "X", 1)
    assert ex.present and ex.mark == "-->"
    assert ex.orientation["step"] == "time order"
    assert ex.evidence["n_tests"] > 0
    assert ex.evidence["max_p"] <= ex.evidence["alpha"]


def test_unoriented_lag0_edge():
    rng = np.random.default_rng(2)
    X = rng.normal(size=400)
    df = pd.DataFrame(dict(X=X, Y=X + rng.normal(size=400)))
    for fn in (run_cdnots, run_cdnots_plus):
        ex = _run(fn, df).explain_edge("X", "Y", 0)
        assert ex.present and ex.mark == "o-o"
        assert not ex.orientation["oriented"]
        assert ex.orientation["step"] == "no rule applies"
        assert "Markov equivalence" in ex.orientation["reason"]
        assert any("C-node step did not run" in d for d in ex.orientation["details"])
    # CDNOTS+ drops the pair from cg_tig, and says so.
    assert any("undirected_policy='drop'" in n for n in ex.notes)


def test_cdnots_plus_labels_the_mci_phase(res_plus):
    ex = res_plus.explain_edge("X", "Y", 0)
    assert not ex.present
    assert ex.removal["test"]["phase"] in ("MCI", "PC1 skeleton")
    assert ex.removal["test"]["p"] > ex.removal["test"]["alpha"]
    assert res_plus.explain_edge("X", "Z", 0).orientation["step"] == "collider"


def test_names_indices_and_all_lags(res):
    by_name = res.explain_edge("A", "X", 1)
    by_index = res.explain_edge(0, 1, 1)
    assert str(by_name) == str(by_index)
    both = res.explain_edge(np.int64(0), "X")
    assert isinstance(both, EdgeExplanations) and [e.lag for e in both] == [0, 1]
    assert all(isinstance(e, EdgeExplanation) for e in both)
    assert str(both).count("[CDNOTS]") == 2
    # A self pair skips lag 0.
    assert [e.lag for e in res.explain_edge("X", "X")] == [1]


def test_bad_arguments(res):
    with pytest.raises(ValueError, match="unknown source 'Q'"):
        res.explain_edge("Q", "X", 1)
    with pytest.raises(IndexError):
        res.explain_edge(9, "X", 1)
    with pytest.raises(ValueError, match="self-loop"):
        res.explain_edge("X", "X", 0)
    out = res.explain_edge("A", "X", 4)
    assert not out.present and "outside the searched window" in out.removal["reason"]


@pytest.mark.parametrize("lag", [1.5, 1.0, True, np.bool_(True), "1"])
def test_non_integer_lag_raises(res, lag):
    with pytest.raises(TypeError, match="lag must be an int"):
        res.explain_edge("A", "X", lag)


def test_negative_lag_raises(res):
    with pytest.raises(ValueError, match="lag must be >= 0, got -1"):
        res.explain_edge("A", "X", -1)


@pytest.mark.parametrize("lag", [np.int32(1), np.int64(1), np.uint8(1)])
def test_numpy_integer_lag(res, lag):
    ex = res.explain_edge("A", "X", lag)
    assert type(ex.lag) is int and ex.lag == 1
    assert str(ex) == str(res.explain_edge("A", "X", 1))


def test_without_pvalues_falls_back_to_sepset(df):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = run_cdnots(df, _ci(), num_lags=1, include_C=False)
    ex = r.explain_edge("X", "W", 0)
    assert ex.removal["test"]["cond_set"] == ["Z"]
    assert ex.removal["test"]["p"] is None
    assert any("return_pvals=True" in n for n in ex.notes)


def test_forbidden_by_knowledge(df):
    kn = CausalKnowledge().forbid_edge("A", "X", lags=[1])
    ex = _run(run_cdnots, df, knowledge=kn).explain_edge("A", "X", 1)
    assert not ex.present
    assert "forbidden by knowledge" in ex.removal["reason"]


def test_c_node_and_context_edges(df):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = run_cdnots(df, _ci(), num_lags=1, include_C=True, return_pvals=True)
    c = r.explain_edge("C_lin", "X", 1)
    assert not c.present and "C nodes are only causes" in c.removal["reason"]
    # The collider is still found; an unoriented edge would cite the C step.
    assert r.explain_edge("X", "Z", 0).orientation["step"] == "collider"


def _c_driven(T=300, seed=0):
    """X and Y both drift with time (C -> X, C -> Y) and X - Y at lag 0."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, T)
    X = 2.0 * t + rng.normal(size=T) * (0.5 + t)
    Y = (0.5 + 1.5 * t) * X + 1.5 * t + rng.normal(size=T) * 0.5
    W = np.zeros(T)
    W[1:] = 0.8 * X[:-1]
    return pd.DataFrame(dict(X=X, Y=Y, W=W + rng.normal(size=T)))


@pytest.fixture(scope="module")
def res_c():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return run_cdnots(_c_driven(), _ci(), num_lags=1, include_C=True)


def test_c_node_rule_orientation(res_c):
    orient = res_c.graph.c_node_orient
    assert len(orient) == 1
    (cause, sink), rec = next(iter(orient.items()))
    names = list(res_c.var_names)
    for s, t in ((names[cause], names[sink]), (names[sink], names[cause])):
        o = res_c.explain_edge(s, t, 0).orientation
        assert o["oriented"] and o["step"] == "C-node rule"
        assert o["score"] == rec["score"] and o["runner_up"] == rec["runner_up"]
        assert o["score"] < o["runner_up"]
        assert f"{names[sink]} had the lowest score" in o["reason"]
        assert f"vs runner-up {o['runner_up']:.3g}" in o["reason"]


def test_c_node_abstained_under_orient_margin():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = run_cdnots_plus(
            _c_driven(), _ci(), num_lags=1, include_C=True, orient_margin=0.5
        )
    assert r.graph.c_node_info["stopped"] == "margin"
    ex = r.explain_edge("X", "Y", 0)
    assert ex.present and ex.mark == "o-o"
    o = ex.orientation
    assert not o["oriented"] and o["step"] == "C-node abstained"
    assert any("orient_margin=0.5" in d for d in o["details"])


def test_c_node_last_candidate_is_not_called_equivalence(res_c):
    import copy

    # The sink loop stops with one candidate left; an edge from it to a
    # non-candidate that no other rule oriented (constructed: Meek R1 orients
    # such an edge unless something blocks it).
    r = copy.deepcopy(res_c)
    g = r.graph.G.graph
    g[0, 2] = g[2, 0] = -1  # X - W at lag 0
    r.graph.c_node_info = {
        "ran": True,
        "candidates": [0, 1],
        "stopped": None,
        "left": [0],
    }
    o = r.explain_edge("X", "W", 0).orientation
    assert not o["oriented"] and o["step"] == "C-node last candidate"
    assert "Markov equivalence" not in o["reason"]
    assert any("X was the last candidate left" in d for d in o["details"])


def test_unsupported_result_raises():
    class Other(CausalResult):
        def __init__(self):
            self.cg_tig = np.zeros((2, 2, 2))
            self.var_names = ["a", "b"]

    with pytest.raises(NotImplementedError, match="CdnotsResult.*CedarResult"):
        Other().explain_edge("a", "b", 1)


def test_cedar_records():
    from causalts.cedar import run_cedar

    rng = np.random.default_rng(1)
    T = 500
    X, Y, Z = np.zeros(T), np.zeros(T), rng.normal(size=T)
    for t in range(1, T):
        X[t] = 0.5 * X[t - 1] + rng.normal()
        Y[t] = 0.6 * X[t - 1] + 0.3 * Y[t - 1] + rng.normal()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = run_cedar(pd.DataFrame(dict(X=X, Y=Y, Z=Z)), _ci(), max_lag=2)
    ex = c.explain_edge("X", "Y", 1)
    assert ex.present and ex.orientation["step"] == "time order"
    assert ex.evidence["cond1_p"] <= c.alpha_cond1
    assert c.explain_edge("Z", "Y", 1).removal["stage"] == "lag selection"
    assert "include_lag0=False" in c.explain_edge("X", "Y", 0).removal["reason"]
    assert "outside max_lag" in c.explain_edge("X", "Y", 5).removal["reason"]


@pytest.mark.parametrize(
    "spec, expected",
    [
        ("X->Y@1", ("X", "Y", 1)),
        (" a b -> c @ 0", ("a b", "c", 0)),
        ("X->Y", ("X", "Y", None)),
        ("X->price@close", ("X", "price@close", None)),
        ("X->price@close@1", ("X", "price@close", 1)),
        ("X->px@1@0", ("X", "px@1", 0)),
    ],
)
def test_parse_edge_spec(spec, expected):
    assert parse_edge_spec(spec) == expected


@pytest.mark.parametrize("spec", ["XY", "X->", "@1", "X->@1", "X->Y@-1"])
def test_parse_edge_spec_rejects(spec):
    with pytest.raises(ValueError):
        parse_edge_spec(spec)


def test_cli_explain(tmp_path, df):
    csv = tmp_path / "d.csv"
    df.to_csv(csv, index=False)
    out = tmp_path / "out"
    r = CliRunner().invoke(
        main,
        ["-q", "-o", str(out), "discover", str(csv), "--max-lag", "1", "--no-plot"]
        + ["--explain", "X->W@0", "--explain", "A->X@1", "--json"],
    )
    assert r.exit_code == 0, r.output
    summary = json.loads(r.stdout)
    texts = [e["text"] for e in summary["explanations"]]
    assert "independent given {Z}" in texts[0]
    assert "time order" in texts[1]
    run_dir = next(out.glob("discover_*"))
    assert (run_dir / "explanations.txt").read_text(encoding="utf-8").count(
        "[CDNOTS]"
    ) == 2
    assert "pvalues.npy" not in summary["output_files"].values()


def test_cli_explain_unexpected_error_is_skipped(tmp_path, df, monkeypatch):
    from causalts.cdnots.result import CdnotsResult

    def boom(self, *a, **k):
        raise KeyError("bad record")

    monkeypatch.setattr(CdnotsResult, "explain_edge", boom)
    csv = tmp_path / "d.csv"
    df.to_csv(csv, index=False)
    out = tmp_path / "out"
    r = CliRunner().invoke(
        main,
        ["-q", "-o", str(out), "discover", str(csv), "--max-lag", "1", "--no-plot"]
        + ["--explain", "X->W@0", "--json"],
    )
    assert r.exit_code == 0, r.output
    summary = json.loads(r.stdout)
    assert "bad record" in summary["explanations"][0]["error"]


def test_cli_explain_rejects_other_algorithms(tmp_path, df):
    csv = tmp_path / "d.csv"
    df.to_csv(csv, index=False)
    r = CliRunner().invoke(
        main,
        ["-q", "-o", str(tmp_path), "discover", str(csv), "-a", "pcmci"]
        + ["--explain", "X->Y@1"],
    )
    assert r.exit_code != 0
    assert "--explain is supported for" in r.output


def test_edge_removed_after_discovery(res):
    import copy

    r = copy.deepcopy(res)
    r.cg_tig = np.array(r.cg_tig, copy=True)
    r.cg_tig[0, 1, 1] = 0
    removed = np.zeros(r.cg_tig.shape, dtype=bool)
    removed[0, 1, 1] = True
    r.cpdag_removed = removed
    ex = r.explain_edge("A", "X", 1)
    assert not ex.present
    assert ex.removal["stage"] == "post-discovery"
    assert any("filter" in n for n in ex.notes)


def test_classic_collider_rule_cites_the_separating_set(df):
    from causalts.cdnots.phase3_utils import cdnots_discovery

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = cdnots_discovery(
            df, _ci(), num_lags=1, include_C=False, contemp_collider_rule=None
        )[0]
    ori = r.explain_edge("X", "Z", 0).orientation
    assert ori["step"] == "collider" and "votes" not in ori
    assert "Z" not in ori["sepset"]
    assert "is in none of their separating sets" in ori["reason"]


def test_allowed_lags_run_decodes_deep_mci_slots_as_real_lags(df):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = run_cdnots_plus(
            df, _ci(), allowed_lags=[1, 3], include_C=False, return_pvals=True
        )
    from causalts.explain import _Cdnots

    ex = _Cdnots(r)
    assert ex.lags == [0, 1, 2, 3]
    assert ex.deep_lags == list(range(7))
    n = ex.n_per
    assert ex.node(3 * n + 1) == "X(t-3)" and ex.node(2 * n + 1) == "X(t-2)"
    # Every conditioning node named in any explanation has a real lag label.
    for src in df.columns:
        for e in r.explain_edge(src, "X"):
            test = (e.removal or {}).get("test") or {}
            for node in test.get("cond_set") or []:
                assert "slot" not in node


def test_edge_added_after_discovery_stays_present(res):
    import copy

    r = copy.deepcopy(res)
    assert not res.explain_edge("X", "W", 0).present
    r.cg_tig = np.array(r.cg_tig, copy=True)
    r.cg_tig[1, 4, 0] = 1
    r.cpdag_superseded = True
    ex = r.explain_edge("X", "W", 0)
    assert ex.present and ex.mark == "-->"
    assert "added after discovery" in ex.evidence["reason"]
    assert ex.orientation["step"] == "post-discovery"
    assert any("discovery itself removed it" in n for n in ex.notes)


def _cedar_chain():
    rng = np.random.default_rng(0)
    T = 600
    x = rng.standard_normal((T, 4))
    for t in range(3, T):
        x[t, 1] += 0.6 * x[t - 3, 0]
        x[t, 2] += 0.6 * x[t - 1, 1]
    return pd.DataFrame(x, columns=["X0", "X1", "X2", "X3"])


def test_cedar_knowledge_pinned_edge_is_prior_driven():
    from causalts.cedar import run_cedar

    k = CausalKnowledge().require_edge("X3", "X1", lags=range(1, 4))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = run_cedar(_cedar_chain(), _ci(), 4, knowledge=k)
    (lag,) = c.knowledge_unsupported[0]["kept_lags"]
    ev = c.explain_edge("X3", "X1", lag).evidence
    assert ev["prior"] is True
    assert (
        "kept by knowledge" in ev["reason"] and "accepted by Cond1" not in ev["reason"]
    )


def test_cedar_unselected_lag_is_not_blamed_on_a_test():
    from causalts.cedar import run_cedar

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = run_cedar(_cedar_chain(), _ci(), 4, multi_lag=False)
    assert c.explain_edge("X1", "X2", 1).present
    ex = c.explain_edge("X1", "X2", 3)
    assert not ex.present
    assert ex.removal["stage"] == "lag selection"
    assert "never tested at this lag" in ex.removal["reason"]
    # A tested-and-rejected cell names its test.
    for (ci, ei, lg), rec in c.lag_tests.items():
        if rec is not None and not c.cg_tig[ci, ei, lg]:
            out = c.explain_edge(ci, ei, lg).removal
            assert out["stage"] in ("Cond1", "Cond2", "MCI pruning", "unknown")
            assert out.get("test") or out["stage"] == "unknown"


def test_cedar_multi_lag_does_not_cite_a_selected_lag():
    from causalts.cedar import run_cedar

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = run_cedar(_cedar_chain(), _ci(), 4)  # multi_lag=True by default
    assert c.multi_lag is True
    assert "selected_lag" not in c.explain_edge("X1", "X2", 1).evidence
    names = list(c.var_names)
    for ci, ei in [(1, 2), (0, 1)]:
        for lg in range(1, 5):
            ex = c.explain_edge(ci, ei, lg)
            if ex.present:
                continue
            assert "selected lag" not in ex.removal["reason"]
            assert "selected_lag" not in ex.removal
            if (ci, ei, lg) not in c.lag_tests and ex.removal["stage"] == (
                "lag selection"
            ):
                assert names[ci] in str(ex)


def test_cli_explain_unknown_name_fails_before_discovery(tmp_path, df):
    csv = tmp_path / "d.csv"
    df.to_csv(csv, index=False)
    out = tmp_path / "out"
    r = CliRunner().invoke(
        main,
        ["-q", "-o", str(out), "discover", str(csv), "--max-lag", "1", "--no-plot"]
        + ["--explain", "X->Q@1"],
    )
    assert r.exit_code != 0 and "unknown variable 'Q'" in r.output
    assert not list(out.glob("discover_*"))


def test_cli_explain_negative_lag_fails_before_discovery(tmp_path, df):
    csv = tmp_path / "d.csv"
    df.to_csv(csv, index=False)
    out = tmp_path / "out"
    r = CliRunner().invoke(
        main,
        ["-q", "-o", str(out), "discover", str(csv), "--max-lag", "1", "--no-plot"]
        + ["--explain", "A->X@-1"],
    )
    assert r.exit_code == 2 and "lag must be >= 0" in r.output
    assert not out.exists()  # rejected before the output directory is made


def test_cedar_rejects_a_non_integer_or_negative_lag():
    from causalts.cedar import run_cedar

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = run_cedar(_cedar_chain(), _ci(), 4)
    with pytest.raises(TypeError, match="lag must be an int"):
        c.explain_edge("X0", "X1", 2.5)
    with pytest.raises(ValueError, match="lag must be >= 0"):
        c.explain_edge("X0", "X1", -3)


def test_cli_explain_c_label(tmp_path, df):
    csv = tmp_path / "d.csv"
    df.to_csv(csv, index=False)
    out = tmp_path / "out"
    r = CliRunner().invoke(
        main,
        ["-q", "-o", str(out), "discover", str(csv), "--max-lag", "1", "--no-plot"]
        + ["--explain", "C_lin->X@1", "--json"],
    )
    assert r.exit_code == 0, r.output
    text = json.loads(r.stdout)["explanations"][0]["text"]
    assert "C nodes are only causes" in text


def test_cedar_legacy_forbidden_list_is_reported_as_forbidden():
    from causalts.cedar import run_cedar

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = run_cedar(
            _cedar_chain(),
            _ci(),
            4,
            forbidden=[("X1", "X2", None), ("X0", "X1", 3)],
        )
    assert c.knowledge_plan is None
    for src, tgt, lag in [("X1", "X2", 1), ("X1", "X2", 2), ("X0", "X1", 3)]:
        ex = c.explain_edge(src, tgt, lag)
        assert not ex.present
        assert ex.removal["stage"] == "knowledge"
        assert "forbidden" in ex.removal["reason"]


def test_cdnots_plus_without_pvalues_hints_return_pvals(df):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = run_cdnots_plus(df, _ci(), num_lags=1, include_C=False)
    ex = r.explain_edge("X", "W", 0)
    assert not ex.present
    assert any("return_pvals=True" in n for n in ex.notes)


def test_cedar_children_filter_is_reported(monkeypatch):
    import causalts.cedar.discovery as cd
    from causalts.cedar import run_cedar

    def flag_x1_as_child_of_x2(lag_importance, *args, **kwargs):
        mask = np.zeros(lag_importance.shape[:2], dtype=bool)
        mask[1, 2] = True  # X1 dropped as a candidate cause of X2
        return mask

    monkeypatch.setattr(cd, "_compute_children_mask", flag_x1_as_child_of_x2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = run_cedar(_cedar_chain(), _ci(), 4, filter_children=True)
    assert c.excluded_pairs == {(1, 2): "children"}
    for lag in (1, 2):
        ex = c.explain_edge("X1", "X2", lag)
        assert not ex.present
        assert ex.removal["stage"] == "children filter"


def test_cond2_rejection_is_printed_as_dependence():
    from causalts.explain import _fmt_test

    text = _fmt_test({"p": 0.001, "alpha": 0.01, "phase": "Cond2"})
    assert "dependent" in text and "< alpha=0.01" in text
    assert "independent" not in text
    mci = _fmt_test({"p": 0.3, "alpha": 0.05, "phase": "MCI", "op": ">="})
    assert mci.startswith("independent") and ">= alpha" in mci and "?" not in mci


def test_context_conditioned_test_is_unwrapped(df):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = run_cdnots_plus(
            df, _ci(), num_lags=1, c_condition="always", return_pvals=True
        )
    assert r.c_condition_active
    ex = r.explain_edge("X", "W", 0)
    assert ex.removal["test"]["ci_test"] == "ParCorr"


def test_background_knowledge_requirement_is_prior_only(df):
    from causalts.cdnots.phase3_utils import make_background_knowledge

    bk = make_background_knowledge(
        var_names=list(df.columns),
        num_lags=1,
        include_C=False,
        required=[("A", "Z", 1, 0)],
    )
    r = _run(run_cdnots, df, background_knowledge=bk)
    ex = r.explain_edge("A", "Z", 1)
    assert ex.present and ex.evidence["prior"] is True
    assert "required by knowledge" in ex.evidence["reason"]


def test_oscillating_refinement_keeps_the_discovery_explanation(monkeypatch, df):
    import causalts.cdnots.phase3_utils as p3

    base = _run(run_cdnots_plus, df).explain_edge("A", "Z", 1)
    assert not base.present and base.removal["stage"] in ("mci", "skeleton")
    flip = iter(["added", "removed"] * 10)

    def fake(*args, skip=(), tested=None, **kwargs):
        if (0, 3, 1) in skip:
            return []
        return [dict(cause=0, effect=3, lag=1, action=next(flip), p=0.5, conds=[])]

    monkeypatch.setattr(p3, "_lag_refine_step", fake)
    r = _run(run_cdnots_plus, df, addback_alpha=1e-4)
    assert r.lag_refinements == []
    ex = r.explain_edge("A", "Z", 1)
    assert not ex.present
    assert ex.removal["stage"] == base.removal["stage"]
    assert ex.removal["reason"] == base.removal["reason"]


def test_cedar_absent_self_loop_is_explained_by_ar_order():
    from causalts.cedar import run_cedar

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = run_cedar(_cedar_chain(), _ci(), 4)
    absent = [lg for lg in range(1, 5) if not c.cg_tig[0, 0, lg]]
    assert absent
    for lg in absent:
        out = c.explain_edge("X0", "X0", lg).removal
        assert out["stage"] in ("autoregression", "MCI pruning")
        assert "lag selection" not in out["reason"]


def test_sepset_fallback_mci_alpha_and_implicit_c(df):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = run_cdnots_plus(
            df, _ci(), num_lags=1, alpha=0.01, alpha_mci=0.2, c_condition="always"
        )
    assert r.c_condition_active
    seen = 0
    for src in df.columns:
        for tgt in df.columns:
            for e in r.explain_edge(src, tgt):
                rem = e.removal or {}
                if rem.get("stage") == "mci" and rem.get("test"):
                    seen += 1
                    assert rem["test"]["alpha"] == 0.2
                    assert rem["test"]["partial"] is True
                    assert "c_condition" in rem["reason"]
    assert seen


def test_edge_trace_is_a_compact_code_matrix(res):
    import copy
    import pickle

    from causalts.cdnots.trace import EdgeTrace

    t = res.graph.edge_trace
    assert isinstance(t, EdgeTrace) and t.codes.dtype == np.int8
    n_all = res.graph.G.graph.shape[0]
    assert t.codes.shape == (n_all, n_all // 2)  # num_lags=1
    assert t.get((1, 3)) == "collider" and t.get((3, 4)) == "meek"
    again = pickle.loads(pickle.dumps(res.graph)).edge_trace
    assert np.array_equal(again.codes, t.codes)
    c = copy.deepcopy(t)
    c[(1, 3)] = "ancestral"
    assert t.get((1, 3)) == "collider" and c.pop((1, 3)) == "ancestral"
    assert c.get((1, 3)) is None


def test_cedar_mci_pruned_cell_reports_its_own_cond1_outcome():
    import copy

    from causalts.cedar import run_cedar

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        base = run_cedar(_cedar_chain(), _ci(), 4)
    assert not base.cg_tig[3, 1, 1]
    for rec, word in [((0.5, 1.0), "without passing"), ((1e-4, 0.5), "accepted")]:
        c = copy.deepcopy(base)
        c.selected_lags = np.array(c.selected_lags, copy=True)
        c.selected_lags[3, 1] = 1.0
        c.lag_tests = {**c.lag_tests, (3, 1, 1): rec}
        c.mci_removed = {(3, 1, 1): 0.4}
        out = c.explain_edge("X3", "X1", 1).removal
        assert out["stage"] == "MCI pruning"
        assert word in out["reason"]


def test_cedar_filter_removal_is_reported():
    import copy

    from causalts.cedar import run_cedar

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = run_cedar(_cedar_chain(), _ci(), 4)
    assert c.cg_tig[1, 2, 1]
    g = np.array(c.cg_tig, copy=True)
    g[1, 2, 1] = 0
    f = copy.copy(c)._with_graph(g)
    out = f.explain_edge("X1", "X2", 1).removal
    assert out["stage"] == "post-discovery" and "filter" in out["reason"]


def test_raw_background_knowledge_forbidden_pair_is_not_a_ci_result(df):
    from causalts.cdnots.phase3_utils import make_background_knowledge

    bk = make_background_knowledge(
        var_names=list(df.columns),
        num_lags=1,
        include_C=False,
        forbidden=[("X", "Z", 0, 0), ("Z", "X", 0, 0)],
    )
    r = _run(run_cdnots, df, background_knowledge=bk, stable=False)
    ex = r.explain_edge("X", "Z", 0)
    assert not ex.present
    assert "forbidden by knowledge" in ex.removal["reason"]
    assert "test" not in ex.removal


def test_post_discovery_reorientation_is_reported():
    import copy

    rng = np.random.default_rng(2)
    X = rng.normal(size=400)
    d2 = pd.DataFrame(dict(X=X, Y=X + rng.normal(size=400)))
    r = copy.deepcopy(_run(run_cdnots, d2))
    assert r.explain_edge("X", "Y", 0).mark == "o-o"
    r.cg_tig = np.array(r.cg_tig, copy=True)
    r.cg_tig[1, 0, 0] = 0  # a later stage orients X -> Y
    r.cpdag_superseded = True
    ex = r.explain_edge("X", "Y", 0)
    assert ex.mark == "-->"
    assert ex.orientation["oriented"] and ex.orientation["step"] == "post-discovery"
    assert any("discovery left it o-o" in n for n in ex.notes)


def test_cedar_multi_lag_first_says_which_reason_applies():
    from causalts.cedar import run_cedar

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = run_cedar(_cedar_chain(), _ci(), 4)
    assert c.multi_lag_keep == "first"
    acc = {
        (ci, ei): lg
        for (ci, ei, lg), rec in c.lag_tests.items()
        if rec is not None and rec[0] <= c.alpha_cond1 and rec[1] >= c.alpha_cond2
    }
    assert acc.get((0, 1)) == 3  # X0(t-3) -> X1
    seen = set()
    for ci in range(4):
        for ei in range(4):
            for lg in range(1, 5):
                if ci == ei or (ci, ei, lg) in c.lag_tests:
                    continue
                reason = c.explain_edge(ci, ei, lg).removal["reason"]
                if "never tested at this lag" not in reason:
                    continue
                assert ", or an earlier lag" not in reason
                imp = c.lag_importance[ci, ei]
                if (ci, ei) in acc and imp[lg] < imp[acc[(ci, ei)]]:
                    assert f"lag {acc[(ci, ei)]} of the pair was accepted first" in (
                        reason
                    )
                    seen.add("below")
                else:
                    assert "accepted first" not in reason
                    assert "not significant in lag selection" in reason
                    seen.add("not significant")
    assert seen == {"below", "not significant"}


def test_cedar_multi_lag_keep_all_does_not_claim_an_earlier_acceptance():
    from causalts.cedar import run_cedar

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = run_cedar(_cedar_chain(), _ci(), 4, multi_lag_keep="all")
    assert c.multi_lag_keep == "all"
    seen = 0
    for ci in range(4):
        for ei in range(4):
            for lg in range(1, 5):
                if ci == ei or c.cg_tig[ci, ei, lg]:
                    continue
                out = c.explain_edge(ci, ei, lg).removal
                if out["stage"] == "lag selection" and "never tested" in out["reason"]:
                    seen += 1
                    assert "accepted first" not in out["reason"]
    assert seen


def test_cedar_require_any_lag_outside_its_range_cites_knowledge():
    from causalts.cedar import run_cedar

    k = CausalKnowledge().require_edge("X3", "X1", lags=[1, 2])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = run_cedar(_cedar_chain(), _ci(), 4, knowledge=k)
    for lg in (3, 4):
        out = c.explain_edge("X3", "X1", lg).removal
        assert "knowledge" in out["reason"]
    # Without the forbidden cells, the recorded range itself is cited.
    import copy

    c2 = copy.copy(c)
    c2.knowledge_plan = None
    c2.forbidden = []
    assert "restricts the pair to lags [1, 2]" in (
        c2.explain_edge("X3", "X1", 3).removal["reason"]
    )


def _with_graph_attrs(res, **attrs):
    import copy

    r = copy.copy(res)
    r.graph = copy.copy(res.graph)
    for k, v in attrs.items():
        setattr(r.graph, k, v)
    return r


def test_collider_witness_skips_dropped_and_unapplied_triples(res):
    # A=0, X=1, Y=2, Z=3, W=4; X -> Z <- Y is the collider.
    assert res.explain_edge("X", "Z", 0).orientation["third"] == "Y"
    real = {(1, 3, 2), (2, 3, 1)}
    fake = {(1, 3, 0), (0, 3, 1)}  # sorts before the real one
    amb = set(res.graph.ambiguous_triples or ())
    # Dropped by the cycle redo (still declared, also ambiguous).
    r = _with_graph_attrs(
        res, collider_triples=real | fake, ambiguous_triples=amb | fake
    )
    assert r.explain_edge("X", "Z", 0).orientation["third"] == "Y"
    # Declared, but its orientation was refused (priority=2).
    r = _with_graph_attrs(res, collider_triples=real | fake, collider_applied=real)
    assert r.explain_edge("X", "Z", 0).orientation["third"] == "Y"


@pytest.mark.parametrize(
    "origin, declared, text",
    [
        ({(1, 3, 4): "cycle"}, set(), "dropped by the cycle resolution"),
        (None, {(1, 3, 4)}, "dropped by the cycle resolution"),
        ({(1, 3, 4): "unshielded"}, set(), "ancestral-constraint cleanup"),
        ({(1, 3, 4): "majority"}, set(), "ambiguous under the majority rule"),
        ({(1, 3, 4): "knowledge"}, set(), "separated by knowledge"),
    ],
)
def test_ambiguous_triple_names_its_origin(res, origin, declared, text):
    from causalts.explain import _Cdnots

    r = _with_graph_attrs(
        res,
        ambiguous_triples={(1, 3, 4), (4, 3, 1)},
        ambiguous_origin=origin,
        collider_triples=declared,
    )
    out = _Cdnots(r).unoriented(3, 4)
    assert out["step"] == "ambiguous triple"
    assert text in out["details"][0]


def test_uc_sepset_records_ambiguity_origin_and_applied_colliders():
    from tests.test_collider_cycles import _run_triangle

    out = _run_triangle(list(range(6)), priority=2)
    assert out.ambiguous_origin[(2, 0, 5)] == "cycle"
    assert (2, 0, 5) not in out.collider_applied
    assert {(0, 1, 3), (1, 2, 4)} <= out.collider_applied


def test_cedar_tested_pair_without_selected_lag_names_its_test():
    import copy

    from causalts.cedar import run_cedar

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        base = run_cedar(_cedar_chain(), _ci(), 4)
    c = copy.deepcopy(base)
    c.selected_lags = np.array(c.selected_lags, copy=True)
    c.selected_lags[3, 1] = np.nan
    c.lag_tests = {**c.lag_tests, (3, 1, 1): (0.5, 1.0)}
    out = c.explain_edge("X3", "X1", 1).removal
    assert out["stage"] == "Cond1"
    c.lag_tests = {k: v for k, v in c.lag_tests.items() if k != (3, 1, 1)}
    out = c.explain_edge("X3", "X1", 1).removal
    assert out["stage"] == "lag selection"


def test_cedar_nan_cond2_is_a_rejection():
    import copy

    from causalts.cedar import run_cedar

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        base = run_cedar(_cedar_chain(), _ci(), 4)
    c = copy.deepcopy(base)
    c.selected_lags = np.array(c.selected_lags, copy=True)
    c.selected_lags[3, 1] = np.nan
    c.lag_tests = {**c.lag_tests, (3, 1, 1): (1e-4, float("nan"))}
    out = c.explain_edge("X3", "X1", 1).removal
    assert out["stage"] == "Cond2"
    assert "non-finite" in out["reason"]


def test_knowledge_decisions_are_recorded_and_survive_pickling(df):
    import pickle

    from causalts.cdnots.phase3_utils import make_background_knowledge

    bk = make_background_knowledge(
        var_names=list(df.columns),
        num_lags=1,
        include_C=False,
        required=[("A", "Z", 1, 0)],
        forbidden=[("X", "W", 0, 0), ("W", "X", 0, 0)],
    )
    r = _run(run_cdnots, df, background_knowledge=bk)
    meta = pickle.loads(pickle.dumps(r.graph)).explain_meta
    # Window keys: A(t-1) is node 0 + 5, X is 1, W is 4, Z is 3.
    assert (5, 3) in meta["required"] and (5, 4) not in meta["required"]
    assert (1, 4) in meta["forbidden"] and (1, 3) not in meta["forbidden"]
    assert (4, 1) not in meta["forbidden"]  # not a canonical lag-0 key
    assert not r.explain_edge("X", "W", 0).present


def _cedar_with_lag0(edit):
    import copy

    from causalts.cedar import run_cedar

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        base = run_cedar(_cedar_chain(), _ci(), 4)
    assert not base.cg_tig[0, 3, 0] and not base.cg_tig[3, 0, 0]
    c = copy.copy(base)
    g = np.array(base.cg_tig, copy=True)
    g[0, 3, 0] = 1
    c.cg_tig = g
    edit(c, base)
    return c


def test_cedar_lag0_orientation_by_knowledge_or_filter():
    def required(c, base):
        c.required = list(base.required or []) + [(0, 3, 0)]

    o = _cedar_with_lag0(required).explain_edge("X0", "X3", 0).orientation
    assert o["step"] == "knowledge"

    def filtered(c, base):
        removed = np.zeros_like(np.asarray(c.cg_tig), dtype=bool)
        removed[3, 0, 0] = True  # Cedar kept both; a filter dropped X3 -> X0
        c.filter_removed = removed

    c = _cedar_with_lag0(filtered)
    o = c.explain_edge("X0", "X3", 0).orientation
    assert o["step"] == "post-discovery" and "filter" in o["reason"]
    # Same answer from the other endpoint.
    assert c.explain_edge("X3", "X0", 0).orientation["step"] == o["step"]


def test_cedar_lag0_removal_is_found_from_either_endpoint():
    def noop(c, base):
        pass

    c = _cedar_with_lag0(noop)
    g = np.array(c.cg_tig, copy=True)
    g[0, 3, 0] = 0  # a filter drops the one-way X0 -> X3
    f = c._with_graph(g)
    for s, t in (("X0", "X3"), ("X3", "X0")):
        out = f.explain_edge(s, t, 0).removal
        assert out["stage"] == "post-discovery" and "filter" in out["reason"]


def test_cedar_marks_only_unresolved_lag0_pair():
    import copy

    from causalts.cedar import run_cedar

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        base = run_cedar(_cedar_chain(), _ci(), 4)
    c = copy.copy(base)
    marks = np.array(base.to_marks(), copy=True)
    marks[0, 3, 0] = marks[3, 0, 0] = "o-o"
    c.graph_marks = marks
    for s, t in (("X0", "X3"), ("X3", "X0")):
        ex = c.explain_edge(s, t, 0)
        assert ex.present and ex.mark == "o-o"
        assert "unresolved" in ex.evidence["reason"]
        assert "only" not in ex.evidence["reason"]
        assert ex.orientation["oriented"] is False
        assert "nothing settled" in ex.orientation["reason"]


def test_cedar_absent_lag0_reports_the_reverse_test():
    import copy

    from causalts.cedar import run_cedar

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        base = run_cedar(_cedar_chain(), _ci(), 4, include_lag0=True)
    c = copy.copy(base)
    assert not c.cg_tig[0, 3, 0] and not c.cg_tig[3, 0, 0]
    c.c_node_names = ["X3"]
    c.lag_tests = {**c.lag_tests, (3, 0, 0): (0.5, 1.0)}
    for s, t in (("X0", "X3"), ("X3", "X0")):
        out = c.explain_edge(s, t, 0).removal
        assert out["stage"] == "Cond1" and out["test"]["p"] == 0.5
    out = c.explain_edge("X0", "X3", 0).removal
    assert out["direction"] == "X3 -> X0" and "C nodes" in out["reason"]


def test_cedar_required_self_lag_is_knowledge_not_autoregression():
    from causalts.cedar import run_cedar

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = run_cedar(
            _cedar_chain(), _ci(), 4, include_autoreg=False, required=[("X1", "X1", 3)]
        )
    assert c.cg_tig[1, 1, 3]
    ev = c.explain_edge("X1", "X1", 3).evidence
    assert "required by knowledge" in ev["reason"]
    assert "autoregressive" not in ev["reason"]


def test_cedar_lag0_outside_target_is_not_blamed_on_include_lag0():
    from causalts.cedar import run_cedar

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = run_cedar(_cedar_chain(), _ci(), 4, include_lag0=True, target_var="X2")
    out = c.explain_edge("X0", "X3", 0).removal
    assert out["stage"] == "window"
    assert "include_lag0" not in out["reason"] and "target_var" in out["reason"]


@pytest.mark.parametrize("fn", [run_cdnots, run_cdnots_plus])
def test_knowledge_explanations_ignore_later_edits_of_the_knowledge(df, fn):
    from causalts.cdnots.phase3_utils import make_background_knowledge

    names = list(df.columns)

    def bk_and_run():
        bk = make_background_knowledge(
            var_names=names, num_lags=1, include_C=False, forbidden=[("A", "W", 0, 0)]
        )
        # No p-value records, so only the knowledge record can explain them.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return bk, fn(
                df, _ci(), num_lags=1, include_C=False, background_knowledge=bk
            )

    bk, r = bk_and_run()
    _, r_ref = bk_and_run()  # the same run, its knowledge left alone
    edges = [("X", "W", 0), ("A", "Z", 1), ("A", "X", 1)]
    assert r.explain_edge("A", "X", 1).present
    # Reuse the object for another analysis: forbid X - W, require A(t-1) -> Z
    # and A(t-1) -> X.
    other = make_background_knowledge(
        var_names=names,
        num_lags=1,
        include_C=False,
        forbidden=[("X", "W", 0, 0), ("W", "X", 0, 0)],
        required=[("A", "Z", 1, 0), ("A", "X", 1, 0)],
    )
    for rule in list(other.forbidden_pattern_rules_specs):
        bk.add_forbidden_by_pattern(*rule)
    for rule in list(other.required_pattern_rules_specs):
        bk.add_required_by_pattern(*rule)
    nodes = r.graph.G.nodes
    assert bk.is_forbidden(nodes[1], nodes[4]) and bk.is_forbidden(nodes[4], nodes[1])
    after = [str(r.explain_edge(*e)) for e in edges]
    assert after == [str(r_ref.explain_edge(*e)) for e in edges]
    assert "by knowledge" not in " ".join(after)


class _RecordingParCorr(ParCorr):
    """ParCorr that records the (X, Y) pair of every test, batched or not."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.pairs = set()

    def __call__(self, X, Y, condition_set=None):
        self.pairs.add(frozenset((int(X), int(Y))))
        return super().__call__(X, Y, condition_set)

    def batch_test(self, tests, *a, **k):
        tests = list(tests)
        for t in tests:
            self.pairs.add(frozenset((int(t[0]), int(t[1]))))
        return super().batch_test(tests, *a, **k)


def test_forbidden_pair_never_tested_by_either_skeleton():
    # A pair forbidden in both directions is removed before any test, in the
    # unbatched and the batched skeleton alike (allowed_lags relies on it).
    from causalts.cdnots.phase3_utils import make_background_knowledge

    rng = np.random.default_rng(0)
    X = rng.normal(size=600)
    d3 = pd.DataFrame(
        dict(X=X, Z=X + 0.5 * rng.normal(size=600), W=rng.normal(size=600))
    )
    bk = make_background_knowledge(
        var_names=list(d3.columns),
        num_lags=1,
        include_C=False,
        forbidden=[("X", "Z", 0, 0), ("Z", "X", 0, 0)],
    )
    # X - Z at lag 0 and its lag-1 copy (nodes X, Z, W, X(t-1), Z(t-1), ...).
    forbidden = {frozenset((0, 1)), frozenset((3, 4))}
    ci = _RecordingParCorr(np.zeros((2, 2)), device="cpu")
    ci.enable_batching = False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = run_cdnots(
            d3,
            ci,
            num_lags=1,
            include_C=False,
            background_knowledge=bk,
            return_pvals=True,
            stable=True,
        )
    out = r.explain_edge("X", "Z", 0).removal
    assert "removed as forbidden by knowledge" in out["reason"]
    assert "not CI-tested for adjacency" in out["reason"]
    assert ci.pairs and not ci.pairs & forbidden
    # The batched skeleton never tests it either.
    cib = _RecordingParCorr(np.zeros((2, 2)), device="cpu")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rb = run_cdnots(
            d3,
            cib,
            num_lags=1,
            include_C=False,
            background_knowledge=bk,
            return_pvals=True,
            stable=True,
        )
    assert (
        "not CI-tested for adjacency" in rb.explain_edge("X", "Z", 0).removal["reason"]
    )
    assert cib.pairs and not cib.pairs & forbidden


def test_legacy_forbidden_tested_record_is_not_called_untested():
    # A result saved by a version that still CI-tested forbidden pairs keeps
    # its forbidden_tested record; the explanation must not say "never".
    from causalts.cdnots.phase3_utils import make_background_knowledge

    rng = np.random.default_rng(0)
    X = rng.normal(size=400)
    d3 = pd.DataFrame(
        dict(X=X, Z=X + 0.5 * rng.normal(size=400), W=rng.normal(size=400))
    )
    bk = make_background_knowledge(
        var_names=list(d3.columns),
        num_lags=1,
        include_C=False,
        forbidden=[("X", "Z", 0, 0), ("Z", "X", 0, 0)],
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = run_cdnots(d3, _ci(), num_lags=1, include_C=False, background_knowledge=bk)
    meta = r.graph.explain_meta
    assert (0, 1) in meta["forbidden"]
    meta["forbidden_tested"] = frozenset({(0, 1)})
    reason = r.explain_edge("X", "Z", 0).removal["reason"]
    assert "removed as forbidden by knowledge" in reason
    assert "not CI-tested for" not in reason and "still CI-tested" in reason


@pytest.mark.parametrize("fn", [run_cdnots, run_cdnots_plus])
def test_required_ancestor_force_added_edge_is_prior_only(fn):
    rng = np.random.default_rng(3)
    df = pd.DataFrame(rng.standard_normal((400, 2)), columns=["A", "B"])
    k = CausalKnowledge().add_required_ancestor("A", "B")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = fn(df, _ci(), num_lags=1, include_C=False, knowledge=k)
    exs = [e for e in r.explain_edge("A", "B") if e.present]
    assert exs, "require_ancestor should have force-added a lagged A -> B"
    ex = exs[0]
    assert ex.lag >= 1
    assert ex.evidence["prior"] is True
    assert "force-added" in ex.evidence["reason"]
    assert "survived" not in ex.evidence["reason"]
    assert "force-added" in ex.orientation["reason"]


def test_meek_rule_after_path_constraints_cites_the_rule(res):
    # Z -> W is Meek R1; pretend the ancestral pass's Meek call oriented it.
    assert (3, 4) in res.graph.meek_rules
    trace = res.graph.edge_trace.copy()
    trace[(3, 4)] = "ancestral"
    r = _with_graph_attrs(res, edge_trace=trace)
    o = r.explain_edge("Z", "W", 0).orientation
    assert o["step"] == "Meek R1" and "ancestral" in o["reason"]
    # Without a recorded rule, the path constraints are credited.
    rules = {k: v for k, v in res.graph.meek_rules.items() if k != (3, 4)}
    r = _with_graph_attrs(res, edge_trace=trace, meek_rules=rules)
    assert "path constraints" in r.explain_edge("Z", "W", 0).orientation["reason"]


def test_cropped_c_node_columns_do_not_crash(df):
    import copy

    from causalts.cedar import run_cedar

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = run_cdnots(df, _ci(), num_lags=1, include_C=True, return_pvals=True)
    d = len(r.var_names)
    full = np.asarray(r.to_marks())
    r2 = copy.copy(r)
    r2.to_marks = lambda *a, **k: full[:d, :d]
    ex = r2.explain_edge("X", "C_lin", 0)
    assert not ex.present and "omits the C nodes" in ex.removal["reason"]
    assert r2.explain_edge("C_lin", "X", 0).removal["stage"] == "post-discovery"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = run_cedar(_cedar_chain(), _ci(), 4)
    c2 = copy.copy(c)
    c2.var_names = list(c.var_names) + ["C"]
    for src, tgt in (("C", "X1"), ("X1", "C")):
        out = c2.explain_edge(src, tgt, 0).removal
        assert "omits the C nodes" in out["reason"]


def test_cedar_builds_marks_once_per_call():
    import copy

    from causalts.cedar import run_cedar

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = run_cedar(_cedar_chain(), _ci(), 4, include_lag0=True)
    calls = []
    c2 = copy.copy(c)
    orig = c.to_marks
    c2.to_marks = lambda *a, **k: calls.append(1) or orig(*a, **k)
    exs = c2.explain_edge("X0", "X3")
    assert len(list(exs)) == 5 and len(calls) == 1
