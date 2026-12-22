# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""``discover --allowed-lags``: a contiguous window, real lags everywhere (#272)."""

import json

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from causalts.cli import main


@pytest.fixture(scope="module")
def lag5(tmp_path_factory):
    """X0(t-5) -> X1(t); X2 is independent noise. Ground truth has 6 lags."""
    rng = np.random.default_rng(0)
    T = 600
    e = rng.standard_normal((T, 3))
    X = e.copy()
    X[5:, 1] += 0.9 * X[:-5, 0]
    path = tmp_path_factory.mktemp("lag5") / "data.csv"
    pd.DataFrame(X, columns=["X0", "X1", "X2"]).to_csv(path, index=False)
    gt = np.zeros((3, 3, 6), dtype=int)
    gt[0, 1, 5] = 1
    gt_path = path.parent / "gt.npy"
    np.save(gt_path, gt)
    return path, gt_path


def _discover(tmp_path, csv, *args):
    return CliRunner().invoke(
        main,
        ["-q", "-s", "0", "-o", str(tmp_path), "discover", str(csv), "--no-plot"]
        + list(args),
    )


def _summary(tmp_path):
    (path,) = tmp_path.glob("discover_*/summary.json")
    return json.loads(path.read_text(encoding="utf-8")), path.parent


@pytest.mark.parametrize("algorithm", ["cdnots", "cdnots+"])
def test_allowed_lags_graph_is_on_the_real_lag_axis(tmp_path, lag5, algorithm):
    csv, gt = lag5
    res = _discover(
        tmp_path,
        csv,
        "-a",
        algorithm,
        "--allowed-lags",
        "1,5",
        "--ground-truth",
        str(gt),
    )
    assert res.exit_code == 0, res.output
    summary, outdir = _summary(tmp_path)
    assert summary["allowed_lags"] == [1, 5]
    assert summary["max_lag"] == 5  # defaults to the largest allowed lag
    assert summary["knowledge"] == {"allowed_lags": [1, 5]}
    assert "lag_list" not in summary
    g = np.load(outdir / "estimated_graph.npy")
    assert g.shape[2] == 6  # (d, d, max_lag + 1), indexed by real lag
    assert g[0, 1, 5] == 1
    # no cross-variable edge at an excluded lag
    off = ~np.eye(3, dtype=bool)
    assert not g[:3, :3, [2, 3, 4]][off].any()
    found = {(e["source"], e["target"], e["lag"]) for e in summary["edges"]}
    assert ("X0", "X1", 5) in found
    metrics = json.loads((outdir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["TP"] == 1 and metrics["FN"] == 0
    dom = json.loads(
        (outdir / "metrics_search_domain.json").read_text(encoding="utf-8")
    )
    assert dom["TP"] == 1 and dom["FN"] == 0
    assert dom["F1"] == metrics["F1"]


def test_scoring_full_axis_counts_a_miss_at_an_excluded_lag(tmp_path, lag5):
    """The true lag-5 edge is excluded by --allowed-lags 1,2 --max-lag 5: the
    main metrics count it as a miss, the named search-domain view leaves it out."""
    csv, gt = lag5
    res = _discover(
        tmp_path,
        csv,
        "-a",
        "cdnots",
        "--allowed-lags",
        "1,2",
        "--max-lag",
        "5",
        "--ground-truth",
        str(gt),
    )
    assert res.exit_code == 0, res.output
    summary, outdir = _summary(tmp_path)
    assert summary["max_lag"] == 5 and summary["allowed_lags"] == [1, 2]
    g = np.load(outdir / "estimated_graph.npy")
    assert g.shape[2] == 6 and g[0, 1, 5] == 0
    metrics = json.loads((outdir / "metrics.json").read_text(encoding="utf-8"))
    dom = json.loads(
        (outdir / "metrics_search_domain.json").read_text(encoding="utf-8")
    )
    assert metrics["FN"] == 1 and metrics["TP"] == 0
    assert dom["FN"] == 0


def test_allowed_lags_json_stdout(tmp_path, lag5):
    csv, _ = lag5
    res = _discover(tmp_path, csv, "-a", "cdnots", "--allowed-lags", "5", "--json")
    assert res.exit_code == 0, res.output
    out = json.loads(res.stdout)
    assert out["max_lag"] == 5 and out["allowed_lags"] == [5]
    assert ("X0", "X1", 5) in {
        (e["source"], e["target"], e["lag"]) for e in out["edges"]
    }
    for e in out["edges"]:
        if e["source"] != e["target"] and e["lag"] > 0:
            assert e["lag"] == 5


def test_allowed_lags_merges_with_knowledge_file(tmp_path, lag5):
    csv, _ = lag5
    kpath = tmp_path / "kn.json"
    kpath.write_text(
        json.dumps({"forbid": [{"cause": "X2", "effect": "X1"}]}), encoding="utf-8"
    )
    res = _discover(
        tmp_path / "o",
        csv,
        "-a",
        "cdnots",
        "--allowed-lags",
        "1,5",
        "--knowledge",
        str(kpath),
    )
    assert res.exit_code == 0, res.output
    summary, _ = _summary(tmp_path / "o")
    assert summary["knowledge"]["allowed_lags"] == [1, 5]
    assert summary["knowledge"]["forbid"][0]["cause"] == "X2"


@pytest.mark.parametrize("allowed, top", [([1, 5, 10], 10), ([1, 2], 2)])
def test_knowledge_file_allowed_lags_sets_the_default_max_lag(
    tmp_path, lag5, allowed, top
):
    # as in the API (num_lags=None -> max of the knowledge's allowed_lags)
    from causalts.cdnots.ancestral import CausalKnowledge, merge_allowed_lags

    csv, _ = lag5
    kpath = tmp_path / "kn.json"
    kpath.write_text(json.dumps({"allowed_lags": allowed}), encoding="utf-8")
    res = _discover(tmp_path / "o", csv, "-a", "cdnots", "--knowledge", str(kpath))
    assert res.exit_code == 0, res.output
    summary, outdir = _summary(tmp_path / "o")
    assert summary["max_lag"] == top and summary["allowed_lags"] == allowed
    assert np.load(outdir / "estimated_graph.npy").shape[2] == top + 1
    _, api_top = merge_allowed_lags(CausalKnowledge().allowed_lags(allowed), None, None)
    assert api_top == top


def test_knowledge_file_allowed_lags_above_max_lag_is_a_usage_error(tmp_path, lag5):
    csv, _ = lag5
    kpath = tmp_path / "kn.json"
    kpath.write_text(json.dumps({"allowed_lags": [1, 7]}), encoding="utf-8")
    res = _discover(
        tmp_path, csv, "-a", "cdnots", "--knowledge", str(kpath), "--max-lag", "5"
    )
    assert res.exit_code == 2 and "--knowledge" in res.output


@pytest.mark.parametrize("algorithm", ["cedar", "pcmciplus"])
def test_allowed_lags_reaches_other_knowledge_algorithms(tmp_path, lag5, algorithm):
    if algorithm == "pcmciplus":
        pytest.importorskip("tigramite")
    csv, _ = lag5
    res = _discover(tmp_path, csv, "-a", algorithm, "--allowed-lags", "5")
    assert res.exit_code == 0, res.output
    summary, outdir = _summary(tmp_path)
    assert summary["allowed_lags"] == [5] and summary["max_lag"] == 5
    g = np.load(outdir / "estimated_graph.npy")
    off = ~np.eye(3, dtype=bool)
    assert not g[:3, :3, 1:5][off].any()


def test_allowed_lags_refused_by_algorithms_without_knowledge(tmp_path, lag5):
    csv, _ = lag5
    res = _discover(tmp_path, csv, "-a", "lpcmci", "--allowed-lags", "5")
    assert res.exit_code == 2
    assert "--allowed-lags" in res.output
    assert not list(tmp_path.glob("discover_*"))


def test_allowed_lags_above_max_lag_is_a_usage_error(tmp_path, lag5):
    csv, _ = lag5
    res = _discover(
        tmp_path, csv, "-a", "cdnots", "--allowed-lags", "1,7", "--max-lag", "5"
    )
    assert res.exit_code == 2 and "--allowed-lags" in res.output


def test_lag_list_is_removed(tmp_path, lag5):
    csv, _ = lag5
    res = _discover(tmp_path, csv, "-a", "cdnots", "--lag-list", "1,5")
    assert res.exit_code == 2
    assert "--lag-list was removed" in res.output
    assert "--allowed-lags" in res.output
    assert not list(tmp_path.glob("discover_*"))


def test_effect_command_warns_at_an_excluded_lag(tmp_path, lag5):
    pytest.importorskip("dowhy")
    csv, _ = lag5
    assert (
        _discover(tmp_path, csv, "-a", "cdnots", "--allowed-lags", "5").exit_code == 0
    )
    _, outdir = _summary(tmp_path)
    graph = str(outdir / "estimated_graph.npy")
    base = ["-q", "-o", str(tmp_path / "out"), "dowhy", "effect", graph]
    base += ["--data", str(csv)]
    base += ["--treatment", "X0", "--outcome", "X1"]
    # a total effect: estimated, with a warning that it is indirect only
    with pytest.warns(UserWarning, match="covers only indirect paths"):
        res = CliRunner().invoke(main, base + ["--lag", "2"])
    assert res.exit_code == 0, res.output
    res = CliRunner().invoke(main, base + ["--lag", "5"])
    assert res.exit_code == 0, res.output


def test_evaluate_agrees_with_discover_ground_truth(tmp_path, lag5):
    csv, gt = lag5
    res = _discover(
        tmp_path,
        csv,
        "-a",
        "cdnots",
        "--allowed-lags",
        "1,5",
        "--ground-truth",
        str(gt),
    )
    assert res.exit_code == 0, res.output
    _, outdir = _summary(tmp_path)
    res = CliRunner().invoke(
        main,
        ["-q", "-o", str(tmp_path / "eval"), "evaluate", str(gt)]
        + [str(outdir / "estimated_graph.npy"), "--no-plot"],
    )
    assert res.exit_code == 0, res.output
    (path,) = (tmp_path / "eval").glob("evaluate_*/metrics.json")
    metrics = json.loads(path.read_text(encoding="utf-8"))
    assert metrics == json.loads((outdir / "metrics.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    "old, refused", [([1, 5], True), ([1, 2], False), ([1, 5, 9], False)]
)
def test_graph_from_an_old_lag_list_run(tmp_path, lag5, old, refused):
    """A summary.json written by an older ``--lag-list`` run marks a
    slot-indexed graph: evaluate and plot refuse it, unless the list was the
    contiguous 1..L (each slot was its real lag) or the graph's lag axis does
    not hold that list's slots (a stale summary beside a newer graph)."""
    csv, gt = lag5
    assert _discover(tmp_path, csv, "-a", "cdnots", "--max-lag", "2").exit_code == 0
    summary, outdir = _summary(tmp_path)
    summary["lag_list"] = old
    (outdir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    graph = str(outdir / "estimated_graph.npy")
    for args in (
        ["evaluate", str(gt), graph, "--no-plot"],
        ["plot", graph],
    ):
        res = CliRunner().invoke(main, ["-q", "-o", str(tmp_path / "x")] + args)
        if refused:
            assert res.exit_code == 2, res.output
            assert "older discover --lag-list" in res.output
        else:
            assert res.exit_code == 0, res.output


@pytest.mark.parametrize("artifact", ["estimated_graph.npy", "edge_marks.npy"])
def test_plot_labels_the_c_row_for_either_artifact(
    tmp_path, lag5, monkeypatch, artifact
):
    """``plot`` labels the C row from the summary for the binary graph and
    for ``edge_marks.npy`` alike (#276)."""
    import causalts.plotting._core as core

    csv, _ = lag5
    res = _discover(tmp_path, csv, "-a", "cdnots", "--allowed-lags", "1,5")
    assert res.exit_code == 0, res.output
    _, outdir = _summary(tmp_path)
    real = core.plot_graph
    seen = {}

    def spy(graph, **kwargs):
        seen["graph"] = np.asarray(graph)
        seen.update(kwargs)
        return real(graph, **kwargs)

    monkeypatch.setattr(core, "plot_graph", spy)
    res = CliRunner().invoke(
        main,
        ["-q", "-o", str(tmp_path / "plots"), "plot"]
        + [str(outdir / artifact), "--type", "network"],
    )
    assert res.exit_code == 0, res.output
    assert seen["var_names"][-1].startswith("C")
    if artifact == "estimated_graph.npy":
        np.testing.assert_array_equal(seen["graph"], np.load(outdir / artifact))


def test_unresolved_links_report_real_lags(tmp_path, monkeypatch):
    """A mark the binary graph does not hold is listed at its real lag, and
    an otherwise empty graph is then not reported as empty (#276)."""
    from causalts.cdnots.result import CdnotsResult

    to_marks = CdnotsResult.to_marks

    def with_conflict(self):
        marks = to_marks(self)
        marks[1, 2, 5] = "x-x"
        return marks

    monkeypatch.setattr(CdnotsResult, "to_marks", with_conflict)
    rng = np.random.default_rng(1)
    csv = tmp_path / "noise.csv"
    pd.DataFrame(rng.standard_normal((300, 3)), columns=["X0", "X1", "X2"]).to_csv(
        csv, index=False
    )
    res = _discover(tmp_path, csv, "-a", "cdnots", "--allowed-lags", "1,5")
    assert res.exit_code == 0, res.output
    summary, _ = _summary(tmp_path)
    assert summary["edges"] == []
    assert summary["unresolved_links"] == [
        {"source": "X1", "target": "X2", "lag": 5, "mark": "x-x"}
    ]
    assert summary["diagnostics"]["n_unresolved"] == 1
    assert summary["diagnostics"]["empty"] is False
