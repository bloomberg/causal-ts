# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""``discover --lag-list`` reports real lags, not graph slots."""

import json

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from causalts.cli import main


@pytest.fixture(scope="module")
def lag5(tmp_path_factory):
    """X0(t-5) -> X1(t); X2 is independent noise. Ground truth has 6 lag slots."""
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
    return json.loads(path.read_text()), path.parent


@pytest.mark.parametrize("algorithm", ["cdnots", "cdnots+"])
def test_lag_list_reports_real_lags(tmp_path, lag5, algorithm):
    csv, gt = lag5
    res = _discover(
        tmp_path, csv, "-a", algorithm, "--lag-list", "1,5", "--ground-truth", str(gt)
    )
    assert res.exit_code == 0, res.output
    summary, outdir = _summary(tmp_path)
    assert summary["lag_list"] == [1, 5]
    assert summary["max_lag"] == 5
    found = {(e["source"], e["target"], e["lag"]) for e in summary["edges"]}
    # The true edge sits in slot 2: it must be reported as lag 5, not 2.
    assert ("X0", "X1", 5) in found and ("X0", "X1", 2) not in found
    assert all(e["lag"] in (0, 1, 5) for e in summary["edges"])
    assert summary["diagnostics"]["lagged"] >= 1
    metrics = json.loads((outdir / "metrics.json").read_text())
    assert metrics["TP"] == 1 and metrics["FN"] == 0
    # The saved graph keeps the slot axis ([0] + lag_list), as the library does.
    assert np.load(outdir / "estimated_graph.npy").shape[2] == 3


def test_lag_list_json_stdout(tmp_path, lag5):
    csv, _ = lag5
    res = _discover(tmp_path, csv, "-a", "cdnots", "--lag-list", "1,5", "--json")
    assert res.exit_code == 0, res.output
    out = json.loads(res.stdout)
    assert out["max_lag"] == 5
    assert ("X0", "X1", 5) in {
        (e["source"], e["target"], e["lag"]) for e in out["edges"]
    }
    assert all(e["lag"] in (0, 1, 5) for e in out["edges"])


def test_lag_list_with_validate_keeps_real_lags(tmp_path, lag5):
    csv, _ = lag5
    res = _discover(
        tmp_path,
        csv,
        "-a",
        "cdnots",
        "--lag-list",
        "1,5",
        "--validate",
        "--n-bootstrap",
        "3",
    )
    assert res.exit_code == 0, res.output
    summary, _ = _summary(tmp_path)
    edge = next(
        e for e in summary["edges"] if (e["source"], e["target"]) == ("X0", "X1")
    )
    assert edge["lag"] == 5 and edge["persistence"] is not None


@pytest.mark.parametrize("algorithm", ["cedar", "grace", "reap", "grace-ss"])
def test_lag_list_refused_where_unsupported(tmp_path, lag5, algorithm):
    csv, _ = lag5
    res = _discover(tmp_path, csv, "-a", algorithm, "--lag-list", "1,5")
    assert res.exit_code == 2
    assert "--lag-list" in res.output and algorithm in res.output
    assert not list(tmp_path.glob("discover_*"))


def _plot(tmp_path, monkeypatch, plot_type, *extra, artifact="estimated_graph.npy"):
    """Run ``plot`` on a ``--lag-list 1,5`` graph; return what the plotter got."""
    import causalts.plotting._core as core

    _, outdir = _summary(tmp_path)
    name = "plot_graph" if plot_type == "network" else "plot_time_series_graph"
    real = getattr(core, name)
    seen = {}

    def spy(graph, **kwargs):
        seen["graph"] = np.asarray(graph)
        seen.update(kwargs)
        return real(graph, **kwargs)

    monkeypatch.setattr(core, name, spy)
    res = CliRunner().invoke(
        main,
        ["-q", "-o", str(tmp_path / "plots"), "plot"]
        + [str(outdir / artifact), "--type", plot_type]
        + list(extra),
    )
    assert res.exit_code == 0, res.output
    return seen, np.load(outdir / artifact)


@pytest.mark.parametrize("artifact", ["estimated_graph.npy", "edge_marks.npy"])
def test_plot_network_labels_real_lags(tmp_path, lag5, monkeypatch, artifact):
    csv, _ = lag5
    assert _discover(tmp_path, csv, "-a", "cdnots", "--lag-list", "1,5").exit_code == 0
    seen, g = _plot(tmp_path, monkeypatch, "network", artifact=artifact)
    assert list(seen["lag_array"]) == [0, 1, 5]
    # the C row is labelled from the summary for either file (#276)
    assert seen["var_names"][-1].startswith("C")
    if artifact == "estimated_graph.npy":
        np.testing.assert_array_equal(seen["graph"], g)


def test_plot_time_series_draws_real_lags(tmp_path, lag5, monkeypatch):
    """Links span their real lag, not the slot offset (a lag-1 link must not
    also be drawn from t-5 to t-1)."""
    csv, _ = lag5
    assert _discover(tmp_path, csv, "-a", "cdnots", "--lag-list", "1,5").exit_code == 0
    _, outdir = _summary(tmp_path)
    shape = np.load(outdir / "estimated_graph.npy").shape  # X0..X2 and C
    vm = np.random.default_rng(1).random(shape)
    np.save(tmp_path / "vm.npy", vm)
    seen, g = _plot(
        tmp_path, monkeypatch, "time-series", "--val-matrix", str(tmp_path / "vm.npy")
    )
    assert "lag_array" not in seen
    assert seen["graph"].shape == shape[:2] + (6,)
    np.testing.assert_array_equal(seen["graph"][:, :, [0, 1, 5]], g)
    assert not seen["graph"][:, :, [2, 3, 4]].any()
    assert seen["graph"][0, 1, 5]
    assert seen["val_matrix"].shape == shape[:2] + (6,)
    np.testing.assert_array_equal(seen["val_matrix"][:, :, [0, 1, 5]], vm)


@pytest.mark.parametrize(
    "plot_type, discover_args",
    [
        ("time-series", ["--lag-list", "1,5"]),
        ("network", ["--lag-list", "1,5"]),
        ("network", []),
        ("time-series", []),
    ],
)
def test_plot_rejects_mismatched_val_matrix(tmp_path, lag5, plot_type, discover_args):
    """Any plot: a --val-matrix of another shape is a clear error, not an
    IndexError inside the plotter, and leaves no output folder."""
    csv, _ = lag5
    assert _discover(tmp_path, csv, "-a", "cdnots", *discover_args).exit_code == 0
    _, outdir = _summary(tmp_path)
    np.save(tmp_path / "vm.npy", np.zeros((2, 2, 3)))
    res = CliRunner().invoke(
        main,
        ["-q", "-o", str(tmp_path / "plots"), "plot"]
        + [str(outdir / "estimated_graph.npy"), "--type", plot_type]
        + ["--val-matrix", str(tmp_path / "vm.npy")],
    )
    assert res.exit_code == 2 and "--val-matrix" in res.output
    assert not (tmp_path / "plots").exists()


def test_evaluate_scores_real_lags(tmp_path, lag5):
    """``evaluate`` on a --lag-list graph agrees with ``discover --ground-truth``."""
    csv, gt = lag5
    res = _discover(
        tmp_path, csv, "-a", "cdnots", "--lag-list", "1,5", "--ground-truth", str(gt)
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
    metrics = json.loads(path.read_text())
    assert metrics["TP"] == 1 and metrics["FN"] == 0
    assert metrics == json.loads((outdir / "metrics.json").read_text())


_DOWNSTREAM = {
    "deconfound": lambda g, d: ["deconfound", g, "--data", d],
    "dowhy-effect": lambda g, d: ["dowhy", "effect", g, "--data", d]
    + ["--treatment", "X0", "--outcome", "X1"],
    "dowhy-fit-scm": lambda g, d: ["dowhy", "fit-scm", g, "--data", d],
    "dowhy-root-cause": lambda g, d: ["dowhy", "root-cause", g, "--data", d]
    + ["--target", "X1"],
    "dowhy-validate": lambda g, d: ["dowhy", "validate", g, "--data", d],
    "dowhy-strength": lambda g, d: ["dowhy", "strength", g, "--data", d]
    + ["--target", "X1"],
    "dowhy-drift": lambda g, d: ["dowhy", "drift", g, "--data-old", d]
    + ["--data-new", d, "--target", "X1"],
}


@pytest.mark.parametrize("command", sorted(_DOWNSTREAM))
def test_downstream_commands_refuse_slot_graphs(tmp_path, lag5, command):
    """Commands that read the lag axis as 0..L refuse a gapped --lag-list graph
    rather than fitting slot 2 as lag 2 (the summary says lag 5)."""
    csv, _ = lag5
    assert _discover(tmp_path, csv, "-a", "cdnots", "--lag-list", "1,5").exit_code == 0
    _, outdir = _summary(tmp_path)
    args = _DOWNSTREAM[command](str(outdir / "estimated_graph.npy"), str(csv))
    res = CliRunner().invoke(main, ["-q", "-o", str(tmp_path / "out")] + args)
    assert res.exit_code == 2, res.output
    assert "--lag-list" in res.output and "--max-lag 5" in res.output


def test_contiguous_lag_list_graph_is_not_refused(tmp_path, lag5):
    """--lag-list 1,2 gives slots equal to lags: downstream commands take it."""
    csv, _ = lag5
    assert _discover(tmp_path, csv, "-a", "cdnots", "--lag-list", "1,2").exit_code == 0
    _, outdir = _summary(tmp_path)
    res = CliRunner().invoke(
        main,
        ["-q", "-o", str(tmp_path / "out"), "deconfound"]
        + [str(outdir / "estimated_graph.npy"), "--data", str(csv)],
    )
    assert res.exit_code == 0, res.output


def test_unresolved_links_report_real_lags(tmp_path, monkeypatch):
    """A mark the binary graph does not hold is listed with its real lag, and
    an otherwise empty graph is then not reported as empty (#276)."""
    from causalts.cdnots.result import CdnotsResult

    to_marks = CdnotsResult.to_marks

    def with_conflict(self):
        marks = to_marks(self)
        marks[1, 2, 2] = "x-x"  # slot 2 is lag 5 under --lag-list 1,5
        return marks

    monkeypatch.setattr(CdnotsResult, "to_marks", with_conflict)
    rng = np.random.default_rng(1)
    csv = tmp_path / "noise.csv"
    pd.DataFrame(rng.standard_normal((300, 3)), columns=["X0", "X1", "X2"]).to_csv(
        csv, index=False
    )
    res = _discover(tmp_path, csv, "-a", "cdnots", "--lag-list", "1,5")
    assert res.exit_code == 0, res.output
    summary, _ = _summary(tmp_path)
    assert summary["edges"] == []
    assert summary["unresolved_links"] == [
        {"source": "X1", "target": "X2", "lag": 5, "mark": "x-x"}
    ]
    assert summary["diagnostics"]["n_unresolved"] == 1
    assert summary["diagnostics"]["empty"] is False
