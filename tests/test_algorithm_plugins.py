# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Third-party algorithm plugins: registry, entry points, and CLI dispatch.

The plugin path exists so someone can add an algorithm without editing the
package. Two halves have to work: registering it (in-process decorator, or an
entry point for the installed ``causal-ts`` command), and actually *running* it
from ``discover`` rather than falling through the built-in ``if/elif`` chain
and silently writing no graph.
"""

import warnings

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

import causalts.algorithms as algorithms
from causalts import CausalResult
from causalts.algorithms import list_algorithms, register_algorithm, run_algorithm
from causalts.cli import main

BUILTINS = ("cdnots", "cdnots+", "cedar", "grace", "grace-ss")


class _StubResult(CausalResult):
    def __init__(self, graph, df, var_names):
        self.cg_tig = graph
        self.var_names = list(var_names)
        self._df = df
        self._scm_cache = {}


def _stub_algorithm(df, ci_test=None, max_lag=2, **kwargs):
    """Minimal plugin: one edge at lag 1, so the graph is unmistakably ours."""
    d = df.shape[1]
    graph = np.zeros((d, d, max_lag + 1), dtype=np.int8)
    graph[0, 1, 1] = 1
    return _StubResult(graph, df, list(df.columns))


class _FakeEntryPoint:
    def __init__(self, name, loader):
        self.name = name
        self.value = "stub:stub"
        self._loader = loader

    def load(self):
        return self._loader()


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    arr = rng.standard_normal((120, 4))
    for t in range(1, 120):
        arr[t, 1] += 0.6 * arr[t - 1, 0]
    return pd.DataFrame(arr, columns=[f"X{i}" for i in range(4)])


@pytest.fixture
def csv(tmp_path, data):
    path = tmp_path / "d.csv"
    data.to_csv(path, index=False)
    return str(path)


@pytest.fixture
def registered():
    """Register a plugin via the decorator, then remove it again."""
    register_algorithm("stubalgo")(_stub_algorithm)
    yield "stubalgo"
    algorithms._ALGO_REGISTRY.pop("stubalgo", None)


@pytest.fixture
def entry_points(monkeypatch):
    """Install fake entry points and reset the one-shot load flag."""

    def _install(eps):
        algorithms._ENTRY_POINT_REGISTRY.clear()

        def fake_entry_points(group=None):
            # Other libraries (torch's device backends) also scan entry points;
            # only answer for the algorithm group.
            return list(eps) if group == algorithms.ENTRY_POINT_GROUP else []

        monkeypatch.setattr("importlib.metadata.entry_points", fake_entry_points)
        monkeypatch.setattr(algorithms, "_entry_points_loaded", False)

    yield _install
    algorithms._entry_points_loaded = False
    algorithms._ENTRY_POINT_REGISTRY.clear()
    for name in ("stubalgo", "ep_algo", "boom"):
        algorithms._ALGO_REGISTRY.pop(name, None)


# ── decorator registration ───────────────────────────────────────────────────
def test_decorator_registers_and_runs(registered, data):
    assert registered in list_algorithms()
    res = run_algorithm(registered, df=data, ci_test=None, max_lag=2)
    assert isinstance(res, CausalResult)
    assert res.cg_tig[0, 1, 1] == 1


def test_unknown_algorithm_raises():
    with pytest.raises(ValueError, match="Unknown algorithm"):
        run_algorithm("does-not-exist", df=None, ci_test=None, max_lag=1)


# ── entry-point discovery ────────────────────────────────────────────────────
def test_entry_point_plugin_is_discovered(entry_points, data):
    """An installed distribution reaches the registry with no import by the caller."""
    entry_points([_FakeEntryPoint("ep_algo", lambda: _stub_algorithm)])
    assert "ep_algo" in list_algorithms()
    assert (
        run_algorithm("ep_algo", df=data, ci_test=None, max_lag=2).cg_tig[0, 1, 1] == 1
    )


def test_listing_does_not_load_plugin(entry_points):
    """A plugin's implementation must not be imported just to list its name."""
    loaded = []

    def loader():
        loaded.append(True)
        return _stub_algorithm

    entry_points([_FakeEntryPoint("ep_algo", loader)])
    assert "ep_algo" in list_algorithms()
    assert loaded == []


def test_broken_plugin_warns_and_is_skipped(entry_points, data):
    """One bad third-party package must not make causal-ts unusable."""

    def explode():
        raise ImportError("simulated broken plugin")

    entry_points(
        [
            _FakeEntryPoint("boom", explode),
            _FakeEntryPoint("ep_algo", lambda: _stub_algorithm),
        ]
    )
    names = list_algorithms()
    assert "boom" in names  # listing reads names only, so it cannot fail here
    assert "ep_algo" in names
    assert all(b in names for b in BUILTINS)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="Unknown algorithm"):
            run_algorithm("boom", df=data, ci_test=None, max_lag=2)
    assert any("could not load" in str(w.message) for w in caught)
    assert "boom" not in list_algorithms()


def test_plugin_cannot_shadow_a_builtin(entry_points):
    from causalts.cedar.discovery import run_cedar

    entry_points([_FakeEntryPoint("cedar", lambda: _stub_algorithm)])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        list_algorithms()
    assert any("clashes with a built-in" in str(w.message) for w in caught)
    assert algorithms._ALGO_REGISTRY.get("cedar") is run_cedar


def test_entry_points_scanned_once(entry_points, monkeypatch):
    """Scanning is cached: plain lookups must not re-walk installed metadata."""
    calls = []

    def counting(group=None):
        calls.append(group)
        return []

    monkeypatch.setattr("importlib.metadata.entry_points", counting)
    monkeypatch.setattr(algorithms, "_entry_points_loaded", False)
    list_algorithms()
    list_algorithms()
    list_algorithms()
    assert len(calls) == 1


# ── CLI dispatch (the regression this file exists for) ───────────────────────
@pytest.fixture
def cli_with_plugin(entry_points, monkeypatch):
    """A CLI whose ``--algorithm`` choices include an entry-point plugin.

    ``causalts.cli`` snapshots ``ALGORITHM_CHOICES = list_algorithms()`` at import
    time, so an installed plugin is picked up only because entry points are read
    during that first call. Reloading the module here reproduces a fresh
    interpreter -- which is what the ``causal-ts`` command actually is -- rather
    than pretending a late in-process registration would be visible.
    """
    import importlib

    import causalts.cli as cli_module

    entry_points([_FakeEntryPoint("ep_algo", lambda: _stub_algorithm)])
    reloaded = importlib.reload(cli_module)
    yield reloaded.main, "ep_algo"
    algorithms._entry_points_loaded = False
    algorithms._ALGO_REGISTRY.pop("ep_algo", None)
    algorithms._ENTRY_POINT_REGISTRY.clear()
    importlib.reload(cli_module)  # restore the un-patched choice list


def test_cli_offers_installed_plugin(cli_with_plugin):
    cli_main, name = cli_with_plugin
    result = CliRunner().invoke(cli_main, ["discover", "--help"])
    assert name in result.output


def test_cli_runs_plugin_and_writes_a_graph(cli_with_plugin, csv, tmp_path):
    """discover must not fall through the built-in chain, report success, and
    write summary.json with no graph at all."""
    cli_main, name = cli_with_plugin
    out = tmp_path / "out"
    result = CliRunner().invoke(
        cli_main,
        ["-o", str(out), "-q", "discover", csv, "--algorithm", name, "--max-lag", "2"],
    )
    assert result.exit_code == 0, result.output
    graphs = list(out.glob("*/estimated_graph.npy"))
    assert graphs, "plugin produced no graph (the silent no-op regression)"
    g = np.load(graphs[0])
    assert g[0, 1, 1] == 1
    assert int(g.astype(bool).sum()) == 1


def test_cli_plugin_json_has_edges_and_diagnostics(cli_with_plugin, csv, tmp_path):
    """The generic post-dispatch block must treat a plugin like any built-in."""
    import json

    cli_main, name = cli_with_plugin
    result = CliRunner().invoke(
        cli_main,
        [
            "-o",
            str(tmp_path / "o"),
            "-q",
            "discover",
            csv,
            "--algorithm",
            name,
            "--max-lag",
            "2",
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output[result.output.index("{") :])
    assert payload["n_edges"] == 1
    assert payload["output_files"]["graph"] == "estimated_graph.npy"
    assert payload["edges"] == [
        {"source": "X0", "target": "X1", "lag": 1, "pvalue": None, "mark": "-->"}
    ]
    assert payload["diagnostics"]["n_edges"] == 1


def _raise_marks(self):
    raise NotImplementedError("no marks here")


def _bad_grammar_marks(self):
    marks = CausalResult.to_marks(self)
    marks[marks == "-->"] = "->"
    return marks


@pytest.mark.parametrize(
    "to_marks, warning",
    [
        (_raise_marks, "could not compute edge marks: no marks here"),
        (lambda self: None, "edge marks not saved: dtype object"),
        (lambda self: np.full((2, 2, 1), "-->"), "edge marks not saved: shape"),
        (_bad_grammar_marks, "edge marks not saved: unknown edge mark"),
    ],
    ids=["raises", "none", "wrong-shape", "bad-grammar"],
)
def test_cli_plugin_without_usable_marks_still_runs(
    entry_points, csv, tmp_path, to_marks, warning
):
    """A plugin result with no usable to_marks() gets a warning, not a crash
    or an edge_marks.npy that downstream commands cannot read."""
    out = tmp_path / "o"
    result, payload = _run_marks_plugin(entry_points, csv, out, to_marks)
    assert warning in result.output
    assert "edge_marks" not in payload["output_files"]
    assert not list(out.glob("*/edge_marks.npy"))
    assert payload["edges"] == [
        {"source": "X0", "target": "X1", "lag": 1, "pvalue": None}
    ]


def test_cli_plugin_bytes_marks_are_decoded(entry_points, csv, tmp_path):
    out = tmp_path / "o"
    _, payload = _run_marks_plugin(
        entry_points, csv, out, lambda self: CausalResult.to_marks(self).astype("S3")
    )
    (path,) = out.glob("*/edge_marks.npy")
    assert np.load(path).dtype.kind == "U"
    assert payload["edges"][0]["mark"] == "-->"
    assert "unresolved_links" not in payload
    assert payload["diagnostics"]["empty"] is False


def _run_marks_plugin(entry_points, csv, out, to_marks):
    """Run discover --json on the stub plugin with the given to_marks()."""
    import importlib
    import json

    import causalts.cli as cli_module

    result_cls = type("_MarksResult", (_StubResult,), {"to_marks": to_marks})

    def _algo(df, ci_test=None, max_lag=2, **kwargs):
        res = _stub_algorithm(df, ci_test, max_lag)
        return result_cls(res.cg_tig, df, res.var_names)

    entry_points([_FakeEntryPoint("marks_algo", lambda: _algo)])
    cli_main = importlib.reload(cli_module).main
    try:
        result = CliRunner().invoke(
            cli_main,
            ["-o", str(out), "discover", csv, "-a", "marks_algo", "--json"],
        )
    finally:
        algorithms._entry_points_loaded = False
        algorithms._ALGO_REGISTRY.pop("marks_algo", None)
        algorithms._ENTRY_POINT_REGISTRY.clear()
        importlib.reload(cli_module)
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output[result.output.index('{\n  "algorithm"') :])
    return result, payload


def test_cli_still_rejects_unknown_algorithm(csv, tmp_path):
    result = CliRunner().invoke(
        main,
        ["-o", str(tmp_path), "-q", "discover", csv, "--algorithm", "not-an-algo"],
    )
    assert result.exit_code != 0
    assert "not-an-algo" in result.output


def test_cli_validate_rejects_plugin(cli_with_plugin, csv, tmp_path):
    """--validate must not silently annotate a plugin with CEDAR's persistence.

    The bootstrap re-discovery closure only special-cases cdnots/cdnots+ and
    otherwise falls through to CEDAR -- correct for built-ins, but wrong for a
    plugin, which the else-branch also routes there.
    """
    cli_main, name = cli_with_plugin
    result = CliRunner().invoke(
        cli_main,
        [
            "-o",
            str(tmp_path),
            "-q",
            "discover",
            csv,
            "--algorithm",
            name,
            "--max-lag",
            "2",
            "--validate",
        ],
    )
    assert result.exit_code != 0
    assert "--validate" in result.output
    assert name in result.output
    assert not list(tmp_path.glob("*/estimated_graph.npy"))


@pytest.mark.parametrize("algorithm", ["cdnots", "cedar"])
def test_cli_builtins_unaffected(algorithm, csv, tmp_path):
    """The plugin else-branch must not capture any built-in."""
    out = tmp_path / algorithm.replace("+", "p")
    result = CliRunner().invoke(
        main,
        [
            "-o",
            str(out),
            "-q",
            "discover",
            csv,
            "--algorithm",
            algorithm,
            "--max-lag",
            "2",
        ],
    )
    assert result.exit_code == 0, result.output
    assert list(out.glob("*/estimated_graph.npy"))


# ── discover_df dispatch (Python twin of the CLI) ────────────────────────────
def test_discover_df_runs_registered_plugin(data):
    """discover_df runs the plugins that its own CLI runs."""
    from causalts.inspection import discover_df

    received = {}

    @register_algorithm("toy_df_plugin")
    def _toy(df, ci_test=None, max_lag=2, **kwargs):
        received["ci_test"] = ci_test
        received["max_lag"] = max_lag
        received["kwargs"] = kwargs
        return _StubResult(
            np.zeros((df.shape[1], df.shape[1], max_lag + 1)), df, df.columns
        )

    try:
        result = discover_df(data, "toy_df_plugin", max_lag=2, marker="forwarded")
    finally:
        algorithms._ALGO_REGISTRY.pop("toy_df_plugin", None)

    assert isinstance(result, CausalResult)
    assert result.cg_tig.shape == (data.shape[1], data.shape[1], 3)
    assert received["ci_test"] is not None
    assert received["max_lag"] == 2
    assert received["kwargs"] == {"marker": "forwarded"}


def test_discover_df_plugin_rejects_unused_options(data):
    """include_C / c_preset / alpha would be dropped, so they raise instead."""
    from causalts.inspection import discover_df

    @register_algorithm("toy_df_plugin_opts")
    def _toy(df, ci_test=None, max_lag=2, **kwargs):
        return _StubResult(
            np.zeros((df.shape[1], df.shape[1], max_lag + 1)), df, df.columns
        )

    try:
        with pytest.raises(ValueError, match="include_C, alpha are not passed"):
            discover_df(data, "toy_df_plugin_opts", include_C=True, alpha=0.01)
    finally:
        algorithms._ALGO_REGISTRY.pop("toy_df_plugin_opts", None)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))


def _stub_with_c_row(df, ci_test=None, max_lag=2, **kwargs):
    """A plugin whose graph has one C row past the data columns (unnamed)."""
    d = df.shape[1]
    graph = np.zeros((d + 1, d + 1, max_lag + 1), dtype=np.int8)
    graph[d, 0, 0] = 1
    return _StubResult(graph, df, list(df.columns))


def test_cli_report_for_plugin_with_unnamed_c_rows(entry_points, csv, tmp_path):
    import importlib

    import causalts.cli as cli_module

    entry_points([_FakeEntryPoint("ep_c_algo", lambda: _stub_with_c_row)])
    cli = importlib.reload(cli_module)
    try:
        report = tmp_path / "r.html"
        result = CliRunner().invoke(
            cli.main,
            [
                "-o",
                str(tmp_path / "o"),
                "-q",
                "discover",
                csv,
                "--algorithm",
                "ep_c_algo",
                "--max-lag",
                "2",
                "--report",
                str(report),
            ],
        )
        assert result.exit_code == 0, result.output
        assert report.exists(), result.output
        import json

        summary = json.loads(next((tmp_path / "o").glob("*/summary.json")).read_text())
        labels = set(summary["c_node_labels"])
        c_edges = [e for e in summary["edges"] if e.get("c_node")]
        assert c_edges and all(e["source"] in labels for e in c_edges)
    finally:
        algorithms._entry_points_loaded = False
        algorithms._ALGO_REGISTRY.pop("ep_c_algo", None)
        algorithms._ENTRY_POINT_REGISTRY.clear()
        importlib.reload(cli_module)


def _stub_weighted(df, ci_test=None, max_lag=2, dtype=float, **kwargs):
    """A plugin whose cg_tig holds weights and NaN rather than 0/1."""
    d = df.shape[1]
    graph = np.zeros((d, d, max_lag + 1), dtype=dtype)
    graph[0, 1, 1] = 0.7
    graph[2, 3, 1] = np.nan
    return _StubResult(graph, df, list(df.columns))


@pytest.mark.parametrize("dtype", [float, object, complex])
def test_cli_report_for_plugin_with_weighted_graph(entry_points, csv, tmp_path, dtype):
    import functools
    import importlib

    import causalts.cli as cli_module

    algo = functools.partial(_stub_weighted, dtype=dtype)
    entry_points([_FakeEntryPoint("ep_w_algo", lambda: algo)])
    cli = importlib.reload(cli_module)
    try:
        report = tmp_path / "r.html"
        result = CliRunner().invoke(
            cli.main,
            [
                "-o",
                str(tmp_path / "o"),
                "-q",
                "discover",
                csv,
                "--algorithm",
                "ep_w_algo",
                "--max-lag",
                "2",
                "--report",
                str(report),
            ],
        )
        assert result.exit_code == 0, result.output
        assert report.exists(), result.output
        import json

        summary = json.loads(next((tmp_path / "o").glob("*/summary.json")).read_text())
        cells = {(e["source"], e["target"], e["lag"]) for e in summary["edges"]}
        assert cells == {("X0", "X1", 1)}  # the 0.7 weight; the NaN cell is no edge
        assert summary["n_edges"] == summary["diagnostics"]["n_edges"] == 1
        saved = next((tmp_path / "o").glob("*/estimated_graph.npy"))
        assert np.load(saved, allow_pickle=False).dtype.kind in "fc"
        html = report.read_text(encoding="utf-8")
        assert "X2" not in html.split("Edge table")[-1].split("</table>")[0]
    finally:
        algorithms._entry_points_loaded = False
        algorithms._ALGO_REGISTRY.pop("ep_w_algo", None)
        algorithms._ENTRY_POINT_REGISTRY.clear()
        importlib.reload(cli_module)


@pytest.mark.parametrize("dtype", [float, object, complex])
def test_to_marks_reads_nan_and_weights_like_the_cli(data, dtype):
    res = _stub_weighted(data, dtype=dtype)
    marks = res.to_marks()
    assert marks[0, 1, 1] == "-->" and marks[2, 3, 1] == ""


@pytest.mark.parametrize("dtype", [float, object, complex])
def test_plot_draws_the_same_edges_as_to_marks(data, dtype):
    import matplotlib

    matplotlib.use("Agg")
    from causalts.plotting import _core

    seen = {}
    real = _core.plot_graph

    def spy(graph, *a, **k):
        seen["graph"] = graph
        return real(graph, *a, **k)

    res = _stub_weighted(data, dtype=dtype)
    _core.plot_graph = spy
    try:
        res.plot()
    finally:
        _core.plot_graph = real
    g = np.asarray(seen["graph"])
    assert g[0, 1, 1] and not g[2, 3, 1]


@pytest.mark.parametrize("dtype", [float, object, complex])
@pytest.mark.parametrize("undirected", ["drop", "bidirected"])
def test_to_binary_drops_nan_cells(data, undirected, dtype):
    res = _stub_weighted(data, dtype=dtype)
    g = res.to_binary(undirected=undirected)
    assert g[0, 1, 1] and not g[2, 3, 1]
    assert set(np.unique(g).tolist()) <= {0, 1}
