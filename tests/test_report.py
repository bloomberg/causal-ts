# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""One-file HTML report: ``causalts.report`` and ``CausalResult.report``."""

import base64
import json
import re
from html.parser import HTMLParser

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from causalts.cli import main
from causalts.report import report_edges, write_report
from causalts.result import CausalResult

_VOID = {"meta", "img", "br", "hr", "link", "input"}


class _Checker(HTMLParser):
    """Collects table rows and image sources and checks that tags balance."""

    def __init__(self):
        super().__init__()
        self.stack, self.errors, self.imgs = [], [], []
        self.rows, self._row, self._cell = [], None, None
        self.title = ""
        self._in_title = False

    def handle_starttag(self, tag, attrs):
        if tag == "img":
            self.imgs.append(dict(attrs).get("src", ""))
        if tag == "tr":
            self._row = []
        if tag in ("td", "th"):
            self._cell = ""
        if tag == "title":
            self._in_title = True
        if tag not in _VOID:
            self.stack.append(tag)

    def handle_endtag(self, tag):
        if not self.stack or self.stack[-1] != tag:
            self.errors.append(f"unbalanced </{tag}> (open: {self.stack[-3:]})")
        else:
            self.stack.pop()
        if tag in ("td", "th") and self._row is not None:
            self._row.append(self._cell)
            self._cell = None
        if tag == "tr":
            self.rows.append(self._row)
            self._row = None
        if tag == "title":
            self._in_title = False

    def handle_data(self, data):
        if self._cell is not None:
            self._cell += data
        if self._in_title:
            self.title += data


def _parse(path):
    text = open(path, encoding="utf-8").read()
    assert text.startswith("<!DOCTYPE html>")
    p = _Checker()
    p.feed(text)
    p.close()
    assert not p.errors, p.errors
    assert not p.stack, p.stack
    return text, p


def _edge_rows(p):
    """The edge-table rows as (source, target, lag, mark, p-value) tuples."""
    start = next(k for k, r in enumerate(p.rows) if r[:3] == ["#", "source", "target"])
    out = []
    for r in p.rows[start + 1 :]:
        if len(r) != 6 or not r[0].isdigit():
            break
        out.append(tuple(r[1:]))
    return out


def _assert_png(src):
    assert src.startswith("data:image/png;base64,")
    raw = base64.b64decode(src.split(",", 1)[1])
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"


class _Result(CausalResult):
    def __init__(self, cg_tig, var_names, pvalue_matrix=None, df=None, alpha=0.05):
        self.cg_tig = cg_tig
        self.var_names = var_names
        self.pvalue_matrix = pvalue_matrix
        self.graph_marks = None
        self._df = df
        self.alpha = alpha


_NAMES = ["a<b", "c&d", "plain"]


def _toy():
    g = np.zeros((3, 3, 2), dtype=int)
    g[0, 1, 1] = 1  # a<b(t-1) -> c&d
    g[1, 2, 0] = g[2, 1, 0] = 1  # c&d o-o plain
    g[2, 2, 1] = 1  # plain(t-1) -> plain
    pv = np.full((3, 3, 2), 0.6)
    pv[0, 1, 1] = 1e-8
    pv[1, 2, 0] = 2e-3
    pv[2, 1, 0] = 3e-3
    pv[2, 2, 1] = 0.01
    pv[0, 0, 0] = pv[1, 1, 0] = pv[2, 2, 0] = np.nan
    return g, pv


def _df(n=120):
    rng = np.random.default_rng(0)
    return pd.DataFrame(rng.standard_normal((n, 3)), columns=_NAMES)


def test_report_edges_one_row_per_adjacency():
    g, pv = _toy()
    rows = report_edges(g, _NAMES, pv)
    assert [(r["source"], r["target"], r["lag"], r["mark"]) for r in rows] == [
        ("c&d", "plain", 0, "o-o"),
        ("a<b", "c&d", 1, "-->"),
        ("plain", "plain", 1, "-->"),
    ]
    assert rows[0]["pvalue"] == pytest.approx(2e-3)
    assert rows[1]["pvalue"] == pytest.approx(1e-8)


def test_report_edges_marks():
    m = np.full((2, 2, 2), "", dtype="<U3")
    m[0, 1, 0], m[1, 0, 0] = "-->", "<--"  # listed once, from the cause
    m[1, 0, 1] = "o->"
    rows = report_edges(m, ["u", "v"])
    assert [(r["source"], r["target"], r["lag"], r["mark"]) for r in rows] == [
        ("u", "v", 0, "-->"),
        ("v", "u", 1, "o->"),
    ]
    assert all(r["pvalue"] is None for r in rows)
    # A lag-0 '<--' alone is listed from its other end.
    m2 = np.full((2, 2, 1), "", dtype="<U3")
    m2[1, 0, 0], m2[0, 1, 0] = "-->", "<--"
    assert [(r["source"], r["target"]) for r in report_edges(m2, ["u", "v"])] == [
        ("v", "u")
    ]


def test_result_report_with_df(tmp_path):
    g, pv = _toy()
    res = _Result(g, _NAMES, pv, df=_df())
    out = res.report(tmp_path / "r.html", df=_df(), title="Toy <run> & co")
    assert out == str(tmp_path / "r.html")
    text, p = _parse(out)
    assert p.title == "Toy <run> & co"
    assert "<title>Toy &lt;run&gt; &amp; co</title>" in text
    # Edge rows, names escaped in the source and read back intact.
    assert _edge_rows(p) == [
        ("c&d", "plain", "0", "o-o", "0.0020"),
        ("a<b", "c&d", "1", "-->", "1.00e-08"),
        ("plain", "plain", "1", "-->", "0.0100"),
    ]
    assert "<td>a&lt;b</td>" in text and "<td>c&amp;d</td>" in text
    assert "<td>a<b</td>" not in text and "<td>c&d</td>" not in text
    # Graph figure and p-value histogram, embedded.
    assert len(p.imgs) == 2
    for src in p.imgs:
        _assert_png(src)
    assert "P-value diagnostics" in text
    # Settings and data health.
    settings = {r[0]: r[1] for r in p.rows if len(r) == 2}
    assert settings["alpha"] == "0.05"
    assert settings["max_lag"] == "1"
    assert settings["CI test"] == "not recorded"
    assert settings["Rows"] == "120"
    assert "Data health" in text
    # Self-contained: no external resources.
    assert not re.search(r"(src|href)=['\"](https?:|//)", text)
    assert "<script" not in text and "<link" not in text


def test_result_report_without_df_or_pvalues(tmp_path):
    g, _ = _toy()
    res = _Result(g, _NAMES)
    out = res.report(
        str(tmp_path / "r.html"), settings={"ci_test": "parcorr", "alpha": 0.01}
    )
    text, p = _parse(out)
    assert "Data health" not in text
    assert "P-value diagnostics" not in text
    assert len(p.imgs) == 1
    _assert_png(p.imgs[0])
    assert [r[4] for r in _edge_rows(p)] == ["—"] * 3
    settings = {r[0]: r[1] for r in p.rows if len(r) == 2}
    assert settings["CI test"] == "parcorr"
    assert settings["alpha"] == "0.01"
    assert settings["Algorithm"] == "not recorded"  # no algorithm or method


def test_write_report_empty_graph_and_untested(tmp_path):
    g = np.zeros((2, 2, 2), dtype=int)
    pv = np.full((2, 2, 2), np.nan)
    out = write_report(tmp_path / "e.html", g, ["x", "y"], pvalue_matrix=pv)
    text, p = _parse(out)
    assert "The graph has no edges." in text
    assert "No finite p-values were recorded." in text
    assert len(p.imgs) == 1


def test_write_report_rejects_2d(tmp_path):
    with pytest.raises(ValueError, match="3-D"):
        write_report(tmp_path / "x.html", np.zeros((2, 2)), ["x", "y"])


def test_write_report_c_node_labels(tmp_path):
    g = np.zeros((3, 3, 2), dtype=int)
    g[2, 0, 0] = 1  # C -> x
    out = write_report(tmp_path / "c.html", g, ["x", "y"], c_nodes=[2])
    _, p = _parse(out)
    assert _edge_rows(p) == [("C", "x", "0", "-->", "—")]


def test_cdnots_result_report(tmp_path):
    from causalts.cdnots.phase3_utils import run_cdnots
    from causalts.ci_tests import create_ci_test

    rng = np.random.default_rng(1)
    x = np.zeros((200, 3))
    for t in range(1, 200):
        x[t, 0] = 0.6 * x[t - 1, 0] + rng.standard_normal()
        x[t, 1] = 0.8 * x[t - 1, 0] + rng.standard_normal()
        x[t, 2] = rng.standard_normal()
    df = pd.DataFrame(x, columns=_NAMES)
    res = run_cdnots(
        df=df,
        indep_test=create_ci_test("parcorr", df.values),
        num_lags=1,
        alpha=0.05,
        include_C=False,
        return_pvals=True,
        verbose=False,
        show_progress=False,
    )
    text, p = _parse(res.report(tmp_path / "cd.html", df=df))
    rows = _edge_rows(p)
    assert ("a<b", "c&d", "1", "-->") in [r[:4] for r in rows]
    assert len(p.imgs) == 2
    settings = {r[0]: r[1] for r in p.rows if len(r) == 2}
    assert settings["Algorithm"] == "cdnots"


def test_cli_discover_report(tmp_path):
    df = _df(150)
    csv = tmp_path / "data.csv"
    df.to_csv(csv, index=False)
    report = tmp_path / "out.html"
    res = CliRunner().invoke(
        main,
        [
            "-o",
            str(tmp_path),
            "-q",
            "discover",
            str(csv),
            "--algorithm",
            "cdnots",
            "--ci-test",
            "parcorr",
            "--max-lag",
            "1",
            "--pvalues",
            "--no-plot",
            "--report",
            str(report),
        ],
    )
    assert res.exit_code == 0, res.output
    text, p = _parse(report)
    assert p.title == "Causal discovery report: data.csv"
    settings = {r[0]: r[1] for r in p.rows if len(r) == 2}
    assert settings["Algorithm"] == "cdnots"
    assert settings["CI test"] == "parcorr"
    assert "Data health" in text and "P-value diagnostics" in text
    assert len(p.imgs) == 2
    (summary,) = tmp_path.glob("discover_*/summary.json")
    assert json.loads(summary.read_text())["output_files"]["report"] == str(report)


def _lag0_pair_df(n=200):
    rng = np.random.default_rng(3)
    a = rng.standard_normal(n)
    return pd.DataFrame(
        {"a": a, "b": a + 0.5 * rng.standard_normal(n), "c": rng.standard_normal(n)}
    )


def _lagged_df(n=200):
    rng = np.random.default_rng(1)
    x = np.zeros((n, 3))
    for t in range(1, n):
        x[t, 0] = 0.6 * x[t - 1, 0] + rng.standard_normal()
        x[t, 1] = 0.8 * x[t - 1, 0] + rng.standard_normal()
        x[t, 2] = rng.standard_normal()
    return pd.DataFrame(x, columns=["x", "y", "z"])


def _discover(tmp_path, csv, *args):
    report = tmp_path / "out.html"
    res = CliRunner().invoke(
        main,
        ["-o", str(tmp_path), "-q", "discover", str(csv), "--max-lag", "1"]
        + list(args)
        + ["--no-plot", "--report", str(report)],
    )
    assert res.exit_code == 0, res.output
    return _parse(report)


def test_cdnots_plus_report_keeps_unoriented_lag0_pair(tmp_path, monkeypatch):
    import causalts.plotting._core as core
    from causalts.cdnots.phase3_utils import run_cdnots_plus
    from causalts.ci_tests import create_ci_test

    df = _lag0_pair_df()
    res = run_cdnots_plus(
        df=df,
        indep_test=create_ci_test("parcorr", df.values),
        num_lags=1,
        include_C=False,
        verbose=False,
        show_progress=False,
    )
    assert res.algorithm == "cdnots+"
    assert not res.cg_tig.any()  # CDNOTS+ drops the o-o pair from cg_tig
    drawn, real_plot_graph = [], core.plot_graph

    def spy(graph, **kwargs):
        drawn.append(np.asarray(graph))
        return real_plot_graph(graph=graph, **kwargs)

    monkeypatch.setattr(core, "plot_graph", spy)
    _, p = _parse(res.report(tmp_path / "api.html"))
    # The figure is drawn from the same marks as the edge table.
    assert len(drawn) == 1 and drawn[0][0, 1, 0] == "o-o"
    settings = {r[0]: r[1] for r in p.rows if len(r) == 2}
    assert settings["Algorithm"] == "cdnots+"
    assert [r[:4] for r in _edge_rows(p)] == [("a", "b", "0", "o-o")]

    csv = tmp_path / "data.csv"
    df.to_csv(csv, index=False)
    text, p = _discover(tmp_path, csv, "--algorithm", "cdnots+", "--ci-test", "parcorr")
    assert "The graph has no edges." not in text
    assert [r[:4] for r in _edge_rows(p)] == [("a", "b", "0", "o-o")]


def test_reap_report_label_and_pvalues(tmp_path):
    from causalts.grace.runners import run_reap

    df = _lagged_df()
    res = run_reap(df, 1, verbose=False)
    assert (res.algorithm, res.shrink_alpha) == ("reap", 0.001)
    text, p = _parse(res.report(tmp_path / "api.html"))
    settings = {r[0]: r[1] for r in p.rows if len(r) == 2}
    assert settings["Algorithm"] == "reap"
    assert settings["shrink_alpha"] == "0.001"
    rows = _edge_rows(p)
    xy = [r for r in rows if r[:4] == ("x", "y", "1", "-->")]
    assert xy and xy[0][4] != "—"
    assert "P-value diagnostics" in text and len(p.imgs) == 2

    csv = tmp_path / "data.csv"
    df.to_csv(csv, index=False)
    text, p = _discover(tmp_path, csv, "--algorithm", "reap")
    settings = {r[0]: r[1] for r in p.rows if len(r) == 2}
    assert settings["shrink_alpha"] == "0.001"
    assert [r for r in _edge_rows(p) if r[:4] == ("x", "y", "1", "-->")][0][4] != "—"
    assert "P-value diagnostics" in text and len(p.imgs) == 2


def test_pvalue_source():
    from causalts.report import _pvalue_source

    class _Grace(CausalResult):
        def __init__(self):
            self.cg_tig = np.zeros((2, 2, 2), dtype=int)
            self.edge_pvalue = np.ones((2, 2, 2))
            self.edge_pvalue[0, 1, 1] = 1e-4
            self.shrink_alpha = 0.001

    pv, line = _pvalue_source(_Grace())
    assert line == 0.001
    assert np.isnan(pv[:, :, 0]).all() and pv[0, 1, 1] == 1e-4

    # Cells outside searched_mask were never tested: NaN, not 1.0.
    g = _Grace()
    g.searched_mask = np.zeros((2, 2, 2), dtype=bool)
    g.searched_mask[0, 1, 1] = g.searched_mask[1, 0, 1] = True
    pv, _ = _pvalue_source(g)
    assert pv[0, 1, 1] == 1e-4 and pv[1, 0, 1] == 1.0
    assert np.isnan(pv[0, 0, 1]) and np.isnan(pv[1, 1, 1])

    class _Cedar(CausalResult):
        def __init__(self):
            self.cg_tig = np.zeros((2, 2, 2), dtype=int)
            self.pvalue_matrix = np.full((2, 2, 2), 0.5)
            self.alpha_cond1 = 0.001

    assert _pvalue_source(_Cedar())[1] == 0.001
    assert _pvalue_source(_Result(*_toy()[:1], _NAMES)) == (None, 0.05)


def test_cedar_report_shows_its_thresholds(tmp_path):
    csv = tmp_path / "data.csv"
    _lagged_df().to_csv(csv, index=False)
    _, p = _discover(
        tmp_path,
        csv,
        "--algorithm",
        "cedar",
        "--ci-test",
        "parcorr",
        "--pvalues",
        "--alpha-cond1",
        "0.001",
        "--alpha-cond2",
        "0.1",
    )
    settings = {r[0]: r[1] for r in p.rows if len(r) == 2}
    assert settings["alpha"].startswith("not used")
    assert settings["alpha_cond1"] == "0.001"
    assert settings["alpha_cond2"] == "0.1"


def test_pvalue_figure_axis_covers_threshold():
    from causalts.report import _pvalue_figure

    pv = np.full((2, 2, 2), 0.5)
    pv[0, 1, 1] = 2e-3  # every p-value above the threshold
    marks = np.full((2, 2, 2), "", dtype="<U3")
    fig = _pvalue_figure(pv, marks, alpha=1e-4)
    assert fig.axes[0].get_xlim()[0] <= 1e-4


def test_cli_report_missing_directory_fails_before_discovery(tmp_path):
    csv = tmp_path / "data.csv"
    _lagged_df().to_csv(csv, index=False)
    out = tmp_path / "out"
    res = CliRunner().invoke(
        main,
        ["-o", str(out), "-q", "discover", str(csv), "--max-lag", "1"]
        + ["--no-plot", "--report", str(tmp_path / "nope" / "r.html")],
    )
    assert res.exit_code == 2
    assert "does not exist" in res.output
    # discover writes into out/discover_<algo>_<ts>/; no run folder means it never ran
    assert not out.exists() or not list(out.glob("discover_*"))


def test_report_edges_dedupes_any_lag0_pair():
    m = np.full((3, 3, 1), "", dtype="<U3")
    m[0, 1, 0], m[1, 0, 0] = "o-x", "x-o"
    m[2, 1, 0], m[1, 2, 0] = "---", "---"
    m[0, 2, 0] = "<-o"  # alone: read from its other end
    rows = report_edges(m, ["a", "b", "c"])
    assert [(r["source"], r["target"], r["mark"]) for r in rows] == [
        ("a", "b", "o-x"),
        ("b", "c", "---"),
        ("c", "a", "o->"),
    ]


def test_tigramite_alpha_read_from_info(tmp_path):
    from causalts.report import _pvalue_source

    class _Tig(CausalResult):
        def __init__(self, info):
            g, pv = _toy()
            self.cg_tig, self.var_names, self.graph_marks = g, _NAMES, None
            self.p_matrix, self.info = pv, info

    assert _pvalue_source(_Tig({"alpha_level": 0.01, "pc_alpha": 0.2}))[1] == 0.01
    assert _pvalue_source(_Tig({"pc_alpha": 0.2}))[1] == 0.2
    _, p = _parse(_Tig({"pc_alpha": 0.2}).report(tmp_path / "t.html"))
    assert {r[0]: r[1] for r in p.rows if len(r) == 2}["alpha"] == "0.2"


def test_settings_override_moves_threshold(tmp_path, monkeypatch):
    import causalts.report as rep

    seen = []
    orig = rep._pvalue_figure
    monkeypatch.setattr(
        rep, "_pvalue_figure", lambda pv, m, a: seen.append(a) or orig(pv, m, a)
    )
    g, pv = _toy()
    _Result(g, _NAMES, pv, alpha=0.05).report(
        tmp_path / "r.html", settings={"alpha": 0.01}
    )
    assert seen == [0.01]


def test_report_plot_uses_resolved_c_labels(tmp_path, monkeypatch):
    g = np.zeros((3, 3, 2), dtype=int)
    g[2, 0, 0] = 1
    res = _Result(g, ["x", "C_lin"])
    res.c_node_names = ["C_lin"]
    seen = {}
    orig = CausalResult.plot

    def _plot(self, *a, **kw):
        seen.update(kw)
        return orig(self, *a, **kw)

    monkeypatch.setattr(_Result, "plot", _plot)
    _, p = _parse(res.report(tmp_path / "c.html"))
    # Labelled as plot_interactive labels them (a clash gets _2, _3, ...).
    assert seen["var_names"] == ["x", "C_lin", "C_lin_2"]
    assert _edge_rows(p)[0][:2] == ("C_lin_2", "x")


def test_failing_plot_falls_back_to_the_table_marks(tmp_path, monkeypatch):
    calls = []

    def _plot(self, *a, **kw):
        calls.append(kw)
        raise TypeError("inside the plotting code")

    monkeypatch.setattr(_Result, "plot", _plot)
    g, pv = _toy()
    _, p = _parse(_Result(g, _NAMES, pv).report(tmp_path / "f.html"))
    assert len(calls) == 1 and calls[0]["undirected"] == "keep"
    assert len(p.imgs) == 2  # write_report drew the graph from the marks
    assert ("c&d", "plain", "0", "o-o") in [r[:4] for r in _edge_rows(p)]


@pytest.mark.parametrize("algorithm", ["pcmciplus", "lpcmci", "pcmci"])
def test_real_tigramite_result_reports_its_alpha(tmp_path, algorithm):
    pytest.importorskip("tigramite")
    from causalts.report import _pvalue_source
    from causalts.tigramite_result import run_tigramite_algorithm

    res = run_tigramite_algorithm(algorithm, _lagged_df(150), 1, alpha=0.0123)
    assert _pvalue_source(res)[1] == 0.0123
    _, p = _parse(res.report(tmp_path / "t.html"))
    assert {r[0]: r[1] for r in p.rows if len(r) == 2}["alpha"] == "0.0123"


def test_cli_report_failure_keeps_summary(tmp_path, monkeypatch):
    import causalts.cli as cli_module

    def _boom(*a, **k):
        raise RuntimeError("boom")

    monkeypatch.setattr(cli_module, "_write_discover_report", _boom)
    csv = tmp_path / "data.csv"
    _lagged_df().to_csv(csv, index=False)
    res = CliRunner().invoke(
        main,
        ["-o", str(tmp_path), "discover", str(csv), "--max-lag", "1"]
        + ["--algorithm", "cdnots", "--ci-test", "parcorr", "--no-plot"]
        + ["--report", str(tmp_path / "out.html")],
    )
    assert res.exit_code == 0, res.output
    assert "could not write the HTML report: boom" in res.output
    (summary,) = tmp_path.glob("discover_*/summary.json")
    assert "report" not in json.loads(summary.read_text())["output_files"]


def test_cli_report_data_health_describes_input_before_var_em(tmp_path):
    df = _lagged_df()
    df.iloc[10:30, 1] = np.nan
    csv = tmp_path / "data.csv"
    df.to_csv(csv, index=False)
    _, p = _discover(tmp_path, csv, "--algorithm", "lasso-var", "--impute", "var_em")
    settings = {r[0]: r[1] for r in p.rows if len(r) == 2}
    assert settings["impute"] == "var_em"
    assert settings["Missing values by column"] == "y: 10.0%"


def test_pcmciplus_report_records_selected_pc_alpha(tmp_path):
    pytest.importorskip("tigramite")
    from causalts.report import _pvalue_source
    from causalts.tigramite_discovery import run_pcmciplus

    res = run_pcmciplus(
        _lagged_df(),
        ci_test="parcorr",
        tau_max=1,
        pc_alpha=[0.01, 0.2],
        return_result=True,
    )
    # tigramite picks one candidate; the report shows it, not the list
    assert res.info["pc_alpha"] in (0.01, 0.2)
    assert res.info["pc_alpha_candidates"] == [0.01, 0.2]
    _, p = _parse(res.report(tmp_path / "t.html"))
    settings = {r[0]: r[1] for r in p.rows if len(r) == 2}
    assert float(settings["alpha"]) == res.info["pc_alpha"]
    assert _pvalue_source(res)[1] == res.info["pc_alpha"]  # histogram line drawn


def test_tigramite_unsearched_cells_left_out_of_pvalues(tmp_path):
    pytest.importorskip("tigramite")
    from causalts.report import _pvalue_source
    from causalts.tigramite_result import run_tigramite_algorithm

    df = _lagged_df(150)[["x", "y"]]
    res = run_tigramite_algorithm(
        "pcmci", df, 1, alpha=0.05, link_assumptions={0: {}, 1: {}}
    )
    # cells outside the search domain hold NaN (tigramite itself writes 1.0)
    assert not res.searched_mask.any() and np.isnan(res.p_matrix).all()
    assert np.isnan(_pvalue_source(res)[0]).all()
    html, p = _parse(res.report(tmp_path / "t.html"))
    assert len(p.imgs) == 1  # the graph only, no histogram of untested cells
    assert "No finite p-values were recorded." in html


def test_cli_tigramite_report_leaves_out_unsearched_cells(tmp_path, monkeypatch):
    pytest.importorskip("tigramite")
    import causalts.tigramite_result as tr

    orig = tr.run_tigramite_algorithm

    def _run(*a, **kw):
        return orig(*a, link_assumptions={0: {}, 1: {}}, **kw)

    monkeypatch.setattr(tr, "run_tigramite_algorithm", _run)
    csv = tmp_path / "data.csv"
    _lagged_df(150)[["x", "y"]].to_csv(csv, index=False)
    html, p = _discover(
        tmp_path, csv, "--algorithm", "pcmci", "--ci-test", "parcorr", "--pvalues"
    )
    (pv_file,) = tmp_path.glob("discover_*/pvalues.npy")
    assert np.isnan(np.load(pv_file)).all()  # NaN outside the search domain
    assert len(p.imgs) == 1
    assert "No finite p-values were recorded." in html


def test_cedar_placeholder_pvalues_read_as_untested():
    from causalts.report import _cedar_pvalues, _pvalue_source

    class _Cedar(CausalResult):
        def __init__(self):
            self.cg_tig = np.zeros((2, 2, 2), dtype=int)
            self.cg_tig[0, 1, 1] = 1
            self.pvalue_matrix = np.ones((2, 2, 2))
            self.pvalue_matrix[0, 1, 1] = 1e-4  # a kept edge
            self.pvalue_matrix[1, 0, 1] = 0.3  # removed by MCI pruning
            self.alpha_cond1 = 0.001

    c = _Cedar()
    pv, line = _pvalue_source(c)
    assert line == 0.001
    assert pv[0, 1, 1] == 1e-4 and pv[1, 0, 1] == 0.3
    assert np.isnan(pv[:, :, 0]).all() and np.isnan(pv[0, 0, 1])
    assert np.all(c.pvalue_matrix[:, :, 0] == 1.0)  # the result is not changed

    # outside searched_mask: NaN even with a real value
    c.searched_mask = np.ones((2, 2, 2), dtype=bool)
    c.searched_mask[1, 0, 1] = False
    assert np.isnan(_pvalue_source(c)[0][1, 0, 1])

    marks = np.full((2, 2, 2), "", dtype="<U3")
    marks[0, 1, 1] = "-->"
    pv = _cedar_pvalues(np.ones((2, 2, 2)), marks)
    assert pv[0, 1, 1] == 1.0 and np.isnan(pv).sum() == 7

    # a lag-0 edge 1 -> 0: its p-value sits in [1, 0, 0]; the 1.0 placeholder in
    # the [0, 1, 0] cell, which edge_marks.npy holds as "<--", is not a test
    marks[1, 0, 0], marks[0, 1, 0] = "-->", "<--"
    raw = np.ones((2, 2, 2))
    raw[1, 0, 0] = 1e-9
    pv = _cedar_pvalues(raw, marks)
    assert pv[1, 0, 0] == 1e-9 and np.isnan(pv[0, 1, 0])


def test_cli_cedar_report_leaves_out_placeholder_pvalues(tmp_path):
    rng = np.random.default_rng(0)
    csv = tmp_path / "data.csv"
    pd.DataFrame(rng.standard_normal((150, 2)), columns=["x", "y"]).to_csv(
        csv, index=False
    )
    html, p = _discover(
        tmp_path,
        csv,
        "--algorithm",
        "cedar",
        "--ci-test",
        "parcorr",
        "--pvalues",
        "--alpha-cond1",
        "1e-12",
    )
    (pv_file,) = tmp_path.glob("discover_*/pvalues.npy")
    saved = np.load(pv_file)
    assert np.all(saved[np.isfinite(saved)] == 1.0)  # CEDAR's placeholders
    assert len(p.imgs) == 1  # the graph only, no bar of placeholders at 1.0
    assert "No finite p-values were recorded." in html


def _independent_df(n=300):
    rng = np.random.default_rng(0)
    return pd.DataFrame(rng.standard_normal((n, 3)), columns=["a", "b", "c"])


def test_reap_grow_only_cells_left_out_of_pvalues(tmp_path):
    from causalts.grace.runners import run_reap
    from causalts.report import _pvalue_source

    res = run_reap(
        _independent_df(),
        1,
        verbose=False,
        candidate_graph=np.zeros((3, 3, 2), dtype=int),
        grow_rounds=1,
    )
    # grow tested the lagged pairs but added none: searched, never shrunk, 1.0
    assert res.searched_mask[:, :, 1].all() and not res.skeleton.any()
    assert np.all(res.edge_pvalue[:, :, 1] == 1.0)
    assert np.isnan(_pvalue_source(res)[0]).all()
    html, p = _parse(res.report(tmp_path / "r.html"))
    assert len(p.imgs) == 1
    assert "No finite p-values were recorded." in html


def test_cli_reap_report_leaves_out_grow_only_cells(tmp_path, monkeypatch):
    import causalts.grace as grace

    orig = grace.run_cdnots_gated

    def _run(*a, **kw):
        return orig(*a, skeleton=np.zeros((3, 3, 2), dtype=int), **kw)

    monkeypatch.setattr(grace, "run_cdnots_gated", _run)
    csv = tmp_path / "data.csv"
    _independent_df().to_csv(csv, index=False)
    html, p = _discover(tmp_path, csv, "--algorithm", "reap", "--grow-rounds", "1")
    (pv_file,) = tmp_path.glob("discover_*/edge_pvalue.npy")
    assert np.all(np.load(pv_file)[:, :, 1] == 1.0)  # saved as REAP wrote it
    assert len(p.imgs) == 1
    assert "No finite p-values were recorded." in html


# --- histogram, real runs, markup, interactive viewer -----------------------


def _legend_counts(fig):
    texts = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
    return [int(re.search(r"n=(\d+)", t).group(1)) for t in texts]


def test_pvalue_histogram_counts_each_lag0_pair_once():
    from causalts.report import _as_marks, _pvalue_figure

    g, pv = _toy()
    fig = _pvalue_figure(pv, _as_marks(g), alpha=0.05)
    # 3 lag-0 pairs (one kept, c&d o-o plain) + 9 lag-1 cells (two kept).
    assert _legend_counts(fig) == [9, 3]  # [no edge kept, edge kept]
    # A pair whose p-value sits only in its i > j cell is still counted once.
    pv2 = pv.copy()
    pv2[1, 2, 0] = np.nan
    assert _legend_counts(_pvalue_figure(pv2, _as_marks(g), alpha=0.05)) == [9, 3]


def _c_df(n=300):
    rng = np.random.default_rng(5)
    t = np.arange(n)
    x = np.zeros((n, 3))
    for k in range(1, n):
        x[k, 0] = 0.5 * x[k - 1, 0] + 0.01 * t[k] + rng.standard_normal()
        x[k, 1] = 0.7 * x[k - 1, 0] + rng.standard_normal()
        x[k, 2] = rng.standard_normal()
    return pd.DataFrame(x, columns=["x", "y", "z"])


def test_real_cdnots_with_c_preset_report_lists_c_rows(tmp_path):
    from causalts.cdnots.phase3_utils import run_cdnots
    from causalts.ci_tests import create_ci_test

    df = _c_df()
    res = run_cdnots(
        df=df,
        indep_test=create_ci_test("parcorr", df.values),
        num_lags=1,
        alpha=0.05,
        include_C=True,
        c_preset="linear+quad",
        return_pvals=True,
        verbose=False,
        show_progress=False,
    )
    assert list(res.c_node_names) == ["C_lin", "C_quad"]
    _, p = _parse(res.report(tmp_path / "c.html", df=df))
    rows = _edge_rows(p)
    c_rows = [r for r in rows if "C_lin" in r[:2] or "C_quad" in r[:2]]
    assert c_rows, rows  # the trend in x is found through a C node
    names = ["x", "y", "z", "C_lin", "C_quad"]
    expected = {
        (r["source"], r["target"], str(r["lag"]), r["mark"])
        for r in report_edges(res.to_marks(), names)
    }
    assert {r[:4] for r in rows} == expected
    settings = {r[0]: r[1] for r in p.rows if len(r) == 2}
    assert settings["C preset"] == "linear+quad"  # read off c_node_names
    assert settings["include_C"] == "True"


def test_allowed_lags_run_shows_real_lags(tmp_path):
    from causalts.cdnots.phase3_utils import run_cdnots
    from causalts.ci_tests import create_ci_test

    rng = np.random.default_rng(2)
    n = 400
    x = np.zeros((n, 3))
    for t in range(3, n):
        x[t, 0] = rng.standard_normal()
        x[t, 1] = 0.9 * x[t - 2, 0] + 0.3 * rng.standard_normal()
        x[t, 2] = 0.9 * x[t - 3, 1] + 0.3 * rng.standard_normal()
    df = pd.DataFrame(x, columns=["u", "v", "w"])
    res = run_cdnots(
        df=df,
        indep_test=create_ci_test("parcorr", df.values),
        allowed_lags=[2, 3],
        alpha=0.01,
        include_C=False,
        return_pvals=True,
        verbose=False,
        show_progress=False,
    )
    _, p = _parse(res.report(tmp_path / "l.html"))
    rows = _edge_rows(p)
    cross = {r[2] for r in rows if r[0] != r[1]}
    assert cross <= {"0", "2", "3"}, cross
    assert ("u", "v", "2", "-->") in [r[:4] for r in rows]
    assert ("v", "w", "3", "-->") in [r[:4] for r in rows]
    settings = {r[0]: r[1] for r in p.rows if len(r) == 2}
    assert settings["allowed_lags"] == "2, 3"
    assert settings["max_lag"] == "3"


_EVIL_TITLE = "Run </script><b>x</b> & \"q\" 'r' <!--"
_EVIL_NAMES = ["</script><script>alert(1)</script>", "a & b <!--", "q\"uo'te"]


def test_markup_in_title_settings_and_names_is_escaped(tmp_path):
    g, pv = _toy()
    out = write_report(
        tmp_path / "e.html",
        g,
        _EVIL_NAMES,
        pvalue_matrix=pv,
        settings={"ci_test": "<i>parcorr</i>", "<b>key</b>": "</table>"},
        title=_EVIL_TITLE,
    )
    text, p = _parse(out)  # balanced: nothing injected closed or opened a tag
    assert p.title == _EVIL_TITLE
    assert "<b>" not in text and "<i>" not in text and "<script" not in text
    settings = {r[0]: r[1] for r in p.rows if len(r) == 2}
    assert settings["CI test"] == "<i>parcorr</i>"
    assert settings["<b>key</b>"] == "</table>"
    assert {r[0] for r in _edge_rows(p)} <= set(_EVIL_NAMES)


@pytest.fixture
def fake_js(tmp_path):
    js = tmp_path / "cytoscape.min.js"
    js.write_text("window.cytoscape = function () {}; // '</script>' inside\n")
    return js


def _viewer_data(text):
    """The graph the embedded viewer parses: its JSON string literal, decoded."""
    m = re.search(r"JSON\.parse\(/\*data-(\w+)\*/(.*?)/\*end-data-\1\*/\)", text, re.S)
    assert m, "no embedded viewer"
    return json.loads(json.loads(m.group(2)))


def test_report_default_has_no_script(tmp_path):
    g, pv = _toy()
    text, _ = _parse(write_report(tmp_path / "s.html", g, _NAMES, pvalue_matrix=pv))
    assert "<script" not in text
    assert "Interactive graph" not in text


def test_report_embeds_viewer_with_a_local_library(tmp_path, fake_js):
    g, pv = _toy()
    res = _Result(g, _EVIL_NAMES, pvalue_matrix=pv)
    out = res.report(tmp_path / "v.html", title=_EVIL_TITLE, interactive=fake_js)
    text, p = _parse(out)
    assert "Interactive graph" in text
    assert len(p.imgs) == 2  # the static figure and histogram stay
    # Inlined library, no network: no src= script and no CDN URL.
    assert "cdn.jsdelivr.net/npm/cytoscape" not in text.split("var DATA")[0]
    assert not re.search(r'<script id="lib-[0-9a-f]+" src=', text)
    assert "window.cytoscape = function () {}; // '<\\/script>' inside" in text
    # Two script elements (library, viewer code): neither a name, the title
    # nor the library's own "</script>" closed one early.
    assert text.count("</script>") == 2
    assert "<b>x</b>" not in text and "alert(1)</script>" not in text
    data = _viewer_data(text)
    assert {n["name"] for n in data["nodes"]} >= set(_EVIL_NAMES)
    assert data["title"] == _EVIL_TITLE
    assert "p-value" in data["stats"]
    assert "Self-contained report" in text


def test_report_viewer_offline_uses_cached_library(tmp_path, monkeypatch):
    import causalts.plotting.interactive as interactive

    js = b"window.cytoscape = function () {};\n"
    calls = []
    monkeypatch.setattr(
        interactive, "_download", lambda url, timeout=30: calls.append(url) or js
    )
    monkeypatch.setattr(interactive, "CYTOSCAPE_SRI", interactive._sri(js))
    monkeypatch.setenv("CAUSALTS_CACHE_DIR", str(tmp_path / "cache"))
    g, pv = _toy()
    for k, mode in enumerate(("offline", True)):
        text, _ = _parse(
            write_report(tmp_path / f"o{k}.html", g, _NAMES, interactive=mode)
        )
        assert "window.cytoscape = function () {};" in text
        assert not re.search(r'<script id="lib-[0-9a-f]+" src=', text)
    assert len(calls) == 1  # downloaded once, then read from the cache


def test_report_viewer_offline_without_library_fails_clearly(tmp_path, monkeypatch):
    import causalts.plotting.interactive as interactive

    def fail(url, timeout=30):
        raise OSError("no route to host")

    monkeypatch.setattr(interactive, "_download", fail)
    monkeypatch.setenv("CAUSALTS_CACHE_DIR", str(tmp_path / "cache"))
    g, _ = _toy()
    out = tmp_path / "x.html"
    with pytest.raises(RuntimeError, match="no route to host") as err:
        write_report(out, g, _NAMES, interactive="offline")
    assert "interactive='path/to/cytoscape.min.js'" in str(err.value)
    assert not out.exists()  # no CDN fallback, nothing written


def test_report_viewer_cdn_mode(tmp_path):
    from causalts.plotting.interactive import CYTOSCAPE_CDN, CYTOSCAPE_SRI

    g, _ = _toy()
    text, _ = _parse(write_report(tmp_path / "c.html", g, _NAMES, interactive="cdn"))
    assert f'src="{CYTOSCAPE_CDN}" integrity="{CYTOSCAPE_SRI}"' in text
    assert "loads Cytoscape.js from the CDN" in text


def test_report_interactive_rejects_unknown_values(tmp_path):
    g, _ = _toy()
    with pytest.raises(FileNotFoundError, match="neither 'offline', 'cdn'"):
        write_report(tmp_path / "x.html", g, interactive="nope.js")
    with pytest.raises(TypeError, match="interactive must be"):
        write_report(tmp_path / "x.html", g, interactive=3)


def test_cli_report_interactive(tmp_path, fake_js):
    csv = tmp_path / "data.csv"
    _lagged_df().to_csv(csv, index=False)
    html, p = _discover(
        tmp_path,
        csv,
        "--algorithm",
        "cdnots",
        "--ci-test",
        "parcorr",
        "--report-interactive",
        str(fake_js),
    )
    data = _viewer_data(html)
    assert {n["name"] for n in data["nodes"]} >= {"x", "y", "z"}
    assert len(p.imgs) == 1


def test_cli_report_interactive_needs_report(tmp_path, fake_js):
    csv = tmp_path / "data.csv"
    _lagged_df().to_csv(csv, index=False)
    res = CliRunner().invoke(
        main,
        [
            "-o",
            str(tmp_path),
            "-q",
            "discover",
            str(csv),
            "--report-interactive",
            str(fake_js),
        ],
    )
    assert res.exit_code != 0
    assert "needs --report" in res.output
    assert not list(tmp_path.glob("discover_*"))


def test_cli_report_offline_without_library_fails_before_the_run(tmp_path, monkeypatch):
    import causalts.plotting.interactive as interactive

    def fail(url, timeout=30):
        raise OSError("no route to host")

    monkeypatch.setattr(interactive, "_download", fail)
    monkeypatch.setenv("CAUSALTS_CACHE_DIR", str(tmp_path / "cache"))
    csv = tmp_path / "data.csv"
    _lagged_df().to_csv(csv, index=False)
    res = CliRunner().invoke(
        main,
        [
            "-o",
            str(tmp_path),
            "-q",
            "discover",
            str(csv),
            "--report",
            str(tmp_path / "r.html"),
            "--report-interactive",
            "offline",
        ],
    )
    assert res.exit_code != 0
    assert "cytoscape.min.js" in res.output
    assert not list(tmp_path.glob("discover_*"))


def test_cli_report_figure_fills_c_nodes_like_result_plot(tmp_path, monkeypatch):
    import causalts.plotting._core as core

    seen = []
    orig = core.plot_graph

    def _spy(*a, **kw):
        seen.append(kw.get("special_nodes"))
        return orig(*a, **kw)

    monkeypatch.setattr(core, "plot_graph", _spy)
    csv = tmp_path / "data.csv"
    _c_df().to_csv(csv, index=False)
    _discover(
        tmp_path,
        csv,
        "--algorithm",
        "cdnots",
        "--ci-test",
        "parcorr",
        "--include-c",
        "--c-preset",
        "linear+quad",
    )
    fills = [s for s in seen if s]
    assert fills, seen
    assert {k[0] for k in fills[-1]} == {"C_lin", "C_quad"}


def test_write_report_default_figure_fills_c_nodes(tmp_path, monkeypatch):
    import causalts.plotting._core as core

    seen = []
    orig = core.plot_graph

    def _spy(*a, **kw):
        seen.append(kw.get("special_nodes"))
        return orig(*a, **kw)

    monkeypatch.setattr(core, "plot_graph", _spy)
    g = np.zeros((3, 3, 2), dtype=int)
    g[2, 0, 0] = 1
    write_report(tmp_path / "f.html", g, ["x", "y"], c_nodes=[2])
    assert set(seen[-1]) == {("C", 0)}


@pytest.mark.parametrize(
    "factory, expected",
    [
        ("cedar", "cedar"),
        ("lucid", "lucid"),
    ],
)
def test_algorithm_names_are_cli_names(factory, expected):
    from causalts.cedar.result import CedarResult
    from causalts.confounders.result import LucidResult

    cls = {"cedar": CedarResult, "lucid": LucidResult}[factory]
    assert cls.algorithm == expected


def test_regime_result_reports_its_base_algorithm():
    from causalts.regime.result import RegimeResult

    class _Seg:
        algorithm = "cdnots"

    def _make(per):
        return RegimeResult(
            cg_tig=np.zeros((2, 2, 2), dtype=int),
            var_names=["a", "b"],
            regime_graphs={},
            regime_labels=np.zeros(10, dtype=int),
            regime_names=["r0"],
            regime_params=[],
            aggregation_strategy="or",
            per_regime_results=per,
            df=pd.DataFrame({"a": np.zeros(10), "b": np.zeros(10)}),
        )

    assert _make({0: [_Seg()]}).algorithm == "cdnots"
    assert _make({}).algorithm is None


def test_tigramite_ci_test_read_from_info(tmp_path):
    g, _ = _toy()
    res = _Result(g, _NAMES)
    res.info = {"ci_test": {"provider": "causal-ts", "name": "parcorr"}}
    _, p = _parse(res.report(tmp_path / "t.html"))
    settings = {r[0]: r[1] for r in p.rows if len(r) == 2}
    assert settings["CI test"] == "parcorr"


def _summary_df(n=40, d=3):
    rng = np.random.default_rng(1)
    idx = pd.date_range("2020-01-01", periods=n, freq="D")
    df = pd.DataFrame(rng.standard_normal((n, d)), index=idx, columns=_NAMES[:d])
    df.iloc[17, 0] = 0.123456  # a mid-range raw value only a preview would show
    return df


def test_data_summary_is_aggregates_only_by_default(tmp_path):
    g, pv = _toy()
    df = _summary_df()
    out = write_report(tmp_path / "r.html", g, _NAMES, pvalue_matrix=pv, df=df)
    text, p = _parse(out)
    assert "<h2>Data summary</h2>" in text
    assert "2020-01-01" in text and "2020-02-09" in text and "40 rows" in text
    header = next(r for r in p.rows if r and "mean" in r)
    assert header[1:] == ["count", "mean", "std", "min", "25%", "50%", "75%", "max"]
    stat_rows = {r[0]: r for r in p.rows if r and r[0] in ("a<b", "c&d", "plain")}
    assert stat_rows["a<b"][1] == "40"  # count, as an integer
    assert f"{df['a<b'].mean():.4g}" == stat_rows["a<b"][2]
    assert "0.1235" not in text and "0.123456" not in text  # no raw rows
    assert "First and last rows" not in text


def test_data_preview_shows_head_and_tail(tmp_path):
    g, pv = _toy()
    df = _summary_df()
    out = write_report(tmp_path / "r.html", g, _NAMES, df=df, preview=True)
    text, p = _parse(out)
    assert "First and last rows" in text
    assert "0.1235" not in text  # row 17 sits in the elided middle
    assert f"{df.iloc[0, 1]:.4f}" in text and f"{df.iloc[-1, 2]:.4f}" in text
    assert "40 rows × 3 columns" in text
    assert (
        "a&lt;b" in text and "c&amp;d" in text and "a<b" not in text.split("<body>")[1]
    )


def test_data_preview_truncates_wide_data(tmp_path):
    rng = np.random.default_rng(2)
    wide = pd.DataFrame(
        rng.standard_normal((30, 20)), columns=[f"v{i}" for i in range(20)]
    )
    g = np.zeros((20, 20, 2), dtype=int)
    out = write_report(
        tmp_path / "w.html", g, list(wide.columns), df=wide, preview=True
    )
    text, p = _parse(out)
    i = text.index("First and last rows")
    # Stop at the next section: later sections embed a base64 PNG whose text
    # can contain "v10" by chance.
    end = text.find("<section", i)
    preview = text[i:] if end < 0 else text[i:end]
    assert "v0" in preview and "v19" in preview and "v10" not in preview
    assert "30 rows × 20 columns" in preview


def test_data_summary_lists_non_numeric_columns(tmp_path):
    df = _summary_df()
    df["label"] = "x"
    g = np.zeros((3, 3, 2), dtype=int)
    out = write_report(tmp_path / "r.html", g, _NAMES, df=df)
    text, _ = _parse(out)
    assert "Not summarised (not numeric): label" in text


def test_result_report_passes_preview(tmp_path):
    g, pv = _toy()
    df = _summary_df()
    res = _Result(g, _NAMES, pvalue_matrix=pv, df=df)
    text, _ = _parse(res.report(tmp_path / "r.html", df=df, preview=True))
    assert "First and last rows" in text
    text, _ = _parse(res.report(tmp_path / "s.html", df=df))
    assert "First and last rows" not in text and "<h2>Data summary</h2>" in text


def test_cli_report_preview(tmp_path):
    csv = tmp_path / "data.csv"
    _lagged_df().to_csv(csv, index=False)
    text, _ = _discover(tmp_path, csv, "--report-preview")
    assert "First and last rows" in text and "<h2>Data summary</h2>" in text


def test_cli_report_preview_needs_report(tmp_path):
    csv = tmp_path / "data.csv"
    _lagged_df().to_csv(csv, index=False)
    res = CliRunner().invoke(
        main, ["-o", str(tmp_path), "-q", "discover", str(csv), "--report-preview"]
    )
    assert res.exit_code != 0
    assert "needs --report" in res.output
    assert not list(tmp_path.glob("discover_*"))


def test_data_health_labels_and_groups(tmp_path):
    g = np.zeros((3, 3, 2), dtype=int)
    out = write_report(tmp_path / "h.html", g, _NAMES, df=_summary_df(n=120))
    text, p = _parse(out)
    labels = {r[0]: r[1] for r in p.rows if len(r) == 2}
    assert labels["Rows"] == "120" and labels["Variables"] == "3"
    assert labels["Suggested max lag"].isdigit()
    assert labels["Nonlinear"] in ("Yes", "No")
    assert "Global nonlinearity test p-value" in labels
    # Fact groups are headings, not dotted keys.
    for group in ("Linearity", "Stationarity", "Variance dependence"):
        assert f"<tr class='grp'><th colspan='2'>{group}</th></tr>" in text
    assert "linearity.is_nonlinear" not in text and "n_rows" not in text


def test_health_value_marks_unchecked_detection():
    from causalts.report import _health_value, _pretty_key

    assert _health_value("latent_factor.detected", None) == "not checked"
    assert _health_value("latent_factor.detected", False) == "No"
    assert _health_value("linearity.strongest", None) is None
    assert _pretty_key("facts.some_new_pvalue") == "Some new p-value"


def test_report_hides_viewer_heading_only_in_its_section(tmp_path):
    g, pv = _toy()
    out = write_report(
        tmp_path / "v.html", g, _NAMES, pvalue_matrix=pv, interactive="cdn"
    )
    text, _ = _parse(out)
    assert (
        "section#s-interactive div[id^='title-'] { display: none !important; }" in text
    )
    assert "<section class='sec no-print' id='s-interactive'>" in text


def test_reason_row_dropped_when_check_ran():
    from causalts.report import _health_rows

    rows = _health_rows({"detected": False, "reason": None}, {}, prefix="v.")
    assert [r[0] for r in rows] == ["Detected"]
    rows = _health_rows({"detected": None, "reason": "too_large"}, {}, prefix="v.")
    assert rows[1] == ("Reason", "too_large")


# ------------------------------------------------- graph input and labels


def test_object_binary_graph_lists_only_ones():
    g = np.zeros((2, 2, 2), dtype=object)
    g[0, 1, 1] = 1
    rows = report_edges(g, ["a", "b"])
    assert [(r["source"], r["target"], r["lag"]) for r in rows] == [("a", "b", 1)]
    assert rows == report_edges(g.astype(int), ["a", "b"])


@pytest.mark.parametrize("bad", [2, -1, 0.5, np.nan])
def test_non_binary_graph_is_rejected(bad):
    for dtype in (float, object):
        g = np.zeros((2, 2, 2), dtype=dtype)
        g[0, 1, 1] = bad
        with pytest.raises(ValueError, match="0/1"):
            report_edges(g, ["a", "b"])


def test_object_mark_graph_is_checked_against_the_grammar():
    g = np.full((2, 2, 2), "", dtype=object)
    g[0, 1, 1] = "-->"
    g[1, 0, 1] = None
    rows = report_edges(g, ["a", "b"])
    assert [r["mark"] for r in rows] == ["-->"]
    g[0, 1, 1] = "-->x"
    with pytest.raises(ValueError, match="unknown edge mark"):
        report_edges(g, ["a", "b"])
    g[0, 1, 1] = "yes"
    with pytest.raises(ValueError, match="unknown edge mark"):
        report_edges(g, ["a", "b"])


def test_mixed_object_graph_is_rejected():
    g = np.zeros((2, 2, 2), dtype=object)
    g[0, 1, 1] = "-->"
    with pytest.raises(ValueError, match="object graph"):
        report_edges(g, ["a", "b"])


def test_var_names_count_must_match_without_c_nodes(tmp_path):
    g = np.zeros((3, 3, 2), dtype=int)
    with pytest.raises(ValueError, match="4 names but the graph has 3"):
        report_edges(g, ["a", "b", "c", "d"])
    with pytest.raises(ValueError, match="2 names but the graph has 3"):
        report_edges(g, ["a", "b"])
    with pytest.raises(ValueError, match="2 names but the graph has 3"):
        write_report(tmp_path / "x.html", g, ["a", "b"])
    with pytest.raises(ValueError, match="4 names but the graph has 3"):
        write_report(tmp_path / "x.html", g, ["a", "b", "c", "d"], c_nodes=[2])
    g[0, 1, 1] = 1
    assert report_edges(g)[0]["source"] == "X0"  # no names: default labels


def test_declared_c_nodes_fill_the_remaining_labels(tmp_path):
    g = np.zeros((3, 3, 2), dtype=int)
    g[2, 0, 0] = 1
    out = write_report(tmp_path / "c.html", g, ["x", "y"], c_nodes=["C_lin"])
    _, p = _parse(out)
    assert _edge_rows(p) == [("C_lin", "x", "0", "-->", "—")]


def test_report_edges_labels_declared_c_nodes():
    g = np.zeros((3, 3, 2), dtype=int)
    g[2, 0, 0] = 1
    rows = report_edges(g, ["x", "y"], c_nodes=["C_lin"])
    assert (rows[0]["source"], rows[0]["target"]) == ("C_lin", "x")
    rows = report_edges(g, ["x", "y"], c_nodes=[2])
    assert rows[0]["source"] not in ("x", "y")


def test_c_nodes_array_and_coverage(tmp_path):
    g = np.zeros((5, 5, 2), dtype=int)
    g[3, 0, 0] = 1
    rows = report_edges(g, ["a", "b"], c_nodes=np.arange(2, 5))
    assert rows[0]["target"] == "a"
    with pytest.raises(ValueError, match="1 declared"):
        report_edges(g, ["a", "b"], c_nodes=[2])
    with pytest.raises(ValueError, match="0 declared"):
        write_report(tmp_path / "x.html", g, ["a", "b"], c_nodes=np.array([], int))


def test_c_nodes_declare_each_extra_row_once_in_both_apis(tmp_path):
    g = np.zeros((4, 4, 2), dtype=int)
    g[3, 0, 0] = 1
    for bad, msg in (
        ([0, 3], "distinct rows past var_names"),  # an observed row
        ([2, 2], "distinct rows past var_names"),  # a duplicate
        ([2, 3, "t"], "3 declared for 2 rows"),  # one too many
        ([2, True], "not booleans"),
        (np.array([2.0, 3.0]), "not booleans or floats"),
        (np.array([False, True]), "not booleans or floats"),
    ):
        with pytest.raises(ValueError, match=msg):
            report_edges(g, ["a", "b"], c_nodes=bad)
        with pytest.raises(ValueError, match=msg):
            write_report(tmp_path / "x.html", g, ["a", "b"], c_nodes=bad)
    # Indices and names mix: the names label the undeclared rows in order.
    rows = report_edges(g, ["a", "b"], c_nodes=[2, "t"])
    assert rows[0]["source"] == "t"
    # A name that is also a column labels its own extra row in both APIs.
    out = write_report(tmp_path / "ok.html", g, ["A", "B"], c_nodes=["A", "t"])
    _, p = _parse(out)
    assert _edge_rows(p)[0][:2] == ("t", "A")


def test_report_edges_c_name_clashing_with_a_column_keeps_its_row():
    g = np.zeros((4, 4, 2), dtype=int)
    g[3, 0, 0] = 1
    rows = report_edges(g, ["A", "B"], c_nodes=["A", "t"])
    assert rows[0]["source"] == "t"


def test_named_c_rows_claim_their_label_before_defaults():
    g = np.zeros((4, 4, 2), dtype=int)
    g[3, 0, 0] = 1
    g[2, 1, 0] = 1
    rows = {
        (r["source"], r["target"])
        for r in report_edges(g, ["a", "b"], c_nodes=[2, "C1"])
    }
    assert ("C1", "a") in rows and ("C1_1", "b") in rows


def test_c_node_names_of_trimmed_rows_are_ignored():
    g = np.zeros((2, 2, 2), dtype=int)
    g[0, 1, 1] = 1
    rows = report_edges(g, ["x", "y"], c_nodes=["C_lin"])
    assert rows[0]["source"] == "x"


def test_c_nodes_type_check_applies_with_one_name_per_node(tmp_path):
    g = np.zeros((3, 3, 2), dtype=int)
    for bad in ([2.0], np.array([False, False, True])):
        with pytest.raises(ValueError, match="not booleans or floats"):
            write_report(tmp_path / "x.html", g, ["a", "b", "C"], c_nodes=bad)


def test_report_edges_c_nodes_is_keyword_only():
    # The removed lag_array was the 4th positional argument: an old call must
    # fail, not read the lag list as C nodes.
    g = np.zeros((4, 4, 4), dtype=int)
    g[0, 1, 3] = 1
    with pytest.raises(TypeError):
        report_edges(g, ["a", "b", "c", "d"], None, [0, 3])
    assert [r["lag"] for r in report_edges(g, ["a", "b", "c", "d"])] == [3]
