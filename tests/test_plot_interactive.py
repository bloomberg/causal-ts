# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for causalts.plotting.interactive (no network access)."""

import json
import re
import shutil
import subprocess
import warnings
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from causalts.plotting import (
    InteractiveGraph,
    interactive,
    load_positions,
    plot_interactive,
)
from causalts.plotting.interactive import (
    _TS_MAX_SCALE,
    CYTOSCAPE_CDN,
    CYTOSCAPE_SRI,
    DEFAULT_SETTINGS,
    fetch_cytoscape,
)
from causalts.result import CausalResult

# The viewer's data: a JS string literal holding JSON, between markers.
DATA_RE = re.compile(
    r'JSON\.parse\(/\*data-[0-9a-f]+\*/("(?:[^"\\]|\\.)*")/\*end-data-[0-9a-f]+\*/\)'
)


def parsed(literal):
    """The data from a DATA_RE match: the JS string literal, then its JSON."""
    return json.loads(json.loads(literal))


def script_attrs(markup):
    """The attributes of each ``<script>`` element, as an HTML parser sees it."""
    found = []

    class Parser(HTMLParser):
        def handle_starttag(self, tag, attrs):
            if tag == "script":
                found.append(attrs)

    Parser().feed(markup)
    return found


ROOT_RE = re.compile(r'<div class="causalts-viewer" id="root-([0-9a-f]+)"')


def embedded(view):
    """The JSON the page embeds, parsed back."""
    page = view.to_html()
    found = DATA_RE.findall(page)
    assert len(found) == 1
    return parsed(found[0])


def empty(d=3, lags=3):
    return np.full((d, d, lags), "", dtype="<U3")


def edges_by(data):
    return {(e["sourceName"], e["mark"], e["targetName"]): e for e in data["edges"]}


# ---------------------------------------------------------------------------
# summary mode
# ---------------------------------------------------------------------------


def test_multi_lag_edges_merge_into_one_labelled_edge():
    g = empty()
    g[0, 1, 1] = g[0, 1, 2] = "-->"
    data = embedded(plot_interactive(g, var_names=["A", "B", "C"]))
    assert [n["name"] for n in data["nodes"]] == ["A", "B", "C"]
    assert len(data["edges"]) == 1
    e = data["edges"][0]
    assert (e["sourceName"], e["targetName"], e["label"]) == ("A", "B", "1,2")
    assert [r["lag"] for r in e["lags"]] == [1, 2]
    assert data["lags"] == [1, 2]


def test_lag0_arrow_merges_with_lagged_edge_whichever_end_it_is_read_from():
    g = empty()
    g[1, 0, 0], g[0, 1, 0] = "-->", "<--"  # B --> A at lag 0
    g[1, 0, 2] = "-->"
    data = embedded(plot_interactive(g, var_names=["A", "B", "C"]))
    assert list(edges_by(data)) == [("B", "-->", "A")]
    assert edges_by(data)[("B", "-->", "A")]["label"] == "0,2"


def test_self_loop_is_drawn():
    g = empty()
    g[2, 2, 1] = "-->"
    data = embedded(plot_interactive(g, var_names=["A", "B", "C"]))
    (e,) = data["edges"]
    assert e["source"] == e["target"] == "n2"
    assert e["label"] == "1"


def test_binary_graph_is_read_like_to_marks():
    g = np.zeros((3, 3, 2), dtype=int)
    g[0, 1, 0] = g[1, 0, 0] = 1  # symmetric lag 0 -> o-o
    g[1, 2, 0] = 1  # one-way lag 0 -> -->
    g[2, 0, 1] = 1
    data = embedded(plot_interactive(g))
    assert set(edges_by(data)) == {
        ("X0", "o-o", "X1"),
        ("X1", "-->", "X2"),
        ("X2", "-->", "X0"),
    }


@pytest.mark.parametrize(
    "mark, cls, src, tgt",
    [
        ("-->", "directed", "none", "triangle"),
        ("o-o", "unresolved", "circle", "circle"),
        ("x-x", "conflict", "tee", "tee"),
        ("<->", "bidirected", "triangle", "triangle"),
        ("o->", "other", "circle", "triangle"),
    ],
)
def test_each_mark_gets_its_style(mark, cls, src, tgt):
    g = empty()
    g[0, 1, 0] = mark
    g[1, 0, 0] = mark[::-1].translate(str.maketrans("<>", "><"))
    data = embedded(plot_interactive(g))
    (e,) = data["edges"]
    assert (e["mark"], e["cls"], e["srcArrow"], e["tgtArrow"]) == (mark, cls, src, tgt)
    assert (e["sourceName"], e["targetName"]) == ("X0", "X1")


def test_o_o_is_one_edge_not_two_arrows():
    g = empty()
    g[0, 1, 0] = g[1, 0, 0] = "o-o"
    data = embedded(plot_interactive(g))
    assert len(data["edges"]) == 1
    e = data["edges"][0]
    assert e["mark"] == "o-o" and e["cls"] == "unresolved"
    assert "triangle" not in (e["srcArrow"], e["tgtArrow"])
    assert (e["srcFill"], e["tgtFill"]) == ("hollow", "hollow")


def test_different_marks_on_one_pair_stay_separate_edges():
    g = empty()
    g[0, 1, 0] = g[1, 0, 0] = "o-o"
    g[0, 1, 1] = "-->"
    data = embedded(plot_interactive(g))
    assert {k: e["label"] for k, e in edges_by(data).items()} == {
        ("X0", "o-o", "X1"): "0",
        ("X0", "-->", "X1"): "1",
    }


def test_inconsistent_or_invalid_marks_raise():
    g = empty()
    g[0, 1, 0] = "-->"
    with pytest.raises(ValueError, match="consistent lag-zero"):
        plot_interactive(g)
    g = empty()
    g[0, 1, 1] = "??>"
    with pytest.raises(ValueError, match="invalid graph mark"):
        plot_interactive(g)


# ---------------------------------------------------------------------------
# C nodes
# ---------------------------------------------------------------------------


def _with_c():
    g = empty(4)
    g[0, 1, 1] = "-->"
    g[3, 0, 0], g[0, 3, 0] = "-->", "<--"  # C --> A
    return g


def test_c_node_on():
    data = embedded(plot_interactive(_with_c(), list("ABDC"), c_nodes=["C"]))
    assert data["hasC"] is True
    assert [n["name"] for n in data["nodes"] if n["isC"]] == ["C"]
    assert ("C", "-->", "A") in edges_by(data)


def test_c_node_off_removes_node_and_edges():
    data = embedded(
        plot_interactive(_with_c(), list("ABDC"), c_nodes=[3], include_c=False)
    )
    assert data["hasC"] is False
    assert "C" not in [n["name"] for n in data["nodes"]]
    assert list(edges_by(data)) == [("A", "-->", "B")]


# ---------------------------------------------------------------------------
# statistics
# ---------------------------------------------------------------------------


def test_stats_land_on_the_right_edge_and_lag():
    g = empty()
    g[0, 1, 1] = g[0, 1, 2] = "-->"
    g[2, 1, 0], g[1, 2, 0] = "-->", "<--"
    p = np.full(g.shape, np.nan)
    p[0, 1, 1], p[0, 1, 2], p[2, 1, 0] = 0.01, 0.2, 0.03
    s = np.zeros(g.shape)
    s[0, 1, 1], s[0, 1, 2] = 0.5, -0.1
    data = embedded(plot_interactive(g, edge_stats={"p-value": p, "strength": s}))
    e = edges_by(data)
    assert e[("X0", "-->", "X1")]["lags"] == [
        {"lag": 1, "stats": {"p-value": 0.01, "strength": 0.5}},
        {"lag": 2, "stats": {"p-value": 0.2, "strength": -0.1}},
    ]
    assert e[("X2", "-->", "X1")]["lags"] == [
        {"lag": 0, "stats": {"p-value": 0.03, "strength": 0.0}}
    ]
    assert data["stats"] == ["p-value", "strength"]
    assert data["lowerIsStronger"] == ["p-value"]


def test_lag0_stat_falls_back_to_the_mirror_cell():
    g = empty()
    g[0, 1, 0] = g[1, 0, 0] = "o-o"
    v = np.full(g.shape, np.nan)
    v[1, 0, 0] = 0.7  # only stored from the other end
    data = embedded(plot_interactive(g, edge_stats={"strength": v}))
    assert data["edges"][0]["lags"][0]["stats"] == {"strength": 0.7}


def test_bad_stat_shape_raises():
    with pytest.raises(ValueError, match="shape"):
        plot_interactive(empty(), edge_stats={"gate": np.zeros((3, 3, 5))})


def test_lag_array_maps_lag_indices_to_lags():
    g = empty()
    g[0, 1, 2] = "-->"
    data = embedded(plot_interactive(g, lag_array=[0, 1, 4]))
    assert data["edges"][0]["label"] == "4"


# ---------------------------------------------------------------------------
# time-series mode
# ---------------------------------------------------------------------------


def test_time_series_nodes_columns_and_repeated_links():
    g = empty(2)
    g[0, 1, 1] = "-->"
    g[0, 1, 0], g[1, 0, 0] = "-->", "<--"
    data = embedded(plot_interactive(g, var_names=["A", "B"], mode="time_series"))
    labels = {n["id"]: n["label"] for n in data["nodes"]}
    assert sorted(labels.values()) == sorted(
        ["A(t)", "A(t-1)", "A(t-2)", "B(t)", "B(t-1)", "B(t-2)"]
    )
    pos = {n["label"]: n["pos"] for n in data["nodes"]}
    # one column per time slice, t on the right; one row per variable
    assert pos["A(t-2)"]["x"] < pos["A(t-1)"]["x"] < pos["A(t)"]["x"]
    assert pos["A(t)"]["x"] == pos["B(t)"]["x"]
    assert pos["A(t)"]["y"] < pos["B(t)"]["y"]
    pairs = sorted((labels[e["source"]], labels[e["target"]]) for e in data["edges"])
    assert pairs == [
        ("A(t)", "B(t)"),
        ("A(t-1)", "B(t)"),
        ("A(t-1)", "B(t-1)"),
        ("A(t-2)", "B(t-1)"),
        ("A(t-2)", "B(t-2)"),
    ]
    assert data["layout"] == "preset"


def test_time_series_rejects_other_layouts_and_unknown_mode():
    with pytest.raises(ValueError, match="fixed layout"):
        plot_interactive(empty(), mode="time_series", layout="cose")
    with pytest.raises(ValueError, match="mode"):
        plot_interactive(empty(), mode="3d")


# ---------------------------------------------------------------------------
# safety
# ---------------------------------------------------------------------------

EVIL = ["</script><script>alert(1)</script>", "q\"uo'te", "a & b <!--"]


def test_hostile_names_cannot_break_out_of_the_page():
    g = empty()
    g[0, 1, 1] = g[1, 2, 1] = "-->"
    view = plot_interactive(g, var_names=EVIL, title="</title><b>x</b>")
    page = view.to_html()
    # The only closing script tags are the page's own two.
    assert page.count("</script>") == 2  # CDN tag, code (holding the data)
    assert "<script>alert" not in page
    assert "<!--" not in page
    assert "</title><b>" not in page
    payload = DATA_RE.findall(page)[0]
    assert "<" not in payload and ">" not in payload and "&" not in payload
    names = [n["name"] for n in parsed(payload)["nodes"]]
    assert names == EVIL  # read back exactly


def test_title_is_shown_above_the_graph_as_text():
    # The title heads the viewer (inline too, where there is no <title>):
    # an empty element the script fills with textContent from the data.
    title = "</div><b>x</b> & more"
    for out in (
        plot_interactive(empty(), title=title)._repr_html_(),
        plot_interactive(empty(), title=title).to_html(),
    ):
        uid = ROOT_RE.search(out).group(1)
        assert f'<div id="title-{uid}" hidden></div>' in out
        assert 'el("title").textContent = TITLE' in out
        assert "<b>x</b>" not in out
        assert parsed(DATA_RE.findall(out)[0])["title"] == title
        css = re.search(rf"#title-{uid} \{{(.*?)\}}", out, re.S).group(1)
        assert "color: var(--fg)" in css  # follows the light/dark theme
    # Without a title the heading stays hidden.
    assert parsed(DATA_RE.findall(plot_interactive(empty()).to_html())[0])["title"] in (
        None,
        "",
    )


def test_title_has_one_rule_for_heading_png_and_page_title():
    # Stripped text; blank is no title, so the heading, the PNG band and the
    # page <title> agree (a 0 title is the text "0", spaces are no title).
    def data_title(view):
        return parsed(DATA_RE.findall(view.to_html())[0])["title"]

    assert data_title(plot_interactive(empty(), title=0)) == "0"
    assert data_title(plot_interactive(empty(), title="  Graph  ")) == "Graph"
    for blank in (None, "", "   "):
        view = plot_interactive(empty(), title=blank)
        assert data_title(view) is None
        assert "<title>Causal graph</title>" in view.to_html()
    assert "<title>0</title>" in plot_interactive(empty(), title=0).to_html()


def test_png_title_is_wrapped_to_the_graph_width():
    # A long title wraps instead of widening the canvas past browser limits.
    out = plot_interactive(empty(), title="x" * 50).to_html()
    assert "function wrapTitle(ctx, text, maxW)" in out
    assert "c.width = w;" in out
    assert "measureText(TITLE).width + 2 * pad" not in out


def test_notebook_repr_is_inline_and_scoped():
    # Inline, not in an iframe: VS Code swallows the wheel over nested frames.
    g = empty()
    g[0, 1, 1] = "-->"
    view = plot_interactive(g, var_names=EVIL)
    out = view._repr_html_()
    assert "<iframe" not in out
    uid = ROOT_RE.search(out).group(1)
    # The loader holds the library URL; it shares one promise per page.
    assert out.startswith(
        f'<script>(function () {{\n  var SRC = "{CYTOSCAPE_CDN}", SRI = "{CYTOSCAPE_SRI}"'
    )
    assert "window.__causaltsCytoscape" in out and "define.amd" in out
    assert parsed(DATA_RE.findall(out)[0])["nodes"][0]["name"] == EVIL[0]
    # Colab rebuilds output scripts from type and text only, dropping ids and
    # data-* attributes: no script may depend on its attributes.
    assert script_attrs(out) == [[], []]  # the loader and the viewer
    assert 'getElementById("data-' not in out
    assert "<script>alert(1)" not in out  # names stay escaped inside the JSON
    # Every CSS rule is scoped to this viewer: nothing restyles the notebook.
    css = re.search(r"<style>(.*?)</style>", out, re.S).group(1)
    css = re.sub(r"/\*.*?\*/", "", css, flags=re.S)
    selectors = [m.strip() for m in re.findall(r"([^{}]+)\{", css)]
    for sel in selectors:
        if sel.startswith("@media"):
            continue
        for part in sel.split(","):
            assert uid in part, part
    # The script reads its own root, not the host document.
    assert "document.documentElement" not in out


def test_saved_viewer_outputs_are_colab_safe():
    # Colab shows a notebook's saved outputs: a viewer saved with older
    # markup (scripts found by id) would be blank there.
    root = Path(__file__).resolve().parents[1]
    paths = sorted(root.glob("*.ipynb")) + sorted((root / "examples").glob("*.ipynb"))
    viewers = {}
    for path in paths:
        cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
        for cell in cells:
            for o in cell.get("outputs", []):
                text = "".join(o.get("data", {}).get("text/html", []))
                if 'class="causalts-viewer"' in text:
                    viewers.setdefault(path.name, []).append(text)
    assert "tutorial.ipynb" in viewers
    for name, outs in viewers.items():
        for out in outs:
            assert script_attrs(out) == [[], []], name


def test_notebook_repr_with_a_local_library_embeds_it_in_the_loader(tmp_path):
    lib = tmp_path / "cy.js"
    lib.write_text("window.cytoscape = function () {}; // </script>")
    out = plot_interactive(empty(), js_source=lib)._repr_html_()
    assert out.startswith(
        "<script>(function () {\n  var SRC = null, SRI = null, "
        "CODE = function (define, module, exports) {\n"
        "window.cytoscape = function () {}; // <\\/script>\n}"
    )
    assert CYTOSCAPE_CDN not in out.split('<div class="causalts-viewer"')[0]


def test_height_must_be_a_css_length():
    assert InteractiveGraph({"mode": "summary"}, height=500).height == "500px"
    with pytest.raises(ValueError, match="CSS length"):
        plot_interactive(empty(), height="1px;}</style><script>")


# ---------------------------------------------------------------------------
# output and js_source
# ---------------------------------------------------------------------------


def test_cdn_script_is_pinned_with_sri():
    page = plot_interactive(empty()).to_html()
    assert f'src="{CYTOSCAPE_CDN}"' in page
    assert f'integrity="{CYTOSCAPE_SRI}"' in page
    assert re.search(r"cytoscape@\d+\.\d+\.\d+/", CYTOSCAPE_CDN)


def test_save_writes_one_file_and_local_js_is_inlined(tmp_path):
    js = tmp_path / "cy.js"
    js.write_text("window.cytoscape = function () {}; // '</script>' inside\n")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    g = empty()
    g[0, 1, 1] = "-->"
    view = plot_interactive(
        g, js_source=str(js), filename=str(out_dir / "graph.html"), mode="summary"
    )
    assert [p.name for p in out_dir.iterdir()] == ["graph.html"]
    page = (out_dir / "graph.html").read_text(encoding="utf-8")
    # Nothing loads from the CDN (its URL stays in the data only, for the
    # page's "Download HTML > Online" button).
    assert re.search(r"<script[^>']*\bsrc=", page) is None
    assert re.search(r'<script id="lib-[0-9a-f]+">\n', page)
    assert "window.cytoscape = function" in page
    assert "'<\\/script>' inside" in page
    assert view.save(tmp_path / "again.html") == tmp_path / "again.html"


def test_js_source_url_and_missing_file():
    page = plot_interactive(empty(), js_source="https://example.org/cy.js").to_html()
    assert re.search(
        r'<script id="lib-[0-9a-f]+" src="https://example.org/cy.js"></script>', page
    )
    with pytest.raises(FileNotFoundError):
        plot_interactive(empty(), js_source="/no/such/cytoscape.js")


# ---------------------------------------------------------------------------
# CausalResult.plot_interactive
# ---------------------------------------------------------------------------


class _Result(CausalResult):
    def __init__(self, cg_tig, var_names, **attrs):
        self.cg_tig = cg_tig
        self.var_names = var_names
        self._df = pd.DataFrame(columns=var_names)
        for k, v in attrs.items():
            setattr(self, k, v)


def test_result_passes_marks_names_c_nodes_and_stats():
    cg = np.zeros((3, 3, 2), dtype=int)  # A, B observed; C appended
    cg[0, 1, 1] = 1
    cg[2, 0, 0] = 1
    pv = np.full(cg.shape, np.nan)
    pv[0, 1, 1] = 0.004
    vm = np.zeros((2, 2, 2))  # observed only: padded for the C row
    vm[0, 1, 1] = 0.6
    res = _Result(
        cg,
        ["A", "B"],
        include_C=True,
        c_node_names=["C"],
        pvalue_matrix=pv,
        val_matrix=vm,
        gate_values=np.ones(cg.shape),
    )
    data = embedded(res.plot_interactive(edge_stats={"persistence": np.ones(cg.shape)}))
    assert [n["name"] for n in data["nodes"]] == ["A", "B", "C"]
    assert [n["isC"] for n in data["nodes"]] == [False, False, True]
    e = edges_by(data)
    assert e[("A", "-->", "B")]["lags"][0]["stats"] == {
        "strength": 0.6,
        "p-value": 0.004,
        "gate": 1.0,
        "persistence": 1.0,
    }
    assert e[("C", "-->", "A")]["lags"][0]["stats"] == {"gate": 1.0, "persistence": 1.0}
    off = embedded(res.plot_interactive(include_c=False, mode="time_series"))
    assert {n["name"] for n in off["nodes"]} == {"A", "B"}


def test_result_with_unmatched_stat_warns_and_skips_it():
    cg = np.zeros((2, 2, 2), dtype=int)
    cg[0, 1, 1] = 1
    res = _Result(cg, ["A", "B"], gate_values=np.ones((2, 2, 7)))
    with pytest.warns(UserWarning, match="gate"):
        data = embedded(res.plot_interactive())
    assert data["stats"] == []


def test_warnings_point_at_the_callers_code_from_every_entry_point():
    # The warnings ask the user to change their call, so they must be reported
    # at the user's line, not inside causalts (e.g. CausalResult's wrapper).
    cg = np.zeros((2, 2, 2), dtype=int)
    cg[0, 1, 1] = 1
    stats = {"p_corr": np.full(cg.shape, 0.5)}
    calls = {
        "function": lambda: plot_interactive(
            cg, var_names=["A", "B"], edge_stats=stats
        ),
        "result method": lambda: _Result(cg, ["A", "B"]).plot_interactive(
            edge_stats=stats
        ),
        "out of [0, 1]": lambda: _Result(cg, ["A", "B"]).plot_interactive(
            edge_stats={"pvalue": np.full(cg.shape, 2.0)}
        ),
        "shape mismatch": lambda: _Result(
            cg, ["A", "B"], gate_values=np.ones((2, 2, 7))
        ).plot_interactive(),
    }
    for name, call in calls.items():
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            call()
        assert record, name
        assert all(w.filename == __file__ for w in record), (
            name,
            [w.filename for w in record],
        )


def test_cdnots_result_end_to_end():
    from causalts import run_cdnots
    from causalts.ci_tests import ParCorr

    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 3))
    for t in range(1, 200):
        x[t, 1] += 0.8 * x[t - 1, 0]
        x[t, 2] += 0.7 * x[t, 1]
    df = pd.DataFrame(x, columns=["u", "v", "w"])
    res = run_cdnots(
        df, ParCorr(data=df.values), num_lags=1, include_C=True, return_pvals=True
    )
    view = res.plot_interactive()
    data = embedded(view)
    assert [n["name"] for n in data["nodes"]][:3] == ["u", "v", "w"]
    assert data["hasC"] and "p-value" in data["stats"]
    assert ("u", "-->", "v") in edges_by(data)
    assert edges_by(data)[("u", "-->", "v")]["label"] == "1"


def test_auto_layout_is_deterministic_positions_above_ten_nodes():
    g = np.zeros((12, 12, 2), dtype=int)
    for i in range(11):
        g[i, i + 1, 1] = 1
    a = embedded(plot_interactive(g))
    b = embedded(plot_interactive(g))
    assert a["layout"] == "preset"
    assert all("pos" in n for n in a["nodes"])
    assert [n["pos"] for n in a["nodes"]] == [n["pos"] for n in b["nodes"]]
    small = embedded(plot_interactive(g[:5, :5]))
    assert small["layout"] == "preset" and all("pos" in n for n in small["nodes"])
    named = embedded(plot_interactive(g, layout="cose"))
    assert named["layout"] == "cose"


def test_layout_dict_gives_preset_positions():
    g = empty(2)
    data = embedded(plot_interactive(g, layout={"X0": (0, 0), "X1": (100, 50)}))
    assert data["layout"] == "preset"
    # Scaled into the canvas (one factor, aspect kept); screen y grows down.
    side = 250.0
    assert data["nodes"][0]["pos"] == {"x": 0.0, "y": 0.0}
    assert data["nodes"][1]["pos"] == {"x": side, "y": -side / 2}


def test_generated_c_name_does_not_collide_with_an_observed_column():
    cg = np.zeros((4, 4, 2), dtype=int)  # observed A, B, C plus one C row
    cg[3, 0, 0] = 1
    cg[2, 1, 1] = 1
    res = _Result(cg, ["A", "B", "C"], include_C=True)
    data = embedded(res.plot_interactive())
    assert [n["name"] for n in data["nodes"]] == ["A", "B", "C", "C_2"]
    assert [n["isC"] for n in data["nodes"]] == [False, False, False, True]
    assert ("C_2", "-->", "A") in edges_by(data)
    off = embedded(res.plot_interactive(include_c=False))
    assert [n["name"] for n in off["nodes"]] == ["A", "B", "C"]
    assert list(edges_by(off)) == [("C", "-->", "B")]


def test_tigramite_p_matrix_is_read_as_p_value():
    cg = np.zeros((2, 2, 2), dtype=int)
    cg[0, 1, 1] = 1
    p = np.full(cg.shape, 0.5)
    p[0, 1, 1] = 0.002
    res = _Result(cg, ["A", "B"], p_matrix=p, val_matrix=np.full(cg.shape, 0.3))
    data = embedded(res.plot_interactive())
    assert data["edges"][0]["lags"][0]["stats"] == {"strength": 0.3, "p-value": 0.002}


def test_renaming_keeps_c_membership_by_position():
    cg = np.zeros((3, 3, 2), dtype=int)  # Cedar-style: C named in var_names
    cg[2, 0, 0] = 1
    cg[1, 0, 1] = 1
    res = _Result(
        cg, ["A", "B", "C_lin"], c_node_names=["C_lin"], internal_var_names=("C_lin",)
    )
    renamed = embedded(res.plot_interactive(var_names=["A", "B", "Time"]))
    assert [n["isC"] for n in renamed["nodes"]] == [False, False, True]
    off = embedded(res.plot_interactive(var_names=["A", "B", "Time"], include_c=False))
    assert [n["name"] for n in off["nodes"]] == ["A", "B"]
    # An observed variable renamed to the old C label stays observed.
    swap = embedded(res.plot_interactive(var_names=["C_lin", "B", "T"]))
    assert [n["isC"] for n in swap["nodes"]] == [False, False, True]


def test_c_nodes_by_index_must_be_in_range():
    with pytest.raises(ValueError, match="c_nodes"):
        plot_interactive(empty(), c_nodes=[3])


def _positions(data):
    return {n["name"]: (n["pos"]["x"], n["pos"]["y"]) for n in data["nodes"]}


def test_auto_layout_keeps_components_and_isolated_nodes_apart():
    g = np.zeros((12, 12, 2), dtype=int)
    for i in range(4):  # chain X0..X4
        g[i, i + 1, 1] = 1
    for i in range(5, 9):  # chain X5..X9
        g[i, i + 1, 1] = 1
    g[10, 10, 1] = 1  # X10: only a self-loop; X11 isolated
    pos = _positions(embedded(plot_interactive(g)))
    xy = np.array(list(pos.values()))
    gaps = np.linalg.norm(xy[:, None] - xy[None], axis=-1)[np.triu_indices(12, 1)]
    assert gaps.min() > 40  # no two nodes on top of each other

    def box(names):
        a = np.array([pos[n] for n in names])
        return a.min(axis=0), a.max(axis=0)

    (lo1, hi1), (lo2, hi2) = box([f"X{i}" for i in range(5)]), box(
        [f"X{i}" for i in range(5, 10)]
    )
    overlap = np.all(np.minimum(hi1, hi2) > np.maximum(lo1, lo2))
    assert not overlap  # the two chains' bounding boxes are disjoint


def test_layout_dict_must_cover_every_node_and_name_only_variables():
    g = empty(3)
    with pytest.raises(ValueError, match=r"missing \['X2'\]"):
        plot_interactive(g, layout={"X0": (0, 0), "X1": (1, 0)})
    with pytest.raises(ValueError, match=r"not variables \['Y'\]"):
        plot_interactive(
            g, layout={"X0": (0, 0), "X1": (1, 0), "X2": (2, 0), "Y": (3, 0)}
        )
    # A C node left out with include_c=False needs no position.
    data = embedded(
        plot_interactive(
            g, c_nodes=["X2"], include_c=False, layout={"X0": (0, 0), "X1": (1, 0)}
        )
    )
    assert len(data["nodes"]) == 2


def test_percent_height_is_refused():
    with pytest.raises(ValueError, match="CSS length"):
        plot_interactive(empty(), height="100%")
    assert plot_interactive(empty(), height="80vh").height == "80vh"


def test_renaming_observed_to_a_generated_c_label_suffixes_the_c_label():
    cg = np.zeros((3, 3, 2), dtype=int)  # observed x, y; generated C row
    cg[2, 0, 0] = 1
    res = _Result(cg, ["x", "y"], include_C=True)
    data = embedded(res.plot_interactive(var_names=["C", "y"]))
    assert [n["name"] for n in data["nodes"]] == ["C", "y", "C_2"]
    assert [n["isC"] for n in data["nodes"]] == [False, False, True]


def test_observed_column_named_like_the_generated_c_label_stays_observed():
    cg = np.zeros((3, 3, 2), dtype=int)  # observed C_lin, y; generated C row
    cg[2, 1, 0] = 1
    cg[0, 1, 1] = 1
    res = _Result(cg, ["C_lin", "y"], include_C=True, c_node_names=["C_lin"])
    data = embedded(res.plot_interactive())
    assert [n["name"] for n in data["nodes"]] == ["C_lin", "y", "C_lin_2"]
    assert [n["isC"] for n in data["nodes"]] == [False, False, True]
    off = embedded(res.plot_interactive(include_c=False))
    assert list(edges_by(off)) == [("C_lin", "-->", "y")]


@pytest.mark.parametrize(
    "shape, c_nodes",
    [
        ((3, 3, 3), None),  # smaller, but the graph has no C rows
        ((5, 4, 3), None),  # not square
        ((4, 4, 3), ["X1"]),  # C node not last: padding would shift rows
    ],
)
def test_edge_stats_of_the_wrong_shape_raise_instead_of_padding(shape, c_nodes):
    with pytest.raises(ValueError, match="shape"):
        plot_interactive(empty(5), c_nodes=c_nodes, edge_stats={"s": np.ones(shape)})


def test_edge_stats_over_observed_rows_are_padded_for_trailing_c():
    g = empty(4)
    g[0, 1, 1] = "-->"
    g[3, 0, 0], g[0, 3, 0] = "-->", "<--"
    s = np.zeros((3, 3, 3))
    s[0, 1, 1] = 0.4
    data = embedded(plot_interactive(g, c_nodes=[3], edge_stats={"s": s}))
    e = edges_by(data)
    assert e[("X0", "-->", "X1")]["lags"][0]["stats"] == {"s": 0.4}
    assert e[("X3", "-->", "X0")]["lags"][0]["stats"] == {}


def test_placeholders_inside_a_title_or_inlined_script_are_left_alone(tmp_path):
    js = tmp_path / "cy.js"
    js.write_text("var marker = '__DATA__ __UID__';\n")
    view = plot_interactive(empty(), title="run __HEIGHT__ __DATA__", js_source=js)
    page = view.to_html()
    assert "<title>run __HEIGHT__ __DATA__</title>" in page
    assert "var marker = '__DATA__ __UID__';" in page
    assert len(DATA_RE.findall(page)) == 1


def test_too_few_var_names_raise_instead_of_being_padded():
    cg = np.zeros((3, 3, 2), dtype=int)
    cg[0, 1, 1] = 1
    res = _Result(cg, ["A", "B", "C"])  # no C rows
    with pytest.raises(ValueError, match="var_names has 1 entries"):
        res.plot_interactive(var_names=["B"])
    cedar = _Result(
        cg, ["A", "B", "C_lin"], c_node_names=["C_lin"], internal_var_names=("C_lin",)
    )
    with pytest.raises(ValueError, match="var_names has 1 entries"):
        cedar.plot_interactive(var_names=["X"])
    appended = _Result(np.zeros((4, 4, 2), dtype=int), ["x", "y", "z"], include_C=True)
    with pytest.raises(ValueError, match="var_names has 2 entries"):
        appended.plot_interactive(var_names=["a", "b"])


def test_time_series_copies_record_their_shift():
    g = empty(2)
    g[0, 1, 1] = "-->"
    data = embedded(plot_interactive(g, var_names=["A", "B"], mode="time_series"))
    labels = {n["id"]: n["label"] for n in data["nodes"]}
    got = sorted(
        (labels[e["source"]], labels[e["target"]], e["shift"]) for e in data["edges"]
    )
    assert got == [("A(t-1)", "B(t)", 0), ("A(t-2)", "B(t-1)", 1)]


def test_time_series_node_scale_is_capped_for_many_rows():
    data = embedded(plot_interactive(np.zeros((30, 30, 2)), mode="time_series"))
    assert 1.0 < data["scale"] <= _TS_MAX_SCALE
    ys = sorted({n["pos"]["y"] for n in data["nodes"]})
    assert min(np.diff(ys)) > 41 * data["scale"]  # node + label fit in a row


@pytest.mark.parametrize("layout", ["circel", "preset", "random"])
def test_unknown_summary_layout_raises(layout):
    with pytest.raises(ValueError, match="layout must be one of"):
        plot_interactive(empty(), layout=layout)


def test_time_series_accepts_only_auto_or_a_dict():
    with pytest.raises(ValueError, match="fixed layout"):
        plot_interactive(empty(), mode="time_series", layout="preset")
    data = embedded(
        plot_interactive(
            empty(2), mode="time_series", layout={"X0": (0, 0), "X1": (0, 1)}
        )
    )
    assert data["layout"] == "preset"


@pytest.mark.parametrize(
    "layout", ["circle", "cose", "grid", "concentric", "breadthfirst"]
)
def test_documented_summary_layouts_pass_through(layout):
    assert embedded(plot_interactive(empty(), layout=layout))["layout"] == layout


DEGREE_RE = re.compile(r"(var inCount = 0.*?\n      \}\);\n)", re.S)


def test_node_tooltip_degrees_come_from_marks_not_storage_order():
    # A o-o B is stored as A -> B; the tooltip must not call it "1 out" for A.
    page = plot_interactive(empty()).to_html()
    assert "indegree" not in page and "outdegree" not in page
    snippet = DEGREE_RE.search(page)
    assert snippet is not None
    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed: degree logic checked statically only")
    script = (
        "function mk(id){return {id:id,same:function(o){return o.id===id;}};}\n"
        "function edge(s,t,m){return {source:function(){return s;},"
        "isLoop:function(){return s.id===t.id;},"
        "data:function(){return m;}};}\n"
        "var A=mk('A'),B=mk('B'),C=mk('C'),D=mk('D'),n=A;\n"
        "var es=[edge(A,B,'o-o'),edge(C,A,'-->'),edge(A,D,'o->'),"
        "edge(A,A,'-->'),edge(B,A,'<->'),edge(A,C,'-->'),edge(D,A,'x-x')];\n"
        "n.connectedEdges=function(){return {forEach:function(f){es.forEach(f);}};};\n"
        + snippet.group(1)
        + "console.log(JSON.stringify([inCount,outCount,otherCount]));\n"
    )
    out = subprocess.run(
        [node, "-e", script], capture_output=True, text=True, check=True
    ).stdout
    assert json.loads(out) == [1, 1, 4]


def test_kept_c_node_names_without_c_rows_do_not_mark_observed_columns():
    # Contexts discovery drops the C rows but keeps c_node_names.
    cg = np.zeros((2, 2, 2), dtype=int)
    cg[0, 1, 1] = 1
    res = _Result(cg, ["C_lin", "y"], include_C=True, c_node_names=["C_lin"])
    data = embedded(res.plot_interactive())
    assert [n["isC"] for n in data["nodes"]] == [False, False]
    off = embedded(res.plot_interactive(include_c=False))
    assert list(edges_by(off)) == [("C_lin", "-->", "y")]


def test_cedar_include_c_result_end_to_end():
    from causalts import run_cedar
    from causalts.ci_tests import ParCorr

    rng = np.random.default_rng(1)
    x = rng.normal(size=(200, 3)) + np.linspace(0, 2, 200)[:, None]
    for t in range(1, 200):
        x[t, 1] += 0.8 * x[t - 1, 0]
    df = pd.DataFrame(x, columns=["u", "v", "w"])
    res = run_cedar(df, ci_test=ParCorr(data=df.values), max_lag=1, include_C=True)
    assert res.c_node_names  # generated C nodes, named among var_names
    data = embedded(res.plot_interactive())
    is_c = {n["name"]: n["isC"] for n in data["nodes"]}
    assert all(is_c[c] for c in res.c_node_names)
    assert not any(is_c[v] for v in ["u", "v", "w"])
    off = embedded(res.plot_interactive(include_c=False))
    assert {n["name"] for n in off["nodes"]} == {"u", "v", "w"}


@pytest.mark.parametrize("height", ["600px", 500, "40em", "30rem", "80vh"])
def test_notebook_canvas_keeps_the_height(height):
    out = plot_interactive(empty(), height=height)._repr_html_()
    want = height if isinstance(height, str) else f"{height}px"
    assert re.search(rf"#cy-[0-9a-f]+ \{{ width: 100%; height: {want}; \}}", out)


@pytest.mark.parametrize(
    "width, attr",
    [("auto", "auto"), (700, "700px"), ("100%", "100%"), ("40em", "40em")],
)
def test_width_is_validated_and_embedded(width, attr):
    view = plot_interactive(empty(), width=width)
    assert f'data-width="{attr}"' in view.to_html()
    assert f'data-width="{attr}"' in view._repr_html_()


@pytest.mark.parametrize("bad", ["wide", "10", "1px;}</style>", True, None])
def test_width_rejects_other_values(bad):
    with pytest.raises(ValueError, match="width must be 'auto'"):
        plot_interactive(empty(), width=bad)


AUTO_WIDTH_RE = re.compile(r"(  function autoWidth\(.*?\n  \}\n)", re.S)


def test_auto_width_follows_the_graph_shape():
    page = plot_interactive(empty()).to_html()
    fn = AUTO_WIDTH_RE.search(page)
    assert fn is not None
    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed: auto width checked statically only")
    cases = [
        (300, 280, 600, 1200),  # 5 nodes: small, square
        (2400, 1500, 600, 1200),  # 40 nodes: wide and tall
        (3000, 300, 600, 1200),  # a long time-series strip
        (300, 280, 600, 0),  # container width unknown
    ]
    script = (
        "var MAX_FIT_ZOOM = 1.6;\n"
        + fn.group(1)
        + f"console.log(JSON.stringify({json.dumps(cases)}.map("
        "function (c) { return autoWidth(c[0], c[1], c[2], c[3]); })));\n"
    )
    small, large, strip, unknown = json.loads(
        subprocess.run(
            [node, "-e", script], capture_output=True, text=True, check=True
        ).stdout
    )
    assert 420 <= small < 700  # not spread over the whole container
    assert large < 1000 and large > small  # a tall graph fits its height
    assert strip == 1200  # capped at the container width
    assert unknown == small


def test_statistic_names_are_looked_up_as_own_properties():
    # A statistic named like an Object.prototype member must not hit it.
    g = np.zeros((2, 2, 2), dtype=int)
    g[0, 1, 1] = 1
    vals = np.full(g.shape, np.nan)
    page = plot_interactive(
        g, edge_stats={"constructor": vals, "toString": vals}
    ).to_html()
    assert "var lower = Object.create(null);" in page
    assert "var ranges = Object.create(null);" in page
    assert re.search(r"\bin (r|rec)\.stats\b", page) is None
    assert page.count("own(r.stats, s)") == 2 and "own(rec.stats, s)" in page


THRESHOLD_RE = re.compile(r"(function threshold\(\) \{.*?\n  \})\n", re.S)


def _run_threshold(lower_is_stronger, rng, positions):
    page = plot_interactive(empty()).to_html()
    fn = THRESHOLD_RE.search(page)
    assert fn is not None
    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed: threshold checked statically only")
    script = (
        "var lower = Object.create(null), ranges = Object.create(null);\n"
        f"if ({json.dumps(lower_is_stronger)}) {{ lower.s = true; }}\n"
        f"ranges.s = {json.dumps(rng)};\n"
        "var statSel = {value: 's'}, thr = {value: '0'};\n"
        + fn.group(1)
        + f"\nconsole.log(JSON.stringify({json.dumps(positions)}.map("
        "function (p) { thr.value = String(p); return threshold(); })));\n"
    )
    out = subprocess.run(
        [node, "-e", script], capture_output=True, text=True, check=True
    ).stdout
    return json.loads(out)


def test_p_value_threshold_moves_on_a_log_scale():
    # p-values from 1e-12 to 0.9: the slider must reach 1e-4 and 1e-6.
    t = _run_threshold(True, [1e-12, 0.9, 1e-12], [0, 250, 500, 750, 999, 1000])
    assert t[0] == 0.9 and t[-1] == 1e-12  # exact ends
    assert all(a > b for a, b in zip(t, t[1:]))  # monotone, strongest last
    # Three quarters of the way, in log10 from -0.046 to -12: about 1e-9.
    assert t[3] == pytest.approx(10 ** (-0.0458 + 0.75 * (-12 + 0.0458)), rel=1e-2)
    assert any(v <= 1e-4 for v in t[1:-1]) and any(v <= 1e-6 for v in t[1:-1])


def test_p_value_threshold_with_zero_minimum_ends_at_zero():
    # A p-value of exactly 0: log scale down to the smallest positive one,
    # the last step gives the exact 0.
    t = _run_threshold(True, [0.0, 0.5, 1e-8], [500, 999, 1000])
    assert t[2] == 0.0 and 1e-8 < t[1] < 1e-7
    assert t[0] == pytest.approx(10 ** ((np.log10(0.5) + -8) / 2), rel=1e-2)


def test_strength_threshold_stays_linear():
    t = _run_threshold(False, [0.1, 0.9, 0.1], [0, 500, 1000])
    assert t == pytest.approx([0.1, 0.5, 0.9])


def test_lower_statistic_with_negative_values_stays_linear():
    # (array, "lower") with negative values (the strongest): no log scale,
    # so the slider can still filter among them.
    t = _run_threshold(True, [-5.0, 3.0, 1.0], [0, 250, 500, 750, 1000])
    assert t == pytest.approx([3.0, 1.0, -1.0, -3.0, -5.0])


SCALE_RE = re.compile(r"(  function scaleInfo\(s\) \{.*?)\n  function showScale", re.S)


def test_colour_scale_is_log_only_for_values_in_the_unit_interval():
    page = plot_interactive(empty()).to_html()
    fn = SCALE_RE.search(page)
    assert fn is not None
    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed: colour scale checked statically only")
    cases = {
        "p": [1e-8, 0.01, 0.5],
        "pz": [0.0, 1e-6, 1e-2],
        "low": [-4.0, 0.0, 6.0],
        "big": [2.0, 50.0],
    }
    script = (
        "var lower = {p: true, pz: true, low: true, big: true};\n"
        "function own(o, k) { return Object.prototype.hasOwnProperty.call(o, k); }\n"
        "function T() { return {mid: 0, pos: 1, neg: -1}; }\n"
        "function mix(a, b, f) { return f; }\n"
        f"var cases = {json.dumps(cases)}, out = {{}};\n"
        + fn.group(1)
        + "\nObject.keys(cases).forEach(function (s) {\n"
        "  DATA = {edges: [{lags: cases[s].map(function (v) {\n"
        "    var st = {}; st[s] = v; return {stats: st}; })}]};\n"
        "  var info = scaleInfo(s);\n"
        "  out[s] = [info.kind, cases[s].map(function (v) {\n"
        "    return statColor(info, s, v); })];\n"
        "});\nconsole.log(JSON.stringify(out));\n"
    )
    out = json.loads(
        subprocess.run(
            [node, "-e", "var DATA;\n" + script],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    assert out["p"][0] == "log" and out["p"][1][0] == pytest.approx(1.0)
    # An exact 0 must not stretch the scale to 1e-300: it runs up to the
    # smallest positive p-value, and the 0 gets the full colour.
    assert out["pz"] == ["log", pytest.approx([1.0, 1.0, 2 / 6])]
    # Smaller is stronger, linear, every fraction in [0, 1].
    assert out["low"] == ["low", pytest.approx([1.0, 0.6, 0.0])]
    assert out["big"] == ["low", pytest.approx([1.0, 0.0])]


def test_loader_retries_after_an_inlined_library_fails(tmp_path):
    # A local js_source that does not define cytoscape: the shared promise
    # rejects, and the next viewer on the page must try again rather than
    # reuse the rejected promise.
    lib = tmp_path / "broken.js"
    lib.write_text("var notCytoscape = 1;")
    out = plot_interactive(empty(), js_source=lib)._repr_html_()
    loader = re.search(
        r"<script>(\(function \(\) \{\n  var SRC = .*?)</script>", out, re.S
    )
    assert loader is not None
    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed: loader checked statically only")
    script = (
        "var window = {}, document = {\n"
        "  getElementById: function () { return {getAttribute: function () {\n"
        "    return null; }, textContent: 'var notCytoscape = 1;'}; },\n"
        "  createElement: function () { return {}; },\n"
        "  head: {appendChild: function () {}}};\n"
        + loader.group(1)
        + "\nvar first = window.__causaltsCytoscape;\n"
        "first.then(null, function () {}).then(function () {\n"
        "  setTimeout(function () {\n"
        "    console.log(JSON.stringify({wasSet: !!first,\n"
        "      cleared: window.__causaltsCytoscape === null}));\n"
        "  }, 0);\n"
        "});\n"
    )
    res = json.loads(
        subprocess.run(
            [node, "-e", script], capture_output=True, text=True, check=True
        ).stdout
    )
    assert res == {"wasSet": True, "cleared": True}


LIBCODE_RE = re.compile(r"(function libCode\(\) \{.*?\n  \})\n", re.S)


def test_loader_runs_an_inlined_library_and_keeps_it_for_download(tmp_path):
    # Inline in a notebook (and in Colab, which drops script ids) the loader
    # runs a local library itself, and "Download HTML > Offline" gets the
    # same code back from what the loader recorded for this viewer.
    code = "window.cytoscape = function () {};\nvar s = '</script>'; // {\n"
    lib = tmp_path / "cy.js"
    lib.write_text(code)
    out = plot_interactive(empty(), js_source=lib)._repr_html_()
    uid = ROOT_RE.search(out).group(1)
    loader = re.search(r"<script>(.*?)</script>", out, re.S).group(1)
    lib_code = LIBCODE_RE.search(out)
    assert lib_code is not None
    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed: loader checked statically only")
    script = (
        "var window = globalThis, document = {head: {appendChild: function () {}},\n"
        "  createElement: function () { return {}; },\n"
        "  getElementById: function () { return null; }};\n"
        + loader
        + f'\nvar LIB = window.__causaltsLibs["{uid}"], lib = null;\n'
        "function libSrc() { return LIB.src; }\n"
        + lib_code.group(1)
        + "\nwindow.__causaltsCytoscape.then(function (cy) {\n"
        "  console.log(JSON.stringify({loaded: typeof cy, src: LIB.src,\n"
        "    code: libCode()}));\n"
        "});\n"
    )
    res = json.loads(
        subprocess.run(
            [node, "-e", script], capture_output=True, text=True, check=True
        ).stdout
    )
    # The code comes back as embedded: "</script" stays escaped.
    assert res == {
        "loaded": "function",
        "src": None,
        "code": code.replace("</script", "<\\/script"),
    }


TIPPOS_RE = re.compile(r"(function tipPos\(.*?\n  \})\n", re.S)


def test_tooltip_stays_inside_the_frame():
    # A wide edge tooltip near the right edge of a 700 px frame must flip
    # left of the pointer instead of running off the side.
    page = plot_interactive(empty()).to_html()
    assert "max-width: min(480px, calc(100% - 8px))" in page
    fn = TIPPOS_RE.search(page)
    assert fn is not None
    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed: tooltip position checked statically only")
    cases = [
        [100, 100, 200, 80, 700, 600],  # room: down-right of the pointer
        [600, 100, 300, 80, 700, 600],  # right edge: flips left
        [100, 560, 200, 80, 700, 600],  # bottom edge: flips up
        [300, 300, 690, 80, 700, 600],  # nearly frame-wide: clamped inside
        [50, 50, 300, 80, 700, 600],  # near the top-left: no flip
    ]
    script = (
        fn.group(1) + f"\nconsole.log(JSON.stringify({json.dumps(cases)}.map("
        "function (c) { return tipPos.apply(null, c); })));\n"
    )
    out = subprocess.run(
        [node, "-e", script], capture_output=True, text=True, check=True
    ).stdout
    got = json.loads(out)
    assert got == [[114, 114], [286, 114], [114, 466], [4, 314], [64, 64]]
    for (x, y, w, h, W, H), (left, top) in zip(cases, got):
        assert 0 <= left and left + w <= W and 0 <= top and top + h <= H


@pytest.mark.parametrize("bad", [[1, 2, 3], [0, -1, 2], [0, 1, 1], [0, 1.5, 2]])
def test_lag_array_must_start_at_zero_with_distinct_positive_lags(bad):
    with pytest.raises(ValueError, match="lag_array must be"):
        plot_interactive(empty(), lag_array=bad)


def test_lag_array_may_be_unordered_like_a_cdnots_lag_list():
    g = empty(2, 3)
    g[0, 1, 1] = g[0, 1, 2] = "-->"  # slots 1, 2 hold lags 3, 1
    data = embedded(plot_interactive(g, lag_array=[0, 3, 1]))
    assert data["edges"][0]["label"] == "1,3"
    ts = embedded(plot_interactive(g, mode="time_series", lag_array=[0, 3, 1]))
    joins = {(e["source"], e["target"], e["lags"][0]["lag"]) for e in ts["edges"]}
    assert ("n0_3", "n1_0", 3) in joins and ("n0_1", "n1_0", 1) in joins
    assert all(int(s[3:]) - int(t[3:]) == lag for s, t, lag in joins)


def test_unoriented_lag0_pair_shows_the_stronger_direction():
    # CEDAR stores one Cond1 statistic per direction; o-o shows the stronger.
    g = empty(2, 1)
    g[0, 1, 0] = g[1, 0, 0] = "o-o"
    p = np.full(g.shape, np.nan)
    p[0, 1, 0], p[1, 0, 0] = 0.2, 1e-5
    s = np.full(g.shape, np.nan)
    s[0, 1, 0], s[1, 0, 0] = -0.6, 0.3
    data = embedded(plot_interactive(g, edge_stats={"p-value": p, "strength": s}))
    assert data["edges"][0]["lags"][0]["stats"] == {"p-value": 1e-5, "strength": -0.6}


def test_one_way_lag0_edge_keeps_a_missing_statistic_missing():
    # A CEDAR required lag-0 edge is untested: NaN in its own cell, while the
    # reverse cell holds 1.0. The tooltip must show it as missing.
    g = empty(2, 1)
    g[0, 1, 0], g[1, 0, 0] = "-->", "<--"
    p = np.full(g.shape, np.nan)
    p[1, 0, 0] = 1.0
    data = embedded(plot_interactive(g, edge_stats={"p-value": p}))
    assert data["edges"][0]["lags"][0]["stats"] == {}


# ---------------------------------------------------------------------------
# wheel zoom, settings, positions, offline saving, themes, layouts, loops
# ---------------------------------------------------------------------------


def test_wheel_zoom_starts_off_in_the_page():
    page = plot_interactive(empty()).to_html()
    assert "userZoomingEnabled: false" in page
    assert "Click the graph or the magnifier to zoom with the wheel" in page
    assert 'evt.key === "Escape"' in page


def test_default_settings_are_embedded():
    data = embedded(plot_interactive(empty()))
    assert data["settings"] == DEFAULT_SETTINGS


def test_settings_from_dict_and_json_file(tmp_path):
    cfg = {"theme": "dark", "node_size": 40, "label_position": "inside"}
    data = embedded(plot_interactive(empty(), settings=cfg))
    assert data["settings"]["theme"] == "dark"
    assert data["settings"]["node_size"] == 40.0
    assert data["settings"]["label_position"] == "inside"
    path = tmp_path / "s.json"
    path.write_text(json.dumps(data["settings"]))
    again = embedded(plot_interactive(empty(), settings=str(path)))
    assert again["settings"] == data["settings"]  # exported settings round-trip


@pytest.mark.parametrize(
    "bad, match",
    [
        ({"colour": "red"}, r"unknown settings \['colour'\]"),
        ({"theme": "blue"}, r"settings\['theme'\] must be one of"),
        ({"node_size": 0}, r"settings\['node_size'\] must be a number"),
        ({"node_size": True}, r"settings\['node_size'\] must be a number"),
        ({"edge_color_value": "red"}, "must be a colour"),
        ({"tooltip_fields": "lag"}, "must be None or a list"),
        ({"self_loops": 1}, "must be True or False"),
    ],
)
def test_settings_reject_unknown_keys_and_bad_values(bad, match):
    with pytest.raises(ValueError, match=match):
        plot_interactive(empty(), settings=bad)


def test_settings_ranges_match_the_panel_sliders():
    # A value the slider cannot show would snap to its end on the first nudge.
    from causalts.plotting.interactive import _RANGES

    page = plot_interactive(empty()).to_html()
    for key, (lo, hi) in _RANGES.items():
        m = re.search(
            rf'id="s-{key}-[0-9a-f]+" type="range" min="([\d.]+)" ' r'max="([\d.]+)"',
            page,
        )
        assert m is not None, key
        assert (float(m.group(1)), float(m.group(2))) == (lo, hi)
    with pytest.raises(ValueError, match=r"settings\['node_size'\] must be"):
        plot_interactive(empty(), settings={"node_size": 150})
    view = plot_interactive(empty(), settings={"edge_width": 0.3 + 0.5})
    assert embedded(view)["settings"]["edge_width"] == 0.8


def test_keyword_arguments_override_settings():
    g = empty(2)
    data = embedded(
        plot_interactive(
            g,
            settings={"theme": "dark", "self_loops": True},
            theme="auto",
            self_loops=False,
        )
    )
    assert data["settings"]["theme"] == "auto"
    assert data["settings"]["self_loops"] is False
    with pytest.raises(ValueError, match="theme"):
        plot_interactive(g, theme="sepia")


def test_hidden_self_loops_stay_in_the_data_for_the_toggle():
    g = empty(2)
    g[0, 0, 1] = "-->"
    data = embedded(plot_interactive(g, self_loops=False))
    assert data["settings"]["self_loops"] is False
    assert [(e["source"], e["target"]) for e in data["edges"]] == [("n0", "n0")]


UNITPOS_RE = re.compile(r"(function unitPositions\(list\) \{.*?\n  \})\n", re.S)


def _export_positions(view):
    """What the page's "Export positions" button writes, run under node."""
    page = view.to_html()
    fn = UNITPOS_RE.search(page)
    assert fn is not None
    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed: position export not run")
    data = parsed(DATA_RE.findall(page)[0])
    nodes = [[n["name"], n["pos"]["x"], n["pos"]["y"]] for n in data["nodes"]]
    script = (
        fn.group(1)
        + f"\nconsole.log(JSON.stringify(unitPositions({json.dumps(nodes)})));\n"
    )
    out = subprocess.run(
        [node, "-e", script], capture_output=True, text=True, check=True
    ).stdout
    return json.loads(out)


def test_exported_positions_round_trip_through_layout(tmp_path):
    g = empty(4, 2)
    g[0, 1, 1] = g[1, 2, 1] = "-->"
    names = ["a", "__proto__", "constructor", "d"]  # prototype names stay keys
    given = {"a": (0, 0), "__proto__": (4, 1), "constructor": (2, 3), "d": (1, 2)}
    view = plot_interactive(g, var_names=names, layout=given)
    exported = _export_positions(view)
    assert set(exported) == set(names)
    # Unit square, y up, one scale factor: x spans 0..4 -> 0..1, y 0..3 -> 0..0.75.
    assert exported["a"] == [0, 0] and exported["__proto__"] == [1, 0.25]
    assert exported["constructor"] == pytest.approx([0.5, 0.75])
    path = tmp_path / "positions.json"
    path.write_text(json.dumps(exported))
    loaded = load_positions(path)
    again = plot_interactive(g, var_names=names, layout=loaded)

    def xy(v):
        return [c for n in embedded(v)["nodes"] for c in (n["pos"]["x"], n["pos"]["y"])]

    assert xy(again) == pytest.approx(xy(view))
    assert _export_positions(again) == exported


def test_load_positions_for_plot_graph(tmp_path):
    path = tmp_path / "positions.json"
    path.write_text(json.dumps({"b": [1.0, 0.5], "a": [0.0, 0.0], "c": [0.5, 1.0]}))
    pos = load_positions(path, fmt="plot_graph", var_names=["a", "b", "c"])
    assert set(pos) == {"x", "y"}
    np.testing.assert_allclose(pos["x"], [-1.0, 1.0, 0.0])
    np.testing.assert_allclose(pos["y"], [-1.0, 0.0, 1.0])
    in_file_order = load_positions(path, fmt="plot_graph")
    np.testing.assert_allclose(in_file_order["x"], [1.0, -1.0, 0.0])
    with pytest.raises(ValueError, match="no position for"):
        load_positions(path, fmt="plot_graph", var_names=["a", "z"])
    with pytest.raises(ValueError, match="fmt must be"):
        load_positions(path, fmt="svg")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from causalts.plotting import plot_graph

    graph = np.zeros((3, 3, 2), dtype=int)
    graph[0, 1, 1] = 1
    fig, ax = plot_graph(graph, var_names=["a", "b", "c"], node_pos=pos)[:2]
    plt.close(fig)


def test_load_positions_rejects_bad_entries(tmp_path):
    path = tmp_path / "positions.json"
    path.write_text(json.dumps({"a": [0, "x"]}))
    with pytest.raises(ValueError, match=r"\[x, y\] pair"):
        load_positions(path)


# --- offline: Cytoscape.js download, hash check, cache (no network) ----------

FAKE_JS = b"window.cytoscape = function () {};\n"


@pytest.fixture
def fake_cdn(monkeypatch, tmp_path):
    """Replace the download with a counter; the pinned hash matches FAKE_JS."""
    calls = []

    def download(url, timeout=30):
        calls.append(url)
        return FAKE_JS

    monkeypatch.setattr(interactive, "_download", download)
    monkeypatch.setattr(interactive, "CYTOSCAPE_SRI", interactive._sri(FAKE_JS))
    monkeypatch.setenv("CAUSALTS_CACHE_DIR", str(tmp_path / "cache"))
    return calls


def test_fetch_cytoscape_downloads_once_and_caches(fake_cdn, tmp_path):
    path = fetch_cytoscape()
    assert path.startswith(str(tmp_path / "cache"))
    with open(path, "rb") as fh:
        assert fh.read() == FAKE_JS
    assert fetch_cytoscape() == path
    assert fake_cdn == [CYTOSCAPE_CDN]  # the second call read the cache


def test_fetch_cytoscape_rejects_a_hash_mismatch(monkeypatch, tmp_path):
    monkeypatch.setattr(interactive, "_download", lambda url, timeout=30: b"evil")
    with pytest.raises(RuntimeError, match="does not match its pinned SRI hash"):
        fetch_cytoscape(cache_dir=tmp_path)
    assert list(tmp_path.iterdir()) == []  # nothing cached


def test_fetch_cytoscape_redownloads_a_tampered_cache(fake_cdn, tmp_path):
    path = fetch_cytoscape()
    with open(path, "wb") as fh:
        fh.write(b"tampered")
    assert fetch_cytoscape() == path
    with open(path, "rb") as fh:
        assert fh.read() == FAKE_JS
    assert len(fake_cdn) == 2


def test_fetch_cytoscape_download_error_says_how_to_pass_a_file(monkeypatch, tmp_path):
    def fail(url, timeout=30):
        raise OSError("no route to host")

    monkeypatch.setattr(interactive, "_download", fail)
    with pytest.raises(RuntimeError, match="no route to host") as err:
        fetch_cytoscape(cache_dir=tmp_path)
    assert "js_source='path/to/cytoscape.min.js'" in str(err.value)


def test_save_offline_embeds_the_library(fake_cdn, tmp_path):
    g = empty(2)
    g[0, 1, 1] = "-->"
    view = plot_interactive(g)
    online = tmp_path / "online.html"
    view.save(online)
    assert f'src="{CYTOSCAPE_CDN}"' in online.read_text(encoding="utf-8")
    assert fake_cdn == []  # online saving never downloads
    offline = tmp_path / "offline.html"
    view.save(offline, offline=True)
    page = offline.read_text(encoding="utf-8")
    assert "window.cytoscape = function" in page
    assert re.search(r"<script[^>']*\bsrc=", page) is None
    assert fake_cdn == [CYTOSCAPE_CDN]


def test_save_offline_with_a_local_file_does_not_download(fake_cdn, tmp_path):
    js = tmp_path / "cy.js"
    js.write_text("window.cytoscape = 1; // local\n")
    view = plot_interactive(empty(), js_source=str(js))
    assert "// local" in view.to_html(offline=True)
    assert fake_cdn == []
    with pytest.raises(ValueError, match="offline=True embeds"):
        plot_interactive(empty(), js_source="https://example.org/cy.js").to_html(
            offline=True
        )


def test_auto_theme_reads_the_notebook_body_and_the_os():
    view = plot_interactive(empty(), theme="auto")
    for out in (view._repr_html_(), view.to_html()):
        assert 'getAttribute("data-jp-theme-light")' in out
        assert '"vscode-dark"' in out
        assert "prefers-color-scheme: dark" in out
        assert "causaltsTheme" not in out  # no frame to post messages to


TOOLBAR = [
    ("png", "Download PNG"),
    ("dl", "Download HTML"),
    ("pos", "Export node positions"),
    ("zoom", "Wheel zoom"),
    ("mode-pan", "Pan mode"),
    ("mode-move", "Move nodes mode"),
    ("mode-box", "Box select mode"),
    ("zin", "Zoom in"),
    ("zout", "Zoom out"),
    ("fit", "Fit graph"),
    ("home", "Reset view"),
    ("filter", "Filters"),
    ("set", "Settings"),
]


def test_corner_toolbar_has_every_tool_in_order():
    page = plot_interactive(empty()).to_html()
    bar = re.search(
        r'<div id="bar-[0-9a-f]+" role="toolbar".*?\n  </div>\n', page, re.S
    )
    assert bar is not None
    buttons = re.findall(r'<button id="([a-z-]+)-[0-9a-f]+"([^>]*)>', bar.group(0))
    assert [b[0] for b in buttons] == [t[0] for t in TOOLBAR]
    for (bid, attrs), (_, label) in zip(buttons, TOOLBAR):
        assert f'aria-label="{label}"' in attrs, bid
        assert re.search(r'title="[^"]+"', attrs), bid
    # Four groups: export | mode | view | panels.
    assert bar.group(0).count('<div class="grp">') == 4
    # Panels behind the bar, one open at a time; filters moved into one.
    for pop in ("dl-pop", "filter-pop", "set-pop"):
        assert re.search(rf'<div class="pop" id="{pop}-[0-9a-f]+" hidden>', page)
    filt = re.search(r'id="filter-pop-.*?</div>\n  <div class="pop"', page, re.S).group(
        0
    )
    for el in ("search-", "lags-", "stat-", "thr-", "c-box-"):
        assert el in filt
    assert "Click the graph to zoom" not in page  # no permanent label


def test_toolbar_shows_on_hover_touch_and_open_panels():
    page = plot_interactive(empty()).to_html()
    assert re.search(r"#wrap-[0-9a-f]+:hover #bar-[0-9a-f]+", page)
    assert re.search(
        r"@media \(hover: none\) \{ #bar-[0-9a-f]+ \{ opacity: 1; \} \}", page
    )
    assert 'el("bar").classList.toggle("show", key !== null)' in page


def test_magnifier_click_keeps_the_focus_on_the_graph():
    # Otherwise the graph's blur turns zoom off just before the click toggles
    # it back on, and the magnifier could never turn wheel zoom off.
    page = plot_interactive(empty()).to_html()
    assert (
        'el("zoom").addEventListener("mousedown", function (evt) '
        "{ evt.preventDefault(); });" in page
    )


def test_box_mode_turns_wheel_zoom_off_and_disables_the_magnifier():
    # Box selection needs panning off, and Cytoscape's wheel zoom needs it on:
    # the magnifier must not report a zoom that the wheel would not do.
    page = plot_interactive(empty()).to_html()
    assert 'if (on && mode === "box") { return; }' in page
    body = re.search(r"function setMode\(m\) \{(.*?)\n  \}", page, re.S).group(1)
    assert 'if (m === "box") { setZoom(false); }' in body
    assert 'zb.disabled = m === "box";' in body
    assert re.search(r"#bar-[0-9a-f]+ button:disabled \{ opacity: 0.35;", page)


def test_pan_mode_pans_from_nodes_too():
    # Cytoscape pans only from the background or pannable elements: in pan
    # mode a drag that starts on a node must move the view, not do nothing.
    page = plot_interactive(empty()).to_html()
    body = re.search(r"function setMode\(m\) \{(.*?)\n  \}", page, re.S).group(1)
    assert 'cy.autoungrabify(m === "pan")' in body
    assert (
        'if (m === "pan") { cy.nodes().panify(); } else { cy.nodes().unpanify(); }'
        in body
    )


@pytest.mark.parametrize("label", ["cause", "effect", "lag", "mark"])
def test_statistic_labels_cannot_shadow_tooltip_fields(label):
    g = empty(2)
    g[0, 1, 1] = "-->"
    with pytest.raises(ValueError, match="reserved for the tooltip"):
        plot_interactive(g, edge_stats={label: np.ones(g.shape)})


def test_edge_tooltip_is_bounded_and_a_click_lists_every_lag():
    page = plot_interactive(empty()).to_html()
    assert "var MAX_ROWS = 12;" in page
    assert "click the edge to list all" in page
    assert 'cy.on("tap", "edge"' in page and 'tip.classList.add("pinned")' in page
    css = re.search(r"#tip-[0-9a-f]+ \{[^}]*\}", page).group(0)
    assert "max-height: calc(100% - 8px)" in css


# --- layouts: refine from given positions, pinning ---------------------------


def test_refine_starts_from_a_partial_layout():
    g = empty(4, 2)
    g[0, 1, 1] = g[1, 2, 1] = "-->"
    with pytest.raises(ValueError, match="missing"):
        plot_interactive(g, layout={"X0": (0, 0), "X1": (1, 0)})
    data = embedded(
        plot_interactive(
            g, layout={"X0": (0, 0), "X1": (1, 0)}, layout_refine=True, pinned=["X0"]
        )
    )
    assert data["settings"]["layout"] == "refine"
    assert data["layout"] == "preset"
    pos = {n["name"]: n["pos"] for n in data["nodes"]}
    assert set(pos) == {"X0", "X1", "X2", "X3"}  # the rest get start positions
    assert len({(p["x"], p["y"]) for p in pos.values()}) == 4  # no two stacked
    assert [n["name"] for n in data["nodes"] if n.get("pinned")] == ["X0"]


def test_refine_settings_option_and_bad_pins():
    g = empty(3, 2)
    data = embedded(plot_interactive(g, settings={"layout": "refine"}))
    assert data["settings"]["layout"] == "refine"
    with pytest.raises(ValueError, match="pinned names are not nodes shown"):
        plot_interactive(g, pinned=["nope"])
    with pytest.raises(ValueError, match="layout_refine needs mode='summary'"):
        plot_interactive(g, mode="time_series", layout_refine=True)


GAP_RE = re.compile(r"(function widestGap\(angles\) \{.*?\n  \})\n", re.S)


def test_self_loop_angle_matches_the_static_plot():
    from causalts.plotting._self_loops import _self_loop_angle

    fn = GAP_RE.search(plot_interactive(empty()).to_html())
    assert fn is not None
    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed: loop angle not run")
    rng = np.random.default_rng(3)
    cases = [[], [0.0], [0.0, np.pi / 2]] + [
        sorted(rng.uniform(-np.pi, np.pi, k).tolist()) for k in (2, 3, 5, 8)
    ]
    script = (
        fn.group(1) + f"\nconsole.log(JSON.stringify({json.dumps(cases)}.map("
        "function (a) { return widestGap(a); })));\n"
    )
    got = json.loads(
        subprocess.run(
            [node, "-e", script], capture_output=True, text=True, check=True
        ).stdout
    )
    for angles, (centre, width) in zip(cases, got):
        if not angles:
            # Straight up on screen (y down) = the static plot's pi/2 (y up).
            assert (centre, width) == pytest.approx((-np.pi / 2, 2 * np.pi))
            continue
        pos = {0: (0.0, 0.0)}
        edges = []
        for k, a in enumerate(angles, start=1):
            pos[k] = (float(np.cos(a)), float(np.sin(a)))
            edges.append((0, k, 0.0))
        want_c, want_w = _self_loop_angle(0, pos, edges)
        assert width == pytest.approx(want_w)
        assert np.cos(centre - want_c) == pytest.approx(1.0)


LABEL_SIDE_RE = re.compile(
    r"(var LABEL_SIDES = .*?\n  function labelSide\(angles\) \{.*?\n  \})\n", re.S
)


def test_label_moves_off_an_edge_arriving_from_below():
    """A label below its node would sit over an arrowhead entering from below
    (PKC -> Mek in the API reference graph looked undirected)."""
    fn = LABEL_SIDE_RE.search(plot_interactive(empty()).to_html())
    assert fn is not None
    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed: label side not run")
    p = np.pi
    cases = {
        "no edges": ([], "bottom"),
        "edge from above": ([-p / 2], "bottom"),
        "edge from below": ([p / 2], "top"),
        "45 deg below right": ([p / 4], "top"),
        "below and above": ([p / 2, -p / 2], "right"),
        "below, above, right": ([p / 2, -p / 2, 0.0], "left"),
        "clear of both 60 deg edges": ([p / 6, 5 * p / 6], "bottom"),
    }
    script = (
        fn.group(1)
        + f"\nconsole.log(JSON.stringify({json.dumps([a for a, _ in cases.values()])}"
        ".map(function (a) { return labelSide(a)[0]; })));\n"
    )
    got = json.loads(
        subprocess.run(
            [node, "-e", script], capture_output=True, text=True, check=True
        ).stdout
    )
    assert dict(zip(cases, got)) == {k: want for k, (_, want) in cases.items()}


def test_moved_label_styles_only_for_labels_below():
    below = plot_interactive(empty()).to_html()
    for cls in ("lbl-top", "lbl-right", "lbl-left"):
        assert f'"node.{cls}"' in below
    # The style rules are guarded by the setting, so "inside" and "hidden"
    # keep their own placement.
    assert 'if (S.label_position === "below") {\n      // A label moved off' in below


def test_labels_are_placed_in_the_time_series_view_too():
    page = plot_interactive(empty(), mode="time_series").to_html()
    body = page[page.index("function updateLoops() {") :]
    body = body[: body.index("function scheduleLoops")]
    # Only the self-loop part is limited to the summary view, and it comes
    # after the label is placed.
    assert "if (!SUMMARY) { return; }" not in body
    assert body.index('n.toggleClass("lbl-left"') < body.index("if (!SUMMARY ||")


def test_time_series_lag0_links_arc_beside_the_column():
    g = empty(3, 2)
    g[0, 2, 0], g[2, 0, 0] = "o-o", "o-o"
    g[0, 1, 1] = "-->"
    data = embedded(plot_interactive(g, mode="time_series"))
    ys = sorted({n["pos"]["y"] for n in data["nodes"]})
    assert np.diff(ys).min() >= 150  # rows have room for the arcs
    arcs = [e for e in data["edges"] if e["lags"][0]["lag"] == 0]
    assert arcs and all(e.get("arc") and e["cpd"] != 0 for e in arcs)
    assert not any(e.get("arc") for e in data["edges"] if e["lags"][0]["lag"])
    page = plot_interactive(g, mode="time_series").to_html()
    assert '"control-point-weights": "0.2 0.8"' in page


# --- p-value columns in edge_stats -------------------------------------------


@pytest.mark.parametrize(
    "name, lower, warns",
    [
        ("pvalue", True, False),
        ("pval", True, False),
        ("P-value", True, False),
        ("p_value", True, False),
        ("p value", True, False),
        # Plurals, e.g. statsmodels' `pvalues`.
        ("pvalues", True, False),
        ("pvals", True, False),
        ("P-values", True, False),
        ("p_values", True, False),
        ("p values", True, False),
        # Ambiguous: persistence "P", partial correlation "p_corr", edge
        # probability "p_edge" all sit in [0, 1] with high meaning strong.
        ("p", False, True),
        ("P", False, True),
        ("p max", False, True),
        ("pval_min", False, True),
        ("pvalues_lag0", False, True),
        ("p_corr", False, True),
        ("p_edge", False, True),
        ("P-value (lag 0)", False, True),
        ("persistence", False, False),
        ("pmax", False, False),
        ("strength", False, False),
    ],
)
def test_p_value_names_are_detected_only_when_unambiguous(name, lower, warns):
    g = empty(2)
    g[0, 1, 1] = "-->"
    vals = np.full(g.shape, np.nan)
    vals[0, 1, 1] = 0.01
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        data = embedded(plot_interactive(g, edge_stats={name: vals}))
    assert (name in data["lowerIsStronger"]) is lower
    hints = [w for w in caught if "pass (array, 'pvalue')" in str(w.message)]
    assert bool(hints) is warns
    if warns:
        forced = embedded(plot_interactive(g, edge_stats={name: (vals, "pvalue")}))
        assert forced["lowerIsStronger"] == [name]


def test_p_value_name_outside_unit_interval_stays_a_strength():
    g = empty(2)
    g[0, 1, 1] = "-->"
    vals = np.full(g.shape, np.nan)
    vals[0, 1, 1] = -0.4
    with pytest.warns(UserWarning, match="outside \\[0, 1\\]"):
        data = embedded(plot_interactive(g, edge_stats={"pvalue": vals}))
    assert data["lowerIsStronger"] == []
    forced = embedded(plot_interactive(g, edge_stats={"pvalue": (vals, "pvalue")}))
    assert forced["lowerIsStronger"] == ["pvalue"]


def test_edge_stats_kind_declares_lower_is_stronger():
    g = empty(2, 1)
    g[0, 1, 0] = g[1, 0, 0] = "o-o"
    a = np.full(g.shape, np.nan)
    a[0, 1, 0], a[1, 0, 0] = 0.2, 1e-5
    data = embedded(
        plot_interactive(
            g, edge_stats={"worst": (a, "pvalue"), "pval": (a, "strength")}
        )
    )
    assert data["lowerIsStronger"] == ["worst"]
    # The unoriented pair shows the stronger cell: the smaller p-value, but
    # the larger |value| for the column declared a strength.
    assert data["edges"][0]["lags"][0]["stats"] == {"worst": 1e-5, "pval": 0.2}
    with pytest.raises(ValueError, match="kind must be one of"):
        plot_interactive(g, edge_stats={"q": (a, "smaller")})


def test_custom_p_value_column_filters_on_a_log_scale():
    # The page's slider and filter read lowerIsStronger: keep p <= threshold,
    # log-scale steps (checked under node by the threshold tests above).
    g = empty(3, 2)
    g[0, 1, 1] = g[1, 2, 1] = "-->"
    p = np.full(g.shape, np.nan)
    p[0, 1, 1], p[1, 2, 1] = 1e-9, 0.3
    page = plot_interactive(g, edge_stats={"p max": (p, "pvalue")}).to_html()
    data = parsed(DATA_RE.findall(page)[0])
    assert data["lowerIsStronger"] == ["p max"]
    assert "return lower[s] ? v <= t : Math.abs(v) >= t;" in page
    t = _run_threshold(True, [1e-9, 0.3, 1e-9], [0, 500, 1000])
    assert t[0] == 0.3 and t[2] == 1e-9
    assert t[1] == pytest.approx(10 ** ((np.log10(0.3) - 9) / 2), rel=1e-2)


def _crossings(data):
    pos = {n["id"]: (n["pos"]["x"], n["pos"]["y"]) for n in data["nodes"]}
    segs = {
        tuple(sorted((e["source"], e["target"])))
        for e in data["edges"]
        if e["source"] != e["target"]
    }
    segs = [(pos[a], pos[b], {a, b}) for a, b in segs]

    def ccw(a, b, c):
        return (c[1] - a[1]) * (b[0] - a[0]) > (b[1] - a[1]) * (c[0] - a[0])

    count = 0
    for k, (a, b, ends) in enumerate(segs):
        for c, d, ends2 in segs[k + 1 :]:
            if ends & ends2:
                continue
            if ccw(a, c, d) != ccw(b, c, d) and ccw(a, b, c) != ccw(a, b, d):
                count += 1
    return count


def test_small_sparse_graph_gets_an_edge_aware_layout_not_a_circle():
    # Six variables, 16 links, several at lag 0: a circle crosses its edges.
    g = np.zeros((6, 6, 3), dtype=int)
    for i, j, k in [
        (0, 1, 1),
        (1, 2, 1),
        (2, 3, 1),
        (3, 4, 1),
        (4, 5, 1),
        (0, 2, 2),
        (1, 3, 2),
        (2, 4, 2),
        (3, 5, 2),
        (0, 0, 1),
        (1, 1, 1),
        (5, 5, 1),
    ]:
        g[i, j, k] = 1
    for i, j in [(0, 1), (2, 3), (4, 5), (1, 4)]:
        g[i, j, 0] = 1  # lag-0 links (read as -->)
    data = embedded(plot_interactive(g))
    assert data["layout"] == "preset"
    circle = embedded(plot_interactive(g, layout="circle"))
    assert circle["layout"] == "circle"
    # Same positions as the circle Cytoscape would draw: crossings counted
    # on a unit circle in node order.
    for k, n in enumerate(circle["nodes"]):
        n["pos"] = {"x": np.cos(2 * np.pi * k / 6), "y": np.sin(2 * np.pi * k / 6)}
    assert _crossings(data) < _crossings(circle)


def test_reap_lag0_placeholders_are_not_statistics():
    # REAP's shrink never tests lag 0: edge_pvalue / edge_strength hold 1.0 /
    # 0.0 there, while the contemporaneous step's lag-0 edges are drawn.
    cg = np.zeros((2, 2, 2), dtype=int)
    cg[0, 1, 0] = 1
    cg[0, 1, 1] = 1
    pv, st = np.ones(cg.shape), np.zeros(cg.shape)
    pv[0, 1, 1], st[0, 1, 1] = 1e-6, 0.4
    res = _Result(
        cg,
        ["A", "B"],
        edge_pvalue=pv,
        edge_strength=st,
        contemporaneous_result=object(),
    )
    lags = {
        r["lag"]: r["stats"]
        for r in embedded(res.plot_interactive())["edges"][0]["lags"]
    }
    assert lags[0] == {}  # untested: missing, so the slider never hides it
    assert lags[1] == {"p-value": 1e-6, "strength": 0.4}
    # Without a contemporaneous step the values are read as they are.
    plain = _Result(cg, ["A", "B"], edge_pvalue=pv, edge_strength=st)
    lags = {
        r["lag"]: r["stats"]
        for r in embedded(plain.plot_interactive())["edges"][0]["lags"]
    }
    assert lags[0] == {"p-value": 1.0, "strength": 0.0}


@pytest.mark.parametrize("mask", [[False, False, True], [True, False, False]])
def test_c_nodes_rejects_a_boolean_mask(mask):
    with pytest.raises(ValueError, match="c_nodes not in var_names"):
        plot_interactive(empty(), c_nodes=mask)


LISTEN_RE = re.compile(
    r"(  function listen\(.*?\n  function teardown\(\) \{.*?\n  \}\n)", re.S
)


def test_teardown_removes_the_color_scheme_listener():
    # The prefers-color-scheme listener must go through listen() so teardown
    # drops it (a live MediaQueryList would keep the detached viewer alive).
    page = plot_interactive(empty()).to_html()
    assert 'listen(dark, "change", onScheme)' in page
    fns = LISTEN_RE.search(page)
    assert fns is not None
    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed: listener cleanup checked statically only")
    script = (
        "var root={isConnected:true},hostObs=null,cy=null,offs=[];\n"
        + fns.group(1)
        + "function modern(){var l=[];return {l:l,"
        "addEventListener:function(t,f){l.push(f);},"
        "removeEventListener:function(t,f){l.splice(l.indexOf(f),1);}};}\n"
        "function legacy(){var l=[];return {l:l,"
        "addListener:function(f){l.push(f);},"
        "removeListener:function(f){l.splice(l.indexOf(f),1);}};}\n"
        "var a=modern(),b=legacy(),hits=0;\n"
        "listen(a,'change',function(){hits++;});listen(b,'change',function(){hits++;});\n"
        "a.l[0]({});b.l[0]({});var before=[a.l.length,b.l.length,hits];\n"
        "root.isConnected=false;a.l[0]({});\n"
        "console.log(JSON.stringify([before,[a.l.length,b.l.length,hits]]));\n"
    )
    out = subprocess.run(
        [node, "-e", script], capture_output=True, text=True, check=True
    ).stdout
    assert json.loads(out) == [[1, 1, 2], [0, 0, 2]]
