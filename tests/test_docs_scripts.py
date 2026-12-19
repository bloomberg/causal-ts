# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for the Docs CI helper scripts in docs/scripts/."""

import importlib.util
import json
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "docs" / "scripts"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --- check_internal_links ---------------------------------------------------


@pytest.fixture
def links():
    return _load("check_internal_links")


def _site(tmp_path, pages):
    for rel, body in pages.items():
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"<html><body>{body}</body></html>", encoding="utf-8")
    return tmp_path


def test_internal_links_pass(tmp_path, links):
    site = _site(
        tmp_path,
        {
            "index.html": '<a href="sub/page.html#sec">x</a><a href="#top">t</a>'
            '<p id="top"></p><a href="https://example.com/missing">ext</a>',
            "sub/page.html": '<h2 id="sec">S</h2><a href="../index.html">up</a>'
            '<img src="../img.png">',
            "img.png": "",
        },
    )
    n_links, problems = links.check(site)
    assert n_links == 4
    assert not problems


def test_internal_links_report_missing_file_and_anchor(tmp_path, links):
    site = _site(
        tmp_path,
        {
            "index.html": '<a href="nope.html">x</a><a href="page.html#gone">y</a>',
            "page.html": '<h2 id="sec">S</h2>',
        },
    )
    _, problems = links.check(site)
    found = " ".join(problems["index.html"])
    assert "missing file nope.html" in found
    assert "missing anchor page.html#gone" in found
    assert links.main([str(site)]) == 1


# --- check_version ----------------------------------------------------------


def test_pyproject_version_reads_project_table(tmp_path):
    version = _load("check_version")
    toml = tmp_path / "pyproject.toml"
    toml.write_text(
        '[build-system]\nversion = "9"\n\n[project]\nname = "x"\n'
        'version = "1.2.3"\n\n[tool.x]\nversion = "0"\n',
        encoding="utf-8",
    )
    assert version.pyproject_version(toml) == "1.2.3"


def test_footer_version(tmp_path):
    version = _load("check_version")
    (tmp_path / "index.html").write_text(
        '<p class="build-info">\n  Causal-TS 0.28.1 (abc1234)\n</p>', encoding="utf-8"
    )
    assert version.footer_version(tmp_path) == "0.28.1"


# --- run_notebooks ----------------------------------------------------------


@pytest.fixture
def runner():
    # The runner imports nbformat at module level; it ships in the dev extra.
    pytest.importorskip("nbformat")
    return _load("run_notebooks")


def _nb(*cells, metadata=None):
    nbformat = pytest.importorskip("nbformat")

    nb = nbformat.v4.new_notebook(metadata=metadata or {})
    for outputs in cells:
        cell = nbformat.v4.new_code_cell("x = 1")
        cell.outputs = [nbformat.from_dict(o) for o in outputs]
        nb.cells.append(cell)
    return nb


def _stdout(text):
    return {"output_type": "stream", "name": "stdout", "text": text}


def _image(text="<Figure size 640x480 with 1 Axes>"):
    return {
        "output_type": "display_data",
        "data": {"image/png": "iVBORw0KGgo=", "text/plain": text},
        "metadata": {},
    }


def test_execution_mark(runner):
    assert runner.execution_mark(_nb()) == (None, None)
    marked = _nb(metadata={"execution": {"skip_ci": True, "reason": "needs a GPU"}})
    assert runner.execution_mark(marked) == ("skip_ci", "needs a GPU")
    no_reason = _nb(metadata={"execution": {"skip_ci": True}})
    assert runner.execution_mark(no_reason) == ("skip_ci", "no reason given")
    slow = _nb(metadata={"execution": {"slow": True, "reason": "about 5 min"}})
    assert runner.execution_mark(slow) == ("slow", "about 5 min")
    both = _nb(metadata={"execution": {"slow": True, "skip_ci": True}})
    assert runner.execution_mark(both)[0] == "skip_ci"


def test_every_notebook_runs_or_says_why_not(runner):
    import nbformat

    notebooks = runner.discover_notebooks()
    assert ROOT / "tutorial.ipynb" in notebooks
    for path in notebooks:
        meta = nbformat.read(path, as_version=4).metadata.get("execution", {})
        if meta.get("skip_ci") or meta.get("slow"):
            assert meta.get("reason"), path
        # skip_ci is for notebooks a CPU runner cannot run; slow ones say slow.
        if meta.get("skip_ci"):
            assert not meta["reason"].lower().startswith("slow"), path


def test_noise_is_ignored(runner):
    stored = _nb(
        [
            _stdout("took 1.23 s\n<obj at 0x7f00deadbeef>\nr = 0.123456\n"),
            {"output_type": "stream", "name": "stderr", "text": "warning A"},
            _image(),
        ]
    )
    executed = _nb(
        [
            _stdout(
                "  5%|#  | 1/20 [00:01<00:10, 2.0it/s]\r100%|###| 20/20\n"
                "took 9.9 s\n<obj at 0x55aa00112233>\nr = 0.1234567\n"
            ),
            {"output_type": "stream", "name": "stderr", "text": "warning B"},
            _image(),
        ]
    )
    assert runner.compare_outputs(stored, executed) == []


def test_negative_zero_and_float_noise_match(runner):
    assert runner.lines_match("2024-01-05  0  0.855", "2024-01-05 -0  0.855")
    assert runner.lines_match("(0.436, 0.754)", "(0.436, 0.753)", rtol=2e-3)


def test_last_digit_flip_is_noise_only_for_long_numbers(runner):
    assert runner.lines_match("(0.436, 0.754)", "(0.436, 0.753)")
    assert runner.lines_match("p = 0.0123", "p = 0.0124")
    assert runner.lines_match("score 1.235e-05", "score 1.236e-05")
    assert not runner.lines_match("(0.436, 0.754)", "(0.436, 0.752)")
    assert not runner.lines_match("p = 0.04", "p = 0.05")
    assert not runner.lines_match("p = 0.0123", "p = 0.0456")
    assert not runner.lines_match("p = 0.0123", "p = 0.0456")
    assert not runner.lines_match("edges: 3", "nodes: 3")


def test_changed_text_and_image_count_are_reported(runner):
    stored = _nb([_stdout("p-value 0.012\n")], [_image()])
    executed = _nb([_stdout("p-value 0.034\n")], [_image(), _image()])
    diffs = runner.compare_outputs(stored, executed)
    assert [d["code_cell"] for d in diffs] == [0, 1]
    assert "-p-value 0.012" in diffs[0]["diff"]
    assert "+p-value 0.034" in diffs[0]["diff"]
    assert diffs[1]["images"] == [1, 2]
    report = runner.render_report(
        [
            {
                "notebook": "examples/x.ipynb",
                "status": "ok",
                "seconds": 1.0,
                "diffs": diffs,
            }
        ],
        [
            ("examples/y.ipynb", "skip_ci", "needs a GPU"),
            ("examples/z.ipynb", "slow", "about 5 min"),
        ],
    )
    assert "examples/y.ipynb`: needs a GPU" in report
    assert "examples/z.ipynb`: about 5 min" in report
    assert report.index("cannot run in CI") < report.index("y.ipynb")
    assert report.index("slow (`slow`") < report.index("z.ipynb")
    assert "images 1 → 2" in report


def test_execute_one_runs_in_a_fresh_kernel(runner, tmp_path):
    pytest.importorskip("nbclient")
    pytest.importorskip("ipykernel")
    import nbformat

    nb = nbformat.v4.new_notebook()
    nb.cells.append(
        nbformat.v4.new_code_cell("import causalts, os\nprint(os.getcwd())")
    )
    src = tmp_path / "nb" / "demo.ipynb"
    src.parent.mkdir()
    nbformat.write(nb, src)
    before = os.environ.get("PYTHONPATH")
    record = runner.execute_one(src, tmp_path / "out", 120, "python3", 1e-3)
    assert os.environ.get("PYTHONPATH") == before  # only the kernel's env changes
    assert record["status"] == "ok", record.get("error")
    # The stored notebook had no output, so the new print is reported.
    assert record["diffs"] and str(src.parent) in record["diffs"][0]["diff"]
    saved = json.loads((tmp_path / "out" / "executed" / "demo.json").read_text())
    assert saved["notebook"].endswith("demo.ipynb")


def test_stdout_chunk_boundaries_do_not_matter(runner):
    one = _nb([_stdout("First\nSecond\n")])
    two = _nb([_stdout("First\n"), _stdout("Second\n")])
    split_mid_line = _nb([_stdout("Fir"), _stdout("st\nSecond\n")])
    assert runner.compare_outputs(one, two) == []
    assert runner.compare_outputs(one, split_mid_line) == []
    assert runner.compare_outputs(one, _nb([_stdout("First\nThird\n")]))


def test_durations_masked_only_on_timing_lines(runner):
    assert runner.normalize_text("took 12.5 s") == "took <time>"
    assert runner.normalize_text("resampled to 1 h") == "resampled to 1 h"
    assert runner.compare_outputs(
        _nb([_stdout("lag 5 min\n")]), _nb([_stdout("lag 10 min\n")])
    )


def test_elapsed_in_duration_masked_on_any_line(runner):
    stored = _nb([_stdout("Fitted CdnotsResult in 1.78 s\n")])
    executed = _nb([_stdout("Fitted CdnotsResult in 6.89 s\n")])
    assert runner.compare_outputs(stored, executed) == []
    assert runner.normalize_text("fits in 3 min") == "fits in <time>"
    assert runner.normalize_text("resampled in 1 h") == "resampled in 1 h"
    assert runner.compare_outputs(
        _nb([_stdout("Fitted CdnotsResult in 1.78 s, 4 edges\n")]),
        _nb([_stdout("Fitted CdnotsResult in 6.89 s, 5 edges\n")]),
    )


def test_named_notebook_runs_even_if_marked_skip_ci(
    runner, capsys, tmp_path, monkeypatch
):
    import nbformat

    path = (tmp_path / "gpu.ipynb").resolve()
    nbformat.write(
        _nb(metadata={"execution": {"skip_ci": True, "reason": "needs a GPU"}}), path
    )
    assert runner.main([str(path), "--list"]) == 0
    assert f"run   {path}" in capsys.readouterr().out
    monkeypatch.setattr(runner, "discover_notebooks", lambda: [path])
    runner.main(["--list"])
    assert f"skip  {path}: needs a GPU" in capsys.readouterr().out
    runner.main(["--list", "--include-slow"])
    assert f"skip  {path}: needs a GPU" in capsys.readouterr().out
    runner.main(["--list", "--include-skipped"])
    assert f"run   {path}" in capsys.readouterr().out


def test_slow_notebooks_run_only_with_include_slow(
    runner, capsys, tmp_path, monkeypatch
):
    import nbformat

    fast, slow = (tmp_path / "fast.ipynb").resolve(), (tmp_path / "slow.ipynb")
    nbformat.write(_nb(), fast)
    nbformat.write(_nb(metadata={"execution": {"slow": True, "reason": "5 min"}}), slow)
    slow = slow.resolve()
    monkeypatch.setattr(runner, "discover_notebooks", lambda: [fast, slow])
    runner.main(["--list"])
    out = capsys.readouterr().out
    assert f"run   {fast}" in out and f"slow  {slow}: 5 min" in out
    runner.main(["--list", "--include-slow"])
    out = capsys.readouterr().out
    assert f"run   {fast}" in out and f"run   {slow}" in out


def test_partial_report_lists_unfinished_notebooks(runner, tmp_path, monkeypatch):
    summary = tmp_path / "summary.md"
    summary.write_text("stale", encoding="utf-8")
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    record = {"notebook": "a.ipynb", "status": "ok", "seconds": 1.0, "diffs": []}
    runner.write_reports(tmp_path, [record], [], ["b.ipynb"])
    assert (
        "## Not finished\n\n- `b.ipynb`" in (tmp_path / "stale_outputs.md").read_text()
    )
    payload = json.loads((tmp_path / "stale_outputs.json").read_text())
    assert payload["pending"] == ["b.ipynb"]
    assert summary.read_text(encoding="utf-8").startswith("## Notebook execution")
    runner.write_reports(tmp_path, [record], [], [])
    assert "Not finished" not in summary.read_text(encoding="utf-8")


def test_integers_compare_exactly(runner):
    assert not runner.lines_match("rows 1000", "rows 1001")
    assert not runner.lines_match("year 2024", "year 2025")
    assert runner.lines_match("n 0", "n -0")


def test_benchmark_timing_columns_are_masked(runner):
    stored = _nb([_stdout("KCI      0.0101s  0.9449  13.961\n")])
    executed = _nb([_stdout("KCI      0.0230s  0.9449  13.961\n")])
    assert runner.compare_outputs(stored, executed) == []
    changed = _nb([_stdout("KCI      0.0230s  0.8000  13.961\n")])
    assert runner.compare_outputs(stored, changed)
    assert runner.normalize_text("took 12ms") == "took <time>"
    for real in ("the 1990s", "freq 5s", "100s of samples"):
        assert runner.normalize_text(real) == real


def test_metadata_timing_columns_mask_printed_text_tables(runner):
    # Right-aligned under the header, as DataFrame.to_string() prints it.
    table = " method   F1      Time\n t_test 0.93 {:>9}\n   circ 0.56 {:>9}\n"
    stored = _nb([_stdout(table.format("0.248568", "26.732178"))])
    executed = _nb([_stdout(table.format("0.338131", "5.254289"))])
    # Without the metadata, a plain "Time" column may be a timestamp: reported.
    assert runner.compare_outputs(stored, executed)
    for nb in (stored, executed):
        nb.cells[0].metadata["stale_check"] = {"timing_columns": ["Time"]}
    assert runner.compare_outputs(stored, executed) == []
    # Other columns are still compared.
    changed = _nb(
        [_stdout(table.format("0.338131", "5.254289").replace("0.56", "0.70"))]
    )
    changed.cells[0].metadata["stale_check"] = {"timing_columns": ["Time"]}
    assert runner.compare_outputs(stored, changed)
    # Multi-word names work too.
    text = "test  ms per call\nkci          12.5\n"
    assert "<time>" in runner.normalize_text(text, ["ms per call"])


def test_runtime_ratio_masked_on_timing_lines_only(runner):
    assert runner.normalize_text("a / b runtime: 108x") == "a / b runtime: <ratio>"
    assert runner.normalize_text("zoom 4x") == "zoom 4x"


def test_kernel_thread_budget(runner, monkeypatch):
    for var in runner._THREAD_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("NUMBA_NUM_THREADS", "3")
    env = runner._kernel_env(threads=2)
    assert env["OMP_NUM_THREADS"] == "2"
    assert env["NUMBA_NUM_THREADS"] == "3"  # an explicit setting wins
    assert "OMP_NUM_THREADS" not in runner._kernel_env()


def test_clock_times_reported_outside_timing_lines(runner):
    assert runner.normalize_text("Wall time: 00:01:02") == "Wall time: <clock>"
    stored = _nb([_stdout("2024-01-05 09:30:00  1.5\n")])
    executed = _nb([_stdout("2024-01-05 10:30:00  1.5\n")])
    assert runner.compare_outputs(stored, executed)


def test_inserted_line_does_not_misalign_float_noise(runner):
    rows = [f"x{i}  {0.1 * i + 0.05:.6f}" for i in range(10)]
    noisy = [f"x{i}  {0.1 * i + 0.05 + 1e-7:.6f}" for i in range(10)]
    stored = _nb([_stdout("\n".join(rows) + "\n")])
    executed = _nb([_stdout("\n".join(["new log line"] + noisy) + "\n")])
    (diff,) = runner.compare_outputs(stored, executed)
    changed = [
        x for x in diff["diff"].splitlines()[2:] if x[:1] in "+-" and x[:3] != "@@ "
    ]
    assert changed == ["+new log line"]


def test_shortened_error_keeps_exception_message(runner):
    text = "\n".join(f"frame {i}" for i in range(100)) + "\nImportError: pip install x"
    short = runner._shorten(text, 40, tail=15)
    assert len(short.split("\n")) == 41  # 40 lines plus the ellipsis
    assert short.startswith("frame 0") and short.endswith("ImportError: pip install x")
    assert runner._shorten("a\nb", 40, tail=15) == "a\nb"


def test_failing_cell_report_ends_with_exception(runner, tmp_path):
    pytest.importorskip("nbclient")
    pytest.importorskip("ipykernel")
    import nbformat

    nb = nbformat.v4.new_notebook()
    # The message itself is long, so the report is shortened whatever the
    # IPython version does to the traceback frames.
    code = "raise ValueError('\\n'.join(f'line {i}' for i in range(100)) + '\\nend')"
    nb.cells.append(nbformat.v4.new_code_cell(code))
    src = tmp_path / "nb" / "boom.ipynb"
    src.parent.mkdir()
    nbformat.write(nb, src)
    record = runner.execute_one(src, tmp_path / "out", 120, "python3", 1e-3)
    assert record["status"] == "error"
    assert "…" in record["error"]  # the traceback was shortened
    assert record["error"].split("…")[-1].rstrip().endswith("end")


def test_stopwatch_readings_and_runtime_columns_are_masked(runner):
    # tutorial.ipynb: a stopwatch print and a pandas table with a seconds column.
    stored = _nb([_stdout("CDNOTS with parcorr: 0.0 s\n")])
    executed = _nb([_stdout("CDNOTS with parcorr: 0.1 s\n")])
    assert runner.compare_outputs(stored, executed) == []
    assert runner.normalize_text("lag: 1 h") == "lag: 1 h"
    table = (
        "                     links  seconds  in the true graph\n"
        "CDNOTS+ (candidate)     14     {}                 12\n"
        "REAP (refined)          14     {}                 12"
    )
    assert (
        runner.compare_outputs(
            _nb([_stdout(table.format("0.33", "0.12"))]),
            _nb([_stdout(table.format("1.07", "0.48"))]),
        )
        == []
    )
    # Other columns of the same table are still compared.
    changed = table.replace(
        "14     {}                 12", "14     {}                 11", 1
    )
    assert runner.compare_outputs(
        _nb([_stdout(table.format("0.33", "0.12"))]),
        _nb([_stdout(changed.format("0.33", "0.12"))]),
    )
    # A plain "time" column is usually a timestamp in data, not a runtime.
    data = "   time  value\n0  {}    1.5"
    assert runner.compare_outputs(
        _nb([_stdout(data.format("2001"))]), _nb([_stdout(data.format("2002"))])
    )
    # The column masking ends with the table.
    after = "    seconds\na     0.33\n\nscore 0.{}"
    assert runner.compare_outputs(
        _nb([_stdout(after.format("50"))]), _nb([_stdout(after.format("90"))])
    )


_BENCH = """<table class="dataframe"><thead>
<tr><th></th><th colspan="2" halign="left">rejection rate</th>
<th colspan="2" halign="left">median ms per call</th></tr>
<tr><th>test</th><th>parcorr</th><th>rcot</th><th>parcorr</th><th>rcot</th></tr>
</thead><tbody>
<tr><th>null</th><td>{}</td><td>0.05</td><td>{}</td><td>3.87</td></tr>
<tr><th>linear</th><td>1.00</td><td>1.00</td><td>0.05</td><td>3.76</td></tr>
</tbody></table>"""


def _html(html, plain="wrapped differently on every run"):
    return {
        "output_type": "execute_result",
        "execution_count": 1,
        "data": {"text/html": html, "text/plain": plain},
        "metadata": {},
    }


def test_timing_columns_masked_in_html_tables(runner):
    def nb(rate, ms, rows=None):
        html = _BENCH.format(rate, ms)
        if rows == "reversed":  # benchmark tables are often sorted by runtime
            head, _, body = html.partition("<tbody>")
            body_rows = body.split("</tbody>")[0].strip().split("\n")
            html = head + "<tbody>" + "\n".join(body_rows[::-1]) + "</tbody></table>"
        notebook = _nb([_html(html, plain=f"plain {ms}")])
        notebook.cells[0].metadata["stale_check"] = {
            "timing_columns": ["median ms per call"]
        }
        return notebook

    # Runtimes, row order and the width-dependent text/plain are ignored ...
    assert (
        runner.compare_outputs(nb("0.05", "0.05"), nb("0.05", "9.99", "reversed")) == []
    )
    # ... but a changed statistic in the same table is reported.
    diffs = runner.compare_outputs(nb("0.05", "0.05"), nb("0.95", "0.05"))
    assert len(diffs) == 1 and "rejection rate / parcorr=0.95" in diffs[0]["diff"]
    # Without the metadata the text/plain output is compared as usual.
    plain = runner.compare_outputs(
        _nb([_html(_BENCH, "a 1.0")]), _nb([_html(_BENCH, "a 2.0")])
    )
    assert plain
    lines = runner._table_lines(_BENCH.format("0.05", "0.05"), ["median ms per call"])
    assert lines.split("\n")[0] == (
        "linear :: rejection rate / parcorr=1.00; rejection rate / rcot=1.00; "
        "median ms per call / parcorr=<time>; median ms per call / rcot=<time>"
    )
    assert runner._table_lines("<p>no table</p>", ["x"]) is None
