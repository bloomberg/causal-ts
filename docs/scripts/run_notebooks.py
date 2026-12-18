# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Execute the fast example notebooks and report stale stored outputs.

Usage (from the repository root)::

    python docs/scripts/run_notebooks.py                 # the fast set
    python docs/scripts/run_notebooks.py --include-slow  # all but skip_ci
    python docs/scripts/run_notebooks.py examples/plotting.ipynb  # even if marked
    python docs/scripts/run_notebooks.py --list          # show what would run

Every ``examples/*.ipynb`` notebook and the top-level ``tutorial.ipynb`` runs
unless its notebook-level metadata marks it::

    "metadata": {
      "execution": {"skip_ci": true, "reason": "downloads external data"},
      ...
    }

``skip_ci`` is for notebooks that cannot run on a CPU runner (external
downloads, a GPU); they run only when named or with ``--include-skipped``.
``"slow": true`` is for notebooks that run but take too long for every pull
request; ``--include-slow`` (the weekly run) adds them.

Each notebook runs in a fresh kernel, in its own directory, with the checkout
first on ``PYTHONPATH`` so ``import causalts`` picks up the working tree. A
notebook that raises fails the run (exit status 1).

The new outputs are then compared with the stored ones, cell by cell: the
text outputs (stdout, ``text/plain`` results and errors) after removing
timings, memory addresses, progress bars, ANSI colours and float noise, and
the number of images per cell. A cell whose metadata names runtime columns,
``"stale_check": {"timing_columns": ["ms per call"]}``, has those columns
masked in its printed text tables, and its pandas HTML tables compared with
those columns masked and rows in any order (benchmark tables are often sorted
by runtime). Differences are written to
``<out>/stale_outputs.md`` (also written to ``$GITHUB_STEP_SUMMARY`` when
set) and ``<out>/stale_outputs.json``. They are reported only and never fail
the run. The executed notebooks are saved in ``<out>/executed/``; the stored
notebooks are never modified.
"""

import argparse
import difflib
import json
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from html.parser import HTMLParser
from pathlib import Path

import nbformat

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_OUT = REPO_ROOT / "docs" / "_build" / "notebooks"

# --- notebook selection -----------------------------------------------------


def discover_notebooks(root=REPO_ROOT):
    """All notebooks the docs show: ``examples/*.ipynb`` and the tutorial."""
    found = sorted((root / "examples").glob("*.ipynb"))
    tutorial = root / "tutorial.ipynb"
    if tutorial.exists():
        found.insert(0, tutorial)
    return found


def _rel(path):
    """``path`` relative to the checkout when inside it, for display."""
    try:
        return Path(path).resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path)


MARKS = ("skip_ci", "slow")


def execution_mark(nb):
    """``(mark, reason)`` from the notebook's ``execution`` metadata, where
    ``mark`` is ``"skip_ci"`` or ``"slow"`` (``skip_ci`` wins if both are
    set); ``(None, None)`` for an unmarked notebook."""
    meta = nb.get("metadata", {}).get("execution", {})
    if not isinstance(meta, dict):
        return None, None
    for mark in MARKS:
        if meta.get(mark):
            return mark, str(meta.get("reason") or "no reason given")
    return None, None


# --- output normalisation ---------------------------------------------------

_ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
_ADDRESS = re.compile(r"\b0x[0-9a-fA-F]{4,}\b")
_DURATION = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:ns|µs|us|ms|s|sec|secs|seconds?|min|mins|minutes?|h)\b"
)
# A number with a sub-second unit attached ("0.0101s", "12ms") is a measured
# runtime, e.g. a benchmark table column; mask it on any line.
# A bare "s" needs a decimal point, so "1990s" or a "5s" frequency still count.
_ATTACHED_TIMING = re.compile(r"(?<![\w.])(?:\d+\.\d+s|\d+(?:\.\d+)?(?:ns|µs|us|ms))\b")
# "<task> in 1.78 s" / "fits in 3 min" reports how long something took; mask
# it on any line. Hours are left out: "in 1 h" is more often a frequency.
_IN_DURATION = re.compile(
    r"(?i)\bin\s+\d+(?:\.\d+)?\s*(?:ms|s|sec|secs|seconds?|min|mins|minutes?)\b"
)
# "fit: 0.4 s" at the end of a line is how notebooks print a stopwatch reading.
_LABELLED_DURATION = re.compile(
    r"(?i):\s*\d+(?:\.\d+)?\s*(?:ms|s|sec|secs|seconds?|min|mins|minutes?)\s*$"
)
# A table column with one of these headers holds runtimes. A plain "time"
# column is left alone: in data it is usually a timestamp.
_TIMING_COLUMN = re.compile(
    r"(?i)^(?:[a-z]+_)*(?:seconds?|secs?|runtime|elapsed|duration|wall_?time"
    r"|time_s|time_sec)(?:_s|_sec|_secs|_seconds|\[s\]|\(s\))?$"
)
_CLOCK = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?(?:\.\d+)?\b")
# "runtime: 108x" -- a ratio of two runtimes; masked on timing lines only.
_RATIO = re.compile(r"(?<![\w.])\d+(?:\.\d+)?x\b")
_PROGRESS = re.compile(r"\d+%\|.*\||\d+(?:\.\d+)?\s*it/s|s/it\b")
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?")
# Durations are masked only on lines that report a timing, so a real change
# such as "resampled to 1 h" -> "2 h" elsewhere is still reported.
_TIMING_LINE = re.compile(
    r"(?i)\b(?:wall time|cpu times?|elapsed|runtime|run time|took|duration|timing)\b"
)


def _timing_header_ends(line, timing_columns=()):
    """Right edges of the runtime column headers in a text-table header line:
    headers matching ``_TIMING_COLUMN`` or named in ``timing_columns``."""
    ends = [
        m.end() for m in re.finditer(r"\S+", line) if _TIMING_COLUMN.match(m.group())
    ]
    for name in timing_columns:
        pattern = r"(?<!\S)" + re.escape(name) + r"(?!\S)"
        ends += [m.end() for m in re.finditer(pattern, line)]
    return sorted(set(ends))


def normalize_text(text, timing_columns=()):
    """Drop what changes between identical runs; keep what code changes.

    ``timing_columns`` names extra runtime columns (from the cell's
    ``stale_check`` metadata) whose values are masked in printed text tables.
    """
    text = _ANSI.sub("", text)
    lines = []
    timing_ends = []  # right edges of runtime columns in the current table
    # A carriage return redraws the line (progress bars): keep the last draw.
    for line in text.replace("\r\n", "\n").split("\n"):
        line = line.split("\r")[-1]
        if _PROGRESS.search(line):
            continue
        if not line.strip():
            timing_ends = []
        elif timing_ends:
            line = _mask_columns(line, timing_ends)
        else:
            timing_ends = _timing_header_ends(line, timing_columns)
        # Durations and clock times only on timing lines, so a shifted
        # timestamp such as "2024-01-05 09:30:00" in real data is reported.
        if _TIMING_LINE.search(line):
            line = _DURATION.sub("<time>", line)
            line = _CLOCK.sub("<clock>", line)
            line = _RATIO.sub("<ratio>", line)
        line = _IN_DURATION.sub("in <time>", line)
        line = _LABELLED_DURATION.sub(": <time>", line)
        line = _ATTACHED_TIMING.sub("<time>", line)
        line = _ADDRESS.sub("0x…", line)
        lines.append(line.rstrip())
    return "\n".join(lines).strip("\n")


def _mask_columns(line, ends):
    """Mask the numbers right-aligned under a runtime column header (pandas
    and most text tables right-align numbers with their header)."""
    for m in reversed(list(_NUMBER.finditer(line))):
        if m.end() in ends:
            line = line[: m.start()] + "<time>" + line[m.end() :]
    return line


def _template(line):
    return " ".join(_NUMBER.sub("#", line).split())


def _last_digit_unit(number):
    """Value of one unit in the last printed digit: ``"0.753"`` -> 0.001."""
    mantissa, _, exponent = number.lower().partition("e")
    decimals = len(mantissa.partition(".")[2])
    return 10.0 ** (int(exponent or 0) - decimals)


def lines_match(a, b, rtol=1e-3):
    """Same text with every number equal up to ``rtol`` (BLAS/float noise).

    A flip of one unit in the last printed digit ("0.753" vs "0.754") also
    counts as noise, but only when that unit is at most 1% of the value, so
    "p = 0.04" vs "0.05" is still reported.
    """
    if a == b:
        return True
    # Column alignment shifts when a number's width changes ("0" vs "-0").
    if _template(a) != _template(b):
        return False
    for x, y in zip(_NUMBER.findall(a), _NUMBER.findall(b)):
        if not any(c in x + y for c in ".eE"):
            # Integers (counts, sizes, years) are never float noise.
            if int(x) != int(y):
                return False
            continue
        fx, fy = float(x), float(y)
        scale = max(abs(fx), abs(fy))
        unit = max(_last_digit_unit(x), _last_digit_unit(y))
        tol = rtol * scale
        if unit <= 1e-2 * scale:
            tol = max(tol, unit)
        if abs(fx - fy) > tol + 1e-12:
            return False
    return True


def _as_text(value):
    return "".join(value) if isinstance(value, list) else str(value)


class _Stdout(str):
    """Marks a ``parts`` entry as stdout so later chunks can extend it."""


class _TableParser(HTMLParser):
    """Rows of ``(tag, text, colspan)`` per ``<thead>``/``<tbody>``."""

    def __init__(self):
        super().__init__()
        self.head, self.body = [], []
        self._section = self._cell = None

    def handle_starttag(self, tag, attrs):
        if tag in ("thead", "tbody"):
            self._section = self.head if tag == "thead" else self.body
        elif tag == "tr" and self._section is not None:
            self._section.append([])
        elif tag in ("th", "td") and self._section:
            span = dict(attrs).get("colspan") or "1"
            self._cell = [tag, "", int(span) if span.isdigit() else 1]
            self._section[-1].append(self._cell)

    def handle_endtag(self, tag):
        if tag in ("th", "td"):
            self._cell = None
        elif tag in ("thead", "tbody"):
            self._section = None

    def handle_data(self, data):
        if self._cell is not None:
            self._cell[1] += data


def _table_lines(html, timing_columns):
    """A pandas HTML table as one line per row, rows sorted, with the values
    of columns whose header (at any level) is in ``timing_columns`` masked.
    ``None`` if ``html`` holds no table."""
    parser = _TableParser()
    parser.feed(html)
    rows = [r for r in parser.body if r]
    if not rows:
        return None
    n_cols = max(sum(1 for c in r if c[0] == "td") for r in rows)
    # Header rows: expand colspans; the data columns are the last n_cols.
    levels = []
    for row in parser.head:
        cells = [c[1].strip() for c in row for _ in range(c[2])]
        levels.append(cells[-n_cols:] if n_cols else [])
    labels = []
    for j in range(n_cols):
        parts = [lv[j] for lv in levels if j < len(lv) and lv[j]]
        labels.append(parts)
    timing = set(timing_columns)
    lines = []
    for row in rows:
        index = " | ".join(c[1].strip() for c in row if c[0] == "th")
        values = [c[1].strip() for c in row if c[0] == "td"]
        # Data cells fill the right-most columns (a spanned index has fewer).
        offset = n_cols - len(values)
        fields = []
        for j, value in enumerate(values):
            label = labels[offset + j]
            if timing.intersection(label):
                value = "<time>"
            fields.append(f"{' / '.join(label)}={value}")
        lines.append(f"{index} :: " + "; ".join(fields))
    return "\n".join(sorted(lines))


def cell_signature(cell):
    """``(text, n_images)`` for one code cell's outputs.

    stderr is left out: it carries warnings with machine-specific paths and
    progress bars, neither of which says the stored result is stale. Image
    bytes are left out too (they differ between Matplotlib builds); only the
    number of images counts.
    """
    parts = []
    images = 0
    stale_check = cell.get("metadata", {}).get("stale_check", {})
    timing_columns = stale_check.get("timing_columns", [])
    for out in cell.get("outputs", []):
        kind = out.get("output_type")
        if kind == "stream":
            if out.get("name") == "stdout":
                # The kernel splits stdout into chunks at timing-dependent
                # points; join consecutive chunks as the notebook renders them.
                text = _as_text(out.get("text", ""))
                if parts and isinstance(parts[-1], _Stdout):
                    parts[-1] = _Stdout(parts[-1] + text)
                else:
                    parts.append(_Stdout(text))
        elif kind in ("execute_result", "display_data"):
            data = out.get("data", {})
            n_img = sum(1 for k in data if k.startswith("image/"))
            images += n_img
            table = None
            if timing_columns and "text/html" in data and not n_img:
                table = _table_lines(_as_text(data["text/html"]), timing_columns)
            if table is not None:
                parts.append(table)
            elif "text/plain" in data and not n_img:
                parts.append(_as_text(data["text/plain"]))
        elif kind == "error":
            parts.append(f"{out.get('ename')}: {out.get('evalue')}")
    joined = "\n".join(p.rstrip("\n") if isinstance(p, _Stdout) else p for p in parts)
    return normalize_text(joined, timing_columns), images


def _absorb_float_noise(lines_a, lines_b, rtol):
    """``lines_b`` with lines equal to their stored twin up to ``rtol`` replaced
    by that twin, so they count as unchanged in the diff too.

    Lines are paired by aligning their number-free templates, not by index, so
    one inserted or removed line doesn't misalign everything after it.
    """
    out = list(lines_b)
    matcher = difflib.SequenceMatcher(
        None,
        [_template(x) for x in lines_a],
        [_template(x) for x in lines_b],
        autojunk=False,
    )
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag != "equal":
            continue
        for i, j in zip(range(i1, i2), range(j1, j2)):
            if lines_match(lines_a[i], lines_b[j], rtol):
                out[j] = lines_a[i]
    return out


def compare_outputs(stored, executed, rtol=1e-3):
    """Differences between two versions of the same notebook's code cells."""
    old = [c for c in stored.cells if c.cell_type == "code"]
    new = [c for c in executed.cells if c.cell_type == "code"]
    diffs = []
    for idx, (a, b) in enumerate(zip(old, new)):
        text_a, img_a = cell_signature(a)
        text_b, img_b = cell_signature(b)
        lines_a, lines_b = text_a.split("\n"), text_b.split("\n")
        lines_b = _absorb_float_noise(lines_a, lines_b, rtol)
        if lines_a == lines_b and img_a == img_b:
            continue
        entry = {
            "code_cell": idx,
            "execution_count": b.get("execution_count"),
            "first_line": _as_text(b.source).strip().split("\n")[0][:80],
        }
        if img_a != img_b:
            entry["images"] = [img_a, img_b]
        if lines_a != lines_b:
            entry["diff"] = "\n".join(
                difflib.unified_diff(
                    lines_a, lines_b, "stored", "executed", lineterm="", n=1
                )
            )
        diffs.append(entry)
    return diffs


# --- execution --------------------------------------------------------------


_THREAD_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
)


def _kernel_env(threads=None):
    """Environment for one kernel: the checkout first on ``PYTHONPATH`` and,
    with ``threads``, a thread budget for BLAS/OpenMP/numba/torch so parallel
    kernels don't oversubscribe the CPU. Variables already set win."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        p for p in (str(REPO_ROOT), env.get("PYTHONPATH", "")) if p
    )
    if threads:
        for var in _THREAD_VARS:
            env.setdefault(var, str(threads))
    return env


def execute_one(path, out_dir, timeout, kernel_name, rtol, threads=None):
    """Run one notebook; return a JSON-serialisable record."""
    from nbclient import NotebookClient
    from nbclient.exceptions import CellExecutionError

    path = Path(path)
    stored = nbformat.read(path, as_version=4)
    executed = nbformat.read(path, as_version=4)
    record = {"notebook": _rel(path), "status": "ok"}
    client = NotebookClient(
        executed,
        timeout=timeout,
        kernel_name=kernel_name,
        resources={"metadata": {"path": str(path.parent)}},
    )
    start = time.monotonic()
    try:
        # The environment goes to the kernel only; this process is unchanged.
        client.execute(env=_kernel_env(threads))
    except CellExecutionError as exc:
        record["status"] = "error"
        # nbclient puts the exception type and message last: keep the tail.
        record["error"] = _shorten(str(exc), 40, tail=15)
    except Exception as exc:  # timeouts, dead kernels
        record["status"] = "error"
        record["error"] = f"{type(exc).__name__}: {_shorten(str(exc), 20, tail=8)}"
    record["seconds"] = round(time.monotonic() - start, 1)
    dest = Path(out_dir) / "executed" / path.name
    dest.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(executed, dest)
    record["diffs"] = compare_outputs(stored, executed, rtol)
    (Path(out_dir) / "executed" / f"{path.stem}.json").write_text(
        json.dumps(record, indent=2), encoding="utf-8"
    )
    return record


def _first_lines(text, n):
    lines = _ANSI.sub("", text).strip().split("\n")
    return "\n".join(lines[:n]) + ("\n…" if len(lines) > n else "")


def _shorten(text, n, tail):
    """At most ``n`` lines: the first ``n - tail`` and the last ``tail``."""
    lines = _ANSI.sub("", text).strip().split("\n")
    if len(lines) <= n:
        return "\n".join(lines)
    return "\n".join(lines[: n - tail] + ["…"] + lines[-tail:])


# --- reporting --------------------------------------------------------------


_NOT_RUN_TITLES = {
    "slow": "Not executed: slow (`slow` in notebook metadata; run weekly)",
    "skip_ci": "Not executed: cannot run in CI (`skip_ci` in notebook metadata)",
}


def render_report(records, skipped):
    """Markdown report; ``skipped`` holds ``(notebook, mark, reason)``."""
    lines = ["## Notebook execution", ""]
    lines.append("| Notebook | Status | Time (s) | Cells with changed outputs |")
    lines.append("|---|---|---:|---:|")
    for r in records:
        status = "✅ ran" if r["status"] == "ok" else "❌ failed"
        lines.append(
            f"| `{r['notebook']}` | {status} | {r['seconds']} | {len(r['diffs'])} |"
        )
    for mark in MARKS[::-1]:
        group = [(name, reason) for name, m, reason in skipped if m == mark]
        if group:
            lines += ["", f"### {_NOT_RUN_TITLES[mark]}", ""]
            lines += [f"- `{name}`: {reason}" for name, reason in group]
    failed = [r for r in records if r["status"] != "ok"]
    for r in failed:
        lines += ["", f"### ❌ `{r['notebook']}`", "", "```", r["error"], "```"]
    stale = [r for r in records if r["diffs"]]
    lines += ["", "## Stale-output report (informational)", ""]
    if not stale:
        lines.append("Stored outputs match a fresh run in every executed notebook.")
    lines.append(
        "Outputs compared after removing timings, memory addresses, progress "
        "bars and ANSI colours; integers must match and other numbers agree "
        "to a relative 1e-3; "
        "stderr and image bytes "
        "are ignored, image counts are compared. Re-run a listed notebook and "
        "commit it if the change is expected."
    )
    for r in stale:
        lines += ["", f"### `{r['notebook']}`", ""]
        for d in r["diffs"]:
            head = f"- code cell {d['code_cell']} (`{d['first_line']}`)"
            if "images" in d:
                head += f": images {d['images'][0]} → {d['images'][1]}"
            lines.append(head)
            if "diff" in d:
                lines += ["", "  ```diff"]
                lines += ["  " + x for x in _first_lines(d["diff"], 30).split("\n")]
                lines += ["  ```"]
    return "\n".join(lines) + "\n"


def write_reports(out, records, skipped, pending):
    """Write ``stale_outputs.md``/``.json`` and return the Markdown."""
    records = sorted(records, key=lambda r: r["notebook"])
    report = render_report(records, skipped)
    if pending:
        report += "\n## Not finished\n\n" + "".join(f"- `{n}`\n" for n in pending)
    (Path(out) / "stale_outputs.md").write_text(report, encoding="utf-8")
    payload = {"executed": records, "pending": pending}
    for mark in MARKS:
        payload[mark] = {name: reason for name, m, reason in skipped if m == mark}
    (Path(out) / "stale_outputs.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        # A per-step file: overwrite it so the latest, possibly partial, report
        # shows even when the step is cancelled.
        Path(summary).write_text(report, encoding="utf-8")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("notebooks", nargs="*", type=Path, help="default: all")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--timeout", type=int, default=600, help="per cell (s)")
    parser.add_argument("--kernel", default="python3")
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="numerical threads per kernel (default: CPUs // workers)",
    )
    parser.add_argument(
        "--rtol", type=float, default=1e-3, help="relative tolerance for numbers"
    )
    parser.add_argument(
        "--include-slow",
        action="store_true",
        help="run notebooks marked slow too (named notebooks always run)",
    )
    parser.add_argument(
        "--include-skipped",
        action="store_true",
        help="run notebooks marked skip_ci or slow too",
    )
    parser.add_argument("--list", action="store_true", help="list and exit")
    args = parser.parse_args(argv)

    paths = [p.resolve() for p in args.notebooks] or discover_notebooks()
    to_run, skipped = [], []
    included = {
        None: True,
        "slow": args.include_slow or args.include_skipped,
        "skip_ci": args.include_skipped,
    }
    for path in paths:
        mark, reason = execution_mark(nbformat.read(path, as_version=4))
        # The marks filter the default discovery only: a notebook named on
        # the command line always runs.
        if included[mark] or args.notebooks:
            to_run.append(path)
        else:
            skipped.append((_rel(path), mark, reason))

    if args.list:
        for path in to_run:
            print(f"run   {_rel(path)}")
        for mark in MARKS[::-1]:
            label = "slow" if mark == "slow" else "skip"
            for name, m, reason in skipped:
                if m == mark:
                    print(f"{label}  {name}: {reason}")
        return 0

    args.out.mkdir(parents=True, exist_ok=True)
    workers = max(1, args.workers)
    threads = args.threads or max(1, (os.cpu_count() or 1) // workers)
    jobs = [
        (p, args.out, args.timeout, args.kernel, args.rtol, threads) for p in to_run
    ]
    records = []
    pending = {_rel(p) for p in to_run}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(execute_one, *job): job[0] for job in jobs}
        for fut in as_completed(futures):
            try:
                rec = fut.result()
            except Exception as exc:  # e.g. a worker killed for memory
                rec = {
                    "notebook": _rel(futures[fut]),
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                    "seconds": 0.0,
                    "diffs": [],
                }
            records.append(rec)
            pending.discard(rec["notebook"])
            print(
                f"{rec['status']:5s} {rec['seconds']:7.1f}s "
                f"{len(rec['diffs']):3d} changed cells  {rec['notebook']}",
                flush=True,
            )
            # Rewritten after every notebook, so a cancelled job still leaves
            # a report that names the notebooks that never finished.
            write_reports(args.out, records, skipped, sorted(pending))

    write_reports(args.out, records, skipped, [])
    failed = [r["notebook"] for r in records if r["status"] != "ok"]
    if failed:
        print("Failed notebooks:\n  " + "\n  ".join(failed), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
