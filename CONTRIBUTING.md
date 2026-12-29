# How to Contribute

Thanks for your interest in contributing to `causal-ts`! Here are a few
general guidelines on contributing and reporting bugs that we ask you to review.
Following these guidelines helps to communicate that you respect the time of the
contributors managing and developing this open source project. In return, they
should reciprocate that respect in addressing your issue, assessing changes, and
helping you finalize your pull requests. In that spirit of mutual respect, we
endeavor to review incoming issues and pull requests within 10 days, and will
close any lingering issues or pull requests after 60 days of inactivity.

Please note that all of your interactions in the project are subject to our
[Code of Conduct](/CODE_OF_CONDUCT.md). This includes creation of issues or pull
requests, commenting on issues or pull requests, and extends to all interactions
in any real-time space e.g., Slack, Discord, etc.

## Reporting Issues

Before reporting a new issue, please ensure that the issue was not already
reported or fixed by searching through our [issues
list](https://github.com/bloomberg/causal-ts/issues).

When creating a new issue, please be sure to include a **title and clear
description**, as much relevant information as possible, and, if possible, a
test case.

**If you discover a security bug, please do not report it through GitHub.
Instead, please see security procedures in [SECURITY.md](/SECURITY.md).**

## Picking an Issue

Issues labelled `good first issue` are kept for people making their first
contribution here, so that several newcomers each get one.

- Comment on the issue to claim it, and wait until a maintainer assigns it to
  you before opening a pull request.
- Work on one `good first issue` at a time. After your first pull request is
  merged, please pick issues without that label (`help wanted` ones are a good
  next step) and leave the rest for other newcomers.
- If you have been assigned an issue but cannot finish it, say so on the issue
  so it can go to someone else. Assignments with no activity for two weeks may
  be released.

Pull requests for a `good first issue` that is not assigned to their author may
be closed.

## Sending Pull Requests

Before sending a new pull request, take a look at existing pull requests and
issues to see if the proposed change or fix has been discussed in the past, or
if the change was already implemented but not yet released.

We expect new pull requests to include tests for any affected behavior, and, as
we follow semantic versioning, we may reserve breaking changes until the next
major version release.

### Adding a CI test or discovery algorithm

To plug your own conditional-independence test or discovery algorithm into
`causal-ts`, benchmark it against the built-ins, or contribute it upstream, see
[Add your own CI test or algorithm](docs/extending.md). It ends with a checklist
for a method pull request.

## Notebooks (Jupytext)

Every example notebook `examples/<name>.ipynb` is paired with a plain-text
mirror `examples/scripts/<name>.py` using
[Jupytext](https://github.com/jupytext/jupytext), so code changes show up as
reviewable `.py` diffs instead of notebook JSON. Pairing is configured once
in `[tool.jupytext]` in `pyproject.toml`; `tutorial.ipynb` and notebooks
outside `examples/` are not paired.

- **Setup (recommended)**: `pip install -e ".[dev]" pre-commit` then
  `pre-commit install`. The hook runs `jupytext --sync` on every commit that
  touches a notebook or mirror; if it updates the other file, stage it and
  commit again.
- **Without the hook**: after editing either side, run
  `jupytext --sync examples/<name>.ipynb` and commit both files.
- **New notebook**: add `examples/<name>.ipynb` and sync it; the mirror is
  created in `examples/scripts/`. Deleting or renaming a notebook means doing
  the same to its mirror.
- **Outputs and widget state** live only in the `.ipynb`. Read the Docs
  renders the committed notebooks (`nb_execution_mode = "off"` in
  `docs/conf.py`) and the mirror never carries outputs, so output churn stays
  out of review diffs. Syncing preserves outputs.
- **Lint**: do not run `black` or `isort` on the mirrors (both are configured
  to skip them): reordering imports across `# %%` cell markers corrupts the
  notebook on the next sync. flake8 checks mirrors only for syntax errors and
  undefined names, matching the notebooks' lint exemption in `lint.yml`.
- **CI**: the `python-lint` job re-syncs every example notebook and fails if
  a pair has drifted, a mirror is missing, or a mirror has no notebook.
  Jupytext is pinned (dev extra, CI, and `.pre-commit-config.yaml`) because
  the mirror header records the generating version; bump all three together
  and re-sync.

## Docs CI

The `docs build` workflow (`.github/workflows/docs-build.yml`) runs on pull requests that
touch `docs/`, `examples/`, `causalts/`, `tutorial.ipynb`, `README.md` or `.readthedocs.yaml`, and on
pushes to `main`; there it runs the fast notebook set, which should finish
within 20 minutes (the notebook step stops at 15). Every Monday, and on demand
(*Run workflow* on the Actions tab), it also runs the notebooks marked `slow`,
with no such cap. It is not a
required check. To run its steps locally:

```bash
# CI pins the Sphinx toolchain (Python 3.13+); drop `-c docs/constraints.txt` on older Pythons
pip install -c docs/constraints.txt -r docs/requirements.txt -e ".[dev,dowhy,torch,tigramite]" "statsmodels>=0.14"
python docs/scripts/check_version.py              # docs version == causalts.__version__
sphinx-build -b html -W --keep-going docs docs/_build/html   # warnings are errors
python docs/scripts/check_version.py --html docs/_build/html # footer version
python docs/scripts/check_internal_links.py docs/_build/html # links and anchors
python docs/scripts/run_notebooks.py --list       # which notebooks run, which are slow or skipped
python docs/scripts/run_notebooks.py --timeout 240  # the fast set, as on pull requests
python docs/scripts/run_notebooks.py --include-slow # the weekly set: all but skip_ci
python docs/scripts/run_notebooks.py examples/x.ipynb  # named notebooks run even if marked
```

Fix a Sphinx warning rather than silencing it. If it really can't be fixed
(for example, it comes from a third-party docstring), add that warning's type
to `suppress_warnings` in `docs/conf.py` with a comment saying why.

`run_notebooks.py` executes each notebook in a fresh kernel, importing
`causalts` from the checkout, and fails if a cell raises. It never changes the
stored notebooks. Each kernel gets a share of the CPUs for its numerical
threads (`--threads`, default CPUs // `--workers`). It also compares the new
outputs with the stored ones, ignoring timings (durations on timing lines,
`fit: 0.4 s` or `done in 2 s`, runtimes such as `0.01s` or `12ms`, and table
columns headed `seconds`, `runtime`, `elapsed` or `duration`), memory addresses, progress bars, stderr, image
bytes and small float differences (integers must match exactly), and writes the cells that differ to
`docs/_build/notebooks/stale_outputs.md` (the job summary in CI). That report
is informational: re-run a listed notebook and commit it if the change is
expected. When a cell shows a table with runtime columns, name them in the
cell metadata (in Jupyter: the property inspector, *Cell Metadata*). Those
columns are then masked in tables the cell prints as text
(`DataFrame.to_string()`), and its displayed pandas tables are compared from
their HTML with those columns masked and the rows in any order (a benchmark
table is often sorted by runtime):

```json
"stale_check": {"timing_columns": ["median ms per call"]}
```

Every notebook in `examples/` and `tutorial.ipynb` runs on pull requests
unless its notebook-level metadata marks it (in Jupyter: *Edit > Edit Notebook
Metadata*). Mark a notebook that cannot run on a CPU runner at all, because it
needs a GPU or downloads external data, as non-executable; it never runs in CI:

```json
"execution": {"skip_ci": true, "reason": "downloads external data at run time"}
```

Mark a notebook that runs on a CPU but takes more than about two minutes, or
has a cell over the 240 s cell limit, as slow; it then runs only in the weekly
job. Put the measured time in the reason:

```json
"execution": {"slow": true, "reason": "about 260 s on a 4-core CPU"}
```

## Other Ways to Contribute

We welcome anyone that wants to contribute to `causal-ts` to triage and
reply to open issues to help troubleshoot and fix existing bugs. Here is what
you can do:

- Help ensure that existing issues follows the recommendations from the
  *[Reporting Issues](#reporting-issues)* section, providing feedback to the
  issue's author on what might be missing.
- Review and update the existing content of our
  [Wiki](https://github.com/bloomberg/causal-ts/wiki) with up-to-date
  instructions and code samples.
- Review existing pull requests, and testing patches against real existing
  applications that use `causal-ts`.
- Write a test, or add a missing test case to an existing test.

Thanks again for your interest on contributing to `causal-ts`!

:heart:
