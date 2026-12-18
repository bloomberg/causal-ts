# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Run the ``Examples`` sections of the public docstrings as doctests.

Each module listed in ``MODULES`` is one test that runs all its docstring
examples. Examples that draw figures or write files carry ``# doctest: +SKIP``,
with the reason in the text above them.
"""

import doctest
import importlib
import io
import pathlib
import re

import pytest

# Module -> pytest marker for the optional extra it needs (None: core only).
MODULES = {
    "causalts.bootstrap": None,
    "causalts.cdnots.ancestral": None,
    "causalts.cdnots.phase3_utils": None,
    "causalts.cdnots.result": None,
    "causalts.cedar.result": None,
    "causalts.ci_tests.gcm": None,
    "causalts.ci_tests.pcm": None,
    "causalts.ci_tests.raft": None,
    "causalts.ci_tests.wgcm": None,
    "causalts.confounders.routed_deconf": None,
    "causalts.imputation._single": None,
    "causalts.plotting._theme": None,
    "causalts.plotting.interactive": None,
    "causalts.result": None,
    "causalts.tigramite_discovery": "tigramite",
    "causalts.utils.pag_metrics": None,
}

# Examples that are illustrations, not runnable doctests (they use names the
# docstring never defines).
NOT_RUN = {"causalts.effects.tigramite_effects"}

OPTIONFLAGS = doctest.ELLIPSIS | doctest.NORMALIZE_WHITESPACE
PACKAGE_DIR = pathlib.Path(__file__).resolve().parent.parent / "causalts"


def _module_name(path):
    rel = path.relative_to(PACKAGE_DIR.parent).with_suffix("")
    # A package's __init__.py is imported under the package name.
    parts = rel.parts[:-1] if rel.name == "__init__" else rel.parts
    return ".".join(parts)


def _collect():
    """One param per module; the module is imported inside the test, so a
    missing optional extra only skips its own modules."""
    return [
        pytest.param(
            name, id=name, marks=[getattr(pytest.mark, extra)] if extra else []
        )
        for name, extra in MODULES.items()
    ]


def _doctests(module_name):
    module = importlib.import_module(module_name)
    finder = doctest.DocTestFinder(exclude_empty=True)
    tests = [t for t in finder.find(module) if t.examples]
    return sorted(tests, key=lambda t: t.name)


def _all_skipped(test):
    return all(ex.options.get(doctest.SKIP) for ex in test.examples)


@pytest.mark.parametrize("module_name", _collect())
def test_docstring_examples(module_name):
    tests = _doctests(module_name)
    assert tests, f"{module_name} is listed but has no doctests"
    runner = doctest.DocTestRunner(optionflags=OPTIONFLAGS)
    report = io.StringIO()
    ran = 0
    for test in tests:
        if _all_skipped(test):
            continue
        runner.run(test, out=report.write)
        ran += 1
    result = runner.summarize(verbose=False)
    if result.failed:
        pytest.fail(report.getvalue(), pytrace=False)
    if not ran:
        pytest.skip("all examples marked +SKIP")


def test_every_module_with_examples_is_listed():
    """A new ``>>>`` example outside ``MODULES`` would never run."""
    pattern = re.compile(r"^\s*>>> ", re.MULTILINE)
    found = {
        _module_name(path)
        for path in PACKAGE_DIR.rglob("*.py")
        if pattern.search(path.read_text(encoding="utf-8"))
    }
    assert sorted(found - set(MODULES) - NOT_RUN) == []
