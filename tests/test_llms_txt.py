# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Keep ``llms.txt`` (the agent-facing API summary) in step with the code.

Checks that every ``causalts.<name>`` and ``from causalts... import <name>``
it mentions resolves, that every ``causal-ts`` command, option and choice it
uses exists in the click group, and that its algorithm and CI-test lists match
the registries. Names behind a missing optional extra (torch, tigramite,
DoWhy, ...) are skipped, not failed.
"""

import builtins
import importlib
import inspect
import re
import shlex
import warnings
from pathlib import Path

import click
import pytest

LLMS_TXT = Path(__file__).resolve().parents[1] / "llms.txt"

# Spellings and methods that must not appear: non-canonical names and retired
# methods.
FORBIDDEN = ["CD-NOTS", "SigKCI", "sigkci"]

# Global options of the ``causal-ts`` group that take a value.
GLOBAL_VALUE_OPTS = {"-o", "--output-dir", "-s", "--seed", "-d", "--device"}

# Top-level modules provided by the optional extras in pyproject.toml (torch,
# grace, dowhy, tigramite, utlvce, parquet). A name that needs one of these is
# skipped when it is missing; any other missing module fails the test.
OPTIONAL_EXTRA_MODULES = {
    "torch",
    "pytorch_lightning",
    "lightning",
    "lightning_fabric",
    "dowhy",
    "tigramite",
    "utlvce",
    "pyarrow",
}


def _former_tables():
    from causalts.ci_tests import _renamed

    return (
        _renamed.OLD_CLASS_NAMES,
        _renamed.OLD_MODULES,
        _renamed.REMOVED,
        _renamed.RETIRED,
        _renamed.RETIRED_MODULES,
    )


_FORMER_TABLES = _former_tables()


@pytest.fixture(scope="module")
def text():
    return LLMS_TXT.read_text(encoding="utf-8")


def _code_blocks(text):
    return re.findall(r"```[a-z]*\n(.*?)```", text, flags=re.S)


def _resolve(dotted):
    """Import the longest module prefix of ``dotted``, then getattr the rest.

    Raises ``ImportError`` (or ``AttributeError``) if it does not resolve.
    """
    parts = dotted.split(".")
    for cut in range(len(parts), 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:cut]))
        except ModuleNotFoundError as exc:
            # A missing causalts submodule: try a shorter prefix. A missing
            # third-party module: let the caller decide (optional extra).
            if exc.name and not exc.name.startswith("causalts"):
                raise
            continue
        for attr in parts[cut:]:
            obj = getattr(obj, attr)
        return obj
    raise ImportError(dotted)


def _check(dotted):
    """Resolve ``dotted``; skip on a missing optional extra, fail on a former
    name or a name that does not exist.

    A former name shows up as a ``FutureWarning`` that names the symbol or a
    causalts module. Other ``FutureWarning``s, e.g. from a third-party library
    imported for the first time, are ignored.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", FutureWarning)
        try:
            _resolve(dotted)
        except ModuleNotFoundError as exc:
            if exc.name and exc.name.split(".")[0] in OPTIONAL_EXTRA_MODULES:
                return f"skipped (needs {exc.name})"
            raise
    leaf = dotted.rsplit(".", 1)[-1]
    # Former module paths warn only on their first import in the process
    # (and may already be cached by another test), so also check the rename
    # tables directly.
    assert all(
        part not in table for part in dotted.split(".") for table in _FORMER_TABLES
    ), f"{dotted} uses a former or retired name"
    former = [
        str(w.message)
        for w in caught
        if issubclass(w.category, FutureWarning)
        and (leaf in str(w.message) or "causalts" in str(w.message))
    ]
    assert not former, f"{dotted} is a former name: {former}"
    return "ok"


def _python_names(text):
    names = set()
    # Code blocks and inline imports in prose (which end at a backtick).
    for mod, imported in re.findall(r"\bfrom (causalts[\w.]*) import ([^\n#`]+)", text):
        for name in imported.replace("(", "").replace(")", "").split(","):
            name = name.split(" as ")[0].strip()
            if name:
                names.add(f"{mod}.{name}")
    for dotted in re.findall(r"\bcausalts(?:\.\w+)+", text):
        names.add(dotted)
    return sorted(names)


def test_llms_txt_mentions_python_names(text):
    names = _python_names(text)
    assert len(names) > 20  # the parser found the API mentions


@pytest.mark.parametrize("dotted", _python_names(LLMS_TXT.read_text("utf-8")))
def test_python_name_resolves(dotted):
    status = _check(dotted)
    if status != "ok":
        pytest.skip(status)


# Namespaces a bare call in llms.txt (``name(`` without a module path) may
# come from: the snippets import from these.
CALL_NAMESPACES = (
    "causalts",
    "causalts.ci_tests",
    "causalts.effects",
    "causalts.inspection",
    "causalts.plotting",
    "causalts.synthetic_data.synthetic_datasets",
    "causalts.utils",
)
# Placeholders the plugin example uses without defining them.
PLACEHOLDERS = {"MyResult"}


def _is_public(module_name, name):
    """Whether ``name`` is public API of ``module_name``.

    ``causalts``: its declared public names, which include GRACE's entry points
    when torch is missing. A module with ``__all__``: membership in it. Any
    other module: ``name`` must be defined in that module or package (its
    ``__module__`` starts with ``module_name``), so names it merely imports,
    such as helpers from elsewhere in causalts, ``np`` or ``pd``, do not count.
    Lazily served names (e.g. the CI-test classes) resolve through the module's
    ``__getattr__``; a missing optional extra counts as present.
    """
    import causalts

    if module_name == "causalts":
        public = set(causalts._export_names(check_import=False))
        return name in public | causalts._TORCH_ONLY
    module = importlib.import_module(module_name)
    if hasattr(module, "__all__"):
        return name in module.__all__
    if name.startswith("_"):
        return False
    try:
        obj = getattr(module, name)
    except AttributeError:
        return False
    except ModuleNotFoundError as exc:
        return bool(exc.name) and exc.name.split(".")[0] in OPTIONAL_EXTRA_MODULES
    owner = getattr(obj, "__module__", None) or ""
    return not inspect.ismodule(obj) and (
        owner == module_name or owner.startswith(module_name + ".")
    )


def _bare_calls(text):
    """Names called as ``name(`` (not ``obj.name(``) in code blocks and
    inline code, minus builtins and functions or classes the text defines."""
    code = "\n".join(_code_blocks(text))
    prose = re.sub(r"```[a-z]*\n.*?```", "", text, flags=re.S)
    inline = "\n".join(re.findall(r"`([^`\n]+)`", prose))
    calls = set(re.findall(r"(?<![\w.])([A-Za-z_]\w*)\(", code + "\n" + inline))
    defined = set(re.findall(r"^\s*(?:def|class) (\w+)", code, flags=re.M))
    return calls - set(dir(builtins)) - defined - PLACEHOLDERS


def test_bare_api_calls_are_public(text):
    """Every bare call is a public name of one of :data:`CALL_NAMESPACES`.

    See :func:`_is_public` for what counts as public in each namespace.
    """
    calls = _bare_calls(text)
    assert len(calls) > 20  # the parser found the calls
    unknown = sorted(
        name for name in calls if not any(_is_public(m, name) for m in CALL_NAMESPACES)
    )
    assert not unknown, f"not public in {CALL_NAMESPACES}: {unknown}"


def _module_lists(text):
    """``(module, name)`` for each name listed after "`causalts.<mod>` ...:".

    Reads the backticked identifiers after the colon up to the first ``;`` or
    sentence end, skipping parenthetical remarks, e.g. "Also in
    `causalts.effects`: `counterfactual_path`, `scenario_forecast`."
    """
    pairs = []
    for mod, rest in re.findall(r"`(causalts[\w.]*)`[^`:\n]{0,60}:([^\n]*)", text):
        kept, depth, in_tick = [], 0, False
        for i, ch in enumerate(rest):
            if ch == "`":
                in_tick = not in_tick
            elif not in_tick and ch == "(":
                depth += 1
                continue
            elif not in_tick and ch == ")":
                depth -= 1
                continue
            elif (
                not in_tick
                and depth == 0
                and (ch == ";" or (ch == "." and rest[i + 1 : i + 2] in ("", " ")))
            ):
                break
            if depth == 0:
                kept.append(ch)
        for item in re.findall(r"`([^`]+)`", "".join(kept)):
            name = re.match(r"\w+", item)
            if name:
                pairs.append((mod, name.group()))
    return pairs


def test_module_lists_resolve(text):
    """Names listed after a module, e.g. "`causalts.plotting`: `plot_graph`,
    ...", exist in that module."""
    pairs = _module_lists(text)
    assert len(pairs) > 15  # the parser found the lists
    for mod, name in pairs:
        status = _check(f"{mod}.{name}")
        assert status == "ok" or status.startswith("skipped"), (mod, name)


def test_no_forbidden_names(text):
    for word in FORBIDDEN:
        assert word not in text, f"llms.txt mentions {word!r}"


# --- CLI -------------------------------------------------------------------


def _cli_lines(text):
    """Every ``causal-ts ...`` invocation in a code block, comments removed."""
    lines = []
    for block in _code_blocks(text):
        for line in block.splitlines():
            line = line.split("#", 1)[0].strip()
            if line.startswith("causal-ts "):
                lines.append(line)
    return lines


def _options(cmd):
    # Hidden options (e.g. the removed --lag-list, kept only to raise a
    # migration error) do not count: llms.txt must not recommend them.
    opts = {}
    for param in cmd.params:
        if isinstance(param, click.Option) and not param.hidden:
            for opt in param.opts + param.secondary_opts:
                opts[opt] = param
    return opts


def _check_args(cmd, tokens, where):
    """Each ``--opt`` in ``tokens`` exists on ``cmd``; a choice value is valid."""
    opts = _options(cmd)
    for i, tok in enumerate(tokens):
        if not tok.startswith("-") or tok in ("-h", "--help"):
            continue
        name = tok.split("=", 1)[0]
        assert name in opts, f"{where}: {cmd.name} has no option {name}"
        param = opts[name]
        has_value = "=" in tok or i + 1 < len(tokens)
        if isinstance(param.type, click.Choice) and has_value:
            value = tok.split("=", 1)[1] if "=" in tok else tokens[i + 1]
            for v in value.split("|"):
                assert v in param.type.choices, f"{where}: {name} {v!r}"


def test_cli_commands_and_options_exist(text):
    from causalts.cli import main

    lines = _cli_lines(text)
    assert len(lines) > 10
    seen = set()
    for line in lines:
        tokens = shlex.split(line.replace("[", " ").replace("]", " "))[1:]
        while tokens and tokens[0].startswith("-"):  # global options
            opt = tokens.pop(0)
            assert opt in _options(main), f"{line}: no global option {opt}"
            if opt in GLOBAL_VALUE_OPTS:
                tokens.pop(0)
        if not tokens or tokens[0].isupper():  # e.g. causal-ts COMMAND --help
            continue
        name = tokens.pop(0)
        assert name in main.commands, f"{line}: no command {name!r}"
        cmd = main.commands[name]
        seen.add(name)
        if isinstance(cmd, click.Group):
            # e.g. "causal-ts dowhy effect | fit-scm | strength"
            for sub in " ".join(tokens).split("|"):
                sub = sub.split()[0] if sub.split() else ""
                if sub and not sub.startswith("-"):
                    assert sub in cmd.commands, f"{line}: no {name} {sub!r}"
            continue
        _check_args(cmd, tokens, line)
    missing = set(main.commands) - seen
    assert not missing, f"llms.txt does not show: {sorted(missing)}"


def test_discover_flags_line(text):
    """The inline list of useful ``discover`` flags names real options."""
    from causalts.cli import main

    line = next(ln for ln in text.splitlines() if ln.startswith("Useful `discover`"))
    opts = _options(main.commands["discover"])
    for flag in re.findall(r"`(--[^` ]+)", line):
        for name in flag.split("/"):
            assert name in opts, f"discover has no option {name}"


# --- Registries --------------------------------------------------------------


def _registered_names_line(text, marker):
    """Backticked names after ``marker``'s closing ``):`` on its line."""
    line = next(ln for ln in text.splitlines() if ln.startswith(marker))
    return set(re.findall(r"`([\w+:-]+)`", line.split("):", 1)[1]))


def test_algorithm_list_matches_registry(text):
    from causalts.algorithms import _LAZY_ALGO_REGISTRY, list_algorithms

    listed = _registered_names_line(
        text, "Registered names (`causalts.list_algorithms()`"
    )
    assert listed <= set(list_algorithms())
    assert listed == set(_LAZY_ALGO_REGISTRY), "built-in algorithms differ"


def test_ci_test_table_matches_registry(text):
    from causalts.ci_tests import _LAZY_REGISTRY, ci_test_class

    rows = re.findall(r"^\| (`[^|]+) \| (`[^|]+) \|", text, flags=re.M)
    listed = {}
    for names, classes in rows:
        names = re.findall(r"`([\w-]+)`", names)
        classes = re.findall(r"`(\w+)`", classes)
        assert len(names) == len(classes), (names, classes)
        listed.update(zip(names, classes))
    assert set(listed) == set(_LAZY_REGISTRY), "built-in CI tests differ"
    for name, cls in listed.items():
        assert _LAZY_REGISTRY[name][1] == cls, f"{name}: {cls}"
    # The classes are importable from causalts.ci_tests under those names.
    ci_tests = importlib.import_module("causalts.ci_tests")
    for name, cls in listed.items():
        assert getattr(ci_tests, cls) is ci_test_class(name)


def test_named_ci_tests_are_registered(text):
    """CI-test names used in code (``create_ci_test("x"``, ``ci_test="x"``,
    ``--ci-test x``, ``--test x``) are registered."""
    from causalts.ci_tests import list_ci_tests
    from causalts.cli import main

    cli_choices = set(_options(main.commands["discover"])["--ci-test"].type.choices)
    used = set(re.findall(r"create_ci_test\(\"([\w-]+)\"", text))
    used |= set(re.findall(r"ci_test=\"([\w:-]+)\"", text))
    used |= set(re.findall(r"--(?:ci-)?test ([\w:-]+)", text))
    used = {n for n in used if not n.isupper()}  # placeholders such as NAME
    assert used
    for name in used:
        assert name in list_ci_tests() or name in cli_choices, name
