# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Guard the lazy-import surface.

``causalts.grace`` (torch) and the CDNOTS/CEDAR/Tigramite discovery
implementations (torch, causal-learn) are imported on demand to keep ``import
causalts`` and the CLI's informational commands fast.  These tests pin both
halves of that contract: the heavy modules stay unimported, and every public
name still resolves through every import form.

Laziness assertions must run in a fresh interpreter -- sibling test modules
import grace, which would pollute ``sys.modules`` in-process.
"""

import atexit
import functools
import json
import os
import shutil
import subprocess
import sys
import tempfile

import pytest

# Run subprocesses from an empty directory with this checkout first on the
# path, so they test this code and not an installed copy (``-c`` puts the
# working directory on ``sys.path``).
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_EMPTY_CWD = tempfile.mkdtemp(prefix="causalts-lazy-")
atexit.register(shutil.rmtree, _EMPTY_CWD, True)

# "statsmodels" (the bare package), not just "statsmodels.api": the aggregator
# can stay unimported while a submodule import -- e.g. multivariate.cancorr --
# still drags the core package onto the import path.
HEAVY = [
    "torch",
    "causallearn",
    "scipy.stats",
    "statsmodels",
]
LAZY_MODULES = [
    "causalts.cdnots.phase3_utils",
    "causalts.cedar.discovery",
    "causalts.feature_selection",
    "causalts.grace",
    "causalts.inspection",
    "causalts.tigramite_discovery",
]
LAZY_NAMES = ["run_cdnots_gated", "run_stability_selection", "GraceResult"]
# GRACE's neural entry points leave ``__all__`` / ``dir()`` without torch.
_NEURAL_EXPORTS = {"run_grace", "run_stability_selection"}

# Public names that ``causalts/__init__`` exports lazily.
LAZY_EXPORT_NAMES = [
    "AncestralKnowledge",
    "CausalKnowledge",
    "CdnotsResult",
    "Cedar",
    "CedarResult",
    "cdnots_discovery",
    "discover_df",
    "inspect_df",
    "make_c_array",
    "recommend_config",
    "run_cdnots",
    "run_cdnots_plus",
    "run_cedar",
    "run_lpcmci",
    "run_pcmci",
    "run_pcmciplus",
    "run_tigramite",
    "Feature",
    "FeatureSelectionResult",
    "select_features",
]

# ``causalts.cli`` builds every choice list at import time; none of these may
# be pulled in for ``--help``, ``--version`` or shell completion.
CLI_LAZY_MODULES = [
    "torch",
    "causallearn",
    "scipy.stats",
    "causalts.cdnots.phase3_utils",
    "causalts.cedar.discovery",
    "causalts.feature_selection",
    "causalts.grace",
    "causalts.inspection",
    "causalts.tigramite_discovery",
]


def _run(code):
    """Execute *code* in a clean interpreter, return stdout."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(p for p in (ROOT, env.get("PYTHONPATH")) if p)
    env.pop("MPLBACKEND", None)
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        cwd=_EMPTY_CWD,
        env=env,
    )
    assert out.returncode == 0, out.stderr
    return out.stdout.strip()


@functools.lru_cache(maxsize=None)
def _loaded_after(statement):
    """The ``sys.modules`` keys after running *statement* in a clean interpreter
    (one interpreter per statement, shared by its parametrized checks)."""
    out = _run(f"import json, sys\n{statement}\nprint(json.dumps(list(sys.modules)))")
    return frozenset(json.loads(out.splitlines()[-1]))


@pytest.mark.parametrize("mod", HEAVY + LAZY_MODULES)
def test_heavy_module_not_imported_eagerly(mod):
    """A plain ``import causalts`` must not drag in the expensive deps."""
    loaded = _loaded_after("import causalts")
    assert mod not in loaded, f"{mod} was imported eagerly by `import causalts`"


# Plotting, ML and neural-net dependencies that neither ``import causalts``,
# ``from causalts import run_cdnots`` nor ``causal-ts --help`` may load.
CHEAP_PATH_FORBIDDEN = [
    "torch",
    "matplotlib",
    "sklearn",
    "statsmodels",
]
_CLI_HELP = (
    "from causalts.cli import main\n"
    "import sys\n"
    "sys.argv = ['causal-ts', '--help']\n"
    "try:\n"
    "    main()\n"
    "except SystemExit as e:\n"
    "    assert not e.code, e.code"
)


@pytest.mark.parametrize("mod", CHEAP_PATH_FORBIDDEN)
@pytest.mark.parametrize(
    "statement", ["import causalts", "from causalts import run_cdnots", _CLI_HELP]
)
def test_cheap_paths_skip_heavy_dependencies(statement, mod):
    """Package import, the CDNOTS entry point and ``--help`` stay cheap."""
    loaded = _loaded_after(statement)
    assert mod not in loaded, f"{mod} was imported by {statement!r}"


_STORED_BACKEND = (
    # The stored rcParams value: reading ``matplotlib.get_backend()`` would
    # resolve the auto backend, which is ``agg`` on any headless machine anyway.
    "str(dict.__getitem__(sys.modules['matplotlib'].rcParams, 'backend')).lower()"
)


@pytest.mark.parametrize("preload", [False, True], ids=["unloaded", "preloaded"])
def test_cli_command_selects_agg(preload):
    """A command selects Agg: via ``MPLBACKEND`` while matplotlib is not loaded,
    via ``matplotlib.use`` once it is."""
    out = _run(
        "import os, sys\n"
        + (
            "import matplotlib\n"
            "matplotlib.use('svg')\n"  # a known non-Agg backend, whatever the rc says
            f"assert {_STORED_BACKEND} == 'svg'\n"
            if preload
            else ""
        )
        + "from click.testing import CliRunner\n"
        "from causalts.cli import main\n"
        "assert 'MPLBACKEND' not in os.environ\n"
        "r = CliRunner().invoke(main, ['ci-test-info'])\n"
        "assert r.exit_code == 0, r.output\n"
        "if 'matplotlib' in sys.modules:\n"
        f"    print({_STORED_BACKEND})\n"
        "else:\n"
        "    print(os.environ.get('MPLBACKEND', '').lower())"
    )
    assert out.splitlines()[-1] == "agg"


@pytest.mark.parametrize("mod", CLI_LAZY_MODULES)
def test_cli_import_does_not_load_discovery(mod):
    """Building the CLI choice lists must not import an implementation."""
    loaded = _loaded_after("import causalts.cli")
    assert mod not in loaded, f"{mod} was imported by `import causalts.cli`"


def test_cli_help_and_version_do_not_load_torch():
    code = (
        "import sys; from click.testing import CliRunner; "
        "from causalts.cli import main; "
        "r1 = CliRunner().invoke(main, ['--help']); "
        "r2 = CliRunner().invoke(main, ['--version']); "
        "print(r1.exit_code, r2.exit_code, 'torch' in sys.modules)"
    )
    assert _run(code) == "0 0 False"


def test_list_algorithms_does_not_import_implementations():
    code = (
        "import sys; from causalts.algorithms import list_algorithms; "
        "names = list_algorithms(); "
        "print(all(n in names for n in ('cdnots', 'cdnots+', 'cedar')), "
        "'torch' in sys.modules, 'causalts.cdnots.phase3_utils' in sys.modules, "
        "'causalts.cedar.discovery' in sys.modules)"
    )
    assert _run(code) == "True False False False"


def test_discovery_names_resolve_by_attribute():
    code = (
        "import causalts; "
        + "; ".join(f"assert causalts.{n} is not None" for n in LAZY_EXPORT_NAMES)
        + "; print('ok')"
    )
    assert _run(code) == "ok"


def test_discovery_names_resolve_by_from_import():
    code = "from causalts import " + ", ".join(LAZY_EXPORT_NAMES) + "; print('ok')"
    assert _run(code) == "ok"


def test_discovery_names_exported_by_star_import():
    code = (
        "exec('from causalts import *'); "
        + "; ".join(f"assert {n} is not None" for n in LAZY_EXPORT_NAMES)
        + "; print('ok')"
    )
    assert _run(code) == "ok"


def test_plotting_import_does_not_load_numba():
    """``import causalts.plotting`` must not compile numba code: parallel Sphinx
    workers import it for autodoc and crashed racing on numba's cache."""
    loaded = _run("import sys, causalts.plotting; print('numba' in sys.modules)")
    assert loaded == "False", "numba was imported by `import causalts.plotting`"
    # Introspection of the module (doctest, autodoc :members:) must not load it.
    code = (
        "import sys, inspect, causalts.plotting._lag_adjust as m; "
        "inspect.getmembers(m); [inspect.unwrap(v) for _, v in inspect.getmembers(m)]; "
        "print('numba' in sys.modules)"
    )
    assert _run(code) == "False", "introspecting _lag_adjust imported numba"


@pytest.mark.parametrize("name", LAZY_NAMES)
def test_lazy_name_resolves_by_attribute(name):
    assert _run(f"import causalts; print(causalts.{name}.__name__)")


@pytest.mark.parametrize("name", LAZY_NAMES)
def test_lazy_name_resolves_by_from_import(name):
    assert _run(f"from causalts import {name}; print({name}.__name__)")


@pytest.mark.parametrize(
    "name",
    [
        pytest.param(n, marks=pytest.mark.grace) if n in _NEURAL_EXPORTS else n
        for n in LAZY_NAMES
    ],
)
def test_lazy_name_exported_by_star_import(name):
    """Regression: __getattr__ alone does not feed ``from causalts import *``."""
    assert _run(f"exec('from causalts import *'); print({name}.__name__)")


@pytest.mark.parametrize(
    "sub",
    [
        "grace",
        "plotting",
        "cedar",
        "cdnots",
        "ci_tests",
        "feature_selection",
        "inspection",
        "tigramite_discovery",
        "utils",
    ],
)
def test_submodule_attribute_access(sub):
    """These subpackages stay reachable as package attributes without eager
    imports."""
    assert _run(f"import causalts; print(causalts.{sub}.__name__)") == f"causalts.{sub}"


@pytest.mark.parametrize("owner", ["causalts", "causalts.cedar"])
def test_removed_sypi_points_to_cedar(owner):
    import importlib

    hint = r"run_cedar\(\).*causalts<=0\.29\.0"
    module = importlib.import_module(owner)
    with pytest.raises(AttributeError, match=hint):
        getattr(module, "SYPI")
    assert not hasattr(module, "SYPI")
    assert getattr(module, "SYPI", None) is None
    # Python would swap an AttributeError for a generic message here.
    with pytest.raises(ImportError, match=hint):
        exec(f"from {owner} import SYPI", {})
    assert "SYPI" not in dir(importlib.import_module(owner))
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("causalts.cedar.legacy")


def test_direct_submodule_import_still_works():
    assert _run("import causalts.grace.gated_discovery as g; print(g.__name__)")


def test_import_submodule_before_package():
    """Importing a lazy submodule first must not deadlock or double-register."""
    assert _run(
        "import causalts.grace; import causalts; "
        "from causalts.algorithms import list_algorithms; print(list_algorithms())"
    )


def test_grace_registered_without_importing_torch():
    """The registry lists grace lazily; listing must not pay the import cost."""
    out = _run(
        "import sys; from causalts.algorithms import list_algorithms; "
        "names = list_algorithms(); "
        "print(('grace' in names) and ('grace-ss' in names), "
        "'torch' in sys.modules)"
    )
    assert out == "True False"


def test_unknown_attribute_raises_attribute_error():
    import causalts

    with pytest.raises(AttributeError, match="has no attribute"):
        causalts.definitely_not_a_thing


def test_unknown_algorithm_still_raises_value_error():
    from causalts.algorithms import run_algorithm

    with pytest.raises(ValueError, match="Unknown algorithm"):
        run_algorithm("bogus", None, None, 1)


def test_dir_lists_lazy_names():
    import causalts

    listed = dir(causalts)
    neural_ok = causalts._grace_installed()
    for name in LAZY_NAMES + LAZY_EXPORT_NAMES + ["grace"]:
        if name in _NEURAL_EXPORTS and not neural_ok:
            assert name not in listed, name
            continue
        assert name in listed, f"{name} missing from dir(causalts)"


def test_all_keeps_the_eager_surface():
    """``__all__`` keeps the public surface without incidentally imported
    subpackages."""
    import causalts

    out = _run(
        "import causalts; print(len(causalts.__all__), "
        "'ci_tests' in causalts.__all__, 'utils' in causalts.__all__, "
        "'tigramite_discovery' in causalts.__all__)"
    )
    n = 46 if causalts._grace_installed() else 46 - len(_NEURAL_EXPORTS)
    assert out == f"{n} True True False"
