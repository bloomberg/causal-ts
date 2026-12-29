# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Paths that must keep working when a dependency is missing.

causal-learn is optional (the ``causal-learn`` extra) and statsmodels is no
dependency at all; scikit-learn, tqdm and matplotlib are still core
dependencies, but only some features need each. These tests make one of them
unimportable in a fresh interpreter and run
the paths that do not need it, so a new top-level import cannot quietly make it
required again.
"""

import atexit
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_EMPTY_CWD = tempfile.mkdtemp(prefix="causalts-optdeps-")
atexit.register(shutil.rmtree, _EMPTY_CWD, True)

_PRELUDE = textwrap.dedent(
    """
    import sys, warnings
    BLOCK = set(sys.argv[1].split(","))

    class _Blocker:
        def find_spec(self, fullname, path=None, target=None):
            if fullname.split(".")[0] in BLOCK:
                raise ModuleNotFoundError(f"No module named {fullname!r} (blocked)",
                                          name=fullname)
            return None

    sys.meta_path.insert(0, _Blocker())
    warnings.simplefilter("ignore")
    import numpy as np, pandas as pd

    def frame(T=300, missing=False):
        rng = np.random.default_rng(0)
        X = rng.standard_normal((T, 3))
        for t in range(1, T):
            X[t, 1] += 0.8 * X[t - 1, 0]
            X[t, 2] += 0.7 * np.tanh(X[t - 1, 1])
        if missing:
            X[[5, 40, 77], 1] = np.nan
        return pd.DataFrame(X, columns=["a", "b", "c"])

    def parcorr():
        from causalts.ci_tests import ParCorr
        return ParCorr(np.zeros((2, 2)), device="cpu")
    """
)

CEDAR = (
    "from causalts import run_cedar\nres = run_cedar(frame(), parcorr(), max_lag=2)\n"
)
CASES = {
    "causallearn": {
        "import causalts.inspection": "import causalts.inspection",
        "import causalts.plotting": "import causalts.plotting",
        "default Cedar": CEDAR,
        "Cedar with a C node": (
            "from causalts import run_cedar\n"
            "run_cedar(frame(), parcorr(), max_lag=2, c_preset='linear')\n"
        ),
        "Cedar with missing values": (
            "from causalts import run_cedar\n"
            "run_cedar(frame(missing=True), parcorr(), max_lag=2)\n"
        ),
        "plot a Cedar result": CEDAR
        + "import matplotlib; matplotlib.use('Agg'); res.plot()\n",
        "inspect_df": "from causalts import inspect_df\ninspect_df(frame())\n",
        "import causalts.confounders": "import causalts.confounders",
        "CDNOTS": (
            "from causalts import run_cdnots\n"
            "run_cdnots(frame(), indep_test=parcorr(), num_lags=2)\n"
        ),
        "CDNOTS+ with a C node and knowledge": (
            "from causalts import CausalKnowledge, run_cdnots_plus\n"
            "kn = CausalKnowledge().forbid_edge('c', 'a')\n"
            "run_cdnots_plus(frame(), indep_test=parcorr(), num_lags=2,"
            " include_C=True, knowledge=kn)\n"
        ),
        "REAP with contemporaneous links": (
            "from causalts import run_reap\n"
            "run_reap(frame(), max_lag=2, contemporaneous=True, verbose=False)\n"
        ),
        "fisherz, chisq and gsquared": (
            "from causalts.ci_tests import create_ci_test\n"
            "x = frame().values\n"
            "create_ci_test('fisherz', x)(0, 1, [2])\n"
            "d = (x > 0).astype(float)\n"
            "create_ci_test('chisq', d)(0, 1, [2])\n"
            "create_ci_test('gsquared', d)(0, 1, [2])\n"
        ),
        "CDNOTS with background_knowledge": (
            "from causalts.cdnots import make_background_knowledge, run_cdnots\n"
            "bk = make_background_knowledge(['a', 'b', 'c'], num_lags=2,"
            " forbidden=[('c', 'a', 1, 0)])\n"
            "res = run_cdnots(frame(), indep_test=parcorr(), num_lags=2,"
            " background_knowledge=bk)\n"
            "assert (2, 0, 1) in res.background_knowledge_forbidden\n"
        ),
        "the forbidden cells of copied knowledge": (
            "from causalts._graph.BackgroundKnowledge import BackgroundKnowledge\n"
            "from causalts.cdnots.phase3_utils import"
            " background_knowledge_forbidden_cells as cells\n"
            "bk = BackgroundKnowledge().add_forbidden_by_pattern('^X1$', '^X0$')\n"
            "assert cells(bk, (2, 2, 1)) == {(1, 0, 0)}\n"
        ),
        "a causal-learn integration says what to install": (
            "from causalts import run_cedar\n"
            "res = run_cedar(frame(), parcorr(), max_lag=2)\n"
            "try:\n    res.to('causallearn')\n"
            "except ImportError as e:\n"
            "    assert 'pip install \"causalts[causal-learn]\"' in str(e), e\n"
            "else:\n    raise AssertionError('no ImportError')\n"
        ),
        "GES's causal-learn fallback names the score that chose it": (
            "from causalts.baselines import ges_discovery\n"
            "try:\n"
            "    ges_discovery(frame(), max_lag=0, score_func='local_score_BDeu',"
            " engine='fast')\n"
            "except ImportError as e:\n"
            "    assert \"score_func='local_score_BDeu'\" in str(e), e\n"
            "    assert 'engine=' not in str(e), e\n"
            "else:\n    raise AssertionError('no ImportError')\n"
        ),
    },
    "sklearn": {
        "import causalts.confounders": "import causalts.confounders",
        "import causalts.effects.forecast": "import causalts.effects.forecast",
        "a ParCorr test": (
            "from causalts.ci_tests import ParCorr\n"
            "ParCorr(frame().values, device='cpu')(0, 1, [2])\n"
        ),
        "import causalts.plotting": "import causalts.plotting",
    },
    "statsmodels": {
        "import causalts.confounders": "import causalts.confounders",
        "default Cedar": CEDAR,
        "ADF / KPSS stationarity check": (
            "from causalts.utils.stationarity import check_stationarity_observed\n"
            "r = check_stationarity_observed(frame())['results']\n"
            "assert all(np.isfinite(x['adf_pvalue']) for x in r), r\n"
            "assert all(np.isfinite(x['kpss_pvalue']) for x in r), r\n"
        ),
        "inspect_df (PACF lag suggestion)": (
            "from causalts import inspect_df\ninspect_df(frame())\n"
        ),
        "LUCID filters (HAC OLS, Ljung-Box)": (
            "from causalts.confounders import routed_deconf as rd\n"
            "g = np.zeros((3, 3, 3), dtype=int); g[0, 1, 1] = g[1, 2, 1] = 1\n"
            "rd.pds_filter(frame(), g, 2, 0.05)\n"
            "rd.factor_pds_filter(frame(), g, 2)\n"
            "assert rd._vol_clustering_pvalue(frame().values) is not None\n"
        ),
        "VAR-EM imputation": (
            "from causalts.imputation import var_em_impute\n"
            "assert not var_em_impute(frame(missing=True), p=2).isna().any().any()\n"
        ),
        "tetrad VAR prewhitening": (
            "from causalts.utils.tetrad import check_tetrads\n"
            "assert check_tetrads(frame().values)['prewhitened']\n"
        ),
        "forecaster univariate fallback (AR and native ETS)": (
            "from causalts.effects.forecast import _fit_auto_ets\n"
            "assert np.isfinite(_fit_auto_ets(frame()['a'].to_numpy())"
            ".forecast(3)).all()\n"
        ),
    },
    "tqdm": {
        "CDNOTS": (
            "from causalts import run_cdnots\n"
            "run_cdnots(frame(), indep_test=parcorr(), num_lags=2)\n"
        ),
        "CDNOTS asking for a progress bar": (
            "from causalts import run_cdnots\n"
            "run_cdnots(frame(), indep_test=parcorr(), num_lags=2, show_progress=True)\n"
        ),
        "CDNOTS+ asking for a progress bar": (
            "from causalts import run_cdnots_plus\n"
            "run_cdnots_plus(frame(), indep_test=parcorr(), num_lags=2,"
            " show_progress=True)\n"
        ),
    },
    "matplotlib": {
        "causal-ts --help": (
            "from causalts.cli import main\n"
            "try:\n    main(['--help'], standalone_mode=False)\n"
            "except SystemExit:\n    pass\n"
        ),
        "default Cedar": CEDAR,
    },
}
PARAMS = [
    (dep, name, code) for dep, cases in CASES.items() for name, code in cases.items()
]


@pytest.mark.parametrize(
    "blocked,name,code", PARAMS, ids=[f"no-{d}: {n}" for d, n, _ in PARAMS]
)
def test_path_runs_without(blocked, name, code):
    env = dict(os.environ, PYTHONPATH=ROOT, MPLBACKEND="Agg")
    out = subprocess.run(
        [sys.executable, "-c", _PRELUDE + code + "\nprint('ok')\n", blocked],
        capture_output=True,
        text=True,
        cwd=_EMPTY_CWD,
        env=env,
        timeout=600,
    )
    assert out.returncode == 0 and out.stdout.strip().endswith(
        "ok"
    ), f"{name} failed with {blocked} blocked:\n{out.stderr[-3000:]}"


@pytest.mark.causallearn
def test_forbidden_cells_of_causallearn_knowledge():
    """causal-learn knowledge (wrapped) and our copy rule out the same cells."""
    from causallearn.utils.PCUtils.BackgroundKnowledge import (
        BackgroundKnowledge as CLBackgroundKnowledge,
    )

    from causalts._graph.BackgroundKnowledge import BackgroundKnowledge
    from causalts.cdnots.phase3_utils import background_knowledge_forbidden_cells

    def rules(bk):
        # lag 0: X1 -> X0 forbidden; lag 1: both directions of X2(t-1) - X0(t)
        bk.add_forbidden_by_pattern("^X1$", "^X0$")
        bk.add_forbidden_by_pattern("^X2$", "^X0$")
        bk.add_forbidden_by_pattern("^X0$", "^X2$")
        return bk

    shape = (2, 2, 2)
    ours = background_knowledge_forbidden_cells(rules(BackgroundKnowledge()), shape)
    theirs = background_knowledge_forbidden_cells(rules(CLBackgroundKnowledge()), shape)
    assert ours == theirs == {(1, 0, 0), (0, 0, 1)}


def test_extras_named_by_install_hints_exist():
    """The extras the errors and docs name exist, and the aggregate keeps its
    shape: no PyTorch in `recommended`, the Python marker only on its DoWhy
    entry (so an explicit causalts[dowhy] on 3.14 fails loudly), and grace
    an alias of the torch extra."""
    try:
        import tomllib
    except ImportError:  # Python 3.10
        tomllib = pytest.importorskip("tomli")
    with open(os.path.join(ROOT, "pyproject.toml"), "rb") as f:
        extras = tomllib.load(f)["project"]["optional-dependencies"]
    named = {"causal-learn", "tigramite", "dowhy", "parquet", "graphviz"}
    assert named | {"torch", "grace", "recommended"} <= set(extras)
    rec = extras["recommended"]
    assert len(rec) == 2, rec
    assert not any("torch" in r or "grace" in r for r in rec), rec
    assert [r for r in rec if ";" in r] == ["causalts[dowhy]; python_version < '3.14'"]
    plain = next(r for r in rec if ";" not in r)
    assert set(plain[len("causalts[") : -1].split(",")) == named - {"dowhy"}
    assert all(";" not in r for r in extras["dowhy"]), extras["dowhy"]
    assert extras["grace"] == ["causalts[torch]"]  # kept as an alias


@pytest.mark.parametrize(
    "installed, ok",
    [("0.1.3.9", False), ("0.1.4.7", False), ("0.1.4.8", True), ("0.1.4.10rc1", True)],
)
def test_an_old_causallearn_is_named_with_the_upgrade(monkeypatch, installed, ok):
    """A causal-learn older than the extra's pin (left by an upgrade from the
    releases that allowed >=0.1.3) fails at the guard with the upgrade command,
    not later on a missing symbol; the guard's minimum is the extra's pin."""
    import types

    from causalts._graph import compat

    monkeypatch.setitem(sys.modules, "causallearn", types.ModuleType("causallearn"))

    def version(dist):
        assert dist == "causal-learn"
        return installed

    monkeypatch.setattr(compat.metadata, "version", version)
    if ok:
        compat.require_causallearn("feature X")
    else:
        with pytest.raises(ImportError, match=installed.replace(".", r"\.")) as e:
            compat.require_causallearn("feature X")
        assert "feature X needs causal-learn 0.1.4.8 or newer" in str(e.value)
        assert 'pip install -U "causalts[causal-learn]"' in str(e.value)

    try:
        import tomllib
    except ImportError:  # Python 3.10
        tomllib = pytest.importorskip("tomli")
    with open(os.path.join(ROOT, "pyproject.toml"), "rb") as f:
        extras = tomllib.load(f)["project"]["optional-dependencies"]
    assert extras["causal-learn"] == [f"causal-learn>={compat.MIN_CAUSALLEARN}"]


def _statsmodels_imports(path, packages=("statsmodels",)):
    """``(function, lineno)`` of every import of ``packages`` (statsmodels by
    default) in a module; function is the innermost enclosing function name, or
    None at module level. Dynamic imports and availability probes with a literal
    name (``import_module("statsmodels...")``, ``__import__(...)``,
    ``find_spec(...)``) count; computed names are out of its reach."""
    import ast

    with open(path, encoding="utf-8") as fh:
        tree = ast.parse(fh.read(), filename=path)
    found = []

    def is_sm(name):
        return any(name == p or name.startswith(p + ".") for p in packages)

    def visit(node, func):
        for child in ast.iter_child_nodes(node):
            inner = func
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                inner = child.name
            if isinstance(child, ast.Import):
                if any(is_sm(a.name) for a in child.names):
                    found.append((inner, child.lineno))
            elif isinstance(child, ast.ImportFrom):
                if child.module and is_sm(child.module):
                    found.append((inner, child.lineno))
            elif isinstance(child, ast.Call) and child.args:
                callee = child.func
                name = getattr(callee, "attr", None) or getattr(callee, "id", None)
                arg = child.args[0]
                if (
                    name in ("import_module", "__import__", "find_spec")
                    and isinstance(arg, ast.Constant)
                    and isinstance(arg.value, str)
                    and is_sm(arg.value)
                ):
                    found.append((inner, child.lineno))
            visit(child, inner)

    visit(tree, None)
    return found


def test_statsmodels_is_no_dependency():
    """statsmodels is not a direct dependency: no core requirement or extra
    (``dev`` included) lists it, and no library module imports it (statically, see
    :func:`_statsmodels_imports`). Any mention of the removed extra (alone or in
    a list such as ``causalts[dowhy,statsmodels]``) is refused in the docs,
    examples and CI workflows; CHANGELOG.md is exempt for history notes. The
    core CI profile runs the suite without statsmodels installed."""
    try:
        import tomllib
    except ImportError:  # Python 3.10
        tomllib = pytest.importorskip("tomli")
    with open(os.path.join(ROOT, "pyproject.toml"), "rb") as f:
        project = tomllib.load(f)["project"]
    extras = project["optional-dependencies"]
    assert "statsmodels" not in extras
    deps = project["dependencies"] + [d for ds in extras.values() for d in ds]
    assert not [d for d in deps if d.lower().startswith("statsmodels")], deps

    found, stale = [], []
    for dirpath, _, files in os.walk(os.path.join(ROOT, "causalts")):
        for name in files:
            if not name.endswith(".py"):
                continue
            path = os.path.join(dirpath, name)
            rel = os.path.relpath(path, ROOT)
            for _func, line in _statsmodels_imports(path):
                found.append(f"{rel}:{line}")
            with open(path, encoding="utf-8") as fh:
                src = fh.read()
            if "require_statsmodels" in src or "causalts[statsmodels" in src:
                stale.append(rel)
    docs = [
        os.path.join(ROOT, n)
        for n in ("README.md", "AGENTS.md", "CONTRIBUTING.md", "CHANGELOG.md")
    ]
    for top in ("docs", "examples", os.path.join(".github", "workflows")):
        for dirpath, _, files in os.walk(os.path.join(ROOT, top)):
            if "_build" in dirpath:
                continue
            docs += [
                os.path.join(dirpath, n)
                for n in files
                if n.endswith((".md", ".rst", ".ipynb", ".txt", ".yml", ".yaml"))
            ]
    # Any mention of the extra is stale, except in CHANGELOG.md, where a history
    # note may say the extra does not exist.
    extra_re = re.compile(r"causalts\[[^\]]*\bstatsmodels\b")
    for path in docs:
        if os.path.exists(path) and not path.endswith("CHANGELOG.md"):
            with open(path, encoding="utf-8") as fh:
                for lineno, line in enumerate(fh, 1):
                    if extra_re.search(line):
                        stale.append(f"{os.path.relpath(path, ROOT)}:{lineno}")
    assert not found, found
    assert not stale, stale


_LIGHTNING = ("pytorch_lightning", "lightning", "lightning_fabric")


def test_lightning_is_no_dependency():
    """GRACE trains with its own PyTorch loop: no requirement or extra lists
    PyTorch Lightning, no library module imports it or asks whether it is
    installed, neither do the experiment scripts or the example notebooks' code
    cells, and the install docs do not mention it."""
    try:
        import tomllib
    except ImportError:  # Python 3.10
        tomllib = pytest.importorskip("tomli")
    with open(os.path.join(ROOT, "pyproject.toml"), "rb") as f:
        project = tomllib.load(f)["project"]
    extras = project["optional-dependencies"]
    deps = project["dependencies"] + [d for ds in extras.values() for d in ds]
    assert not [
        d
        for d in deps
        if d.lower().replace("_", "-").startswith(("pytorch-lightning", "lightning"))
    ], deps

    found = []
    for dirpath, _, files in os.walk(os.path.join(ROOT, "causalts")):
        for name in files:
            if not name.endswith(".py"):
                continue
            path = os.path.join(dirpath, name)
            rel = os.path.relpath(path, ROOT)
            found += [
                f"{rel}:{line}" for _, line in _statsmodels_imports(path, _LIGHTNING)
            ]
            with open(path, encoding="utf-8") as fh:
                if "pytorch_lightning" in fh.read():  # e.g. find_spec gating
                    found.append(rel)
    for dirpath, _, files in os.walk(os.path.join(ROOT, "experiments")):
        for name in files:
            if name.endswith(".py"):
                path = os.path.join(dirpath, name)
                rel = os.path.relpath(path, ROOT)
                found += [
                    f"{rel}:{line}"
                    for _, line in _statsmodels_imports(path, _LIGHTNING)
                ]
    # The example notebooks' code cells (magics make them unparsable as a whole).
    import json
    import re

    lightning_import = re.compile(
        r"^\s*(import|from)\s+(pytorch_lightning|lightning|lightning_fabric)\b",
        re.MULTILINE,
    )
    for dirpath, _, files in os.walk(os.path.join(ROOT, "examples")):
        for name in files:
            if not name.endswith(".ipynb"):
                continue
            path = os.path.join(dirpath, name)
            with open(path, encoding="utf-8") as fh:
                cells = json.load(fh)["cells"]
            for i, cell in enumerate(cells):
                src = "".join(cell["source"])
                if cell["cell_type"] == "code" and (
                    lightning_import.search(src) or "pytorch_lightning" in src
                ):
                    found.append(f"{os.path.relpath(path, ROOT)} cell {i}")
    assert not found, found

    docs = [
        os.path.join(ROOT, n) for n in ("README.md", "AGENTS.md", "CONTRIBUTING.md")
    ]
    docs.append(os.path.join(ROOT, "llms.txt"))
    for dirpath, _, files in os.walk(os.path.join(ROOT, "docs")):
        if "_build" not in dirpath:
            docs += [
                os.path.join(dirpath, n) for n in files if n.endswith((".md", ".rst"))
            ]
    stale = []
    for path in docs:
        if os.path.exists(path):
            with open(path, encoding="utf-8") as fh:
                if "lightning" in fh.read().lower():
                    stale.append(os.path.relpath(path, ROOT))
    assert not stale, stale


def test_dcor_is_no_dependency():
    """``causalts.utils._dcor`` replaces the ``dcor`` package: no requirement or
    extra (``dev`` included) lists it and no library module imports it. The
    tests compare against stored ``dcor`` values (``tests/golden``)."""
    import re

    try:
        import tomllib
    except ImportError:  # Python 3.10
        tomllib = pytest.importorskip("tomli")
    with open(os.path.join(ROOT, "pyproject.toml"), "rb") as f:
        project = tomllib.load(f)["project"]
    extras = project["optional-dependencies"]
    deps = project["dependencies"] + [d for ds in extras.values() for d in ds]
    assert not [d for d in deps if re.match(r"dcor\b", d.lower())], deps

    found = []
    for dirpath, _, files in os.walk(os.path.join(ROOT, "causalts")):
        for name in files:
            if name.endswith(".py"):
                path = os.path.join(dirpath, name)
                rel = os.path.relpath(path, ROOT)
                found += [
                    f"{rel}:{line}" for _, line in _statsmodels_imports(path, ("dcor",))
                ]
    assert not found, found
