# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""The examples of docs/extending.md run and do what the page says.

The page includes ``examples/extending/*.py`` verbatim, so these tests cover
its code: the custom CI test (registration, cache key, seeds, NaN / constant /
inf inputs, use by name), the custom algorithm (``cg_tig`` convention, entry
point through a real temporary distribution, CLI) and the benchmark script.
"""

import importlib
import inspect
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

import causalts.algorithms as algorithms
import causalts.ci_tests as ci_tests
from causalts import CausalResult, discover_df
from causalts.algorithms import list_algorithms, run_algorithm
from causalts.ci_tests import create_ci_test, list_ci_tests
from causalts.ci_tests.cit_test import CIUntestableError

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "extending"
CI_NAME, ALGO_NAME = "rank-parcorr", "past-ci"


def _forget_plugins():
    ci_tests._REGISTRY.pop(CI_NAME, None)
    algorithms._ALGO_REGISTRY.pop(ALGO_NAME, None)
    for mod in ("my_ci_test", "my_algorithm", "benchmark", "causal_ts_with_plugins"):
        sys.modules.pop(mod, None)


@pytest.fixture
def plugins(monkeypatch):
    """Import the two example modules (which registers them), then undo it."""
    monkeypatch.syspath_prepend(str(EXAMPLES))
    _forget_plugins()
    ci_mod = importlib.import_module("my_ci_test")
    algo_mod = importlib.import_module("my_algorithm")
    yield ci_mod, algo_mod
    _forget_plugins()


@pytest.fixture
def chain():
    """X0(t-1) -> X1(t) monotone nonlinear, X1(t-1) -> X2(t) linear."""
    rng = np.random.default_rng(0)
    T = 300
    x = rng.standard_normal((T, 3))
    for t in range(1, T):
        x[t, 1] += 1.5 * np.exp(0.8 * x[t - 1, 0])
        x[t, 2] += 0.8 * x[t - 1, 1]
    return pd.DataFrame(x, columns=["X0", "X1", "X2"])


def _lagged_pair(df):
    """Columns X0(t-1), X1(t), X2(t-1) as one array."""
    v = df.to_numpy()
    return np.column_stack([v[:-1, 0], v[1:, 1], v[:-1, 2]])


@pytest.fixture
def reloaded_cli():
    """``causalts.cli`` re-imported, as the wrapper's late import would see it."""
    import causalts.cli as cli_module

    yield lambda: importlib.reload(cli_module).main
    _forget_plugins()
    algorithms._entry_points_loaded = False
    algorithms._ENTRY_POINT_REGISTRY.clear()
    importlib.reload(cli_module)


# ── the CI test ──────────────────────────────────────────────────────────────
def test_ci_test_registers_and_answers(plugins, chain):
    assert CI_NAME in list_ci_tests()
    ci = create_ci_test(CI_NAME, _lagged_pair(chain))
    assert isinstance(ci, plugins[0].RankParCorr)
    p_dep, stat = ci(0, 1)
    assert p_dep < 1e-6 and stat > 0
    p_ind, _ = ci(0, 2)
    assert p_ind > 0.01
    p, stat = ci(0, 1, np.array([2]))  # Cedar passes an array
    assert 0.0 <= p <= 1.0 and isinstance(stat, float)


def test_ci_test_cache_key(plugins, chain, monkeypatch, tmp_path):
    cls = plugins[0].RankParCorr
    data = _lagged_pair(chain)
    calls = []
    real = cls._compute

    def counting(self, *a, **kw):
        calls.append(1)
        return real(self, *a, **kw)

    monkeypatch.setattr(cls, "_compute", counting)
    ci = cls(data, cache_dir=str(tmp_path))
    first = ci(0, 1, [2])
    assert ci(1, 0, [2]) == first  # X/Y swap: one test
    assert len(calls) == 1
    # Another option is another cache entry.
    assert cls(data, n_perm=19)._cache_param() != ci._cache_param()
    # A permutation p-value depends on the seed, so the seed is in the key.
    assert (
        cls(data, n_perm=19, seed=1)._cache_param()
        != cls(data, n_perm=19, seed=2)._cache_param()
    )

    # On-disk cache: a fresh instance reuses the entry...
    ci.flush_cache()
    calls.clear()
    assert cls(data, cache_dir=str(tmp_path))(0, 1, [2]) == first
    assert calls == []
    # ...until CACHE_VERSION is bumped.
    monkeypatch.setattr(cls, "CACHE_VERSION", "v2")
    cls(data, cache_dir=str(tmp_path))(0, 1, [2])
    assert len(calls) == 1


def test_ci_test_seed_makes_permutations_reproducible(plugins, chain):
    data = _lagged_pair(chain)
    a = create_ci_test(CI_NAME, data, n_perm=49, seed=7)
    b = create_ci_test(CI_NAME, data, n_perm=49, seed=7)
    b(0, 1)  # a different call order must not change the answer
    assert a(0, 2) == b(0, 2)
    others = {create_ci_test(CI_NAME, data, n_perm=49, seed=s)(0, 2) for s in range(5)}
    assert len(others) > 1  # the seed is actually used
    # order_independent=True: both orientations give one answer.
    fwd = create_ci_test(CI_NAME, data, n_perm=49, order_independent=True)(0, 2)
    rev = create_ci_test(CI_NAME, data, n_perm=49, order_independent=True)(2, 0)
    assert fwd == rev


def test_ci_test_nan_constant_and_inf(plugins, chain):
    data = _lagged_pair(chain)
    with_nan = data.copy()
    with_nan[::10, 2] = np.nan
    rows = ~np.isnan(with_nan).any(axis=1)
    assert create_ci_test(CI_NAME, with_nan)(0, 1, [2]) == pytest.approx(
        create_ci_test(CI_NAME, data[rows])(0, 1, [2])
    )

    const = data.copy()
    const[:, 2] = 0.1
    assert create_ci_test(CI_NAME, const)(0, 2) == (1.0, 0.0)

    inf = data.copy()
    inf[5, 1] = np.inf
    with pytest.raises(ValueError, match="infinite"):
        create_ci_test(CI_NAME, inf)(0, 1)

    short = create_ci_test(CI_NAME, data[:10])
    assert short(0, 1) == (1.0, 0.0)  # legacy answer for too few rows
    short.set_strict_untestable(True)
    with pytest.raises(CIUntestableError):
        short(0, 1)


def test_ci_test_z_explaining_one_input_is_untestable(plugins):
    """A residual that is rounding noise must not read as dependence, even when
    the other residual is large."""
    z = np.random.default_rng(13).standard_normal(200)
    data = np.column_stack([np.exp(z), z**2, z])  # rank(exp z) == rank(z)
    ci = create_ci_test(CI_NAME, data)
    assert ci(0, 1, [2]) == (1.0, 0.0)
    strict = create_ci_test(CI_NAME, data)
    strict.set_strict_untestable(True)
    with pytest.raises(CIUntestableError, match="numerical_failure"):
        strict(0, 1, [2])


def test_ci_test_redundant_conditioning_columns_change_nothing(plugins):
    """Degrees of freedom follow the rank of [1, Z], not the number of columns."""
    rng = np.random.default_rng(1)
    z, x = rng.standard_normal(100), rng.standard_normal(100)
    y = 0.4 * x + rng.standard_normal(100)
    once = create_ci_test(CI_NAME, np.column_stack([x, y, z]))(0, 1, [2])
    data = np.column_stack([x, y] + [z] * 90 + [np.ones(100)])
    repeated = create_ci_test(CI_NAME, data)(0, 1, list(range(2, 93)))
    assert repeated == pytest.approx(once)
    assert once[0] < 1e-3


def test_ci_test_permutation_null_with_large_conditioning_set(plugins):
    """Re-residualising each shuffle keeps the null calibrated when Z is large."""
    rng = np.random.default_rng(0)
    trials, rejections = 60, 0
    for t in range(trials):
        data = rng.standard_normal((60, 47))
        ci = create_ci_test(CI_NAME, data, n_perm=49, seed=t, min_samples=10)
        rejections += ci(0, 1, list(range(2, 47)))[0] <= 0.05
    assert rejections / trials < 0.15  # nominal 0.05; plain shuffling gave ~0.4


def test_ci_test_follows_reassigned_data(plugins, chain):
    """Engines set ``ci.data`` directly; the answer must follow the new data."""
    ci = create_ci_test(CI_NAME, np.zeros((2, 2)))  # the CLI's placeholder
    ci.data = _lagged_pair(chain)
    assert ci(0, 1)[0] < 1e-6
    ci.data = np.random.default_rng(1).standard_normal((300, 3))
    assert ci(0, 1)[0] > 1e-3


def test_ci_test_by_name_in_cdnots_and_cedar(plugins, chain):
    res = discover_df(chain, algorithm="cdnots", ci_test=CI_NAME, max_lag=1)
    assert res.cg_tig[0, 1, 1] == 1
    ci = create_ci_test(CI_NAME, chain.values)
    res = run_algorithm("cedar", df=chain, ci_test=ci, max_lag=1, lag_method="pearson")
    assert res.cg_tig[0, 1, 1] == 1


def test_ci_test_in_cli_via_wrapper(plugins, reloaded_cli, chain, tmp_path):
    csv = tmp_path / "d.csv"
    chain.to_csv(csv, index=False)
    out = tmp_path / "out"
    result = CliRunner().invoke(
        reloaded_cli(),
        ["-o", str(out), "-q", "-d", "cpu", "discover", str(csv)]
        + ["--algorithm", "cdnots", "--ci-test", CI_NAME, "--max-lag", "1"],
    )
    assert result.exit_code == 0, result.output
    assert np.load(next(out.glob("*/estimated_graph.npy")))[0, 1, 1] == 1


# ── the algorithm ────────────────────────────────────────────────────────────
@pytest.mark.parametrize("ci_name", [None, CI_NAME])
def test_algorithm_registers_and_follows_cg_tig_convention(plugins, chain, ci_name):
    assert ALGO_NAME in list_algorithms()
    ci = None if ci_name is None else create_ci_test(ci_name, np.zeros((2, 2)))
    res = run_algorithm(ALGO_NAME, df=chain, ci_test=ci, max_lag=2)
    assert isinstance(res, CausalResult)
    assert res.cg_tig.shape == (3, 3, 3)
    assert res.var_names == ["X0", "X1", "X2"]
    assert res.cg_tig[0, 1, 1] == 1 and res.cg_tig[1, 2, 1] == 1  # [cause, effect]
    assert res.cg_tig[1, 0, 1] == 0 and res.cg_tig[2, 1, 1] == 0
    assert not res.cg_tig[:, :, 0].any()


@pytest.fixture
def installed_plugin(plugins, reloaded_cli, tmp_path):
    """A real temporary distribution advertising ``past-ci`` as an entry point.

    Depends on ``reloaded_cli`` so that it is torn down first: the dist-info
    must be off ``sys.path`` before the CLI is reloaded, or the reload would
    scan it again and keep ``past-ci`` among the ``--algorithm`` choices.
    """
    dist = tmp_path / "past_ci_plugin-0.1.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: past-ci-plugin\nVersion: 0.1\n"
    )
    (dist / "entry_points.txt").write_text(
        f"[causalts.algorithms]\n{ALGO_NAME} = my_algorithm:run_past_ci\n"
    )
    with pytest.MonkeyPatch.context() as mp:
        mp.syspath_prepend(str(tmp_path))
        # A fresh process: nothing imported or registered yet.
        _forget_plugins()
        mp.setattr(algorithms, "_entry_points_loaded", False)
        algorithms._ENTRY_POINT_REGISTRY.clear()
        yield
    algorithms._ENTRY_POINT_REGISTRY.clear()


def test_entry_point_reaches_registry(installed_plugin, chain):
    assert ALGO_NAME in list_algorithms()
    assert "my_algorithm" not in sys.modules  # listing does not import it
    res = run_algorithm(ALGO_NAME, df=chain, ci_test=None, max_lag=1)
    assert res.cg_tig[0, 1, 1] == 1


def test_entry_point_reaches_cli(installed_plugin, reloaded_cli, chain, tmp_path):
    csv = tmp_path / "d.csv"
    chain.to_csv(csv, index=False)
    result = CliRunner().invoke(
        reloaded_cli(),
        ["-o", str(tmp_path / "o"), "-q", "-d", "cpu", "discover", str(csv)]
        + ["--algorithm", ALGO_NAME, "--max-lag", "1", "--json"],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output[result.output.index("{") :])
    edge = {"source": "X0", "target": "X1", "lag": 1, "pvalue": None, "mark": "-->"}
    assert edge in payload["edges"]


# ── the benchmark ────────────────────────────────────────────────────────────
@pytest.mark.slow
def test_benchmark_runs_all_default_methods(plugins):
    """The command the page publishes: every entry of METHODS, unpatched."""
    bench = importlib.import_module("benchmark")
    results = bench.run(["ex2"], [0], 150)
    assert set(results["method"]) == {"lagged-corr baseline"} | {
        m[0] for m in bench.METHODS
    }
    assert results[["precision", "recall", "F1", "SHD"]].notna().all().all()


def test_benchmark_runs(plugins, monkeypatch, capsys):
    bench = importlib.import_module("benchmark")
    monkeypatch.setattr(
        bench, "METHODS", [m for m in bench.METHODS if m[1] == ALGO_NAME]
    )
    results = bench.main(["--datasets", "ex2", "--seeds", "0", "--T", "200"])
    assert set(results["method"]) == {
        "lagged-corr baseline",
        "past-ci + rank-parcorr",
        "past-ci + parcorr",
    }
    assert results[["precision", "recall", "F1", "SHD"]].notna().all().all()
    best = results.set_index("method")["F1"]
    assert best["past-ci + rank-parcorr"] > best["lagged-corr baseline"]
    assert "lagged-corr baseline" in capsys.readouterr().out


def test_benchmark_compares_at_one_alpha(plugins, monkeypatch):
    """Every method that takes an alpha runs at ALPHA, not its own default."""
    bench = importlib.import_module("benchmark")
    seen = {}

    def fake_discover_df(df, algorithm, ci_test, max_lag, **kwargs):
        seen[algorithm] = kwargs.get("alpha")
        d = df.shape[1]
        return CausalResultStub(np.zeros((d, d, max_lag + 1), dtype=np.int8))

    monkeypatch.setattr(bench, "discover_df", fake_discover_df)
    bench.run(["ex2"], [0], 100)
    assert seen["cdnots"] == seen["cedar"] == bench.ALPHA
    assert seen["lasso-var"] is None  # score-based: no alpha
    # past-ci is not given one (discover_df refuses it); its default matches.
    assert seen["past-ci"] is None
    assert (
        inspect.signature(plugins[1].run_past_ci).parameters["alpha"].default
        == bench.ALPHA
    )
    assert (
        inspect.signature(bench.lagged_correlation).parameters["alpha"].default
        == bench.ALPHA
    )


class CausalResultStub:
    def __init__(self, cg_tig):
        self.cg_tig = cg_tig


def test_benchmark_scores_a_dataset_with_a_c_node(plugins, monkeypatch):
    """ex1_nonstationary's truth has a C row and column the estimates lack."""
    bench = importlib.import_module("benchmark")
    monkeypatch.setattr(
        bench, "METHODS", [("past-ci + rank-parcorr", ALGO_NAME, CI_NAME, {})]
    )
    results = bench.run(["ex1_nonstationary"], [0], 200)
    assert len(results) == 2  # the baseline and past-ci
    assert results[["precision", "recall", "F1", "SHD"]].notna().all().all()


# ── the inline snippets of the page ──────────────────────────────────────────
PAGE = EXAMPLES.parents[1] / "docs" / "extending.md"


def _python_blocks():
    text = PAGE.read_text(encoding="utf-8")
    return re.findall(r"^```python\n(.*?)^```", text, flags=re.M | re.S)


def test_page_includes_the_tested_examples():
    text = PAGE.read_text(encoding="utf-8")
    for name in ("my_ci_test", "my_algorithm", "benchmark", "causal_ts_with_plugins"):
        assert f"```{{literalinclude}} ../examples/extending/{name}.py" in text


@pytest.mark.parametrize("index", range(len(_python_blocks())))
def test_page_python_blocks_run(index, monkeypatch):
    monkeypatch.chdir(EXAMPLES.parents[1])  # the page says: run from the repo root
    monkeypatch.setattr(sys, "path", list(sys.path))
    _forget_plugins()
    try:
        exec(compile(_python_blocks()[index], f"extending.md[{index}]", "exec"), {})
    finally:
        _forget_plugins()


def test_page_lists_the_provisional_helpers_the_example_uses():
    """The provisional-API note names every private CIT_Base member the
    example relies on, and each of them exists."""
    from causalts.ci_tests.cit_test import CIT_Base

    page = (EXAMPLES.parents[1] / "docs" / "extending.md").read_text(encoding="utf-8")
    note = page[page.index("```{note}") : page.index("```", page.index("{note}"))]
    listed = set(re.findall(r"`(_[a-z_]+)`", note))
    source = (EXAMPLES / "my_ci_test.py").read_text(encoding="utf-8")
    used = set(re.findall(r"self\.(_[a-z_]+)", source))
    own = {"_cache_param", "_compute"}  # the example's own methods
    assert used - own <= listed, used - own - listed
    probe = CIT_Base(np.zeros((40, 2)))
    for name in listed:
        assert hasattr(probe, name), name
