# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""One registry name per CI test: canonical names, former names, imports."""

import subprocess
import sys
import textwrap
import warnings

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from causalts import ci_tests
from causalts.ci_tests import (
    create_ci_test,
    device_record,
    list_ci_tests,
    register_ci_test,
    resolve_ci_test,
)

ALIASES = {
    "parcorr-gpu": "parcorr",
    "cmiknn-gpu": "cmiknn",
    "cmiknn-mixed-gpu": "cmiknn-mixed",
}


@pytest.fixture
def fresh_alias_warnings(monkeypatch):
    """Former names warn once per process; start from none warned."""
    monkeypatch.setattr(ci_tests, "_WARNED_ALIASES", set())


def _data(T=120, d=3, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((T, d))
    x[:, 1] += 0.5 * x[:, 0]
    return x


@pytest.mark.parametrize(
    "name, cls",
    [
        ("parcorr", "ParCorr"),
        ("cmiknn", "CMIknn"),
        ("cmiknn-mixed", "CMIknnMixed"),
    ],
)
def test_canonical_names_build_the_unified_classes(name, cls):
    assert type(create_ci_test(name, _data(), device="cpu")).__name__ == cls
    assert ci_tests.ci_test_class(name).__name__ == cls


@pytest.mark.parametrize("alias, canonical", sorted(ALIASES.items()))
def test_aliases_resolve_to_the_canonical_test(
    alias, canonical, recwarn, fresh_alias_warnings
):
    spec = resolve_ci_test(alias)
    assert spec.name == canonical and spec.requested == alias and spec.is_alias
    assert spec._replace(requested=canonical) == resolve_ci_test(canonical)
    assert ci_tests.ci_test_class(alias) is ci_tests.ci_test_class(canonical)
    ci = create_ci_test(alias, _data(), device="cpu")
    assert type(ci) is ci_tests.ci_test_class(canonical)
    former = [w for w in recwarn if issubclass(w.category, FutureWarning)]
    assert len(former) == 1 and "is a former name of" in str(former[0].message)
    rec = device_record(ci)
    assert rec["ci_test"] == canonical and rec["ci_test_requested"] == alias


def test_device_record_names_backend_and_omits_an_unchanged_name():
    ci = create_ci_test("parcorr", _data(), device="cpu", backend="numpy")
    rec = device_record(ci)
    assert rec["ci_test"] == "parcorr" and "ci_test_requested" not in rec
    assert rec["backend"] == "numpy" and rec["device"] == "cpu"


def test_list_ci_tests_is_canonical_unless_aliases_asked():
    names = list_ci_tests()
    assert {"parcorr", "cmiknn", "cmiknn-mixed"} <= set(names)
    assert not set(ALIASES) & set(names)
    assert set(list_ci_tests(aliases=True)) == set(names) | set(ALIASES)


def test_unknown_name_raises_value_error():
    with pytest.raises(ValueError, match="Unknown CI test"):
        resolve_ci_test("no-such-test")
    with pytest.raises(ValueError, match="Unknown CI test"):
        create_ci_test("no-such-test", _data())


@pytest.mark.parametrize("alias, canonical", sorted(ALIASES.items()))
def test_former_name_warns_at_the_caller(alias, canonical, fresh_alias_warnings):
    match = f"CI-test name '{alias}' is a former name of '{canonical}'"
    with pytest.warns(FutureWarning, match=match) as rec:
        assert resolve_ci_test(alias).name == canonical
    assert [r.filename for r in rec] == [__file__]
    with warnings.catch_warnings(record=True) as again:
        warnings.simplefilter("always")
        resolve_ci_test(alias)
    assert not again  # once per name and process


def test_former_name_under_an_error_filter_keeps_raising(fresh_alias_warnings):
    for _ in range(2):
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            with pytest.raises(FutureWarning, match="'parcorr-gpu' is a former"):
                resolve_ci_test("parcorr-gpu")


def test_former_name_warns_through_create_ci_test_and_register(
    fresh_alias_warnings,
):
    with pytest.warns(FutureWarning, match="'parcorr-gpu' is a former name") as rec:
        create_ci_test("parcorr-gpu", _data(), device="cpu")
    assert [r.filename for r in rec] == [__file__]  # one warning per call

    class Custom:
        def __init__(self, data, **kwargs):
            self.data = data

    try:
        with pytest.warns(FutureWarning, match="'cmiknn-gpu' is a former name"):
            register_ci_test("cmiknn-gpu", override=True)(Custom)
    finally:
        ci_tests._REGISTRY.pop("cmiknn", None)
        ci_tests._REGISTRY_FLAGS.pop("cmiknn", None)


def test_spec_properties():
    assert resolve_ci_test("parcorr-gpu").linear
    assert resolve_ci_test("fisherz").linear and resolve_ci_test("parcorr-hac").linear
    assert not resolve_ci_test("cmiknn").linear
    assert resolve_ci_test("cmiknn-mixed-gpu").auto_discrete_cols
    assert not resolve_ci_test("cmiknn").auto_discrete_cols
    assert resolve_ci_test("cmiknn-gpu").expensive and resolve_ci_test("kci").expensive
    # Measured at T=2000: dfcit and linsig cost as much per call as kci.
    assert resolve_ci_test("dfcit").expensive and resolve_ci_test("linsig").expensive
    assert not resolve_ci_test("rcot").expensive
    assert not resolve_ci_test("raft").expensive


@pytest.mark.parametrize("name", ["parcorr", "parcorr-gpu", "kci", "cmiknn-gpu"])
def test_register_refuses_builtin_names_and_aliases(name):
    with pytest.raises(ValueError, match="built-in"):
        register_ci_test(name)


def test_register_override_replaces_an_alias_only():
    class Custom:
        def __init__(self, data, **kwargs):
            self.data = data

    try:
        register_ci_test("parcorr-gpu", override=True)(Custom)
        # an alias override replaces the registry name too: both spellings
        # build the same class, and the alias stays out of the listing
        for name in ("parcorr-gpu", "parcorr"):
            assert type(create_ci_test(name, _data())) is Custom
            assert not resolve_ci_test(name).builtin
        assert resolve_ci_test("parcorr-gpu").name == "parcorr"
        assert "parcorr-gpu" not in ci_tests.list_ci_tests()
        assert resolve_ci_test("parcorr").linear  # flags kept from the built-in
    finally:
        ci_tests._REGISTRY.pop("parcorr", None)
        ci_tests._REGISTRY_FLAGS.pop("parcorr", None)
    assert type(create_ci_test("parcorr", _data())).__name__ == "ParCorr"
    assert resolve_ci_test("parcorr-gpu").name == "parcorr"


def test_mixed_discrete_cols_default_through_both_names():
    rng = np.random.default_rng(0)
    data = np.c_[rng.normal(size=(400, 2)), rng.integers(0, 3, 400)]
    for name in ("cmiknn-mixed", "cmiknn-mixed-gpu"):
        assert create_ci_test(name, data, device="cpu").discrete_cols == [2]


def test_probe_device_uses_the_same_resolver():
    from causalts.ci_tests import probe_device

    rng = np.random.default_rng(0)
    data = np.c_[rng.normal(size=(300, 2)), rng.integers(0, 3, 300)]
    for name in ("cmiknn-mixed", "cmiknn-mixed-gpu", "parcorr-gpu"):
        dev, rec = probe_device(name, data, return_record=True)
        assert dev == "cpu"


@pytest.mark.parametrize(
    "alias, canonical, kw",
    [("parcorr-gpu", "parcorr", {}), ("cmiknn-gpu", "cmiknn", {"sig_samples": 30})],
)
def test_canonical_and_alias_share_a_cache_key(tmp_path, alias, canonical, kw):
    data = _data()
    kw = {**kw, "device": "cpu", "backend": "numpy", "cache_dir": str(tmp_path)}
    a = create_ci_test(alias, data, **kw)
    p_a = a(0, 1, [2])[0]
    a.flush_cache()
    # a fresh instance under the canonical name reads the alias's disk entry
    b = create_ci_test(canonical, data, **kw)
    assert b(0, 1, [2])[0] == p_a
    assert b.n_actual_tests == 0
    assert set(b.pvalue_cache) >= set(a.pvalue_cache)


@pytest.mark.parametrize("name", ["parcorr", "cmiknn", "cmiknn-mixed"])
def test_numpy_construction_does_not_import_torch(name):
    code = textwrap.dedent(
        f"""
        import sys
        import numpy as np
        from causalts.ci_tests import create_ci_test
        x = np.random.default_rng(0).standard_normal((80, 3))
        ci = create_ci_test({name!r}, x, backend="numpy", sig_samples=20)
        ci(0, 1, [2])
        ci = create_ci_test({name!r}, x, backend="numpy", device=None)
        ci(0, 1, [])
        assert "torch" not in sys.modules, "torch imported"
        """
    )
    if name == "parcorr":
        code = code.replace(", sig_samples=20", "")
    res = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=300
    )
    assert res.returncode == 0, res.stderr[-2000:]


def test_grace_default_test_comes_from_the_registry():
    from causalts.grace.gated_discovery import _get_parcorr_class

    assert _get_parcorr_class() is ci_tests.ci_test_class("parcorr")


def _write_csv(tmp_path, n=150, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 3))
    x[1:, 1] += 0.8 * x[:-1, 0]
    pd.DataFrame(x, columns=list("abc")).to_csv(tmp_path / "data.csv", index=False)


def test_cli_default_is_parcorr_and_help_hides_aliases():
    from causalts.cli import main

    res = CliRunner().invoke(main, ["discover", "--help"])
    assert res.exit_code == 0
    assert "parcorr-gpu" not in res.output and "cmiknn-gpu" not in res.output
    assert "--ci-backend" in res.output


@pytest.mark.parametrize("ci_test", ["parcorr", "parcorr-gpu"])
def test_cli_records_canonical_and_requested_names(tmp_path, monkeypatch, ci_test):
    import json

    from causalts.cli import main

    monkeypatch.chdir(tmp_path)
    _write_csv(tmp_path)
    res = CliRunner().invoke(
        main,
        [
            "-o",
            "out",
            "discover",
            "data.csv",
            "--ci-test",
            ci_test,
            "--ci-backend",
            "numpy",
            "--max-lag",
            "1",
        ],
    )
    assert res.exit_code == 0, res.output
    (summary,) = list((tmp_path / "out").rglob("summary.json"))
    s = json.loads(summary.read_text())
    assert s["ci_test"] == "parcorr"
    assert s["ci_backend"] == "numpy"
    assert s["ci_execution"]["backend"] == "numpy"
    if ci_test == "parcorr":
        assert "ci_test_requested" not in s
    else:
        assert s["ci_test_requested"] == "parcorr-gpu"


def test_cli_reap_forwards_ci_backend_and_records_the_test_it_ran(
    tmp_path, monkeypatch
):
    """REAP/GRACE build their own candidate-graph test: an explicit
    --ci-backend must reach it, and the summary describes that test."""
    import json

    import causalts.ci_tests as cit
    from causalts.cli import main

    monkeypatch.chdir(tmp_path)
    _write_csv(tmp_path)
    seen = []
    record = cit.device_record
    monkeypatch.setattr(cit, "device_record", lambda ci: seen.append(ci) or record(ci))
    res = CliRunner().invoke(
        main,
        [
            "-o",
            "out",
            "discover",
            "data.csv",
            "--algorithm",
            "reap",
            "--ci-backend",
            "numpy",
            "--max-lag",
            "1",
        ],
    )
    assert res.exit_code == 0, res.output
    (summary,) = list((tmp_path / "out").rglob("summary.json"))
    s = json.loads(summary.read_text())
    assert s["ci_execution"]["backend"] == "numpy"
    assert seen and getattr(seen[-1], "pvalue_cache", None)  # it ran queries


def _discover(tmp_path, *args):
    import json

    from causalts.cli import main

    res = CliRunner().invoke(main, ["-o", "out", "discover", "data.csv", *args])
    assert res.exit_code == 0, res.output
    (summary,) = list((tmp_path / "out").rglob("summary.json"))
    return json.loads(summary.read_text())


def test_cli_default_reap_records_the_test_it_built(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _write_csv(tmp_path)
    s = _discover(tmp_path, "--algorithm", "reap", "--max-lag", "1")
    assert s["ci_test"] == "parcorr"
    assert s["ci_execution"]["device"] == "cpu"
    assert s["ci_execution"]["backend"] in ("numpy", "torch")


def test_default_reap_factory_matches_reap_default():
    """The CLI's recording factory builds what REAP builds by default."""
    from causalts.grace.runners import run_reap

    rng = np.random.default_rng(3)
    x = rng.normal(size=(200, 3))
    x[1:, 1] += 0.7 * x[:-1, 0]
    x[1:, 2] += 0.5 * x[:-1, 1]
    df = pd.DataFrame(x, columns=list("abc"))
    a = run_reap(df, max_lag=2)
    b = run_reap(
        df,
        max_lag=2,
        ci_test_class=lambda data, **kw: create_ci_test("parcorr", data, **kw),
    )
    np.testing.assert_array_equal(np.asarray(a.cg_tig), np.asarray(b.cg_tig))
    np.testing.assert_array_equal(a.candidate_graph, b.candidate_graph)


def test_cli_mi_pooled_run_does_not_report_the_template_device(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(0)
    x = rng.normal(size=(150, 3))
    x[1:, 1] += 0.8 * x[:-1, 0]
    x[[10, 40, 90], 2] = np.nan
    pd.DataFrame(x, columns=list("abc")).to_csv(tmp_path / "data.csv", index=False)
    s = _discover(
        tmp_path,
        "--max-lag",
        "1",
        "--impute",
        "mi",
        "--impute-kwargs",
        '{"m": 2}',
    )
    rec = s["ci_execution"]
    assert rec["device"] is None and "per-imputation copies" in rec["note"]
    assert s["ci_test"] == "parcorr"


def test_cli_ci_test_info_accepts_an_alias():
    from causalts.cli import main

    res = CliRunner().invoke(main, ["ci-test-info", "--test", "cmiknn-gpu"])
    assert res.exit_code == 0
    assert "former name of 'cmiknn'" in res.output
    assert "k-NN conditional mutual information" in res.output


def test_cli_ci_backend_warns_for_tests_without_one(tmp_path, monkeypatch):
    from causalts.cli import _make_ci_test

    with pytest.warns(UserWarning, match="no backend choice"):
        _make_ci_test("gcm", _data(), None, backend="numpy")
    ci = _make_ci_test("kci", _data(), None, backend="numpy")
    assert ci.backend_name == "numpy"


def test_recommend_config_uses_canonical_names():
    from causalts.inspection import recommend_config

    data = {
        "n_vars": 3,
        "n_rows": 300,
        "var_names": ["a", "b", "c"],
        "missing_by_col": {},
        "constant_cols": [],
        "discrete_cols": [],
    }
    facts = {
        "linearity": {"is_nonlinear": False, "n_tested": 3},
        "stationarity": {"nonstationary_cols": [], "form": None},
        "suggested_max_lag": 2,
        "variance_dependence": {"detected": False},
    }
    rec = recommend_config(facts, data)
    assert rec["ci_test"] == "parcorr"
    assert "gpu" not in rec["rationale"]
    rec = recommend_config(facts, {**data, "discrete_cols": ["c"]})
    assert rec["ci_test"] == "cmiknn-mixed"


def test_no_internal_code_branches_on_a_former_name():
    import pathlib

    root = pathlib.Path(ci_tests.__file__).resolve().parents[2]
    hits = []
    for path in (root / "causalts").rglob("*.py"):
        if path.name == "__init__.py" and path.parent.name == "ci_tests":
            continue  # the alias table itself
        text = path.read_text(encoding="utf-8")
        for alias in ALIASES:
            for quote in ('"', "'"):
                if f"{quote}{alias}{quote}" in text:
                    hits.append((str(path.relative_to(root)), alias))
    # The CLI's PCMCI note names the former name on purpose (separate namespace).
    assert set(hits) <= {("causalts/cli.py", "parcorr-gpu")}, hits
