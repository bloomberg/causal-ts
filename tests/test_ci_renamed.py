# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Former CI-test class names and module paths keep working; the removed
tigramite copies fail with an error that names the replacement."""

import importlib
import pickle
import sys
import warnings

import numpy as np
import pytest

import causalts.ci_tests as ci_tests
from causalts.ci_tests._renamed import OLD_CLASS_NAMES, OLD_MODULES

#: Former module -> (current class name, former class name) it exports.
_MODULE_CLASSES = {
    "parcorr_gpu": ("ParCorr", "ParCorrGPU"),
    "cmiknn_gpu": ("CMIknn", "CMIknnGPU"),
    "cmiknn_mixed_gpu": ("CMIknnMixed", "CMIknnMixedGPU"),
    "kci_gpu": ("KCI", "KCIGPU"),
    "splitkci_gpu": ("SplitKCI", "SplitKCIGPU"),
    "dfcit_gpu": ("DFCIT", "DFCITGPU"),
    "gcmi_gpu": ("GCMI", "GCMIGPU"),
    "pyRcot_gpu": ("RCoT", "RCOTGPU"),
    "linsig_gpu": ("LinSig", "LinSigCIGPU"),
}


def test_the_tables_agree():
    assert set(_MODULE_CLASSES) == set(OLD_MODULES)
    assert {old: new for new, old in _MODULE_CLASSES.values()} == OLD_CLASS_NAMES


@pytest.mark.parametrize("old, new", sorted(OLD_CLASS_NAMES.items()))
def test_former_class_name_is_the_same_class(old, new):
    cls = getattr(ci_tests, new)
    assert getattr(ci_tests, old) is cls
    assert cls.__name__ == new
    exec(f"from causalts.ci_tests import {old} as got", ns := {})
    assert ns["got"] is cls


@pytest.mark.parametrize("old, new", sorted(OLD_CLASS_NAMES.items()))
def test_former_class_name_warns_at_the_caller(old, new):
    match = rf"ci_tests\.{old} is a former name of causalts\.ci_tests\.{new}\b"
    for _ in range(2):  # not cached: every use warns
        with pytest.warns(FutureWarning, match=match) as rec:
            getattr(ci_tests, old)
        assert {r.filename for r in rec} == {__file__}


def test_from_import_of_a_former_class_name_warns_once():
    with pytest.warns(FutureWarning, match="ParCorrGPU is a former name") as rec:
        from causalts.ci_tests import ParCorrGPU  # noqa: F401
    assert [r.filename for r in rec] == [__file__]


@pytest.mark.parametrize("old_mod", sorted(OLD_MODULES))
def test_former_module_path_warns_at_the_import(old_mod, monkeypatch):
    old = f"causalts.ci_tests.{old_mod}"
    new = f"causalts.ci_tests.{OLD_MODULES[old_mod]}"
    monkeypatch.delitem(sys.modules, old, raising=False)
    match = rf"{old} is a former name of {new}\b"
    with pytest.warns(FutureWarning, match=match) as rec:
        importlib.import_module(old)
    assert [r.filename for r in rec] == [__file__]


def test_former_module_import_statement_warns_at_that_line(monkeypatch):
    monkeypatch.delitem(sys.modules, "causalts.ci_tests.kci_gpu", raising=False)
    with pytest.warns(FutureWarning, match="kci_gpu is a former name") as rec:
        import causalts.ci_tests.kci_gpu  # noqa: F401
    assert [r.filename for r in rec] == [__file__]


def test_current_names_do_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ci_tests.KCI
        from causalts.ci_tests import ParCorr  # noqa: F401

        importlib.import_module("causalts.ci_tests.kci")
        ci_tests.resolve_ci_test("parcorr")


@pytest.mark.parametrize("old_mod", sorted(OLD_MODULES))
def test_former_module_reexports_the_current_one(old_mod):
    new_mod = OLD_MODULES[old_mod]
    old = importlib.import_module(f"causalts.ci_tests.{old_mod}")
    new = importlib.import_module(f"causalts.ci_tests.{new_mod}")
    cls_name, old_name = _MODULE_CLASSES[old_mod]
    cls = getattr(new, cls_name)
    assert cls.__module__ == new.__name__
    assert getattr(old, cls_name) is cls
    assert getattr(old, old_name) is cls
    # every other name of the new module, private helpers included
    for name in vars(new):
        if not name.startswith("__"):
            assert getattr(old, name) is getattr(new, name), name
    with pytest.raises(AttributeError):
        old.no_such_name


def test_private_helpers_import_from_former_paths():
    from causalts.ci_tests.cmiknn import _fused_counts
    from causalts.ci_tests.cmiknn_gpu import _fused_counts as old_fused
    from causalts.ci_tests.kci import _eigh_above
    from causalts.ci_tests.kci_gpu import _eigh_above as old_eigh

    assert old_fused is _fused_counts and old_eigh is _eigh_above


@pytest.mark.parametrize(
    "module, name, hint",
    [
        ("causalts.ci_tests.parcorr", "PartialCorr", "tigramite:parcorr"),
        ("causalts.ci_tests.parcorr", "CondIndTest", "CIT_Base"),
        ("causalts.ci_tests.cmiknn", "CMIKNN", "tigramite:cmiknn"),
        ("causalts.ci_tests.cmiknn", "CondIndTest", "CIT_Base"),
        ("causalts.ci_tests", "PartialCorr", "ci_test='parcorr'"),
        ("causalts.ci_tests", "CMIKNN", "ci_test='cmiknn'"),
        ("causalts.ci_tests", "CondIndTest", "tigramite"),
    ],
)
def test_removed_classes_raise_a_helpful_import_error(module, name, hint):
    with pytest.raises(ImportError, match="removed") as err:
        exec(f"from {module} import {name}", {})
    assert hint in str(err.value)


def test_removed_base_module_is_gone():
    with pytest.raises(ModuleNotFoundError, match="removed") as err:
        importlib.import_module("causalts.ci_tests.independence_tests_base")
    assert "CIT_Base" in str(err.value)
    with pytest.raises(ModuleNotFoundError, match="tigramite"):
        exec("from causalts.ci_tests.independence_tests_base import CondIndTest", {})
    with pytest.raises(ImportError, match="removed") as err:
        exec("from causalts.ci_tests import independence_tests_base", {})
    assert "CIT_Base" in str(err.value)


def test_retired_sigkci_names_point_to_linsig():
    with pytest.raises(ImportError, match="SigKCIGPU was removed.*LinSig"):
        exec("from causalts.ci_tests import SigKCIGPU", {})
    with pytest.raises(ModuleNotFoundError, match="sigkci_gpu was removed.*LinSig"):
        importlib.import_module("causalts.ci_tests.sigkci_gpu")
    with pytest.raises(ValueError, match="'sigkci' was removed; use 'linsig'"):
        ci_tests.create_ci_test("sigkci", np.zeros((10, 3)))


def test_unknown_names_still_raise_attribute_error():
    import causalts.ci_tests.parcorr as parcorr

    with pytest.raises(AttributeError):
        ci_tests.NoSuchTest
    assert not hasattr(parcorr, "no_such_name")


def _data():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((80, 3))
    x[:, 1] += 0.5 * x[:, 0]
    return x


def test_pickle_built_from_the_former_path_loads():
    from causalts.ci_tests.parcorr_gpu import ParCorrGPU

    ci = ParCorrGPU(_data(), device="cpu")
    blob = pickle.dumps(ci)
    back = pickle.loads(blob)
    assert type(back) is ci_tests.ParCorr
    assert back(0, 1, [2]) == ci(0, 1, [2])


def test_pickle_naming_the_former_class_path_loads():
    """A pickle written before the rename names
    ``causalts.ci_tests.parcorr_gpu.ParCorrGPU``; it must still load."""
    ci = ci_tests.ParCorr(_data(), device="cpu")
    blob = pickle.dumps(ci, protocol=2)
    new_ref = b"causalts.ci_tests.parcorr\nParCorr\n"
    old_ref = b"causalts.ci_tests.parcorr_gpu\nParCorrGPU\n"
    assert new_ref in blob
    back = pickle.loads(blob.replace(new_ref, old_ref))
    assert type(back) is ci_tests.ParCorr
    assert back(0, 1, [2]) == ci(0, 1, [2])


@pytest.mark.parametrize("old, new", sorted(OLD_CLASS_NAMES.items()))
def test_pickle_of_pre_backend_state_runs_on_torch(old, new):
    """A test pickled by 0.28 or earlier holds no backend (they all ran on
    torch); it must load on torch and answer as a torch instance does."""
    pytest.importorskip("torch")
    cls = getattr(ci_tests, new)
    kw = {"discrete_cols": []} if new == "CMIknnMixed" else {}
    ci = cls(_data(), device="cpu", backend="torch", **kw)
    expected = ci(0, 1, [2])
    state = dict(vars(ci))
    for key in ("_be", "backend_name", "_backend_auto"):
        del state[key]
    state["pvalue_cache"] = {}
    legacy = cls.__new__(cls)
    legacy.__setstate__(state)
    assert legacy.backend_name == "torch" and not legacy._backend_auto
    back = pickle.loads(pickle.dumps(legacy))
    assert back(0, 1, [2])[0] == pytest.approx(expected[0], abs=1e-6)
    back.data = _data()[:60]
    back(0, 1, [])


def test_pickle_of_a_backend_less_test_gets_no_backend():
    from causalts.ci_tests.parcorr_hac import ParCorrHAC

    back = pickle.loads(pickle.dumps(ParCorrHAC(_data())))
    assert "_be" not in vars(back)


def test_tigramite_cmiknn_is_not_pooled_as_the_causal_ts_one():
    """P_POOLED_TESTS names classes; tigramite's CMIknn shares the new name."""
    tg = pytest.importorskip("tigramite.independence_tests.cmiknn")
    from causalts.ci_tests.mi_pooled import resolve_mi_pool

    assert resolve_mi_pool(ci_tests.CMIknn(_data(), device="cpu")) == "d2"
    with pytest.raises(NotImplementedError):
        resolve_mi_pool(tg.CMIknn())


@pytest.mark.parametrize("old_mod", sorted(OLD_MODULES))
def test_star_import_from_a_former_path_keeps_its_names(old_mod):
    ns = {}
    exec(f"from causalts.ci_tests.{old_mod} import *", ns)
    new_name, old_name = _MODULE_CLASSES[old_mod]
    assert ns[old_name] is ns[new_name]
    if old_mod == "kci_gpu":
        assert "rbf_kernel_gpu" in ns and "apply_H" in ns


@pytest.mark.parametrize("old_mod", sorted(OLD_MODULES))
def test_former_path_is_the_current_module(old_mod):
    old = importlib.import_module(f"causalts.ci_tests.{old_mod}")
    new = importlib.import_module(f"causalts.ci_tests.{OLD_MODULES[old_mod]}")
    assert old is new
    assert new.__spec__.name == new.__name__


def test_patches_through_a_former_path_reach_the_code_that_runs(monkeypatch):
    from unittest import mock

    import causalts.ci_tests.kci as kci
    import causalts.ci_tests.kci_gpu as kci_gpu

    real = kci._eigh_above
    with mock.patch("causalts.ci_tests.kci_gpu._eigh_above") as fake:
        assert kci._eigh_above is fake
    assert kci._eigh_above is real

    sentinel = object()
    monkeypatch.setattr(kci_gpu, "_eigh_above", sentinel)
    assert kci._eigh_above is sentinel
    monkeypatch.undo()
    assert kci._eigh_above is real


def test_former_module_keeps_reimported_former_class_names():
    # cmiknn_mixed_gpu imported CMIknnGPU, so importing it from there worked.
    from causalts.ci_tests.cmiknn_mixed_gpu import CMIknnGPU, CMIknnMixedGPU

    assert CMIknnGPU is ci_tests.CMIknn
    assert CMIknnMixedGPU is ci_tests.CMIknnMixed
    ns = {}
    exec("from causalts.ci_tests.cmiknn_mixed_gpu import *", ns)
    assert ns["CMIknnGPU"] is ci_tests.CMIknn
