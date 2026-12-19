# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Former CI-test class names and module paths, and the removed classes.

The classes lost their ``GPU`` suffix (they run on the CPU too) and their
modules the ``_gpu`` one. The former names still work, with a
``FutureWarning``: they are the same class objects, and the former module
paths import as the current modules.
"""

import importlib.abc
import importlib.util
import sys
import warnings

from .._warnings import external_stacklevel

#: Former class name -> current class name.
OLD_CLASS_NAMES = {
    "ParCorrGPU": "ParCorr",
    "CMIknnGPU": "CMIknn",
    "CMIknnMixedGPU": "CMIknnMixed",
    "KCIGPU": "KCI",
    "SplitKCIGPU": "SplitKCI",
    "DFCITGPU": "DFCIT",
    "GCMIGPU": "GCMI",
    "RCOTGPU": "RCoT",
    "LinSigCIGPU": "LinSig",
}

#: Former module name -> current module name (both in causalts.ci_tests).
OLD_MODULES = {
    "parcorr_gpu": "parcorr",
    "cmiknn_gpu": "cmiknn",
    "cmiknn_mixed_gpu": "cmiknn_mixed",
    "kci_gpu": "kci",
    "splitkci_gpu": "splitkci",
    "dfcit_gpu": "dfcit",
    "gcmi_gpu": "gcmi",
    "pyRcot_gpu": "rcot",
    "linsig_gpu": "linsig",
}

_TIGRAMITE_PARCORR = (
    "use ci_test='tigramite:parcorr' or tigramite's own "
    "tigramite.independence_tests.parcorr.ParCorr for tigramite's test, or "
    "causalts.ci_tests.ParCorr (ci_test='parcorr') for causal-ts's"
)
_TIGRAMITE_CMIKNN = (
    "use ci_test='tigramite:cmiknn' or tigramite's own "
    "tigramite.independence_tests.cmiknn.CMIknn for tigramite's test, or "
    "causalts.ci_tests.CMIknn (ci_test='cmiknn') for causal-ts's"
)

#: Classes removed outright (copies of tigramite code) -> what to use instead.
REMOVED = {
    "PartialCorr": _TIGRAMITE_PARCORR,
    "CMIKNN": _TIGRAMITE_CMIKNN,
    "CondIndTest": (
        "subclass tigramite's "
        "tigramite.independence_tests.independence_tests_base.CondIndTest, "
        "or causalts.ci_tests.cit_test.CIT_Base for a causal-ts CI test"
    ),
}


#: Retired after their deprecation period -> what to use instead (class names,
#: then module names, then registry names).
_USE_LINSIG = "use causalts.ci_tests.LinSig (ci_test='linsig')"
RETIRED = {"SigKCIGPU": _USE_LINSIG}
RETIRED_MODULES = {"sigkci_gpu": _USE_LINSIG}
RETIRED_TESTS = {"sigkci": "linsig"}


def warn_former(old, new):
    """``FutureWarning`` for a former name ``old`` of ``new``, pointed at
    the caller outside causalts."""
    warnings.warn(
        f"{old} is a former name of {new} and will stop working in a future "
        f"release; use {new}.",
        FutureWarning,
        stacklevel=external_stacklevel(),
    )


class _FormerModules(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Makes ``causalts.ci_tests.<former module>`` import as the current module
    itself (no file), with the former class names added. Being the same module
    object, patches and assignments of its functions and constants through the
    old path reach the code that runs, and star-imports and pickles load. A
    former class name is only an alias: patching it changes nothing, because
    the library looks up the current names."""

    _package = __name__.rpartition(".")[0]

    def find_spec(self, fullname, path=None, target=None):
        package, _, leaf = fullname.rpartition(".")
        if package == self._package and leaf == "independence_tests_base":
            raise ModuleNotFoundError(
                f"{fullname} was removed (CondIndTest was a copy of tigramite "
                f"code); {REMOVED['CondIndTest']}.",
                name=fullname,
            )
        if package == self._package and leaf in RETIRED_MODULES:
            raise ModuleNotFoundError(
                f"{fullname} was removed; {RETIRED_MODULES[leaf]}.", name=fullname
            )
        if package == self._package and leaf in OLD_MODULES:
            return importlib.util.spec_from_loader(fullname, self)
        return None

    def create_module(self, spec):
        leaf = spec.name.rpartition(".")[2]
        new = importlib.import_module(f"{self._package}.{OLD_MODULES[leaf]}")
        # The import system sets __spec__ on the module it gets back; keep the
        # current module's own so reload() and the like still see its real name.
        spec.loader_state = new.__spec__
        return new

    def exec_module(self, module):
        old_path = module.__spec__.name
        module.__spec__ = module.__spec__.loader_state
        warn_former(old_path, module.__name__)
        # Former class names of every class the module holds, its own and
        # re-imported ones (cmiknn_mixed_gpu gave CMIknnGPU too).
        old_names = {
            old: vars(module)[cur]
            for old, cur in OLD_CLASS_NAMES.items()
            if cur in vars(module)
        }
        for old, cls in old_names.items():
            setattr(module, old, cls)
        if hasattr(module, "__all__"):
            module.__all__ = sorted(set(module.__all__) | set(old_names))


def install_former_modules():
    """Let the former module paths import (once per interpreter)."""
    if not any(isinstance(f, _FormerModules) for f in sys.meta_path):
        sys.meta_path.append(_FormerModules())


def missing(module, name, removed=()):
    """The error for ``module.name`` not found: an ``ImportError`` naming the
    replacement for a removed class in ``removed``, else ``AttributeError``."""
    if name in removed:
        return ImportError(
            f"{name} was removed from {module} (it was a copy of tigramite "
            f"code); {REMOVED[name]}.",
            name=module,
        )
    if name in RETIRED:
        return ImportError(f"{name} was removed from {module}; {RETIRED[name]}.")
    return AttributeError(f"module {module!r} has no attribute {name!r}")
