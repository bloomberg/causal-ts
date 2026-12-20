# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""``require_torch`` / ``require_lightning`` messages for missing or broken installs."""

import os
import subprocess
import sys
import tempfile
import textwrap

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# An empty working directory for `python -c` subprocesses: `-c` puts the cwd
# on sys.path, and `-P` (which drops it) needs Python 3.11.
_EMPTY_CWD = tempfile.mkdtemp(prefix="causalts-test-")

# A meta-path finder per package: "missing" raises ModuleNotFoundError; "broken"
# fails like a torch with a missing shared library (OSError), then differently
# on a retry (RuntimeError), as real torch does.
_FINDER = """
import importlib.abc, importlib.machinery, sys
MODE = {mode!r}
attempts = []
class Broken(importlib.abc.Loader):
    def create_module(self, spec):
        return None
    def exec_module(self, module):
        attempts.append(module.__name__)
        if MODE == "submodule":  # installed, but a compiled part is missing
            sub = {package!r} + "._C"
            raise ModuleNotFoundError(f"No module named {{sub!r}}", name=sub)
        if len(attempts) == 1:
            raise OSError("libtorch_cpu.so: cannot open shared object file")
        raise RuntimeError("function '_has_torch_function' already has a docstring")
class Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] != {package!r}:
            return None
        if MODE == "missing":
            raise ModuleNotFoundError(f"No module named {{name!r}}", name=name)
        return importlib.machinery.ModuleSpec(name, Broken())
sys.meta_path.insert(0, Finder())
"""


def _run(package, mode, code):
    env = dict(os.environ)
    env["PYTHONPATH"] = ROOT + os.pathsep + env.get("PYTHONPATH", "")
    src = _FINDER.format(mode=mode, package=package) + textwrap.dedent(code)
    out = subprocess.run(
        [sys.executable, "-c", src],
        env=env,
        capture_output=True,
        text=True,
        cwd=_EMPTY_CWD,
    )
    assert out.returncode == 0 and "ok" in out.stdout, out.stderr[-2000:]


_CHECK = """
from causalts.utils._optional import {fn}

for attempt in range(2):  # the same answer again, no retry of a broken import
    try:
        {fn}("Feature")
    except ImportError as err:
        msg = str(err)
        assert {want!r} in msg, msg
        {extra}
    else:
        raise AssertionError("no ImportError")
print("ok")
"""


def test_require_torch_when_torch_is_missing():
    _run(
        "torch",
        "missing",
        _CHECK.format(
            fn="require_torch",
            want='Feature needs PyTorch: pip install "causalts[torch]"',
            extra="",
        ),
    )


def test_require_torch_when_torch_is_broken():
    _run(
        "torch",
        "broken",
        _CHECK.format(
            fn="require_torch",
            want="installed but failed to import (OSError: libtorch_cpu",
            extra="assert isinstance(err.__cause__, OSError); assert len(attempts) == 1",
        ),
    )


def test_require_torch_when_a_torch_submodule_is_missing():
    """``No module named 'torch._C'`` from an installed torch (a partial wheel or
    a source checkout) is a broken install, not a missing one."""
    _run(
        "torch",
        "submodule",
        _CHECK.format(
            fn="require_torch",
            want="installed but failed to import (ModuleNotFoundError: No module "
            "named 'torch._C'",
            extra="assert 'pip install' not in msg",
        ),
    )


def test_require_lightning_when_lightning_is_missing():
    _run(
        "pytorch_lightning",
        "missing",
        _CHECK.format(
            fn="require_lightning",
            want='Feature needs PyTorch Lightning: pip install "causalts[grace]"',
            extra="",
        ),
    )


def test_require_lightning_when_its_import_raises_an_oserror():
    _run(
        "pytorch_lightning",
        "broken",
        _CHECK.format(
            fn="require_lightning",
            want="PyTorch Lightning, which is installed but failed to import",
            extra="assert isinstance(err.__cause__, (OSError, RuntimeError))",
        ),
    )


def test_require_torch_names_the_extra_it_is_given():
    """GRACE asks for the ``grace`` extra (torch and Lightning), not ``torch``."""
    _run(
        "torch",
        "missing",
        _CHECK.replace('{fn}("Feature")', '{fn}("Feature", extra="grace")').format(
            fn="require_torch",
            want='Feature needs PyTorch: pip install "causalts[grace]"',
            extra="",
        ),
    )
