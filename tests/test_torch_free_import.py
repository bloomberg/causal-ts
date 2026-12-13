# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""``import causalts`` and CDNOTS / CDNOTS+ / Cedar / REAP run without PyTorch."""

import os
import subprocess
import sys
import tempfile
import textwrap

import pytest

# An empty working directory for `python -c` subprocesses: `-c` puts the cwd
# on sys.path, and `-P` (which drops it) needs Python 3.11.
_EMPTY_CWD = tempfile.mkdtemp(prefix="causalts-test-")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Make torch (and Lightning) unimportable, as on a machine without them.
_BLOCK = """
import importlib.abc, sys
class _NoTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in ("torch", "pytorch_lightning", "lightning"):
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
sys.meta_path.insert(0, _NoTorch())
"""


def _run(code, tmp_path=None):
    env = dict(os.environ)
    env["PYTHONPATH"] = ROOT + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run(
        [sys.executable, "-c", _BLOCK + textwrap.dedent(code)],
        env=env,
        capture_output=True,
        text=True,
        cwd=tmp_path or _EMPTY_CWD,
    )


def test_discovery_runs_without_torch(tmp_path):
    out = _run(
        f"""
        import sys, warnings
        warnings.filterwarnings("ignore")
        import numpy as np, pandas as pd
        import causalts
        exec("from causalts import *", {{}})  # GRACE's neural names left out
        assert "run_grace" not in causalts.__all__
        assert "run_stability_selection" not in causalts.__all__
        assert "run_reap" in causalts.__all__ and "grace" in causalts.__all__
        from causalts import run_cdnots, run_cdnots_plus, run_cedar
        from causalts.ci_tests import create_ci_test
        from causalts.ci_tests.parcorr import ParCorr

        rng = np.random.default_rng(0)
        n = 300
        t = np.arange(n) / n
        a = rng.standard_normal(n) + 3 * t
        X = np.column_stack([a, a + rng.standard_normal(n) + 2 * t,
                             a + rng.standard_normal(n) - 2 * t, rng.standard_normal(n)])
        for i in range(1, n):
            X[i, 3] += 0.6 * X[i - 1, 0]
        df = pd.DataFrame(X, columns=list("abcd"))

        ci = ParCorr(df.values)
        assert ci.backend_name == "numpy", ci.backend_name
        for run in (run_cdnots, run_cdnots_plus):
            res = run(df, ParCorr(df.values), num_lags=1)
            assert res.cg_tig.shape[0] in (4, 5) and res.cg_tig.shape[2] == 2  # (+ C)
        res = run_cdnots(df, create_ci_test("parcorr", df.values), num_lags=1)
        assert res.cg_tig.shape[0] in (4, 5) and res.cg_tig.shape[2] == 2  # (+ C)
        res = run_cedar(df, ParCorr(df.values), max_lag=1)
        assert res.cg_tig.shape[0] == 4

        df.to_csv({str(tmp_path / "data.csv")!r}, index=False)
        from click.testing import CliRunner
        from causalts.cli import main
        csv = {str(tmp_path / "data.csv")!r}
        r = CliRunner().invoke(main, ["--seed", "1", "discover", csv, "--json"])
        assert r.exit_code == 0, r.output
        assert '"edges"' in r.output, r.output[-500:]

        res = causalts.run_reap(df, max_lag=1, verbose=False)
        assert type(res).__name__ == "GraceResult" and res.cg_tig.shape == (4, 4, 2)
        assert res.cg_tig[0, 3, 1], res.cg_tig  # a(t-1) -> d(t)
        res = causalts.run_cdnots_gated(df, max_lag=1, refine="shrink", verbose=False)
        assert res.refine == "shrink"
        # model kwargs have no effect under shrink, so they must not ask for torch
        res = causalts.run_cdnots_gated(
            df, max_lag=1, refine="shrink", lambda_l0=0.1, verbose=False
        )
        assert res.refine == "shrink"
        # run_reap points model options to run_grace, as with torch installed
        try:
            causalts.run_reap(df, max_lag=1, lambda_l0=0.1, verbose=False)
        except TypeError as e:
            assert "use run_grace" in str(e), e
        else:
            raise AssertionError("run_reap accepted lambda_l0")
        # ... but are still checked, as with torch installed
        for bad, msg in (
            ({{"include_instantaneus": True}}, "unexpected keyword"),
            ({{"ar_exog_cols": 1}}, "sets ar_exog_cols itself"),
        ):
            try:
                causalts.run_cdnots_gated(
                    df, max_lag=1, refine="shrink", verbose=False, **bad
                )
            except TypeError as e:
                assert msg in str(e), e
            else:
                raise AssertionError(f"{{bad}} was accepted")

        hint = 'GRACE needs PyTorch: pip install "causalts[grace]"'
        import causalts.grace
        for call in (
            lambda: causalts.run_grace(df, max_lag=1, verbose=False),
            lambda: causalts.run_stability_selection(df, max_lag=1, verbose=False),
            lambda: causalts.run_cdnots_gated(df, max_lag=1, verbose=False),
            lambda: causalts.grace.GatedCausalDiscovery,
        ):
            try:
                call()
            except ImportError as err:
                assert hint in str(err), err
            else:
                raise AssertionError("GRACE ran without torch")
        try:
            from causalts.grace.gated_discovery import StabilitySelector  # noqa: F401
        except ImportError as err:
            assert hint in str(err), err
        else:
            raise AssertionError("GRACE imported without torch")
        assert "torch" not in sys.modules
        print("ok")
        """,
        tmp_path,
    )
    assert out.returncode == 0 and "ok" in out.stdout, (
        out.stdout[-2000:] + out.stderr[-3000:]
    )


def test_cli_seed_with_a_broken_torch(tmp_path):
    """``causal-ts --seed N discover`` with an installed torch that raises OSError
    on import (a missing shared library) runs on NumPy instead of crashing."""
    env = dict(os.environ)
    env["PYTHONPATH"] = ROOT + os.pathsep + env.get("PYTHONPATH", "")
    code = f"""
        import importlib.abc, importlib.machinery, sys, warnings
        warnings.filterwarnings("ignore")
        class Broken(importlib.abc.Loader):
            def create_module(self, spec):
                return None
            def exec_module(self, module):
                raise OSError("libtorch_cpu.so: cannot open shared object file")
        class Finder(importlib.abc.MetaPathFinder):
            def find_spec(self, name, path=None, target=None):
                if name.split(".")[0] == "torch":
                    return importlib.machinery.ModuleSpec(name, Broken())
        sys.meta_path.insert(0, Finder())
        import numpy as np, pandas as pd
        rng = np.random.default_rng(0)
        pd.DataFrame(rng.standard_normal((200, 3)), columns=list("abc")).to_csv(
            {str(tmp_path / "data.csv")!r}, index=False)
        from click.testing import CliRunner
        from causalts.cli import main
        r = CliRunner().invoke(
            main, ["--seed", "1", "discover", {str(tmp_path / "data.csv")!r}, "--json"])
        assert r.exit_code == 0, (r.output, r.exception)
        assert '"edges"' in r.output, r.output[-500:]
        print("ok")
        """
    out = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        env=env,
        capture_output=True,
        text=True,
        cwd=tmp_path,
    )
    assert out.returncode == 0 and "ok" in out.stdout, (
        out.stdout[-2000:] + out.stderr[-3000:]
    )


def test_star_import_with_a_broken_torch():
    """Installed but broken torch (OSError on import): ``from causalts import *``
    works and leaves GRACE out; plain ``import causalts`` still doesn't try torch."""
    env = dict(os.environ)
    env["PYTHONPATH"] = ROOT + os.pathsep + env.get("PYTHONPATH", "")
    code = """
        import importlib.abc, importlib.machinery, sys, warnings
        warnings.filterwarnings("ignore")
        attempts = []
        class Broken(importlib.abc.Loader):
            def create_module(self, spec):
                return None
            def exec_module(self, module):
                attempts.append(module.__name__)
                raise OSError("libtorch_cpu.so: cannot open shared object file")
        class Finder(importlib.abc.MetaPathFinder):
            def find_spec(self, name, path=None, target=None):
                if name.split(".")[0] == "torch":
                    return importlib.machinery.ModuleSpec(name, Broken())
        sys.meta_path.insert(0, Finder())
        import causalts
        assert not attempts, attempts  # import causalts doesn't try torch
        ns = {}
        exec("from causalts import *", ns)
        assert "run_cdnots" in ns and "run_grace" not in ns
        assert "run_grace" not in causalts.__all__
        # the failed attempt is known now: dir() drops the GRACE names too,
        # so walking dir() with getattr (inspect.getmembers) doesn't raise
        assert "run_grace" not in dir(causalts)
        import inspect
        inspect.getmembers(causalts)
        print("ok")
        """
    out = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        env=env,
        capture_output=True,
        text=True,
        cwd=_EMPTY_CWD,
    )
    assert out.returncode == 0 and "ok" in out.stdout, (
        out.stdout[-2000:] + out.stderr[-3000:]
    )


def test_torch_installed_later_in_the_session_is_used():
    """A missing torch is not remembered: once it can be imported (e.g. after
    ``pip install torch`` in a notebook), the backend, GRACE's check and the
    star-import names all see it."""
    pytest.importorskip("torch")
    pytest.importorskip("pytorch_lightning")
    out = _run(
        """
        import sys, warnings
        warnings.filterwarnings("ignore")
        import causalts
        from causalts.ci_tests._backend import get_backend
        from causalts.utils._optional import require_torch
        assert get_backend("auto").name == "numpy"
        try:
            require_torch("Feature")
        except ImportError as err:
            assert 'pip install "causalts[torch]"' in str(err), err
        else:
            raise AssertionError("torch imported while blocked")
        assert "run_grace" not in causalts.__all__
        sys.meta_path = [f for f in sys.meta_path if type(f).__name__ != "_NoTorch"]
        assert get_backend("torch").name == "torch"  # now installed: picked up
        assert get_backend("auto").name == "numpy"  # still NumPy on the CPU
        assert require_torch("Feature").__name__ == "torch"
        assert "run_grace" in causalts.__all__
        print("ok")
        """
    )
    assert out.returncode == 0 and "ok" in out.stdout, (
        out.stdout[-2000:] + out.stderr[-3000:]
    )


def test_star_import_with_a_broken_lightning():
    """torch fine but Lightning installed and broken (e.g. a version mismatch):
    ``from causalts import *`` works and leaves GRACE out."""
    pytest.importorskip("torch")
    pytest.importorskip("pytorch_lightning")
    env = dict(os.environ)
    env["PYTHONPATH"] = ROOT + os.pathsep + env.get("PYTHONPATH", "")
    code = """
        import importlib.abc, importlib.machinery, sys, warnings
        warnings.filterwarnings("ignore")
        class Broken(importlib.abc.Loader):
            def create_module(self, spec):
                return None
            def exec_module(self, module):
                raise ImportError("cannot import name 'x' from 'torch' (mismatch)")
        class Finder(importlib.abc.MetaPathFinder):
            def find_spec(self, name, path=None, target=None):
                if name.split(".")[0] == "pytorch_lightning":
                    return importlib.machinery.ModuleSpec(name, Broken())
        sys.meta_path.insert(0, Finder())
        ns = {}
        exec("from causalts import *", ns)
        assert "run_cdnots" in ns and "run_grace" not in ns
        print("ok")
        """
    out = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        env=env,
        capture_output=True,
        text=True,
        cwd=_EMPTY_CWD,
    )
    assert out.returncode == 0 and "ok" in out.stdout, (
        out.stdout[-2000:] + out.stderr[-3000:]
    )


def test_reap_with_torch_but_no_lightning_does_not_import_torch():
    """With only the torch extra (torch installed, Lightning not), importing
    GRACE's module for REAP must not pay for a torch import, and GRACE's gated
    path names the grace extra."""
    pytest.importorskip("torch")
    env = dict(os.environ)
    env["PYTHONPATH"] = ROOT + os.pathsep + env.get("PYTHONPATH", "")
    code = """
        import importlib.abc, sys, warnings
        warnings.filterwarnings("ignore")
        class NoLightning(importlib.abc.MetaPathFinder):
            def find_spec(self, name, path=None, target=None):
                if name.split(".")[0] in ("pytorch_lightning", "lightning"):
                    raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        sys.meta_path.insert(0, NoLightning())
        import causalts.grace
        from causalts import run_reap
        assert "torch" not in sys.modules, "importing GRACE's module imported torch"
        from causalts.grace import gated_discovery as gd
        try:
            gd._require_neural()
        except ImportError as e:
            assert 'PyTorch Lightning: pip install "causalts[grace]"' in str(e), e
        else:
            raise AssertionError("no ImportError without Lightning")
        assert "torch" not in sys.modules, "_require_neural imported torch"
        print("ok")
        """
    out = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        env=env,
        capture_output=True,
        text=True,
        cwd=_EMPTY_CWD,
    )
    assert out.returncode == 0 and "ok" in out.stdout, (
        out.stdout[-2000:] + out.stderr[-3000:]
    )


def test_import_does_not_load_installed_torch():
    """``import causalts`` must not import torch even when it is installed (no
    blocker here): the GRACE ``__all__`` check uses ``find_spec`` only."""
    env = dict(os.environ)
    env["PYTHONPATH"] = ROOT + os.pathsep + env.get("PYTHONPATH", "")
    out = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, causalts\n"
            f"assert causalts.__file__.startswith({ROOT!r}), causalts.__file__\n"
            "assert 'torch' not in sys.modules, 'import causalts imported torch'\n"
            "print('ok')",
        ],
        env=env,
        capture_output=True,
        text=True,
        cwd=_EMPTY_CWD,
    )
    assert out.returncode == 0 and "ok" in out.stdout, out.stderr[-2000:]


def test_cli_torch_only_algorithms_fail_cleanly_without_torch(tmp_path):
    """``discover --algorithm grace|grace-ss`` and ``--ci-backend torch`` without
    torch: a one-line CLI error saying what to install, not a traceback. REAP runs."""
    out = _run(
        f"""
        import numpy as np, pandas as pd
        from click.testing import CliRunner
        from causalts.cli import main
        path = {str(tmp_path / "d.csv")!r}
        pd.DataFrame(np.random.default_rng(0).standard_normal((120, 3)),
                     columns=list("abc")).to_csv(path, index=False)
        for algo in ("grace", "grace-ss"):
            r = CliRunner().invoke(main, ["discover", path, "--algorithm", algo])
            assert r.exit_code == 1, (algo, r.exit_code, r.output)
            want = 'Error: GRACE needs PyTorch: pip install "causalts[grace]"'
            assert want in r.output, r.output
            assert not isinstance(r.exception, ImportError), r.exception
        for args in (["--algorithm", "reap"], ["--algorithm", "grace", "--refine", "shrink"]):
            r = CliRunner().invoke(main, ["discover", path, *args, "--json"])
            assert r.exit_code == 0, (args, r.output, r.exception)
            assert '"edges"' in r.output, r.output[-500:]
        r = CliRunner().invoke(main, ["discover", path, "--ci-backend", "torch"])
        assert r.exit_code == 1, (r.exit_code, r.output)
        assert "Error: backend='torch' needs PyTorch: pip install" in r.output, r.output
        assert '"causalts[torch]"' in r.output, r.output
        assert not isinstance(r.exception, ImportError), r.exception
        # a GPU device with the default backend names the device, not a backend
        import numpy as np
        from causalts.ci_tests import create_ci_test
        try:
            create_ci_test("parcorr", np.zeros((50, 3)), device="cuda")
        except ImportError as e:
            msg = str(e)
            assert "device='cuda' needs PyTorch" in msg, msg
            assert "or use device='cpu'" in msg and "backend=" not in msg, msg
        else:
            raise AssertionError("device='cuda' without torch did not raise")
        # an explicit backend='torch' on a GPU gets a fallback that changes both
        try:
            create_ci_test("parcorr", np.zeros((50, 3)), device="cuda", backend="torch")
        except ImportError as e:
            msg = str(e)
            assert "backend='torch', device='cuda' needs PyTorch" in msg, msg
            assert "or use backend='numpy', device='cpu'" in msg, msg
        else:
            raise AssertionError("backend='torch' without torch did not raise")
        print("ok")
        """,
        tmp_path,
    )
    assert out.returncode == 0 and "ok" in out.stdout, (
        out.stdout[-2000:] + out.stderr[-3000:]
    )
