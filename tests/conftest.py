# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

import importlib.util
import os
import tempfile

# Under pytest-xdist every worker would otherwise start one BLAS / OpenMP thread
# per core (scikit-learn's gradient boosting in the DML tests especially), so N
# workers would run N x cores threads and slow each other down. One thread per
# worker, set before NumPy loads its BLAS. An explicit setting is kept.
if os.environ.get("PYTEST_XDIST_WORKER"):
    for _var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ.setdefault(_var, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

DEVICE = "cpu"

# torch is optional (the ``torch`` extra; ``grace`` is an alias). Tests that need
# it carry ``@pytest.mark.torch`` or ``@pytest.mark.grace`` and are skipped when
# it is not installed; a module that imports torch at the top uses
# ``pytest.importorskip("torch")`` instead.
_HAS_TORCH = importlib.util.find_spec("torch") is not None
_HAS_GRACE = _HAS_TORCH
# tigramite is optional too (PCMCI, PCMCI+, LPCMCI): ``@pytest.mark.tigramite``.
_HAS_TIGRAMITE = importlib.util.find_spec("tigramite") is not None
# causal-learn too (its bridge, to_causallearn, the VARLiNGAM / Granger baselines,
# GES with engine="causal-learn"): ``@pytest.mark.causallearn``.
try:
    _HAS_CAUSALLEARN = importlib.util.find_spec("causallearn") is not None
except ImportError:  # an import hook refusing it counts as missing
    _HAS_CAUSALLEARN = False
# statsmodels too (only as the reference some tests compare against):
# ``@pytest.mark.statsmodels``.
try:
    _HAS_STATSMODELS = importlib.util.find_spec("statsmodels") is not None
except ImportError:
    _HAS_STATSMODELS = False


def pytest_configure(config):
    # The variables above only reach libraries loaded after them; limit any
    # thread pool already loaded too (threadpoolctl comes with scikit-learn).
    if os.environ.get("PYTEST_XDIST_WORKER"):
        try:
            from threadpoolctl import threadpool_limits
        except ImportError:
            pass
        else:
            threadpool_limits(1)
    # Many tests still pass a former CI-test name ("parcorr-gpu", ...) on
    # purpose, to cover the alias; test_ci_naming / test_ci_renamed check the
    # FutureWarning itself with pytest.warns, which sees ignored warnings too.
    config.addinivalue_line(
        "filterwarnings", "ignore:.* is a former name of :FutureWarning"
    )


def pytest_collection_modifyitems(config, items):
    skip = {
        "tigramite": (
            None
            if _HAS_TIGRAMITE
            else 'needs tigramite (pip install "causalts[tigramite]")'
        ),
        "torch": (
            None if _HAS_TORCH else 'needs PyTorch (pip install "causalts[torch]")'
        ),
        "grace": (
            None if _HAS_GRACE else 'needs PyTorch (pip install "causalts[torch]")'
        ),
        "causallearn": (
            None
            if _HAS_CAUSALLEARN
            else 'needs causal-learn (pip install "causalts[causal-learn]")'
        ),
        "statsmodels": (
            None
            if _HAS_STATSMODELS
            else "compares against statsmodels (pip install statsmodels; test-only)"
        ),
    }
    for item in items:
        for name, reason in skip.items():
            if reason and item.get_closest_marker(name):
                item.add_marker(pytest.mark.skip(reason=reason))
                break


# pytest-xdist workers compiling the same cache=True numba kernels at once can
# read each other's half-written cache files (LLVM aborts the worker), so each
# worker gets its own cache directory. Set before anything imports numba.
# Keep the path short: numba's cache file names run to ~165 characters, and
# under %TEMP% on Windows a longer directory name passes the 260-character
# MAX_PATH. GitHub runners set RUNNER_TEMP, which is shorter still.
_WORKER = os.environ.get("PYTEST_XDIST_WORKER")
if _WORKER and "NUMBA_CACHE_DIR" not in os.environ:
    os.environ["NUMBA_CACHE_DIR"] = os.path.join(
        os.environ.get("RUNNER_TEMP") or tempfile.gettempdir(), f"nb{_WORKER}"
    )


@pytest.fixture
def independent_data():
    """X = f(Z) + noise, Y = g(Z) + noise (X _|_ Y | Z)."""

    def _make(n=100, seed=42):
        rng = np.random.default_rng(seed)
        z = rng.standard_normal((n, 1))
        x = np.sin(z[:, 0]) + 0.3 * rng.standard_normal(n)
        y = np.cos(z[:, 0]) + 0.3 * rng.standard_normal(n)
        return np.column_stack([x, y, z]).astype(np.float32)

    return _make


@pytest.fixture
def dependent_data():
    """X -> Y with Z as confounder (X not _|_ Y | Z)."""

    def _make(n=100, seed=42):
        rng = np.random.default_rng(seed)
        z = rng.standard_normal((n, 1))
        x = z[:, 0] + 0.3 * rng.standard_normal(n)
        y = 0.8 * x + 0.2 * rng.standard_normal(n)
        return np.column_stack([x, y, z]).astype(np.float32)

    return _make


@pytest.fixture
def small_df():
    """Small 3-variable DataFrame for algorithm smoke tests."""
    rng = np.random.default_rng(42)
    T = 80
    x0 = rng.standard_normal(T)
    x1 = np.zeros(T)
    x2 = np.zeros(T)
    for t in range(1, T):
        x1[t] = 0.7 * x0[t - 1] + 0.3 * rng.standard_normal()
        x2[t] = 0.5 * x1[t - 1] + 0.3 * rng.standard_normal()
    return pd.DataFrame({"X0": x0, "X1": x1, "X2": x2})
