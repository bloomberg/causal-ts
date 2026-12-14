# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

import importlib.util
import os
import tempfile

import numpy as np
import pandas as pd
import pytest

DEVICE = "cpu"

# torch and Lightning are optional (the ``torch`` / ``grace`` extras). Tests that
# need them carry ``@pytest.mark.torch`` or ``@pytest.mark.grace`` and are skipped
# when they are not installed; a module that imports torch at the top uses
# ``pytest.importorskip("torch")`` instead.
_HAS_TORCH = importlib.util.find_spec("torch") is not None
_HAS_GRACE = _HAS_TORCH and importlib.util.find_spec("pytorch_lightning") is not None
# tigramite is optional too (PCMCI, PCMCI+, LPCMCI): ``@pytest.mark.tigramite``.
_HAS_TIGRAMITE = importlib.util.find_spec("tigramite") is not None


def pytest_configure(config):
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
            None
            if _HAS_GRACE
            else 'needs PyTorch and Lightning (pip install "causalts[grace]")'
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
_WORKER = os.environ.get("PYTEST_XDIST_WORKER")
if _WORKER and "NUMBA_CACHE_DIR" not in os.environ:
    os.environ["NUMBA_CACHE_DIR"] = os.path.join(
        tempfile.gettempdir(), f"causalts-numba-{_WORKER}"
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
