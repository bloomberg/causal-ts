# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Imports of optional heavy dependencies with an actionable error message.

``import causalts`` and the CDNOTS / CDNOTS+ / Cedar paths run without PyTorch
(the CI tests fall back to their NumPy backend). The neural methods need it:
the ``torch`` extra installs PyTorch, the ``grace`` extra PyTorch Lightning too.
"""

import importlib
import importlib.util
import sys


def _installed(package):
    """True when ``package`` is installed: found by ``find_spec``, not imported.

    Asked of the installation rather than read from the import error, so a
    broken install that raises ``No module named 'torch._C'`` (a partial wheel,
    or a torch source checkout) is reported as broken, not as missing.
    """
    if package in sys.modules:
        return sys.modules[package] is not None
    try:
        return importlib.util.find_spec(package) is not None
    except (ImportError, ValueError):
        return False


def require_torch(feature, extra="torch"):
    """``torch``, or an ``ImportError`` saying that ``feature`` needs PyTorch
    and naming the ``causalts[extra]`` install that brings it.

    Goes through the CI backend's cached import, so an installed but broken
    torch is tried once per process (a retry can fail differently) and any
    exception from it is reported, chained to the original error.
    """
    from ..ci_tests._backend import _import_torch

    err = _import_torch()
    if err is None:
        return importlib.import_module("torch")
    if not _installed("torch"):
        raise ImportError(
            f'{feature} needs PyTorch: pip install "causalts[{extra}]"'
        ) from err
    raise ImportError(
        f"{feature} needs PyTorch, which is installed but failed to import "
        f"({type(err).__name__}: {err})"
    ) from err


def require_lightning(feature, extra="grace"):
    """``pytorch_lightning``, or an ``ImportError`` naming the package to install
    (or the error it raised, if installed but broken)."""
    try:
        return importlib.import_module("pytorch_lightning")
    except Exception as err:  # noqa: BLE001 - e.g. an OSError from its torch import
        if not _installed("pytorch_lightning"):
            raise ImportError(
                f'{feature} needs PyTorch Lightning: pip install "causalts[{extra}]"'
            ) from err
        raise ImportError(
            f"{feature} needs PyTorch Lightning, which is installed but failed to "
            f"import ({type(err).__name__}: {err})"
        ) from err
