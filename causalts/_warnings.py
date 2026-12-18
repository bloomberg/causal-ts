# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Warning helpers shared across causalts."""

import importlib
import os
import sys

_PKG = os.path.dirname(os.path.abspath(__file__)) + os.sep
_IMPORTLIB = os.path.dirname(os.path.abspath(importlib.__file__)) + os.sep


def _bootstrap(filename):
    """A frame that ``warnings.warn`` itself skips without counting it."""
    return "importlib" in filename and "_bootstrap" in filename


def _skipped(filename):
    """A frame of causalts or of the import system."""
    return _bootstrap(filename) or os.path.abspath(filename).startswith(
        (_PKG, _IMPORTLIB)
    )


class ExperimentalFeatureWarning(UserWarning):
    """An experimental feature is in use (see :mod:`causalts.experimental`).

    Emitted once per feature per process. Experimental features have no
    stability promise: their names, arguments and outputs can change between
    minor versions without a deprecation period.
    """


def external_stacklevel():
    """``stacklevel`` that points ``warnings.warn`` at the first caller outside causalts.

    Frames of the import system are skipped too, so a warning raised while a
    module imports points at the ``import`` statement.

    Call it in the ``warnings.warn(...)`` call itself. Library entry points reach
    the same warning at different depths (e.g. ``run_cdnots`` →
    ``cdnots_discovery``, or ``Cedar`` / ``run_cedar`` / ``run_algorithm``), so a
    fixed level lands inside the library on some paths. Python's default filters
    also show a ``DeprecationWarning`` only when it is attributed to ``__main__``.
    Replaceable by ``warnings.warn(..., skip_file_prefixes=...)`` once Python 3.12
    is the minimum.
    """
    frame, level = sys._getframe(1), 1  # level 1: the function calling warn
    while frame is not None and _skipped(frame.f_code.co_filename):
        frame = frame.f_back
        if frame is not None and not _bootstrap(frame.f_code.co_filename):
            level += 1
    return level
