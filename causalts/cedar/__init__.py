# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

from .discovery import Cedar, run_cedar  # noqa: F401
from .result import CedarResult  # noqa: F401


def __getattr__(name):
    """Point the removed ``SYPI`` at its replacement."""
    if name == "SYPI":
        from causalts import _sypi_removed

        raise _sypi_removed()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(__all__)


__all__ = sorted(name for name in globals() if not name.startswith("_"))
