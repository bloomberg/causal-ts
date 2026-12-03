# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""CDNOTS discovery and its public result and knowledge types.

``phase3_utils`` imports torch and causal-learn, so its names are served on
demand: importing the package -- which every ``causalts`` import used to do --
must not pay for the discovery engine.
"""

from typing import TYPE_CHECKING

from .ancestral import AncestralKnowledge, CausalKnowledge  # noqa: F401
from .result import CdnotsResult  # noqa: F401

if TYPE_CHECKING:  # pragma: no cover - import for type checkers only
    from .phase3_utils import (  # noqa: F401
        build_pvalue_matrix,
        cdnots_discovery,
        make_background_knowledge,
        make_c_array,
        run_cdnots,
        run_cdnots_plus,
    )

_LAZY_ATTRS = {
    "build_pvalue_matrix": "causalts.cdnots.phase3_utils",
    "cdnots_discovery": "causalts.cdnots.phase3_utils",
    "make_background_knowledge": "causalts.cdnots.phase3_utils",
    "make_c_array": "causalts.cdnots.phase3_utils",
    "run_cdnots": "causalts.cdnots.phase3_utils",
    "run_cdnots_plus": "causalts.cdnots.phase3_utils",
}
_LAZY_SUBMODULES = (
    "lag_groups",
    "meek",
    "phase3_utils",
    "skeleton_discovery",
    "uc_sepset",
)


def __getattr__(name):
    """Import a lazily-exposed attribute or submodule on first access (PEP 562)."""
    import importlib

    if name in _LAZY_SUBMODULES:
        value = importlib.import_module(f"{__name__}.{name}")
    elif name in _LAZY_ATTRS:
        value = getattr(importlib.import_module(_LAZY_ATTRS[name]), name)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value  # cache so __getattr__ only runs once per name
    return value


def __dir__():
    return sorted((set(globals()) | set(__all__)) - _NOT_EXPORTED)


_NOT_EXPORTED = {"TYPE_CHECKING"}
__all__ = sorted(
    (
        ({name for name in globals() if not name.startswith("_")} | set(_LAZY_ATTRS))
        | set(_LAZY_SUBMODULES)
    )
    - _NOT_EXPORTED
)
