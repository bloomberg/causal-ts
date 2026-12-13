# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING

try:
    __version__ = version("causalts")
except PackageNotFoundError:
    __version__ = "0+unknown"  # uninstalled source checkout

from .algorithms import list_algorithms, register_algorithm  # noqa: F401
from .bootstrap import temporal_bootstrap  # noqa: F401
from .result import CausalResult  # noqa: F401

if TYPE_CHECKING:  # pragma: no cover - import for type checkers only
    from .cdnots.ancestral import AncestralKnowledge, CausalKnowledge  # noqa: F401
    from .cdnots.phase3_utils import (  # noqa: F401
        cdnots_discovery,
        make_c_array,
        run_cdnots,
        run_cdnots_plus,
    )
    from .cdnots.result import CdnotsResult  # noqa: F401
    from .cedar.discovery import Cedar, run_cedar  # noqa: F401
    from .cedar.legacy import SYPI  # noqa: F401
    from .cedar.result import CedarResult  # noqa: F401
    from .confounders import (  # noqa: F401
        LucidResult,
        deconfound,
        routed_deconfound,
        run_lucid,
    )
    from .feature_selection import (  # noqa: F401
        Feature,
        FeatureSelectionResult,
        select_features,
    )
    from .grace.gated_discovery import (  # noqa: F401
        run_cdnots_gated,
        run_stability_selection,
    )
    from .grace.result import GraceResult  # noqa: F401
    from .grace.runners import run_grace, run_reap  # noqa: F401
    from .inspection import discover_df, inspect_df, recommend_config  # noqa: F401
    from .tigramite_discovery import (  # noqa: F401
        run_lpcmci,
        run_pcmci,
        run_pcmciplus,
        run_tigramite,
    )

# Served on demand so that ``import causalts`` stays cheap.  The discovery
# implementations pull in torch, causal-learn and tigramite, ``inspection``
# imports the CDNOTS utilities, and ``feature_selection`` pulls in scipy.stats;
# none of them is on the informational-command path.  Maps attribute name ->
# module that defines it.
_LAZY_ATTRS = {
    "AncestralKnowledge": "causalts.cdnots.ancestral",
    "CausalKnowledge": "causalts.cdnots.ancestral",
    "make_c_array": "causalts.cdnots.phase3_utils",
    "run_cdnots": "causalts.cdnots.phase3_utils",
    "run_cdnots_plus": "causalts.cdnots.phase3_utils",
    "cdnots_discovery": "causalts.cdnots.phase3_utils",
    "CdnotsResult": "causalts.cdnots.result",
    "Cedar": "causalts.cedar.discovery",
    "run_cedar": "causalts.cedar.discovery",
    "CedarResult": "causalts.cedar.result",
    "Feature": "causalts.feature_selection",
    "FeatureSelectionResult": "causalts.feature_selection",
    "select_features": "causalts.feature_selection",
    "discover_df": "causalts.inspection",
    "inspect_df": "causalts.inspection",
    "recommend_config": "causalts.inspection",
    "run_lpcmci": "causalts.tigramite_discovery",
    "run_pcmci": "causalts.tigramite_discovery",
    "run_pcmciplus": "causalts.tigramite_discovery",
    "run_tigramite": "causalts.tigramite_discovery",
    "SYPI": "causalts.cedar.legacy",
    "LucidResult": "causalts.confounders",
    "deconfound": "causalts.confounders",
    "routed_deconfound": "causalts.confounders",
    "run_lucid": "causalts.confounders",
    "run_cdnots_gated": "causalts.grace.gated_discovery",
    "run_stability_selection": "causalts.grace.gated_discovery",
    "GraceResult": "causalts.grace.result",
    "run_grace": "causalts.grace.runners",
    "run_reap": "causalts.grace.runners",
}

# Subpackages that used to be bound as attributes of ``causalts`` as a side
# effect of the eager imports above.  Keeps ``causalts.grace`` and
# ``causalts.plotting`` resolving without importing them up front.
_LAZY_SUBMODULES = (
    "cdnots",
    "cedar",
    "ci_tests",
    "feature_selection",
    "grace",
    "inspection",
    "plotting",
    "tigramite_discovery",
    "utils",
)


def __getattr__(name):
    """Import a lazily-exposed attribute or subpackage on first access (PEP 562)."""
    import importlib

    if name == "__all__":
        # Lazy (PEP 562), so the real torch import check runs only when asked
        # for, e.g. by ``from causalts import *`` (which loads GRACE anyway), never
        # on ``import causalts``. Not cached: a later torch install is seen.
        return _export_names(check_import=True)
    if name in _LAZY_SUBMODULES:
        value = importlib.import_module(f"{__name__}.{name}")
    elif name in _LAZY_ATTRS:
        value = getattr(importlib.import_module(_LAZY_ATTRS[name]), name)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value  # cache so __getattr__ only runs once per name
    return value


def __dir__():
    import sys

    names = _export_names(check_import=False)  # cheap: never imports torch
    # A torch import that already failed in this process (cached by the
    # backend, if loaded) means the GRACE names would only raise.
    backend = sys.modules.get("causalts.ci_tests._backend")
    if backend is not None and backend._torch_import_error is not None:
        names = sorted(set(names) - _TORCH_ONLY)
    return names


# ``__all__`` (served by __getattr__) lists the lazy names so that ``from
# causalts import *`` still exports them; star-import consults __all__ and never
# triggers __getattr__ for names it doesn't list. Import helpers and the
# incidentally-bound submodule ``tigramite_discovery`` are not public API.
_NOT_EXPORTED = {
    "TYPE_CHECKING",
    "PackageNotFoundError",
    "version",
    "tigramite_discovery",
}
# GRACE's neural entry points need torch and Lightning. When either is missing,
# or installed but fails to import, they are left out of ``__all__``; explicit
# access still works and a call raises the "GRACE needs PyTorch" ImportError.
# REAP, ``run_cdnots_gated(refine="shrink")`` and ``causalts.grace`` need neither.
_TORCH_ONLY = {
    "run_stability_selection",
    "run_grace",
}


def _grace_installed():
    from .utils._optional import _installed  # stdlib-only: no torch import

    return _installed("torch") and _installed("pytorch_lightning")


# Snapshot at import time: submodules imported later bind as globals and must
# not join the public names.
_EXPORT_BASE = frozenset(
    (
        ({name for name in globals() if not name.startswith("_")} - _NOT_EXPORTED)
        | set(_LAZY_ATTRS)
        | set(_LAZY_SUBMODULES)
    )
    - _NOT_EXPORTED
)


def _export_names(check_import):
    """Public names; GRACE's only when torch and Lightning are installed and,
    with ``check_import``, both actually import (torch's attempt is cached)."""
    ok = _grace_installed()
    if ok and check_import:
        import importlib

        from .ci_tests._backend import _import_torch

        ok = _import_torch() is None
        if ok:
            try:  # e.g. a torch / Lightning version mismatch
                importlib.import_module("pytorch_lightning")
            except Exception:  # noqa: BLE001 - installed but broken
                ok = False
    return sorted(_EXPORT_BASE if ok else _EXPORT_BASE - _TORCH_ONLY)
