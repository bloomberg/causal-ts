# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

from ..algorithms import register_algorithm
from .gated_discovery import (
    background_xcorr,
    compute_lambda,
    evaluate_graph,
    gates_bimodal,
    li_threshold,
    run_cdnots_gated,
    run_stability_selection,
)
from .result import GraceResult  # noqa: F401
from .runners import run_grace, run_reap  # noqa: F401
from .shrink import shrink_parents  # noqa: F401

register_algorithm("grace")(run_cdnots_gated)
register_algorithm("grace-ss")(run_stability_selection)
register_algorithm("reap")(run_reap)

# Need torch and Lightning: bound when they import, else resolved on access (and
# raising the install hint), so REAP imports without them.
_NEURAL = (
    "GatedCausalDiscovery",
    "StabilitySelector",
    "compute_lambda_cv",
    "prepare_data",
)
try:
    from .gated_discovery import (  # noqa: F401
        GatedCausalDiscovery,
        StabilitySelector,
        compute_lambda_cv,
        prepare_data,
    )
except ImportError:
    pass


def __getattr__(name):
    if name in _NEURAL:
        from . import gated_discovery

        return getattr(gated_discovery, name)  # raises the install hint
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
