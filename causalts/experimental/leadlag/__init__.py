# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Lead-lag profiles of discovered edges (experimental).

Profile predictive lead-lag behaviour on already-discovered edges: the predictive lag
at which a cause best predicts its effect, and whether that lag looks unstable over
time. This does not estimate a physical transmission delay, test causal direction, or
add or remove graph edges.
"""

from .baselines import (
    DistributedLagResult,
    LagHMMResult,
    sticky_hmm_lags,
    tv_distributed_lag,
)
from .core import (
    LagInstabilityResult,
    best_lag,
    blocked_lag_selection,
    lag_evidence,
    lag_instability,
    prewhiten_same,
    switching_gain,
    viterbi_path,
)
from .phase import PhaseLagTable, phase_lag_table
from .profile import LagProfile, lead_lag_profile
from .validation import GENERATORS, calibrate, run_validation_suite

__all__ = [
    "PhaseLagTable",
    "phase_lag_table",
    "GENERATORS",
    "calibrate",
    "run_validation_suite",
    "DistributedLagResult",
    "LagHMMResult",
    "sticky_hmm_lags",
    "tv_distributed_lag",
    "LagInstabilityResult",
    "LagProfile",
    "lead_lag_profile",
    "best_lag",
    "blocked_lag_selection",
    "lag_instability",
    "lag_evidence",
    "prewhiten_same",
    "switching_gain",
    "viterbi_path",
]
