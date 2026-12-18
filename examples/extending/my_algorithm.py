# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A custom discovery algorithm, registered as "past-ci".

Importing this module registers the algorithm. See docs/extending.md.
"""

import numpy as np

from causalts import CausalResult, register_algorithm
from causalts.ci_tests import create_ci_test


class PastCIResult(CausalResult):
    """What ``run_past_ci`` returns; plotting comes from CausalResult."""

    def __init__(self, graph, df, pvalues):
        self.cg_tig = graph  # (d, d, max_lag + 1), [cause, effect, lag]
        self.var_names = list(df.columns)
        self._df = df  # the input data, used by the effect-estimation bridge
        self._scm_cache = {}
        self.pvalues = pvalues  # extras are fine


@register_algorithm("past-ci")
def run_past_ci(df, ci_test, max_lag, *, alpha=0.05, **kwargs):
    """Keep X_i(t-lag) -> X_j(t) if they are dependent given the rest of the past.

    One CI test per (cause, effect, lag), conditioning on every other lagged
    variable: a deliberately simple method with no search over conditioning
    sets. It finds no contemporaneous (lag 0) edges.
    """
    if max_lag < 1:
        raise ValueError("past-ci needs max_lag >= 1")
    values = df.to_numpy(dtype=float)
    T, d = values.shape
    # Lag-embedded data: column k * d + i holds variable i at time t - k.
    lagged = np.column_stack([values[max_lag - k : T - k] for k in range(max_lag + 1)])
    if ci_test is None:
        ci_test = create_ci_test("parcorr", lagged, device="cpu")
    else:
        ci_test.set_data(lagged)  # the CLI builds the test on placeholder data

    pvalues = np.ones((d, d, max_lag + 1))
    past = range(d, lagged.shape[1])  # every variable at lags 1..max_lag
    for j in range(d):
        for i in range(d):
            for lag in range(1, max_lag + 1):
                cause = lag * d + i
                rest = [c for c in past if c != cause]
                pvalues[i, j, lag], _ = ci_test(cause, j, rest)

    graph = (pvalues <= alpha).astype(np.int8)
    graph[:, :, 0] = 0
    return PastCIResult(graph, df, pvalues)
