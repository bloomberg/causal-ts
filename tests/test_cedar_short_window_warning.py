# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Cedar warns when a target's lag window leaves too few rows to test any cause.

Such targets are skipped: no CI test runs for them and their parent sets come
back empty. The result is unchanged; one warning names the skipped targets.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from causalts.cedar import run_cedar
from causalts.ci_tests import ParCorr


def _chain(T, seed=0):
    rng = np.random.default_rng(seed)
    x = np.zeros((T, 3))
    e = rng.standard_normal((T, 3))
    for t in range(1, T):
        x[t, 0] = 0.5 * x[t - 1, 0] + e[t, 0]
        x[t, 1] = 0.8 * x[t - 1, 0] + 0.3 * e[t, 1]
        x[t, 2] = 0.8 * x[t - 1, 1] + 0.3 * e[t, 2]
    return pd.DataFrame(x, columns=["a", "b", "c"])


def _ci():
    return ParCorr(np.zeros((2, 2)), device="cpu")


def test_short_window_warns_and_names_targets():
    df = _chain(60)
    with pytest.warns(UserWarning, match="tested no causes of 2 target") as rec:
        res = run_cedar(df, _ci(), max_lag=24, sweep_all_lags=True)
    msg = next(str(w.message) for w in rec if "tested no causes" in str(w.message))
    assert "'b' (largest lag 24)" in msg and "'c' (largest lag 24)" in msg
    assert "T=60" in msg
    # unchanged result: nothing tested, nothing found
    assert res.n_tests == 0
    assert not np.asarray(res.cg_tig).astype(bool).any()


def test_long_enough_series_does_not_warn():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = run_cedar(_chain(200), _ci(), max_lag=3)
    assert not [w for w in caught if "tested no causes" in str(w.message)]
    assert res.n_tests > 0
