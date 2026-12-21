# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""CDNOTS+ with ``allowed_lags``: the window stays contiguous, and MCI and
the collider step read every column at its real lag (#272)."""

import numpy as np
import pandas as pd

from causalts.cdnots.phase3_utils import _deep_lags, run_cdnots_plus
from causalts.ci_tests.parcorr_gpu import ParCorrGPU


def test_deep_lags():
    assert _deep_lags([0, 1, 2]) == [0, 1, 2, 3, 4]
    assert _deep_lags([0, 1, 2, 3]) == list(range(7))


class _Checked(ParCorrGPU):
    """ParCorr that checks every column it reads is ``df[var]`` at the lag
    its registered lag structure claims, on the window's rows."""

    def __init__(self, df, n_drop):
        super().__init__(np.zeros((2, 2)), device="cpu")
        self.df, self.n_drop = df, n_drop
        self.widths = set()

    def set_lag_structure(self, n_vars, lags):
        self._n, self._lags = n_vars, list(lags)

    def __call__(self, X, Y, condition_set=None):
        assert self.data.shape[1] == self._n * len(self._lags)
        self.widths.add(self.data.shape[1])
        for c in [X, Y, *(condition_set or [])]:
            lag = self._lags[c // self._n]
            want = self.df.iloc[:, c % self._n].shift(lag).values[self.n_drop :]
            np.testing.assert_array_equal(self.data[:, c], want)
        return super().__call__(X, Y, condition_set)


def _gapped_series(T=400, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((T, 3))
    for t in range(3, T):
        x[t, 0] += 0.5 * x[t - 1, 0]
        x[t, 1] += 0.4 * x[t - 1, 1] + 0.6 * x[t - 3, 0]
        x[t, 2] += 0.5 * x[t, 1]
    return pd.DataFrame(x, columns=["a", "b", "c"])


def test_run_cdnots_plus_allowed_lags_read_real_lags():
    df = _gapped_series()
    test = _Checked(df, n_drop=6)
    res = run_cdnots_plus(
        df,
        test,
        allowed_lags=[1, 3],
        include_C=False,
        alpha=0.01,
        show_progress=False,
    )
    # The window is 0..3 (4 slices), the deep array 0..6 (7 slices).
    assert test.widths == {3 * 4, 3 * 7}
    assert res.cg_tig.shape == (3, 3, 4)
    # a(t-3) -> b(t) is found at index 3, and no cross edge sits at lag 2.
    assert res.cg_tig[0, 1, 3] == 1
    off = ~np.eye(3, dtype=bool)
    assert not res.cg_tig[:, :, 2][off].any()
