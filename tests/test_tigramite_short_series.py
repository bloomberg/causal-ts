# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""PCMCI, PCMCI+ and LPCMCI warn when the series is too short for the lag window.

The graph is unchanged; the warning says why it may be sparse or empty.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("tigramite")

from causalts.tigramite_discovery import (  # noqa: E402
    run_lpcmci,
    run_pcmci,
    run_pcmciplus,
)

pytestmark = pytest.mark.tigramite

RUNNERS = [run_pcmci, run_pcmciplus, run_lpcmci]


def _df(T, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=T)
    y = np.r_[0.0, 0.95 * x[:-1]] + 0.05 * rng.normal(size=T)
    return pd.DataFrame({"a": x, "b": y, "c": rng.normal(size=T)})


@pytest.mark.parametrize("fn", RUNNERS)
@pytest.mark.parametrize("T, tau_max", [(3, 5), (6, 3), (8, 3)])
def test_short_series_warns(fn, T, tau_max):
    with pytest.warns(UserWarning, match="usable samples"):
        res = fn(_df(T), tau_max, return_result=True)
    graph = np.asarray(res.cg_tig)
    assert not (graph != "").any() if graph.dtype.kind in "UO" else not graph.any()


@pytest.mark.parametrize("fn", RUNNERS)
def test_long_enough_series_does_not_warn(fn):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fn(_df(30), 3, return_result=True)
    assert not [w for w in caught if "usable samples" in str(w.message)]
