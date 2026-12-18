# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""A fixed ``gate_threshold <= 0`` without ``ar_path`` warns.

Closed gates are 0, so such a cut selects them too (lag-0 cells and cells
outside the candidate skeleton). The graph is unchanged; the warning says so.
An invalid ``data_transform``, checked right after, stops each call before any
training.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from causalts.grace.gated_discovery import run_cdnots_gated

pytestmark = pytest.mark.grace


@pytest.fixture(scope="module")
def df():
    rng = np.random.default_rng(0)
    return pd.DataFrame(rng.normal(size=(60, 3)), columns=list("xyz"))


def _call(df, **kw):
    with pytest.raises(ValueError, match="data_transform"):
        run_cdnots_gated(df, 2, verbose=False, data_transform="bad", **kw)


@pytest.mark.parametrize("cut", [0, 0.0, -0.1, np.float64(0.0)])
def test_nonpositive_cut_without_ar_path_warns(df, cut):
    with pytest.warns(UserWarning, match="also selects closed gates"):
        _call(df, gate_threshold=cut, ar_path=False)


@pytest.mark.parametrize(
    "kw",
    [
        dict(gate_threshold=0.0),  # default ar_path: candidates only
        dict(gate_threshold=0.0, ar_path=True),
        dict(gate_threshold=0.5, ar_path=False),
        dict(gate_threshold="li", ar_path=False),
        dict(gate_threshold="auto", ar_path=False),
        dict(gate_threshold=0.0, refine="shrink"),  # no gates
    ],
)
def test_no_warning_otherwise(df, kw):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _call(df, **kw)
    assert not [w for w in caught if "closed gates" in str(w.message)]
