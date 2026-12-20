# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Untestable (NaN) lag p-values in the BH-FDR family.

NaN cells are left out of the Benjamini-Hochberg family and never selected;
the finite cells are adjusted among themselves, and a warning counts the
untestable cells.
"""

import warnings

import numpy as np
import pytest

from causalts.cedar.lag_selection import (
    _bh_fdr,
    select_all_significant_lags,
    select_lags,
)


def _inputs(with_nan):
    p = np.full((3, 3, 3), 1e-6)
    if with_nan:
        p[0, 1, 2] = np.nan
    return np.ones((3, 3, 3)), p


@pytest.mark.parametrize("fn", [select_lags, select_all_significant_lags])
def test_nan_in_family_warns_and_keeps_finite_cells(fn):
    imp, p = _inputs(with_nan=True)
    with pytest.warns(UserWarning, match="1 of 12 lag p-values .* untestable"):
        out = fn(imp, p)
    off_diag = ~np.eye(3, dtype=bool)
    if fn is select_lags:
        # every pair keeps a significant lag; (0, 1) falls back to lag 1
        assert not np.isnan(out[off_diag]).any()
        assert out[0, 1] == 1
    else:
        assert out.sum() == 11
        assert not out[0, 1, 2]
        assert out[0, 1, 1]


def test_bh_fdr_nan_cells_excluded_from_denominator():
    p = np.array([0.01, np.nan, 0.04, np.inf])
    adj = _bh_fdr(p, 0.05)
    assert np.isnan(adj[[1, 3]]).all()
    # BH over the two finite values only: [0.01*2/1, 0.04*2/2]
    np.testing.assert_allclose(adj[[0, 2]], [0.02, 0.04])
    np.testing.assert_allclose(_bh_fdr(np.array([0.01, 0.04]), 0.05), adj[[0, 2]])
    assert np.isnan(_bh_fdr(np.array([np.nan, np.nan]), 0.05)).all()


@pytest.mark.parametrize("fn", [select_lags, select_all_significant_lags])
def test_no_warning_without_nan_or_fdr(fn):
    imp, p = _inputs(with_nan=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fn(imp, p)
    imp, p = _inputs(with_nan=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fn(imp, p, fdr_correction=False)


def test_excluded_nan_does_not_warn():
    imp, p = _inputs(with_nan=True)
    excl = np.zeros(p.shape, dtype=bool)
    excl[0, 1, 2] = True
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        select_lags(imp, p, exclude_mask=excl)
