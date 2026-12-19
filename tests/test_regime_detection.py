# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for the rolling-statistic regime detector."""

import warnings

import numpy as np
import pandas as pd
import pytest

from causalts.regime import (
    REGIME_UNASSIGNED,
    ChangePointRegimeDetector,
    ColumnRegimeDetector,
    QuantileRegimeDetector,
)


@pytest.mark.parametrize("stat", ["variance", "mean"])
def test_change_point_detector_assigns_every_row(stat):
    """``fillna(method="bfill")`` raised TypeError on pandas 3."""
    rng = np.random.default_rng(0)
    quiet = rng.standard_normal((200, 2))
    loud = 5.0 * rng.standard_normal((200, 2)) + (0.0 if stat == "variance" else 4.0)
    df = pd.DataFrame(np.vstack([quiet, loud]), columns=["a", "b"])

    labels = ChangePointRegimeDetector(n_regimes=2, window=40, stat=stat).assign(df)

    assert labels.shape == (400,) and labels.dtype == np.int32
    # Rows before min_periods (window // 2) are NaN and back-filled from the first
    # defined row, 19.
    first = 40 // 2 - 1
    assert (labels[:first] == labels[first]).all()
    assert labels[:150].mean() < 0.1 and labels[250:].mean() > 0.9


def test_change_point_detector_back_fills_interior_and_trailing_gaps():
    """As documented: interior all-NaN blocks are back-filled, rows after the
    last defined value get the top regime, and nothing is unassigned."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal((400, 2))
    x[150:250] = np.nan
    x[350:] = np.nan

    labels = ChangePointRegimeDetector(n_regimes=3, window=20).assign(pd.DataFrame(x))

    assert (labels != REGIME_UNASSIGNED).all()
    # The rolling indicator is NaN from row 160 (fewer than 10 valid rows in the
    # window) until row 259, and back-filled from row 259.
    assert (labels[160:259] == labels[259]).all()
    # The tail is undefined from row 360 on and gets the top regime.
    assert (labels[360:] == 2).all()


def test_missing_indicator_is_not_assigned_a_regime():
    """A row without an indicator gets no regime (issue #259).

    ``np.digitize`` sorts NaN above every threshold, and casting NaN to
    ``int32`` is undefined, so both detectors used to answer silently -- and
    platform-dependently -- for a missing value.
    """
    df = pd.DataFrame(
        {
            "vix": [12.0, 13.5, 30.2, 14.1, np.nan, 28.7, 11.9, 15.3, 31.0],
            "regime": [0, 0, 2, 0, np.nan, 2, 0, 1, 2],
        }
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # the old cast also warned
        quantile = QuantileRegimeDetector(n_regimes=3, columns=["vix"]).assign(df)
        column = ColumnRegimeDetector("regime").assign(df)

    assert quantile.dtype == np.int32 and column.dtype == np.int32
    assert quantile.tolist() == [0, 0, 2, 1, REGIME_UNASSIGNED, 2, 0, 1, 2]
    assert column.tolist() == [0, 0, 2, 0, REGIME_UNASSIGNED, 2, 0, 1, 2]


def test_all_missing_indicator_leaves_every_row_unassigned():
    """A fully missing indicator has no quantiles to threshold on."""
    df = pd.DataFrame({"vix": [np.nan] * 5})

    quantile = QuantileRegimeDetector(n_regimes=3, columns=["vix"]).assign(df)
    column = ColumnRegimeDetector(np.full(5, np.nan)).assign(df)

    assert (quantile == REGIME_UNASSIGNED).all() and quantile.dtype == np.int32
    assert (column == REGIME_UNASSIGNED).all() and column.dtype == np.int32


def test_sum_stat_keeps_an_all_missing_row_unassigned():
    """``sum`` needs ``min_count=1``: an all-missing row is not 0.0."""
    df = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": [1.0, np.nan, 3.0]})

    labels = QuantileRegimeDetector(n_regimes=2, stat="sum").assign(df)

    assert labels[1] == REGIME_UNASSIGNED
    assert labels[0] != REGIME_UNASSIGNED and labels[2] != REGIME_UNASSIGNED


@pytest.mark.parametrize(
    "bad, message",
    [
        (1.5, "whole numbers"),
        (np.inf, "finite"),
        (1e12, "int32 range"),
    ],
)
def test_non_regime_labels_raise_instead_of_being_cast(bad, message):
    """A label column that is not whole-number regimes is an error."""
    df = pd.DataFrame({"regime": [0.0, bad]})

    with pytest.raises(ValueError, match=message):
        ColumnRegimeDetector("regime").assign(df)
