# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""``PeltRegimeDetector(dense_labels=True)`` numbers few segments densely (#196)."""

import warnings

import numpy as np
import pandas as pd
import pytest

from causalts.regime import PeltRegimeDetector

rng = np.random.default_rng(0)
ONE_LEVEL = pd.DataFrame({"a": rng.normal(size=1000)})
TWO_LEVELS = pd.DataFrame({"a": np.r_[rng.normal(0, 1, 600), rng.normal(5, 1, 600)]})


def test_default_keeps_quantile_labels():
    """Off by default: one segment gets the top label, two get {0, 2}."""
    assert set(np.unique(PeltRegimeDetector().assign(ONE_LEVEL))) == {2}
    assert set(
        np.unique(PeltRegimeDetector(min_size=100, pen=50).assign(TWO_LEVELS))
    ) == {0, 2}


def test_one_segment_gets_label_zero_with_a_warning():
    with pytest.warns(UserWarning, match="1 distinct segment level"):
        labels = PeltRegimeDetector(dense_labels=True).assign(ONE_LEVEL)
    assert set(np.unique(labels)) == {0}


def test_two_levels_get_zero_and_one_by_increasing_mean():
    with pytest.warns(UserWarning, match="2 distinct segment level"):
        labels = PeltRegimeDetector(min_size=100, pen=50, dense_labels=True).assign(
            TWO_LEVELS
        )
    assert set(np.unique(labels)) == {0, 1}
    assert (labels[:600] == 0).all() and (labels[600:] == 1).all()


def test_equal_means_share_a_label():
    detector = PeltRegimeDetector(dense_labels=True)
    with pytest.warns(UserWarning):
        segments = detector._classify_segments(np.ones(10), [5, 10])
    assert [s.regime for s in segments] == [0, 0]


def test_more_segments_than_regimes_keep_quantile_bins():
    signal = np.repeat([0.0, 5.0, 10.0, 15.0, 20.0], 200) + rng.normal(0, 0.1, 1000)
    detector = PeltRegimeDetector(min_size=100, pen=50, dense_labels=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        labels = detector.assign(pd.DataFrame({"a": signal}))
    assert set(np.unique(labels)) <= {0, 1, 2}
    assert len(detector._classify_segments(signal, detector._run_pelt(signal))) == 5
