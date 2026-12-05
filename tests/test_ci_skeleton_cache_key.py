# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""``run_ci_skeleton`` keys its CI cache on the data it tests (#241)."""

import numpy as np
import pandas as pd
import pytest

from causalts.ci_tests.parcorr import PartialCorr
from causalts.grace.gated_discovery import run_ci_skeleton


def _frame(seed):
    """X0(t-1) -> X1(t); X2 independent noise. Same shape for every seed."""
    rng = np.random.default_rng(seed)
    x0 = rng.standard_normal(120)
    x1 = np.zeros(120)
    for t in range(1, 120):
        x1[t] = 0.9 * x0[t - 1] + 0.3 * rng.standard_normal()
    return pd.DataFrame({"X0": x0, "X1": x1, "X2": rng.standard_normal(120)})


class _Recording(PartialCorr):
    """PartialCorr that remembers the cache file of each instance."""

    cache_files = []

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        type(self).cache_files.append(self.cache_file)


@pytest.fixture
def recording():
    _Recording.cache_files = []
    return _Recording


def _skeleton(df, cache_dir, ci_test_class=PartialCorr, **kwargs):
    return run_ci_skeleton(
        df,
        max_lag=1,
        ci_test_class=ci_test_class,
        cache_dir=str(cache_dir),
        verbose=False,
        return_pvalues=True,
        **kwargs,
    )


def test_same_shape_data_gets_its_own_cache_file(tmp_path, recording):
    _skeleton(_frame(0), tmp_path, recording)
    _skeleton(_frame(1), tmp_path, recording)
    first, second = recording.cache_files
    assert first != second


def test_pvalues_match_a_fresh_run_after_other_data(tmp_path):
    """End-to-end sanity check; the cache-file tests above guard the key itself."""
    _skeleton(_frame(0), tmp_path)
    _, cached = _skeleton(_frame(1), tmp_path)
    _, fresh = _skeleton(_frame(1), tmp_path / "fresh")
    np.testing.assert_array_equal(cached, fresh)


def test_normalize_and_c_preset_are_part_of_the_key(tmp_path, recording):
    df = _frame(0)
    _skeleton(df, tmp_path, recording, normalize=True)
    _skeleton(df, tmp_path, recording, normalize=False)
    _skeleton(df, tmp_path, recording, c_preset="linear+sin")
    _skeleton(df, tmp_path, recording, include_C=False)
    assert len(set(recording.cache_files)) == 4


def test_the_same_data_reuses_its_cache_file(tmp_path, recording):
    _skeleton(_frame(0), tmp_path, recording)
    _skeleton(_frame(0).copy(), tmp_path, recording)
    first, second = recording.cache_files
    assert first == second
