# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for block-aware lag embedding."""

import warnings

import numpy as np
import pandas as pd
import pytest

from causalts.utils._embedding import block_run_ids, build_lagged_array


def _frame(T, d=2, start=0.0):
    return pd.DataFrame(
        {
            f"X{j}": np.arange(start + j * 100, start + j * 100 + T, dtype=float)
            for j in range(d)
        }
    )


def test_no_block_matches_legacy_embedding():
    """block_id=None must reproduce the original pd.concat/shift path exactly."""
    df = _frame(20, d=3)
    lags = list(range(3))
    n_drop = 2 * max(lags)

    legacy = pd.concat([df.shift(i) for i in lags], axis=1).iloc[n_drop:].values
    got = build_lagged_array(df, lags, n_drop, block_id=None)

    np.testing.assert_array_equal(got, legacy)


def test_block_path_never_mixes_blocks():
    """No embedded row may combine values from two different blocks."""
    # Block A values are 0..9, block B values are 1000..1009 — disjoint ranges,
    # so a straddling row is detectable by range alone.
    a = pd.DataFrame({"X0": np.arange(10, dtype=float)})
    b = pd.DataFrame({"X0": np.arange(1000, 1010, dtype=float)})
    df = pd.concat([a, b], ignore_index=True)
    block_id = np.array([0] * 10 + [1] * 10)

    lags = [0, 1, 2]
    # n_drop >= max(lags) is what callers use in practice; it clears the
    # per-block NaN head, leaving only fully-populated rows.
    out = build_lagged_array(df, lags, n_drop=max(lags), block_id=block_id)

    assert not np.isnan(out).any()
    for row in out:
        small = (row < 500).sum()
        assert small in (0, len(row)), f"row spans two blocks: {row}"


def test_ndrop_zero_leaves_nan_head_per_block():
    """Contract match with the legacy path: n_drop governs dropping, not the shift.

    With n_drop=0 the single-series path leaves NaNs at the head of the frame;
    the block path leaves them at the head of *each block*.
    """
    df = pd.DataFrame({"X0": np.arange(8, dtype=float)})
    block_id = np.array([0] * 4 + [1] * 4)

    out = build_lagged_array(df, [0, 1], n_drop=0, block_id=block_id)

    assert out.shape[0] == 8
    # Lag-1 column is NaN exactly at the first row of each block.
    assert np.isnan(out[:, 1]).tolist() == [
        True,
        False,
        False,
        False,
        True,
        False,
        False,
        False,
    ]


def test_block_path_drops_n_drop_per_block():
    df = _frame(30)
    block_id = np.array([0] * 15 + [1] * 15)
    lags = list(range(3))
    n_drop = 2 * max(lags)  # 4

    out = build_lagged_array(df, lags, n_drop, block_id=block_id)

    # Each block loses n_drop rows; nothing else is dropped.
    assert out.shape[0] == (15 - n_drop) * 2
    assert out.shape[1] == df.shape[1] * len(lags)


def test_single_block_equals_no_block():
    """A block_id that is constant must behave like the no-block path."""
    df = _frame(25, d=2)
    lags = list(range(4))
    n_drop = 2 * max(lags)

    plain = build_lagged_array(df, lags, n_drop, block_id=None)
    one_block = build_lagged_array(df, lags, n_drop, block_id=np.zeros(25, dtype=int))

    np.testing.assert_array_equal(one_block, plain)


def test_repeated_labels_are_separate_runs():
    """Label 0 appearing twice must not be shifted across the intervening block."""
    labels = np.array([0, 0, 0, 1, 1, 1, 0, 0, 0])
    runs = block_run_ids(labels)
    assert list(runs) == [0, 0, 0, 1, 1, 1, 2, 2, 2]

    df = pd.DataFrame({"X0": np.arange(9, dtype=float)})
    out = build_lagged_array(df, [0, 1], n_drop=1, block_id=labels)
    # 1 row dropped per run → 9 - 3 = 6 rows, and each surviving row's lag-1
    # value is its immediate predecessor *within the same run*. Row 6 (value 6)
    # must not pick up value 5, which belongs to the previous run.
    assert out.shape[0] == 6
    np.testing.assert_array_equal(out[:, 1], out[:, 0] - 1)
    assert 6.0 not in out[:, 0], "first row of run 2 should have been dropped"


def test_length_mismatch_raises():
    df = _frame(10)
    with pytest.raises(ValueError, match="block_id has length"):
        build_lagged_array(df, [0, 1], 0, block_id=np.zeros(9, dtype=int))


def test_warns_when_a_run_contributes_zero_rows():
    """A run no longer than n_drop vanishes silently otherwise.

    Review finding: a caller who only checks raw block sizes cannot tell an
    intervention that yielded zero usable (post-lag) rows from one that was
    never embedded at all. Confirmed against pre-fix code: no warning was
    raised even though the 5-row run was fully consumed by n_drop=5.
    """
    df = pd.DataFrame({"X0": np.arange(20, dtype=float)})
    block_id = np.array([0] * 5 + [1] * 15)

    with pytest.warns(UserWarning, match="contributed zero rows"):
        out = build_lagged_array(df, [0, 1, 2, 3, 4], n_drop=5, block_id=block_id)
    assert out.shape[0] == 10  # only run 1's 15 - 5 = 10 rows survive


def test_no_warning_when_every_run_survives():
    df = pd.DataFrame({"X0": np.arange(20, dtype=float)})
    block_id = np.array([0] * 10 + [1] * 10)

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        build_lagged_array(df, [0, 1], n_drop=1, block_id=block_id)


def test_business_days_are_one_run_and_holidays_are_gaps():
    from causalts.utils._embedding import contiguous_run_ids

    b = pd.bdate_range("2024-01-01", periods=30)
    assert contiguous_run_ids(b).max() == 0  # weekends are not gaps
    assert contiguous_run_ids(b.delete(10)).max() == 1  # a holiday is
    ns = pd.DatetimeIndex(b.astype("datetime64[ns]")).delete([10, 20])
    assert contiguous_run_ids(ns).max() == 2


def test_dst_changes_are_not_gaps():
    from causalts.utils._embedding import contiguous_run_ids

    daily = pd.date_range("2024-03-01", periods=60, freq="D", tz="America/New_York")
    assert contiguous_run_ids(daily).max() == 0
    hourly = pd.date_range("2024-11-02", periods=72, freq="h", tz="America/New_York")
    assert contiguous_run_ids(hourly).max() == 0
    assert contiguous_run_ids(hourly.delete([30, 31])).max() == 1


@pytest.mark.parametrize("which", [0, 1])
def test_an_outage_on_the_repeated_autumn_hour_is_a_gap(which):
    """Hourly New York data across fall-back with one of the two 01:00 rows
    missing: the wall clock looks regular, but a physical hour is gone."""
    from causalts.utils._embedding import contiguous_run_ids

    idx = pd.date_range("2024-11-02 20:00", periods=12, freq="h", tz="America/New_York")
    repeated = [i for i in range(len(idx)) if idx[i].hour == 1]
    assert len(repeated) == 2
    assert contiguous_run_ids(idx.delete(repeated[which])).max() == 1


@pytest.mark.parametrize(
    "index, expected",
    [
        (pd.date_range("2024-03-09", periods=72, freq="h", tz="America/New_York"), 0),
        (
            pd.date_range(
                "2024-11-02", periods=200, freq="30min", tz="America/New_York"
            ),
            0,
        ),
        (pd.date_range("2024-01-31", periods=8, freq="ME").delete(3), 1),
        (pd.date_range("2020-03-31", periods=10, freq="QE").delete(4), 1),
        (pd.DatetimeIndex(["2024-01-02", "2024-01-03", "2024-01-01"]), 1),
        (pd.to_datetime([0, 60, 120.000001, 180.000001, 240.000002], unit="s"), 0),
    ],
    ids=[
        "spring-hourly",
        "fall-30min",
        "month-end",
        "quarter-end",
        "backward-seam",
        "jitter",
    ],
)
def test_calendar_runs(index, expected):
    from causalts.utils._embedding import contiguous_run_ids

    assert contiguous_run_ids(pd.DatetimeIndex(index)).max() == expected


def test_a_jittered_clock_is_one_run_and_an_outage_is_a_gap():
    from causalts.utils._embedding import contiguous_run_ids

    rng = np.random.default_rng(0)
    base = pd.date_range("2024-03-01", periods=500, freq="15min")
    jit = pd.DatetimeIndex(base + pd.to_timedelta(rng.uniform(-30, 30, 500), "s"))
    assert contiguous_run_ids(jit).max() == 0
    assert contiguous_run_ids(jit.delete([100, 300])).max() == 2


def test_irregular_by_design_sampling_warns():
    from causalts.utils._embedding import contiguous_run_ids

    rng = np.random.default_rng(0)
    steps = np.cumsum(rng.exponential(900, 500))
    idx = pd.DatetimeIndex(pd.Timestamp("2024-01-01") + pd.to_timedelta(steps, "s"))
    with pytest.warns(UserWarning, match="irregular by design"):
        contiguous_run_ids(idx)


@pytest.mark.parametrize("block_id", [None, [0, 0, 1, 1]])
@pytest.mark.parametrize(
    "lags, n_drop, match",
    [
        ([-1, 0], 0, "non-negative"),  # a negative lag reads the future
        ([0, 1], -1, "n_drop"),  # iloc[-1:] would keep only the last row
        ([], 0, "at least one lag"),
        ([0, 1.5], 0, "integers"),
    ],
)
def test_build_lagged_array_rejects_invalid_lags(block_id, lags, n_drop, match):
    frame = pd.DataFrame({"X": [0.0, 1.0, 2.0, 3.0]})
    with pytest.raises(ValueError, match=match):
        build_lagged_array(frame, lags, n_drop=n_drop, block_id=block_id)
