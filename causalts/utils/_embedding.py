# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Block-aware lag embedding.

Discovery in this package time-embeds a frame with
``pd.concat([df.shift(i) for i in lags], axis=1)``. That is correct for one
contiguous series and wrong the moment several series are pooled by row
concatenation: the first ``max(lags)`` rows of every block after the first are
built from the tail of the preceding block, so each boundary fabricates rows
that mix two different time series.

:func:`build_lagged_array` takes an optional ``block_id`` and shifts *within*
blocks instead, dropping the leading rows of each block exactly as the
single-block path drops the leading rows of the frame.
"""

from __future__ import annotations

import numbers
import warnings

import numpy as np
import pandas as pd


def block_run_ids(block_id) -> pd.Series:
    """Map block labels to contiguous-run ids.

    Grouping on the raw labels would merge two separate visits to the same
    block into one group, and shifting would then reach across the gap between
    them. Runs are what matter for time semantics, so a label that reappears
    later becomes a new run.

    Parameters
    ----------
    block_id : array-like of shape (T,)
        Block label per row, in time order within each block.

    Returns
    -------
    pd.Series of int, shape (T,)
        Run id, starting at 0, increasing every time the label changes.
    """
    labels = pd.Series(np.asarray(block_id)).reset_index(drop=True)
    return (labels != labels.shift()).cumsum() - 1


_DAY_NS = 86_400 * 10**9

_NOT_INCREASING = (
    "the time index must be increasing: a descending or repeated index "
    "would be read as forward time; sort it (df.sort_index()) first"
)


def lag_window_ok(runs: np.ndarray, max_lag: int) -> np.ndarray:
    """Rows from ``max_lag`` on whose whole lag window lies in one run.

    Aligned with ``arr[max_lag:]``. Empty when the frame is no longer than
    ``max_lag``.
    """
    if max_lag < 0:
        raise ValueError(f"max_lag must be >= 0, got {max_lag}")
    runs = np.asarray(runs)
    if max_lag >= len(runs):
        return np.zeros(0, dtype=bool)
    return runs[max_lag:] == runs[: len(runs) - max_lag]


def _runs_from(gaps) -> np.ndarray:
    return np.concatenate([[0], np.cumsum(gaps)]).astype(int)


def _calendar_offset(idx: pd.DatetimeIndex):
    """The calendar step ``idx`` follows, or None (see contiguous_run_ids)."""
    if idx.freq is not None:
        return idx.freq
    if len(idx) >= 3:
        try:
            inferred = pd.infer_freq(idx)
        except (TypeError, ValueError):
            inferred = None
        if inferred is not None:
            return pd.tseries.frequencies.to_offset(inferred)
    # Anchored calendars that a missing period hides from infer_freq.
    midnight = (idx == idx.normalize()).all()
    if midnight:
        for test, offset in (
            (idx.is_year_end, pd.offsets.YearEnd(1)),
            (idx.is_quarter_end, pd.offsets.QuarterEnd(1)),
            (idx.is_month_end, pd.offsets.MonthEnd(1)),
            (idx.is_year_start, pd.offsets.YearBegin(1)),
            (idx.is_quarter_start, pd.offsets.QuarterBegin(1)),
            (idx.is_month_start, pd.offsets.MonthBegin(1)),
        ):
            # A month-end series is also quarter-end only if every date is.
            if test.all() and len(idx) >= 2:
                steps = np.diff(idx.asi8)
                if (steps > 0).all() and pd.Series(idx[1:] - idx[:-1]).min() > (
                    pd.Timedelta("25D")
                ):
                    return offset
        if (idx.dayofweek < 5).all():
            steps = pd.Series(idx[1:] - idx[:-1])
            positive = steps[steps > pd.Timedelta(0)]
            if len(positive) and positive.mode().iloc[0] == pd.Timedelta("1D"):
                return pd.offsets.BDay(1)
    return None


# A step longer than this many cadences is an outage; clock jitter around the
# cadence is not. 1.5 flags a single missed sample (2 cadences) while
# absorbing timing drift of up to half a step.
_GAP_FACTOR = 1.5


def _step_gaps(steps) -> np.ndarray:
    """Gap flags from consecutive index steps (positive = forward).

    The cadence is the median forward step: robust to jitter, where every
    step differs and a modal step would be the smallest, and to gaps as long
    as fewer than half the steps are gaps. A backward step (a seam between
    segments) or one longer than ``_GAP_FACTOR`` cadences is a gap.
    """
    steps = np.asarray(steps, dtype=float)
    cadence = float(np.median(steps[steps > 0]))
    return (steps <= 0) | (steps > _GAP_FACTOR * cadence)


def _datetime_gaps(idx: pd.DatetimeIndex) -> np.ndarray:
    """Gap flags between consecutive rows of one reading of the index."""
    offset = _calendar_offset(idx)
    if offset is not None:
        try:
            return np.asarray(idx[1:] != idx[:-1] + offset)
        except (TypeError, ValueError):
            pass
    return _step_gaps(np.diff(idx.asi8))


def _datetime_runs(index: pd.DatetimeIndex) -> np.ndarray:
    """:func:`contiguous_run_ids` for a datetime index (see there)."""
    deltas = np.diff(index.asi8)
    if (deltas == 0).any() or not (deltas > 0).any():
        raise ValueError(_NOT_INCREASING)
    candidates = [_datetime_gaps(index)]
    if index.tz is not None and np.median(deltas[deltas > 0]) < _DAY_NS:
        # Sub-daily: UTC is the physical clock and has no DST artefacts (the
        # spring hour is skipped, the autumn hour repeated, only on the wall).
        # Taking the wall reading when it shows fewer gaps would bridge a real
        # outage that happens to sit on the repeated autumn hour.
        return _runs_from(candidates[0])
    if index.tz is not None:
        wall = index.tz_localize(None)
        wall_deltas = np.diff(wall.asi8)
        if not (wall_deltas == 0).any() and (wall_deltas > 0).any():
            candidates.append(_datetime_gaps(wall))
    # Daily or longer: UTC sees 23/25 h steps across a DST change, which can
    # break a calendar reading; the regular reading is the one with fewer gaps.
    return _runs_from(min(candidates, key=lambda g: int(np.sum(g))))


def contiguous_run_ids(index) -> np.ndarray:
    """Run ids for rows whose index may not be consecutive in time.

    A new run starts at every gap. A :class:`~pandas.DatetimeIndex` follows
    its calendar: its own ``freq`` (or the one :func:`pandas.infer_freq` finds)
    when there is one, so business-day data is one run across weekends;
    weekday-only daily data with no inferable ``freq`` (because of a gap) is
    read as business days, so only missing weekdays, holidays included, are
    gaps. A tz-aware index with a sub-daily cadence is compared in UTC, the
    physical clock, so a DST change is not a gap and an outage on the
    repeated autumn hour is; a daily or longer one is compared in wall-clock
    time (or UTC, whichever is regular), so a 23/25 h day is not a gap.
    Otherwise, as for a
    :class:`~pandas.TimedeltaIndex`, the cadence is the median forward step
    and a gap is a step longer than 1.5 cadences (an outage: one missed sample
    is two cadences), so a jittered or drifting clock is not broken up. A
    numeric index is read the same way (cadence 1 for positions, 0.1 for a
    clock in tenths of a second). Irregular-by-design sampling, where steps
    routinely exceed 1.5 times the median, has gaps everywhere; a warning
    says so when more than a quarter of the steps are gaps.
    An index that cannot be read as numbers (strings, say) makes no
    contiguity claim and is one run. A numeric or datetime index whose regular
    step is not positive, or that repeats a value, raises: it would otherwise
    be read as forward time. A single backward jump (a seam between
    resampled segments) is a gap like any other. Same rule as stage 1 applies to
    the observational block, so both stages agree on where the gaps are.

    Parameters
    ----------
    index : array-like or pandas.Index of length T

    Returns
    -------
    np.ndarray of int, shape (T,)
        Starting at 0 and incrementing at every gap; all zeros when the rows
        are consecutive.
    """
    n = len(index)
    if n < 2:
        return np.zeros(n, dtype=int)
    if isinstance(index, pd.DatetimeIndex):
        return _warn_if_fragmented(_datetime_runs(index))
    if isinstance(index, pd.TimedeltaIndex):
        deltas = np.diff(index.asi8)
        if (deltas == 0).any() or not (deltas > 0).any():
            raise ValueError(_NOT_INCREASING)
        gaps = _step_gaps(deltas)
    else:
        try:
            values = np.asarray(index, dtype=float)
        except (TypeError, ValueError):
            return np.zeros(n, dtype=int)
        if not np.isfinite(values).all():
            # A NaN index position says nothing about where it sits in time.
            raise ValueError("the time index has non-finite values")
        steps = np.diff(values)
        # Cadence-aware like the datetime branch, so a float clock in seconds
        # or an integer index with a stride is one run, an outage is a gap,
        # and a backward jump (a seam between segments) is a gap rather than
        # an error.
        if (steps == 0).any() or not (steps > 0).any():
            raise ValueError(_NOT_INCREASING)
        gaps = _step_gaps(steps)
    return _warn_if_fragmented(_runs_from(gaps))


def _warn_if_fragmented(runs: np.ndarray) -> np.ndarray:
    n_gaps = int(runs[-1]) if len(runs) else 0
    if len(runs) > 8 and n_gaps > (len(runs) - 1) / 4:
        warnings.warn(
            f"{n_gaps} of {len(runs) - 1} index steps are gaps (longer than "
            f"{_GAP_FACTOR} times the median step, or backward): the index "
            "looks irregular by design, and lag embedding drops rows at every "
            "gap. Resample to a regular grid, or state the segments "
            "explicitly with block_id.",
            UserWarning,
            stacklevel=3,
        )
    return runs


def build_lagged_array(
    df: pd.DataFrame,
    lags,
    n_drop: int,
    block_id=None,
) -> np.ndarray:
    """Lag-embed ``df``, never letting an embedded row span two blocks.

    Parameters
    ----------
    df : DataFrame (T, d)
        Frame to embed. Any context/C columns must already be appended.
    lags : sequence of int
        Lags to stack, in the order the caller wants the columns. Typically
        ``range(num_lags + 1)``, i.e. lag 0 first.
    n_drop : int
        Leading rows to discard for sample alignment. Applied to the whole
        frame when ``block_id`` is None, and to *each block* otherwise.
    block_id : array-like of shape (T,), optional
        Block label per row. When None the result is identical to the
        single-series path, so this argument is safe to thread everywhere.

    Returns
    -------
    np.ndarray of shape (T_eff, d * len(lags))
    """
    lags = list(lags)
    if not lags:
        raise ValueError("lags must contain at least one lag")
    if any(isinstance(i, bool) or not isinstance(i, numbers.Integral) for i in lags):
        raise ValueError(f"lags must be integers, got {lags}")
    # A negative lag shifts the series backwards: column t would hold t+|lag|,
    # silently handing every downstream test the future.
    if min(lags) < 0:
        raise ValueError(f"lags must be non-negative, got {lags}")
    if (
        isinstance(n_drop, bool)
        or not isinstance(n_drop, numbers.Integral)
        or n_drop < 0
    ):
        # iloc[-k:] would keep only the last k rows instead of dropping any.
        raise ValueError(f"n_drop must be a non-negative integer, got {n_drop!r}")

    if block_id is None:
        data_lagged = pd.concat([df.shift(i) for i in lags], axis=1)
        return data_lagged.iloc[n_drop:].values

    frame = df.reset_index(drop=True)
    runs = block_run_ids(block_id)
    if len(runs) != len(frame):
        raise ValueError(
            f"block_id has length {len(runs)}, expected {len(frame)} to match df"
        )

    grouped = frame.groupby(runs, sort=False)
    # shift(0) on a groupby is not an identity in every pandas version, and it
    # would needlessly copy; take lag 0 straight from the frame.
    pieces = [frame if i == 0 else grouped.shift(i) for i in lags]
    data_lagged = pd.concat(pieces, axis=1)

    # Drop the leading n_drop rows of every block, mirroring what the
    # single-block path does to the head of the frame.
    within_block_pos = runs.groupby(runs, sort=False).cumcount()
    keep = (within_block_pos >= n_drop).values

    # A run with at most n_drop rows contributes nothing after this drop and
    # just disappears — a caller who only checked the raw block sizes has no
    # way to tell an intervention with zero usable rows from one that was
    # never lag-embedded at all. Surfacing this here, once, is cheaper than
    # every caller re-deriving it from run lengths and n_drop.
    run_sizes = runs.value_counts()
    survivors = set(runs[keep].unique().tolist())
    emptied = sorted(r for r in run_sizes.index if r not in survivors)
    if emptied:
        warnings.warn(
            f"{len(emptied)} block run(s) had <= n_drop={n_drop} rows and "
            f"contributed zero rows to the embedding: run sizes "
            f"{[int(run_sizes[r]) for r in emptied]}.",
            UserWarning,
            stacklevel=2,
        )
    return data_lagged.loc[keep].values
