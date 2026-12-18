# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Regime detection strategies."""

from __future__ import annotations

from typing import Protocol

import numpy as np
import pandas as pd

#: Label for a row that carries no regime because its indicator is missing.
#: ``run_regime_discovery`` ignores labels outside ``[0, n_regimes)`` and
#: reports how many rows it ignored. Other callers of ``assign`` must skip
#: labels below 0 themselves.
REGIME_UNASSIGNED = -1

_INT32 = np.iinfo(np.int32)


def normalize_regime_labels(values) -> np.ndarray:
    """Normalize regime labels to ``int32``, mapping missing values to
    ``REGIME_UNASSIGNED``.

    A missing indicator cannot be assigned a regime: ``np.digitize`` sorts
    NaN above every threshold, and casting NaN to ``int32`` yields an
    undefined integer (``INT_MIN`` on some platforms, ``0`` on others), so
    both detectors used to answer silently and platform-dependently. Rows
    with a missing value become ``REGIME_UNASSIGNED`` instead.

    Non-missing values must be whole numbers inside the ``int32`` range.
    A fractional label such as ``1.5`` means the column is not a regime
    label, so it raises ``ValueError`` instead of being truncated, and so
    do an infinite value and an out-of-range one.
    """
    try:
        arr = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"regime labels must be numeric: {exc}") from exc
    missing = np.isnan(arr)
    out = np.full(arr.shape, REGIME_UNASSIGNED, dtype=np.int32)
    observed = arr[~missing]
    if observed.size == 0:
        return out
    if not np.isfinite(observed).all():
        raise ValueError("regime labels must be finite: found an infinite value")
    fractional = observed != np.floor(observed)
    if fractional.any():
        raise ValueError(
            f"regime labels must be whole numbers, got {float(observed[fractional][0])!r}"
        )
    out_of_range = (observed < _INT32.min) | (observed > _INT32.max)
    if out_of_range.any():
        raise ValueError(
            f"regime label {float(observed[out_of_range][0])!r} is outside the int32 range"
        )
    out[~missing] = observed.astype(np.int32)
    return out


class RegimeDetector(Protocol):
    """Protocol for regime assignment strategies."""

    def assign(self, df: pd.DataFrame) -> np.ndarray:
        """Return int array of length T with labels in [0, n_regimes).

        Rows whose indicator is missing carry ``REGIME_UNASSIGNED`` (-1)
        instead of a made-up regime.
        """
        ...


class QuantileRegimeDetector:
    """Assign regimes by quantile thresholds of a summary statistic.

    Rows whose indicator is missing get ``REGIME_UNASSIGNED`` (-1) instead
    of the regime that ``np.digitize`` would give a NaN (the top one).

    Parameters
    ----------
    n_regimes : int, default 3
        Number of regimes; the thresholds are the ``1/n_regimes, ...,
        (n_regimes-1)/n_regimes`` quantiles of the indicator.
    columns : list of int or str, optional
        Columns of ``df`` the indicator is computed from (default: all).
    stat : {"mean", "max", "sum"}, default "mean"
        Row-wise statistic of those columns used as the indicator.
    """

    def __init__(
        self,
        n_regimes: int = 3,
        columns: list[int | str] | None = None,
        stat: str = "mean",
    ):
        self.n_regimes = n_regimes
        self.columns = columns
        self.stat = stat

    def assign(self, df: pd.DataFrame) -> np.ndarray:
        if self.columns is not None:
            sub = df[self.columns]
        else:
            sub = df

        if self.stat == "mean":
            indicator = sub.mean(axis=1)
        elif self.stat == "max":
            indicator = sub.max(axis=1)
        elif self.stat == "sum":
            # min_count keeps an all-missing row missing instead of 0.0.
            indicator = sub.sum(axis=1, min_count=1)
        else:
            raise ValueError(f"Unknown stat: {self.stat!r}")

        values = np.asarray(indicator, dtype=np.float64)
        missing = np.isnan(values)
        labels = np.full(values.shape, REGIME_UNASSIGNED, dtype=np.int32)
        observed = values[~missing]
        if observed.size == 0:
            return labels  # nothing to threshold on: every row stays unassigned
        thresholds = np.nanquantile(
            observed, np.linspace(0, 1, self.n_regimes + 1)[1:-1]
        )
        labels[~missing] = np.digitize(observed, thresholds).astype(np.int32)
        return labels


class ColumnRegimeDetector:
    """Assign regimes from an explicit indicator array or column name.

    Missing values become ``REGIME_UNASSIGNED`` (-1); fractional, infinite
    and out-of-``int32`` values raise ``ValueError`` instead of being cast.

    Parameters
    ----------
    indicator : numpy.ndarray or str
        Regime label per row, or the name of the column of ``df`` that holds
        them. Labels are used as given: they are not remapped or checked
        against ``n_regimes``.
    n_regimes : int or None
        Stored for reference only; :meth:`assign` does not use it. The number
        of regimes discovery fits comes from ``RegimeConfig(n_regimes=...)``,
        and ``run_regime_discovery`` warns about (and ignores) labels outside
        ``[0, n_regimes)``.
    """

    def __init__(self, indicator: np.ndarray | str, n_regimes: int | None = None):
        self._indicator = indicator
        self._n_regimes = n_regimes

    def assign(self, df: pd.DataFrame) -> np.ndarray:
        if isinstance(self._indicator, str):
            values = df[self._indicator].values
        else:
            values = self._indicator
        return normalize_regime_labels(values)


class SeasonalRegimeDetector:
    """Assign regimes based on calendar season or month grouping.

    Parameters
    ----------
    grouping : {"season", "month", "quarter"}, default "season"
        ``"season"`` gives labels 0-3 (Dec-Feb, Mar-May, Jun-Aug, Sep-Nov),
        ``"quarter"`` 0-3 and ``"month"`` 0-11. ``df`` needs a
        ``DatetimeIndex``.
    """

    _SEASON_MAP = {
        12: 0,
        1: 0,
        2: 0,
        3: 1,
        4: 1,
        5: 1,
        6: 2,
        7: 2,
        8: 2,
        9: 3,
        10: 3,
        11: 3,
    }

    def __init__(self, grouping: str = "season"):
        self.grouping = grouping

    def assign(self, df: pd.DataFrame) -> np.ndarray:
        if not isinstance(df.index, pd.DatetimeIndex):
            raise ValueError("SeasonalRegimeDetector requires DatetimeIndex")

        if self.grouping == "season":
            return np.array(
                [self._SEASON_MAP[m] for m in df.index.month], dtype=np.int32
            )
        elif self.grouping == "month":
            return (df.index.month.values - 1).astype(np.int32)
        elif self.grouping == "quarter":
            return (df.index.quarter.values - 1).astype(np.int32)
        else:
            raise ValueError(f"Unknown grouping: {self.grouping!r}")


class ChangePointRegimeDetector:
    """Detect regimes via rolling statistic changepoints.

    The indicator is the row-wise mean, across columns, of a rolling statistic
    of each column, cut at its quantiles as in :class:`QuantileRegimeDetector`.
    Missing indicator values are back-filled, including interior gaps (a block
    of all-NaN rows takes the label of the next defined row); rows after the
    last defined value get the top regime. This detector therefore never
    returns ``REGIME_UNASSIGNED``.

    Parameters
    ----------
    n_regimes : int, default 3
        Number of regimes.
    window : int, default 50
        Rolling window length in rows (``min_periods`` is ``window // 2``).
    stat : {"variance", "mean"}, default "variance"
        Rolling statistic.
    """

    def __init__(
        self,
        n_regimes: int = 3,
        window: int = 50,
        stat: str = "variance",
    ):
        self.n_regimes = n_regimes
        self.window = window
        self.stat = stat

    def assign(self, df: pd.DataFrame) -> np.ndarray:
        if self.stat == "variance":
            rolling = df.rolling(self.window, min_periods=self.window // 2).var()
            indicator = rolling.mean(axis=1).bfill()
        elif self.stat == "mean":
            rolling = df.rolling(self.window, min_periods=self.window // 2).mean()
            indicator = rolling.mean(axis=1).bfill()
        else:
            raise ValueError(f"Unknown stat: {self.stat!r}")

        thresholds = np.nanquantile(
            indicator, np.linspace(0, 1, self.n_regimes + 1)[1:-1]
        )
        return np.digitize(indicator, thresholds).astype(np.int32)
