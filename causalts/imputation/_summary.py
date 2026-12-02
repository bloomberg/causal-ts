# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Summaries of multiply-imputed copies: point fill and pointwise MI range."""

import warnings
from typing import NamedTuple

import numpy as np
import pandas as pd


class MIBands(NamedTuple):
    """Result of :func:`mi_bands`: ``(fill, lower, upper)`` DataFrames."""

    fill: pd.DataFrame
    lower: pd.DataFrame
    upper: pd.DataFrame


def mi_bands(copies, q=(0.05, 0.95), observed=None):
    """Point fill and pointwise MI range from imputed copies.

    Parameters
    ----------
    copies : list of pandas.DataFrame
        Completed copies of one frame, as returned by
        :func:`~causalts.imputation.mi_impute` (same index and columns).
    q : tuple of two floats, default (0.05, 0.95)
        Lower and upper quantile of the range, ``0 <= q[0] < q[1] <= 1``.
    observed : pandas.DataFrame, optional
        The frame with gaps the copies were drawn from (same shape, index and
        columns), a float array of the same shape with NaN at the gaps, or a
        boolean mask with ``True`` at observed cells (other dtypes raise). Its observed cells are returned exactly, with zero
        width; ``ValueError`` if the copies differ at a cell it marks observed
        (a 0/1 float mask or an already completed frame, for example). Without it, a cell equal in every copy is treated as observed,
        which can misclassify a rounded or discrete imputed cell.

    Returns
    -------
    MIBands
        ``(fill, lower, upper)``. ``fill`` is the mean over copies, ``lower``
        and ``upper`` the ``q`` quantiles per cell, at plotting position
        ``q (m + 1)`` among the ``m`` sorted copies (``method="weibull"``).
        An observed cell (see ``observed``) is returned exactly in all
        three, so its range has zero width.

    Notes
    -----
    The range is the spread of the posterior predictive draws of each
    missing cell, one cell at a time (not a joint band over a gap), and is
    conditional on the imputation model: a pointwise MI range, not a
    confidence or coverage interval. A new draw
    from the same distribution falls below the ``k``-th of ``m`` sorted
    copies with probability ``k / (m + 1)``, so the plotting position
    ``q (m + 1)`` makes the expected coverage nominal when the model is
    right (the default ``numpy`` interpolation would give about 87% for a
    90% band from 50 copies). Positions outside ``[1, m]`` are clamped to the
    smallest or largest copy, so few copies cannot reach a wide band: with
    ``m`` copies the widest is ``[min, max]``, coverage ``(m-1)/(m+1)``
    (82% for ``m=10``); a ``UserWarning`` says so when ``q`` is not
    attainable with the given ``m``. Use ``m >= 20`` for a 5-95% range. The fill is a
    single deterministic completion: it understates variability, so use it
    for display, and the copies themselves (``impute="mi"``) for inference.
    """
    if len(copies) < 2:
        raise ValueError(f"mi_bands needs at least 2 copies, got {len(copies)}")
    lo_q, hi_q = (float(v) for v in q)
    if not 0.0 <= lo_q < hi_q <= 1.0:
        raise ValueError(f"mi_bands: need 0 <= q[0] < q[1] <= 1, got {q!r}")
    first = copies[0]
    for c in copies[1:]:
        if c.shape != first.shape or not (
            c.index.equals(first.index) and c.columns.equals(first.columns)
        ):
            raise ValueError("mi_bands: copies must share shape, index and columns")
    A = np.stack([c.to_numpy(dtype=float) for c in copies])
    if not np.isfinite(A).all():
        raise ValueError("mi_bands: copies must be finite (no NaN or inf)")
    m = len(copies)
    if lo_q * (m + 1) < 1 or hi_q * (m + 1) > m:
        warnings.warn(
            f"mi_bands: the quantiles {q!r} are not attainable with {m} copies "
            f"(plotting positions outside [1, {m}]); the range is clamped to the "
            f"smallest / largest copy, expected coverage at most "
            f"{(m - 1) / (m + 1):.0%}. Draw more copies (m >= 20 for 5-95%).",
            UserWarning,
            stacklevel=2,
        )
    fill = A.mean(axis=0)
    lower, upper = np.quantile(A, [lo_q, hi_q], axis=0, method="weibull")
    if observed is None:
        same = (A == A[0]).all(axis=0)
    else:
        if isinstance(observed, pd.DataFrame):
            if observed.shape != first.shape or not (
                observed.index.equals(first.index)
                and observed.columns.equals(first.columns)
            ):
                raise ValueError(
                    "mi_bands: observed must share shape, index and columns "
                    "with the copies"
                )
            if all(pd.api.types.is_bool_dtype(t) for t in observed.dtypes):
                # a boolean mask, numpy or pandas nullable ("boolean" -> object
                # via to_numpy(), which pd.isna would read as all observed)
                if observed.isna().any().any():
                    raise ValueError("mi_bands: a boolean observed mask has NA")
                same = observed.to_numpy(dtype=bool)
            else:
                same = ~pd.isna(observed).to_numpy()
        else:
            arr = np.asarray(observed)
            if arr.dtype == bool:
                same = arr
            elif np.issubdtype(arr.dtype, np.floating):
                same = ~np.isnan(arr)
            else:
                raise ValueError(
                    "mi_bands: observed must be a DataFrame, a float array with "
                    f"NaN gaps, or a boolean mask, got dtype {arr.dtype}"
                )
            if same.shape != first.shape:
                raise ValueError(
                    f"mi_bands: observed mask shape {same.shape} != {first.shape}"
                )
        if not (A[:, same] == A[0][same]).all():
            raise ValueError(
                "mi_bands: the copies differ at cells `observed` marks as observed; "
                "pass the frame with NaN gaps or a boolean mask (True = observed), "
                "not a 0/1 float mask or a completed frame"
            )
    for arr in (fill, lower, upper):
        arr[same] = A[0][same]

    def frame(a):
        return pd.DataFrame(a, index=first.index, columns=first.columns)

    return MIBands(frame(fill), frame(lower), frame(upper))
