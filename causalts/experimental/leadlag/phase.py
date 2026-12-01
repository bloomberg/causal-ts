# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Phase-indexed lead-lag table: the lag can depend on the season (experimental)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .core import _int_arg

__all__ = ["PhaseLagTable", "phase_lag_table"]


@dataclass
class PhaseLagTable:
    """Association of the cause at each phase with the effect ``lag`` steps later.

    ``corr[s, k]`` is the correlation, over cycles, between the cause at phase ``s`` and
    the effect ``k + min_lag`` steps later (target phase ``(s + k + min_lag) % period``).

    The null shifts the whole effect series circularly by a whole number of cycles
    (at least ``min_shift`` from either end), the same shift for every cell, and
    recomputes the full table. That keeps each series' persistence, the seasonal
    alignment and the dependence between neighbouring cells; it assumes the
    cause-effect association, not each series, is what the shift breaks, so remove
    trends first. Only complete cycles are used (an incomplete final cycle is
    dropped; ``n_used`` and ``n_dropped`` count the samples), so a shift keeps every
    sample's phase. ``pvalue`` is the per-cell
    two-sided p-value under that null and ``pvalue_fwer`` a family-wise adjusted
    p-value over all finite cells (single-step max of the Fisher ``z`` statistic
    ``|atanh(corr)| sqrt(n - 3)`` across cells, so cells with fewer cycles are not
    favoured); it adjusts under the global shift null and is not an exact
    randomization p-value, because shifts near the observed alignment are excluded: read single cells as findings with
    ``pvalue_fwer`` (``qvalue``, Benjamini-Hochberg over ``pvalue``, is reported too,
    but the cells are strongly dependent). With ``C`` cycles there are at most
    ``C - 2 * min_shift + 1`` distinct shifts (``n_null``), so the smallest
    attainable p-value is ``1 / (n_null + 1)``. Pass ``corr`` and ``pvalue_fwer``
    to :func:`causalts.plotting.phase_links_from_table` (with ``min_lag == 0``) and
    :func:`causalts.plotting.plot_phase_links`.
    """

    corr: np.ndarray
    pvalue: np.ndarray
    lags: np.ndarray
    period: int
    n_cycles: np.ndarray
    qvalue: np.ndarray | None = None
    pvalue_fwer: np.ndarray | None = None
    n_null: int = 0
    n_used: int = 0
    n_dropped: int = 0

    def best(self) -> list[tuple[int, int, int, float, float]]:
        """Per source phase: ``(source, target, lag, corr, pvalue)`` of the largest ``|corr|``."""
        out = []
        for s in range(self.period):
            row = np.abs(self.corr[s])
            if not np.isfinite(row).any():
                continue
            k = int(np.nanargmax(row))
            lag = int(self.lags[k])
            out.append(
                (s, (s + lag) % self.period, lag, self.corr[s, k], self.pvalue[s, k])
            )
        return out


def _fisher_z(corr, n):
    """``|atanh(r)| sqrt(n - 3)`` per cell, 0 where the correlation is undefined."""
    r = np.clip(np.where(np.isfinite(corr), corr, 0.0), -0.999999, 0.999999)
    return np.abs(np.arctanh(r)) * np.sqrt(np.maximum(n - 3, 1))


def _grid(x, y, phase, lags, period, T):
    """Correlation table and cycle counts for one alignment of ``y``."""
    corr = np.full((period, len(lags)), np.nan)
    n_cyc = np.zeros((period, len(lags)), dtype=int)
    for s in range(period):
        idx = np.flatnonzero(phase == s)
        for j, k in enumerate(lags):
            t = idx[idx + k < T]
            if len(t) < 4:
                continue
            a, b = x[t], y[t + k]
            if a.std() == 0 or b.std() == 0:
                continue
            corr[s, j], n_cyc[s, j] = np.corrcoef(a, b)[0, 1], len(t)
    return corr, n_cyc


def phase_lag_table(
    cause,
    effect,
    period: int = 12,
    max_lag: int = 12,
    min_lag: int = 0,
    phase0: int = 0,
    n_perm: int = 999,
    seed: int = 0,
    min_shift: int = 2,
) -> PhaseLagTable:
    """Correlation of the cause at each phase with the effect at each later lag.

    A smooth-in-time lag path (:func:`lag_instability`) cannot express a lag that is
    gated by the calendar, for example a cause in any month from January to June whose
    effect always lands in June. This table estimates one association per (source
    phase, lag) across cycles, so a season-dependent lag shows up directly. Remove the
    seasonal cycle first (for example monthly anomalies); otherwise the shared cycle
    dominates every cell.

    Parameters
    ----------
    cause, effect : array-like, shape (T,)
        Equally spaced series without missing values.
    period : int
        Steps per cycle (12 for monthly data).
    max_lag, min_lag : int
        Lag range in steps.
    phase0 : int
        Phase of the first sample (0 = January for monthly data starting in January).
    n_perm : int
        Upper bound on the circular shifts used for the null (all distinct shifts
        when fewer exist; 0 skips the null and leaves the p-values NaN).
    seed : int
        Random seed (used only when ``n_perm`` is below the number of shifts).
    min_shift : int
        Smallest shift in whole cycles, so persistence across neighbouring cycles
        does not leak into the null.
    """
    x = np.asarray(cause, dtype=float)
    y = np.asarray(effect, dtype=float)
    if x.shape != y.shape or x.ndim != 1:
        raise ValueError("cause and effect must be 1-D arrays of the same length")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("cause and effect must not contain NaN or Inf")
    period = _int_arg("period", period, 2)
    min_lag = _int_arg("min_lag", min_lag, 0)
    max_lag = _int_arg("max_lag", max_lag, min_lag)
    phase0 = _int_arg("phase0", phase0, 0)
    if phase0 >= period:
        raise ValueError(f"phase0 must be below period ({period}), got {phase0}")
    n_perm = _int_arg("n_perm", n_perm, 0)
    min_shift = _int_arg("min_shift", min_shift, 1)
    seed = _int_arg("seed", seed, 0)
    T = (len(x) // period) * period  # complete cycles only, so shifts keep phase
    if T < 2 * period:
        raise ValueError(f"need at least two complete cycles of {period} samples")
    if max_lag > T - 4 * period:
        raise ValueError(
            f"max_lag={max_lag} leaves fewer than 4 cycles per cell; use a smaller lag"
        )
    n_dropped = len(x) - T
    x, y = x[:T], y[:T]
    lags = np.arange(min_lag, max_lag + 1)
    phase = (np.arange(T) + phase0) % period
    corr, n_cyc = _grid(x, y, phase, lags, period, T)
    pval = np.full_like(corr, np.nan)
    pfw = np.full_like(corr, np.nan)
    n_cycles = T // period
    shifts = np.arange(min_shift, n_cycles - min_shift + 1)
    if n_perm and shifts.size:
        if n_perm < shifts.size:
            rng = np.random.default_rng(seed)
            shifts = np.sort(rng.choice(shifts, n_perm, replace=False))
        ok = np.isfinite(corr)
        n_null = shifts.size if ok.any() else 0
        exceed = np.zeros(corr.shape)
        exceed_max = np.zeros(corr.shape)
        z_obs = _fisher_z(corr, n_cyc)
        for m in shifts if ok.any() else []:
            null, n_null_cyc = _grid(
                x, np.roll(y, int(m) * period), phase, lags, period, T
            )
            a = np.abs(np.where(np.isfinite(null), null, 0.0))
            exceed += a >= np.abs(corr) - 1e-12
            z = _fisher_z(null, n_null_cyc)
            exceed_max += z[ok].max() >= z_obs - 1e-12
        if n_null:
            pval[ok] = ((1 + exceed) / (n_null + 1))[ok]
            pfw[ok] = ((1 + exceed_max) / (n_null + 1))[ok]
    else:
        n_null = 0
    qval = np.full_like(pval, np.nan)
    ok = np.isfinite(pval)
    if ok.any():  # Benjamini-Hochberg adjusted p-values (inline: scipy >= 1.10)
        p = pval[ok]
        m = p.size
        order = np.argsort(p)
        adj = p[order] * m / np.arange(1, m + 1)
        adj = np.minimum.accumulate(adj[::-1])[::-1]
        q = np.empty(m)
        q[order] = np.minimum(adj, 1.0)
        qval[ok] = q
    return PhaseLagTable(
        corr=corr,
        pvalue=pval,
        lags=lags,
        period=period,
        n_cycles=n_cyc,
        qvalue=qval,
        pvalue_fwer=pfw,
        n_null=n_null,
        n_used=T,
        n_dropped=n_dropped,
    )
