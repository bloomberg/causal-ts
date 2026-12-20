# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""HAC (autocorrelation-robust) residual score test for one pair given ``Z``.

Shared maths for :class:`~causalts.ci_tests.parcorr_hac.ParCorrHAC`.

For scalar ``x``, ``y`` and conditioning matrix ``Z``: residualise both on
``[1, Z]`` (``ex``, ``ey``), form the score ``g_t = ex_t * ey_t`` and its
long-run variance ``Omega`` (Bartlett kernel, Andrews AR(1) plug-in
bandwidth), and test ``E[g] = 0`` with ``T = n gbar^2 / Omega``, scaled by
``resid_df / n`` and referred to ``F(1, resid_df)``, ``resid_df = n -
rank([1, Z]) - 1`` (a small-sample correction). ``meat="unrestricted"`` takes
``Omega`` from ``(ex - b ey) * ey`` instead (``b`` the OLS slope of ``ex`` on
``ey``), the Wald
form, which keeps growing with a strong dependence but is more liberal in
small samples.
"""

from typing import Optional, Tuple

import numpy as np
from scipy import stats

MIN_RESID_DF = 30


def residualize(A: np.ndarray, Z: Optional[np.ndarray]) -> Tuple[np.ndarray, int]:
    """Residuals of ``A`` on ``[1, Z]`` and the rank of ``[1, Z]``.

    ``Z`` is centred and scaled first (the same column space), so a column's
    offset or units do not change the rank or the residuals; a column constant
    up to rounding is dropped.
    """
    n = A.shape[0]
    if Z is None or Z.size == 0:
        Zi = np.ones((n, 1))
    else:
        Z = np.asarray(Z, dtype=float).reshape(n, -1)
        Zc = Z - Z.mean(axis=0)
        scale = np.sqrt((Zc**2).mean(axis=0))
        const = scale <= 64 * np.finfo(float).eps * np.abs(Z).max(axis=0)
        Zc = np.where(const, 0.0, Zc / np.where(const, 1.0, scale))
        Zi = np.column_stack([np.ones(n), Zc])
    beta, _, rank, _ = np.linalg.lstsq(Zi, A, rcond=None)
    return A - Zi @ beta, int(rank)


def andrews_bandwidth(g: np.ndarray) -> int:
    """Andrews (1991) AR(1) plug-in bandwidth for the Bartlett kernel.

    ``bw = 1.1447 (alpha(1) n)^(1/3)`` from an AR(1) fit of the centred score;
    capped at ``n / 4`` (at least 1).
    """
    n = len(g)
    x = g - g.mean()
    x0, x1 = x[:-1], x[1:]
    ss = float(x0 @ x0)
    if ss <= 0:
        return 1
    rho = float(np.clip((x0 @ x1) / ss, -0.97, 0.97))
    s2 = float(np.mean((x1 - rho * x0) ** 2))
    num = 4 * rho**2 * s2**2 / ((1 - rho) ** 6 * (1 + rho) ** 2)
    den = s2**2 / (1 - rho) ** 4
    if den <= 0:
        return 1
    bw = 1.1447 * (num / den * n) ** (1.0 / 3.0)
    return int(min(max(1, np.ceil(bw)), n // 4))


def long_run_var(g: np.ndarray, bw: int) -> float:
    """Bartlett-kernel long-run variance of the centred series ``g``."""
    n = len(g)
    x = g - g.mean()
    om = float(x @ x) / n
    for h in range(1, bw):
        om += 2.0 * (1.0 - h / bw) * float(x[h:] @ x[:-h]) / n
    return om


def hac_pvalue(
    x: np.ndarray,
    y: np.ndarray,
    Z: Optional[np.ndarray] = None,
    *,
    meat: str = "restricted",
    bandwidth: Optional[int] = None,
    min_resid_df: int = MIN_RESID_DF,
) -> Tuple[float, float, int]:
    """``(p_value, partial_correlation, resid_df)`` of ``x _|_ y | Z``.

    ``p_value`` is 1 (with ``pcor = 0``) when ``[1, Z]`` explains ``x`` or
    ``y`` up to rounding (nothing is left to test; as ``parcorr``), 0 for
    an exact linear relation (``|pcor| = 1``), and NaN when ``resid_df <
    min_resid_df`` or the long-run variance is otherwise not positive.
    """
    if meat not in ("restricted", "unrestricted"):
        raise ValueError(f"meat must be 'restricted' or 'unrestricted', got {meat!r}")
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    # centred (the intercept absorbs the mean), so the checks below are
    # relative to the variation, not to an offset
    xc, yc = x - x.mean(), y - y.mean()
    ex, rank_z = residualize(xc, Z)
    ey, _ = residualize(yc, Z)
    resid_df = n - rank_z - 1
    denom = np.sqrt((ex @ ex) * (ey @ ey))
    pcor = float(np.clip((ex @ ey) / denom, -1.0, 1.0)) if denom > 0 else 0.0
    # x or y constant, or explained by [1, Z], up to rounding: whatever noise
    # lstsq leaves behind, there is nothing to test (relative checks,
    # BLAS-independent)
    tol = (64 * np.finfo(float).eps) ** 2

    def _degenerate(v, vc, e):
        return vc @ vc <= tol * (v @ v) or e @ e <= tol * (vc @ vc)

    if resid_df >= 1 and (_degenerate(x, xc, ex) or _degenerate(y, yc, ey)):
        return 1.0, 0.0, resid_df
    if resid_df < max(min_resid_df, 1):
        return np.nan, pcor, resid_df
    if denom > 0 and abs(abs(pcor) - 1.0) <= 1e-12:
        return 0.0, pcor, resid_df  # exact linear relation: the meat can be 0
    g = ex * ey
    gm = g
    if meat == "unrestricted":
        b = float(ex @ ey) / float(ey @ ey) if ey @ ey > 0 else 0.0
        gm = (ex - b * ey) * ey
    bw = int(bandwidth) if bandwidth else andrews_bandwidth(gm)
    om = long_run_var(gm, bw)
    if not om > 1e-300:
        return np.nan, pcor, resid_df
    t = n * float(g.mean()) ** 2 / om * resid_df / n
    return float(stats.f.sf(t, 1, resid_df)), pcor, resid_df


def t_test_pvalue(pcor: float, df: int) -> float:
    """Two-sided p-value of the classic partial-correlation t-test."""
    if df < 1 or not np.isfinite(pcor):
        return np.nan
    if abs(abs(pcor) - 1.0) <= 1e-12:
        return 0.0
    t = pcor * np.sqrt(df / max(1.0 - pcor**2, 1e-300))
    return float(2.0 * stats.t.sf(abs(t), df))
