# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

import numpy as np


def _rss_rank(y, X):
    """Residual sum of squares, rank and fitted values of the OLS fit of y on X."""
    coef, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
    fitted = X @ coef
    resid = y - fitted
    return float(resid @ resid), int(rank), fitted


def _reset_pvalue(x, y, y_lag1):
    """Ramsey RESET p-value (``power=3``, F form) for ``y ~ 1 + x + y_lag1``.

    Same p-value as ``statsmodels``' ``linear_reset(model, power=3,
    use_f=True)`` on that fit, without its per-call overhead. NaN when the
    test has no degrees of freedom or the fit fails.
    """
    from scipy.stats import f as f_dist

    X0 = np.column_stack([np.ones_like(y), x, y_lag1])
    try:
        rss0, rank0, fitted = _rss_rank(y, X0)
        # Powers of the standardised fit span the same space (with the
        # constant and the fit itself) as the raw powers; better conditioned.
        sd = fitted.std()
        f = (fitted - fitted.mean()) / sd if sd > 0 else fitted - fitted.mean()
        rss1, rank1, _ = _rss_rank(y, np.column_stack([X0, f**2, f**3]))
    except (np.linalg.LinAlgError, ValueError):
        return np.nan
    df_num, df_den = rank1 - rank0, len(y) - rank1
    if df_num <= 0 or df_den <= 0 or rss1 <= 0:
        return np.nan
    stat = max(rss0 - rss1, 0.0) / df_num / (rss1 / df_den)
    return float(f_dist.sf(stat, df_num, df_den))


def _normal_scores(X):
    """Column-wise rank-based normal scores (ties get their average rank)."""
    from scipy.stats import norm, rankdata

    n = X.shape[0]
    return norm.ppf((rankdata(X, axis=0) - 0.5) / n)


def _poly_pvalues(data, max_lag, pairs, control_lag=None):
    """Polynomial test of each pair given the full linear past.

    For target ``Y_j(t)`` the null model is linear in a constant, ``t``,
    ``t**2`` and every variable at lags ``1..Lc`` (``Lc`` is the larger of
    ``max_lag`` and ``control_lag``, fewer when the rows cannot afford it). For a linear (structural) VAR of order ``<= Lc``
    with a quadratic trend and noise independent of the past, the mean of
    ``Y_j(t)`` given the past is linear in the past, so a lagged regressor's
    square and cube add nothing whatever the noise distribution. For each
    pair ``X_i(t-lag) -> Y_j(t)``, ``lag`` in ``1..max_lag``, the test adds
    ``s**2`` and ``s**3``, where ``s`` is the rank-based normal score of
    ``X_i(t-lag)`` (bounded, so a heavy tail cannot dominate the fit). Lags
    above ``Lc`` (when short or wide data forces ``Lc`` below ``max_lag``) are
    not tested, so every tested lag is itself a control. Rows with a missing
    value anywhere in the design are dropped.

    Lag 0 is not tested: the null does not hold there. A linear
    contemporaneous link ``X_a = b*X_b + e`` with non-Gaussian noise makes
    the reverse mean, of ``X_b`` given ``X_a``, curved (the asymmetry LiNGAM
    uses), so the test would reject on linear data.

    Returns ``({(i, j, lag): p}, n_rows, control_lags)``; an empty dict when
    ``max_lag`` is 0 or there are too few complete rows for the design.
    """

    T, N = data.shape
    L = int(max_lag)
    if L < 1:
        return {}, 0, 0
    lc = max(L, int(control_lag) if control_lag is not None else L)
    # Short series: give back control lags beyond max_lag before giving up.
    while lc > L and T - lc < 20:
        lc -= 1
    start = lc
    n_all = T - start
    if n_all < 20:
        return {}, 0, 0
    # Keep at least ~half the rows as residual degrees of freedom.
    while lc > 1 and 3 + N * lc > n_all / 2:
        lc -= 1
    if 3 + N * lc > n_all / 2:
        return {}, 0, 0

    rows = slice(start, T)
    lagged = {lag: data[start - lag : T - lag] for lag in range(0, start + 1)}
    ok = np.ones(n_all, dtype=bool)
    for block in lagged.values():
        ok &= np.isfinite(block).all(axis=1)
    n = int(ok.sum())
    # Dropping incomplete rows can leave too few for lc control lags; use
    # fewer (lags above lc are then neither controlled nor tested) before
    # giving up.
    while lc > 1 and 3 + N * lc > n / 2:
        lc -= 1
    if n < 20 or 3 + N * lc > n / 2:
        return {}, n, lc

    t = np.linspace(-1.0, 1.0, n_all)[ok]
    P = np.column_stack(
        [np.ones(n), t, t * t] + [lagged[lag][ok] for lag in range(1, lc + 1)]
    )
    # Orthonormal basis of the controls' span (SVD of the column-scaled design,
    # so a constant or duplicated column is dropped whatever the units).
    norms = np.linalg.norm(P, axis=0)
    U, sv, _ = np.linalg.svd(P / np.where(norms > 0, norms, 1.0), full_matrices=False)
    Q = U[:, sv > 1e-10 * sv.max()]
    k0 = Q.shape[1]

    def resid(M):
        return M - Q @ (Q.T @ M)

    Y = resid(data[rows][ok])
    wanted = np.zeros((N, N), dtype=bool)
    for i, j in pairs:
        if i != j:
            wanted[i, j] = True

    hq = np.einsum("ij,ij->i", Q, Q)  # leverage of the controls
    out = {}
    for lag in range(1, min(L, lc) + 1):
        X = lagged[lag][ok]
        S = _normal_scores(X)
        S2, S3 = resid(S * S), resid(S * S * S)
        for i in range(N):
            targets = np.flatnonzero(wanted[i])
            if targets.size == 0:
                continue
            res = _added_columns_pvalues(
                Y[:, targets],
                [S2[:, i], S3[:, i]],
                [S[:, i] ** 2, S[:, i] ** 3],
                hq,
                n - k0,
            )
            for j, p in zip(targets, res):
                out[(i, int(j), lag)] = p
    return out, n, lc


def _added_columns_pvalues(Y, cols, raw, hq, df_resid):
    """p-values for adding ``cols`` to the controls, for each column of ``Y``.

    ``Y`` and ``cols`` are already residualised on the controls (leverage
    ``hq``, ``df_resid`` residual degrees of freedom). Each p-value is the larger
    of the classical F-test and an HC3 Wald test (MacKinnon-White), so a pair
    counts as nonlinear only when both reject: the F-test over-rejects when
    the noise variance moves with the regressor (GARCH-type noise); HC3 over-
    rejects at small T. NaN when nothing can be tested.
    """
    from scipy.stats import f as f_dist

    nan = [np.nan] * Y.shape[1]
    h = hq.copy()
    # Drop columns the controls already span (x**2 == x for a 0/1 column).
    keep = [
        c / np.linalg.norm(r - r.mean())
        for c, r in zip(cols, raw)
        if np.linalg.norm(c) > 1e-8 * max(np.linalg.norm(r - r.mean()), 1e-300)
    ]
    if len(keep) == 2 and np.linalg.matrix_rank(np.column_stack(keep), tol=1e-8) < 2:
        keep = keep[:1]
    if not keep:
        return nan
    Z = np.column_stack(keep)
    q = Z.shape[1]
    df_den = df_resid - q
    if df_den <= 0:
        return nan
    G = Z.T @ Z
    Ginv = np.linalg.pinv(G)
    B = Ginv @ (Z.T @ Y)  # q x targets
    E = Y - Z @ B
    h = np.clip(h + np.einsum("ij,jk,ik->i", Z, Ginv, Z), 0.0, 1.0 - 1e-8)
    out = []
    for j in range(Y.shape[1]):
        b, e = B[:, j], E[:, j]
        rss1 = float(e @ e)
        if rss1 <= 0:
            out.append(np.nan)
            continue
        f_stat = float(b @ G @ b) / q / (rss1 / df_den)
        u = (e / (1.0 - h)) ** 2
        V = Ginv @ ((Z * u[:, None]).T @ Z) @ Ginv
        try:
            hc_stat = float(b @ np.linalg.solve(V, b)) / q
        except np.linalg.LinAlgError:
            out.append(np.nan)
            continue
        p_f = f_dist.sf(max(f_stat, 0.0), q, df_den)
        p_hc = f_dist.sf(max(hc_stat, 0.0), q, df_den)
        out.append(float(max(p_f, p_hc)))
    return out


def _simes(pvalues):
    """Simes' global p-value ``min_k m * p_(k) / k`` (NaN when there are none).

    Rejecting at ``alpha`` is the same as Benjamini-Hochberg at level
    ``alpha`` making at least one discovery.
    """
    p = np.sort(np.asarray([v for v in pvalues if np.isfinite(v)], dtype=float))
    m = len(p)
    if m == 0:
        return np.nan
    return float(min(1.0, np.min(p * m / np.arange(1, m + 1))))


def check_linearity(
    data, alpha=0.05, max_lag=1, pairs=None, global_alpha=0.01, control_lag=5
):
    """Test pairwise linearity: per-pair RESET plus a global polynomial test.

    Guides CI test selection by checking whether relationships are linear.
    Each directed pair ``X_i(t-lag) -> Y_j(t)``, ``lag`` in ``0..max_lag``,
    gets RESET; lagged pairs (``lag >= 1``) also get a polynomial test.

    - The polynomial test adds the square and cube of the (rank-based normal
      score of) ``X_i(t-lag)`` to a linear model of ``Y_j(t)`` on the whole
      past (every variable at lags ``1..control_lag``, a constant and a
      quadratic time trend). For a linear VAR of order ``<= control_lag``
      (with or without contemporaneous links) and noise independent of the
      past, that null holds exactly for every lagged pair. It holds only when
      the controls cover the process order: with non-Gaussian noise the mean
      of an omitted older lag given the controlled ones is curved, and the
      test can reject on linear data (raise ``control_lag`` above the default
      5 for longer processes). Where it holds, so the test stays close
      to calibrated on autocorrelated, trending, unit-root and (less so)
      heavy-tailed linear data, where a bivariate fit would not. Lag 0 is
      left out: with non-Gaussian noise, a linear contemporaneous link makes
      the reverse regression curved, and the test would reject on linear
      data. So nonlinearity acting only at lag 0 goes unnoticed when nothing
      at later lags carries it (e.g. serially independent data). A pair's p-value is the larger of the classical F-test and an
      HC3 heteroskedasticity-robust Wald test, so both must reject: the
      F-test over-rejects when the noise variance moves with the past
      (GARCH-type volatility clustering), HC3 over-rejects at small T. The
      price is some power at small T. ``global_pvalue`` combines all
      its pair p-values with Simes' method; ``any_nonlinear`` (``global_pvalue
      < global_alpha``) notices a single strong nonlinear link while keeping
      the chance of a false alarm across all pairs near ``global_alpha``.
    - Ramsey's RESET on the fit of ``Y_j(t)`` on ``X_i(t-lag)`` and
      ``Y_j(t-1)``: it adds powers of the fitted value. The ``Y_j(t-1)``
      control absorbs the autocorrelation inherent in any time series, which
      the test would otherwise misread as nonlinearity. RESET has little power
      when the linear part of a link is nearly flat (``cos`` of a symmetric
      input): the fitted value then carries almost none of the curvature. Its
      bivariate fit also rejects often on linear data with trends, unit roots
      or non-Gaussian noise. ``fraction_nonlinear`` is the share of pairs it
      rejects.

    ``is_nonlinear`` is ``any_nonlinear`` when the polynomial test ran, and
    otherwise (``max_lag=0``, too few complete rows for its design, or no lagged
    pair with a p-value, as when every cause is binary or constant) falls
    back to ``fraction_nonlinear > 0.2``. On simulated data (50 seeds per
    setting), as run by :func:`~causalts.inspection.inspect_df` (lags 1..3
    tested, 5 controlled), the polynomial rule flagged at most 6% of the runs
    in any of 83 linear settings (Gaussian, heavy-tailed, trending, unit-root
    and GARCH noise, VAR orders up to 5; the fraction rule flagged up to
    100%), and caught a single ``1.2*cos`` link at lag 2 in a six-variable
    system in 48% of runs at T=200 and in every run from T=500 (the fraction
    rule: 2%, 10%).

    Parameters
    ----------
    data : numpy.ndarray or pandas.DataFrame
        Array of shape (T, N) with T observations and N variables.
    alpha : float, optional
        Per-pair significance level for RESET (default 0.05).
    max_lag : int, optional
        Lags ``0..max_lag`` are tested (default 1; 0 tests only
        contemporaneous pairs, by RESET alone).
        :func:`~causalts.inspection.inspect_df` passes its suggested max lag,
        capped at 3.
    pairs : list of tuple, optional
        List of (i, j) tuples specifying which directed pairs to test.
        Default: all ordered pairs (i, j) where i != j.
    global_alpha : float, optional
        Level of the global polynomial test (default 0.01).
    control_lag : int, optional
        Past lags the polynomial test controls for (every variable at lags
        ``1..control_lag``); default 5, and never fewer than ``max_lag``.
        Raise it when the process order may be longer.
        :func:`~causalts.inspection.inspect_df` passes 5, or its max lag when
        larger, while testing at most 3 lags.

    Returns
    -------
    dict
        Dict with keys:

        - results: list of dicts with x, y, lag, reset_pvalue, is_nonlinear
          (RESET rejects at alpha) and poly_pvalue (NaN at lag 0 and when the
          polynomial test did not run for the pair)
        - fraction_nonlinear: fraction of RESET tests rejecting linearity,
          among those that gave a p-value (rows with a missing value are
          dropped per test); 0.0 when none did, so check n_tested
        - n_tested: number of RESET tests that gave a p-value
        - control_lag: past lags the polynomial test controlled for, after
          any reduction for short or wide data (0 when it did not run); lags
          above it were not tested
        - global_pvalue: Simes' combination of the finite poly_pvalue values
          (NaN when there are none: ``max_lag=0`` or too few complete rows)
        - any_nonlinear: ``global_pvalue < global_alpha``
        - is_nonlinear: the recommendation: any_nonlinear, or
          ``fraction_nonlinear > 0.2`` when the polynomial test did not run
        - strongest: the result row with the smallest poly_pvalue when
          any_nonlinear holds, otherwise None
        - summary: human-readable recommendation string
    """
    if hasattr(data, "values"):
        data = data.values
    data = np.asarray(data, dtype=np.float64)
    T, N = data.shape

    if pairs is None:
        pairs = [(i, j) for i in range(N) for j in range(N) if i != j]

    lags = list(range(0, max_lag + 1))
    results = []

    for i, j in pairs:
        for lag in lags:
            # Align X_i(t-lag) with Y_j(t), always keeping Y_j(t-1) as a control.
            # Using t=1..T-lag so that Y_j(t-1) is always available.
            start = max(lag, 1)
            if T - start < 10:  # too few rows; also avoids misaligned slices
                continue
            x = data[start - lag : T - lag, i]  # X_i(t-lag), t = start..T-1
            y = data[start:, j]  # Y_j(t),     t = start..T-1
            y_lag1 = data[start - 1 : T - 1, j]  # Y_j(t-1),   t = start..T-1

            # Drop rows with a missing value; OLS on them gives a NaN p-value.
            ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(y_lag1)
            x, y, y_lag1 = x[ok], y[ok], y_lag1[ok]
            if len(x) < 10:
                continue

            pval = _reset_pvalue(x, y, y_lag1)
            results.append(
                {
                    "x": i,
                    "y": j,
                    "lag": lag,
                    "reset_pvalue": pval,
                    "is_nonlinear": bool(pval < alpha) if np.isfinite(pval) else False,
                }
            )

    poly, _, control_used = _poly_pvalues(data, max_lag, pairs, control_lag)
    poly_ran = bool(poly)
    for r in results:
        r["poly_pvalue"] = poly.pop((r["x"], r["y"], r["lag"]), np.nan)
    for (i, j, lag), p in sorted(poly.items()):  # pairs RESET could not run on
        results.append(
            {
                "x": i,
                "y": j,
                "lag": lag,
                "reset_pvalue": np.nan,
                "is_nonlinear": False,
                "poly_pvalue": p,
            }
        )

    # A test that still failed (p is NaN) is untested, not linear: leave it out
    # of the denominator so it cannot dilute the fraction towards zero.
    n_nonlinear = sum(r["is_nonlinear"] for r in results)
    n_total = sum(np.isfinite(r["reset_pvalue"]) for r in results)
    fraction = n_nonlinear / n_total if n_total > 0 else 0.0

    finite = [r for r in results if np.isfinite(r["poly_pvalue"])]
    global_p = _simes([r["poly_pvalue"] for r in finite])
    any_nonlinear = bool(np.isfinite(global_p) and global_p < global_alpha)
    # Name a pair only when the global test rejects: on linear data the
    # smallest p-value is noise, not a nonlinear link.
    strongest = min(finite, key=lambda r: r["poly_pvalue"]) if any_nonlinear else None
    is_nonlinear = any_nonlinear if finite else bool(fraction > 0.2)

    consider = (
        "Consider a nonlinear CI test (raft; rcot if the dependence may act "
        "through the variance)."
    )
    if n_total == 0 and not finite:
        summary = (
            "Linearity could not be tested: no RESET test gave a p-value (too "
            "few columns or complete rows, or singular regressions)."
        )
    elif any_nonlinear:
        summary = (
            f"At least one pair is nonlinear after correcting for the "
            f"{len(finite)} polynomial tests (Simes p={global_p:.2g}; strongest: "
            f"column {strongest['x']} at lag {strongest['lag']} -> column "
            f"{strongest['y']}). {consider}"
        )
    elif finite:
        summary = (
            f"No pair is significantly nonlinear after correcting for the "
            f"{len(finite)} polynomial tests (Simes p={global_p:.2g}); parcorr "
            f"should work well."
        )
        if n_nonlinear > 0:
            summary += (
                f" RESET rejects in {n_nonlinear}/{n_total} pairs, which on "
                f"trending, unit-root or non-Gaussian data is often not "
                f"nonlinearity."
            )
    elif fraction > 0.2:
        summary = (
            f"{n_nonlinear}/{n_total} pairs show significant nonlinearity "
            f"(alpha={alpha}; the polynomial test did not run: max_lag=0, too "
            f"few complete rows, or only binary or constant causes). "
            f"{consider}"
        )
    elif n_nonlinear > 0:
        summary = (
            f"{n_nonlinear}/{n_total} pairs show significant nonlinearity "
            f"(alpha={alpha}). Mostly linear — parcorr likely sufficient, "
            f"but check flagged pairs."
        )
    else:
        summary = "No significant nonlinearity detected. " "parcorr should work well."

    return {
        "results": results,
        "control_lag": int(control_used) if poly_ran else 0,
        "fraction_nonlinear": fraction,
        "n_tested": int(n_total),
        "global_pvalue": global_p,
        "any_nonlinear": any_nonlinear,
        "is_nonlinear": is_nonlinear,
        "strongest": strongest,
        "summary": summary,
    }
