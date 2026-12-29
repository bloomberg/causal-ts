# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Vectorized lag selection for CEDAR.

Lag importance scores (``compute_lag_importance``), three methods for their
significance (``compute_lag_pvalues``):
1. Asymptotic t-test (fast, no permutation, ~200x faster than permutation)
2. Circular shift permutation (proper for AR data, preserves autocorrelation)
3. Random permutation (legacy)
then lag selection (``select_lags``, ``select_all_significant_lags``) with
BH-FDR correction across all (cause, effect, lag) hypotheses.

All functions operate on numpy arrays.
"""

from __future__ import annotations

import warnings

import numpy as np
from scipy.stats import t as t_dist

from .._warnings import external_stacklevel
from ..utils import _dcor as dcor

try:
    from joblib import Parallel, delayed

    _HAS_JOBLIB = True
except ImportError:
    _HAS_JOBLIB = False


# ---------------------------------------------------------------------------
# Importance scores
# ---------------------------------------------------------------------------


def _dcor_pair_unbiased(source_col: np.ndarray, target_col: np.ndarray) -> float:
    """Unbiased squared distance correlation (U-centering, Székely & Rizzo 2014).

    Returns the unbiased R_U^2, which can be negative under independence
    (centered at 0 regardless of sample size).
    """
    return float(dcor.u_distance_correlation_sqr(source_col, target_col))


def _dcor_pair_biased(source_col: np.ndarray, target_col: np.ndarray) -> float:
    """Standard (biased) distance correlation."""
    return dcor.distance_correlation(source_col, target_col)


def _pearson_pair(source_col: np.ndarray, target_col: np.ndarray) -> float:
    """Absolute Pearson correlation between two 1-D arrays."""
    r = np.corrcoef(source_col, target_col)[0, 1]
    return abs(r) if np.isfinite(r) else 0.0


def _lasso_pair(
    sources: np.ndarray,
    target_col: np.ndarray,
    n_lags: int,
    unresolved: float = 0.0,
) -> np.ndarray:
    """Lag importance via LassoCV: fit all lags simultaneously as design matrix.

    The lag score of SyPI (Mastakouri et al., ICML 2021), which takes the lag
    with the maximum absolute Lasso coefficient (with no significance test;
    Cedar tests the lags with a resampling method). LassoCV with cv=5
    chooses lambda automatically.

    Parameters
    ----------
    sources : ndarray, shape (n_lags, effective_T)
        Pre-sliced source variable at each lag (lag indices 0..n_lags-1).
    target_col : ndarray, shape (effective_T,)
        Target variable aligned to the lag window.
    n_lags : int
        Number of lags.
    unresolved : float
        Score when there are too few complete rows or the fit fails: 0 for
        the importance, ``nan`` for a permutation draw (which then counts
        against the observed score).

    Returns
    -------
    ndarray, shape (n_lags,)
        Absolute Lasso coefficients as importance scores.
    """
    from sklearn.linear_model import LassoCV
    from sklearn.preprocessing import StandardScaler

    X = sources.T  # (effective_T, n_lags)
    y = target_col

    valid = ~np.isnan(y)
    for lag_idx in range(n_lags):
        valid &= ~np.isnan(sources[lag_idx])

    if valid.sum() < max(10, n_lags + 1):
        return np.full(n_lags, unresolved)

    X_v = StandardScaler().fit_transform(X[valid])
    y_v = y[valid]

    try:
        reg = LassoCV(cv=5, max_iter=5000, random_state=42).fit(X_v, y_v)
        return np.abs(reg.coef_)
    except Exception:
        return np.full(n_lags, unresolved)


def _compute_one_pair(
    sources: np.ndarray,
    target_col: np.ndarray,
    n_lags: int,
    method: str,
    unresolved: float = 0.0,
) -> np.ndarray:
    """Compute lag importance for one (cause, effect) pair across all lags.

    An unresolved (``nan``) dcor score, a lag with fewer than 10 complete
    rows, or a failed lasso fit becomes ``unresolved``: 0 for the importance
    (the lag is then untested), ``nan`` for a permutation draw (which then
    counts against the observed score).

    Parameters
    ----------
    sources : ndarray, shape (n_lags, effective_T)
        Pre-sliced source variable at each lag.
    target_col : ndarray, shape (effective_T,)
        Target variable (aligned to lag window).
    n_lags : int
        Number of lags.
    method : str or callable
        "dcor" (unbiased), "dcor_biased", "pearson", "lasso", or a callable
        ``metric(source, target) -> float`` applied to each lag.

    Returns
    -------
    ndarray, shape (n_lags,)
    """
    if callable(method):
        func = method
    elif method == "lasso":
        return _lasso_pair(sources, target_col, n_lags, unresolved)
    elif method == "dcor":
        func = _dcor_pair_unbiased
    elif method == "dcor_biased":
        func = _dcor_pair_biased
    elif method == "pearson":
        func = _pearson_pair
    else:
        raise ValueError(
            f"Unknown lag importance method: {method!r}. "
            f"Choose one of {LAG_METHODS} or a callable."
        )

    # A lag skipped for too few complete rows is unresolved too.
    scores = np.full(n_lags, unresolved)
    for lag in range(n_lags):
        src = sources[lag]
        valid = ~(np.isnan(src) | np.isnan(target_col))
        if valid.sum() < 10:
            continue
        score = func(src[valid], target_col[valid])
        if method in ("dcor", "dcor_biased") and not np.isfinite(score):
            score = unresolved
        scores[lag] = score
    return scores


def _residualize_targets(data: np.ndarray, max_lag: int) -> np.ndarray:
    """Residualize each variable X_j(t) on X_j(t-1) via OLS.

    Returns array of shape (T, d) with residuals for t = max_lag, ..., T-1.
    Used by compute_lag_importance with method="partial_dcor".
    """
    T, d = data.shape
    eff_T = T - max_lag
    resids = np.full((T, d), np.nan)
    target_t = data[max_lag:, :]
    target_tm1 = data[max_lag - 1 : T - 1, :]
    for j in range(d):
        y = target_t[:, j]
        yp = target_tm1[:, j]
        valid = ~np.isnan(y) & ~np.isnan(yp)
        if valid.sum() < 10:
            continue
        A = np.column_stack([np.ones(valid.sum()), yp[valid]])
        coef, *_ = np.linalg.lstsq(A, y[valid], rcond=None)
        r = np.full(eff_T, np.nan)
        r[valid] = y[valid] - A @ coef
        resids[max_lag:, j] = r
    return resids


def _compute_one_pair_partial_dcor(
    source_lags: np.ndarray,
    resid_target: np.ndarray,
    n_lags: int,
    unresolved: float = 0.0,
) -> np.ndarray:
    """Partial dcor lag importance: u_dcor(X_i(t-k), X_j(t) - β·X_j(t-1)).

    Removes X_j's own AR(1) contribution by OLS residualization, then
    measures nonlinear dependence via unbiased distance correlation.
    Does not condition on shorter lags of X_i, which avoids over-suppressing
    true lag-k signals when the source has strong AR.
    """
    # A lag skipped for too few complete rows is unresolved too.
    scores = np.full(n_lags, unresolved)
    for lag_idx in range(n_lags):
        x_test = source_lags[lag_idx]
        valid = ~np.isnan(x_test) & ~np.isnan(resid_target)
        if valid.sum() < 10:
            continue
        score = float(
            dcor.u_distance_correlation_sqr(x_test[valid], resid_target[valid])
        )
        scores[lag_idx] = score if np.isfinite(score) else unresolved
    return scores


# Named lag-importance methods of compute_lag_importance (it also takes a callable)
LAG_METHODS = ("partial_dcor", "dcor", "dcor_biased", "pearson", "lasso")
# Those whose scores have a fixed scale (dcor family in [-1, 1], |r| in [0, 1]).
_FIXED_SCALE = ("partial_dcor", "dcor", "dcor_biased", "pearson")


def compute_lag_importance(
    data: np.ndarray,
    max_lag: int,
    method: str = "dcor",
    include_lag0: bool = False,
    n_jobs: int = 1,
    target_col: int | None = None,
) -> np.ndarray:
    """Compute lag importance matrix for all variable pairs.

    Uses the unbiased U-centered squared distance correlation by default
    (``method="dcor"``; :class:`Cedar` passes its own ``lag_method``,
    ``"partial_dcor"`` by default), which is properly centered at 0 under
    independence regardless of sample size (no positive bias at small n).

    Parameters
    ----------
    data : ndarray, shape (T, d)
        Normalized time series data.
    max_lag : int
        Maximum lag to consider.
    method : str or callable
        "dcor" (default, unbiased U-centered squared dcor, can be negative),
        "dcor_biased" (biased dcor), "pearson" (absolute correlation),
        "partial_dcor" (unbiased squared dcor against the target's AR(1)
        OLS residual), "lasso" (absolute LassoCV coefficients per pair, the lag
        score of SyPI, Mastakouri et al. 2021), or a callable
        ``metric(source, target) -> float`` applied to each (pair, lag) on the
        NaN-free rows.
    include_lag0 : bool
        Whether to include contemporaneous effects (lag 0).
    n_jobs : int
        Number of parallel workers (threads, requires joblib). A callable
        ``method`` is then called from several threads, so it must be pure
        and thread-safe.
    target_col : int or None
        If set, compute only the 2d-1 pairs that involve this column as
        cause or effect. All other entries remain 0. Use with ``target_var``
        mode in :class:`Cedar` to cut Phase-0 cost from O(d²) to O(d).

    Returns
    -------
    ndarray, shape (d, d, max_lag+1)
        ``result[cause, effect, lag]`` = importance score.
        Lag 0 slot is zero unless ``include_lag0=True``, except its diagonal,
        which is always 1.0.
    """
    T, d = data.shape
    start_lag = 0 if include_lag0 else 1
    n_lags = max_lag + 1 - start_lag

    effective_T = T - max_lag
    if effective_T < 10:
        raise ValueError(
            f"Not enough samples after lagging: T={T}, max_lag={max_lag}, "
            f"effective_T={effective_T}. Need at least 10."
        )

    targets = data[max_lag:, :]  # (effective_T, d)
    sources = np.stack(
        [
            data[max_lag - (start_lag + i) : T - (start_lag + i), :]
            for i in range(n_lags)
        ],
        axis=0,
    )  # (n_lags, effective_T, d)

    result = np.zeros((d, d, max_lag + 1))

    if target_col is not None:
        # Only compute pairs where target_col is the effect (all c → target)
        # or where target_col is the cause (target → all e). The child-filter
        # in Cedar needs both directions to determine asymmetry.
        pairs = [(c, target_col) for c in range(d)] + [
            (target_col, e) for e in range(d) if e != target_col
        ]
    else:
        pairs = [(c, e) for c in range(d) for e in range(d)]

    if method == "partial_dcor":
        resid_matrix = _residualize_targets(data, max_lag)
        resid_eff = resid_matrix[max_lag:]  # (eff_T, d) aligned with targets
        if n_jobs != 1 and _HAS_JOBLIB:
            # Pairs are independent, so the scores do not depend on n_jobs.
            scores = Parallel(n_jobs=n_jobs, prefer="threads")(
                delayed(_compute_one_pair_partial_dcor)(
                    sources[:, :, c_idx], resid_eff[:, e_idx], n_lags
                )
                for c_idx, e_idx in pairs
            )
        else:
            scores = [
                _compute_one_pair_partial_dcor(
                    sources[:, :, c_idx], resid_eff[:, e_idx], n_lags
                )
                for c_idx, e_idx in pairs
            ]
        for (c_idx, e_idx), s in zip(pairs, scores):
            result[c_idx, e_idx, start_lag:] = s
    elif n_jobs != 1 and _HAS_JOBLIB:
        scores = Parallel(n_jobs=n_jobs, prefer="threads")(
            delayed(_compute_one_pair)(
                sources[:, :, c_idx], targets[:, e_idx], n_lags, method
            )
            for c_idx, e_idx in pairs
        )
        for idx, (c_idx, e_idx) in enumerate(pairs):
            result[c_idx, e_idx, start_lag:] = scores[idx]
    else:
        for c_idx, e_idx in pairs:
            result[c_idx, e_idx, start_lag:] = _compute_one_pair(
                sources[:, :, c_idx], targets[:, e_idx], n_lags, method
            )

    # Diagonal at lag 0 is trivially 1.0 for any correlation measure.
    np.fill_diagonal(result[:, :, 0], 1.0)

    return result


# ---------------------------------------------------------------------------
# Significance testing
# ---------------------------------------------------------------------------


# lag_method scores the "t_test" lag p-values have a null distribution for
# (a subset of LAG_METHODS; a new score without one stays out of this list).
# dcor_biased has no asymptotic null, and an OLS t-test is not a test of a
# Lasso coefficient: both need a resampling test.
T_TEST_LAG_METHODS = ("dcor", "partial_dcor", "pearson")


def compute_lag_pvalues(
    data: np.ndarray,
    lag_importance: np.ndarray,
    max_lag: int,
    method: str = "t_test",
    n_permutations: int = 200,
    seed: int = 42,
    include_lag0: bool = False,
    n_jobs: int = 1,
    target_col: int | None = None,
    lag_method=None,
) -> np.ndarray:
    """Compute p-values for lag importance scores.

    Parameters
    ----------
    data : ndarray, shape (T, d)
        Normalized data.
    lag_importance : ndarray, shape (d, d, max_lag+1)
        Observed importance scores.
    max_lag : int
        Maximum lag.
    method : str
        One of:

        - ``"t_test"`` — asymptotic test of the ``lag_method`` score, no
          permutation, ~200x faster. For ``"dcor"`` and ``"partial_dcor"`` the
          dcor t-test (Székely & Rizzo 2013) of the unbiased squared dcor,
          Student-t null, well-calibrated for n >= 20, slightly inflated FPR
          (~15%) for autocorrelated data. For ``"pearson"`` the two-sided
          t-test of the correlation. ``"dcor_biased"``, ``"lasso"`` and a
          callable ``lag_method`` have no asymptotic null: ``"t_test"``
          raises ``ValueError`` for them; use a resampling method.
        - ``"circular_shift"`` — circular shift permutation. Preserves
          autocorrelation within the target by shifting rather than
          shuffling. Properly calibrated FPR (~5%) for AR data.
        - ``"permutation"`` — standard random permutation (legacy).

        The permutation methods recompute the ``lag_method`` score on the
        shifted or permuted target (for ``"partial_dcor"`` the target's AR(1)
        residual) and compare it with ``lag_importance``. For ``"lasso"``
        each shuffle reruns the full LassoCV (5-fold, penalty chosen afresh)
        on all lags of the pair at once, so the null statistic is the
        observed one: ``n_permutations`` LassoCV fits per tested pair, far
        slower than the dcor scores (use ``n_jobs``).
    n_permutations : int
        Number of permutations (for "circular_shift" and "permutation").
    seed : int
        Random seed for reproducibility.
    include_lag0 : bool
        Whether lag 0 was included.
    n_jobs : int
        Parallel workers (threads, requires joblib) over the pairs of the
        permutation methods; the p-values do not depend on it. Unused by
        ``"t_test"`` (closed form) and by the legacy permutation tests run
        without ``lag_method``. A callable
        ``lag_method`` is then called from several threads, so it must be
        pure and thread-safe.
    target_col : int or None
        If set, only compute p-values for the 2d-1 pairs that involve this
        column. Must match the ``target_col`` passed to
        :func:`compute_lag_importance`.
    lag_method : str or callable, optional
        The ``method`` of :func:`compute_lag_importance` that produced
        ``lag_importance``; the p-values test that score. Pass it. The
        default ``None`` (deprecated, emits ``DeprecationWarning``) keeps the
        legacy behaviour: the permutation methods rank the biased dcor of
        the raw columns (``lag_importance`` only selects the lags to test),
        and ``"t_test"`` reads the score as the unbiased squared dcor (right
        only for ``"dcor"`` and ``"partial_dcor"`` scores).

    Returns
    -------
    ndarray, shape (d, d, max_lag+1)
        Raw (unadjusted) p-values. Entries where lag_importance <= 0, the
        self-pairs (cause == effect) and, with ``target_col``, the pairs not
        involving it are not tested and get p-value = 1.0.
    """
    if lag_method is None and method in (
        "t_test",
        "circular_shift",
        "permutation",
    ):
        warnings.warn(
            "compute_lag_pvalues without lag_method tests the lag scores as "
            "distance correlations, as in earlier releases (the t-test reads them as "
            "unbiased squared dcor, the permutation tests rank the columns' "
            "biased dcor); pass lag_method, the method given to "
            "compute_lag_importance, to test the score itself. The default "
            "will change.",
            DeprecationWarning,
            stacklevel=external_stacklevel(),
        )
        if method != "t_test":
            legacy = (
                _legacy_pvalues_circular_shift
                if method == "circular_shift"
                else _legacy_pvalues_random_permutation
            )
            return legacy(
                data,
                lag_importance,
                max_lag,
                n_permutations,
                seed,
                include_lag0,
                target_col,
            )
    if method == "t_test":
        return _pvalues_t_test(
            data, lag_importance, max_lag, include_lag0, target_col, lag_method
        )
    elif method in ("circular_shift", "permutation"):
        return _pvalues_permutation(
            data,
            lag_importance,
            max_lag,
            n_permutations,
            seed,
            include_lag0,
            target_col,
            lag_method,
            circular=method == "circular_shift",
            n_jobs=n_jobs,
        )
    raise ValueError(
        "method must be one of {'t_test', 'circular_shift', 'permutation'}, "
        f"got {method!r}"
    )


def _tested_pairs(d: int, target_col: int | None) -> list:
    """Off-diagonal (cause, effect) pairs, or those involving ``target_col``."""
    if target_col is not None:
        return [(c, target_col) for c in range(d) if c != target_col] + [
            (target_col, e) for e in range(d) if e != target_col
        ]
    return [(c, e) for c in range(d) for e in range(d) if c != e]


def _lagged_sources(data: np.ndarray, max_lag: int, start_lag: int) -> np.ndarray:
    """``(n_lags, T - max_lag, d)`` lagged copies, as compute_lag_importance."""
    T = data.shape[0]
    return np.stack(
        [data[max_lag - lag : T - lag, :] for lag in range(start_lag, max_lag + 1)],
        axis=0,
    )


def _dcor_t_pvalue(r_u_sq: float, n: int) -> float:
    """dcor t-test (Székely & Rizzo 2013) of the unbiased squared dcor.

    The statistic is ``dcor.u_distance_correlation_t_statistic``; a score at
    or below 0, or too few points (``n(n-3)/2 <= 1``), reads as 1.0.
    """
    if not np.isfinite(r_u_sq) or r_u_sq <= 0 or n * (n - 3) / 2 <= 1:
        return 1.0
    t_stat, df = dcor.u_distance_correlation_t_statistic(r_u_sq, n)
    return float(t_dist.sf(t_stat, df=df))


def _pearson_t_pvalue(abs_r: float, n: int) -> float:
    """Two-sided t-test of a correlation from its absolute value ``|r|``."""
    if not np.isfinite(abs_r) or abs_r <= 0 or n <= 2:
        return 1.0
    if abs_r >= 1:
        return 0.0
    t_stat = abs_r * np.sqrt((n - 2) / (1 - abs_r**2))
    return float(2 * t_dist.sf(t_stat, df=n - 2))


def _pvalues_t_test(
    data: np.ndarray,
    lag_importance: np.ndarray,
    max_lag: int,
    include_lag0: bool,
    target_col: int | None = None,
    lag_method=None,
) -> np.ndarray:
    """Asymptotic p-values of the ``lag_method`` score (see compute_lag_pvalues)."""
    if lag_method is None:  # unknown score: read as the unbiased R_U^2
        lag_method = "dcor"
    if callable(lag_method) or lag_method not in T_TEST_LAG_METHODS:
        raise ValueError(
            f"lag p-value method 't_test' has no null distribution for "
            f"lag_method={lag_method!r}; use 'circular_shift' or 'permutation'"
        )
    T, d = data.shape
    start_lag = 0 if include_lag0 else 1
    n_lags = max_lag + 1 - start_lag
    pvalues = np.ones_like(lag_importance)
    # Each score was computed on the rows where its source lag and target are
    # both observed, so its test uses that row count (T - max_lag on complete
    # data). partial_dcor scores the target's AR(1) residual, which has its
    # own NaNs.
    sources = _lagged_sources(data, max_lag, start_lag)
    if lag_method == "partial_dcor":
        targets = _residualize_targets(data, max_lag)[max_lag:]
    else:
        targets = data[max_lag:, :]
    observed = ~np.isnan(sources)  # (n_lags, n, d)
    target_observed = ~np.isnan(targets)  # (n, d)

    for c_idx, e_idx in _tested_pairs(d, target_col):
        scores = lag_importance[c_idx, e_idx, start_lag:]
        n_valid = (observed[:, :, c_idx] & target_observed[:, e_idx]).sum(axis=1)
        for lag_idx in range(n_lags):
            score = scores[lag_idx]
            if not score > 0:
                continue  # p = 1
            n = int(n_valid[lag_idx])
            if lag_method == "pearson":
                p = _pearson_t_pvalue(score, n)
            else:  # dcor, partial_dcor: the score is the unbiased R_U^2
                p = _dcor_t_pvalue(score, n)
            pvalues[c_idx, e_idx, start_lag + lag_idx] = p

    return pvalues


def _pvalues_permutation(
    data: np.ndarray,
    lag_importance: np.ndarray,
    max_lag: int,
    n_permutations: int,
    seed: int,
    include_lag0: bool,
    target_col: int | None = None,
    lag_method="dcor",
    circular: bool = True,
    n_jobs: int = 1,
) -> np.ndarray:
    """P-values via circular shift (``circular=True``) or random permutation.

    The ``lag_method`` score of every lag of a pair is recomputed on the
    shifted / permuted target and compared with ``lag_importance``. A circular
    shift by a random offset (1..n-1) preserves the target's autocorrelation
    while breaking the cross-dependence with the source; random permutation
    (legacy) does not. The same offsets / permutations serve every pair, so
    pairs are independent and run in parallel with ``n_jobs``.
    """
    T, d = data.shape
    start_lag = 0 if include_lag0 else 1
    n_lags = max_lag + 1 - start_lag
    effective_T = T - max_lag

    rng = np.random.default_rng(seed)
    pvalues = np.ones_like(lag_importance)

    sources = _lagged_sources(data, max_lag, start_lag)
    if lag_method == "partial_dcor":
        targets = _residualize_targets(data, max_lag)[max_lag:]
    else:
        targets = data[max_lag:, :]

    # Circular shifts are stored as scalar offsets and applied on demand, so
    # memory stays O(T) for long series. Random permutations keep one index
    # array each (as the legacy implementation did).
    if circular:
        shuffles = [int(rng.integers(1, effective_T)) for _ in range(n_permutations)]
    else:
        shuffles = [rng.permutation(effective_T) for _ in range(n_permutations)]

    def pair_pvalues(c_idx, e_idx):
        lags = np.flatnonzero(lag_importance[c_idx, e_idx, start_lag:] > 0)
        if lags.size == 0:
            return None
        observed = lag_importance[c_idx, e_idx, start_lag + lags]
        src = sources[:, :, c_idx]
        tgt = targets[:, e_idx]
        if lag_method == "lasso":
            # Lasso fits all lags jointly: each shuffle reruns the whole
            # LassoCV (penalty chosen afresh, as for the observed score) on
            # the full design and reads the tested lags off its coefficients.

            def score(y):
                return _lasso_pair(src, y, n_lags, np.nan)[lags]

        else:
            # Every other score is per lag: score only the tested lags.
            src_t = src[lags]
            k = lags.size
            if lag_method == "partial_dcor":

                def score(y):
                    return _compute_one_pair_partial_dcor(src_t, y, k, np.nan)

            else:

                def score(y):
                    return _compute_one_pair(src_t, y, k, lag_method, np.nan)

        # dcor and Pearson scores live on a fixed scale, so the tie floor's
        # absolute margin applies; lasso coefficients and callable scores
        # have any scale, so only the relative one does.
        floor = dcor.tie_floor(observed, absolute=lag_method in _FIXED_SCALE)
        count_ge = np.zeros(lags.size)
        for idx in shuffles:
            shuffled = np.roll(tgt, idx) if circular else tgt[idx]
            # An unresolved (nan) draw counts against the observed score: a
            # failed null evaluation is never evidence against the null.
            count_ge += ~(np.asarray(score(shuffled), dtype=float) < floor)
        p = np.ones(n_lags)
        p[lags] = (count_ge + 1) / (n_permutations + 1)
        return p

    pairs = _tested_pairs(d, target_col)
    if n_jobs != 1 and _HAS_JOBLIB:
        results = Parallel(n_jobs=n_jobs, prefer="threads")(
            delayed(pair_pvalues)(c_idx, e_idx) for c_idx, e_idx in pairs
        )
    else:
        results = [pair_pvalues(c_idx, e_idx) for c_idx, e_idx in pairs]
    for (c_idx, e_idx), p in zip(pairs, results):
        if p is not None:
            pvalues[c_idx, e_idx, start_lag:] = p

    return pvalues


def _legacy_pvalues_circular_shift(
    data: np.ndarray,
    lag_importance: np.ndarray,
    max_lag: int,
    n_permutations: int,
    seed: int,
    include_lag0: bool,
    target_col: int | None = None,
) -> np.ndarray:
    """Legacy circular shift test, kept verbatim for ``lag_method=None``.

    Ranks the biased dcor of the raw columns (``lag_importance`` only selects
    the lags to test), with the same random draws as in earlier releases.

    Shifts the target by a random offset (1..n-1), preserving its
    autocorrelation structure while breaking the cross-dependence with source.
    """
    T, d = data.shape
    start_lag = 0 if include_lag0 else 1
    n_lags = max_lag + 1 - start_lag
    effective_T = T - max_lag

    rng = np.random.default_rng(seed)
    pvalues = np.ones_like(lag_importance)

    targets = data[max_lag:, :]
    sources = np.stack(
        [
            data[max_lag - (start_lag + i) : T - (start_lag + i), :]
            for i in range(n_lags)
        ],
        axis=0,
    )

    if target_col is not None:
        pairs = [(c, target_col) for c in range(d) if c != target_col] + [
            (target_col, e) for e in range(d) if e != target_col
        ]
    else:
        pairs = [(c, e) for c in range(d) for e in range(d) if c != e]

    for c_idx, e_idx in pairs:
        for lag_idx in range(n_lags):
            lag = start_lag + lag_idx
            observed = lag_importance[c_idx, e_idx, lag]
            if not observed > 0:  # also nan: p stays 1
                continue

            source_col = sources[lag_idx, :, c_idx]
            target_col_data = targets[:, e_idx]

            # Biased dcor for comparison (observed was computed as unbiased)
            observed_biased = dcor.distance_correlation(source_col, target_col_data)
            if np.isnan(observed_biased):  # unresolved: abstain (p = 1)
                continue

            count_ge = 0
            for _ in range(n_permutations):
                shift = rng.integers(1, effective_T)
                target_shifted = np.roll(target_col_data, shift)
                perm_score = dcor.distance_correlation(source_col, target_shifted)
                if not perm_score < dcor.tie_floor(observed_biased):
                    count_ge += 1

            pvalues[c_idx, e_idx, lag] = (count_ge + 1) / (n_permutations + 1)

    return pvalues


def _legacy_pvalues_random_permutation(
    data: np.ndarray,
    lag_importance: np.ndarray,
    max_lag: int,
    n_permutations: int,
    seed: int,
    include_lag0: bool,
    target_col: int | None = None,
) -> np.ndarray:
    """Legacy random permutation test, kept verbatim for ``lag_method=None``.

    Ranks the biased dcor of the raw columns, as in earlier releases.
    """
    T, d = data.shape
    start_lag = 0 if include_lag0 else 1
    n_lags = max_lag + 1 - start_lag
    effective_T = T - max_lag

    rng = np.random.default_rng(seed)
    pvalues = np.ones_like(lag_importance)

    targets = data[max_lag:, :]
    sources = np.stack(
        [
            data[max_lag - (start_lag + i) : T - (start_lag + i), :]
            for i in range(n_lags)
        ],
        axis=0,
    )

    perm_indices = np.stack(
        [rng.permutation(effective_T) for _ in range(n_permutations)]
    )

    if target_col is not None:
        pairs = [(c, target_col) for c in range(d) if c != target_col] + [
            (target_col, e) for e in range(d) if e != target_col
        ]
    else:
        pairs = [(c, e) for c in range(d) for e in range(d) if c != e]

    for c_idx, e_idx in pairs:
        for lag_idx in range(n_lags):
            lag = start_lag + lag_idx
            observed = lag_importance[c_idx, e_idx, lag]
            if not observed > 0:  # also nan: p stays 1
                continue

            source_col = sources[lag_idx, :, c_idx]
            observed_biased = dcor.distance_correlation(source_col, targets[:, e_idx])
            if np.isnan(observed_biased):  # unresolved: abstain (p = 1)
                continue

            count_ge = 0
            for perm_i in range(n_permutations):
                target_perm = targets[perm_indices[perm_i], e_idx]
                perm_score = dcor.distance_correlation(source_col, target_perm)
                if not perm_score < dcor.tie_floor(observed_biased):
                    count_ge += 1

            pvalues[c_idx, e_idx, lag] = (count_ge + 1) / (n_permutations + 1)

    return pvalues


# ---------------------------------------------------------------------------
# Lag selection with FDR correction
# ---------------------------------------------------------------------------


def _warn_nan_family(flat_pvals: np.ndarray) -> None:
    """Warn when the BH-FDR family holds untestable (non-finite) p-values.

    Those cells are left out of the Benjamini-Hochberg family and are never
    selected; the remaining hypotheses are adjusted among themselves.
    """
    n_bad = int((~np.isfinite(flat_pvals)).sum())
    if n_bad:
        warnings.warn(
            f"{n_bad} of {flat_pvals.size} lag p-values in the BH-FDR family are "
            "NaN or non-finite (e.g. from a constant or degenerate series); "
            "those cells are untestable, left out of the Benjamini-Hochberg "
            "adjustment and never selected",
            UserWarning,
            stacklevel=external_stacklevel(),
        )


def _bh_fdr(pvalues_flat: np.ndarray, alpha: float) -> np.ndarray:
    """Benjamini-Hochberg FDR correction.

    Returns adjusted p-values (monotonized). Non-finite p-values are
    untestable: they are excluded from the family (the denominator counts
    finite p-values only) and come back as NaN.
    """
    pvalues_flat = np.asarray(pvalues_flat, dtype=float)
    finite = np.isfinite(pvalues_flat)
    if not finite.all():
        result = np.full_like(pvalues_flat, np.nan)
        result[finite] = _bh_fdr(pvalues_flat[finite], alpha)
        return result

    n = len(pvalues_flat)
    if n == 0:
        return pvalues_flat.copy()

    sorted_idx = np.argsort(pvalues_flat)
    sorted_pvals = pvalues_flat[sorted_idx]

    # BH adjustment: p_adj[i] = p[i] * n / rank[i]
    ranks = np.arange(1, n + 1)
    adjusted = sorted_pvals * n / ranks

    # Enforce monotonicity (cumulative minimum from the right)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.minimum(adjusted, 1.0)

    # Unsort
    result = np.empty_like(adjusted)
    result[sorted_idx] = adjusted
    return result


def select_lags(
    lag_importance: np.ndarray,
    lag_pvalues: np.ndarray,
    alpha: float = 0.05,
    strategy: str = "max_importance",
    include_lag0: bool = False,
    fdr_correction: bool = True,
    exclude_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Select one lag per (cause, effect) pair.

    Parameters
    ----------
    lag_importance : ndarray, shape (d, d, max_lag+1)
        Importance scores of any ``lag_method`` (from
        :func:`compute_lag_importance`).
    lag_pvalues : ndarray, shape (d, d, max_lag+1)
        P-values from significance testing.
    alpha : float
        Significance threshold (applied after FDR correction if enabled).
    strategy : str
        "min_significant" — smallest significant lag (paper's approach).
        "max_importance" (default, what :class:`Cedar` uses) — among
        significant lags, pick highest importance. Any other value behaves as
        "min_significant".
    include_lag0 : bool
        Whether lag 0 is valid.
    fdr_correction : bool
        Apply Benjamini-Hochberg FDR correction across all hypotheses.
    exclude_mask : ndarray of bool, shape (d, d, max_lag+1), optional
        (cause, effect, lag) cells that are not hypotheses: left out of the
        BH-FDR family (so they do not enlarge it) and never significant.

    Returns
    -------
    ndarray, shape (d, d)
        Selected lag for each pair. NaN where no significant lag exists and
        on the diagonal (self-pairs are never selected).
    """
    d = lag_importance.shape[0]
    start_lag = 0 if include_lag0 else 1
    selected = np.full((d, d), np.nan)

    # Apply BH-FDR correction across all (cause, effect, lag) hypotheses
    if fdr_correction:
        mask = np.zeros_like(lag_pvalues, dtype=bool)
        mask[:, :, start_lag:] = True
        np.fill_diagonal(mask[:, :, 0], False)
        for lag in range(start_lag, lag_pvalues.shape[2]):
            np.fill_diagonal(mask[:, :, lag], False)

        if exclude_mask is not None:
            mask &= ~exclude_mask
        flat_pvals = lag_pvalues[mask]
        _warn_nan_family(flat_pvals)
        adjusted = _bh_fdr(flat_pvals, alpha)
        adj_pvalues = lag_pvalues.copy()
        adj_pvalues[mask] = adjusted
    else:
        adj_pvalues = lag_pvalues
    if exclude_mask is not None:
        adj_pvalues = np.where(exclude_mask, np.inf, adj_pvalues)

    for c_idx in range(d):
        for e_idx in range(d):
            if c_idx == e_idx:
                continue
            sig_mask = adj_pvalues[c_idx, e_idx, start_lag:] < alpha
            if not sig_mask.any():
                continue

            sig_lags = np.where(sig_mask)[0] + start_lag

            if strategy == "min_significant":
                selected[c_idx, e_idx] = sig_lags[0]
            elif strategy == "max_importance":
                importances = lag_importance[c_idx, e_idx, sig_lags]
                selected[c_idx, e_idx] = sig_lags[np.argmax(importances)]
            else:
                selected[c_idx, e_idx] = sig_lags[0]

    return selected


def select_all_significant_lags(
    lag_importance: np.ndarray,
    lag_pvalues: np.ndarray,
    alpha: float = 0.05,
    include_lag0: bool = False,
    fdr_correction: bool = True,
    exclude_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Return boolean mask of all significant lags per (cause, effect) pair.

    Parameters
    ----------
    lag_importance : ndarray, shape (d, d, max_lag+1)
        Importance scores.
    lag_pvalues : ndarray, shape (d, d, max_lag+1)
        P-values from significance testing.
    alpha : float
        Significance threshold.
    include_lag0 : bool
        Whether lag 0 is valid.
    fdr_correction : bool
        Apply BH-FDR correction.
    exclude_mask : ndarray of bool, shape (d, d, max_lag+1), optional
        (cause, effect, lag) cells that are not hypotheses: left out of the
        BH-FDR family (so they do not enlarge it) and never significant.

    Returns
    -------
    ndarray, shape (d, d, max_lag+1), dtype=bool
        True where the (cause, effect, lag) triple is significant.
    """
    d = lag_importance.shape[0]
    start_lag = 0 if include_lag0 else 1

    if fdr_correction:
        mask = np.zeros_like(lag_pvalues, dtype=bool)
        mask[:, :, start_lag:] = True
        for lag in range(start_lag, lag_pvalues.shape[2]):
            np.fill_diagonal(mask[:, :, lag], False)

        if exclude_mask is not None:
            mask &= ~exclude_mask
        flat_pvals = lag_pvalues[mask]
        _warn_nan_family(flat_pvals)
        adjusted = _bh_fdr(flat_pvals, alpha)
        adj_pvalues = lag_pvalues.copy()
        adj_pvalues[mask] = adjusted
    else:
        adj_pvalues = lag_pvalues
    if exclude_mask is not None:
        adj_pvalues = np.where(exclude_mask, np.inf, adj_pvalues)

    significant = np.zeros_like(lag_pvalues, dtype=bool)
    for c_idx in range(d):
        for e_idx in range(d):
            if c_idx == e_idx:
                continue
            significant[c_idx, e_idx, start_lag:] = (
                adj_pvalues[c_idx, e_idx, start_lag:] < alpha
            )

    return significant
