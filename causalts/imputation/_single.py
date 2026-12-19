# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Single fills: VAR-EM and causal-iterative imputation."""

import warnings

import numpy as np
import pandas as pd

from ._validate import check_unique_columns

_NULLABLE_HINT = (
    "Convert nullable or extension dtypes (e.g. 'Int64', 'Float64') to NumPy "
    'floats first, e.g. df.astype("float64").'
)


def _initial_fill(df: pd.DataFrame) -> pd.DataFrame:
    filled = df.copy()
    col_means = df.mean()
    for col in df.columns:
        mask = filled[col].isna()
        if mask.any():
            try:
                filled.loc[mask, col] = col_means[col]
            except TypeError as exc:
                # e.g. a non-integer mean into a nullable 'Int64' column
                raise TypeError(
                    f"var_em_impute: cannot write the mean fill {col_means[col]!r} "
                    f"into column {col!r} of dtype {df[col].dtype}. " + _NULLABLE_HINT
                ) from exc
    return filled


def var_em_impute(
    df: pd.DataFrame,
    p: int = 1,
    max_iter: int = 50,
    tol: float = 1e-4,
    verbose: bool = False,
) -> pd.DataFrame:
    """Impute missing values via EM with a VAR(p) model.

    Uses the multivariate temporal structure symmetrically (no causal direction assumed).
    Non-NaN positions are always restored exactly after each EM step.

    Parameters
    ----------
    df : pandas.DataFrame
        Time series of shape ``(T, K)``: one row per time step, one numeric column
        per variable. ``NaN`` marks a missing value.
    p : int, default 1
        Lag order of the VAR model. Exactly ``p`` lags are fitted; no
        information criterion is used to choose the order.
    max_iter : int, default 50
        Maximum number of EM iterations.
    tol : float, default 1e-4
        Convergence threshold. Iteration stops when the largest absolute change
        in any imputed cell between two iterations is below ``tol``.
    verbose : bool, default False
        If True, print the largest change (``delta``) after each iteration.

    Returns
    -------
    pandas.DataFrame
        A new frame with the same index and columns as ``df``, with the missing
        cells filled in. Observed cells keep their original values. ``df`` is
        not modified. If ``df`` has no missing values, a copy of it is returned.

    Raises
    ------
    ValueError
        If ``df`` has duplicate column labels, since columns are addressed by
        name, or if ``df`` has missing values and a column has no observed
        values, since there is nothing to impute that column from. The message
        names the column(s).
    ValueError
        If a column is not continuous numeric data: a date or text column, a
        Boolean column or a complex column. The message names the column(s).
        This is checked before the frame is looked at for missing values.

    Warns
    -----
    UserWarning
        If fewer than two non-constant columns are left to fit the VAR. The
        function then returns the column-mean fill without fitting a model.
    UserWarning
        If ``T - p < 2 * K`` (too few rows to fit the VAR), where ``K`` counts
        only the non-constant columns. The function then returns the
        column-mean fill without fitting a model.
    UserWarning
        If the VAR fit hits a singular matrix. Iteration stops early and the
        values from the last completed iteration are returned (the column-mean
        fill if the first fit fails).

    Notes
    -----
    Missing values start as the column means of the observed values. Each
    iteration fits a VAR(``p``) with a constant term (statsmodels) to the
    filled frame and replaces every missing cell with its fitted value.
    Observed cells are never changed.

    The first ``p`` rows have no fitted value, because the model needs ``p``
    earlier rows. Missing cells in those rows keep the column-mean fill.

    A column whose observed values are all equal (including a column with a
    single observed value) is filled with that value and left out of the VAR,
    which is fitted on the other columns only. Such a column carries no
    information beyond the constant term, and statsmodels refuses to fit a VAR
    with a constant term to it.

    Reaching ``max_iter`` without convergence does not raise a warning; use
    ``verbose=True`` to see whether ``delta`` fell below ``tol``.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from causalts.imputation import var_em_impute
    >>> rng = np.random.default_rng(0)
    >>> x = np.zeros((60, 2))
    >>> for t in range(1, 60):
    ...     x[t] = 0.5 * x[t - 1] + rng.standard_normal(2)
    >>> df = pd.DataFrame(x, columns=["a", "b"])
    >>> df.iloc[[10, 25, 40], 0] = np.nan
    >>> df.iloc[[15, 30], 1] = np.nan
    >>> filled = var_em_impute(df, p=1)
    >>> bool(filled.isna().any().any())
    False

    Observed cells are unchanged:

    >>> filled.mask(df.isna()).equals(df)
    True
    """
    # Duplicate labels first: df[c] below would return a frame for them.
    check_unique_columns(df, "var_em_impute")
    # The column check comes before the no-missing-values return, so a frame with a
    # date or text column is refused whether or not it has gaps. Boolean and complex
    # columns are refused too: pandas calls Boolean numeric, and a complex column
    # cannot be fitted by the VAR.
    bad = [
        c
        for c in df.columns
        if not pd.api.types.is_numeric_dtype(df[c])
        or pd.api.types.is_bool_dtype(df[c])
        or pd.api.types.is_complex_dtype(df[c])
    ]
    if bad:
        raise ValueError(
            f"var_em_impute: column(s) {bad} are not continuous numeric data; "
            "VAR-EM fits a linear-Gaussian VAR. Drop them, or move a date "
            'column to the index (df.set_index("date")).'
        )

    nan_mask = df.isna()
    if not nan_mask.any().any():
        return df.copy()

    all_nan = nan_mask.all().to_numpy()
    if all_nan.any():
        raise ValueError(
            "var_em_impute: no observed values in column(s) "
            f"{list(df.columns[all_nan])}; drop or fill them before imputing."
        )

    constant = (df.nunique() == 1).to_numpy()
    if not constant.any():
        return _var_em(df, p, max_iter, tol, verbose)

    filled = df.copy()
    for j in np.flatnonzero(constant):
        col = df.iloc[:, j]
        filled.isetitem(j, col.fillna(col.dropna().iloc[0]).to_numpy())
    varying = ~constant
    if nan_mask.to_numpy()[:, varying].any():
        fitted = _var_em(df.iloc[:, varying], p, max_iter, tol, verbose)
        for pos, j in enumerate(np.flatnonzero(varying)):
            filled.isetitem(j, fitted.iloc[:, pos].to_numpy())
    return filled


def _var_em(df, p, max_iter, tol, verbose):
    """VAR-EM loop of :func:`var_em_impute` for a frame with missing values."""
    nan_mask = df.isna()
    T, K = df.shape
    if K < 2:
        warnings.warn(
            "var_em_impute: a VAR needs at least two non-constant columns, got "
            f"{K}; falling back to column-mean fill.",
            UserWarning,
            stacklevel=3,
        )
        return _initial_fill(df)
    if T - p < 2 * K:
        warnings.warn(
            f"var_em_impute: too few observations (T={T}, p={p}, K={K}) for VAR fitting; "
            "falling back to column-mean fill.",
            UserWarning,
            stacklevel=3,
        )
        return _initial_fill(df)

    from statsmodels.tsa.vector_ar.var_model import VAR  # lazy import

    nan_mask_arr = nan_mask.values
    original_vals = df.values.copy()

    df_filled = _initial_fill(df)
    filled_arr = df_filled.values.copy()
    if filled_arr.dtype == object:
        # statsmodels' VAR refuses an object array with a ValueError ("Pandas
        # data cast to numpy dtype of object"), which is what nullable columns
        # give; same error type, with the column names and the fix.
        ext = [c for c in df.columns if not isinstance(df[c].dtype, np.dtype)]
        raise ValueError(
            f"var_em_impute: column(s) {ext} have pandas extension dtypes, "
            "which the VAR fit (statsmodels) cannot read. " + _NULLABLE_HINT
        )

    prev_imputed = filled_arr[nan_mask_arr].copy()

    for iteration in range(max_iter):
        try:
            results = VAR(df_filled).fit(maxlags=p, ic=None, trend="c", verbose=False)
        except np.linalg.LinAlgError:
            warnings.warn(
                "var_em_impute: VAR fitting failed (singular matrix); stopping early.",
                UserWarning,
                stacklevel=3,
            )
            break

        fv = results.fittedvalues.values  # shape (T-p, K)
        # fv[i] corresponds to original row i+p
        for t_fv in range(fv.shape[0]):
            t_orig = t_fv + p
            for k in range(K):
                if nan_mask_arr[t_orig, k]:
                    filled_arr[t_orig, k] = fv[t_fv, k]

        # restore non-NaN positions
        filled_arr[~nan_mask_arr] = original_vals[~nan_mask_arr]
        df_filled = pd.DataFrame(filled_arr, columns=df.columns, index=df.index)

        new_imputed = filled_arr[nan_mask_arr]
        delta = np.max(np.abs(new_imputed - prev_imputed))
        if verbose:
            print(f"  var_em iter {iteration + 1}: delta={delta:.6f}")
        if delta < tol:
            break
        prev_imputed = new_imputed.copy()

    return df_filled


def _markov_blanket_from_tigramite(
    cg_tig: np.ndarray,
    var_idx: int,
    num_vars: int,
    lags=None,
) -> set[tuple[int, int]]:
    """Extract the time-unrolled Markov blanket from a tigramite graph array.

    cg_tig[i, j, tau] == 1 means variable i at lag tau causes variable j at lag 0.
    For the target ``k`` at time ``t``, returns ``(variable, shift)`` pairs where
    the regressor is ``variable`` at time ``t + shift``:

    - parents ``i(t - tau)``, including the target's own lags;
    - children ``j(t + tau)`` for every edge ``k(t - tau) -> j(t)``;
    - the children's other parents ``i(t + tau_child - tau_parent)``.

    Only the unshifted target ``(k, 0)`` is left out. Indices are restricted to
    range(num_vars) (excludes C if present). ``lags`` maps each lag slot of
    ``cg_tig`` to its lag (``[0] + lag_list``); the default reads slot ``tau`` as
    lag ``tau``.
    """
    L = cg_tig.shape[2] - 1
    k = var_idx
    lags = list(range(L + 1)) if lags is None else list(lags)

    def _parents(j):
        return [
            (i, lags[tau])
            for i in range(num_vars)
            for tau in range(L + 1)
            if cg_tig[i, j, tau] == 1 and not (i == j and tau == 0)
        ]

    blanket = {(i, -tau) for i, tau in _parents(k)}
    for j in range(num_vars):
        for tau_child in range(L + 1):
            if cg_tig[k, j, tau_child] != 1 or (j == k and tau_child == 0):
                continue
            lag_child = lags[tau_child]
            blanket.add((j, lag_child))
            blanket.update((i, lag_child - lag_parent) for i, lag_parent in _parents(j))

    blanket.discard((k, 0))
    return blanket


def _shifted_design(filled_arr: np.ndarray, blanket) -> np.ndarray:
    """Column per ``(variable, shift)``: value at ``t + shift``, NaN past the ends."""
    T = filled_arr.shape[0]
    X = np.full((T, len(blanket)), np.nan)
    for col, (var, shift) in enumerate(blanket):
        if shift >= 0:
            X[: T - shift, col] = filled_arr[shift:, var]
        else:
            X[-shift:, col] = filled_arr[: T + shift, var]
    return X


def iterative_causal_impute(
    df: pd.DataFrame,
    indep_test,
    num_lags: int = 1,
    lag_list=None,
    include_C: bool = True,
    alpha: float = 0.05,
    n_iter: int = 3,
    tol: float = 1e-4,
    var_em_kwargs: dict = None,
    cdnots_kwargs: dict = None,
    verbose: bool = False,
) -> pd.DataFrame:
    """Iterative causal imputation using the CDNOTS-discovered Markov blanket.

    Warm-starts with VAR-EM, then alternates between discovering the causal graph
    and re-imputing each variable using only its Markov blanket as predictors.
    Each blanket member enters at its own time offset (a parent ``X(t-1)`` is
    regressed on as ``X`` shifted by one row), the regression is fitted on rows
    where the target is observed, and a variable with an empty blanket (or a row
    whose regressors fall past the series ends) keeps its current values, the VAR-EM
    warm start on the first pass.
    This restricts imputation to causally relevant variables, reducing the risk of
    injecting spurious cross-variable dependencies.

    Parameters
    ----------
    df : pandas.DataFrame
        Time series ``(T, d)`` with missing values as NaN. Without any NaN a
        copy is returned and nothing else runs.
    indep_test : causalts.ci_tests.CIT_Base
        A causal-ts CI test instance, e.g. ``ParCorr(np.zeros((2, 2)))`` or
        ``create_ci_test("parcorr", data)``, as taken by
        :func:`~causalts.cdnots.phase3_utils.run_cdnots`. Its p-value caches
        are cleared before each discovery pass. A tigramite test or a test
        name is not accepted (``TypeError``).
    num_lags : int
        Number of lags CDNOTS searches (its ``num_lags``).
    lag_list : list of int, optional
        Explicit lags for CDNOTS instead of ``1..num_lags``.
    include_C : bool
        Whether CDNOTS adds its time-index (C) node.
    alpha : float
        CDNOTS significance level.
    n_iter : int
        Maximum number of discover-then-impute passes.
    tol : float
        Stop early once the largest change of any imputed value between two
        passes is below ``tol``.
    var_em_kwargs : dict, optional
        Keyword arguments for the :func:`var_em_impute` warm start.
    cdnots_kwargs : dict, optional
        Extra keyword arguments for :func:`~causalts.cdnots.phase3_utils.run_cdnots`.
    verbose : bool
        Print the pass number and the change of the imputed values.

    Returns
    -------
    pandas.DataFrame
        ``df`` with its missing values imputed; observed values are unchanged.

    Raises
    ------
    TypeError
        If ``df`` has missing values and ``indep_test`` is not a causal-ts CI
        test instance (it has no ``pvalue_cache`` / ``pvalue_local``).
    """
    nan_mask = df.isna()
    if not nan_mask.any().any():
        return df.copy()

    missing = [
        attr
        for attr in ("pvalue_cache", "pvalue_local")
        if not hasattr(indep_test, attr)
    ]
    if missing:
        # This failed with an AttributeError on the first cache clear below.
        raise TypeError(
            "iterative_causal_impute needs a causal-ts CI test instance (e.g. "
            "causalts.ci_tests.ParCorr(np.zeros((2, 2)))), as run_cdnots does; got "
            f"{type(indep_test).__name__}, which has no {' / '.join(missing)}. "
            "tigramite's tests and test names are not accepted here."
        )

    from sklearn.linear_model import Ridge  # lazy import

    nan_mask_arr = nan_mask.values
    original_vals = df.values.copy()
    num_vars = df.shape[1]

    df_filled = var_em_impute(df, **(var_em_kwargs or {}))
    filled_arr = df_filled.values.copy()
    prev_imputed = filled_arr[nan_mask_arr].copy()

    # cg_tig lag slots are lags only for lag_list=[1..L]
    lags = None if lag_list is None else [0] + list(lag_list)

    for iteration in range(n_iter):
        if verbose:
            print(f"Causal imputation iteration {iteration + 1}/{n_iter}")

        indep_test.pvalue_cache.clear()
        indep_test.pvalue_local.clear()

        # lazy import to avoid circular dependency
        from causalts.cdnots.phase3_utils import run_cdnots

        cdnots_res = run_cdnots(
            df=df_filled,
            indep_test=indep_test,
            num_lags=num_lags,
            lag_list=lag_list,
            include_C=include_C,
            alpha=alpha,
            show_progress=False,
            verbose=False,
            **(cdnots_kwargs or {}),
        )

        for k in range(num_vars):
            if not nan_mask_arr[:, k].any():
                continue
            mb = _markov_blanket_from_tigramite(cdnots_res.cg_tig, k, num_vars, lags)
            if not mb:
                # Nothing causally relevant: keep the current values.
                continue
            X_all = _shifted_design(filled_arr, sorted(mb))
            defined = ~np.isnan(X_all).any(axis=1)
            fit_rows = defined & ~nan_mask_arr[:, k]
            if not fit_rows.any():
                continue
            model = Ridge(alpha=1e-3).fit(X_all[fit_rows], filled_arr[fit_rows, k])
            nan_rows = nan_mask_arr[:, k] & defined
            if nan_rows.any():
                filled_arr[nan_rows, k] = model.predict(X_all[nan_rows])

        filled_arr[~nan_mask_arr] = original_vals[~nan_mask_arr]
        df_filled = pd.DataFrame(filled_arr, columns=df.columns, index=df.index)

        new_imputed = filled_arr[nan_mask_arr]
        delta = np.max(np.abs(new_imputed - prev_imputed))
        if verbose:
            print(f"  delta={delta:.6f}")
        if delta < tol:
            break
        prev_imputed = new_imputed.copy()

    return df_filled
