# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Data-preparation helpers shared by the discovery algorithms.

C-node presets, discrete-column detection, the skeleton p-value matrix and the
missing-data settings. Cedar, ``inspect_df``, the plotting helpers and the CLI
use these without running CDNOTS, so this module must not import causal-learn
or torch (``phase3_utils`` does, and re-exports these names).
"""

import warnings

import numpy as np

_C_PRESETS = {
    "linear": lambda T: np.arange(T, dtype=float).reshape(-1, 1),
    "linear+sin": lambda T: np.column_stack(
        [np.arange(T, dtype=float), np.sin(2 * np.pi * np.arange(T) / T)]
    ),
    "linear+exp": lambda T: np.column_stack(
        [np.arange(T, dtype=float), np.exp(np.arange(T, dtype=float) / T) - 1]
    ),
    "linear+quad": lambda T: np.column_stack(
        [np.arange(T, dtype=float), np.arange(T, dtype=float) ** 2 / T]
    ),
    "step": lambda T: (np.arange(T) >= T // 2).astype(float).reshape(-1, 1),
    "step+linear": lambda T: np.column_stack(
        [(np.arange(T) >= T // 2).astype(float), np.arange(T, dtype=float)]
    ),
}


_C_PRESET_LABELS = {
    "linear": ["C_lin"],
    "step": ["C_step"],
    "step+linear": ["C_step", "C_lin"],
    "linear+sin": ["C_lin", "C_sin"],
    "linear+exp": ["C_lin", "C_exp"],
    "linear+quad": ["C_lin", "C_quad"],
}


def _check_c_array_length(n_rows: int, T: int) -> None:
    """Raise when a custom ``c_array`` does not have one row per row of the data.

    It is aligned by position, so a short array would leave NaN C values in
    the last rows and a long one would add rows of NaN data.
    """
    if n_rows != T:
        raise ValueError(
            f"c_array has {n_rows} rows but df has {T}; it must have one row "
            "per row of df"
        )


def make_c_array(T: int, preset: str = "linear") -> np.ndarray:
    """Build a C nonstationarity indicator array for use with run_cdnots.

    Parameters
    ----------
    T : int
        Length of the time series.
    preset : str
        One of ``'linear'``, ``'linear+sin'``, ``'linear+exp'``, ``'linear+quad'``,
        ``'step'``, ``'step+linear'``.

    Returns
    -------
    np.ndarray
        Array of shape ``(T, k)``, where ``k`` depends on the preset.
    """
    if preset not in _C_PRESETS:
        raise ValueError(
            f"Unknown preset '{preset}'. Options: {list(_C_PRESETS.keys())}"
        )
    return _C_PRESETS[preset](T)


def build_pvalue_matrix(pvals, num_vars, max_lag, aggregation="max", num_observed=None):
    """Build a ``(num_vars, num_vars, max_lag+1)`` p-value matrix from skeleton pvals.

    Parameters
    ----------
    pvals : list of tuples
        ``(effect_node, cause_node, condition_set, pval)`` as returned by
        ``cdnots_discovery(..., return_pvals=True)``.
        Node indices follow the CDNOTS expanded layout:
        ``node = var + lag * num_vars``.
    num_vars : int
        Number of original (lag-0) variables, including any C-node columns.
    max_lag : int
        Maximum lag.
    aggregation : {"max", "min"}, optional
        How to combine the p-values of the several conditioning sets tested
        for the same link.

        - ``"max"`` (default): the largest raw p-value, the weakest observed
          evidence against conditional independence. When the tests share
          one cutoff (plain CDNOTS), it is also the test closest to removing
          the link: the skeleton search keeps a link only if every test it
          got rejects independence, so for a link that passed every test
          this value is at most ``alpha``, and how close it is to ``alpha``
          shows how narrowly it survived. For a link the skeleton removed it
          is at least the p-value of the set that separated it. With
          different cutoffs per phase (CDNOTS+ with ``alpha_mci != alpha``)
          it is still a raw-evidence score but not a margin to either cutoff.
        - The graph is not ``pvalue_matrix <= alpha``. A CDNOTS+ link that
          passed every phase-1 and MCI test is at most
          ``max(alpha, alpha_mci)``. Exceptions: the copy a
          ``require_edge(..., quantifier="any")`` group keeps may have failed
          a skeleton or MCI test, so its value has no such bound; required
          links are never tested (``NaN``); and some links below the cutoff
          are removed after the skeleton, by ``lag_verify``, orientation or
          ancestral cleanup (CDNOTS and CDNOTS+), or by CDNOTS+'s MCI phase
          when ``alpha_mci < alpha``.
        - ``"min"``: the smallest p-value, often from a marginal or small
          conditioning set: the strongest observed evidence against
          conditional independence among the sets tested. It helps explain a
          removed link (a dependence that a conditioning set later explained
          away), but it is close to zero for almost every kept link.

        Either value is the maximum or minimum over the sets *actually
        tested*, which the search chooses from the data, so it is evidence,
        not a calibrated p-value for the link.
    num_observed : int or None, optional
        Number of observed variables, which come first; the remaining
        ``num_vars - num_observed`` columns are C nodes. A lag-0 adjacency
        between two observed variables is tested in either direction, so
        its records are aggregated over both and the result is written to
        both ``M[i, j, 0]`` and ``M[j, i, 0]`` (also when only one direction
        was tested). Lag-0 cells involving a C node are not mirrored.
        ``None`` (default) treats every variable as observed.

    Returns
    -------
    M : numpy.ndarray
        P-value matrix of shape ``(num_vars, num_vars, max_lag + 1)``.  ``M[i, j, tau]`` is the aggregated p-value for
        the test of edge *i(t-tau) → j(t)* (same convention as the
        causal graph arrays); lag-0 cells between observed variables are
        symmetric.  Untested entries are ``NaN``.
    """
    if aggregation not in ("max", "min"):
        raise ValueError(f"aggregation must be 'max' or 'min', got {aggregation!r}")
    n_obs = num_vars if num_observed is None else int(num_observed)
    if not 0 <= n_obs <= num_vars:
        raise ValueError(
            f"num_observed must be between 0 and num_vars={num_vars}, "
            f"got {num_observed!r}"
        )
    M = np.full((num_vars, num_vars, max_lag + 1), np.nan, dtype=float)
    agg_fn = np.fmax if aggregation == "max" else np.fmin

    # De-duplicate while preserving order
    pvals = list(dict.fromkeys(pvals))

    for eff_node, cause_node, _cond_set, p in pvals:
        p = float(p)
        e_var = int(eff_node) % num_vars
        e_lag = int(eff_node) // num_vars
        c_var = int(cause_node) % num_vars
        c_lag = int(cause_node) // num_vars

        # Only keep effects at lag 0 (current time)
        if e_lag != 0:
            continue
        if not (0 <= c_lag <= max_lag):
            continue

        # Store as M[cause_var, effect_var, lag] to match graph convention:
        # M[i, j, tau] = p-value for edge i(t-tau) → j(t)
        if np.isnan(M[c_var, e_var, c_lag]):
            M[c_var, e_var, c_lag] = p
        else:
            M[c_var, e_var, c_lag] = agg_fn(M[c_var, e_var, c_lag], p)

    # A lag-0 adjacency is one link whichever direction a test was recorded
    # in: combine both directions (fmax/fmin ignore a NaN side).
    obs = M[:n_obs, :n_obs, 0]
    M[:n_obs, :n_obs, 0] = agg_fn(obs, obs.T)

    return M


def _detect_discrete_cols(df, T):
    """Heuristically identify discrete columns in df before lag-embedding.

    A column is considered discrete if:
      1. All non-NaN values equal their integer-rounded value (integer-valued), AND
      2. Number of unique values < min(20, sqrt(T))  (low cardinality)

    Returns list of column names that appear discrete.
    """
    threshold = min(20, int(T**0.5))
    discrete = []
    for col in df.columns:
        vals = df[col].dropna()
        if len(vals) == 0:
            continue
        try:
            integer_valued = np.allclose(vals, vals.round(0), atol=1e-9)
        except TypeError:  # text (or other non-numeric) values
            raise TypeError(
                f"column {col!r} has dtype {df[col].dtype}, not a numeric "
                "dtype; causal discovery needs numeric columns: convert numbers "
                "stored as objects with .astype(float), encode text (e.g. "
                "pd.factorize or one-hot dummies), or drop the column"
            ) from None
        if not integer_valued:
            continue
        if vals.nunique() <= threshold:
            discrete.append(col)
    return discrete


#: ``impute_kwargs`` accepted by ``impute="mi"`` and their defaults.
_MI_DEFAULTS = {
    "m": 10,
    "seed": 0,
    "n_lags": None,
    "n_sweeps": 50,
    "ridge": 1.0,
    "allow_short_imputation_lag": False,
    "pooling": "auto",
}


def _mi_imputer_kwargs(mi_kw):
    """The :func:`~causalts.imputation.mi_impute` subset of ``mi_kw``."""
    return {k: v for k, v in mi_kw.items() if k != "pooling"}


def _mi_check(test, impute_kwargs):
    """Raise before imputing if ``test`` cannot be pooled with the chosen rule."""
    from ..ci_tests.mi_pooled import resolve_mi_pool

    return resolve_mi_pool(test, (impute_kwargs or {}).get("pooling", "auto"))


def _mi_settings(impute_kwargs, max_lag):
    """Resolved ``mi_impute`` keyword arguments from ``impute_kwargs``.

    ``n_lags`` (the VAR order of the imputation model) defaults to the
    algorithm's maximum tested lag exactly, so ``max_lag=0`` gives a VAR(0)
    (no serial dependence in the imputation model); pass ``n_lags`` to use
    more. ``n_lags`` below the maximum tested lag imputes every direct effect
    at the deeper lags as absent, which biases those tests towards the null,
    so it raises unless ``allow_short_imputation_lag=True`` (then it warns).
    ``pooling`` (see :func:`~causalts.ci_tests.mi_pooled.resolve_mi_pool`)
    goes to the wrapper; discovery imputes with the BVAR model only.
    The returned dict has no ``allow_short_imputation_lag`` key.
    """
    unknown = set(impute_kwargs or {}) - set(_MI_DEFAULTS)
    if unknown:
        hint = ""
        if "max_iter" in unknown:
            hint = " ('max_iter' is now 'n_sweeps')"
        if "model" in unknown or "order" in unknown:
            hint = (
                " (discovery imputes with the BVAR model only; the experimental "
                "spline imputer is the standalone function "
                "causalts.imputation.mi_impute(model='spline'))"
            )
        raise ValueError(
            f"impute='mi' takes impute_kwargs {sorted(_MI_DEFAULTS)}, got unknown "
            f"{sorted(unknown)}{hint}"
        )
    kw = {**_MI_DEFAULTS, **(impute_kwargs or {})}
    max_lag = int(max_lag)
    if kw["n_lags"] is None:
        kw["n_lags"] = max_lag

    def _is_int(v):
        return isinstance(v, (int, np.integer)) and not isinstance(v, bool)

    for key, low in (("m", 2), ("n_lags", 0), ("n_sweeps", 1), ("seed", None)):
        if not _is_int(kw[key]) or (low is not None and kw[key] < low):
            bound = "" if low is None else f" >= {low}"
            raise ValueError(
                f"impute='mi': impute_kwargs[{key!r}] must be an integer{bound}, "
                f"got {kw[key]!r}"
            )
        kw[key] = int(kw[key])
    from ..ci_tests.mi_pooled import POOLING_RULES

    if kw["pooling"] not in POOLING_RULES:
        raise ValueError(
            f"impute='mi': impute_kwargs['pooling'] must be one of "
            f"{POOLING_RULES}, got {kw['pooling']!r}"
        )
    r = kw["ridge"]
    if (
        isinstance(r, bool)
        or not isinstance(r, (int, float, np.integer, np.floating))
        or not np.isfinite(r)
        or r <= 0
    ):
        raise ValueError(
            f"impute='mi': impute_kwargs['ridge'] must be a finite number > 0, "
            f"got {r!r}"
        )
    kw["ridge"] = float(r)
    allow = kw.pop("allow_short_imputation_lag")
    if not isinstance(allow, (bool, np.bool_)):
        raise ValueError(
            "impute='mi': impute_kwargs['allow_short_imputation_lag'] must be a "
            f"bool, got {allow!r}"
        )
    if kw["n_lags"] < max_lag:
        msg = (
            f"impute='mi': n_lags={kw['n_lags']} is below the maximum tested lag "
            f"{max_lag}. The imputation model then has no direct effect deeper "
            "than n_lags, so the tests at those lags are biased towards "
            "independence."
        )
        if not allow:
            raise ValueError(
                msg + " Use n_lags >= the maximum lag, or pass "
                "allow_short_imputation_lag=True to accept the bias."
            )
        warnings.warn(msg, UserWarning, stacklevel=3)
    return kw


def _stationarity_summary(frames):
    """Aggregate ``attrs["mi_stationarity"]`` over the imputed copies
    (frames, or their ``attrs`` dicts)."""
    tot = {"rejected_draws": 0, "kept_previous": 0, "sweeps": 0}
    for f in frames or []:
        st = (f.attrs if hasattr(f, "attrs") else f).get("mi_stationarity") or {}
        for k in tot:
            tot[k] += int(st.get(k, 0))
    return tot


def _impute_info(impute, mi_kw, frames, pooling, untested_counts, abstainer=None):
    """The resolved missing-data configuration and its diagnostics.

    ``untested_counts`` is ``{reason: n}`` when the engine abstained on
    untestable queries (data with gaps), else ``None``. With a CDNOTS+
    ``abstainer`` it also records the reduced answers and the per-phase
    outcome counts. Returns ``None`` when there is nothing to record
    (complete data, no imputation).
    """
    if impute is None and untested_counts is None:
        return None
    info = {"impute": impute}
    if impute == "mi" and mi_kw is not None:
        info["mi"] = {**mi_kw, "pooling": pooling}
        info["stationarity"] = _stationarity_summary(frames)
    if untested_counts is not None:
        info["untested_queries"] = int(sum(untested_counts.values()))
        info["untested_by_reason"] = dict(untested_counts)
    if abstainer is not None:
        reduced = abstainer.reduced_info
        by_n, sides, sizes = {}, {"x": 0, "y": 0, "other": 0}, {}
        for (_x, _y, z, zu), plan_info in reduced.items():
            k = len(z) - len(zu)
            by_n[k] = by_n.get(k, 0) + 1
            sizes[len(zu)] = sizes.get(len(zu), 0) + 1
            for side, n in ((plan_info or {}).get("sides") or {}).items():
                sides[side] += n
        info["reduced_queries"] = len(reduced)
        info["reduced_by_n_dropped"] = {int(k): v for k, v in sorted(by_n.items())}
        info["reduced_tested_size"] = {int(k): v for k, v in sorted(sizes.items())}
        info["reduced_dropped_by_side"] = sides
        info["ci_outcomes"] = abstainer.outcome_counts()
    return info
