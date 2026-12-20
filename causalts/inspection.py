# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Data inspection and configuration recommendation for causal discovery.

This is the shared core behind the ``causal-ts inspect`` CLI command and the
public :func:`inspect_df` Python entry point.  It measures data-health facts,
recommends an algorithm + CI test + C-node configuration, and estimates a coarse
cost class — all deterministically, so an agent (or a human) gets the same advice
from the CLI and from Python.

Public API:

- :func:`inspect_df` — full report ``{schema_version, data, facts, recommendation,
  cost_class, warnings}`` for an in-memory DataFrame.  ``facts["latent_factor"]``
  reports broad latent-factor structure when it is present; it is positive evidence
  only, so ``detected`` False/None never means "no confounding" (see
  :func:`_latent_factor_block`).
- :func:`recommend_config` — the pure facts → config decision function.
- :func:`discover_df` — run discovery on an in-memory DataFrame (the Python twin
  of ``causal-ts discover``).
- :func:`edges_from_graph` — convert a ``(d, d, L+1)`` graph array into a list of
  named edge objects (used by ``discover --json``).
- :func:`diagnostics_from_graph` — red-flag diagnostics (``empty``, ``saturated``,
  hub in-degree, …) computed from a discovered graph.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from ._warnings import external_stacklevel
from .cdnots.phase3_utils import _detect_discrete_cols
from .utils.helpers import normalize_nullable_numeric
from .utils.heteroskedasticity import check_variance_dependence
from .utils.linearity import check_linearity
from .utils.stationarity import check_stationarity_observed, detect_trend_form

SCHEMA_VERSION = 1

# Cost heuristics (Q6): the gate only needs "should I ask first?", not seconds.
_MODERATE_CI_TESTS = {"splitkci", "dfcit", "rcot", "rift"}
_EXPENSIVE_ALGORITHMS = {"grace", "grace-ss"}
_HIGH_DIM = 15
# Most lags the linearity check tests (lags 0..min(suggested max lag, this)).
_LINEARITY_MAX_LAG = 3
# Past lags its polynomial test controls for (fewer when rows are short). The
# null needs the controls to cover the process order, and the PACF-based
# suggestion, which reads own lags only, can miss a longer cross lag.
_LINEARITY_CONTROL_LAG = 5
# Most lags at which the variance-dependence check tests scale effects (its mean
# model uses the suggested max lag). Longer blocks cost power and, on strongly
# persistent drivers, calibration.
_VARIANCE_CHECK_TEST_LAGS = 3
# Largest d * (d - 1) * T the pre-flight variance check runs on (about 10 s at
# d = 100, T = 2000); above it the check is reported as not run, and
# check_variance_dependence can be called directly.
_VARIANCE_CHECK_BUDGET = 2.5e7
# Largest missing share (of all values, and of any one column) the
# variance-dependence and latent-factor checks run on after interpolating the
# gaps; above it they are reported as not checked rather than run on mostly
# made-up data. The linearity check then runs on the raw data, dropping
# incomplete rows.
_GAP_FILL_MAX_MISSING = 0.2
_GAP_FILL_MAX_COL_MISSING = 0.5
# Smallest share of rows the two checks may run on once the rows before a
# series starts or after it ends are left out (trimming in different columns
# adds up).
_GAP_FILL_MIN_ROWS_KEPT = 0.5


def _gap_filled(arr):
    """``(arr, how)``: ``arr`` with NaN gaps interpolated along time.

    Gaps between observed rows are filled linearly. Rows before a column's
    first or after its last observation are dropped rather than held at the
    nearest value: a series that starts late would otherwise get a flat run
    that the lagged fits of the two checks read as signal. The kept rows stay
    contiguous. ``arr`` is returned unchanged (``how=None``)
    when it has no NaN, has an infinity, or is missing more than
    ``_GAP_FILL_MAX_MISSING`` of its values or ``_GAP_FILL_MAX_COL_MISSING`` of
    a column, or when leaving out the ends would keep fewer than
    ``_GAP_FILL_MIN_ROWS_KEPT`` of the rows; the checks then report it as not
    checked.

    ``how`` is ``None`` when ``arr`` is returned unchanged, otherwise
    ``"interpolated"``, ``"trimmed"`` (only leading or trailing rows were left
    out) or ``"both"``.
    """
    nan = np.isnan(arr)
    if (
        not nan.any()
        or np.isinf(arr).any()
        or nan.mean() > _GAP_FILL_MAX_MISSING
        or nan.mean(axis=0).max() > _GAP_FILL_MAX_COL_MISSING
    ):
        return arr, None
    filled = pd.DataFrame(arr).interpolate(method="linear", limit_area="inside")
    kept = filled.dropna()
    if len(kept) < _GAP_FILL_MIN_ROWS_KEPT * len(arr):
        return arr, None  # leaving out the ends would leave too little data
    # Cells the fill wrote, in the rows that are kept.
    interior = bool((nan & filled.notna().to_numpy())[kept.index.to_numpy()].any())
    trimmed = len(kept) < len(arr)
    how = (
        "both" if interior and trimmed else ("interpolated" if interior else "trimmed")
    )
    return kept.to_numpy(dtype=np.float64), how


def _suggested_max_lag(arr, cap=5, default=3):
    """Partial-autocorrelation (PACF) based max-lag suggestion.

    The largest lag (<= ``cap``) at which any column's PACF exceeds the ~95%
    white-noise band (2/sqrt(T)), floored at 1, ``default`` if none is
    significant. PACF (vs. raw ACF) strips the indirect correlation carried
    across lags by a persistent/AR process, so it does not inflate the
    suggestion toward the cap on autocorrelated data. Note it is univariate, so
    it reflects each series' own-lag structure, not cross-variable lags — the
    value is a starting point and is overridable via ``max_lag``.
    """
    from statsmodels.tsa.stattools import pacf

    T, N = arr.shape
    if T < 20:
        return 1
    band = 2.0 / np.sqrt(T)
    best = 0
    for i in range(N):
        x = arr[:, i]
        x = x[np.isfinite(x)]
        nlags = min(cap, len(x) // 2 - 1)
        if len(x) < 20 or np.std(x) == 0 or nlags < 1:
            continue
        try:
            p = pacf(x, nlags=nlags)
        except Exception:
            continue
        for lag in range(1, len(p)):
            if abs(p[lag]) > band and lag > best:
                best = lag
    return best if best >= 1 else default


def c_node_labels(var_names, n_c, c_names=None):
    """Display names for ``n_c`` C-node columns appended after ``var_names``.

    Uses ``c_names`` (a result's ``c_node_names``) where given, else ``"C"`` for
    a single C column and ``"C1"``, ``"C2"``, ... for several, as
    :meth:`CdnotsResult.plot` does. A name that is already a data column (or an
    earlier C name) gets a ``_1``, ``_2``, ... suffix, so labels are unique.
    """
    given = [str(v) for v in (c_names or [])]
    taken = {str(v) for v in var_names}
    labels = []
    for k in range(n_c):
        if k < len(given):
            base = given[k]
        else:
            base = "C" if n_c == 1 else f"C{k + 1}"
        name, n = base, 0
        while name in taken:
            n += 1
            name = f"{base}_{n}"
        taken.add(name)
        labels.append(name)
    return labels


def edges_from_graph(graph, var_names, pvalue_matrix=None, *, c_names=None):
    """Convert a ``(d, d, L+1)`` graph array to a list of named edge dicts.

    Convention matches ``cg_tig``: ``graph[cause, effect, lag] != 0`` means
    ``cause(t-lag) -> effect(t)``.  Returns
    ``[{"source", "target", "lag", "pvalue"}]`` (pvalue is ``None`` when no
    matrix is supplied or the edge has no finite p-value, e.g. it was not tested).

    With ``c_names`` (the result's ``c_node_names``, possibly empty), rows and
    columns past ``var_names`` are C nodes: they are labelled by
    :func:`c_node_labels` and their edges carry ``"c_node": True``.
    """
    n_obs = len(var_names)
    labels = None
    if c_names is not None:
        labels = c_node_labels(var_names, max(np.shape(graph)[0] - n_obs, 0), c_names)

    def _name(idx):
        # Graphs may include appended C-node columns beyond the data variables.
        if idx < n_obs:
            return str(var_names[idx])
        return labels[idx - n_obs] if labels is not None else f"C{idx}"

    edges = []
    for i, j, lag in zip(*np.where(graph)):
        pval = None
        if pvalue_matrix is not None:
            try:
                pval = float(pvalue_matrix[i, j, lag])
            except (IndexError, TypeError, ValueError):
                pval = None
            if pval is not None and not np.isfinite(pval):
                pval = None  # JSON has no NaN
        edge = {
            "source": _name(i),
            "target": _name(j),
            "lag": int(lag),
            "pvalue": pval,
        }
        if labels is not None and (i >= n_obs or j >= n_obs):
            edge["c_node"] = True
        edges.append(edge)
    return edges


def diagnostics_from_graph(graph, var_names, saturated_frac=0.5, *, c_names=None):
    """Compute deterministic red-flag diagnostics from a ``(d, d, L+1)`` graph.

    Returns a dict the interpretation playbook keys off (so the agent never
    misses a condition and both harnesses see the same flags):
    ``n_edges``, ``density`` (edges / all directed lag-slots), ``self_loops``,
    ``contemporaneous`` (lag 0) / ``lagged`` (lag >= 1) counts, ``max_in_degree``
    + ``hub`` (the target variable with the most incoming edges), and boolean
    ``empty`` / ``saturated`` flags.

    With ``c_names`` (see :func:`edges_from_graph`), rows and columns past
    ``var_names`` are C nodes: every count above covers the edges between data
    variables only, and ``nonstationary_vars`` lists the variables linked to a
    C node.
    """
    g = np.asarray(graph)
    nonstationary = None
    if c_names is not None:
        n_obs = min(len(var_names), g.shape[0])
        # `any` over a zero-length axis is False, so a graph with no C rows works.
        c_axes = tuple(a for a in range(g.ndim) if a != 1)
        x_axes = tuple(range(1, g.ndim))
        linked = (g[n_obs:, :n_obs] != 0).any(axis=c_axes) | (
            g[:n_obs, n_obs:] != 0
        ).any(axis=x_axes)
        nonstationary = [str(var_names[k]) for k in np.flatnonzero(linked)]
        g = g[:n_obs, :n_obs]
    d = g.shape[0]
    L1 = g.shape[2] if g.ndim == 3 else 1
    n_edges = int(g.astype(bool).sum())
    total_slots = d * d * L1
    self_loops = int(sum(1 for i, j, _ in zip(*np.where(g)) if i == j))
    contemporaneous = int(g[:, :, 0].astype(bool).sum()) if g.ndim == 3 else 0
    lagged = n_edges - contemporaneous

    # in-degree per target (effect) = nonzero over cause and lag axes
    in_deg = (
        g.astype(bool).any(axis=2).sum(axis=0)
        if g.ndim == 3
        else g.astype(bool).sum(axis=0)
    )
    max_in = int(in_deg.max()) if d else 0
    hub = None
    if max_in > 0:
        j = int(np.argmax(in_deg))
        hub = str(var_names[j]) if j < len(var_names) else f"C{j}"

    density = (n_edges / total_slots) if total_slots else 0.0
    diag = {
        "n_edges": n_edges,
        "density": round(density, 4),
        "self_loops": self_loops,
        "contemporaneous": contemporaneous,
        "lagged": lagged,
        "max_in_degree": max_in,
        "hub": hub,
        "empty": n_edges == 0,
        "saturated": density > saturated_frac,
    }
    if nonstationary is not None:
        diag["nonstationary_vars"] = nonstationary
    return diag


def merge_lag0(refined, candidate):
    """Lagged edges of ``refined`` with the lag-0 edges of ``candidate``.

    GRACE refines lagged edges only and returns an empty lag-0 slice; this puts
    back the contemporaneous edges of the CDNOTS graph it refined. Takes result
    objects or ``cg_tig`` arrays and returns a new array shaped like
    ``refined.cg_tig``; extra rows/columns of either graph (e.g. a C node) are
    left as they are in ``refined``.
    """
    g = np.array(getattr(refined, "cg_tig", refined), dtype=float, copy=True)
    c = np.asarray(getattr(candidate, "cg_tig", candidate))
    k = min(g.shape[0], c.shape[0])
    g[:k, :k, 0] = c[:k, :k, 0]
    return g


class NoNumericColumnsError(ValueError):
    """:func:`inspect_df` was given a frame with no numeric column."""


class NonNumericColumnsError(ValueError, TypeError):
    """:func:`discover_df` was given columns that cannot be read as numbers.

    Both a ``ValueError`` and a ``TypeError``: before this check the same calls
    failed inside the algorithm with one or the other, depending on the
    algorithm, so either ``except`` clause still catches it.
    """


def _raise_unreadable_columns(df):
    """Raise :class:`NonNumericColumnsError` for text or categorical columns no
    algorithm can read (their values do not convert to float).

    Dates and timedeltas are left alone: a few algorithms accept them.
    """
    bad = []
    for c in non_numeric_columns(df):
        col = df[c]
        if pd.api.types.is_datetime64_any_dtype(
            col
        ) or pd.api.types.is_timedelta64_dtype(col):
            continue
        try:
            np.asarray(col, dtype=np.float64)
        except (TypeError, ValueError):
            bad.append(c)
    if bad:
        raise NonNumericColumnsError(
            f"discover_df needs numeric columns; {[str(c) for c in bad]} hold "
            "values that are not numbers (text or categories). Drop them or "
            "encode them as numbers first (e.g. with pandas.factorize for a "
            "discrete variable)."
        )


def numeric_frame(df):
    """Return ``df`` with Boolean columns as 0/1 floats and numeric categoricals
    as their values.

    pandas keeps Booleans out of numeric selections and turns a frame that mixes
    them with floats into an object array; as 0/1 they are ordinary discrete
    columns for the checks, the discrete-aware CI tests and the lag embedding.
    A ``category`` column whose categories are numbers (as parquet and feather
    keep them) is likewise a discrete numeric column, and nullable numeric
    columns (``Float64``, ``Int64``, ...) become ``float64`` with ``pd.NA`` as
    ``NaN``.
    """
    df = normalize_nullable_numeric(df)
    cat_cols = [
        c
        for c in df.select_dtypes(include=["category"]).columns
        if pd.api.types.is_numeric_dtype(df[c].cat.categories)
    ]
    if cat_cols:
        df = df.copy()
        for c in cat_cols:
            df[c] = df[c].astype("float64")
    bool_cols = list(df.select_dtypes(include=["bool", "boolean"]).columns)
    # True/False read from a file with a blank cell arrive as object columns.
    for c in df.select_dtypes(include=["object"]).columns:
        vals = df[c].dropna()
        if len(vals) and vals.map(lambda v: isinstance(v, (bool, np.bool_))).all():
            bool_cols.append(c)
    if bool_cols:
        df = df.copy()
        for c in bool_cols:
            df[c] = df[c].map(lambda v: np.nan if pd.isna(v) else float(v))
            df[c] = df[c].astype("float64")
    return df


def non_numeric_columns(df):
    """Labels of the columns in ``df`` that discovery cannot read.

    That is every column that is not a number: dates, labels, timedeltas. Run
    :func:`numeric_frame` first so that Boolean columns count as numeric.
    """
    keep = df.select_dtypes(include=[np.number], exclude=["timedelta"]).columns
    return [c for c in df.columns if c not in keep]


def _data_block(df):
    T, d = df.shape
    var_names = [str(c) for c in df.columns]
    missing_by_col = {
        str(c): float(df[c].isna().mean()) for c in df.columns if df[c].isna().any()
    }
    constant_cols = [str(c) for c in df.columns if df[c].nunique(dropna=True) <= 1]
    # Constant columns are integer-valued with one level, so the discrete
    # heuristic flags them — but they are junk (already warned), not genuine
    # discrete variables, and must not drive the CI-test recommendation.
    const_set = set(constant_cols)
    discrete_cols = [
        str(c) for c in _detect_discrete_cols(df, T) if str(c) not in const_set
    ]
    return {
        "n_rows": int(T),
        "n_vars": int(d),
        "var_names": var_names,
        "missing_by_col": missing_by_col,
        "constant_cols": constant_cols,
        "discrete_cols": discrete_cols,
    }


def _warnings(df, data, non_numeric=()):
    """Deterministic data-health flags (the Q1 pre-flight surface)."""
    warns = []
    if non_numeric:
        warns.append(
            f"Non-numeric column(s) were left out of the inspection and must be "
            f"dropped or encoded before discovery: "
            f"{list(non_numeric)}."
        )
    for col, frac in data["missing_by_col"].items():
        if frac >= 0.2:
            warns.append(
                f"{col} is {frac:.0%} missing — impute or drop before discovery."
            )
        else:
            warns.append(
                f"{col} has missing values ({frac:.1%}); impute them before "
                "discovery (the recommendation sets impute='var_em')."
            )
    if data["constant_cols"]:
        warns.append(
            f"Constant column(s) carry no information and should be dropped: "
            f"{data['constant_cols']}."
        )
    if data["n_rows"] < 50:
        warns.append(
            f"Only {data['n_rows']} rows — discovery is unreliable on very short "
            f"series; results should be treated as tentative."
        )
    if data["n_vars"] > data["n_rows"]:
        warns.append(
            "More variables than time steps — consider reducing dimensionality."
        )
    return warns


def _latent_factor_block(arr):
    """Marchenko-Pastur check for broad latent-factor structure.

    Delegates to LUCID's own router (``causalts.confounders.routed_deconf._route``)
    rather than re-deriving the statistic, so this can never drift from the routing
    decision :func:`~causalts.confounders.run_lucid` actually makes, and inherits its
    validated no-factor null instead of a fresh ad-hoc cutoff.

    This yields **positive evidence only**:

    - ``detected=True``  — the residual spectrum carries factor structure above the
      no-factor null, i.e. one or more latent factors load broadly enough to see.
      This covers both regimes LUCID treats as confounded (``"sf"`` and
      ``"pervasive"``), so do not describe it as specifically "pervasive".
    - ``detected=False`` — no such structure. This is **not** "no confounding": a
      latent cause touching only two or three variables produces no dominant
      eigenvalue and is invisible to this test by construction.
    - ``detected=None``  — the check could not run (see the guards below); this is
      deliberately distinct from ``False`` so "did not check" is never read as
      "checked and found nothing".

    Returns
    -------
    dict
        ``{detected, spectral_ratio, tau}``; the latter two are ``None`` whenever
        the check did not run.
    """
    unavailable = {"detected": None, "spectral_ratio": None, "tau": None}
    T, d = arr.shape
    # The statistic is built on VAR(1) least-squares residuals, so skip the inputs
    # that would make the fit raise (non-finite) or return a meaningless number
    # (underdetermined: the design matrix is (T-1) x (d+1)). With d < 3 the top-2
    # eigenvalues are (nearly) the whole trace, so the threshold can never be reached.
    if d < 3 or T < d + 3 or not np.isfinite(arr).all():
        return unavailable
    try:
        from .confounders.routed_deconf import _route

        regime, info = _route(arr, router="auto")
    except Exception:  # a diagnostic must never break the whole report
        return unavailable
    # The statistic is the top-2 share of the trace, so it never exceeds 1. When the
    # threshold (from the residual degrees of freedom, T - d - 2) reaches 1, the test
    # cannot fire on this panel: report "could not check", not "found nothing".
    if not info["tau"] < 1.0:
        return unavailable
    return {
        "detected": regime != "sparse",
        "spectral_ratio": float(info["R"]),
        "tau": float(info["tau"]),
    }


def _gap_fill_warning(facts, gap_filled, n_used, n_rows):
    """Say which checks ran on gap-filled data, and on how many of the ``n_rows``
    rows (see :func:`_gap_filled`)."""
    if not gap_filled:
        return []
    ran = [
        label
        for key, label in (
            ("linearity", "linearity"),
            ("variance_dependence", "variance-dependence"),
            ("latent_factor", "latent-factor"),
        )
        if (
            facts[key]["n_tested"] > 0
            if key == "linearity"
            else facts[key]["detected"] is not None
        )
    ]
    if not ran:
        return []
    checks = (", ".join(ran[:-1]) + " and " + ran[-1] if len(ran) > 1 else ran[0]) + (
        " checks" if len(ran) > 1 else " check"
    )
    parts = []
    if gap_filled in ("interpolated", "both"):
        parts.append("the missing values linearly interpolated")
    if n_used < n_rows:
        parts.append(
            f"{n_rows - n_used} of {n_rows} rows (before a series starts or after it "
            "ends) left out"
        )
    return [
        f"The {checks} ran with {' and '.join(parts)}, so treat the result as "
        "approximate."
    ]


def _linearity_block(lin, var_names, max_lag):
    """``facts["linearity"]`` from a :func:`check_linearity` result.

    ``is_nonlinear`` is the global polynomial test (Simes over every pair and
    lag ``1..max_lag``, given the full linear past) when it ran, otherwise the
    share of pairs RESET rejects at lags ``0..max_lag`` (``> 0.2``).
    ``global_pvalue`` is ``None`` when the polynomial test did not run
    (``max_lag`` 0, too few complete rows, or only binary or constant causes);
    ``strongest`` names its most
    significant pair, as ``"X (t-lag) -> Y"``, when that test rejects (else
    ``None``).
    """
    g = lin["global_pvalue"]
    s = lin["strongest"]
    return {
        "fraction_nonlinear": float(lin["fraction_nonlinear"]),
        "is_nonlinear": bool(lin["is_nonlinear"]),
        "n_tested": int(lin["n_tested"]),
        "global_pvalue": float(g) if np.isfinite(g) else None,
        "strongest": (
            f"{var_names[s['x']]} (t-{s['lag']}) -> {var_names[s['y']]}"
            if s is not None
            else None
        ),
        "max_lag": int(max_lag),
        "control_lag": int(lin["control_lag"]),
    }


def _variance_dependence_block(arr, var_names, max_lag):
    """``facts["variance_dependence"]``: lagged parents that move only the noise scale.

    Wraps :func:`~causalts.utils.heteroskedasticity.check_variance_dependence`.
    ``detected`` is None when the check did not run, which -- like the
    latent-factor block -- means "not checked", not "none". ``reason`` says why:
    ``"not_applicable"`` (``max_lag`` 0 or fewer than 2 variables: no lagged
    cross pairs), ``"too_large"`` (``d * (d - 1) * T`` above
    ``_VARIANCE_CHECK_BUDGET``) or ``"unavailable"`` (too many missing values --
    over ``_GAP_FILL_MAX_MISSING`` of all values or ``_GAP_FILL_MAX_COL_MISSING``
    of a column, or too few rows left once the ends are dropped; see
    :func:`_gap_filled` -- an infinite value, too few rows,
    degenerate columns); it is None when the check ran.
    """
    T, d = arr.shape

    def _not_run(reason):
        return {"detected": None, "n_pairs": 0, "pairs": [], "reason": reason}

    if int(max_lag) < 1 or d < 2:
        return _not_run("not_applicable")
    if d * (d - 1) * T > _VARIANCE_CHECK_BUDGET:
        return _not_run("too_large")  # keep inspect cheap
    try:
        res = check_variance_dependence(
            arr,
            max_lag=int(max_lag),
            test_lags=min(int(max_lag), _VARIANCE_CHECK_TEST_LAGS),
        )
    except Exception:  # a diagnostic must never break the whole report
        return _not_run("unavailable")
    if res["detected"] is None:
        return _not_run("unavailable")
    flagged = sorted(
        (r for r in res["results"] if r["is_variance_parent"]),
        key=lambda r: -r["partial_r2"],
    )
    return {
        "detected": bool(res["detected"]),
        "n_pairs": int(res["n_significant"]),
        "pairs": [f"{var_names[r['x']]} -> {var_names[r['y']]}" for r in flagged[:5]],
        "reason": None,
    }


def recommend_config(facts, data):
    """Map measured facts to a discovery configuration (pure, deterministic).

    Parameters
    ----------
    facts : dict
        The ``facts`` block from :func:`inspect_df`.
    data : dict
        The ``data`` block from :func:`inspect_df`.

    Returns
    -------
    dict with keys ``algorithm``, ``ci_test``, ``refine``, ``refine_params``,
    ``include_C``, ``c_preset``, ``max_lag``, ``params``, ``rationale``.

    Notes
    -----
    The rule, in order:

    - **Discovery** is always CDNOTS: its cost in ``d`` is set by the CI test, not
      by the algorithm, so there is no dimension cut-off.
    - **CI test.** Discrete/mixed columns -> ``cmiknn-mixed``. Otherwise, if
      variance-only parents were detected -> ``rcot`` (full conditional
      independence, sees dependence through the variance). Otherwise nonlinear ->
      ``raft`` (fast, conditional-mean only), linear -> ``parcorr``.
      ``facts["linearity"]["is_nonlinear"]`` comes from
      :func:`~causalts.utils.linearity.check_linearity` (see
      :func:`_linearity_block`): one significant lagged pair after correcting
      for all lagged pairs is enough.
    - **Refinement** (``refine``, optional second step on the CDNOTS graph, with
      keyword arguments ``refine_params``): ``"grace"`` when variance-only parents
      were detected (its gated model keeps them, via ``grow_variance``), else
      ``"reap"`` (regression-based, no training). Both refine lagged edges only:
      REAP gets ``contemporaneous=True`` to re-add lag-0 edges; GRACE returns
      no lag-0 edges, so put the CDNOTS graph's back with :func:`merge_lag0`.
      With missing values, ``refine_params`` adds ``impute="var_em"`` (both
      need complete data). ``refine`` is ``None`` when ``max_lag`` is 0.
    """
    d = data["n_vars"]
    T = data["n_rows"]
    nonlinear = facts["linearity"]["is_nonlinear"]
    stat = facts["stationarity"]
    nonstationary = len(stat["nonstationary_cols"]) > 0
    form = stat["form"]
    has_discrete = len(data["discrete_cols"]) > 0
    max_lag = facts["suggested_max_lag"]
    vd = facts.get("variance_dependence") or {}
    variance_parents = vd.get("detected") is True

    reasons = [f"CDNOTS (d={d}, T={T}; its cost in d is set by the CI test)"]
    not_run = (
        {
            "too_large": (
                "variance-dependence check skipped (too large for the pre-flight check), "
                "so variance-only parents are not ruled out; run "
                "causalts.utils.heteroskedasticity.check_variance_dependence directly"
            ),
            "unavailable": (
                "variance-dependence check could not run (too few rows, degenerate "
                "columns, an infinite value, or too many missing values: over "
                f"{_GAP_FILL_MAX_MISSING:.0%} of all values or "
                f"{_GAP_FILL_MAX_COL_MISSING:.0%} of a column, or under "
                f"{_GAP_FILL_MIN_ROWS_KEPT:.0%} of the rows left once the rows before a "
                "series starts or after it ends are dropped), so variance-only parents "
                "are not ruled out"
            ),
        }.get(vd.get("reason"))
        if vd.get("detected") is None
        else None
    )
    if not_run:
        reasons.append(not_run)

    # --- CI test ---
    if has_discrete:
        ci_test = "cmiknn-mixed"
        reasons.append("discrete/mixed columns → cmiknn-mixed (discrete-aware)")
    elif variance_parents:
        ci_test = "rcot"
        reasons.append(
            f"variance-only parents detected ({vd['n_pairs']} pairs) → rcot "
            "(mean-only tests such as raft/parcorr cannot see them)"
        )
    elif nonlinear:
        ci_test = "raft"
        strongest = facts["linearity"].get("strongest")
        where = f" (strongest: {strongest})" if strongest else ""
        reasons.append(f"nonlinear{where} → raft (fast; conditional-mean dependence)")
    else:
        ci_test = "parcorr"
        if data.get("n_vars", 2) < 2:
            # No pairs, so nothing to test; not a failed test.
            reasons.append(
                "fewer than two numeric columns → pairwise linearity not tested; "
                "parcorr by default"
            )
        elif facts["linearity"].get("n_tested", 1) == 0:
            # Same choice as before, but not evidence of linearity.
            reasons.append(
                "linearity could not be tested → parcorr by default (check "
                "linearity, or pick a nonlinear test such as raft)"
            )
        else:
            reasons.append("approximately linear → parcorr")

    # --- refinement of the CDNOTS graph (optional second step) ---
    # Both refinements refine lagged edges only. REAP can re-add lag-0 edges
    # (contemporaneous=True); GRACE's are put back with merge_lag0.
    if max_lag < 1:
        refine, refine_params = None, {}
        reasons.append("max_lag=0 → no refinement (both refine lagged edges)")
    elif variance_parents:
        refine, refine_params = "grace", {}
        reasons.append(
            "refine lagged edges with GRACE (its gated model keeps variance-only "
            "parents); it drops lag-0 edges, so put the CDNOTS graph's back with "
            "causalts.inspection.merge_lag0"
        )
    else:
        refine, refine_params = "reap", {"contemporaneous": True}
        reasons.append(
            "refine with REAP (regression-based, no training; contemporaneous=True "
            "re-adds lag-0 edges)"
        )
    # Missing values: impute (VAR-EM) in both steps. The refinements need
    # complete data, and CDNOTS's nonstationarity orientation abstains on the
    # non-finite scores missing values produce.
    params = {}
    if data["missing_by_col"]:
        params["impute"] = "var_em"
        if refine is not None:
            refine_params = {**refine_params, "impute": "var_em"}
        reasons.append("missing values → impute them (VAR-EM) in every step")

    # --- C node (nonstationarity) ---
    include_C = bool(nonstationary)
    if include_C:
        c_preset = {
            "seasonal": "linear+sin",
            "curved": "linear+quad",
        }.get(form, "linear")
        reasons.append(
            f"nonstationary ({stat['fraction_nonstationary']:.0%} of cols, "
            f"form={form}) → include C node ({c_preset})"
        )
    else:
        c_preset = "linear"

    # --- latent confounding (advisory only) ---
    # Deliberately does not influence algorithm/ci_test/include_C: LUCID is orthogonal
    # post-discovery correction, not an alternative discovery algorithm. And the nudge
    # fires only on a positive detection -- `detected` False/None cannot rule out
    # sparse (few-variable) confounding, so silence is the honest default.
    lf = facts.get("latent_factor") or {}
    if lf.get("detected") is True:
        reasons.append(
            f"latent factor detected (R={lf['spectral_ratio']:.2f} vs "
            f"tau={lf['tau']:.2f}) → consider res.deconfound() after discovery"
        )

    return {
        "algorithm": "cdnots",
        "ci_test": ci_test,
        "refine": refine,
        "refine_params": refine_params,
        "include_C": include_C,
        "c_preset": c_preset,
        "max_lag": int(max_lag),
        "params": params,
        "rationale": "; ".join(reasons),
    }


def _cost_class(algorithm, ci_test, d, T):
    from .ci_tests import resolve_ci_test

    spec = resolve_ci_test(ci_test)
    ci_test = spec.name
    if d > _HIGH_DIM or spec.expensive or algorithm in _EXPENSIVE_ALGORITHMS:
        return "expensive"
    if d > 8 or ci_test in _MODERATE_CI_TESTS:
        return "moderate"
    return "cheap"


def _warn_infinite(numeric, arr):
    """Warn that infinite values switch off the latent-factor and
    variance-dependence checks (they need finite input; see ``_gap_filled``).

    Returns the notice as a one-item list for the report's ``warnings`` (so
    JSON / CLI consumers see it too), or ``[]`` when every value is finite.
    """
    inf_cols = np.isinf(arr).any(axis=0)
    if not inf_cols.any():
        return []
    names = [str(c) for c, bad in zip(numeric.columns, inf_cols) if bad]
    message = (
        f"inspect: column(s) {names} hold infinite values, so the latent-factor "
        "and variance-dependence checks do not run (their facts hold None / "
        "'unavailable'). Replace the infinities, e.g. with "
        "df.replace([np.inf, -np.inf], np.nan), to run them."
    )
    warnings.warn(message, UserWarning, stacklevel=external_stacklevel())
    return [message]


def _duplicate_columns_error(duplicated):
    return ValueError(
        f"inspect needs unique column names; duplicated: "
        f"{[str(c) for c in duplicated]}. Rename them first."
    )


def inspect_df(df, max_lag=None):
    """Inspect an in-memory time-series DataFrame and recommend a configuration.

    Parameters
    ----------
    df : pandas.DataFrame
        Time series of shape (T, d); columns are variables.
    max_lag : int, optional
        Override the suggested max lag; otherwise it is inferred from the
        partial autocorrelation (see :func:`_suggested_max_lag`).

    Returns
    -------
    dict
        ``{schema_version, data, facts, recommendation, cost_class, warnings}``
        (see module docstring / DESIGN Q5 for the contract).

    Raises
    ------
    NoNumericColumnsError
        If no numeric column is left once non-numeric columns (dates, labels,
        timedeltas) are dropped. Subclass of ``ValueError``.
    ValueError
        If two columns share a name (duplicated datetime or timedelta
        columns, which are left out anyway, are allowed; duplicated string or
        category columns are not), or ``max_lag`` is negative.
    TypeError
        If ``max_lag`` is not a number.
    """
    if max_lag is not None:
        try:
            negative = max_lag < 0
        except TypeError:
            raise TypeError(
                f"max_lag must be a non-negative integer or None, got "
                f"{type(max_lag).__name__} {max_lag!r}"
            ) from None
        if negative:
            raise ValueError(f"max_lag must be >= 0, got {max_lag}")
    # Booleans become 0/1 (numeric_frame). Any other non-numeric column (a
    # date, a label) is left out of everything, since discrete detection fails
    # on strings and discovery cannot read it either, and named in a warning.
    duplicated = df.columns[df.columns.duplicated()].unique()
    try:
        df = numeric_frame(df)
    except (ValueError, TypeError, AttributeError) as exc:
        if not len(duplicated):
            raise
        # With a duplicated name, df[c] is a frame, which numeric_frame's
        # per-column checks cannot read.
        raise _duplicate_columns_error(duplicated) from exc
    left_out = non_numeric_columns(df)
    non_numeric = [str(c) for c in left_out]
    if left_out:
        df = df.drop(columns=left_out)
    if df.shape[1] == 0:
        raise NoNumericColumnsError(
            f"inspect found no numeric columns (non-numeric, left out: "
            f"{non_numeric}). Encode or convert them (e.g. strip thousands "
            f"separators)."
        )
    if df.columns.duplicated().any():
        # Column lookups by name would return frames, not series.
        raise _duplicate_columns_error(df.columns[df.columns.duplicated()].unique())
    data = _data_block(df)

    # Facts are measured on the numeric, non-constant columns.
    numeric = df.select_dtypes(include=[np.number])
    arr = numeric.to_numpy(dtype=np.float64)
    infinite_warning = _warn_infinite(numeric, arr)

    suggested = max_lag if max_lag is not None else _suggested_max_lag(arr)
    # The linearity check's polynomial test and the two checks below fit lagged
    # models on complete rows; give them a gap-filled copy so a few missing
    # values do not switch them off.
    check_arr, gap_filled = _gap_filled(arr)
    lin_lag = min(int(suggested), _LINEARITY_MAX_LAG)
    lin = check_linearity(
        check_arr if gap_filled else numeric,
        max_lag=lin_lag,
        control_lag=max(_LINEARITY_CONTROL_LAG, int(suggested)),
    )
    stat = check_stationarity_observed(numeric)
    form = detect_trend_form(numeric)

    facts = {
        "linearity": _linearity_block(lin, [str(c) for c in numeric.columns], lin_lag),
        "stationarity": {
            "fraction_nonstationary": float(stat["fraction_nonstationary"]),
            "nonstationary_cols": [str(c) for c in stat["nonstationary_cols"]],
            "form": form,
        },
        "suggested_max_lag": int(suggested),
        "latent_factor": _latent_factor_block(check_arr),
        "variance_dependence": _variance_dependence_block(
            check_arr, [str(c) for c in numeric.columns], suggested
        ),
    }

    recommendation = recommend_config(facts, data)
    cost_class = _cost_class(
        recommendation["algorithm"],
        recommendation["ci_test"],
        data["n_vars"],
        data["n_rows"],
    )

    return {
        "schema_version": SCHEMA_VERSION,
        "data": data,
        "facts": facts,
        "recommendation": recommendation,
        "cost_class": cost_class,
        "warnings": _warnings(df, data, non_numeric)
        + infinite_warning
        + _gap_fill_warning(facts, gap_filled, len(check_arr), len(arr))
        + (
            [
                "Linearity could not be tested (no RESET test gave a p-value), so "
                "the data were not checked for nonlinearity."
            ]
            # With fewer than two columns there is no pair to test (the
            # rationale says so); this warning is for tests that failed.
            if lin["n_tested"] == 0 and data["n_vars"] >= 2
            else []
        )
        + (
            [
                "The polynomial nonlinearity test could not run (max_lag=0, too "
                "few complete rows for its design, or only binary or constant "
                "causes), so nonlinearity was judged by "
                "the RESET share (more than 20% of pairs). That rule misses single "
                "nonlinear links and over-flags trending or heavy-tailed data."
            ]
            if lin["n_tested"] > 0
            and data["n_vars"] >= 2
            and facts["linearity"]["global_pvalue"] is None
            else []
        ),
    }


_MIXED_UNSUPPORTED = (
    "ci_test='cmiknn-mixed' is not supported for algorithm={algorithm!r}, "
    "which does not track which columns are discrete; use 'cdnots', 'cdnots+', "
    "'grace' or 'reap'."
)


def discover_df(
    df,
    algorithm="cdnots",
    ci_test=None,
    max_lag=3,
    include_C=False,
    c_preset="linear",
    alpha=None,
    device=None,
    **kwargs,
):
    """Run causal discovery on an in-memory DataFrame (Python twin of the CLI).

    Dispatches to the chosen algorithm, constructing the CI test by name, and
    returns the algorithm's result object (all expose ``.cg_tig``). Extra
    keyword args pass through to the underlying ``run_*`` function. For files,
    prefer the CLI; this is the no-temp-file path for notebooks/sessions.

    GRACE, GRACE-SS and REAP build their CDNOTS candidate graph on their own
    (transformed) data, so for them a named ``ci_test`` is turned into the
    ``ci_test_class`` factory they call, as the CLI does.

    The score-based methods ``"lges"``, ``"tges"``, ``"ges"``,
    ``"lasso-var"``, ``"granger"`` and ``"varlingam"`` run through
    :func:`~causalts.baselines.run_baseline` and return a
    :class:`~causalts.baselines.BaselineResult`; they take no ``ci_test``,
    ``include_C``, ``c_preset`` or ``alpha`` (``device`` is ignored), and
    ``**kwargs`` carries their own options (``mode``, ``lambda_value``,
    ``cv_folds``, ``threshold``).

    The tigramite algorithms ``"pcmci"``, ``"pcmciplus"`` and ``"lpcmci"``
    (optional extra ``tigramite``) run through
    :func:`~causalts.tigramite_result.run_tigramite_algorithm` and return a
    :class:`~causalts.tigramite_result.TigramiteResult`. ``ci_test=None``
    means the causal-ts ``"parcorr"`` (ParCorr); causal-ts names (``"cmiknn"``,
    ...) run through an adapter, and ``"tigramite:<name>"``
    (or a name only tigramite has, such as ``"gpdc"``) runs tigramite's own
    test. ``alpha`` sets PCMCI's ``alpha_level`` and
    PCMCI+/LPCMCI's ``pc_alpha``; they take no ``include_C`` or ``c_preset``.
    ``impute`` / ``impute_kwargs`` go to ``run_pcmci`` / ``run_pcmciplus``
    (``None``, ``"pairwise_complete"``, ``"mi"``, ``"var_em"``); LPCMCI takes
    ``"var_em"`` only.

    Any other name registered with
    :func:`~causalts.algorithms.register_algorithm` (or installed as an
    entry-point plugin) runs through :func:`~causalts.algorithms.run_algorithm`
    with the named CI test, ``max_lag`` and ``**kwargs``, as the CLI does. It
    takes no ``include_C`` or ``c_preset``, ``alpha`` only sizes a ``"dfcit"``
    CI test's null, and ``device`` only places the CI test; to give a plugin
    its own argument with one of those names, call
    :func:`~causalts.algorithms.run_algorithm` directly.

    To run a recommendation from :func:`recommend_config`, call
    ``discover_df(df, algorithm=rec["algorithm"], ci_test=rec["ci_test"], ...,
    **rec["params"])`` for the CDNOTS graph (``params`` carries
    ``impute="var_em"`` when the data have gaps), or
    ``algorithm=rec["refine"], **rec["refine_params"]`` (with the same
    ``ci_test``, ``max_lag``, ``include_C`` and ``c_preset``) to build that same
    CDNOTS candidate and refine it in one call. Skip the refinement when
    ``rec["refine"]`` is None (``max_lag`` 0). GRACE refines lagged edges only:
    put back the CDNOTS graph's lag-0 edges with :func:`merge_lag0`.

    Parameters
    ----------
    ci_test : str, optional
        Registered CI-test name (see :func:`~causalts.ci_tests.list_ci_tests`).
        ``None`` (default) means ``"parcorr"`` for CDNOTS/Cedar, and each
        refinement's own default (partial correlation) for GRACE/REAP. For
        PCMCI/PCMCI+/LPCMCI see above (``"tigramite:<name>"`` for tigramite's tests).
    alpha : float, optional
        Significance level. ``None`` (default) means "use the algorithm's own
        default" — 0.05 for CDNOTS and GRACE's skeleton, 0.01 for CDNOTS+ and
        Cedar's ``alpha_cond1`` / ``alpha_cond2``. Passing a float applies it
        to all of them.
    device : str, optional
        Device of the CI test (``None``, the default, means ``"cpu"``). For GRACE
        and GRACE-SS it is also passed on for the gated model; ``None`` lets them
        pick (CUDA if available).
    include_C : bool, default False
        Add the C nonstationarity node. Applied uniformly here, so the default
        is off for every algorithm — note that calling
        :func:`~causalts.grace.gated_discovery.run_cdnots_gated` directly
        defaults it to True instead. To put C into GRACE's gated model as well
        as its skeleton, pass ``include_C_in_model=True`` through ``**kwargs``.

    Raises
    ------
    ValueError
        If ``algorithm`` is unknown (the message lists the registered names);
        if ``ci_test``, ``include_C=True``, a ``c_preset`` or ``alpha`` is
        passed to a score-based method; if ``include_C=True``, a ``c_preset``
        or ``alpha`` (other than with ``ci_test="dfcit"``) is passed to a
        registered plugin; if both ``ci_test`` and ``ci_test_class``
        are passed; if ``ci_test`` is passed to GRACE-SS with
        ``use_ci_skeleton=False``; or if ``ci_test="cmiknn-mixed"`` is used
        with CEDAR or GRACE-SS, which do not track discrete columns.
    NonNumericColumnsError
        If a column holds text or categories that do not convert to numbers
        (subclass of both ``ValueError`` and ``TypeError``).
    """
    df = numeric_frame(df)
    _raise_unreadable_columns(df)
    from .baselines import BASELINE_ALGORITHMS, run_baseline

    if algorithm in BASELINE_ALGORITHMS:
        bad = [
            name
            for name, given in (
                ("ci_test", ci_test is not None),
                ("include_C", include_C),
                ("c_preset", c_preset != "linear"),
                ("alpha", alpha is not None),
            )
            if given
        ]
        if bad:
            raise ValueError(
                f"{', '.join(bad)} {'does' if len(bad) == 1 else 'do'} not apply "
                f"to algorithm={algorithm!r}: it takes no CI test, C node or "
                "significance level."
            )
        impute = kwargs.pop("impute", None)
        impute_kwargs = kwargs.pop("impute_kwargs", None) or {}
        if impute not in (None, "var_em"):
            raise ValueError(
                f"impute={impute!r} does not apply to algorithm={algorithm!r}; "
                "use impute='var_em'."
            )
        if impute == "var_em" and df.isna().any().any():
            from .imputation import var_em_impute

            df = var_em_impute(df, **impute_kwargs)
        return run_baseline(algorithm, df, max_lag, **kwargs)
    from .tigramite_result import TIGRAMITE_ALGORITHMS, run_tigramite_algorithm

    if algorithm in TIGRAMITE_ALGORITHMS:
        if include_C or c_preset != "linear":
            raise ValueError(
                f"include_C and c_preset do not apply to algorithm={algorithm!r}."
            )
        # impute / impute_kwargs stay in kwargs: run_tigramite_algorithm hands
        # them to run_pcmci / run_pcmciplus, or applies var_em for LPCMCI.
        return run_tigramite_algorithm(
            algorithm,
            df,
            max_lag,
            ci_test=ci_test,
            alpha=alpha,
            device=device or "cpu",
            **kwargs,
        )
    test_device = device or "cpu"
    from .ci_tests import resolve_ci_test

    spec = resolve_ci_test(ci_test) if isinstance(ci_test, str) else None
    mixed = spec is not None and spec.auto_discrete_cols
    # dfcit sizes its block-shuffle null from alpha (so p < alpha is reachable).
    # Mirror how each engine resolves its thresholds below (unset: engine default).
    if algorithm == "cedar":
        # Cedar's only unconditional tests are Cond1, judged at alpha_cond1.
        ci_alphas = [kwargs.get("alpha_cond1", alpha if alpha is not None else 0.01)]
    elif algorithm == "cdnots+":
        ci_alphas = [alpha if alpha is not None else 0.01, kwargs.get("alpha_mci")]
    elif algorithm == "grace-ss":
        ci_alphas = [kwargs.get("ci_alpha", alpha)]
    else:
        ci_alphas = [alpha]
    ci_alphas = [a for a in ci_alphas if a is not None]
    ci_kw = (
        {"alpha": min(ci_alphas)}
        if spec and spec.name == "dfcit" and spec.builtin and ci_alphas
        else {}
    )
    if algorithm in ("cdnots", "cdnots+"):
        from .cdnots.phase3_utils import run_cdnots, run_cdnots_plus
        from .ci_tests import create_ci_test

        fn = run_cdnots if algorithm == "cdnots" else run_cdnots_plus
        if alpha is not None:
            kwargs["alpha"] = alpha
        return fn(
            df=df,
            indep_test=create_ci_test(
                ci_test or "parcorr", df.values, device=test_device, **ci_kw
            ),
            num_lags=max_lag,
            include_C=include_C,
            c_preset=c_preset,
            **kwargs,
        )
    if algorithm == "cedar":
        from .cedar.discovery import run_cedar
        from .ci_tests import create_ci_test

        if mixed:
            raise ValueError(_MIXED_UNSUPPORTED.format(algorithm=algorithm))

        if alpha is not None:
            kwargs.setdefault("alpha_cond1", alpha)
            kwargs.setdefault("alpha_cond2", alpha)
        return run_cedar(
            df=df,
            ci_test=create_ci_test(
                ci_test or "parcorr", df.values, device=test_device, **ci_kw
            ),
            max_lag=max_lag,
            include_C=include_C,
            c_preset=c_preset,
            **kwargs,
        )
    if algorithm in ("grace", "grace-ss", "reap"):
        from .ci_tests import create_ci_test
        from .grace.gated_discovery import run_cdnots_gated, run_stability_selection
        from .grace.runners import run_reap

        # The refinements instantiate the candidate-graph test themselves, on
        # their transformed data: hand them a factory for the named test.
        if ci_test is not None:
            if "ci_test_class" in kwargs:
                raise ValueError(
                    "pass either ci_test (a name) or ci_test_class, not both"
                )
            if algorithm == "grace-ss":
                if mixed:
                    # Its CI skeleton rank-transforms every column first, which
                    # hides the discrete ones from the test.
                    raise ValueError(_MIXED_UNSUPPORTED.format(algorithm=algorithm))
                # GRACE-SS only builds a candidate graph (and so calls the test)
                # with its CI skeleton.
                if kwargs.get("use_ci_skeleton") is False:
                    raise ValueError(
                        "ci_test is only used by GRACE-SS's CI skeleton; drop "
                        "use_ci_skeleton=False or ci_test."
                    )
                kwargs["use_ci_skeleton"] = True
            name = ci_test
            kwargs["ci_test_class"] = lambda data, **_: create_ci_test(
                name, data, device=test_device, **ci_kw
            )
        if algorithm in ("grace", "grace-ss") and device is not None:
            kwargs.setdefault("device", device)
        if algorithm in ("grace", "reap"):
            if alpha is not None:
                kwargs["alpha"] = alpha
        else:
            if alpha is not None:
                kwargs.setdefault("ci_alpha", alpha)
            # grace-ss reaches C only through its CI skeleton; without one
            # there is nowhere to put the node.
            if include_C and not kwargs.get("use_ci_skeleton", False):
                raise ValueError(
                    "include_C=True requires use_ci_skeleton=True for "
                    "algorithm='grace-ss' (stability selection has no C node of "
                    "its own). Pass use_ci_skeleton=True, or use "
                    "algorithm='grace'."
                )
        fn = {
            "grace": run_cdnots_gated,
            "grace-ss": run_stability_selection,
            "reap": run_reap,
        }[algorithm]
        return fn(
            df,
            max_lag=max_lag,
            include_C=include_C,
            c_preset=c_preset,
            **kwargs,
        )
    from .algorithms import list_algorithms, run_algorithm

    registered = list_algorithms()
    if algorithm in registered:
        bad = [
            name
            for name, given in (
                ("include_C", include_C),
                ("c_preset", c_preset != "linear"),
                (
                    "alpha",
                    alpha is not None
                    and not (spec and spec.name == "dfcit" and spec.builtin),
                ),
            )
            if given
        ]
        if bad:
            raise ValueError(
                f"{', '.join(bad)} {'is' if len(bad) == 1 else 'are'} not passed "
                f"to plugin algorithm={algorithm!r}; to give the plugin its own "
                "argument of that name, call causalts.algorithms.run_algorithm."
            )
        from .ci_tests import create_ci_test

        return run_algorithm(
            algorithm,
            df,
            create_ci_test(
                ci_test or "parcorr", df.values, device=test_device, **ci_kw
            ),
            max_lag,
            **kwargs,
        )
    raise ValueError(
        f"unknown algorithm {algorithm!r}; available: {', '.join(registered)}"
    )
