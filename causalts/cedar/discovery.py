# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""CEDAR — Causal Edge Discovery for AutoRegressive time series."""

from __future__ import annotations

import logging
import numbers
import warnings

import numpy as np
import pandas as pd

from .._warnings import external_stacklevel
from ..ci_tests.cit_test import CIUntestableError, sample_adequate
from ..utils.helpers import normalize_nullable_numeric
from .lag_selection import (
    LAG_METHODS,
    T_TEST_LAG_METHODS,
    compute_lag_importance,
    compute_lag_pvalues,
    select_all_significant_lags,
    select_lags,
)
from .result import CedarResult

logger = logging.getLogger(__name__)

_LAG_PVALUE_METHODS = {"t_test", "circular_shift", "permutation"}
_NORMALIZE_CHOICES = {"minmax", "zscore", None}
_MULTI_LAG_KEEP_CHOICES = {"first", "all"}
_DIRECTION_METHODS = {"dcor", "cross_lag"}


def _normalize(
    data: np.ndarray, method: str = "minmax", ref: np.ndarray | None = None
) -> np.ndarray:
    """Normalise ``data`` column-wise with constants taken from ``ref``.

    ``ref`` defaults to ``data``. Imputed copies pass the observed data as
    ``ref`` so their observed cells map to exactly the observed values.
    """
    ref = data if ref is None else ref
    if method == "minmax":
        mins = np.nanmin(ref, axis=0, keepdims=True)
        maxs = np.nanmax(ref, axis=0, keepdims=True)
        denom = maxs - mins
        denom[denom == 0] = 1.0
        return (data - mins) / denom
    elif method == "zscore":
        mean = np.nanmean(ref, axis=0, keepdims=True)
        std = np.nanstd(ref, axis=0, keepdims=True)
        std[std == 0] = 1.0
        return (data - mean) / std
    return data.copy()


def _slice_len(n_rows: int, spec: tuple) -> int:
    """Length of ``data[start:stop, col]`` for ``spec = (start, stop, col)``."""
    return len(range(n_rows)[spec[0] : spec[1]])


def _compute_children_mask(
    lag_importance: np.ndarray,
    direction_threshold: float,
    include_lag0: bool,
    direction_method: str = "dcor",
    data: np.ndarray | None = None,
    c_start: int | None = None,
) -> np.ndarray:
    """Identify potential children of each variable.

    Returns a boolean mask where ``mask[i, j] = True`` means variable i
    is a potential child of variable j (so i should not be tested as a
    cause of j, and should not appear in the conditioning set for j's causes).

    Parameters
    ----------
    direction_method : str
        ``"dcor"`` (default) — asymmetry of max lag-importance (dcor or
        whatever was used for ``lag_importance``). Fast but susceptible to
        hub indirect-path inflation.
        ``"cross_lag"`` — asymmetry of lag-1 cross-correlation:
        |corr(X_j(t-1), X_i(t))| vs |corr(X_i(t-1), X_j(t))|. More
        temporally specific; less affected by hub structure because it uses
        a single fixed lag rather than max over all lags.
    data : ndarray, shape (T, d), optional
        Required when ``direction_method="cross_lag"``.
    c_start : int, optional
        Index of the first C (nonstationarity) column. C columns are exogenous
        causes, never children: their rows of the mask are cleared. Without
        this, a C node that drives a trending variable scores low as a cause
        and high as an effect, and the filter dropped every C -> X edge.
    """
    mask = _children_mask(
        lag_importance, direction_threshold, include_lag0, direction_method, data
    )
    if c_start is not None:
        mask[c_start:, :] = False
    return mask


def _children_mask(
    lag_importance, direction_threshold, include_lag0, direction_method, data
):
    """Children mask of :func:`_compute_children_mask`, before the C rows."""
    if direction_method == "cross_lag":
        if data is None:
            raise ValueError("data must be provided for direction_method='cross_lag'")
        T, d = data.shape
        # A[j, i] = |corr(X_j(t-1), X_i(t))| — how strongly j at lag-1 predicts i
        A = np.zeros((d, d))
        for j in range(d):
            for i in range(d):
                if i == j:
                    continue
                r = np.corrcoef(data[:-1, j], data[1:, i])[0, 1]
                A[j, i] = abs(r) if np.isfinite(r) else 0.0
        mask = np.zeros((d, d), dtype=bool)
        for i in range(d):
            for j in range(d):
                if i == j:
                    continue
                if A[j, i] > 0.02 and A[i, j] > 0.02:
                    ratio = A[j, i] / A[i, j]
                    if ratio > direction_threshold:
                        mask[i, j] = True  # i is a child of j
        return mask

    # Default: dcor asymmetry (original behaviour)
    d = lag_importance.shape[0]
    sl = slice(None) if include_lag0 else slice(1, None)
    M = lag_importance[:, :, sl].max(axis=2)
    mask = np.zeros((d, d), dtype=bool)
    for i in range(d):
        for j in range(d):
            if i == j:
                continue
            if M[j, i] > 0.02 and M[i, j] > 0.02:
                # j causes i more than i causes j → i is child of j
                ratio = M[j, i] / M[i, j] if M[i, j] > 0 else 0.0
                if ratio > direction_threshold:
                    mask[i, j] = True
    return mask


def _max_trend_corr(x: np.ndarray) -> float:
    """Largest |corr(column, time index)| over the columns of ``x`` (NaN-aware)."""
    t = np.arange(x.shape[0], dtype=float)
    best = 0.0
    for col in x.T:
        ok = np.isfinite(col)
        if ok.sum() < 3 or np.ptp(col[ok]) == 0:
            continue
        best = max(best, abs(np.corrcoef(col[ok], t[ok])[0, 1]))
    return best


def _warn_max_prune_path(value):
    """Warn that ``max_prune_path`` is ignored; return None to pass on."""
    if value is not None:
        warnings.warn(
            "max_prune_path is deprecated and has no effect: Cedar prunes with "
            "MCI tests, not path lengths. It will be removed in a future release.",
            DeprecationWarning,
            stacklevel=external_stacklevel(),
        )
    return None


def _relative_edge(edge, required):
    """``(cause, effect, cause_lag, effect_lag)`` -> Cedar's ``(cause, effect, lag)``
    with ``lag = cause_lag - effect_lag``, as the other algorithms read it. A
    forbid written backwards in time forbids the pair's one edge; a require
    written backwards raises. A 3-tuple, or a ``None`` lag (all lags), passes
    through."""
    if len(edge) < 4:
        return tuple(edge[:3])
    cause, effect, c_lag, e_lag = edge[:4]
    if c_lag is None or e_lag is None:
        return (cause, effect, None)
    lag = int(c_lag) - int(e_lag)
    if lag < 0:
        if required:
            raise ValueError(
                f"required edge {cause}(t-{c_lag}) -> {effect}(t-{e_lag}) "
                "runs backwards in time"
            )
        return (effect, cause, -lag)
    return (cause, effect, lag)


def _warn_edge_lists(forbidden, required):
    """Warn that ``forbidden=`` / ``required=`` are superseded by ``knowledge=``."""
    given = [n for n, v in (("forbidden", forbidden), ("required", required)) if v]
    if given:
        warnings.warn(
            f"{' and '.join(n + '=' for n in given)} is deprecated; pass a "
            "CausalKnowledge as knowledge= instead (forbid_edge / require_edge; "
            "lag=None maps to lags=None, and a required lag=None to "
            "quantifier='all'). It will be removed in 0.31.",
            DeprecationWarning,
            stacklevel=external_stacklevel(),
        )


def _check_edge_list(edges, which, names, cedar):
    """Validate a deprecated ``forbidden=`` / ``required=`` list strictly, as
    :meth:`CausalKnowledge.compile` validates ``knowledge=``: each entry a
    ``(cause, effect, lag)`` triple naming known variables, ``lag`` ``None``
    or an integer (:func:`~causalts.cdnots.ancestral.strict_lag`), never a
    lag-0 self-loop. A required lag must be in ``0..max_lag`` (lag 0 only with
    ``include_lag0``); a forbidden lag outside the searched lags has nothing
    to forbid and is kept as a no-op, as ``compile`` lists such a forbid in
    ``vacuous``. Returns the entries as ``(cause, effect, lag)`` with ``lag``
    an ``int`` or ``None``."""
    from ..cdnots.ancestral import strict_lag

    names = list(names)
    out = []
    for entry in edges or []:
        if not isinstance(entry, (tuple, list)) or len(entry) != 3:
            raise ValueError(
                f"{which}= entries are (cause, effect, lag) triples, got {entry!r}"
            )
        cause, effect, lag = entry
        for name in (cause, effect):
            if name not in names:
                raise ValueError(f"{which}= {entry!r}: unknown variable {name!r}")
        if lag is not None:
            lag = strict_lag(lag, f"{which}= {entry!r}: the lag")
            bad = None
            if lag == 0 and cause == effect:
                bad = "a lag-0 self-loop is not an edge"
            elif which == "required" and lag > cedar.max_lag:
                bad = f"lag {lag} exceeds max_lag={cedar.max_lag}"
            elif which == "required" and lag == 0 and not cedar.include_lag0:
                bad = "lag 0 is not searched (include_lag0=False)"
            if bad:
                raise ValueError(f"{which}= {entry!r}: {bad}")
        out.append((cause, effect, lag))
    return out


class Cedar:
    """CEDAR causal discovery algorithm.

    Parameters
    ----------
    df : pd.DataFrame
        Time series data, shape (T, d).
    ci_test : CIT_Base
        Conditional independence test (from ``causalts.ci_tests``).
        Must support ``ci_test.data = array`` and
        ``ci_test(i, j, cond_set) -> (p_value, statistic)``.
    max_lag : int
        Maximum lag to consider.
    alpha_cond1 : float
        Significance threshold for Condition 1 (dependence).
    alpha_cond2 : float
        Significance threshold for Condition 2 (independence).
    lag_method : str
        Lag importance method: ``"partial_dcor"`` (default, unbiased dcor on
        X_j(t) residualised on X_j(t-1) — best lag accuracy for hub graphs),
        ``"dcor"`` (unbiased U-centered), ``"dcor_biased"``, ``"pearson"``,
        ``"lasso"`` (LassoCV per pair, the lag score of SyPI, Mastakouri et
        al. 2021), or a callable ``metric(source, target) -> float``.
        ``"dcor_biased"``, ``"lasso"`` and a callable have no asymptotic null,
        so they need ``lag_pvalue_method="circular_shift"`` or
        ``"permutation"``. (SyPI itself takes the largest-coefficient lag
        with no significance test; Cedar always tests the lags.)
    lag_pvalue_method : str
        Lag significance testing: ``"t_test"`` (default, ~200x faster,
        no permutation), ``"circular_shift"`` (proper for AR data),
        or ``"permutation"`` (legacy).
    lag_alpha : float
        Significance level for lag selection.
    n_permutations : int
        Permutations for lag significance (only for circular_shift/permutation).
    normalize : str or None
        Data normalization: ``"minmax"``, ``"zscore"``, or ``None`` (``False`` is
        accepted as ``None``).
    filter_children : bool
        Drop a candidate cause that looks like a child of the effect (an
        asymmetry ratio above ``direction_threshold``, see
        ``direction_method``) from its tests and conditioning sets.
        Required edges are exempt.
    direction_threshold : float
        Threshold ratio for child filtering.
    direction_method : str
        Method for children detection: ``"dcor"`` (default, max lag-importance
        asymmetry) or ``"cross_lag"`` (lag-1 cross-correlation asymmetry —
        more robust for hub-heavy scale-free graphs).
    prune : bool
        Whether to prune indirect edges after discovery.
    alpha_mci : float or None
        Separate alpha for MCI pruning (default None → same as alpha_cond2).
        Setting stricter than alpha_cond2 enables permissive discovery + tight
        pruning (e.g. alpha_cond2=0.00001, alpha_mci=0.01 for scale-free graphs).
    sweep_all_lags : bool
        When True, test every lag 1..max_lag for each candidate pair regardless
        of lag-selection significance. CI tests become the sole acceptance gate.
    max_prune_path : None
        Deprecated, has no effect: pruning is MCI-based (``_prune_mci``) and
        never used a path length. Passing a value warns.
    include_lag0 : bool
        Include contemporaneous effects (lag 0).
    multi_lag : bool, default True
        Test every significant lag of a pair, not only the strongest one.
    multi_lag_keep : str, default ``"first"``
        With ``multi_lag``: ``"first"`` keeps the first accepted lag per pair,
        ``"all"`` keeps every accepted lag.
    target_var : str or None, default None
        Column of ``df`` to discover the causes of. Only edges into it are
        searched (O(d)); its effects are not (lag selection also scores the
        target's outgoing pairs, but only for ``filter_children``). ``None``
        runs full discovery.
    n_jobs : int
        Threads for the lag importance scores and the resampling lag
        p-values.
    verbose : bool
        Enable debug logging.
    forbidden : list of tuple, optional
        Deprecated (warns): use ``knowledge=CausalKnowledge().forbid_edge(...)``.
        ``(cause, effect, lag)`` triples of edges never added; ``lag=None``
        forbids the pair at every lag. See :func:`run_cedar`.
    required : list of tuple, optional
        Deprecated (warns): use ``knowledge=CausalKnowledge().require_edge(...)``.
        ``(cause, effect, lag)`` triples added to the graph whatever the CI
        tests say and never pruned; ``lag=None`` adds every lag 1..max_lag.
        See :func:`run_cedar`.
    knowledge : CausalKnowledge, optional
        Edge constraints, compiled once and merged with ``forbidden`` /
        ``required``. A ``require_edge(..., quantifier="any")`` pair has
        every lag of its range tested and always keeps one (see
        :func:`run_cedar`). Path constraints and self-pair constraints raise.
    impute : str or None, default None
        Missing-value strategy: ``None`` / ``"pairwise_complete"`` (drop NaN
        rows per CI test), ``"var_em"`` (one VAR-EM fill before lag
        selection) or ``"mi"`` (experimental: CI tests pooled over multiple
        imputations; lag selection uses the observed data). See
        :func:`run_cedar`.
    impute_kwargs : dict, optional
        Keyword arguments for the imputer (``var_em`` or ``mi``).
    include_C : bool, default False
        Append nonstationarity (C node) columns, built from ``c_preset`` or
        ``c_array``, before normalization. C is a cause only, at lag 0 only,
        never an effect. Lag 0 is then scored in lag selection, but X-X lag 0
        is still searched only with ``include_lag0``.
    c_preset : str, default ``"linear"``
        C basis preset (as in ``run_cdnots``): ``"linear"``,
        ``"linear+quad"``, ``"linear+sin"``, ``"linear+exp"``, ``"step"``,
        ``"step+linear"``. Also names the columns of ``c_array``.
    c_array : ndarray, optional
        Custom C basis, shape ``(T,)`` or ``(T, k)``; replaces the
        ``c_preset`` basis.
    include_autoreg : bool, default True
        Add self-loops ``Xi(t-k) -> Xi(t)`` for ``k = 1..`` each variable's
        AR order (see ``assume_ar1``), except forbidden ones. They are not
        CI tested and never pruned.
    assume_ar1 : bool, default True
        ``True``: AR order 1 for every variable, no estimation. ``False``:
        estimate each variable's AR order (0..max_lag) by BIC; order 0 adds
        no self-loop, and order >= 2 makes Cond2 condition on the deeper
        lags and is reported in ``CedarResult.ar_violations``.
    lag_filter : {None, "ar_relative"}, default None
        ``"ar_relative"`` drops, before the lag significance tests, every
        candidate cause whose peak lag importance for an effect is below
        ``lag_filter_frac`` times the effect's own peak self-lag importance.
        With ``lag_method="partial_dcor"`` (the default) the effect is first
        residualised on its own lag 1, so its self-lag importance is close to
        0 and the filter removes almost nothing (a warning says so); use it
        with a score that keeps the self-lag, such as ``"dcor"``.
    lag_filter_frac : float, default 0.95
        Share of the effect's self-lag importance a cause must reach under
        ``lag_filter="ar_relative"``.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        ci_test,
        max_lag: int,
        *,
        alpha_cond1: float = 0.01,
        alpha_cond2: float = 0.01,
        lag_method: str = "partial_dcor",
        lag_pvalue_method: str = "t_test",
        lag_alpha: float = 0.05,
        n_permutations: int = 200,
        normalize: str | None = "minmax",
        filter_children: bool = False,
        direction_threshold: float = 1.2,
        direction_method: str = "dcor",
        prune: bool = True,
        alpha_mci: float | None = None,
        sweep_all_lags: bool = False,
        max_prune_path: int | None = None,
        include_lag0: bool = False,
        multi_lag: bool = True,
        multi_lag_keep: str = "first",
        target_var: str | None = None,
        n_jobs: int = 1,
        verbose: bool = False,
        forbidden: list | None = None,
        required: list | None = None,
        knowledge=None,
        impute: str | None = None,
        impute_kwargs: dict | None = None,
        include_C: bool = False,
        c_preset: str = "linear",
        c_array: np.ndarray | None = None,
        include_autoreg: bool = True,
        assume_ar1: bool = True,
        lag_filter: str | None = None,
        lag_filter_frac: float = 0.95,
    ):
        if not isinstance(df, pd.DataFrame):
            raise TypeError("df must be a pandas DataFrame")
        if isinstance(max_lag, bool) or not isinstance(max_lag, numbers.Integral):
            raise TypeError(
                f"max_lag must be an integer, got {type(max_lag).__name__} "
                f"{max_lag!r}"
            )
        if max_lag < 1:
            raise ValueError("max_lag must be >= 1")
        if lag_pvalue_method in ("circular_shift", "permutation") and (
            isinstance(n_permutations, bool)
            or not isinstance(n_permutations, numbers.Integral)
        ):
            raise TypeError(
                f"n_permutations must be an integer, got "
                f"{type(n_permutations).__name__} {n_permutations!r}"
            )
        if any(
            isinstance(dt, pd.api.extensions.ExtensionDtype) for dt in df.dtypes
        ) and bool(df.isna().to_numpy().any()):
            # Nullable numeric columns holding pd.NA cannot be cast to float
            # (run() failed with "float() argument must be ... not 'NAType'");
            # convert them as run_cedar does. Frames without missing values
            # are left as they are.
            df = normalize_nullable_numeric(df)
        _IMPUTE_CHOICES = {None, "pairwise_complete", "var_em", "mi"}
        if impute not in _IMPUTE_CHOICES:
            raise ValueError(f"impute must be one of {_IMPUTE_CHOICES}, got {impute!r}")
        if normalize is False:  # bool spelling used elsewhere in causalts; same as None
            normalize = None
        for name, value, choices in (
            ("lag_pvalue_method", lag_pvalue_method, _LAG_PVALUE_METHODS),
            ("normalize", normalize, _NORMALIZE_CHOICES),
            ("multi_lag_keep", multi_lag_keep, _MULTI_LAG_KEEP_CHOICES),
            ("direction_method", direction_method, _DIRECTION_METHODS),
        ):
            if value not in choices:
                raise ValueError(f"{name} must be one of {choices}, got {value!r}")
        if not callable(lag_method) and lag_method not in LAG_METHODS:
            raise ValueError(
                f"lag_method must be one of {LAG_METHODS} or a callable, "
                f"got {lag_method!r}"
            )
        if lag_pvalue_method == "t_test" and (
            callable(lag_method) or lag_method not in T_TEST_LAG_METHODS
        ):
            raise ValueError(
                "lag_pvalue_method='t_test' has no null distribution for "
                f"lag_method={lag_method!r}; use 'circular_shift' or 'permutation'"
            )
        if target_var is not None and target_var not in df.columns:
            raise ValueError(
                f"target_var {target_var!r} is not a column of df; "
                f"columns: {list(df.columns)}"
            )
        self.impute = impute
        self.impute_kwargs = impute_kwargs or {}
        self._mi_data = None
        self._mi_ci = None
        if impute == "mi":
            from ..cdnots.phase3_utils import _mi_check, _mi_settings

            self._mi_kw = _mi_settings(self.impute_kwargs, max_lag)
            _mi_check(ci_test, self._mi_kw)

        self._df_raw = df
        self._var_names = list(df.columns)
        self._d = df.shape[1]
        self._ci_test = ci_test
        self.max_lag = max_lag
        self.alpha_cond1 = alpha_cond1
        self.alpha_cond2 = alpha_cond2
        self.lag_method = lag_method
        self.lag_pvalue_method = lag_pvalue_method
        self.lag_alpha = lag_alpha
        self.n_permutations = n_permutations
        self.normalize = normalize
        self.filter_children = filter_children
        self.direction_threshold = direction_threshold
        self.direction_method = direction_method
        self.prune = prune
        self._alpha_mci = alpha_mci
        self.sweep_all_lags = sweep_all_lags
        _warn_max_prune_path(max_prune_path)
        self.max_prune_path = max_prune_path
        self.include_lag0 = include_lag0
        self.multi_lag = multi_lag
        self.multi_lag_keep = multi_lag_keep
        self.target_var = target_var
        self.n_jobs = n_jobs
        self.verbose = verbose

        _warn_edge_lists(forbidden, required)
        # The deprecated lists get the same lag and name checks as knowledge=
        # (an out-of-range forbid is a no-op, as compile's vacuous forbids)
        forbidden = _check_edge_list(forbidden, "forbidden", df.columns, self)
        required = _check_edge_list(required, "required", df.columns, self)
        from ..knowledge_support import check_supported

        check_supported(knowledge, "Cedar")
        self._knowledge = knowledge
        self.knowledge_plan = None
        if knowledge is not None or forbidden or required:
            from ..cdnots.ancestral import check_unique_names

            # Edge lists bind by name: a duplicate would reach its first column.
            check_unique_names(self._var_names)
        any_groups, lag_required, lag_forbidden = [], [], []
        if knowledge is not None:
            # Compiled once (names, legacy edges with lag = cause_lag -
            # effect_lag, ranges, required-and-forbidden, lag-0 cycles); Cedar
            # enforces only this plan, merged with forbidden= / required=.
            plan = knowledge.compile(
                self._var_names,
                range(max_lag + 1),
                legacy_edges=True,
                any_lag0=include_lag0,
            )
            self.knowledge_plan = plan
            for src in plan.sources:
                if src.method in ("forbid_edge", "require_edge") and (
                    src.cause == src.effect
                ):
                    what = "forbidden" if src.method == "forbid_edge" else "required"
                    raise ValueError(
                        f"{src.label()}: Cedar adds self-loops via include_autoreg"
                        f"{'/assume_ar1' if what == 'forbidden' else ''}; a {what} "
                        "self-loop is not supported."
                    )
            names = self._var_names

            def triple(cell):
                return (names[cell[0]], names[cell[1]], cell[2])

            def legacy_only(kind, cell):
                return all(
                    s.method.startswith("add_") for s in plan.sources_of(kind, cell)
                )

            forbidden = list(forbidden or []) + [
                triple(c) for c in sorted(plan.forbidden)
            ]
            required = list(required or []) + [triple(c) for c in sorted(plan.required)]
            any_groups = [
                (names[ci], names[ei], lags) for (ci, ei), lags in plan.any_groups
            ]
            # Cedar's own checks (lag 0 searched, forbidden= lists) for
            # require_edge cells, and legacy required edges whose meaning
            # changed with the relative-lag reading (effect_lag != 0).
            lag_required = [
                triple(c)
                for c in sorted(plan.required)
                if any(
                    s.method == "require_edge"
                    or (s.method == "add_required_edge" and s.raw[1] not in (None, 0))
                    for s in plan.sources_of("required", c)
                )
            ]
            if not include_lag0:
                # a legacy lag-0 require (add_required_edge's default lags),
                # named as the user wrote it
                for c in sorted(plan.required):
                    legacy = [
                        s
                        for s in plan.sources_of("required", c)
                        if s.method == "add_required_edge"
                    ]
                    if c[2] == 0 and legacy:
                        raise ValueError(
                            f"{legacy[0].label()}: lag 0 is not searched "
                            "(include_lag0=False); pass include_lag0=True or "
                            "require a lag >= 1."
                        )
            lag_forbidden = [
                triple(c)
                for c in sorted(plan.forbidden)
                if not legacy_only("forbidden", c)
            ]

        def _bk_to_index_set(edges):
            result = set()
            for cause, effect, lag in edges or []:
                ci = self._var_names.index(cause)
                ei = self._var_names.index(effect)
                result.add((ci, ei, lag))
            return frozenset(result)

        self._forbidden = _bk_to_index_set(forbidden)
        self._required = _bk_to_index_set(required)
        for c, e, lag in self._required:  # required= lags (knowledge is compiled)
            if lag is not None and not 0 <= lag <= max_lag:
                raise ValueError(
                    f"required edge {self._var_names[c]} -> {self._var_names[e]} "
                    f"at lag {lag}: outside 0..max_lag={max_lag}."
                )
        # knowledge= with forbidden= / required= (compile saw knowledge alone)
        clash = sorted(
            self._expand(self._required, range(1, max_lag + 1))
            & self._expand(self._forbidden, range(max_lag + 1))
        )
        if clash:
            c, e, lg = clash[0]
            raise ValueError(
                f"{self._var_names[c]} -> {self._var_names[e]} at lag {lg} is "
                "required and also forbidden"
            )
        self._check_lag_required(lag_required)
        self._check_required_vs_forbid(_bk_to_index_set(lag_forbidden))
        # "require any" groups: {(cause_idx, effect_idx): sorted lag tuple}
        self._required_any = self._resolve_any_groups(any_groups)
        if knowledge is not None or required:
            from ..cdnots.ancestral import lag0_cycle_names

            # The final required set: knowledge= with required= / forbidden=
            # (compile saw knowledge alone; a group forbidden= collapses to
            # one lag joins self._required above)
            path = lag0_cycle_names(
                {(c, e) for c, e, lag in self._required if lag == 0}, self._var_names
            )
            if path:
                raise ValueError(
                    f"the required lag-0 edges form a directed cycle {path}; a "
                    "contemporaneous graph is acyclic, so drop one of them."
                )
        if target_var is not None:
            # Phase 0 scores only pairs into the target, so a range on another
            # effect has no lag to choose from. (A fixed-lag required edge is
            # injected and never pruned whatever its effect.)
            off = [
                (self._var_names[ci], self._var_names[ei])
                for ci, ei in self._required_any
                if self._var_names[ei] != target_var
            ]
            if off:
                raise ValueError(
                    f"require_edge(..., quantifier='any') on {off}: with "
                    f"target_var={target_var!r} Cedar searches only the edges "
                    "into the target, so it cannot choose a lag for another "
                    "effect; require a fixed lag, or drop target_var."
                )
        self.include_C = include_C
        self.c_preset = c_preset
        self.c_array = c_array
        self.include_autoreg = include_autoreg
        self.assume_ar1 = assume_ar1
        _LAG_FILTER_CHOICES = {None, "ar_relative"}
        if lag_filter not in _LAG_FILTER_CHOICES:
            raise ValueError(f"lag_filter must be one of {_LAG_FILTER_CHOICES}")
        if lag_filter == "ar_relative" and lag_method == "partial_dcor":
            warnings.warn(
                "lag_filter='ar_relative' compares each cause with the effect's "
                "own self-lag importance, which lag_method='partial_dcor' "
                "residualises away (the effect is regressed on its own lag 1 "
                "first), so the filter removes almost nothing; use a "
                "lag_method that keeps the self-lag, such as 'dcor'.",
                UserWarning,
                stacklevel=external_stacklevel(),
            )
        self.lag_filter = lag_filter
        self.lag_filter_frac = lag_filter_frac

        if df.isna().any().any() and impute in (None, "pairwise_complete"):
            warnings.warn(
                "Input data contains NaN values. Rows with NaN in any "
                "test window will be dropped per-test; a test left with too "
                "few rows is skipped. impute='mi' (experimental for Cedar) "
                "pools the CI tests over multiple imputations when deletion "
                "leaves too few rows.",
                UserWarning,
                stacklevel=2,
            )

    def _check_required_vs_forbid(self, lag_forbidden):
        """Raise when any required edge (legacy ones included) hits a lag that
        ``forbid_edge()`` forbids. Legacy-only input has no ``forbid_edge()`` entries, so
        its behaviour is unchanged."""
        if not lag_forbidden:
            return
        for ci, ei, lag in self._required:
            lags = range(1, self.max_lag + 1) if lag is None else [lag]
            for lg in lags:
                if (ci, ei, lg) in lag_forbidden or (ci, ei, None) in lag_forbidden:
                    raise ValueError(
                        f"required edge {self._var_names[ci]} -> "
                        f"{self._var_names[ei]} at lag {lg} is forbidden by forbid_edge()."
                    )

    def _check_lag_required(self, triples):
        """Apply ``quantifier="any"``'s checks to single-lag and ``quantifier="all"`` requires.

        Raise when a required lag exceeds ``max_lag``, is lag 0 while lag 0 is
        not searched, or is forbidden; ``lag=None`` means ``1..max_lag``.
        """
        for cause, effect, lag in triples:
            ci = self._var_names.index(cause)
            ei = self._var_names.index(effect)
            lags = range(1, self.max_lag + 1) if lag is None else [lag]
            for lg in lags:
                bad = None
                if lg > self.max_lag:
                    bad = f"lag {lg} exceeds max_lag={self.max_lag}"
                elif lg == 0 and not self.include_lag0:
                    bad = "lag 0 is not searched (include_lag0=False)"
                elif lg == 0 and ci == ei:
                    bad = "a lag-0 self-loop is not an edge"
                elif (ci, ei, lg) in self._forbidden or (
                    ci,
                    ei,
                    None,
                ) in self._forbidden:
                    bad = f"lag {lg} is also forbidden"
                if bad:
                    raise ValueError(
                        f"require_edge({cause!r}, {effect!r}, lags={lag}): {bad}."
                    )

    def _resolve_any_groups(self, any_groups):
        """Map ``quantifier="any"`` groups to ``{(ci, ei): lags}`` for this run.

        ``lags=None`` means ``1..max_lag`` (plus 0 when lag 0 is searched).
        Lags beyond ``max_lag``, or lag 0 when lag 0 is not searched, raise
        ``ValueError``; forbidden lags are dropped. A group left with one lag becomes a
        lag-specific required edge.
        """
        lag0 = self.include_lag0  # X-X lag 0 is a hypothesis only then
        out = {}
        extra_required = set()
        seen = set()
        for cause, effect, lags in any_groups:
            ci = self._var_names.index(cause)
            ei = self._var_names.index(effect)
            if (ci, ei) in seen:
                raise ValueError(
                    f"require_edge({cause!r}, {effect!r}, quantifier='any') given twice; "
                    "merge the lag ranges into one call."
                )
            seen.add((ci, ei))
            if lags is None:
                lags = range(0 if lag0 else 1, self.max_lag + 1)
            outside = [lg for lg in lags if lg > self.max_lag or (lg == 0 and not lag0)]
            if outside:
                raise ValueError(
                    f"require_edge({cause!r}, {effect!r}, quantifier='any'): lags {outside} are "
                    f"outside the searched range (max_lag={self.max_lag}, lag 0 "
                    f"searched: {lag0}); the prior would be forced into a narrower "
                    "range than given. Raise max_lag or narrow the range."
                )
            kept = tuple(
                lg
                for lg in lags
                if (ci, ei, lg) not in self._forbidden
                and (ci, ei, None) not in self._forbidden
            )
            if not kept:
                raise ValueError(
                    f"require_edge({cause!r}, {effect!r}, lags={lags}, quantifier='any'): no "
                    f"admissible lag in 0..{self.max_lag} (lag 0 searched: {lag0}) "
                    "after removing forbidden lags."
                )
            if len(kept) == 1:
                extra_required.add((ci, ei, kept[0]))
            else:
                out[(ci, ei)] = kept
        if extra_required:
            self._required = self._required | frozenset(extra_required)
        return out

    def run(self) -> CedarResult:
        """Execute full CEDAR algorithm.

        Returns
        -------
        CedarResult
        """
        from ..ci_tests.abstain import enable_strict

        # With gaps the CI test runs in strict mode; hand it back in the mode
        # it came in.
        prev = bool(getattr(self._ci_test, "strict_untestable", False))
        try:
            return self._run()
        finally:
            enable_strict(self._ci_test, prev)

    def _run(self) -> CedarResult:
        # --- Imputation: var_em fills before lag selection; mi's copies are
        # read by the CI stages only (lag selection uses the observed data) ---
        df_work = self._df_raw
        if self.impute == "var_em":
            if not df_work.isna().any().any():
                warnings.warn(
                    "impute='var_em' set but no NaN values found; skipping.",
                    UserWarning,
                    stacklevel=2,
                )
            else:
                from ..imputation import var_em_impute

                df_work = var_em_impute(df_work, **self.impute_kwargs)
        run_mi = False
        if self.impute == "mi":
            if not df_work.isna().any().any():
                warnings.warn(
                    "impute='mi' set but no NaN values found; skipping.",
                    UserWarning,
                    stacklevel=2,
                )
            else:
                run_mi = True

        # --- C node injection (nonstationarity variable) ---
        # Appended BEFORE normalization so it is treated as a regular variable
        # in lag selection and CI testing. C is always a cause, never a target.
        # Forcing include_lag0=True ensures dcor(C(t), X(t)) at lag 0 is visible
        # to the lag selector (for monotone C, all lags have similar dcor).
        c_names: list[str] = []
        n_c = 0
        if self.include_C:
            from ..cdnots.phase3_utils import _C_PRESET_LABELS, make_c_array

            T = df_work.shape[0]
            C_data = (
                np.asarray(self.c_array, dtype=np.float64)
                if self.c_array is not None
                else make_c_array(T, self.c_preset)
            )
            if C_data.ndim == 1:
                C_data = C_data.reshape(-1, 1)
            n_c = C_data.shape[1]
            if self.c_array is not None:
                from ..cdnots.phase3_utils import _check_c_array_length

                _check_c_array_length(C_data.shape[0], T)
                # Custom array: use preset labels where available, fall back to C1/C2/...
                preset_labels = _C_PRESET_LABELS.get(self.c_preset, [])
                c_names = [
                    preset_labels[i] if i < len(preset_labels) else f"C{i + 1}"
                    for i in range(n_c)
                ]
            else:
                c_names = list(
                    _C_PRESET_LABELS.get(self.c_preset, ["C_lin"] * n_c)[:n_c]
                )
            clash = [c for c in c_names if c in self._var_names]
            if clash:
                # results identify the generated nodes by name
                raise ValueError(
                    f"observed column(s) {clash} have the name(s) of Cedar's "
                    f"generated C node(s) {c_names} (c_preset={self.c_preset!r}); "
                    "rename the column(s) or pass include_C=False"
                )
            C_df = pd.DataFrame(C_data, columns=c_names)
            df_work = pd.concat([df_work.reset_index(drop=True), C_df], axis=1)
        mi_frames = None
        if run_mi:
            from ..cdnots.phase3_utils import _mi_imputer_kwargs
            from ..imputation import mi_impute

            # Lag selection keeps the observed data (as impute=None does);
            # only the CI tests read the imputed copies. C is a predictor in
            # the imputation model, since the CI tests condition on it.
            mi_frames = mi_impute(
                df_work.iloc[:, : self._d],
                exog=C_data if self.include_C else None,
                **_mi_imputer_kwargs(self._mi_kw),
            )
        _include_lag0 = True if self.include_C else self.include_lag0

        raw = df_work.values.astype(np.float64)
        data = _normalize(raw, self.normalize) if self.normalize else raw.copy()
        self._mi_data = None
        # Missing values: an untestable CI query (too few complete rows, a
        # numerical failure) skips that Cond1 / Cond2 / MCI decision instead
        # of reading p = 1 into it (which accepts at Cond2). Complete data
        # keep the legacy behaviour.
        from ..ci_tests.abstain import enable_strict

        self._abstain = mi_frames is not None or bool(np.isnan(data).any())
        self._untested = {}
        enable_strict(self._ci_test, self._abstain)
        if mi_frames is not None:
            from ..ci_tests.mi_pooled import MIPooledCIT

            c_part = df_work.iloc[:, self._d :].to_numpy(dtype=np.float64)
            self._mi_data = []
            for f in mi_frames:
                raw_k = np.hstack([f.to_numpy(dtype=np.float64), c_part])
                self._mi_data.append(
                    _normalize(raw_k, self.normalize, ref=raw)
                    if self.normalize
                    else raw_k
                )
            self._mi_ci = MIPooledCIT(
                self._ci_test,
                m=self._mi_kw["m"],
                seed=self._mi_kw["seed"],
                pooling=self._mi_kw["pooling"],
            )
        d = df_work.shape[1]
        _var_names = list(df_work.columns)
        c_start = d - n_c  # first C column index; == d when include_C=False

        # --- Phase 0: Lag selection ---
        # Resolve target index once here so it can be forwarded to lag selection.
        # When target_var is set, only the 2d-1 pairs involving the target column
        # are computed (vs d² for full discovery), cutting Phase-0 cost by ~d/2.
        target_col = (
            _var_names.index(self.target_var) if self.target_var is not None else None
        )

        if self.verbose:
            logger.info("Phase 0: Computing lag importance (%s)...", self.lag_method)

        lag_importance = compute_lag_importance(
            data,
            self.max_lag,
            method=self.lag_method,
            include_lag0=_include_lag0,
            n_jobs=self.n_jobs,
            target_col=target_col,
        )

        # --- Phase 0.1: AR-relative lag importance filtering (optional) ---
        # For strongly autoregressive data, all cross-pair importances may be
        # significant under BH. This filter zeros out candidate pairs whose
        # peak importance does not exceed lag_filter_frac × the target's
        # own self-AR importance, keeping only "locally dominant" causes.
        if self.lag_filter == "ar_relative" and c_start > 0:
            lags_slice = slice(0 if _include_lag0 else 1, self.max_lag + 1)
            for e in range(c_start):
                self_peak = lag_importance[e, e, lags_slice].max()
                if self_peak <= 0:
                    continue
                threshold = self.lag_filter_frac * self_peak
                for c in range(d):
                    if c == e:
                        continue
                    if lag_importance[c, e, lags_slice].max() < threshold:
                        lag_importance[c, e, :] = 0.0

        # Under include_C, cells that are not real lag-selection hypotheses are
        # left out of the BH-FDR family of both selections below (single-lag
        # and multi_lag share it): every cell involving a C column, whose
        # outcome is overridden below anyway (C rows are lag 0 by definition,
        # C is never an effect), and -- unless the user asked for
        # contemporaneous X-X edges -- X-X lag 0, which include_C forced in.
        # The X-X family is then the one include_C=False uses, and a pair whose
        # strongest lag is 0 falls back to its best significant lag >= 1
        # instead of being blanked (a shared contemporaneous shock often makes
        # lag 0 the strongest, and blanking dropped real lagged edges).
        not_hypotheses = None
        if self.include_C and c_start < d:
            not_hypotheses = np.zeros(lag_importance.shape, dtype=bool)
            not_hypotheses[c_start:, :, :] = True
            not_hypotheses[:, c_start:, :] = True
            if not self.include_lag0:
                not_hypotheses[:c_start, :c_start, 0] = True

        if self.verbose:
            logger.info("Phase 0: Lag significance (%s)...", self.lag_pvalue_method)

        # The resampling tests rerun the lag score on every shuffle, so they
        # skip the cells that are not hypotheses (importance 0 -> untested)
        # and report them as NaN; the cheap t-test still scores them.
        resampling = self.lag_pvalue_method != "t_test"
        pv_importance = lag_importance
        if resampling and not_hypotheses is not None:
            pv_importance = np.where(not_hypotheses, 0.0, lag_importance)
        lag_pvalues = compute_lag_pvalues(
            data,
            pv_importance,
            self.max_lag,
            method=self.lag_pvalue_method,
            n_permutations=self.n_permutations,
            include_lag0=_include_lag0,
            n_jobs=self.n_jobs,
            target_col=target_col,
            lag_method=self.lag_method,
        )
        if resampling and not_hypotheses is not None:
            lag_pvalues[not_hypotheses] = np.nan

        selected_lags = select_lags(
            lag_importance,
            lag_pvalues,
            alpha=self.lag_alpha,
            include_lag0=_include_lag0,
            exclude_mask=not_hypotheses,
        )

        # Phase 0 keeping no lagged X-X pair means no CI test runs and the graph
        # has no cross edges. It happens silently on strongly trending data:
        # partial_dcor scores a trend-dominated source against the target's
        # AR(1) residual (roughly a first difference), which scores ~0 everywhere.
        # Independent series also select nothing, and that is the right answer,
        # so warn only when some observed series trends (|corr(x, t)| > 0.5).
        xx = selected_lags[:c_start, :c_start].copy()
        np.fill_diagonal(xx, np.nan)
        if (
            c_start > 1
            and np.isnan(xx).all()
            and _max_trend_corr(data[:, :c_start]) > 0.5
        ):
            # C -> X candidates are still tested, and required= edges are still
            # added (and may be tested), so only the plain case runs no CI test.
            if n_c:
                found = "can only discover C -> X edges"
            elif self._required:
                found = "discovers no cross-variable edges"
            else:
                found = "runs no CI test and discovers no cross-variable edges"
            if self._required:
                found += " beyond the required= ones"
            advice = (
                "the C node does not prevent it; consider differencing the data "
                "first, or CDNOTS"
                if n_c
                else "consider detrending or differencing the data first, or "
                "CDNOTS with its C node"
            )
            warnings.warn(
                "Cedar lag selection kept no lagged pair between observed "
                f"variables, so Cedar {found}. This happens with strongly "
                f"trending series; {advice}.",
                UserWarning,
                stacklevel=external_stacklevel(),
            )

        # Post-selection corrections for C nodes
        # ─────────────────────────────────────
        # C is a contemporaneous cause by definition (C(t) → Xj(t), lag 0).
        # For monotone bases (linear, quadratic) dcor is nearly identical at
        # all lags, so max_importance may pick lag-1/2 due to floating-point
        # noise.  Force every C→X selected lag to 0 (single-lag path).
        if self.include_C and c_start < d:
            selected_lags[c_start:, :] = 0.0

        # Multi-lag: mask of ALL significant lags per pair
        sig_lags_mask = None
        if self.multi_lag:
            sig_lags_mask = select_all_significant_lags(
                lag_importance,
                lag_pvalues,
                alpha=self.lag_alpha,
                include_lag0=_include_lag0,
                exclude_mask=not_hypotheses,
            )
            if self.include_C and c_start < d:
                # C rows: lag-0 only (multi-lag path).
                sig_lags_mask[c_start:, :, 1:] = False
                # Force C→X lag-0 into the candidate set regardless of lag
                # significance. partial_dcor residualises Y on Y(t-1), which
                # removes the very trend signal C is designed to capture, so
                # lag-importance for C→X is artificially near-zero. This
                # mirrors the selected_lags[c_start:, :] = 0.0 override above.
                sig_lags_mask[c_start:, :c_start, 0] = True
                # X-X pairs: remove lag-0 if user did not request it.
                if not self.include_lag0:
                    sig_lags_mask[:c_start, :c_start, 0] = False

        # sweep_all_lags: override sig_lags_mask to test every lag 1..max_lag
        # for every valid candidate pair. CI tests become the sole lag arbiter.
        if self.sweep_all_lags:
            sig_lags_mask = np.ones((d, d, self.max_lag + 1), dtype=bool)
            sig_lags_mask[:, :, 0] = _include_lag0  # lag-0 only if requested
            if not _include_lag0:
                sig_lags_mask[:, :, 0] = False
            if self.include_C and c_start < d:
                sig_lags_mask[c_start:, :, 1:] = False  # C rows: lag-0 only
                if not self.include_lag0:
                    # C forced lag 0 in; X-X pairs stay lag >= 1.
                    sig_lags_mask[:c_start, :c_start, 0] = False
            # selected_lags: set valid pairs to max_lag so w_max uses full window;
            # keep NaN for pairs already excluded by lag selection (no signal at all).
            valid = ~np.isnan(selected_lags)
            selected_lags = np.where(valid, float(self.max_lag), np.nan)

        # "require any" pairs: the cause is always a candidate, at its most
        # important lag inside the required range (whatever lag selection
        # said). _discover_target then tests every lag in the range.
        # Per pair: {lag: (p_cond1, rho, p_mci)} for the final lag choice.
        self._any_scores = {pair: {} for pair in self._required_any}
        self._any_cond2 = {pair: {} for pair in self._required_any}  # lag: p_c2
        for (ci, ei), lags in self._required_any.items():
            if target_col is not None and ei != target_col:
                continue
            imp = lag_importance[ci, ei, list(lags)]
            selected_lags[ci, ei] = float(lags[int(np.argmax(imp))])

        # Children mask
        children_mask = None
        if self.filter_children:
            children_mask = _compute_children_mask(
                lag_importance,
                self.direction_threshold,
                _include_lag0,
                direction_method=self.direction_method,
                data=data if self.direction_method == "cross_lag" else None,
                c_start=c_start if self.include_C else None,
            )

        # --- Phase 1-3: CI testing ---
        if self.verbose:
            mode = "multi-lag" if self.multi_lag else "single-lag"
            logger.info("Phase 1-3: CI testing (%s)...", mode)

        graph = np.zeros((d, d, self.max_lag + 1), dtype=np.int8)
        val_matrix = np.zeros((d, d, self.max_lag + 1))
        pval_matrix = np.ones((d, d, self.max_lag + 1))
        tested = np.zeros((d, d, self.max_lag + 1), dtype=bool)
        n_tests = 0
        self._lag_tests = {}  # (cause, effect, lag) -> (p_cond1, p_cond2) or None
        self._mci_removed = {}  # (cause, effect, lag) -> MCI p-value
        self._excluded = {}  # (cause, effect) -> "children" | "samples"

        if target_col is not None:
            target_indices = [target_col]
        else:
            # C columns are causes only — never test them as effects
            target_indices = range(c_start)

        # --- Phase 0.5: Estimate AR order for each X variable ---
        # Skipped when assume_ar1=True — all orders fixed to 1, standard Cond2 used.
        if self.verbose:
            if self.assume_ar1:
                logger.info(
                    "Phase 0.5: Skipped (assume_ar1=True — standard AR(1) Cond2)."
                )
            else:
                logger.info("Phase 0.5: Estimating AR order per variable...")
        ar_st = self.max_lag + 1
        ar_end = data.shape[0] - self.max_lag - 1
        # ar_order_cache: col_idx → AR order (int); used by _discover_target
        ar_order_cache: dict[int, int] = {}
        ar_order_by_col: dict[int, int] = {}
        for col in range(c_start):
            p = (
                1
                if self.assume_ar1
                else self._estimate_ar_order(data, col, ar_st, ar_end)
            )
            ar_order_by_col[col] = p
            ar_order_cache[col] = p

        self._short_window_targets = []
        for target_idx in target_indices:
            causes, lags_found, strengths, pvals_c1, tests_done = self._discover_target(
                target_idx,
                selected_lags,
                children_mask,
                data,
                sig_lags_mask=sig_lags_mask,
                lag_importance=lag_importance,
                ar_order_cache=ar_order_cache,
            )
            n_tests += tests_done
            for cause_idx, lag, strength, pv in zip(
                causes, lags_found, strengths, pvals_c1
            ):
                graph[cause_idx, target_idx, lag] = 1
                val_matrix[cause_idx, target_idx, lag] = strength
                pval_matrix[cause_idx, target_idx, lag] = pv
                tested[cause_idx, target_idx, lag] = True
        self._warn_short_window(data.shape[0])

        # --- Phase 1.5: Autoregressive self-loops ---
        ar_violations_dict: dict[str, float] = {}
        # Collect AR violations (AR order ≥ 2) for all variables
        for i in range(c_start):
            if ar_order_by_col.get(i, 1) >= 2:
                ar_violations_dict[_var_names[i]] = float(ar_order_by_col[i])

        if self.include_autoreg and ar_end > ar_st + 10:
            if self.verbose:
                logger.info("Phase 1.5: Adding autoregressive self-loops...")
            for i in range(c_start):
                p_i = ar_order_by_col.get(i, 1)
                for k in range(1, p_i + 1):
                    # a forbidden self-lag (e.g. a legacy add_forbidden_edge)
                    # stays out; a required one is injected below
                    if k <= self.max_lag and not self._is_forbidden(i, i, k):
                        graph[i, i, k] = 1

        # --- Required edges: inject unconditionally before pruning ---
        for ci, ei, lag in self._required:
            if lag is not None:
                if 0 <= lag <= self.max_lag:
                    graph[ci, ei, lag] = 1
            else:
                for lg in range(1, self.max_lag + 1):
                    graph[ci, ei, lg] = 1

        # --- "require any": a pair no lag of which was accepted gets the lag
        # with the smallest Cond1 p-value (MCI then never removes the last one).
        # Lag-0 choices are jointly acyclic with the required lag-0 edges:
        # strongest group first, a lag 0 that would close a cycle loses to the
        # group's best positive lag.
        self._arcs0 = {(ci, ei) for ci, ei, lag in self._required if lag == 0}
        self._chosen0 = set()

        def _c1(scores, lg):
            return np.nan_to_num(scores[lg][0], nan=1.0) if lg in scores else 1.0

        missed = [
            (pair, lags)
            for pair, lags in self._required_any.items()
            if pair[1] in target_indices
            and not graph[pair[0], pair[1], list(lags)].any()
        ]
        missed.sort(
            key=lambda pl: min(
                (_c1(self._any_scores[pl[0]], lg) for lg in pl[1]), default=1.0
            )
        )
        for (ci, ei), lags in missed:
            scores = self._any_scores[(ci, ei)]
            if scores:
                order = sorted(scores, key=lambda lg: _c1(scores, lg))
            else:  # no test could run: fall back to lag importance
                sel = selected_lags[ci, ei]
                sel = int(sel) if np.isfinite(sel) else None
                imp = lag_importance[ci, ei] if lag_importance is not None else None
                rest = sorted(
                    (lg for lg in lags if lg != sel),
                    key=lambda lg: -imp[lg] if imp is not None else lg,
                )
                order = ([sel] if sel in lags else []) + rest
            lag = self._acyclic_pick(ci, ei, order, lags)
            graph[ci, ei, lag] = 1
            if lag in scores:
                val_matrix[ci, ei, lag] = scores[lag][1]
                pval_matrix[ci, ei, lag] = scores[lag][0]
                tested[ci, ei, lag] = True

        # Self-loops and required edges are added without a Cond1 test: give
        # them NaN ("untested", as in CDNOTS), not the 1.0 of a rejected edge.
        pval_matrix[(graph != 0) & ~tested] = np.nan

        # --- Phase 4: MCI Pruning ---
        pruned = False
        if self.prune:
            if self.verbose:
                logger.info("Phase 4: MCI pruning...")
            graph, val_matrix, extra_tests = self._prune_mci(graph, val_matrix, data)
            for ci, ei, lg, p in self._mci_added:
                pval_matrix[ci, ei, lg] = p  # its Cond1 p-value, NaN if untested
            n_tests += extra_tests
            pruned = True

        self._settle_any_groups(graph, val_matrix, pval_matrix, target_indices)
        knowledge_unsupported = self._check_any_groups(graph, target_indices)
        if self._knowledge is not None or self._forbidden or self._required:
            self._check_output(graph, target_indices, _var_names)

        result = CedarResult(
            graph=graph,
            val_matrix=val_matrix,
            pvalue_matrix=pval_matrix,
            lag_importance=lag_importance,
            lag_pvalues=lag_pvalues,
            selected_lags=selected_lags,
            var_names=_var_names,
            max_lag=self.max_lag,
            alpha_cond1=self.alpha_cond1,
            alpha_cond2=self.alpha_cond2,
            n_tests=n_tests,
            pruned=pruned,
            df=self._df_raw,
            lag_method=self.lag_method,
            lag_pvalue_method=self.lag_pvalue_method,
            forbidden=list(self._forbidden),
            required=list(self._required),
            c_node_names=c_names,
            ar_violations=ar_violations_dict or None,
            ar_order=ar_order_by_col or None,
            required_any=[
                (ci, ei, lags) for (ci, ei), lags in self._required_any.items()
            ],
            knowledge_unsupported=knowledge_unsupported,
        )
        result.searched_mask = self._searched_mask(d, c_start, target_col)
        # Per-cell test outcomes for explain_edge (one small dict entry per CI
        # test already run).
        result.lag_tests = dict(self._lag_tests)
        result.mci_removed = dict(self._mci_removed)
        result.excluded_pairs = dict(self._excluded)
        result.alpha_mci = (
            self._alpha_mci if self._alpha_mci is not None else self.alpha_cond2
        )
        result.multi_lag = bool(self.multi_lag)
        result.sweep_all_lags = bool(self.sweep_all_lags)
        result.multi_lag_keep = self.multi_lag_keep
        result.searches_lag0 = bool(self.include_lag0)
        result.knowledge_plan = self.knowledge_plan
        # NaN outside the search domain (knowledge, allowed_lags, settings)
        result._mask_pvalues_outside_domain()
        self._attach_impute_info(result, mi_frames)
        return result

    def _searched_mask(self, d, c_start, target_col):
        """Cells Cedar's settings let it consider (see ``searched_mask``).

        Observed pairs at lags 1..max_lag (lag 0 too with ``include_lag0``),
        C -> X at lag 0 only, effects restricted to ``target_var``. Self-lags
        are added by ``include_autoreg`` rather than searched, so they are not
        in the domain.
        """
        mask = np.zeros((d, d, self.max_lag + 1), dtype=bool)
        mask[:c_start, :c_start, 0 if self.include_lag0 else 1 :] = True
        mask[c_start:, :c_start, 0] = True  # C rows: lag 0, never an effect
        idx = np.arange(d)
        mask[idx, idx, :] = False
        if target_col is not None:
            keep = np.zeros(d, dtype=bool)
            keep[target_col] = True
            mask &= keep[None, :, None]
        return mask

    def _attach_impute_info(self, result, mi_frames):
        """``result.impute_info`` / ``result.untested_queries`` (see CDNOTS)."""
        from ..cdnots.phase3_utils import _impute_info

        untested = getattr(self, "_untested", {})
        names = result.var_names
        result.untested_queries = [
            (names[c], names[t], int(lag), stage, r)
            for (c, t, lag, stage), r in untested.items()
        ]
        # The cells whose query was untestable (check_knowledge: unresolved).
        mask = np.zeros(np.shape(result.cg_tig), dtype=bool)
        for c, t, lag, _stage in untested:
            if 0 <= int(lag) < mask.shape[2]:
                mask[c, t, int(lag)] = True
        result.untestable_mask = mask if mask.any() else None
        counts = None
        if getattr(self, "_abstain", False):
            counts = {}
            for r in untested.values():
                counts[r] = counts.get(r, 0) + 1
        pooling = None if mi_frames is None else self._mi_ci.pooling_name
        impute = self.impute if (self.impute != "mi" or mi_frames is not None) else None
        result.impute_info = _impute_info(
            impute, getattr(self, "_mi_kw", None), mi_frames, pooling, counts
        )

    @staticmethod
    def _expand(cells, lags):
        """``(c, e, lag)`` cells with ``lag=None`` expanded to ``lags``."""
        return {
            (c, e, lg) for c, e, lag in cells for lg in (lags if lag is None else [lag])
        }

    def _is_forbidden(self, ci, ei, lag):
        return (ci, ei, lag) in self._forbidden or (ci, ei, None) in self._forbidden

    def _settle_any_groups(self, graph, val_matrix, pval_matrix, target_indices):
        """Make every "require any" group's witnesses jointly acyclic at lag 0.

        After discovery and pruning, groups are taken strongest first, on top
        of the required lag-0 edges: a lag-0 witness (found by discovery, a
        rescue or the MCI pin) that would close a directed lag-0 cycle with
        them or with an earlier group's lag-0 witness is removed, and if the
        group has no other witness left its best positive lag is added.
        """
        if not self._required_any:
            return
        arcs0 = {(c, e) for c, e, lag in self._required if lag == 0 and graph[c, e, 0]}

        def reaches(src, dst):
            seen, stack = {src}, [src]
            while stack:
                u = stack.pop()
                if u == dst:
                    return True
                for a, b in arcs0:
                    if a == u and b not in seen:
                        seen.add(b)
                        stack.append(b)
            return False

        def rank(pair, lag):
            return float(np.nan_to_num(self._max_p(pair, lag), nan=1.0))

        groups = [
            (pair, lags)
            for pair, lags in self._required_any.items()
            if pair[1] in target_indices
        ]
        groups.sort(key=lambda g: (min(rank(g[0], lg) for lg in g[1]), g[0]))
        for (ci, ei), lags in groups:
            present = [lg for lg in lags if graph[ci, ei, lg]]
            if 0 in present:
                if not reaches(ei, ci):
                    arcs0.add((ci, ei))
                    continue
                graph[ci, ei, 0] = 0  # would close a lag-0 cycle
                val_matrix[ci, ei, 0] = 0.0
                present.remove(0)
            if present:
                continue
            pos = sorted(
                (lg for lg in lags if lg > 0), key=lambda lg: rank((ci, ei), lg)
            )
            if not pos:
                raise ValueError(
                    f"require_edge({self._var_names[ci]!r}, "
                    f"{self._var_names[ei]!r}, quantifier='any'): its only lag, 0, "
                    "would close a cycle of lag-0 edges"
                )
            lag = pos[0]
            graph[ci, ei, lag] = 1
            p_c1, rho, _ = self._any_scores[(ci, ei)].get(lag, (np.nan, 0.0, np.nan))
            val_matrix[ci, ei, lag] = rho
            pval_matrix[ci, ei, lag] = p_c1  # NaN if never tested

    def _check_output(self, graph, target_indices, names):
        """Final invariant: the output honours the knowledge (see
        :func:`~causalts.cdnots.ancestral.check_plan_output`)."""
        from ..cdnots.ancestral import check_plan_output

        L = self.max_lag
        check_plan_output(
            graph,
            self._expand(self._forbidden, range(L + 1)),
            self._expand(self._required, range(1, L + 1)),
            [
                (pair, lags)
                for pair, lags in self._required_any.items()
                if pair[1] in target_indices
            ],
            names,
            "Cedar",
        )

    def _acyclic_pick(self, ci, ei, order, lags):
        """The first lag in ``order`` that keeps the knowledge's lag-0 edges
        (``self._arcs0``) acyclic; lag 0 is recorded as chosen. Raise when
        every lag of the group would close a lag-0 cycle."""
        arcs0 = self._arcs0

        def reaches(src, dst):
            seen, stack = {src}, [src]
            while stack:
                u = stack.pop()
                if u == dst:
                    return True
                for a, b in arcs0:
                    if a == u and b not in seen:
                        seen.add(b)
                        stack.append(b)
            return False

        for lag in list(order) + [lg for lg in lags if lg not in order]:
            if lag > 0:
                return lag
            if not reaches(ei, ci):
                arcs0.add((ci, ei))
                self._chosen0.add((ci, ei))
                return lag
        raise ValueError(
            f"require_edge({self._var_names[ci]!r}, {self._var_names[ei]!r}, "
            "quantifier='any'): its only lag, 0, would close a cycle of lag-0 "
            "edges"
        )

    def _max_p(self, pair, lag):
        """Largest dependence-test p-value (Cond1, MCI) seen for a lag; NaN if none."""
        p_c1, _rho, p_mci = self._any_scores.get(pair, {}).get(
            lag, (np.nan, 0.0, np.nan)
        )
        ps = [p for p in (p_c1, p_mci) if np.isfinite(p)]
        return max(ps) if ps else np.nan

    def _check_any_groups(self, graph, target_indices) -> list[dict]:
        """Warn about "require any" pairs kept without significant evidence.

        A surviving lag counts as significant when Cedar accepted it (Cond1
        p-value at most ``alpha_cond1`` and Cond2 passed) and, if MCI tested
        it, its MCI p-value is below the pruning alpha. If no surviving lag of a group qualifies, the edge is kept
        anyway (the prior asserts it) and a violation is recorded.
        """
        alpha_mci = self._alpha_mci if self._alpha_mci is not None else self.alpha_cond2
        violations = []
        for (ci, ei), lags in self._required_any.items():
            if ei not in target_indices:
                continue
            kept = [lg for lg in lags if graph[ci, ei, lg]]
            scores = self._any_scores[(ci, ei)]

            cond2 = self._any_cond2[(ci, ei)]

            def _significant(lg):
                p_c1, _rho, p_mci = scores.get(lg, (np.nan, 0.0, np.nan))
                if not (np.isfinite(p_c1) and p_c1 <= self.alpha_cond1):
                    return False
                if cond2.get(lg, 0.0) < self.alpha_cond2:
                    return False  # Cedar did not accept it (Cond2 rejected)
                return not (np.isfinite(p_mci) and p_mci >= alpha_mci)

            if any(_significant(lg) for lg in kept):
                continue
            max_ps = {lg: float(self._max_p((ci, ei), lg)) for lg in kept}
            shown = {lg: round(p, 3) for lg, p in max_ps.items()}
            violations.append(
                {
                    "cause": self._var_names[ci],
                    "effect": self._var_names[ei],
                    "lags": lags,
                    "kept_lags": kept,
                    "max_pvalue": max_ps,
                }
            )
            warnings.warn(
                f"Required edge {self._var_names[ci]} -> {self._var_names[ei]} "
                f"(quantifier='any', lags={list(lags)}) has no significant lag; kept "
                f"at lag(s) {kept} (max p-values {shown}).",
                UserWarning,
                stacklevel=external_stacklevel(),
            )
        return violations

    def _estimate_ar_order(self, data: np.ndarray, col: int, st: int, end: int) -> int:
        """Select AR order for variable ``col`` via BIC.

        Fits AR(0) through AR(max_lag) by OLS, each with an intercept and on
        the same rows, and returns the order that minimises
        BIC = n·log(RSS/n) + k·log(n) over all of them (``k`` lag
        coefficients; the intercept is common to every fit).  This is more
        conservative than sequential CI tests at a fixed alpha because the
        log(n) penalty adapts to sample size — at n=300 a spurious AR(2) term
        must reduce residual variance enough to offset log(300)≈5.7 in BIC
        units, which genuine AR(1) noise rarely achieves.  Returns 0 if even
        AR(1) is not justified (no self-loop added).

        The intercept matters: min-max data have mean near 0.5, and AR(k)
        fits without one (as before) pushed the order up or down.
        """
        T_eff = end - st
        if T_eff < 10:
            return 0
        y = data[st:end, col]
        k_max = min(self.max_lag, st)  # lags must stay inside the data
        if k_max < 1:
            return 0
        X = np.column_stack([data[st - j : end - j, col] for j in range(1, k_max + 1)])
        valid = ~np.isnan(X).any(axis=1) & ~np.isnan(y)
        n = int(valid.sum())
        if n < 10:
            return 0
        y, X = y[valid], X[valid]

        best_bic, best_p = np.inf, 0
        for k in range(0, k_max + 1):
            if n < k + 3:
                break
            A = np.column_stack([np.ones(n), X[:, :k]])
            coef, *_ = np.linalg.lstsq(A, y, rcond=None)
            rss = float(np.sum((y - A @ coef) ** 2))
            bic = n * np.log(max(rss, 1e-12) / n) + k * np.log(n)
            if bic < best_bic:
                best_bic, best_p = bic, k
        return best_p

    def _warn_short_window(self, T):
        """One UserWarning naming the targets whose lag window left too few rows.

        Their causes were not tested at all (no CI test ran for them), so an
        empty parent set there says nothing about the data.
        """
        skipped = self._short_window_targets
        if not skipped:
            return
        names = ", ".join(f"{name!r} (largest lag {w})" for name, w in skipped)
        warnings.warn(
            f"Cedar tested no causes of {len(skipped)} target(s): {names}. With "
            f"T={T} rows, T - 2 * (largest lag) - 2 leaves at most 10 rows for "
            "the CI tests, so these targets are skipped and their parents come "
            "back empty. Use a longer series or a smaller max_lag (or "
            "sweep_all_lags=False).",
            UserWarning,
            stacklevel=external_stacklevel(),
        )

    def _discover_target(
        self,
        target_idx: int,
        selected_lags: np.ndarray,
        children_mask: np.ndarray | None,
        data: np.ndarray,
        sig_lags_mask: np.ndarray | None = None,
        lag_importance: np.ndarray | None = None,
        ar_order_cache: dict | None = None,
    ) -> tuple[list, list, list, list, int]:
        """Discover causes of a single target variable.

        When ``sig_lags_mask`` is provided (multi-lag mode), tests each
        candidate at ALL significant lags in descending importance order,
        accepting the edge at the first lag where both Cond1 and Cond2 pass.
        """
        T, d = data.shape
        w = selected_lags[:, target_idx]

        valid_mask = ~np.isnan(w)
        valid_mask[target_idx] = False
        if children_mask is not None:
            before = valid_mask.copy()
            valid_mask &= ~children_mask[:, target_idx]
            # Required edges must not be blocked by the children filter
            for ci, ei, _lag in self._required:
                if ei == target_idx and ci != target_idx:
                    valid_mask[ci] = True
            for ci, ei in self._required_any:
                if ei == target_idx:
                    valid_mask[ci] = True
            # Why a candidate was never tested, read by explain_edge.
            for ci in np.flatnonzero(before & ~valid_mask):
                self._excluded[(int(ci), target_idx)] = "children"

        candidate_indices = np.where(valid_mask)[0]
        if len(candidate_indices) == 0:
            return [], [], [], [], 0

        w_max = int(np.nanmax(w[valid_mask]))
        # "require any" pairs test every lag in their range: size the window
        # for the largest, so higher lags keep their conditioning variables.
        for (ci, ei), lags in self._required_any.items():
            if ei == target_idx and valid_mask[ci]:
                w_max = max(w_max, max(lags))
        st = w_max + 1
        end = T - w_max - 1
        if end <= st + 10:
            for ci in candidate_indices:
                self._excluded[(int(ci), target_idx)] = "samples"
            if self.verbose:
                logger.warning(
                    "Target %s: not enough samples after lagging "
                    "(st=%d, end=%d). Skipping.",
                    self._var_names[target_idx],
                    st,
                    end,
                )
            # Collected for one UserWarning after Phase 1 (see _warn_short_window).
            self._short_window_targets.append((self._var_names[target_idx], w_max))
            return [], [], [], [], 0

        # AR check cache (one per candidate variable)
        ar_cache = {}

        causes = []
        lags_found = []
        strengths = []
        pvals_cond1 = []
        tests_done = 0

        for cand_idx in candidate_indices:
            any_lags = self._required_any.get((cand_idx, target_idx))
            # Determine which lags to test for this candidate
            if any_lags is not None:
                # "require any": every lag in the range, most important first,
                # whatever lag selection said; each gets a Cond1 p-value.
                if lag_importance is not None:
                    imp = lag_importance[cand_idx, target_idx, list(any_lags)]
                    lags_to_test = [any_lags[k] for k in np.argsort(-imp)]
                else:
                    lags_to_test = list(any_lags)
            elif sig_lags_mask is not None and lag_importance is not None:
                cand_sig = sig_lags_mask[cand_idx, target_idx, :]
                sig_lag_indices = np.where(cand_sig)[0]
                if len(sig_lag_indices) == 0:
                    continue
                # Sort by importance (descending) — test most promising lag first
                imp_at_sig = lag_importance[cand_idx, target_idx, sig_lag_indices]
                order = np.argsort(-imp_at_sig)
                lags_to_test = sig_lag_indices[order]
            else:
                lags_to_test = [int(w[cand_idx])]

            # AR order check (shared across lags for this candidate).
            # ar_order_cache[col] (from run()) gives the estimated AR order.
            # We warn when AR(2+) is detected but never skip.
            if cand_idx not in ar_cache:
                ar_order = (
                    ar_order_cache[cand_idx]
                    if ar_order_cache and cand_idx in ar_order_cache
                    else self._estimate_ar_order(data, cand_idx, st, end)
                )
                ar_cache[cand_idx] = ar_order

            ar_order = ar_cache[cand_idx]
            if ar_order >= 2 and self.verbose:
                logger.warning(
                    "%s detected as AR(%d): Cond2 uses augmented conditioning.",
                    self._var_names[cand_idx],
                    ar_order,
                )

            # Test each lag (in importance order, stop at first acceptance;
            # a "require any" pair with no accepted lag has every lag scored)
            for w_i in lags_to_test:
                w_i = int(w_i)
                # Skip lags forbidden by background knowledge
                if (cand_idx, target_idx, w_i) in self._forbidden or (
                    cand_idx,
                    target_idx,
                    None,
                ) in self._forbidden:
                    continue
                result = self._test_at_lag(
                    cand_idx,
                    target_idx,
                    w_i,
                    candidate_indices,
                    w,
                    data,
                    st,
                    end,
                    T,
                    ar_order=ar_order,
                )
                if result is None:
                    self._lag_tests[(cand_idx, target_idx, w_i)] = None  # untestable
                    continue
                p_c1, rho, p_c2, td = result
                tests_done += td
                # Cond1 / Cond2 outcome per tested cell, read by explain_edge.
                self._lag_tests[(cand_idx, target_idx, w_i)] = (
                    float(p_c1),
                    float(p_c2),
                )
                if any_lags is not None:
                    self._any_scores[(cand_idx, target_idx)][w_i] = (p_c1, rho, np.nan)
                    self._any_cond2[(cand_idx, target_idx)][w_i] = p_c2

                if p_c1 > self.alpha_cond1:
                    continue
                if p_c2 >= self.alpha_cond2:
                    causes.append(cand_idx)
                    lags_found.append(w_i)
                    strengths.append(rho)
                    pvals_cond1.append(p_c1)
                    if self.verbose:
                        logger.info(
                            "Accepted %s(t-%d) -> %s (rho=%.4f, p1=%.1E, p2=%.4f)",
                            self._var_names[cand_idx],
                            w_i,
                            self._var_names[target_idx],
                            rho,
                            p_c1,
                            p_c2,
                        )
                    if self.multi_lag_keep == "first":
                        break

        return causes, lags_found, strengths, pvals_cond1, tests_done

    def _ci_on(self, data, specs, min_len, none_if_empty=True, label=None):
        """Run the CI test ``col0 _|_ col1 | rest`` on column slices of ``data``.

        ``specs`` are ``(start, stop, column)`` slices, each cut to ``min_len``
        rows. Without imputation, rows with a NaN are dropped (per-test complete
        case) and ``None`` is returned below 10 rows. With ``impute="mi"`` the
        same slices are cut from every imputed copy and the pooled test runs on
        all ``min_len`` rows. Returns ``(p, stat)`` or ``None``.
        """

        def stack(arr):
            return np.column_stack([arr[a:b, c][:min_len] for a, b, c in specs])

        test_data = stack(data)
        if self._mi_data is None:
            nan_mask = np.isnan(test_data).any(axis=1)
            if nan_mask.any():
                test_data = test_data[~nan_mask]
            if test_data.shape[0] < 10:
                if getattr(self, "_abstain", False):
                    self._untested.setdefault(
                        label or tuple(specs), "insufficient_samples"
                    )
                return None
            if getattr(self, "_abstain", False) and not sample_adequate(
                test_data.shape[0],
                getattr(self._ci_test, "_min_samples", 30),
                test_data.shape[1] - 2,
            ):
                # The rows were dropped here, so the test never sees the gap:
                # apply the shared sample-adequacy rule before calling it.
                self._untested.setdefault(label or tuple(specs), "insufficient_samples")
                return None
            ci = self._ci_test
            ci.data = test_data
        else:
            ci = self._mi_ci
            ci.set_mi_data(test_data, [stack(a) for a in self._mi_data])
        cond_set = np.arange(2, test_data.shape[1])
        if none_if_empty and len(cond_set) == 0:
            cond_set = None
        try:
            return ci(0, 1, cond_set)
        except CIUntestableError as err:
            if not getattr(self, "_abstain", False):
                raise
            self._untested.setdefault(label or tuple(specs), err.reason)
            return None

    def _test_at_lag(
        self,
        cand_idx: int,
        target_idx: int,
        w_i: int,
        candidate_indices: np.ndarray,
        w: np.ndarray,
        data: np.ndarray,
        st: int,
        end: int,
        T: int,
        ar_order: int = 1,
    ) -> tuple[float, float, float, int] | None:
        """Run Cond1 and Cond2 at a specific lag. Returns (p_c1, rho, p_c2, n_tests) or None.

        For AR(p) causes (ar_order >= 2), Cond2 uses a deeper test variable
        X(t-w-p) and conditions on X(t-w-1), ..., X(t-w-p+1) to neutralise
        the AR leakage.
        """
        tests = 0

        # Columns are (row start, row stop, column) slices of ``data``; _ci_on
        # materialises them on the observed data and on any imputed copies.
        x_cand = (st, end, cand_idx)
        y_shifted = (st + w_i, end + w_i, target_idx)
        y_prev = (st + w_i - 1, end + w_i - 1, target_idx)

        # Conditioning set — shared by both Cond1 and Cond2 (same-Z structure from
        # the original SyPI paper).  Shift = w_i - w_k - 1 intentionally places X_k
        # one step before its direct causal time (t-w_k-1 instead of t-w_k).  This
        # preserves the SyPI property that indirect causes fail Cond2: for an indirect
        # path X_i → X_k → Y, the path X_i(t-w_i-1) → X_k(t-w_k) → Y(t) is not fully
        # blocked by X_k(t-w_k-1), so Cond2 sees residual dependence and rejects the
        # edge.  Using t-w_k instead would block this path and cause Cond2 to pass for
        # indirect causes too, flooding the graph with FPs.
        #
        # C-node exception: skip y_prev (Y(t-1)) from the conditioning set when the
        # candidate is a C node. Conditioning on Y(t-1) removes the trend from Y(t),
        # which is exactly what C is designed to explain — it makes C appear
        # conditionally independent of Y even when C is the genuine common cause.
        # Cond2 is unaffected: C(t-1) ⊥ Y | C(t) holds trivially since C is
        # deterministic, regardless of whether Y(t-1) is in the conditioning set.
        is_c_cand = cand_idx >= self._d
        cond_cols = [] if is_c_cand else [y_prev]
        for other_idx in candidate_indices:
            if other_idx == cand_idx:
                continue
            # When testing a C node, skip sibling C columns: C_k(t-1) at
            # shift=-1 near-determines C_j(t) (deterministic trend), causing
            # Cond1 to fail spuriously for every genuine C->X edge.
            if is_c_cand and other_idx >= self._d:
                continue
            w_k = w[other_idx]
            if np.isnan(w_k):
                continue
            w_k = int(w_k)
            shift = w_i - w_k - 1  # original SyPI alignment: X_k at t-w_k-1
            col_start = st + shift
            col_end = end + shift
            if col_start < 0 or col_end > T:
                continue
            cond_cols.append((col_start, col_end, other_idx))

        min_len = min(_slice_len(T, s) for s in [x_cand, y_shifted] + cond_cols)
        if min_len < 10:
            return None

        # Cond1
        res = self._ci_on(
            data,
            [x_cand, y_shifted] + cond_cols,
            min_len,
            label=(cand_idx, target_idx, w_i, "cond1"),
        )
        if res is None:
            return None
        p_cond1, rho = res
        tests += 1

        if p_cond1 > self.alpha_cond1:
            return (p_cond1, rho, 1.0, tests)

        # Cond2 — same conditioning set as Cond1 (same Z preserves SyPI structure).
        # Standard (AR(1)): test X(t-w-1) ⊥ Y | {cond, X(t-w)}
        # AR(p) augmented:  test X(t-w-p) ⊥ Y | {cond, X(t-w-1)..X(t-w-p+1), X(t-w)}
        p = max(ar_order, 1)
        # Extra conditioning cols: X at lags 1..(p-1) relative to x_cand window
        extra_cond = []
        for j in range(1, p):
            col_start_j = st - j
            col_end_j = end - j
            if col_start_j < 0:
                # Not enough history — fall back to standard Cond2
                p = j
                extra_cond = extra_cond[: j - 1]
                break
            extra_cond.append((col_start_j, col_end_j, cand_idx))

        # Test variable: X(t-w-p), i.e. p steps before x_cand
        c2_start = st - p
        if c2_start < 0:
            p = 1
            extra_cond = []
            c2_start = st - 1

        x_cond2_test = (c2_start, end - p, cand_idx)

        # Note: cond_cols (same Z as Cond1) is intentionally used here — see comment above.
        res = self._ci_on(
            data,
            [x_cond2_test, y_shifted] + cond_cols + extra_cond + [x_cand],
            min_len,
            none_if_empty=False,
            label=(cand_idx, target_idx, w_i, "cond2"),
        )
        if res is None:
            return None
        p_cond2, _ = res
        tests += 1

        return (p_cond1, rho, p_cond2, tests)

    def _prune_mci(
        self,
        graph: np.ndarray,
        val_matrix: np.ndarray,
        data: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, int]:
        """MCI-style pruning: test each edge conditioning on parents of both endpoints.

        For each edge X(t-tau) -> Y, tests:
            X(t-tau) _|_ Y(t) | {Parents(Y)\\{X}, Y(t-1), Parents(X), X(t-1)}

        Stable removal: all edges are tested on the same graph state, then
        removals are applied simultaneously (order-independent).
        """
        d_x = self._d  # original X-variable count (no C columns)
        d_all = graph.shape[0]  # full graph dimension including C columns
        T = data.shape[0]
        graph = graph.copy()
        val_matrix = val_matrix.copy()
        n_tests = 0
        max_lag = self.max_lag
        st = max_lag + 1
        end = T - max_lag - 1

        # Collect all edges to test — iterate cause over full dimension so
        # C→X edges (cause_idx >= d_x) are included; targets are always X vars.
        edges_to_test = []
        for target_idx in range(d_x):
            for cause_idx in range(d_all):
                for lag in range(graph.shape[2]):
                    if graph[cause_idx, target_idx, lag] == 1:
                        edges_to_test.append((cause_idx, target_idx, lag))

        removals = []
        for cause_idx, target_idx, lag in edges_to_test:
            # Required edges and self-loops are never pruned.
            # Self-loops represent the validated AR structure; pruning them
            # is incorrect because the "target's own past" in the conditioning
            # set would coincide with the source variable itself.
            if cause_idx == target_idx:
                continue
            if (cause_idx, target_idx, lag) in self._required or (
                cause_idx,
                target_idx,
                None,
            ) in self._required:
                continue
            cond_cols = []
            is_c_cause = cause_idx >= d_x
            # Columns are keyed by (variable, time offset from the source row).
            # The tested pair itself -- (cause, 0) and (target, lag) -- never
            # enters the conditioning set: with lag 0 a source parent at tau 0
            # can be the target column itself, which makes the test p ~ 1 and
            # removes a true edge. Duplicates (e.g. a source parent that is the
            # target's own past) are added once.
            seen = {(cause_idx, 0), (target_idx, lag)}

            def _add(c, offset):
                if (c, offset) in seen:
                    return
                seen.add((c, offset))
                cond_cols.append((st + offset, end + offset, c))

            # Parents of target (excluding the cause under test and target itself —
            # target's own past is added explicitly below to avoid duplication when
            # the self-loop graph[target_idx, target_idx, 1] == 1).
            # For C→X edges also exclude other C columns: they are
            # correlated with the tested C by construction, and conditioning
            # on them would spuriously remove true direct C edges.
            for tau in range(graph.shape[2]):
                for c in range(d_all):
                    if (
                        graph[c, target_idx, tau] == 1
                        and c != cause_idx
                        and c != target_idx
                    ):
                        if is_c_cause and c >= d_x:
                            continue  # skip sibling C columns
                        _add(c, lag - tau)

            # Target's own past
            _add(target_idx, lag - 1)

            # Parents of source (always empty for C nodes — C is exogenous)
            if not is_c_cause:
                for tau in range(graph.shape[2]):
                    for c in range(d_all):
                        # Skip cause's own self-loop — cause's own past is added
                        # explicitly below to avoid duplication when
                        # graph[cause_idx, cause_idx, 1] == 1 (assume_ar1=True).
                        if graph[c, cause_idx, tau] == 1 and c != cause_idx:
                            _add(c, -tau)

                # Source's own past (skip for C nodes: C is deterministic, so
                # C(t-1) nearly perfectly predicts C(t) and would falsely make
                # C(t) ⊥ Xj | C(t-1), causing every true C edge to be removed)
                _add(cause_idx, -1)

            src = (st, end, cause_idx)
            tgt = (st + lag, end + lag, target_idx)

            min_len = min(_slice_len(T, s) for s in [src, tgt] + cond_cols)
            if min_len < 10:
                continue

            res = self._ci_on(
                data,
                [src, tgt] + cond_cols,
                min_len,
                none_if_empty=False,
                label=(cause_idx, target_idx, lag, "mci"),
            )
            if res is None:
                continue
            p_val, _ = res
            n_tests += 1

            _alpha_prune = (
                self._alpha_mci if self._alpha_mci is not None else self.alpha_cond2
            )
            pair = (cause_idx, target_idx)
            if pair in self._required_any:
                p_c1, rho, _ = self._any_scores[pair].get(lag, (np.nan, 0.0, np.nan))
                self._any_scores[pair][lag] = (p_c1, rho, p_val)
            if p_val >= _alpha_prune:
                removals.append((cause_idx, target_idx, lag, p_val))

        # "require any": never remove a pair's last surviving lag. If MCI would
        # remove all of them, keep the one with the smallest max p-value
        # (Cond1, MCI); the other lags are pruned as usual.
        # A lag-0 keep that would close a cycle with the required or chosen
        # lag-0 edges loses to the group's best positive lag.
        removed = {(c, t, lg) for c, t, lg, _ in removals}
        self._mci_added = []  # (cause, effect, lag, Cond1 p) cells pinning adds
        arcs0 = getattr(self, "_arcs0", None)
        if arcs0 is None:
            self._arcs0 = arcs0 = {(c, e) for c, e, lag in self._required if lag == 0}
            self._chosen0 = set()
        for ci, ei in list(self._chosen0):  # a rescue MCI removes is re-chosen
            if (ci, ei, 0) in removed:
                arcs0.discard((ci, ei))
                self._chosen0.discard((ci, ei))

        def _rank(pair, lg):
            return np.nan_to_num(self._max_p(pair, lg), nan=1.0)

        pinned = []
        for (ci, ei), lags in self._required_any.items():
            present = [lg for lg in lags if graph[ci, ei, lg] == 1]
            if present and all((ci, ei, lg) in removed for lg in present):
                pinned.append(((ci, ei), lags, present))
        pinned.sort(key=lambda g: min(_rank(g[0], lg) for lg in g[2]))
        for (ci, ei), lags, present in pinned:
            order = sorted(present, key=lambda lg: _rank((ci, ei), lg))
            order += sorted(
                (lg for lg in lags if lg not in present),
                key=lambda lg: _rank((ci, ei), lg),
            )
            keep = self._acyclic_pick(ci, ei, order, lags)
            removals = [r for r in removals if r[:3] != (ci, ei, keep)]
            if graph[ci, ei, keep] != 1:  # a positive lag replacing lag 0
                graph[ci, ei, keep] = 1
                sc = self._any_scores[(ci, ei)].get(keep, (np.nan, 0.0, np.nan))
                val_matrix[ci, ei, keep] = sc[1]
                self._mci_added.append((ci, ei, keep, sc[0]))

        for cause_idx, target_idx, lag, p_val in removals:
            self._mci_removed[(cause_idx, target_idx, lag)] = float(p_val)
            graph[cause_idx, target_idx, lag] = 0
            val_matrix[cause_idx, target_idx, lag] = 0.0
            if self.verbose:
                logger.info(
                    "MCI pruned %s(t-%d) -> %s (p=%.4f)",
                    self._var_names[cause_idx],
                    lag,
                    self._var_names[target_idx],
                    p_val,
                )

        return graph, val_matrix, n_tests


from ..algorithms import register_algorithm  # noqa: E402


@register_algorithm("cedar")
def run_cedar(
    df: pd.DataFrame,
    ci_test,
    max_lag: int,
    *,
    alpha_cond1: float = 0.01,
    alpha_cond2: float = 0.01,
    lag_method: str = "partial_dcor",
    lag_pvalue_method: str = "t_test",
    lag_alpha: float = 0.05,
    n_permutations: int = 200,
    normalize: str | None = "minmax",
    filter_children: bool = False,
    direction_threshold: float = 1.2,
    direction_method: str = "dcor",
    prune: bool = True,
    alpha_mci: float | None = None,
    sweep_all_lags: bool = False,
    max_prune_path: int | None = None,
    include_lag0: bool = False,
    multi_lag: bool = True,
    multi_lag_keep: str = "first",
    target_var: str | None = None,
    n_jobs: int = 1,
    verbose: bool = False,
    forbidden: list | None = None,
    required: list | None = None,
    knowledge=None,
    impute: str | None = None,
    impute_kwargs: dict | None = None,
    include_C: bool = False,
    c_preset: str = "linear",
    c_array: np.ndarray | None = None,
    include_autoreg: bool = True,
    assume_ar1: bool = True,
    lag_filter: str | None = None,
    lag_filter_frac: float = 0.95,
) -> CedarResult:
    """Run CEDAR causal discovery.

    Convenience wrapper around ``Cedar(...).run()``.

    Parameters
    ----------
    df : pd.DataFrame
        Time series data.
    ci_test : CIT_Base
        Conditional independence test.
    max_lag : int
        Maximum lag.
    alpha_cond1 : float
        Threshold for dependence test (Cond1).
    alpha_cond2 : float
        Threshold for independence test (Cond2).
    lag_method : str
        Lag importance method: ``"partial_dcor"`` (default), ``"dcor"``,
        ``"dcor_biased"``, ``"pearson"``, ``"lasso"`` or a callable.  See
        :class:`Cedar` for details.
    lag_pvalue_method : str, default ``"t_test"``
        Lag significance testing: ``"t_test"``, ``"circular_shift"`` or
        ``"permutation"`` (legacy). See :class:`Cedar` for details.
    lag_alpha : float
        P-value threshold for lag significance.
    n_permutations : int
        Permutations for lag significance.
    normalize : str or None
        Normalization method: ``"minmax"`` (default), ``"zscore"`` or ``None``.
    filter_children : bool
        Apply direction strength filter.
    direction_threshold : float
        Ratio threshold for child filtering.
    direction_method : str
        Children detection method: ``"dcor"`` (default) or ``"cross_lag"``.
    prune : bool
        Prune indirect edges.
    alpha_mci : float or None
        Separate alpha for MCI pruning (default None → same as alpha_cond2).
    sweep_all_lags : bool
        Test every lag 1..max_lag regardless of lag-selection significance.
    max_prune_path : None
        Deprecated, has no effect (see :class:`Cedar`). Passing a value warns.
    include_lag0 : bool
        Include contemporaneous effects.
    multi_lag : bool, default True
        Test every significant lag of a pair, not only the strongest one.
    multi_lag_keep : str, default ``"first"``
        With ``multi_lag``: ``"first"`` or ``"all"`` accepted lags per pair.
    target_var : str or None, default None
        Column of ``df`` to discover the causes of: only edges into it are
        searched (O(d)), not its effects. ``None`` runs full discovery.
    n_jobs : int
        Threads for the lag importance scores and the resampling lag
        p-values.
    verbose : bool
        Enable logging.
    forbidden : list of tuple, optional
        Deprecated: use ``knowledge=CausalKnowledge().forbid_edge(...)``.
        ``(cause, effect, lag)`` triples.
        Edges to forbid. Each tuple is ``(cause_var, effect_var, lag)`` where
        ``lag`` is an integer in ``1..max_lag`` (or 0 with ``include_lag0``,
        never for a self-loop), or ``None`` to forbid the pair at all lags; a
        forbidden lag outside the searched lags has no effect. Invalid entries
        (another shape, an unknown name, a bool / float / negative lag, and for
        ``required`` a lag outside the searched lags) raise, as for
        ``knowledge=``. A positive-lag self-loop (``(x, x, lag)``, lag >= 1)
        is accepted here, in this list and in ``required``, as a legacy
        compatibility exception until the lists go in 0.31; ``knowledge=``
        rejects Cedar self-pair constraints.
    required : list of tuple, optional
        Deprecated: use ``knowledge=CausalKnowledge().require_edge(...)``.
        ``(cause, effect, lag)`` triples.
        Edges to force into the graph regardless of CI test outcome. Same
        format as ``forbidden``. Required edges are also protected from MCI
        pruning. ``lag=None`` forces the edge at *every* lag 1..max_lag; for
        "at some lag" use ``knowledge.require_edge(..., quantifier="any")``.
    knowledge : CausalKnowledge, optional
        Edge constraints merged into ``forbidden``/``required``, including
        the lag-range ``forbid_edge(cause, effect, lags)`` and
        ``require_edge(cause, effect, lags, quantifier)``. With ``quantifier="any"`` the pair
        is restricted to ``lags``, every lag in the range is tested, and the
        last surviving lag is never removed: if none is accepted, the lag with
        the smallest Cond1 p-value is added (and if MCI would remove every
        accepted lag, the one with the smallest max(p_cond1, p_mci) is kept),
        with a warning when no lag is significant (see ``CedarResult.knowledge_unsupported``). The
        cause is then always a candidate for that effect, so it enters the
        conditioning sets of the effect's other candidates (and its MCI
        parents): their tests can change, and a wrong prior adds a noise
        regressor to them. The effect's test window also grows to the largest
        required lag, so its other candidates are tested on fewer rows.
    impute : str or None, default None
        Missing-value strategy.
        ``None`` / ``'pairwise_complete'`` — drop NaN rows per CI test
        (default, no pre-processing). A query left with too few rows is
        untestable and its decision is skipped (see below).
        ``'var_em'`` — fill NaN via iterative VAR-EM before lag selection
        and CI testing. A single fill treats imputed values as observed and
        inflates false positives.
        ``'mi'`` (experimental for Cedar) — multiple imputation, used in the
        CI stages only: ``m`` stochastic completions
        (:func:`causalts.imputation.mi_impute`), every Cond1 / Cond2 / MCI
        test run on each and pooled
        (:class:`~causalts.ci_tests.mi_pooled.MIPooledCIT`; Rubin's rules for
        ``ParCorr``, experimental pooled p-values for the nonlinear tests,
        see ``run_cdnots``). Lag selection
        runs on the observed data, so its uncertainty and any selection error
        caused by the gaps are not propagated. GCM / PCM moment pooling is
        experimental; assumes MAR.
        With gaps (any ``impute`` except ``'var_em'``) an untestable CI query
        (too few complete rows, a numerical failure) skips that decision
        instead of reading a p-value into it; the count is in
        ``result.impute_info``.
    impute_kwargs : dict, optional
        Extra keyword arguments forwarded to the imputer (e.g.
        ``{"p": 2, "max_iter": 10}`` for ``var_em``; ``m`` (10), ``seed`` (0),
        ``n_lags`` (``max_lag``), ``n_sweeps`` (50), ``ridge`` (1.0) and
        ``allow_short_imputation_lag`` (False) and ``pooling`` ("auto") for
        ``mi``).
    include_C : bool, default False
        Append a nonstationarity time-index variable (C node) to the data
        before discovery. C is treated as a pure cause — it is tested as a
        potential cause of every X_j but never as an effect. Lag selection
        then scores lag 0 so the contemporaneous C(t) → X_j(t) edge can be
        detected; X-X lag-0 edges are still searched only with
        ``include_lag0``.
    c_preset : str, default ``'linear'``
        C basis preset. Same options as in ``run_cdnots``:
        ``'linear'``, ``'linear+quad'``, ``'linear+sin'``, ``'linear+exp'``,
        ``'step'``, ``'step+linear'``.
    c_array : ndarray, optional
        Custom C basis of shape ``(T, k)``. Overrides ``c_preset`` when
        provided.
    include_autoreg : bool, default True
        Add autoregressive self-loops ``Xi(t-k) → Xi(t)`` for each
        variable's detected AR order. Self-loops are added before MCI
        pruning and are exempt from pruning.
    assume_ar1 : bool, default True
        When ``True`` (default): add lag-1 self-loops for all variables,
        no order detection. When ``False``: use BIC (T·log(RSS/T) + k·log(T))
        to select AR order per variable.
    lag_filter : {None, "ar_relative"}, default None
        ``"ar_relative"`` drops, before the lag significance tests, every
        candidate cause whose peak lag importance for an effect is below
        ``lag_filter_frac`` times the effect's own peak self-lag importance.
        With ``lag_method="partial_dcor"`` (the default) the effect is first
        residualised on its own lag 1, so its self-lag importance is close to
        0 and the filter removes almost nothing (a warning says so); use it
        with a score that keeps the self-lag, such as ``"dcor"``.
    lag_filter_frac : float, default 0.95
        Share of the effect's self-lag importance a cause must reach under
        ``lag_filter="ar_relative"``.

    Returns
    -------
    CedarResult
        Includes ``ar_order`` (col index → detected AR order) and
        ``ar_violations`` (variable names with AR order ≥ 2).
    """
    df = normalize_nullable_numeric(df)
    algo = Cedar(
        df=df,
        ci_test=ci_test,
        max_lag=max_lag,
        alpha_cond1=alpha_cond1,
        alpha_cond2=alpha_cond2,
        lag_method=lag_method,
        lag_pvalue_method=lag_pvalue_method,
        lag_alpha=lag_alpha,
        n_permutations=n_permutations,
        normalize=normalize,
        filter_children=filter_children,
        direction_threshold=direction_threshold,
        direction_method=direction_method,
        prune=prune,
        alpha_mci=alpha_mci,
        sweep_all_lags=sweep_all_lags,
        max_prune_path=_warn_max_prune_path(max_prune_path),
        include_lag0=include_lag0,
        multi_lag=multi_lag,
        multi_lag_keep=multi_lag_keep,
        target_var=target_var,
        n_jobs=n_jobs,
        verbose=verbose,
        forbidden=forbidden,
        required=required,
        knowledge=knowledge,
        impute=impute,
        impute_kwargs=impute_kwargs,
        include_C=include_C,
        c_preset=c_preset,
        c_array=c_array,
        include_autoreg=include_autoreg,
        assume_ar1=assume_ar1,
        lag_filter=lag_filter,
        lag_filter_frac=lag_filter_frac,
    )
    return algo.run()
