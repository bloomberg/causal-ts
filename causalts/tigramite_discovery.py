# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tigramite discovery algorithm wrappers.

Run PCMCI+, PCMCI, and other tigramite discovery algorithms and get results
in causal-ts standard format: binary (d, d, max_lag+1) graphs compatible
with all downstream features (effects, forecasting, queries).

Requires tigramite: pip install tigramite
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from ._warnings import external_stacklevel
from .tigramite_result import smallest_level
from .utils.helpers import normalize_nullable_numeric

if TYPE_CHECKING:
    from .tigramite_result import TigramiteResult


def tigramite_available() -> bool:
    """Check if tigramite is installed."""
    try:
        import tigramite  # noqa: F401

        return True
    except ImportError:
        return False


def _require_tigramite(feature: str = "tigramite discovery"):
    if not tigramite_available():
        raise ImportError(
            f"{feature} requires tigramite. Install with: pip install "
            '"causalts[tigramite]" (or "causalts[recommended]" for the common '
            "integrations)"
        )


def _query_layout(test, X, Y, Z, n_vars):
    """Register a query's lag depth with a residual-score test (GCM, PCM, WGCM).

    Their cross-fitting embargo is sized from the deepest embedded lag, as
    CDNOTS does with ``set_lag_structure``: below it, training and held-out
    rows share raw observations. The layout given is ``lags = 0 .. max_lag``
    (never below 1, the tests' default embargo). Other tests are left alone:
    LinSig, for one, reads a column's variable from the layout, and the
    per-query array does not follow that column order.
    """
    from .ci_tests._residual_score import ResidualScoreCIT

    target = getattr(test, "bases", None)
    target = target[0] if target else test
    if not isinstance(target, ResidualScoreCIT):
        return
    all_vars = list(X) + list(Y) + (list(Z) if Z else [])
    max_lag = max((abs(int(v[1])) for v in all_vars), default=0)
    lags = list(range(max(max_lag, 1) + 1))
    test.set_lag_structure(n_vars=n_vars, lags=lags)


class CITestAdapter:
    """Adapter that wraps a causal-ts CIT_Base GPU test for use with tigramite.

    Tigramite's PCMCI expects CI tests inheriting from CondIndTest with
    a `get_dependence_measure(array, xyz)` → stat interface. Causal-ts GPU
    tests (KCI, SplitKCI, DFCIT, etc.) use `__call__(X, Y, Z)` →
    (pval, stat) with column indices.

    This adapter bridges the gap: it presents a CondIndTest-compatible
    interface while delegating the actual computation to the GPU test.

    Usage::

        from causalts.ci_tests import SplitKCI
        gpu_test = SplitKCI()
        G_hat, info = run_pcmciplus(df, tau_max=3, ci_test=gpu_test)

    The adapter is created automatically when a CIT_Base instance is passed
    to run_pcmciplus/run_pcmci/run_tigramite.
    """

    def __init__(self, gpu_test, significance="analytic", verbosity=0):
        self._gpu_test = gpu_test
        self._cached_pval = None
        self.significance = significance
        self.verbosity = verbosity
        self.pvalue_cache = {}
        self.pvalue_local = {}
        self.n_tests = 0
        self.n_actual_tests = 0
        self.n_really_done = 0
        self.two_sided = False
        self.recycle_residuals = False
        self.confidence = None
        self.dataframe = None
        self.param_hash = "gpu_adapter"
        self._measure = f"gpu_{type(gpu_test).__name__}"
        #: Untestable queries, ``{(X, Y, Z): reason}`` (abstention mode only).
        self.untested = {}
        #: ``{(X, Y): abstained?}`` for the latest query on each link; in
        #: PCMCI the latest is the MCI query that writes ``p_matrix``.
        self.last_abstained = {}
        #: ``{(i, j, tau): set of tested p-values}``; PCMCI+ keeps the
        #: largest p over a link's tests in ``p_matrix``.
        self.tested_p = {}
        #: ``(X, Y)`` keys with at least one abstained query.
        self.untested_links_seen = set()
        self._abstain = False

    def _set_abstain(self, abstain):
        """Abstention mode: an untestable query (too few complete rows, a
        numerical failure) answers ``p = 0`` -- the link is kept and no
        separating set is recorded -- and is logged in :attr:`untested`.
        On whenever the data have missing values."""
        from .ci_tests.abstain import enable_strict

        self._abstain = bool(abstain)
        enable_strict(self._gpu_test, self._abstain)

    def _abstained(self, X, Y, Z, reason):
        from .ci_tests.abstain import UNTESTED_P

        key = (tuple(X), tuple(Y), tuple(Z or ()))
        self.untested.setdefault(key, reason)
        self.last_abstained[(tuple(X), tuple(Y))] = True
        self.untested_links_seen.add((tuple(X), tuple(Y)))
        return 0.0, UNTESTED_P

    def _tested(self, X, Y, pval=None):
        self.last_abstained[(tuple(X), tuple(Y))] = False
        link = _link_of(X, Y)
        if link is not None and pval is not None:
            i, j, tau = link
            self.tested_p.setdefault(link, set()).add(float(pval))
            if tau == 0:
                self.tested_p.setdefault((j, i, 0), set()).add(float(pval))

    def _adequate(self, n_rows, Z):
        from .ci_tests.cit_test import sample_adequate

        ms = getattr(self._gpu_test, "_min_samples", 30)
        return sample_adequate(n_rows, ms, len(Z or ()))

    @property
    def measure(self):
        return self._measure

    def set_dataframe(self, dataframe):
        """Called by tigramite's PCMCI to provide data."""
        self.dataframe = dataframe
        self._set_abstain(getattr(dataframe, "missing_flag", None) is not None)
        data = self._extract_data(dataframe)
        if data is not None:
            self._gpu_test.data = data

    def _extract_data(self, dataframe):
        """Extract numpy array from tigramite DataFrame."""
        values = dataframe.values
        if isinstance(values, dict):
            if len(values) > 1:
                # Reading only the first dataset would silently drop the rest.
                raise ValueError(
                    "a causal-ts CI test cannot run on tigramite's multiple-"
                    "dataset input; pass a tigramite test name (e.g. "
                    "ci_test='tigramite:parcorr') instead"
                )
            return next(iter(values.values()))
        if hasattr(values, "shape"):
            return values
        return None

    def _get_array(self, X, Y, Z=None, tau_max=0, cut_off="2xtau_max", **kwargs):
        """Construct the test array from (var, -lag) tuples.

        Mirrors tigramite's CondIndTest._get_array but simplified. The samples
        are the reference times ``t = cutoff .. T-1`` with the ``cutoff`` of
        tigramite's ``DataFrame.construct_array``: ``2 * tau_max`` for
        ``"2xtau_max"``, ``tau_max`` for ``"tau_max"``, the deepest lag of
        the query for ``"max_lag"``, and the larger of the two for
        ``"max_lag_or_tau_max"`` (and never less than the deepest lag).
        """
        if self.dataframe is None:
            raise RuntimeError("dataframe not set — call set_dataframe first")

        data = self._extract_data(self.dataframe)
        T_full, d = data.shape

        # Determine max lag from X, Y, Z
        all_vars = list(X) + list(Y) + (list(Z) if Z else [])
        max_lag = max(abs(t[1]) for t in all_vars) if all_vars else 0

        if cut_off == "2xtau_max":
            cutoff = 2 * tau_max
        elif cut_off == "max_lag":
            cutoff = max_lag
        elif cut_off == "tau_max":
            cutoff = tau_max
        else:  # "max_lag_or_tau_max", and any other value as before
            cutoff = max(tau_max, max_lag)
        # A lag deeper than the cutoff would read before the start of the
        # series (tigramite does not guard this); never cut fewer rows.
        cutoff = max(cutoff, max_lag)

        T = T_full - cutoff

        # Build array (dim, T) and xyz
        arrays = []
        xyz_list = []

        for group_idx, group in enumerate([X, Y, Z]):
            if group is None:
                continue
            for var_idx, lag in group:
                col = data[cutoff + lag : cutoff + lag + T, var_idx]
                arrays.append(col)
                xyz_list.append(group_idx)

        array = np.array(arrays)  # (dim, T)
        xyz = np.array(xyz_list)

        # With tigramite's ``missing_flag`` the flagged values are NaN in
        # ``dataframe.values``; drop every sample in which any X/Y/Z entry (at
        # its own lag) is missing, as tigramite's construct_array does.
        if getattr(self.dataframe, "missing_flag", None) is not None:
            if getattr(self.dataframe, "remove_missing_upto_maxlag", False):
                raise NotImplementedError(
                    "remove_missing_upto_maxlag is not supported with a "
                    "causal-ts CI test"
                )
            array = array[:, ~np.isnan(array).any(axis=0)]

        # Nonzero tracking (simplified)
        nonzero_X = [i for i, g in enumerate(xyz_list) if g == 0]
        nonzero_Y = [i for i, g in enumerate(xyz_list) if g == 1]
        nonzero_Z = [i for i, g in enumerate(xyz_list) if g == 2]
        XYZ = (
            [i for i, g in enumerate(xyz_list) if g == 0],
            [i for i, g in enumerate(xyz_list) if g == 1],
            [i for i, g in enumerate(xyz_list) if g == 2] or None,
        )

        return (
            array,
            xyz,
            XYZ,
            None,
            nonzero_X,
            nonzero_Y,
            nonzero_Z if nonzero_Z else None,
            None,
        )

    def _load_query(self, array, xyz):
        """Hand the test this query's ``(T, dim)`` array; return its ``(X, Y,
        Z)`` column indices into it."""
        # array is (dim, T), xyz marks [0=X, 1=Y, 2=Z]
        x_dims = np.where(xyz == 0)[0]
        y_dims = np.where(xyz == 1)[0]
        z_dims = np.where(xyz == 2)[0]

        # Set data on GPU test as the combined (T, dim) array
        combined = np.ascontiguousarray(array.T.copy())
        self._gpu_test.data = combined

        # Call with column indices into the combined array.
        # Most GPU tests expect X and Y as single ints, Z as a list.
        n_x = len(x_dims)
        n_y = len(y_dims)
        x_cols = list(range(n_x))
        y_cols = list(range(n_x, n_x + n_y))
        z_cols = list(range(n_x + n_y, array.shape[0])) if len(z_dims) > 0 else []

        # Unwrap single-element X/Y to int (CIT_Base convention)
        if len(x_cols) == 1:
            x_cols = x_cols[0]
        if len(y_cols) == 1:
            y_cols = y_cols[0]

        return x_cols, y_cols, z_cols

    def get_dependence_measure(self, array, xyz, data_type=None):
        """Run the GPU CI test and return the test statistic.

        The p-value is cached internally and returned by
        get_analytic_significance().
        """
        pval, stat = self._gpu_test(*self._load_query(array, xyz))
        self._cached_pval = pval
        return stat

    def get_analytic_significance(self, value, T, dim, xyz=None):
        """Return the cached p-value from the last get_dependence_measure call."""
        if self._cached_pval is not None:
            return self._cached_pval
        return 0.0

    def get_shuffle_significance(self, array, xyz, value, **kwargs):
        """Not needed — GPU tests compute p-values internally."""
        return self._cached_pval if self._cached_pval is not None else 0.0

    def run_test(
        self,
        X,
        Y,
        Z=None,
        tau_max=0,
        cut_off="2xtau_max",
        alpha_or_thres=None,
        **kwargs,
    ):
        """Run the CI test — main entry point called by PCMCI."""
        array, xyz, XYZ, data_type, *_ = self._get_array(
            X, Y, Z, tau_max=tau_max, cut_off=cut_off
        )
        n_vars = self._extract_data(self.dataframe).shape[1]
        _query_layout(self._gpu_test, X, Y, Z, n_vars)

        self.n_tests += 1
        self.n_actual_tests += 1

        from .ci_tests.cit_test import CIUntestableError

        if self._abstain and not self._adequate(array.shape[1], Z):
            # The shared sample-adequacy rule, on the complete-case rows.
            val, pval = self._abstained(X, Y, Z, "insufficient_samples")
        elif array.shape[1] == 0:
            val, pval = 0.0, 1.0
        else:
            try:
                val = self.get_dependence_measure(array, xyz)
                pval = self._cached_pval
                self._tested(X, Y, pval)
            except CIUntestableError as err:
                if not self._abstain:
                    raise
                val, pval = self._abstained(X, Y, Z, err.reason)

        if alpha_or_thres is None:
            return val, pval
        else:
            dependent = pval <= alpha_or_thres
            return val, pval, dependent

    def run_test_raw(self, x, y, z=None, **kwargs):
        """Run directly on arrays (T, d_x), (T, d_y), (T, d_z)."""
        if z is not None:
            array = np.vstack((x.T, y.T, z.T))
            xyz = np.array([0] * x.shape[1] + [1] * y.shape[1] + [2] * z.shape[1])
        else:
            array = np.vstack((x.T, y.T))
            xyz = np.array([0] * x.shape[1] + [1] * y.shape[1])

        val = self.get_dependence_measure(array, xyz)
        pval = self._cached_pval
        return val, pval

    def get_measure(self, X, Y, Z=None, tau_max=0, data_type=None):
        """The test statistic of one query, without its p-value bookkeeping.

        tigramite calls this for value-only runs (``fullci`` / ``bivci`` with
        ``val_only=True``). It is the statistic the wrapped test returns, so
        for ``ParCorr`` the partial correlation, as tigramite ParCorr's. Through
        the test's ``statistic`` (CIT_Base), so ``CMIknn`` runs no shuffle
        null and caches no p-value; other permutation tests run in full.
        An empty or (with gaps) untestable query gives NaN; a test that
        returns no finite statistic raises ``ValueError``.
        """
        array, xyz, *_ = self._get_array(X, Y, Z, tau_max=tau_max)
        if array.shape[1] == 0 or (
            self._abstain and not self._adequate(array.shape[1], Z)
        ):
            return np.nan
        n_vars = self._extract_data(self.dataframe).shape[1]
        _query_layout(self._gpu_test, X, Y, Z, n_vars)
        cols = self._load_query(array, xyz)
        stat_only = getattr(self._gpu_test, "statistic", None)
        val = stat_only(*cols) if stat_only is not None else self._gpu_test(*cols)[1]
        try:
            val = float(val)
        except (TypeError, ValueError):
            val = np.nan
        if not np.isfinite(val):
            raise ValueError(
                f"{type(self._gpu_test).__name__} returned no finite test "
                "statistic, which a value-only run reports; pass "
                f"{self._tigramite_alternative()}a test with a statistic"
            )
        return val

    def _tigramite_alternative(self):
        """``"ci_test='tigramite:<name>' or "`` when tigramite has a test of
        the wrapped test's name, else ``""`` (for error messages)."""
        from .tigramite_result import tigramite_alternative

        name = getattr(self._gpu_test, "ci_test_name", None)
        alt = tigramite_alternative(name) if name is not None else None
        return f"ci_test={alt!r} or " if alt else ""

    def get_confidence(self, X, Y, Z=None, tau_max=0, **kwargs):
        """Return None — GPU tests don't provide confidence intervals."""
        return None

    def get_model_selection_criterion(self, j, parents, tau_max=0):
        """The score tigramite uses to pick ``pc_alpha`` from a list (or
        ``pc_alpha=None``).

        For ``ParCorr`` and its subclasses (e.g. an override of ``"parcorr"``)
        this is tigramite ``ParCorr``'s (the AIC of the linear regression of
        ``j`` on ``parents``, which does not depend on the test), computed by
        tigramite's ``ParCorr`` on the same data. Other tests have
        no such score, so automatic ``pc_alpha`` selection raises instead of
        silently taking the first candidate.
        """
        from .ci_tests.parcorr import ParCorr

        if isinstance(self._gpu_test, ParCorr):
            from tigramite.independence_tests.parcorr import ParCorr as TgParCorr

            ref = getattr(self, "_criterion_ref", None)
            if ref is None or ref.dataframe is not self.dataframe:
                ref = TgParCorr()
                ref.set_dataframe(self.dataframe)
                self._criterion_ref = ref
            return ref.get_model_selection_criterion(j, parents, tau_max=tau_max)
        alt = self._tigramite_alternative()
        raise ValueError(
            f"{type(self._gpu_test).__name__} has no model-selection score, so "
            "automatic pc_alpha selection (pc_alpha=None or a list) cannot "
            f"choose between levels; pass {alt}a single pc_alpha"
        )

    def _get_array_hash(self, array, xyz, XYZ):
        """Hash for caching."""
        return hash((array.tobytes(), xyz.tobytes()))

    def save_incremental_cache(self, key, param_hash, pval, val):
        pass


class _ArrayFrame:
    """Minimal stand-in for a tigramite DataFrame: just ``.values``."""

    def __init__(self, values):
        self.values = values


class _MICITestAdapter(CITestAdapter):
    """:class:`CITestAdapter` that pools a test over imputed copies.

    Every query builds the lagged ``(X, Y, Z)`` array on the observed data and
    on each completed copy with the same :meth:`_get_array`, and hands them to
    :class:`~causalts.ci_tests.mi_pooled.MIPooledCIT`. PCMCI is given copy 0
    as its dataframe for bookkeeping only.
    """

    def __init__(self, gpu_test, observed, frames, m, seed, pooling="auto"):
        from .ci_tests.mi_pooled import MIPooledCIT

        super().__init__(gpu_test)
        self._mi = MIPooledCIT(gpu_test, m=m, seed=seed, pooling=pooling)
        self._observed = _ArrayFrame(np.asarray(observed, dtype=float))
        self._frames = [_ArrayFrame(np.asarray(f, dtype=float)) for f in frames]
        self._measure = f"mi_{type(gpu_test).__name__}"
        self._abstain = True

    def get_model_selection_criterion(self, j, parents, tau_max=0):
        # No pooled model-selection score exists: the inherited 0.0 would make
        # tigramite silently take the first pc_alpha candidate.
        raise ValueError(
            "impute='mi' does not support automatic pc_alpha selection "
            "(pc_alpha=None or a list); pass a single pc_alpha"
        )

    def set_dataframe(self, dataframe):
        # The pooled test reads the copies; nothing to assign here. Always in
        # abstention mode: MIPooledCIT raises for an untestable query.
        self.dataframe = dataframe

    def _array_on(self, frame, X, Y, Z, tau_max, cut_off):
        saved = self.dataframe
        self.dataframe = frame
        try:
            array, xyz, *_ = self._get_array(X, Y, Z, tau_max=tau_max, cut_off=cut_off)
        finally:
            self.dataframe = saved
        return array, xyz

    def run_test(
        self,
        X,
        Y,
        Z=None,
        tau_max=0,
        cut_off="2xtau_max",
        alpha_or_thres=None,
        **kwargs,
    ):
        from .ci_tests.cit_test import CIUntestableError

        obs, xyz = self._array_on(self._observed, X, Y, Z, tau_max, cut_off)
        self.n_tests += 1
        self.n_actual_tests += 1
        if not self._adequate(obs.shape[1], Z):
            val, pval = self._abstained(X, Y, Z, "insufficient_samples")
        else:
            copies = [
                self._array_on(f, X, Y, Z, tau_max, cut_off)[0].T for f in self._frames
            ]
            self._mi.set_mi_data(obs.T, copies)
            _query_layout(self._mi, X, Y, Z, self._observed.values.shape[1])
            n_x = int((xyz == 0).sum())
            n_y = int((xyz == 1).sum())
            x_cols = list(range(n_x))
            y_cols = list(range(n_x, n_x + n_y))
            z_cols = list(range(n_x + n_y, obs.shape[0]))
            x_cols = x_cols[0] if len(x_cols) == 1 else x_cols
            y_cols = y_cols[0] if len(y_cols) == 1 else y_cols
            try:
                pval, val = self._mi(x_cols, y_cols, z_cols)
                self._tested(X, Y, pval)
            except CIUntestableError as err:
                val, pval = self._abstained(X, Y, Z, err.reason)
        self._cached_pval = pval
        if alpha_or_thres is None:
            return val, pval
        return val, pval, pval <= alpha_or_thres

    def run_test_raw(self, x, y, z=None, **kwargs):
        raise NotImplementedError("run_test_raw is not available with impute='mi'")


#: ``impute`` values accepted by run_pcmci / run_pcmciplus.
_PCMCI_IMPUTE_CHOICES = (None, "pairwise_complete", "var_em", "mi")
#: ``impute_kwargs`` accepted by ``impute="var_em"`` (:func:`var_em_impute`).
_VAR_EM_KWARGS = ("p", "max_iter", "tol", "verbose")


def _check_mi_pc_alpha(pc_alpha, method):
    """Reject automatic pc_alpha selection with MI before the copies are drawn.

    A one-element list is turned into a fixed alpha by the callers.
    """
    if pc_alpha is None or np.size(pc_alpha) > 1:
        raise ValueError(
            f"{method}: impute='mi' does not support automatic pc_alpha selection "
            "(pc_alpha=None or a list); pass a single pc_alpha"
        )


def _warn_inf_with_tigramite_test(df, method):
    """Warn that a tigramite-native test turns infinite values into lost links.

    The causal-ts tests raise on an infinite tested value; tigramite's give
    NaN statistics there, and those links are silently left out.
    """
    num = df.select_dtypes(include=[np.number])
    with np.errstate(invalid="ignore"):
        inf_cols = [str(c) for c in num.columns if np.isinf(num[c].to_numpy()).any()]
    if inf_cols:
        warnings.warn(
            f"{method}: column(s) {inf_cols} contain infinite values; a tigramite "
            "CI test gives NaN statistics for tests that read them, so their "
            "links can be missing from the result. Replace the infinite values "
            "(e.g. with NaN and impute=...) first.",
            UserWarning,
            stacklevel=external_stacklevel(),
        )


def _impute_setup(
    df,
    ci_test,
    ci_kwargs,
    impute,
    impute_kwargs,
    tau_max,
    method,
    pc_alpha=0.05,
    level=None,
):
    """``(tigramite DataFrame, CI test)`` for run_pcmci / run_pcmciplus.

    ``impute=None`` raises on NaN (tigramite rejects it). ``"pairwise_complete"``
    routes NaN through tigramite's ``missing_flag`` (complete case per test).
    ``"var_em"`` fills ``df`` once before discovery. ``"mi"`` draws the
    completed copies and returns a pooled adapter; ``"parcorr"`` (the default)
    is built through the registry, ``"tigramite:parcorr"`` runs as
    ``ParCorr`` (the same partial-correlation t-test), and other names raise
    ``NotImplementedError``.
    """
    if ci_test is None:
        ci_test = "parcorr"
    if impute not in _PCMCI_IMPUTE_CHOICES:
        raise ValueError(
            f"{method}: impute must be one of {list(_PCMCI_IMPUTE_CHOICES)}, "
            f"got {impute!r}"
        )
    impute_kwargs = dict(impute_kwargs or {})
    if impute in (None, "pairwise_complete") and impute_kwargs:
        raise ValueError(
            f"{method}: impute={impute!r} takes no impute_kwargs, got "
            f"{sorted(impute_kwargs)}"
        )
    if impute == "var_em":
        unknown = set(impute_kwargs) - set(_VAR_EM_KWARGS)
        if unknown:
            raise ValueError(
                f"{method}: impute='var_em' takes impute_kwargs "
                f"{sorted(_VAR_EM_KWARGS)}, got unknown {sorted(unknown)}"
            )
    if impute == "mi":
        from .cdnots._prep import _mi_imputer_kwargs, _mi_settings

        mi_kw = _mi_settings(impute_kwargs, tau_max)
        # Before the no-NaN skip, as in CDNOTS and Cedar: an unsupported test
        # raises whether or not the data have gaps.
        base = _mi_base_test(ci_test, ci_kwargs, method, mi_kw["pooling"], df, level)

    # nullable Float64/Int64 with pd.NA: older pandas cannot cast them to float
    df = normalize_nullable_numeric(df)
    has_nan = bool(df.isna().any().any())
    if impute == "mi" and has_nan:  # before the (costly) copies are drawn
        _check_mi_pc_alpha(pc_alpha, method)
    if impute in ("var_em", "mi") and not has_nan:
        warnings.warn(
            f"impute={impute!r} was set but the DataFrame has no NaN values; "
            "skipping imputation.",
            UserWarning,
            stacklevel=3,
        )
    if impute != "mi" or not has_nan:
        if impute == "var_em" and has_nan:
            from .imputation import var_em_impute

            df = var_em_impute(df, **impute_kwargs)
        cit = _make_tigramite_ci_test(ci_test, df, level, **(ci_kwargs or {}))
        if not isinstance(cit, CITestAdapter):
            _warn_inf_with_tigramite_test(df, method)
        return _to_tigramite_df_missing(df, impute, method), cit

    from .imputation import mi_impute

    frames = mi_impute(df, **_mi_imputer_kwargs(mi_kw))
    values = [f.to_numpy(dtype=float) for f in frames]
    cit = _MICITestAdapter(
        base,
        df.to_numpy(dtype=float),
        values,
        m=mi_kw["m"],
        seed=mi_kw["seed"],
        pooling=mi_kw["pooling"],
    )
    cit.mi_settings = mi_kw
    cit.mi_frames_attrs = [dict(f.attrs) for f in frames]
    return _to_tigramite_df(frames[0]), cit


def _ci_provenance(cit):
    """``{"provider", "name"}`` for the CI test a wrapper ran (``info["ci_test"]``).

    ``provider`` is ``"causal-ts"`` for a causal-ts class (``name`` the
    registry name, else the class name), ``"tigramite"`` (``name`` the class
    name, e.g. ``"ParCorr"``) or ``"user"`` for any other class, including one
    registered over a built-in name; ``"user"`` also records ``class``
    (``module.qualname``). ``mi_pooled`` is set for ``impute="mi"``'s pooled
    copies. A test run through the adapter and not pooled also gets
    ``execution`` (device, device_probe, backend). Pass the test the engine
    ran: tigramite deep-copies the one it is given (``pcmci.cond_ind_test``).
    """
    from .ci_tests import resolve_ci_test

    test = getattr(cit, "_gpu_test", None) if isinstance(cit, CITestAdapter) else None
    obj = cit if test is None else test
    cls = type(obj)
    module = cls.__module__ or ""
    name = getattr(obj, "ci_test_name", None)
    if module == "tigramite" or module.startswith("tigramite."):
        provider = "tigramite"
    elif module.startswith("causalts.") and (
        name is None or resolve_ci_test(name).builtin
    ):
        provider = "causal-ts"
    else:
        provider = "user"
    rec = {"provider": provider, "name": name or cls.__name__}
    if provider == "user":
        rec["class"] = f"{module}.{cls.__qualname__}"
    if test is not None:
        from .ci_tests import device_record

        if isinstance(cit, _MICITestAdapter):
            rec["mi_pooled"] = True
        else:
            ex = device_record(test)
            rec["execution"] = {k: ex[k] for k in ("device", "device_probe", "backend")}
    return rec


def _link_of(X, Y):
    """``(i, j, tau)`` for a single-variable PCMCI query ``i(t-tau) -> j(t)``."""
    if len(X) != 1 or len(Y) != 1:
        return None
    (i, ti), (j, tj) = X[0], Y[0]
    if tj != 0:
        return None
    return int(i), int(j), -int(ti)


def _mask_untested_links(result, cit, method="pcmci"):
    """Untested PCMCI links: keep them, but report no p-value.

    An abstained query answers ``p = 0`` so the link is kept (no separating
    set). Where that answer is what ``p_matrix`` holds, the ``p_matrix`` /
    ``val_matrix`` entry is set to NaN, so it never reads as the strongest
    discovery. PCMCI writes ``p_matrix`` from each link's last (MCI) query, so
    a link is masked when that query abstained. PCMCI+ keeps the largest p over
    a link's skeleton tests, so a link is masked when its entry is not one of
    its tested p-values (every query on it abstained). Returns the
    ``(i, j, tau)`` links.
    """
    last = getattr(cit, "last_abstained", None)
    if not last:
        return []
    pm = result["p_matrix"]
    vm = result.get("val_matrix")
    tested = getattr(cit, "tested_p", {})
    if method == "pcmciplus":
        keys = getattr(cit, "untested_links_seen", set())
    else:
        keys = [key for key, abstained in last.items() if abstained]
    links = set()
    for X, Y in keys:
        link = _link_of(X, Y)
        if link is None:
            continue
        i, j, tau = link
        if not 0 <= tau < pm.shape[2]:
            continue
        if method == "pcmciplus" and float(pm[i, j, tau]) in tested.get(link, set()):
            continue  # the entry is a tested p-value (the max over its tests)
        if method != "pcmciplus" and tau == 0:
            # PCMCI symmetrises lag 0 with the larger p of the two directions:
            # a tested reverse query decided the entry.
            rev = (((j, 0),), ((i, 0),))
            if last.get(rev) is False:
                continue
        links.add(link)
        if tau == 0:
            links.add((j, i, 0))
    for i, j, tau in links:
        pm[i, j, tau] = np.nan
        if vm is not None:
            vm[i, j, tau] = np.nan
    return sorted(links)


def _abstention_mode(tig_df, cit):
    """Whether this PCMCI run abstains on untestable queries."""
    return isinstance(cit, CITestAdapter) and (
        isinstance(cit, _MICITestAdapter)
        or getattr(tig_df, "missing_flag", None) is not None
    )


def _check_fdr_with_abstention(tig_df, cit, fdr_method, method):
    if fdr_method not in (None, "none") and _abstention_mode(tig_df, cit):
        raise ValueError(
            f"{method}: fdr_method={fdr_method!r} is not supported with missing "
            "values and a causal-ts CI test: an untestable query has no p-value "
            "to enter the correction (it would rank as p = 0 and loosen the "
            "threshold for the others). Pass fdr_method='none', or "
            "ci_test='tigramite:parcorr' for tigramite's complete-case ParCorr."
        )


def _tig_impute_info(cit, impute):
    """``(impute_info, untested_queries)`` for run_pcmci / run_pcmciplus."""
    from .cdnots._prep import _impute_info

    abstained = isinstance(cit, CITestAdapter) and cit._abstain
    counts = None
    untested = []
    if abstained:
        counts = {}
        for key, reason in cit.untested.items():
            counts[reason] = counts.get(reason, 0) + 1
            untested.append((*key, reason))
    mi_kw = getattr(cit, "mi_settings", None)
    frames = None
    pooling = None
    if mi_kw is not None:
        frames = cit.mi_frames_attrs
        pooling = cit._mi.pooling_name
    eff = impute if (impute != "mi" or mi_kw is not None) else None
    return _impute_info(eff, mi_kw, frames, pooling, counts), untested


def _mi_base_test(ci_test, ci_kwargs, method, pooling="auto", data=None, level=None):
    """The causal-ts test that ``impute="mi"`` pools for ``ci_test``.

    A causal-ts name is built by
    :func:`~causalts.ci_tests.create_ci_test` (so a test registered over a
    built-in name is the one pooled) on ``data`` with ``ci_kwargs`` (sized by
    ``level`` where the test takes one, as in
    :func:`~causalts.tigramite_result.ci_kwargs_for_level`).
    tigramite's ParCorr (``"tigramite:parcorr"``) runs as
    ``ParCorr``, the same partial-correlation t-test; other tigramite
    tests raise ``NotImplementedError``. Every test is checked by
    :func:`~causalts.ci_tests.mi_pooled.resolve_mi_pool` for ``pooling``
    (``NotImplementedError`` for an unsupported test, ``ValueError`` for a
    rule the test cannot use).
    """
    from .ci_tests.cit_test import CIT_Base
    from .ci_tests.mi_pooled import resolve_mi_pool
    from .tigramite_result import resolve_pcmci_ci_test

    if isinstance(ci_test, str):
        provider, name = resolve_pcmci_ci_test(ci_test)
        if provider == "tigramite" and name != "parcorr":
            raise NotImplementedError(
                f"{method}: impute='mi' supports a causal-ts CI test (a name such "
                f"as 'parcorr', or an instance: ParCorr, GCM, PCM, or a "
                f"nonlinear test such as RAFTCI or RCoT) or tigramite's "
                f"ParCorr, not {ci_test!r}"
            )
        if ci_kwargs and provider == "tigramite":
            raise ValueError(
                f"{method}: ci_kwargs are tigramite ParCorr options and do not "
                "apply with impute='mi'; pass ci_test='parcorr' (ParCorr "
                "options) or a ParCorr instance instead"
            )
        if provider == "tigramite":
            from .ci_tests.parcorr import ParCorr

            base = ParCorr(np.zeros((4, 2)), device="cpu")
        else:
            import inspect

            from .ci_tests import ci_test_class, create_ci_test
            from .tigramite_result import ci_kwargs_for_level

            kw = ci_kwargs_for_level(name, ci_kwargs, level)
            if "device" in inspect.signature(ci_test_class(ci_test)).parameters:
                kw.setdefault("device", "cpu")
            values = (
                np.zeros((4, 2))
                if data is None
                else normalize_nullable_numeric(pd.DataFrame(data)).to_numpy(
                    dtype=float
                )
            )
            base = create_ci_test(ci_test, values, **kw)
    elif isinstance(ci_test, CIT_Base):
        base = ci_test
    else:
        raise NotImplementedError(
            f"{method}: impute='mi' needs ci_test='parcorr' or a causal-ts CI "
            f"test instance, not {type(ci_test).__name__}"
        )
    resolve_mi_pool(base, pooling)
    return base


#: run_tigramite's pc_alpha defaults for the methods that take one.
_PC_ALPHA_DEFAULTS = {"pcalg": 0.01, "pc_stable": 0.2}


def _make_tigramite_ci_test(ci_test, data=None, level=None, /, **ci_kwargs):
    """Build the CI test a wrapper runs from a name, or pass an object through.

    Parameters
    ----------
    ci_test : str or object
        A name (see :func:`~causalts.tigramite_result.resolve_pcmci_ci_test`):
        a causal-ts registry name builds that causal-ts test, wrapped in
        :class:`CITestAdapter`; ``"tigramite:<name>"``, or a name only
        tigramite has, builds tigramite's test. A causal-ts ``CIT_Base``
        instance is wrapped; any other object passes through.
    data : pd.DataFrame or array, optional
        The data, to build a causal-ts test by name on (the adapter hands it
        each query's array later).
    level : float, optional
        The smallest significance level the run tests at, for causal-ts
        tests sized by it (``dfcit``; see
        :func:`~causalts.tigramite_result.ci_kwargs_for_level`).
    **ci_kwargs : dict
        Keyword arguments passed to the CI test constructor (only used
        if ci_test is a string; with an object they are ignored, with a
        ``UserWarning``).

    Returns
    -------
    object
        A tigramite CI test instance (or CITestAdapter wrapping a causal-ts
        test).
    """
    from .ci_tests.cit_test import CIT_Base

    if ci_test is None:
        ci_test = "parcorr"

    if not isinstance(ci_test, str):
        if ci_kwargs:
            # Unchanged behaviour (the object is used as built), but say so.
            warnings.warn(
                f"ci_kwargs {sorted(ci_kwargs)} are ignored: ci_test is an "
                f"already-built {type(ci_test).__name__}. Pass the options to "
                "its constructor, or pass ci_test by name.",
                UserWarning,
                stacklevel=external_stacklevel(),
            )
        if isinstance(ci_test, CIT_Base):
            return CITestAdapter(ci_test)
        return ci_test

    from .tigramite_result import resolve_pcmci_ci_test

    provider, name = resolve_pcmci_ci_test(ci_test)
    if provider == "causal-ts":
        from .ci_tests import create_ci_test

        values = (
            np.zeros((4, 2))
            if data is None
            else np.asarray(
                data.to_numpy(dtype=float) if hasattr(data, "to_numpy") else data,
                dtype=float,
            )
        )
        from .tigramite_result import ci_kwargs_for_level

        test = create_ci_test(
            ci_test, values, **ci_kwargs_for_level(name, ci_kwargs, level)
        )
        if getattr(test, "discrete_cols", None):
            # the adapter hands the test a fresh (T, k) array per query, where
            # column indices into the input data mean nothing
            raise ValueError(
                f"{type(test).__name__} indexes discrete columns of the input "
                "data, which tigramite's per-test arrays do not keep. For mixed "
                "data use cmiknn-mixed with cdnots, cdnots+, grace or reap."
            )
        return CITestAdapter(test)

    if name == "parcorr":
        from tigramite.independence_tests.parcorr import ParCorr

        return ParCorr(**ci_kwargs)
    elif name == "cmiknn":
        from tigramite.independence_tests.cmiknn import CMIknn

        return CMIknn(**ci_kwargs)
    elif name == "gpdc":
        from tigramite.independence_tests.gpdc import GPDC

        return GPDC(**ci_kwargs)
    elif name == "gpdc_torch":
        from tigramite.independence_tests.gpdc_torch import GPDCtorch

        return GPDCtorch(**ci_kwargs)
    elif name == "robust_parcorr":
        from tigramite.independence_tests.robust_parcorr import RobustParCorr

        return RobustParCorr(**ci_kwargs)
    elif name == "parcorr_mult":
        from tigramite.independence_tests.parcorr_mult import ParCorrMult

        return ParCorrMult(**ci_kwargs)
    elif name == "cmiknn_mixed":
        from tigramite.independence_tests.cmiknn_mixed import CMIknnMixed

        return CMIknnMixed(**ci_kwargs)
    elif name == "gsquared":
        from tigramite.independence_tests.gsquared import Gsquared

        return Gsquared(**ci_kwargs)
    else:
        raise ValueError(
            f"Unknown CI test: {ci_test!r}. Available: parcorr, cmiknn, gpdc, "
            f"gpdc_torch, robust_parcorr, parcorr_mult, cmiknn_mixed, gsquared"
        )


def _check_wrapper_input(df, tau_max, method):
    """Reject NumPy input clearly and warn when the series is too short.

    A NumPy array failed later with an ``AttributeError`` (``isna`` or
    ``to_numpy``), so it raises a ``TypeError`` that says what to pass. A
    series whose usable samples (``T - 2 * tau_max``, the rows left by the
    ``cut_off="2xtau_max"`` default of tigramite's tests and of
    :class:`CITestAdapter`) are too few even for a small conditioning set
    still runs, as before, but warns. The bar is a test conditioning on the
    ``tau_max`` own lags of both variables (``|Z| = 2 * tau_max``) keeping at
    least 10 partial-correlation degrees of freedom (``n - 2 - |Z|``), i.e.
    ``T - 2 * tau_max >= 2 * (tau_max + 1) + 10``. It is deliberately not the
    number of lagged variables: PC1 and MCI condition on selected parents
    only, usually a handful.
    """
    if isinstance(df, np.ndarray):
        raise TypeError(
            f"{method} needs a pandas DataFrame, got a NumPy array of shape "
            f"{df.shape}; wrap it first, e.g. pd.DataFrame(X), or call "
            "causalts.tigramite_result.run_tigramite_algorithm, which does."
        )
    if not isinstance(df, pd.DataFrame) or isinstance(tau_max, bool):
        return
    try:
        tau_max = int(tau_max)
    except (TypeError, ValueError):
        return
    T, d = df.shape
    # tigramite's tests (and CITestAdapter) build their arrays with
    # cut_off="2xtau_max", dropping the first 2 * tau_max rows.
    n_eff = T - 2 * tau_max
    min_samples = 2 * (tau_max + 1) + 10
    if d and n_eff < min_samples:
        warnings.warn(
            f"{method}: the series has {T} rows, so tau_max={tau_max} leaves "
            f"{max(n_eff, 0)} usable samples (T - 2 * tau_max), fewer than "
            f"{min_samples}: a CI test conditioning on just the {tau_max} own "
            "lags of both variables has under 10 degrees of freedom. Tests may "
            "lack the samples to detect links, so a sparse or empty graph says "
            "little; use a longer series or a smaller tau_max.",
            UserWarning,
            stacklevel=external_stacklevel(),
        )


def _to_tigramite_df(df: pd.DataFrame):
    """Wrap a pandas DataFrame in tigramite's DataFrame."""
    from tigramite.data_processing import DataFrame as TigramiteDF

    return TigramiteDF(df.to_numpy(dtype=float), var_names=list(df.columns))


def _missing_sentinel(values: np.ndarray) -> float:
    """Return a finite float that does not occur anywhere in ``values``.

    tigramite flags a sample as missing by exact equality with
    ``missing_flag``, so the sentinel must not collide with real data.
    """
    flag = -9.876543210123457e307
    while np.any(values == flag):
        flag = float(np.nextafter(flag, 0.0))
    return flag


def _to_tigramite_df_missing(df: pd.DataFrame, impute, method: str):
    """Wrap ``df`` for PCMCI/PCMCI+, routing NaN through ``missing_flag``.

    With ``impute=None`` NaN raises (as tigramite would), with a message
    listing the ``impute`` options. With ``impute="pairwise_complete"``, NaN is
    replaced by a sentinel that tigramite turns back into NaN internally;
    every CI test then drops the samples in which a tested variable, at its
    lag, is missing (complete case per test).
    """
    from tigramite.data_processing import DataFrame as TigramiteDF

    values = df.to_numpy(dtype=float, copy=True)
    nan_mask = np.isnan(values)
    if not nan_mask.any():
        return TigramiteDF(values, var_names=list(df.columns))
    if impute != "pairwise_complete":
        raise ValueError(
            f"{method}: df contains {int(nan_mask.sum())} missing value(s) "
            "(NaN). Pass impute='mi' (multiple imputation with Rubin-pooled "
            "CI tests), impute='pairwise_complete' (each CI test drops the "
            "samples whose lagged window touches a missing value) or "
            "impute='var_em' (single VAR-EM fill; inflates false positives)."
        )
    flag = _missing_sentinel(values[~nan_mask])
    values[nan_mask] = flag
    return TigramiteDF(values, var_names=list(df.columns), missing_flag=flag)


def tigramite_graph_to_binary(
    tig_graph: np.ndarray,
    p_matrix: np.ndarray | None = None,
    alpha_level: float | None = None,
    undirected: str = "drop",
    conflict: str = "drop",
) -> np.ndarray:
    """Convert a tigramite string graph to causal-ts binary format.

    A binary array cannot express "adjacent but unoriented", so this is a
    **lossy rendering** and how the ambiguous marks are handled is a policy
    choice, not a property of the edge types:

    - ``"-->"`` : directed edge (i causes j at lag tau)
    - ``"<--"`` : reverse directed (j causes i at lag tau)
    - ``"o->"`` : partially oriented (i possibly causes j, from LPCMCI PAGs)
    - ``"<-o"`` : reverse partially oriented
    - ``"o-o"`` : unoriented, contemporaneous adjacency under Markov
      equivalence. **PCMCI+ emits and keeps these** -- dropping them is this
      converter's default, not tigramite's behaviour. See ``undirected``.
    - ``"x-x"`` : conflicting orientation. See ``conflict``.
    - ``"<->"`` : latent common cause. **Always excluded**, and not a policy
      choice: it asserts there is *no* direct edge between i and j, so
      against a DAG ground truth omitting it is the correct rendering.

    Parameters
    ----------
    tig_graph : numpy.ndarray
        Shape (d, d, tau_max+1), dtype string (``str`` or ``bytes``).
    p_matrix : numpy.ndarray or None, optional
        Optional p-value matrix for additional thresholding.
    alpha_level : float or None, optional
        If set with p_matrix, only include edges with p < alpha_level.
    undirected : {"drop", "bidirected"}, optional
        How to render ``"o-o"``. ``"drop"`` (default, and the historical
        behaviour) omits it; ``"bidirected"`` writes symmetric 1s, preserving
        adjacency. Note the default blinds a PCMCI+ baseline in exactly the
        same way ``run_cdnots_plus`` is blinded, so like-for-like comparisons
        are still fair -- but neither sees the contemporaneous adjacencies.
    conflict : {"drop", "bidirected"}, optional
        How to render ``"x-x"``. Defaults to ``"drop"``.

    Returns
    -------
    numpy.ndarray
        Binary ndarray (d, d, tau_max+1), dtype int8.

    Notes
    -----
    Both policies apply at lag 0 only. At a lag ``tau >= 1`` time order fixes
    the direction, so an ``"o-o"``, ``"x-x"``, ``"<--"`` or ``"<-o"`` renders as
    ``i(t-tau) -> j(t)`` and only ``[i, j, tau]`` is written: ``[j, i, tau]``
    is a different link.
    """
    if undirected not in ("drop", "bidirected"):
        raise ValueError(
            f"undirected must be 'drop' or 'bidirected', got {undirected!r}"
        )
    if conflict not in ("drop", "bidirected"):
        raise ValueError(f"conflict must be 'drop' or 'bidirected', got {conflict!r}")

    symmetric = set()
    if undirected == "bidirected":
        symmetric.add("o-o")
    if conflict == "bidirected":
        symmetric.add("x-x")

    tig_graph = np.asarray(tig_graph)
    if tig_graph.dtype.kind == "S":
        # str() of a bytes mark is "b'-->'", which matches no mark below.
        tig_graph = tig_graph.astype(str)

    d = tig_graph.shape[0]
    tau_max_plus_1 = tig_graph.shape[2]
    G = np.zeros((d, d, tau_max_plus_1), dtype=np.int8)

    for i in range(d):
        for j in range(d):
            for tau in range(tau_max_plus_1):
                s = str(tig_graph[i, j, tau]).strip()
                if s in ("-->", "o->"):
                    if p_matrix is not None and alpha_level is not None:
                        if p_matrix[i, j, tau] >= alpha_level:
                            continue
                    G[i, j, tau] = 1
                elif s in ("<--", "<-o"):
                    if p_matrix is not None and alpha_level is not None:
                        if p_matrix[i, j, tau] >= alpha_level:
                            continue
                    # At a lag, time order fixes the direction and the mirror
                    # is a different link: render the forward link instead.
                    if tau == 0:
                        G[j, i, tau] = 1
                    else:
                        G[i, j, tau] = 1
                elif s in symmetric or (tau > 0 and s in ("o-o", "x-x")):
                    if p_matrix is not None and alpha_level is not None:
                        if p_matrix[i, j, tau] >= alpha_level:
                            continue
                    G[i, j, tau] = 1
                    if tau == 0:  # at a lag the mirror is a different link
                        G[j, i, tau] = 1

    return G


#: Private alias kept so the five internal call sites stay untouched.
_tigramite_graph_to_binary = tigramite_graph_to_binary


# ---------------------------------------------------------------------------
# Lag-range knowledge (CausalKnowledge.forbid_edge / require_edge) for PCMCI(+)
# ---------------------------------------------------------------------------


def _reject_knowledge(kwargs, method):
    """Raise for ``knowledge=`` constraints a method cannot enforce."""
    from .knowledge_support import SUPPORTS, check_supported

    if method in SUPPORTS:
        check_supported(kwargs.pop("knowledge", None), method)
        return
    if kwargs.get("knowledge") is not None:
        raise NotImplementedError(
            f"knowledge= is not supported by {method}; use run_pcmci or "
            "run_pcmciplus (or CDNOTS, Cedar, LGES)."
        )
    kwargs.pop("knowledge", None)


def _knowledge_link_assumptions(
    knowledge, var_names, tau_min, tau_max, plus, kwargs, fdr_method
):
    """``knowledge`` -> (tigramite ``link_assumptions``, required cells, groups,
    :class:`~causalts.cdnots.ancestral.ConstraintPlan`).

    Forbidden lags are left out of ``link_assumptions`` (never tested);
    required lags are ``'-->'`` (kept without a test). At lag 0 PCMCI+ can
    forbid one direction (``'<?-'``); PCMCI leaves lag-0 links unoriented, so
    it drops a lag-0 link only when both directions are forbidden, raises for
    a one-direction lag-0 forbid or a lag-0 require, and leaves lag 0 out of
    ``quantifier="any"`` ranges.
    """
    from .cdnots.ancestral import _SHORTHANDS
    from .knowledge_support import check_supported

    check_supported(knowledge, "PCMCI+" if plus else "PCMCI")
    if kwargs.get("link_assumptions") is not None:
        raise ValueError(
            "pass edge constraints either as knowledge= or as link_assumptions, "
            "not both"
        )
    d = len(var_names)
    plan = knowledge.compile(
        var_names, range(tau_min, tau_max + 1), legacy_edges=True, any_lag0=plus
    )
    forbidden, required = set(plan.forbidden), set(plan.required)
    groups = plan.any_lags
    if not plus and tau_min == 0:
        if any(lag == 0 for _, _, lag in required):
            raise ValueError(
                "PCMCI does not orient lag-0 links, so it cannot require one; "
                "use run_pcmciplus or a lag >= 1"
            )
        # quantifier="any" ranges never contain lag 0 here (any_lag0=False above)
        one_way = sorted(
            (i, j) for i, j, lag in forbidden if lag == 0 and (j, i, 0) not in forbidden
        )
        if one_way:
            pairs = [(var_names[i], var_names[j]) for i, j in one_way]
            hint = (
                " exogenous(), sink() and tiers() also forbid lag 0 one way: use "
                "run_pcmciplus, or run with tau_min=1, which keeps only their "
                "lagged part (tiers(..., contemporaneous_only=True) would then "
                "constrain nothing)."
                if any(
                    src.method in _SHORTHANDS
                    for i, j in one_way
                    for src in plan.sources_of("forbidden", (i, j, 0))
                )
                else ""
            )
            raise ValueError(
                "PCMCI does not orient lag-0 links, so it cannot forbid one "
                f"direction at lag 0: {pairs}. To keep that forbid, forbid both "
                "directions or use run_pcmciplus. If lag 0 only came in through "
                "forbid_edge(..., lags=None), pass lags=range(1, tau_max + 1) "
                "(or run with tau_min=1)." + hint
            )
    if groups and fdr_method != "none" and not plus:
        raise ValueError(
            "PCMCI's require_edge(..., quantifier='any') rescue re-runs the MCI tests of a "
            "rescued target only, which cannot be combined with fdr_method; use "
            "fdr_method='none', or run_pcmciplus (which re-runs the whole search)"
        )
    la = {j: {} for j in range(d)}
    for j in range(d):
        for i in range(d):
            for tau in range(tau_min, tau_max + 1):
                if i == j and tau == 0:
                    continue
                la[j][(i, -tau)] = "o?o" if tau == 0 else "-?>"
    for i, j, tau in forbidden:
        if tau > 0:
            la[j].pop((i, -tau), None)
        elif (j, i, 0) in forbidden:
            la[j].pop((i, 0), None)
            la[i].pop((j, 0), None)
        elif plus:  # j -> i stays possible
            la[j][(i, 0)] = "<?-"
            la[i][(j, 0)] = "-?>"
    for i, j, tau in required:
        if tau > 0:
            la[j][(i, -tau)] = "-->"
        else:  # PCMCI+ only (PCMCI raised above)
            la[j][(i, 0)] = "-->"
            la[i][(j, 0)] = "<--"
    return la, required, groups, plan


def _check_pcmci_output(G_hat, plan, method):
    """Final invariant: no forbidden cell and every required cell in
    ``G_hat`` (any-lag groups are checked by the rescue loop, which also
    accepts a found but unoriented lag-0 link)."""
    from .cdnots.ancestral import check_plan_output

    check_plan_output(
        G_hat, plan.forbidden, plan.required, [], list(plan.var_names), method
    )


def _check_fixed_lag0_acyclic(la, var_names, method):
    """Final invariant: the lag-0 links ``la`` fixes as ``'-->'`` (required
    and rescued) are acyclic."""
    from .cdnots.ancestral import check_lag0_acyclic

    arcs = {
        (i, j)
        for j, links in la.items()
        for (i, tau), v in links.items()
        if tau == 0 and v == "-->"
    }
    check_lag0_acyclic(arcs, var_names, method)


def _group_found(graph_raw, G_hat, i, j, lags):
    """Whether ``i -> j`` is in the result at some lag of the group."""
    for lag in lags:
        if lag > 0 and G_hat[i, j, lag]:
            return True
        if lag == 0 and str(graph_raw[i, j, 0]) == "-->":
            return True
    return False


def _rescue_record(var_names, i, j, lags, lag, p):
    rec = {
        "cause": var_names[i],
        "effect": var_names[j],
        "lags": tuple(lags),
        "kept_lags": [lag],
        "max_pvalue": {lag: float(p)},
    }
    warnings.warn(
        f"Required edge {rec['cause']} -> {rec['effect']} (quantifier='any', "
        f"lags={list(lags)}) was not found at any lag; kept at lag {lag} "
        f"(p-value {float(p):.3g}).",
        UserWarning,
        stacklevel=external_stacklevel(),
    )
    return rec


def _lag0_fixed_path(la, src, dst):
    """Whether ``la`` fixes a lag-0 directed path ``src -> ... -> dst``."""
    seen, stack = {src}, [src]
    while stack:
        u = stack.pop()
        if u == dst:
            return True
        for v in la:
            if v not in seen and la[v].get((u, 0)) == "-->":
                seen.add(v)
                stack.append(v)
    return False


def _pick_rescues(groups, rescued, graph_raw, G_hat, p_matrix):
    """``{(i, j): lag}`` for groups the result misses: their smallest-p lag
    (a lag with a finite p-value before any NaN one)."""
    out = {}
    for (i, j), lags in groups.items():
        if (i, j) in rescued or _group_found(graph_raw, G_hat, i, j, lags):
            continue
        out[(i, j)] = min(lags, key=lambda lg: _p_rank(p_matrix[i, j, lg], lg))
    return out


def _p_rank(p, lag):
    """Sort key for a rescue: finite p-values first (a NaN never beats a
    number), then the smaller p, then the smaller lag."""
    p = float(p)
    return (not np.isfinite(p), p if np.isfinite(p) else 0.0, lag)


def run_pcmciplus(
    df: pd.DataFrame,
    tau_max: int,
    ci_test: str | object = "parcorr",
    pc_alpha: float = 0.01,
    tau_min: int = 0,
    contemp_collider_rule: str = "majority",
    conflict_resolution: bool = True,
    fdr_method: str = "none",
    selected_links: dict | None = None,
    link_assumptions: dict | None = None,
    verbosity: int = 0,
    ci_kwargs: dict | None = None,
    return_result: bool = False,
    impute: str | None = None,
    impute_kwargs: dict | None = None,
    knowledge=None,
    **kwargs,
) -> tuple[np.ndarray, dict] | TigramiteResult:
    """Run PCMCI+ and return a binary causal graph.

    PCMCI+ (Runge 2020) discovers lagged and contemporaneous causal links.
    It assumes causal sufficiency and an acyclic contemporaneous graph; lagged
    links are oriented by time, while a lag-0 link it cannot orient comes back
    unoriented (``o-o``) or conflicting (``x-x``) in ``info["graph_raw"]``.
    There is no FDR control unless ``fdr_method`` is set (default ``"none"``).

    Parameters
    ----------
    df : pandas.DataFrame
        Time series DataFrame (T, d).
    tau_max : int
        Maximum time lag to test.
    ci_test : str or object
        A causal-ts registry name (``"parcorr"``, the default and ``None``:
        :class:`~causalts.ci_tests.ParCorr`; ``"cmiknn"``, ``"kci"``,
        ...) runs the causal-ts test through :class:`CITestAdapter`; ``"tigramite:<name>"``,
        or a name only tigramite has (``"gpdc"``, ``"robust_parcorr"``, ...),
        runs tigramite's test (see
        :func:`~causalts.tigramite_result.resolve_pcmci_ci_test`). Objects:
        a tigramite test, or a causal-ts test instance (wrapped).
    pc_alpha : float
        Significance level for the PC skeleton phase.
    tau_min : int
        Minimum lag (0 includes contemporaneous).
    contemp_collider_rule : str
        Rule for contemporaneous collider orientation. "majority"
        (default), "conservative", or "none".
    conflict_resolution : bool
        Resolve orientation conflicts (default True).
    fdr_method : str
        FDR correction method ("none", "fdr_bh", "fdr_by").
    selected_links : dict or None
        Removed: tigramite 5.2 dropped this argument, and any non-None
        value raises ``ValueError``. Use ``link_assumptions`` instead.
    link_assumptions : dict or None
        Dict restricting which links to test, in tigramite format
        ``{j: {(i, -tau): link_type}}`` where ``link_type`` is
        ``"-?>"`` for lagged links and ``"o?o"`` for lag-0 links.
        A link missing from the dict is assumed absent. See the
        tigramite documentation (https://jakobrunge.github.io/tigramite/)
        for the full format.
    verbosity : int
        0=silent, 1=summary, 2=detailed.
    ci_kwargs : dict or None
        Extra kwargs for the CI test constructor (only if ci_test is a
        string).
    impute : {None, "pairwise_complete", "mi", "var_em"}
        How NaN in ``df`` is handled. ``None`` (default): NaN raises
        ``ValueError`` (complete data is passed through unchanged).
        ``"pairwise_complete"``: NaN goes through tigramite's ``missing_flag``
        and each CI test drops the samples in which a tested variable, at its
        lag, is missing (complete case per test); works with every CI test.
        ``"mi"``: multiple imputation with pooled CI tests; ``m`` stochastic
        completions of ``df`` are drawn (:func:`causalts.imputation.mi_impute`)
        and every CI test is run on each and pooled
        (:class:`causalts.ci_tests.mi_pooled.MIPooledCIT`). Supports
        ``ci_test="parcorr"`` (the default) and ``"tigramite:parcorr"`` (both run as
        ``ParCorr``) and
        causal-ts test
        instances (Rubin's rules for ``ParCorr``, ``GCM`` / ``PCM``
        experimental; experimental pooled p-values for the nonlinear tests,
        ``impute_kwargs["pooling"]``; the imputer stays linear-Gaussian, so
        nonlinear value-dependent gaps can over-reject); assumes the gaps are
        missing at random; measured cost at ``m=10`` about 14 times complete
        case with ``ParCorr``, 3-26 times with RaFT and 12-65 with RCoT.
        With gaps (``"pairwise_complete"``, ``"mi"``, causal-ts CI tests) a
        query that fails the shared sample-adequacy rule or hits a numerical
        failure is untestable: the link is kept (no separating set), its
        ``p_matrix`` / ``val_matrix`` entry is NaN when it was the final
        query, and the queries / links are listed in
        ``info["untested_queries"]`` / ``info["untested_links"]``, counted in
        ``info["impute_info"]``. ``"var_em"``: a single
        VAR-EM fill (:func:`causalts.imputation.var_em_impute`) before
        discovery; it treats imputed values as observed and can inflate false
        positives, so prefer ``"pairwise_complete"`` or ``"mi"``. ``"mi"`` and
        ``"var_em"`` are skipped with a warning when ``df`` has no NaN.
    impute_kwargs : dict or None
        For ``impute="mi"``: ``m`` (10), ``seed`` (0), ``n_lags`` (``tau_max``;
        lower raises unless ``allow_short_imputation_lag=True``), ``n_sweeps``
        (50), ``ridge`` (1.0) and ``pooling`` (``"auto"``); the resolved
        values are in
        ``info["impute_info"]["mi"]``. For ``impute="var_em"``: ``p``,
        ``max_iter``, ``tol``, ``verbose``. Unknown keys raise ``ValueError``.
    knowledge : CausalKnowledge or None
        Edge constraints, translated into tigramite ``link_assumptions``
        (so they cannot be combined with ``link_assumptions``). Forbidden lags are not tested; required lags
        are kept without a test. Under ``require_edge(..., quantifier="any")``, if no
        lag in the range is found, the lag with the smallest p-value is
        kept: PCMCI+ is re-run with that link fixed
        (``'-->'``), so every target's tests see it and can change; a wrong
        prior adds a noise regressor to them. Such groups are listed in
        ``info["knowledge_unsupported"]`` (and warned). The re-run uses the
        given ``fdr_method``. Ancestor constraints raise. The compiled
        constraints are ``info["knowledge_plan"]``.
    return_result : bool
        Return a :class:`~causalts.tigramite_result.TigramiteResult` instead
        of the ``(G_hat, info)`` tuple (default False).
    **kwargs : dict
        Extra kwargs passed to pcmci.run_pcmciplus().

    Returns
    -------
    tuple
        Tuple (G_hat, info):

        - G_hat: Binary graph (d, d, tau_max+1), convention
          [cause, effect, lag].
        - info: Dict with keys: method, ci_test (provider and name of the test run), tau_min,
          search_link_assumptions (the search domain before knowledge),
          p_matrix, val_matrix, graph_raw (tigramite's string graph),
          conf_matrix, ambiguous_triples,
          impute_info, untested_queries and untested_links; with
          ``knowledge``, also link_assumptions, knowledge_unsupported and
          knowledge_plan. PCMCI+ selects links at ``pc_alpha``, so there is no
          alpha_level key.

        With ``return_result=True``, a
        :class:`~causalts.tigramite_result.TigramiteResult` instead.
    """
    _require_tigramite("PCMCI+")
    _check_wrapper_input(df, tau_max, "PCMCI+")
    from tigramite.pcmci import PCMCI

    if selected_links is not None:
        raise ValueError(
            "selected_links is deprecated and removed in tigramite 5.2; "
            "use link_assumptions instead."
        )

    if impute == "mi" and pc_alpha is not None and np.size(pc_alpha) == 1:
        # one candidate is a fixed alpha; PCMCI+ would still send a list to its
        # scoring optimizer, which MI cannot serve
        pc_alpha = float(np.ravel(pc_alpha)[0])
    tig_df, cit = _impute_setup(
        df,
        ci_test,
        ci_kwargs,
        impute,
        impute_kwargs,
        tau_max,
        "run_pcmciplus",
        pc_alpha=pc_alpha,
        level=smallest_level([("pc_alpha", pc_alpha)], "pcmciplus"),
    )
    _check_fdr_with_abstention(tig_df, cit, fdr_method, "run_pcmciplus")

    pcmci = PCMCI(dataframe=tig_df, cond_ind_test=cit, verbosity=verbosity)

    groups = None
    # The user's own link_assumptions bound the search domain; knowledge is
    # translated into them below but is not part of that domain.
    search_la = link_assumptions
    if knowledge is not None:
        la, _, groups, plan = _knowledge_link_assumptions(
            knowledge,
            list(tig_df.var_names),
            tau_min,
            tau_max,
            True,
            dict(kwargs, link_assumptions=link_assumptions),
            fdr_method,
        )
        link_assumptions = la

    def _run():
        return pcmci.run_pcmciplus(
            tau_min=tau_min,
            tau_max=tau_max,
            pc_alpha=pc_alpha,
            contemp_collider_rule=contemp_collider_rule,
            conflict_resolution=conflict_resolution,
            fdr_method=fdr_method,
            link_assumptions=link_assumptions,
            **kwargs,
        )

    result = _run()
    G_hat = _tigramite_graph_to_binary(result["graph"])

    violations = []
    if groups:
        # "require any" rescue: fix the smallest-p lag of each missed group
        # as '-->' and re-run, until every group is found.
        rescued, first_p = {}, {}
        while True:
            new = _pick_rescues(
                groups, rescued, result["graph"], G_hat, result["p_matrix"]
            )
            if not new:
                break
            for (i, j), lag in list(new.items()):
                if lag == 0 and _lag0_fixed_path(la, j, i):
                    # fixing i -> j at lag 0 would close a lag-0 cycle
                    rest = [lg for lg in groups[(i, j)] if lg > 0]
                    if not rest:
                        raise ValueError(
                            f"require_edge({tig_df.var_names[i]!r}, "
                            f"{tig_df.var_names[j]!r}, quantifier='any'): its only "
                            "lag, 0, would close a cycle of lag-0 links"
                        )
                    lag = min(
                        rest, key=lambda lg: _p_rank(result["p_matrix"][i, j, lg], lg)
                    )
                    new[(i, j)] = lag
                p = result["p_matrix"][i, j, lag]
                first_p[(i, j, lag)] = p
                if lag == 0 and str(result["graph"][i, j, 0]) in ("o-o", "x-x"):
                    pass  # found but unoriented: the prior only orients it
                else:
                    violations.append(
                        _rescue_record(tig_df.var_names, i, j, groups[(i, j)], lag, p)
                    )
                if lag > 0:
                    la[j][(i, -lag)] = "-->"
                else:
                    la[j][(i, 0)] = "-->"
                    la[i][(j, 0)] = "<--"
            rescued.update(new)
            result = _run()
            G_hat = _tigramite_graph_to_binary(result["graph"])
        # A fixed link reports p = 0; show the evidence it had instead.
        for (i, j, lag), p in first_p.items():
            result["p_matrix"][i, j, lag] = p
            if lag == 0:
                result["p_matrix"][j, i, 0] = p

    info = {
        "method": "pcmciplus",
        # The run's level (result.report reads it): with pc_alpha=None or a
        # list, tigramite picks one and returns it as optimal_alpha.
        "pc_alpha": result.get("optimal_alpha", pc_alpha),
        "ci_test": _ci_provenance(pcmci.cond_ind_test),
        "tau_min": tau_min,
        "search_link_assumptions": search_la,
        "p_matrix": result["p_matrix"],
        "val_matrix": result["val_matrix"],
        "graph_raw": result["graph"],
        "conf_matrix": result.get("conf_matrix"),
        "ambiguous_triples": result.get("ambiguous_triples", []),
    }
    if "optimal_alpha" in result:
        info["pc_alpha_candidates"] = pc_alpha
    if knowledge is not None:
        _check_fixed_lag0_acyclic(la, list(tig_df.var_names), info["method"])
        _check_pcmci_output(G_hat, plan, info["method"])
        info["link_assumptions"] = la
        info["knowledge_unsupported"] = violations
        info["knowledge_plan"] = plan
    info["impute_info"], info["untested_queries"] = _tig_impute_info(
        pcmci.cond_ind_test, impute
    )
    info["untested_links"] = _mask_untested_links(
        result, pcmci.cond_ind_test, info["method"]
    )

    if return_result:
        from .tigramite_result import TigramiteResult, _result_data

        data = _result_data(df, impute, impute_kwargs, tig_df)
        return TigramiteResult(G_hat, data, info)
    return G_hat, info


def run_pcmci(
    df: pd.DataFrame,
    tau_max: int,
    ci_test: str | object = "parcorr",
    pc_alpha: float = 0.2,
    alpha_level: float = 0.05,
    tau_min: int = 0,
    fdr_method: str = "none",
    selected_links: dict | None = None,
    link_assumptions: dict | None = None,
    verbosity: int = 0,
    ci_kwargs: dict | None = None,
    return_result: bool = False,
    impute: str | None = None,
    impute_kwargs: dict | None = None,
    knowledge=None,
    **kwargs,
) -> tuple[np.ndarray, dict] | TigramiteResult:
    """Run PCMCI and return a binary causal graph.

    PCMCI (Runge et al. 2019) discovers lagged causal links via
    PC-stable skeleton + MCI edge pruning. With ``tau_min=0`` lag-0 links are
    tested but not oriented (they come back as ``o-o``); use run_pcmciplus to
    orient contemporaneous links.

    Parameters
    ----------
    df : pandas.DataFrame
        Time series DataFrame (T, d).
    tau_max : int
        Maximum time lag to test.
    ci_test : str or object
        A causal-ts registry name (``"parcorr"``, the default and ``None``:
        :class:`~causalts.ci_tests.ParCorr`; ``"cmiknn"``, ``"kci"``,
        ...) runs the causal-ts test through :class:`CITestAdapter`; ``"tigramite:<name>"``,
        or a name only tigramite has (``"gpdc"``, ``"robust_parcorr"``, ...),
        runs tigramite's test (see
        :func:`~causalts.tigramite_result.resolve_pcmci_ci_test`). Objects:
        a tigramite test, or a causal-ts test instance (wrapped).
    pc_alpha : float
        Significance level for PC skeleton phase.
    alpha_level : float
        Significance level for MCI thresholding.
    tau_min : int
        Minimum lag (default 0, but PCMCI treats lag 0 differently
        from PCMCI+).
    fdr_method : str
        FDR correction ("none", "fdr_bh", "fdr_by").
    selected_links : dict or None
        Removed: tigramite 5.2 dropped this argument, and any non-None
        value raises ``ValueError``. Use ``link_assumptions`` instead.
    link_assumptions : dict or None
        Dict restricting which links to test, in tigramite format
        ``{j: {(i, -tau): link_type}}`` where ``link_type`` is
        ``"-?>"`` for lagged links and ``"o?o"`` for lag-0 links.
        A link missing from the dict is assumed absent. See the
        tigramite documentation (https://jakobrunge.github.io/tigramite/)
        for the full format.
    verbosity : int
        0=silent, 1=summary, 2=detailed.
    ci_kwargs : dict or None
        Extra kwargs for CI test constructor.
    impute : {None, "pairwise_complete", "mi", "var_em"}
        How NaN in ``df`` is handled. ``None`` (default): NaN raises
        ``ValueError`` (complete data is passed through unchanged).
        ``"pairwise_complete"``: NaN goes through tigramite's ``missing_flag``
        and each CI test drops the samples in which a tested variable, at its
        lag, is missing (complete case per test); works with every CI test.
        ``"mi"``: multiple imputation with pooled CI tests; ``m`` stochastic
        completions of ``df`` are drawn (:func:`causalts.imputation.mi_impute`)
        and every CI test is run on each and pooled
        (:class:`causalts.ci_tests.mi_pooled.MIPooledCIT`). Supports
        ``ci_test="parcorr"`` (the default) and ``"tigramite:parcorr"`` (both run as
        ``ParCorr``) and
        causal-ts test
        instances (Rubin's rules for ``ParCorr``, ``GCM`` / ``PCM``
        experimental; experimental pooled p-values for the nonlinear tests,
        ``impute_kwargs["pooling"]``; the imputer stays linear-Gaussian, so
        nonlinear value-dependent gaps can over-reject); assumes the gaps are
        missing at random; measured cost at ``m=10`` about 14 times complete
        case with ``ParCorr``, 3-26 times with RaFT and 12-65 with RCoT.
        With gaps (``"pairwise_complete"``, ``"mi"``, causal-ts CI tests) a
        query that fails the shared sample-adequacy rule or hits a numerical
        failure is untestable: the link is kept (no separating set), its
        ``p_matrix`` / ``val_matrix`` entry is NaN when it was the final
        query, and the queries / links are listed in
        ``info["untested_queries"]`` / ``info["untested_links"]``, counted in
        ``info["impute_info"]``. ``"var_em"``: a single
        VAR-EM fill (:func:`causalts.imputation.var_em_impute`) before
        discovery; it treats imputed values as observed and can inflate false
        positives, so prefer ``"pairwise_complete"`` or ``"mi"``. ``"mi"`` and
        ``"var_em"`` are skipped with a warning when ``df`` has no NaN.
    impute_kwargs : dict or None
        For ``impute="mi"``: ``m`` (10), ``seed`` (0), ``n_lags`` (``tau_max``;
        lower raises unless ``allow_short_imputation_lag=True``), ``n_sweeps``
        (50), ``ridge`` (1.0) and ``pooling`` (``"auto"``); the resolved
        values are in
        ``info["impute_info"]["mi"]``. For ``impute="var_em"``: ``p``,
        ``max_iter``, ``tol``, ``verbose``. Unknown keys raise ``ValueError``.
    knowledge : CausalKnowledge or None
        Edge constraints, translated into tigramite ``link_assumptions``
        (so they cannot be combined with ``link_assumptions``). Forbidden lags are not tested; required lags
        are kept without a test. Under ``require_edge(..., quantifier="any")``, if no
        lag in the range is found, the lag with the smallest p-value is
        kept: it joins the target's parents and the
        MCI tests of that target's lagged links are re-run (other targets are
        unchanged), so those tests now condition on it; a wrong prior adds a
        noise regressor to them. Such groups are listed in
        ``info["knowledge_unsupported"]`` (and warned); the compiled
        constraints are ``info["knowledge_plan"]``. ``quantifier="any"`` needs ``fdr_method="none"``. Lag-0
        links are unoriented in PCMCI: a lag-0 link can only be forbidden in
        both directions (a one-direction lag-0 forbid raises, including the
        lag 0 of ``forbid_edge(..., lags=None)``: pass
        ``lags=range(1, tau_max + 1)`` or use :func:`run_pcmciplus`), cannot be
        required, and is left out of ``"any"`` ranges with ``lags=None`` (an
        explicit lag 0 in a range raises). Ancestor constraints raise.
    return_result : bool
        Return a :class:`~causalts.tigramite_result.TigramiteResult` instead
        of the ``(G_hat, info)`` tuple (default False).
    **kwargs : dict
        Extra kwargs passed to pcmci.run_pcmci().

    Returns
    -------
    tuple
        Tuple (G_hat, info), as for run_pcmciplus, except that ``info`` has
        ``alpha_level`` (the MCI threshold the links were selected at) and no
        ``ambiguous_triples``. Its keys: method, ci_test (provider and name of
        the test run), tau_min, search_link_assumptions (the search domain
        before knowledge), p_matrix, val_matrix, graph_raw (tigramite's string
        graph), conf_matrix, alpha_level, impute_info, untested_queries and
        untested_links; with ``knowledge``, also link_assumptions,
        knowledge_unsupported and knowledge_plan.

        With ``return_result=True``, a
        :class:`~causalts.tigramite_result.TigramiteResult` instead.
    """
    _require_tigramite("PCMCI")
    _check_wrapper_input(df, tau_max, "PCMCI")
    from tigramite.pcmci import PCMCI

    if selected_links is not None:
        raise ValueError(
            "selected_links is deprecated and removed in tigramite 5.2; "
            "use link_assumptions instead."
        )

    if impute == "mi" and pc_alpha is not None and np.size(pc_alpha) == 1:
        # one candidate is a fixed alpha: pass it as a float so the MI
        # adapter is never asked for a model-selection score
        pc_alpha = float(np.ravel(pc_alpha)[0])
    tig_df, cit = _impute_setup(
        df,
        ci_test,
        ci_kwargs,
        impute,
        impute_kwargs,
        tau_max,
        "run_pcmci",
        pc_alpha=pc_alpha,
        level=smallest_level(
            [("pc_alpha", pc_alpha), ("alpha_level", alpha_level)], "pcmci"
        ),
    )
    _check_fdr_with_abstention(tig_df, cit, fdr_method, "run_pcmci")

    pcmci = PCMCI(dataframe=tig_df, cond_ind_test=cit, verbosity=verbosity)

    groups = None
    # The user's own link_assumptions bound the search domain; knowledge is
    # translated into them below but is not part of that domain.
    search_la = link_assumptions
    if knowledge is not None:
        la, _, groups, plan = _knowledge_link_assumptions(
            knowledge,
            list(tig_df.var_names),
            tau_min,
            tau_max,
            False,
            dict(kwargs, link_assumptions=link_assumptions),
            fdr_method,
        )
        link_assumptions = la

    result = pcmci.run_pcmci(
        tau_min=tau_min,
        tau_max=tau_max,
        pc_alpha=pc_alpha,
        alpha_level=alpha_level,
        fdr_method=fdr_method,
        link_assumptions=link_assumptions,
        **kwargs,
    )

    G_hat = _tigramite_graph_to_binary(
        result["graph"], p_matrix=result["p_matrix"], alpha_level=alpha_level
    )

    violations = []
    if groups:
        # "require any" rescue: the smallest-p lag of a missed group joins the
        # target's parents, and the MCI tests of that target's lagged links
        # are re-run; other targets keep their results.
        rescued = {}
        parents = {k: list(v) for k, v in pcmci.all_parents.items()}
        graph = result["graph"]
        while True:
            new = _pick_rescues(groups, rescued, graph, G_hat, result["p_matrix"])
            if not new:
                break
            targets = set()
            for (i, j), lag in new.items():
                p = result["p_matrix"][i, j, lag]
                violations.append(
                    _rescue_record(tig_df.var_names, i, j, groups[(i, j)], lag, p)
                )
                # first, so a max_conds_py cap never cuts it from the
                # conditioning sets of the target's other tests
                if (i, -lag) in parents[j]:
                    parents[j].remove((i, -lag))
                parents[j].insert(0, (i, -lag))
                targets.add(j)
            rescued.update(new)
            la_t = {
                k: (
                    {lk: t for lk, t in la[k].items() if lk[1] != 0}
                    if k in targets
                    else {}
                )
                for k in la
            }
            rerun = pcmci.run_mci(
                link_assumptions=la_t,
                tau_min=max(tau_min, 1),
                tau_max=tau_max,
                parents=parents,
                max_conds_py=kwargs.get("max_conds_py"),
                max_conds_px=kwargs.get("max_conds_px"),
                alpha_level=alpha_level,
                fdr_method="none",
            )
            for j in targets:
                for key in ("p_matrix", "val_matrix", "conf_matrix"):
                    if result.get(key) is not None and rerun.get(key) is not None:
                        result[key][:, j, 1:] = rerun[key][:, j, 1:]
                for i in range(len(la)):
                    for tau in range(max(tau_min, 1), tau_max + 1):
                        hit = (i, -tau) in la[j] and (
                            result["p_matrix"][i, j, tau] <= alpha_level
                        )
                        graph[i, j, tau] = "-->" if hit else ""
            G_hat = _tigramite_graph_to_binary(
                graph, p_matrix=result["p_matrix"], alpha_level=alpha_level
            )
        for (i, j), lag in rescued.items():
            graph[i, j, lag] = "-->"
            G_hat[i, j, lag] = 1
            la[j][(i, -lag)] = "-->"  # info["link_assumptions"] shows it, as PCMCI+

    info = {
        "method": "pcmci",
        "ci_test": _ci_provenance(pcmci.cond_ind_test),
        "tau_min": tau_min,
        "search_link_assumptions": search_la,
        "p_matrix": result["p_matrix"],
        "val_matrix": result["val_matrix"],
        "graph_raw": result["graph"],
        "conf_matrix": result.get("conf_matrix"),
        "alpha_level": alpha_level,
    }
    if knowledge is not None:
        _check_fixed_lag0_acyclic(la, list(tig_df.var_names), info["method"])
        _check_pcmci_output(G_hat, plan, info["method"])
        info["link_assumptions"] = la
        info["knowledge_unsupported"] = violations
        info["knowledge_plan"] = plan
    info["impute_info"], info["untested_queries"] = _tig_impute_info(
        pcmci.cond_ind_test, impute
    )
    info["untested_links"] = _mask_untested_links(
        result, pcmci.cond_ind_test, info["method"]
    )

    if return_result:
        from .tigramite_result import TigramiteResult, _result_data

        data = _result_data(df, impute, impute_kwargs, tig_df)
        return TigramiteResult(G_hat, data, info)
    return G_hat, info


class _CountingCap(int):
    """An ``int`` that records how often it was exceeded.

    ``max_pds_set`` is consulted exactly once in LPCMCI, at

    .. code-block:: python

        if len(S_search_YX) > self.max_pds_set or (...):
            continue        # <- the link is NOT TESTED

    so the cap does not shrink a conditioning set, it **skips the link
    entirely** -- and a link that is never tested is never removed. Capping
    therefore risks *retaining* false edges, concentrated on exactly the links
    with the largest possible-D-SEP sets (the most confounded ones).

    That is worth knowing per run rather than accepting as a blanket caveat.
    Python gives a subclass the reflected comparison first, so ``len(S) > cap``
    dispatches to :meth:`__lt__` here and every skip decision is counted --
    without patching or vendoring any upstream code.

    A count of **0 means the cap never bound**, so the result is identical to
    the same run without ``max_pds_set`` (other caps, such as
    ``max_p_global``, still apply). Not "probably": the only branch the
    parameter controls was never taken.
    """

    def __new__(cls, value):
        obj = super().__new__(cls, value)
        obj.n_binding = 0
        return obj

    def __lt__(self, other):
        exceeded = int.__lt__(self, other)
        if exceeded:
            object.__setattr__(self, "n_binding", self.n_binding + 1)
        return exceeded


def _check_lpcmci_cap(name, value):
    """Validate one LPCMCI cost cap: None, a non-negative integer or ``inf``.

    Integral floats and NumPy integers are returned as a Python ``int``.
    """
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a non-negative integer, got a bool")
    if isinstance(value, (int, np.integer)):
        value = int(value)
        if value < 0:
            raise ValueError(f"{name} must be a non-negative integer, got {value}")
        return value
    if isinstance(value, (float, np.floating)):
        value = float(value)
        if value == float("inf"):
            return value
        if not np.isfinite(value) or value < 0 or not value.is_integer():
            raise ValueError(
                f"{name} must be a non-negative integer or inf, got {value}"
            )
        return int(value)
    raise ValueError(
        f"{name} must be a non-negative integer or inf, got " f"{type(value).__name__}"
    )


def run_lpcmci(
    df: pd.DataFrame,
    tau_max: int,
    ci_test: str | object = "parcorr",
    pc_alpha: float = 0.05,
    tau_min: int = 0,
    n_preliminary_iterations: int = 1,
    verbosity: int = 0,
    ci_kwargs: dict | None = None,
    return_result: bool = False,
    max_pds_set: int | float | None = None,
    max_p_non_ancestral: int | float | None = None,
    max_p_global: int | float | None = None,
    max_q_global: int | float | None = None,
    no_non_ancestral_phase: bool | None = None,
    **kwargs,
) -> tuple[np.ndarray, dict] | TigramiteResult:
    """Run LPCMCI and return a binary causal graph.

    LPCMCI (Gerhardus & Runge 2020) extends PCMCI+ to handle latent
    confounders. Outputs a Partial Ancestral Graph (PAG) with edge types
    like ``"o->"`` (possible cause) and ``"<->"`` (latent confounder).

    The binary output includes ``"o->"`` edges as directed (conservative
    estimate of possible causes). The raw PAG is preserved in
    ``info["graph_raw"]`` for inspecting edge types.

    .. warning::

       **Runtime is a cliff in** ``tau_max``, not a slope, and not in ``T``.
       Measured on d=12, T=600 with ``parcorr``::

           tau_max = 4     0.80 s
           tau_max = 5     1.08 s
           tau_max = 6     2.09 s
           tau_max = 7   114.68 s      <- 55x for one extra lag
           tau_max = 8   462.98 s

       Profiling the ``tau_max=7`` run: 285,128 CI tests, 152 of 154 s spent
       inside them, essentially all in the non-ancestral (possible-D-SEP)
       removal phase, whose conditioning sets grow combinatorially with the
       lag window. The per-test cost is already small (~0.5 ms); it is the
       *number* of tests that explodes, so a faster CI test does not help
       here -- ``max_pds_set`` does. See its entry below.

    Parameters
    ----------
    df : pandas.DataFrame
        Time series DataFrame (T, d).
    tau_max : int
        Maximum time lag to test.
    ci_test : str or object
        A causal-ts registry name (``"parcorr"``, the default and ``None``:
        :class:`~causalts.ci_tests.ParCorr`; ``"cmiknn"``, ``"kci"``,
        ...) runs the causal-ts test through :class:`CITestAdapter`; ``"tigramite:<name>"``,
        or a name only tigramite has (``"gpdc"``, ``"robust_parcorr"``, ...),
        runs tigramite's test (see
        :func:`~causalts.tigramite_result.resolve_pcmci_ci_test`). Objects:
        a tigramite test, or a causal-ts test instance (wrapped).
    pc_alpha : float
        Significance level for skeleton phase.
    tau_min : int
        Minimum lag (0 includes contemporaneous).
    n_preliminary_iterations : int
        Number of preliminary rule iterations before the final
        orientation (default 1).
    verbosity : int
        0=silent, 1=summary, 2=detailed.
    ci_kwargs : dict or None
        Extra kwargs for CI test constructor.
    max_pds_set : int or None
        Cap on the size of the possible-D-SEP set considered in the
        non-ancestral removal phase. ``None`` (default) leaves tigramite's
        own default of ``np.inf`` -- uncapped, and the direct cause of the
        cliff above.

        **This is the knob to reach for first.** On the d=12, ``tau_max=7``
        run above, ``max_pds_set=10`` took **114.68 s to 1.75 s (65.6x)
        with a bit-identical PAG** -- every edge mark the same, identical
        edge-type counts.

        **What the cap actually does, and why it can hurt.** It does not
        shrink a conditioning set. LPCMCI consults it once::

            if len(S_search_YX) > self.max_pds_set or (...):
                continue        # the link is NOT TESTED

        A link that is never tested is never removed, so the cost of capping
        is *retained* edges — concentrated on exactly the links with the
        largest possible-D-SEP sets, i.e. the most confounded ones. That is
        the opposite of a graceful approximation, and it is why this is not
        the default.

        **You do not have to guess whether it bit.** ``info['pds_cap_binding']``
        counts the times the cap caused a link test to be skipped -- an upper
        bound on the links left untested, since LPCMCI can reach the same link
        in several iterations and orderings. **Zero means the cap never
        bound**, so the run is identical to the same run without
        ``max_pds_set`` — not "probably identical": the only branch the
        parameter controls was never taken. It certifies nothing about other
        caps: with ``max_p_global`` or ``max_q_global`` also set, the PAG can
        still differ from a fully uncapped run. A non-zero count warns, and names the number. Raise the
        cap until it reads 0, or accept a bounded, *known* number of untested
        links rather than an unbounded runtime.

        This matters because the uncapped comparison is not always available:
        on a dense, latent-heavy system, uncapped LPCMCI at d=10, tau_max=5
        did not finish in 50 minutes.
    max_p_non_ancestral : int or None
        Cap on conditioning-set cardinality in the non-ancestral phase
        specifically. Another route to the same saving (2.19 s on the run
        above, also unchanged); prefer ``max_pds_set``.
    max_p_global, max_q_global : int or None
        Global caps on conditioning-set cardinality and on the number of
        conditioning sets tried per link. Left at tigramite's ``np.inf``
        when ``None``.

        Each of the four caps is ``None``, a non-negative integer (NumPy
        integers and integral floats are accepted) or ``float("inf")``;
        anything else raises ``ValueError``.
    no_non_ancestral_phase : bool or None
        Skip the non-ancestral removal phase entirely. Fastest (1.64 s
        above) but this is *skipping an algorithm phase*, not tuning it --
        it forfeits LPCMCI's guarantees rather than approximating them.
        Prefer ``max_pds_set`` unless you know why you want this.
    return_result : bool
        Return a :class:`~causalts.tigramite_result.TigramiteResult` instead
        of the ``(G_hat, info)`` tuple (default False).
    **kwargs : dict
        Extra kwargs passed to lpcmci.run_lpcmci().

    Returns
    -------
    tuple
        Tuple (G_hat, info):

        - G_hat: Binary graph (d, d, tau_max+1). Includes both
          ``"-->"`` and ``"o->"`` edges from the PAG.
        - info: Dict with keys: method, ci_test, tau_min,
          search_link_assumptions, p_matrix, val_matrix, graph_raw,
          edge_types (count of each edge mark in graph_raw) and
          pds_cap_binding (``None`` unless ``max_pds_set`` caps the search).

        With ``return_result=True``, a
        :class:`~causalts.tigramite_result.TigramiteResult` instead.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> x = rng.standard_normal((300, 3))
    >>> x[1:, 1] += 0.6 * x[:-1, 0]
    >>> df = pd.DataFrame(x, columns=["X0", "X1", "X2"])
    >>> G, info = run_lpcmci(df, tau_max=2, max_pds_set=10)
    >>> G.shape, info["method"]
    ((3, 3, 3), 'lpcmci')
    """
    _require_tigramite("LPCMCI")
    _check_wrapper_input(df, tau_max, "LPCMCI")
    _reject_knowledge(kwargs, "LPCMCI")
    from tigramite.lpcmci import LPCMCI

    max_pds_set = _check_lpcmci_cap("max_pds_set", max_pds_set)
    max_p_non_ancestral = _check_lpcmci_cap("max_p_non_ancestral", max_p_non_ancestral)
    max_p_global = _check_lpcmci_cap("max_p_global", max_p_global)
    max_q_global = _check_lpcmci_cap("max_q_global", max_q_global)
    if no_non_ancestral_phase is not None:
        if not isinstance(no_non_ancestral_phase, (bool, np.bool_)):
            raise ValueError(
                "no_non_ancestral_phase must be None or a bool, got "
                f"{type(no_non_ancestral_phase).__name__}"
            )
        no_non_ancestral_phase = bool(no_non_ancestral_phase)

    ci_kwargs = ci_kwargs or {}
    cit = _make_tigramite_ci_test(
        ci_test, df, smallest_level([("pc_alpha", pc_alpha)], "lpcmci"), **ci_kwargs
    )
    tig_df = _to_tigramite_df(df)

    lpcmci = LPCMCI(dataframe=tig_df, cond_ind_test=cit, verbosity=verbosity)

    # Only forward what the caller actually set: tigramite's own defaults are
    # np.inf / False, and passing those explicitly would be equivalent but makes
    # the call harder to read against upstream.
    caps = {
        "max_pds_set": max_pds_set,
        "max_p_non_ancestral": max_p_non_ancestral,
        "max_p_global": max_p_global,
        "max_q_global": max_q_global,
        "no_non_ancestral_phase": no_non_ancestral_phase,
    }
    caps = {k: v for k, v in caps.items() if v is not None}

    # Instrument the cap so the run can certify whether it changed anything.
    cap_probe = None
    if isinstance(max_pds_set, int):  # every finite cap (validated above)
        cap_probe = _CountingCap(max_pds_set)
        caps["max_pds_set"] = cap_probe

    # Warn on whether the possible-D-SEP phase is actually limited, not on
    # whether any option was passed (an explicit inf limits nothing).
    # The global caps bound every phase, the non-ancestral one included.
    pds_limited = no_non_ancestral_phase is True or any(
        isinstance(v, int)
        for v in (max_pds_set, max_p_non_ancestral, max_p_global, max_q_global)
    )
    if tau_max >= 7 and not pds_limited:
        # Silence here costs minutes: the same run at tau_max=7 was measured at
        # 114.68 s uncapped and 1.75 s with max_pds_set=10, PAG unchanged. A
        # caller who has not heard of the parameter should not discover the
        # cliff by waiting through it.
        warnings.warn(
            f"LPCMCI with tau_max={tau_max} and no cap on the possible-D-SEP "
            f"set can take minutes to hours: the non-ancestral phase grows "
            f"combinatorially with the lag window (measured 2.1 s at tau_max=6 "
            f"vs 114.7 s at tau_max=7, d=12). Pass max_pds_set=10 for a large "
            f"speedup -- on that run 65x, with an identical PAG -- and compare "
            f"against an uncapped run once if the answer matters.",
            UserWarning,
            stacklevel=2,
        )

    result = lpcmci.run_lpcmci(
        tau_min=tau_min,
        tau_max=tau_max,
        pc_alpha=pc_alpha,
        n_preliminary_iterations=n_preliminary_iterations,
        **caps,
        **kwargs,
    )

    G_hat = _tigramite_graph_to_binary(result["graph"])

    # Count edge types for diagnostics
    raw = result["graph"]
    unique, counts = np.unique(raw[raw != ""], return_counts=True)
    edge_types = dict(zip(unique.tolist(), counts.tolist()))

    info = {
        "method": "lpcmci",
        "pc_alpha": pc_alpha,  # the run's level (result.report reads it)
        "ci_test": _ci_provenance(lpcmci.cond_ind_test),
        "tau_min": tau_min,
        "search_link_assumptions": kwargs.get("link_assumptions"),
        "p_matrix": result["p_matrix"],
        "val_matrix": result["val_matrix"],
        "graph_raw": result["graph"],
        "edge_types": edge_types,
        # None when uncapped; otherwise how often the cap skipped a link test
        # (an upper bound on links left untested: one link can be reached
        # several times). 0 certifies the run equals the same run without
        # max_pds_set; other caps are not covered.
        "pds_cap_binding": None if cap_probe is None else cap_probe.n_binding,
    }
    if cap_probe is not None and cap_probe.n_binding:
        warnings.warn(
            f"max_pds_set={int(cap_probe)} skipped a link test "
            f"{cap_probe.n_binding} time(s) (at most that many links): those "
            f"links were NOT TESTED there and so were kept, whichever "
            f"way the data would have decided them. Expect retained false "
            f"edges among the most confounded pairs. Raise max_pds_set until "
            f"info['pds_cap_binding'] is 0 to get the answer without it.",
            UserWarning,
            stacklevel=2,
        )

    if return_result:
        from .tigramite_result import TigramiteResult

        return TigramiteResult(G_hat, df, info)
    return G_hat, info


_METHOD_MAP = {
    "pcmciplus": "run_pcmciplus",
    "pcmci": "run_pcmci",
    "lpcmci": "run_lpcmci",
    "pcalg": "run_pcalg",
    "pc_stable": "run_pc_stable",
    "fullci": "run_fullci",
    "bivci": "run_bivci",
}


def run_rpcmci(
    df: pd.DataFrame,
    tau_max: int,
    num_regimes: int = 2,
    max_transitions: int | None = None,
    ci_test: str | object = "tigramite:parcorr",
    pc_alpha: float = 0.2,
    alpha_level: float = 0.01,
    tau_min: int = 1,
    switch_thres: float = 0.05,
    num_iterations: int = 20,
    max_anneal: int = 10,
    n_jobs: int = -1,
    prediction_model=None,
    seed: int | None = None,
    verbosity: int = 0,
    ci_kwargs: dict | None = None,
) -> tuple[np.ndarray, dict]:
    """Run RPCMCI (Regime-PCMCI) and return regime-conditional causal graphs.

    RPCMCI (Saggioro et al., Chaos 2020) iterates between regime
    assignment via constrained optimization and PCMCI causal discovery
    to find regime-dependent causal relationships.

    Requires: ``pip install tigramite ortools``

    Parameters
    ----------
    df : pandas.DataFrame
        Time series DataFrame (T, d).
    tau_max : int
        Maximum time lag to test.
    num_regimes : int
        Number of assumed regimes.
    max_transitions : int or None
        Maximum transitions per regime (persistency). If None,
        defaults to T // (4 * num_regimes).
    ci_test : str or object
        A tigramite test: ``"tigramite:parcorr"`` (default),
        ``"tigramite:<name>"``, a name only tigramite has (``"gpdc"``, ...),
        or a tigramite test object. Causal-ts tests (registry names such as
        ``"parcorr"``, or instances) raise ``ValueError``: they do not apply
        RPCMCI's per-regime sample masks.
    pc_alpha : float
        Significance level for PCMCI skeleton phase.
    alpha_level : float
        Significance level for final graph thresholding.
    tau_min : int
        Minimum lag (default 1 = no contemporaneous).
    switch_thres : float
        Switch threshold for regime assignment.
    num_iterations : int
        Optimization iterations per annealing.
    max_anneal : int
        Number of annealing restarts.
    n_jobs : int
        CPUs for parallelization (-1 = all).
    prediction_model : object or None
        Sklearn-compatible model for regime prediction residuals.
        Default: LinearRegression.
    seed : int or None
        Random seed.
    verbosity : int
        0=silent, 1=summary, 2=detailed.
    ci_kwargs : dict or None
        Extra kwargs for CI test constructor.

    Returns
    -------
    tuple
        (G_hat, info):

        - G_hat: Binary union graph (d, d, tau_max+1) — edge present
          if found in ANY regime.
        - info: Dict with keys: method, regime_labels (T,),
          regime_graphs (dict regime_id -> binary graph),
          causal_results (raw PCMCI results per regime),
          num_regimes, error_free_annealings.
    """
    _require_tigramite("RPCMCI")
    try:
        from tigramite.rpcmci import RPCMCI
    except ImportError:
        raise ImportError(
            "RPCMCI requires 'ortools' in addition to tigramite. "
            "Install with: pip install tigramite ortools"
        )

    ci_kwargs = ci_kwargs or {}
    if ci_test is None:  # causal-ts tests take no regime masks
        ci_test = "tigramite:parcorr"
    if isinstance(ci_test, str):
        from .tigramite_result import resolve_pcmci_ci_test, tigramite_alternative

        provider, name = resolve_pcmci_ci_test(ci_test)
        if provider == "causal-ts":
            alt = tigramite_alternative(name)
            hint = (
                f"ci_test={alt!r}"
                if alt
                else "a tigramite test, e.g. ci_test='tigramite:parcorr'"
            )
            raise ValueError(
                f"run_rpcmci: {ci_test!r} is a causal-ts CI test, which does "
                "not apply RPCMCI's per-regime sample masks; use " + hint
            )
    cit = _make_tigramite_ci_test(ci_test, df, **ci_kwargs)
    if isinstance(cit, CITestAdapter) or not hasattr(cit, "set_mask_type"):
        raise ValueError(
            f"run_rpcmci: {type(getattr(cit, '_gpu_test', cit)).__name__} does "
            "not apply RPCMCI's per-regime sample masks; use a tigramite test, "
            "e.g. ci_test='tigramite:parcorr'"
        )
    tig_df = _to_tigramite_df(df)

    T = len(df)
    if max_transitions is None:
        max_transitions = T // (4 * num_regimes)

    rpcmci = RPCMCI(
        dataframe=tig_df,
        cond_ind_test=cit,
        prediction_model=prediction_model,
        seed=seed,
        verbosity=verbosity,
    )

    output = rpcmci.run_rpcmci(
        num_regimes=num_regimes,
        max_transitions=max_transitions,
        switch_thres=switch_thres,
        num_iterations=num_iterations,
        max_anneal=max_anneal,
        tau_min=tau_min,
        tau_max=tau_max,
        pc_alpha=pc_alpha,
        alpha_level=alpha_level,
        n_jobs=n_jobs,
    )

    if output is None:
        raise RuntimeError(
            "RPCMCI failed: no annealings converged. "
            "Try increasing max_anneal or adjusting max_transitions."
        )

    regimes = output["regimes"]  # (num_regimes, T) one-hot
    causal_results = output["causal_results"]  # dict: regime_id -> PCMCI result
    diff_g_f = output["diff_g_f"]
    error_free = output["error_free_annealings"]

    # regimes is (num_regimes, T) — convert to label array
    regime_labels = np.argmax(regimes, axis=0)

    # Extract per-regime graphs
    d = df.shape[1]
    regime_graphs = {}
    for r in range(num_regimes):
        if r in causal_results and "graph" in causal_results[r]:
            regime_graphs[r] = _tigramite_graph_to_binary(causal_results[r]["graph"])
        else:
            regime_graphs[r] = np.zeros((d, d, tau_max + 1), dtype=np.int8)

    # Union graph: edge present if found in any regime
    G_hat = np.zeros((d, d, tau_max + 1), dtype=np.int8)
    for g in regime_graphs.values():
        G_hat = np.maximum(G_hat, g)

    info = {
        "method": "rpcmci",
        "ci_test": _ci_provenance(rpcmci.cond_ind_test),
        "regime_labels": regime_labels,
        "regime_graphs": regime_graphs,
        "regimes_onehot": regimes,
        "causal_results": causal_results,
        "num_regimes": num_regimes,
        "max_transitions": max_transitions,
        "error_free_annealings": error_free,
        "diff_g_f": diff_g_f,
    }

    return G_hat, info


#: run_tigramite methods whose edges come from pc_alpha, not alpha_level.
_IGNORES_ALPHA_LEVEL = frozenset({"pcmciplus", "lpcmci", "pc_stable"})


def run_tigramite(
    df: pd.DataFrame,
    method: str = "pcmciplus",
    tau_max: int = 1,
    ci_test: str | object = "parcorr",
    alpha_level: float = 0.05,
    verbosity: int = 0,
    ci_kwargs: dict | None = None,
    **kwargs,
) -> tuple[np.ndarray, dict]:
    """Run any tigramite discovery method and return a binary causal graph.

    Generic dispatcher that covers the tigramite PCMCI-family methods below.
    ``"pcmciplus"``, ``"pcmci"`` and ``"lpcmci"`` delegate to
    :func:`run_pcmciplus`, :func:`run_pcmci` and :func:`run_lpcmci`; call
    those directly for their full set of options and their result objects.

    Parameters
    ----------
    df : pandas.DataFrame
        Time series DataFrame (T, d).
    method : str
        Discovery method name. One of:

        - ``"pcmciplus"`` -- PCMCI+ (lagged and contemporaneous links; lag-0
          links it cannot orient stay unoriented, see :func:`run_pcmciplus`)
        - ``"pcmci"`` -- PCMCI (lagged links with MCI pruning)
        - ``"lpcmci"`` -- LPCMCI (allows latent confounders; returns a PAG,
          see :func:`run_lpcmci`)
        - ``"pcalg"`` -- PC algorithm adapted for time series
        - ``"pc_stable"`` -- PC-stable lagged parent sets (no contemporaneous
          links, no MCI step); edges are the parents selected at ``pc_alpha``
          (default 0.2), not at ``alpha_level``
        - ``"fullci"`` -- Full conditional independence (all pairs)
        - ``"bivci"`` -- Bivariate CI (pairwise, no conditioning)
    tau_max : int
        Maximum time lag.
    ci_test : str or object
        A causal-ts registry name (``"parcorr"``, the default and ``None``:
        :class:`~causalts.ci_tests.ParCorr`; ``"cmiknn"``, ``"kci"``,
        ...) runs the causal-ts test through :class:`CITestAdapter`; ``"tigramite:<name>"``,
        or a name only tigramite has (``"gpdc"``, ``"robust_parcorr"``, ...),
        runs tigramite's test (see
        :func:`~causalts.tigramite_result.resolve_pcmci_ci_test`). Objects:
        a tigramite test, or a causal-ts test instance (wrapped).
    alpha_level : float
        Significance threshold for edge inclusion for ``"pcmci"``,
        ``"fullci"`` and ``"bivci"``; ``"pcalg"`` builds its graph at
        ``pc_alpha`` (default 0.01), then keeps only links with
        ``p < alpha_level``. ``"pcmciplus"``, ``"lpcmci"`` and
        ``"pc_stable"`` select edges at ``pc_alpha`` (pass it in
        ``**kwargs``), not at ``alpha_level``; a value other than the
        default 0.05 then warns. ``"pcmciplus"`` and ``"lpcmci"`` ignore it
        entirely; ``"pc_stable"`` still uses it to size a test whose null
        depends on the level (``ci_test="dfcit"``), via the smaller of the
        two levels.
    verbosity : int
        0=silent, 1=summary, 2=detailed.
    ci_kwargs : dict or None
        Extra kwargs for CI test constructor.
    **kwargs : dict
        Passed to the tigramite method (e.g., pc_alpha, fdr_method,
        contemp_collider_rule). For ``"pcmciplus"`` and ``"pcmci"`` this
        includes ``impute`` / ``impute_kwargs`` (see :func:`run_pcmci`); other
        methods reject them. ``knowledge`` is supported for ``"pcmci"``
        and ``"pcmciplus"`` (see :func:`run_pcmci`) and raises for the others.

    Returns
    -------
    tuple
        Tuple (G_hat, info):

        - G_hat: Binary graph (d, d, tau_max+1).
        - info: for ``"pcmciplus"``, ``"pcmci"`` and ``"lpcmci"``, the
          wrapper's ``info`` (see :func:`run_pcmciplus`, :func:`run_pcmci`,
          :func:`run_lpcmci`; only ``"pcmci"`` has alpha_level). For the
          others: method, ci_test, p_matrix, val_matrix, graph_raw (``None``
          for ``"pc_stable"``) and alpha_level (and, for ``"pc_stable"``,
          pc_alpha: the alpha the parents were selected at, or
          ``{target: alpha}`` when tigramite chose one per target from
          ``pc_alpha=None`` or a list).
    """
    _require_tigramite(f"tigramite ({method})")
    from tigramite.pcmci import PCMCI

    method_key = method.lower().replace("-", "_")
    if method_key not in _METHOD_MAP:
        raise ValueError(
            f"Unknown method: {method!r}. Available: {list(_METHOD_MAP.keys())}"
        )

    if method_key not in ("pcmciplus", "pcmci") and (
        kwargs.get("impute") is not None or kwargs.get("impute_kwargs")
    ):
        raise ValueError(
            f"impute / impute_kwargs are supported for method='pcmciplus' and "
            f"'pcmci' only, not {method!r}"
        )
    if method_key not in ("pcmciplus", "pcmci"):
        kwargs.pop("impute", None)
        kwargs.pop("impute_kwargs", None)

    if method_key in _IGNORES_ALPHA_LEVEL and alpha_level != 0.05:
        hint = (
            "" if "pc_alpha" in kwargs else f" Pass pc_alpha={alpha_level!r} instead."
        )
        what = (
            "does not select edges at alpha_level="
            f"{alpha_level!r} (it may still size a level-dependent CI test such "
            "as dfcit)"
            if method_key == "pc_stable"
            else f"ignores alpha_level={alpha_level!r}"
        )
        warnings.warn(
            f"run_tigramite(method={method!r}) {what}: this method selects "
            f"edges at pc_alpha.{hint}",
            UserWarning,
            stacklevel=external_stacklevel(),
        )

    # For pcmciplus and pcmci, delegate to dedicated wrappers
    if method_key == "pcmciplus":
        return run_pcmciplus(
            df,
            tau_max=tau_max,
            ci_test=ci_test,
            verbosity=verbosity,
            ci_kwargs=ci_kwargs,
            **kwargs,
        )
    if method_key == "lpcmci":
        return run_lpcmci(
            df,
            tau_max=tau_max,
            ci_test=ci_test,
            verbosity=verbosity,
            ci_kwargs=ci_kwargs,
            **kwargs,
        )
    if method_key == "pcmci":
        return run_pcmci(
            df,
            tau_max=tau_max,
            ci_test=ci_test,
            alpha_level=alpha_level,
            verbosity=verbosity,
            ci_kwargs=ci_kwargs,
            **kwargs,
        )

    _check_wrapper_input(df, tau_max, f"tigramite ({method})")
    _reject_knowledge(kwargs, f"tigramite method {method!r}")
    ci_kwargs = ci_kwargs or {}
    cit = _make_tigramite_ci_test(
        ci_test,
        df,
        smallest_level(
            [
                ("alpha_level", alpha_level),
                (
                    "pc_alpha",
                    kwargs.get("pc_alpha", _PC_ALPHA_DEFAULTS.get(method_key)),
                ),
            ],
            method_key,
        ),
        **ci_kwargs,
    )
    tig_df = _to_tigramite_df(df)

    pcmci = PCMCI(dataframe=tig_df, cond_ind_test=cit, verbosity=verbosity)

    run_fn = getattr(pcmci, _METHOD_MAP[method_key])

    # Build kwargs appropriate for the method
    method_kwargs = {"tau_max": tau_max}
    if method_key in ("fullci", "bivci"):
        method_kwargs["alpha_level"] = alpha_level
    if method_key == "pcalg":
        method_kwargs["pc_alpha"] = kwargs.pop("pc_alpha", 0.01)
    if method_key == "pc_stable":
        method_kwargs["pc_alpha"] = kwargs.pop("pc_alpha", 0.2)
        if kwargs.get("tau_min", 1) == 0:
            # Zero-lag PC-stable parents are unoriented and found per target, so
            # they cannot be written as directed lag-0 edges.
            raise ValueError(
                "pc_stable does not orient zero-lag links; use tau_min >= 1, or "
                "method='pcmciplus' for contemporaneous links."
            )
    method_kwargs.update(kwargs)

    result = run_fn(**method_kwargs)

    if method_key == "pc_stable":
        # run_pc_stable returns the parents dict {j: [(i, -tau), ...]}, not a
        # results dict; its p_matrix / val_matrix are left on the PCMCI object.
        # The parents are the result (selected at pc_alpha, not alpha_level).
        d = df.shape[1]
        G_hat = np.zeros((d, d, tau_max + 1), dtype=np.int8)
        for j, parents in result.items():
            for i, neg_tau in parents:
                if neg_tau == 0:
                    # Reachable through kwargs other than tau_min (e.g.
                    # link_assumptions, depending on the tigramite version).
                    raise ValueError(
                        "pc_stable returned a zero-lag parent; it does not orient "
                        "contemporaneous links. Use method='pcmciplus'."
                    )
                G_hat[i, j, -neg_tau] = 1
        pc_alpha = method_kwargs["pc_alpha"]
        if pc_alpha is None or np.ndim(pc_alpha) > 0:
            # tigramite picked one alpha per target from the candidates.
            pc_alpha = {j: pcmci.iterations[j].get("optimal_pc_alpha") for j in result}
        result = {
            "p_matrix": pcmci.p_matrix,
            "val_matrix": pcmci.val_matrix,
            "pc_alpha": pc_alpha,
        }
        graph_raw = None
    elif "graph" in result:
        G_hat = _tigramite_graph_to_binary(
            result["graph"], p_matrix=result.get("p_matrix"), alpha_level=alpha_level
        )
        graph_raw = result["graph"]
    else:
        # Some methods return only p_matrix/val_matrix without graph
        p_matrix = result.get("p_matrix")
        val_matrix = result.get("val_matrix")  # noqa: F841
        d = df.shape[1]
        G_hat = np.zeros((d, d, tau_max + 1), dtype=np.int8)
        if p_matrix is not None:
            G_hat[p_matrix < alpha_level] = 1
            # Clear self-loops at lag 0
            np.fill_diagonal(G_hat[:, :, 0], 0)
        graph_raw = None

    info = {
        "method": method_key,
        "ci_test": _ci_provenance(pcmci.cond_ind_test),
        "p_matrix": result.get("p_matrix"),
        "val_matrix": result.get("val_matrix"),
        "graph_raw": graph_raw,
        "alpha_level": alpha_level,
    }
    if "pc_alpha" in result:
        # pc_stable selects its edges at pc_alpha, not alpha_level.
        info["pc_alpha"] = result["pc_alpha"]

    return G_hat, info


def run_jpcmciplus(
    df: pd.DataFrame,
    tau_max: int,
    node_classification: dict[int, str],
    ci_test: str | object = "tigramite:parcorr",
    pc_alpha: float = 0.01,
    tau_min: int = 0,
    verbosity: int = 0,
    ci_kwargs: dict | None = None,
    block_id=None,
    **kwargs,
) -> tuple[np.ndarray, dict]:
    """Run J-PCMCI+ and return a binary causal graph.

    J-PCMCI+ (Günther, Ninad & Runge, UAI 2023) is the JCI-family method for
    "system variables plus context variables across several datasets". It
    orders its phases so that context->system links are settled *before*
    system<->system testing, which is what stops a shared context manufacturing
    spurious system edges.

    Parameters
    ----------
    df : pandas.DataFrame
        System **and** context columns together, in one frame: system
        columns first, context columns after.
    tau_max : int
    node_classification : dict
        ``{column index: role}`` for **every** column, where role is one of
        ``'system'``, ``'time_context'``, ``'space_context'``,
        ``'time_dummy'``, ``'space_dummy'``. J-PCMCI+ requires this: it is what
        tells the algorithm which nodes are context and therefore exogenous.
        Use :func:`node_classification_from_contexts` to build it.
    ci_test, pc_alpha, tau_min, verbosity, ci_kwargs, **kwargs
        As :func:`run_pcmciplus`; extras go to ``run_jpcmciplus``.
    block_id : array-like of shape (T,), optional
        Block label per row of a pooled frame. Each contiguous run becomes
        its own dataset in
        tigramite's multiple-dataset mode, so no lag reaches across a seam --
        and ``space_dummy`` nodes mark datasets, which is what that role
        assumes. Without it ``df`` is read as **one contiguous series**: pass
        it for any pooled input.

    Returns
    -------
    tuple
        ``(G_hat, info)``. ``G_hat`` is binary ``(d, d, tau_max + 1)`` over
        **all** columns including context ones — slice to the system columns to
        compare against a system-only ground truth. ``info`` carries
        ``graph_raw``, ``p_matrix``, ``val_matrix`` and the classification used.
    """
    _require_tigramite("J-PCMCI+")
    _reject_knowledge(kwargs, "J-PCMCI+")
    from tigramite.jpcmciplus import JPCMCIplus

    valid = {
        "system",
        "time_context",
        "space_context",
        "time_dummy",
        "space_dummy",
    }
    missing = set(range(df.shape[1])) - set(node_classification)
    if missing:
        raise ValueError(
            f"node_classification must cover every column; missing "
            f"{sorted(missing)}. J-PCMCI+ cannot infer which columns are "
            f"context."
        )
    bad = {v for v in node_classification.values() if v not in valid}
    if bad:
        raise ValueError(f"unknown node roles {sorted(bad)}; expected {sorted(valid)}")

    ci_kwargs = ci_kwargs or {}
    if ci_test is None:
        ci_test = "tigramite:parcorr"
    cit = _make_tigramite_ci_test(
        ci_test, df, smallest_level([("pc_alpha", pc_alpha)], "jpcmciplus"), **ci_kwargs
    )
    if block_id is None:
        tig_df = _to_tigramite_df(df)
    elif isinstance(cit, CITestAdapter):
        label = repr(ci_test) if isinstance(ci_test, str) else type(ci_test).__name__
        raise ValueError(
            "block_id runs J-PCMCI+ on one dataset per run, which a causal-ts "
            f"CI test ({label}) cannot read; pass a tigramite test with "
            "block_id, e.g. ci_test='tigramite:parcorr' (plain names such as "
            "'parcorr' are the causal-ts tests)"
        )
    else:
        from tigramite.data_processing import DataFrame as TigramiteDF

        from .utils._embedding import block_run_ids

        if len(block_id) != len(df):
            raise ValueError(f"block_id has length {len(block_id)}, expected {len(df)}")
        runs = np.asarray(block_run_ids(block_id))
        values = df.to_numpy(dtype=float)
        tig_df = TigramiteDF(
            {int(r): values[runs == r] for r in np.unique(runs)},
            var_names=list(df.columns),
            analysis_mode="multiple",
        )

    jp = JPCMCIplus(
        node_classification=node_classification,
        dataframe=tig_df,
        cond_ind_test=cit,
        verbosity=verbosity,
    )
    result = jp.run_jpcmciplus(
        tau_min=tau_min, tau_max=tau_max, pc_alpha=pc_alpha, **kwargs
    )
    G_hat = _tigramite_graph_to_binary(result["graph"])
    return G_hat, {
        "method": "jpcmciplus",
        "p_matrix": result.get("p_matrix"),
        "val_matrix": result.get("val_matrix"),
        "graph_raw": result["graph"],
        "node_classification": dict(node_classification),
        "ci_test": _ci_provenance(jp.cond_ind_test),
    }


def node_classification_from_contexts(
    n_system: int, n_context: int, role="space_context"
):
    """``node_classification`` for a frame of system columns then context columns.

    System variables first, context columns after.

    ``role`` should be ``'space_dummy'`` for one-hot block indicators (they are
    labels, not measurements) and ``'space_context'`` or ``'time_context'`` for
    an observed continuous context. J-PCMCI+ treats dummies and observed
    contexts differently, so this is not cosmetic.
    """
    return {
        **{i: "system" for i in range(n_system)},
        **{n_system + k: role for k in range(n_context)},
    }
