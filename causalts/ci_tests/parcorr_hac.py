# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Partial correlation with a HAC (autocorrelation-robust) variance.

For scalar ``X``, ``Y`` and conditioning set ``Z``: residualise ``X`` and ``Y``
on ``[1, Z]`` by OLS, form the score ``g_t = eX_t * eY_t`` and test
``E[g] = 0`` with the Wald form ``T = n gbar^2 / Omega``, where ``Omega`` is
the Bartlett long-run variance of ``g`` with the Andrews (1991) AR(1) plug-in
bandwidth. ``T`` is deflated by ``resid_df / n`` (``resid_df = n - rank([1, Z])
- 1``) and referred to ``F(1, resid_df)``, a two-sided test.

On i.i.d. data this is close to ``parcorr``'s t-test. When the residuals
are autocorrelated or heteroskedastic the classic t-test is over-confident
(its variance assumes independent rows); the long-run variance is not.

The statistics live in :mod:`causalts.ci_tests._hac`; this class adds the
CI-test interface (column indices, caching, NaN handling).

Calibration (1000 replicates per cell, AR(1) residuals in X and Y, 0 or 2
conditioning variables, n in {60, 100, 250}), rejection rate at a nominal 5%:

==============  ============  ============  ==============
residual AR      parcorr       parcorr-hac   unrestricted
==============  ============  ============  ==============
0 (i.i.d.)       0.04-0.06     0.04-0.06     0.05-0.06
0.5              0.11-0.14     0.05-0.10     0.06-0.13
0.9              0.44-0.53     0.13-0.22     0.18-0.33
==============  ============  ============  ==============

Power is the same as ``parcorr`` with i.i.d. noise. With strongly
persistent residuals and n <= 100 it is still liberal, so use a smaller
``alpha`` or longer series there. Inside CDNOTS the lagged embedding already
removes much of the residual autocorrelation, so the gain is largest for short,
persistent or aggregated series. About 4x slower per test than
``parcorr`` (no batched path); a full ``run_cdnots`` was 1.4-2.6x slower at
5-20 variables, as it ran about half as many tests.
"""

import copy
import warnings

import numpy as np

from ._hac import MIN_RESID_DF, hac_pvalue, t_test_pvalue
from .cit_test import DEFAULT_MIN_SAMPLES, CIT_Base, _test_columns
from .parcorr import _check_condition_set, _data_fingerprint, _is_index

__all__ = ["ParCorrHAC"]

# Bump on any numeric change to the estimator, so a persisted pvalue_cache
# written by an older build misses instead of answering for this one.
_STAT_VERSION = "hac2"


class ParCorrHAC(CIT_Base):
    """Partial correlation test with a HAC long-run variance.

    Parameters
    ----------
    data : numpy.ndarray
        Time-ordered data of shape ``(n_samples, n_features)``. Rows must be in
        time order: the long-run variance reads neighbouring rows.
    meat : {"restricted", "unrestricted"}
        ``"restricted"`` (default, LM form): ``Omega`` from ``eX * eY``.
        ``"unrestricted"`` (Wald form): ``Omega`` from ``(eX - b eY) * eY``
        with ``b`` the OLS slope of ``eX`` on ``eY``, where ``X`` is the lower
        of the two column indices (queries are put in that order before
        testing, so the answer does not depend on the order); keeps power when the
        dependence is strong, since restricted residuals then carry its
        signal, but it is more liberal in small samples (table above).
    bandwidth : int, optional
        Fixed Bartlett bandwidth ``S`` (Andrews convention: lags ``1..S-1``
        with weights ``1 - h/S``, so ``bandwidth=1`` is the White variance
        with no autocorrelation correction). ``None`` (default) uses the
        Andrews AR(1) plug-in.
    min_resid_df : int, optional
        Below this many residual degrees of freedom
        (``n - rank([1, Z]) - 1``) the HAC variance is unreliable, so the test
        falls back to the classic partial-correlation t-test (as ``parcorr``)
        and warns once per instance. With fewer than 1 the p-value is NaN, which
        callers treat as "not independent" (an edge is kept). Default 30.
    **kwargs
        Passed to :class:`CIT_Base` (``min_samples``, ``cache_dir``, ...).

    Notes
    -----
    ``__call__`` returns ``(p_value, partial_correlation)``, as ``ParCorr`` does.

    Rows with a missing value in a tested column are dropped (pairwise
    complete); the long-run variance then treats the remaining rows as
    consecutive. The same holds when CDNOTS wraps the test in
    ``StratifiedCIT`` for discrete columns: each stratum's rows are treated as
    consecutive, so the HAC correction sees less autocorrelation than the
    series has (pass ``discrete_cols=[]`` or use a discrete-aware test when
    that matters). Only scalar ``X`` and ``Y`` indices are supported.
    """

    rejects_inf = True  # an infinite tested value raises ValueError

    @property
    def variance(self):
        """``"hac"``, or ``"iid"`` once any test fell back to the t-test.

        Read by :mod:`causalts.latent.exclusivity`, which skips its
        serial-dependence warning for a HAC variance; after a fallback the
        i.i.d. t-test answered some queries, so the warning applies again.
        """
        return "iid" if self._used_ttest else "hac"

    def __deepcopy__(self, memo):
        # A copy starts a fresh run (``check_exclusivity`` deep-copies the
        # caller's test): fallbacks in earlier runs neither mark its variance
        # nor spend its warning.
        new = self.__class__.__new__(self.__class__)
        memo[id(self)] = new
        for k, v in self.__dict__.items():
            new.__dict__[k] = copy.deepcopy(v, memo)
        new._used_ttest = False
        new._warned_small = False
        return new

    def _small_df(self, X, Y, condition_set):
        """Whether a query falls below ``min_resid_df``, from shapes alone.

        Used on cache hits, where no residuals are computed. Takes
        ``rank([1, Z]) = |Z| + 1``, which over-counts for a rank-deficient
        ``Z``, so it errs towards reporting a fallback.
        """
        n = self._data.shape[0]
        if self._has_nan:
            n = int(self._pairwise_complete(X, Y, condition_set).sum())
        return n - len(condition_set) - 2 < self.min_resid_df

    def __init__(
        self,
        data,
        meat="restricted",
        bandwidth=None,
        min_resid_df=MIN_RESID_DF,
        **kwargs,
    ):
        if meat not in ("restricted", "unrestricted"):
            raise ValueError(
                f"meat must be 'restricted' or 'unrestricted', got {meat!r}"
            )
        if bandwidth is not None and (not _is_index(bandwidth) or int(bandwidth) < 1):
            raise ValueError(f"bandwidth must be a positive integer, got {bandwidth!r}")
        # Set before CIT_Base.__init__, whose `self.data = data` runs the setter
        # that builds param_hash from them.
        self.meat = meat
        self.bandwidth = None if bandwidth is None else int(bandwidth)
        self.min_resid_df = int(min_resid_df)
        # same default as CIT_Base, which sets it again after the setter
        self._min_samples = kwargs.get("min_samples", DEFAULT_MIN_SAMPLES)
        self._warned_small = False
        self._used_ttest = False
        self._data = None
        kwargs.setdefault("method", "parcorr_hac")
        super().__init__(data, **kwargs)

    @property
    def data(self):
        return self._data

    @data.setter
    def data(self, d):
        # CDNOTS and Cedar assign `.data` directly between tests (the lagged
        # embedding, or a fresh array per pair), so the cache identity must
        # follow the data: the cache key holds column indices only.
        self._data = d
        self._has_nan = bool(np.isnan(d).any()) if d is not None else False
        # per-column inf flags once per assignment, so the per-call check
        # (cache hits included) is O(k), not O(T * k), as in ParCorr
        self._inf_cols = np.isinf(d).any(axis=0) if d is not None else None
        self._any_inf = bool(self._inf_cols.any()) if d is not None else False
        if d is None:
            self.param_hash = None
            return
        self.param_hash = (
            f"T{d.shape[0]}-{self.meat}-bw{self.bandwidth}-mr{self.min_resid_df}"
            f"-ms{self._min_samples}-{_STAT_VERSION}-{_data_fingerprint(d)}"
        )

    def _reject_inf(self, X, Y, condition_set):
        """``CIT_Base._reject_inf`` from the flags the data setter caches
        (assumes ``.data`` is not edited in place after assignment)."""
        if self._any_inf and self._inf_cols[_test_columns(X, Y, condition_set)].any():
            raise ValueError("ParCorrHAC: the tested columns contain infinite values")

    def _get_array_hash(self, X, Y, Z):
        """Index-only cache key, invariant to swapping X/Y and ordering Z."""
        if Z is None:
            Z = []
        lo, hi = sorted((int(X), int(Y)))
        return f"{lo}_{hi}_{tuple(sorted(int(i) for i in Z))}"

    def __call__(self, X, Y, condition_set=None):
        """Test ``X _|_ Y | condition_set``; returns ``(p_value, partial_corr)``."""
        self.n_tests += 1
        if self._data is None:
            raise ValueError("Data not set. Assign .data before testing.")
        if condition_set is None:
            condition_set = []
        if not (_is_index(X) and _is_index(Y)):
            raise TypeError(f"X and Y must be integer column indices, got {X!r}, {Y!r}")
        _check_condition_set(condition_set)
        # Canonical order (the cache key's): the unrestricted meat is not
        # symmetric in X and Y, so one cache entry must have one answer.
        X, Y = sorted((int(X), int(Y)))
        condition_set = sorted(int(z) for z in condition_set)
        self._reject_inf(X, Y, condition_set)

        cache_key = f"{self.method}-{self._get_array_hash(X, Y, condition_set)}"
        combined = (cache_key, self.param_hash)
        if combined in self.pvalue_cache:
            # an answer cached from a t-test fallback (this run, an earlier
            # one, or cache_dir) still counts for `variance`
            if not self._used_ttest and self._small_df(X, Y, condition_set):
                self._used_ttest = True
            return self.pvalue_cache[combined]
        self.n_actual_tests += 1

        data = self._data
        if self._has_nan:
            mask = self._pairwise_complete(X, Y, condition_set)
            n_valid = int(mask.sum())
            self._check_rows(n_valid, condition_set)
            if n_valid < self._min_samples:
                self.pvalue_cache[combined] = 1.0, 0.0
                return 1.0, 0.0
            data = data[mask]
        else:
            # strict mode holds clean data to the same row minimum
            self._check_rows(data.shape[0], condition_set)

        pval, val = self._test(data, X, Y, condition_set)
        self.pvalue_cache[combined] = pval, val
        self.save_incremental_cache(cache_key, self.param_hash, pval, val)
        return pval, val

    def _test(self, data, X, Y, condition_set):
        x = np.asarray(data[:, X], dtype=float)
        y = np.asarray(data[:, Y], dtype=float)
        Z = (
            np.asarray(data[:, condition_set], dtype=float)
            if len(condition_set)
            else None
        )
        pval, val, resid_df = hac_pvalue(
            x,
            y,
            Z,
            meat=self.meat,
            bandwidth=self.bandwidth,
            min_resid_df=self.min_resid_df,
        )
        if 1 <= resid_df < self.min_resid_df and not np.isfinite(pval):
            # too few degrees of freedom for a long-run variance: classic
            # t-test, never a silent "independent"
            if not self._warned_small:
                warnings.warn(
                    f"parcorr-hac: {resid_df} residual degrees of freedom < "
                    f"min_resid_df={self.min_resid_df}; using the classic "
                    "partial-correlation t-test for such tests",
                    stacklevel=3,
                )
                self._warned_small = True
            self._used_ttest = True
            pval = t_test_pvalue(val, resid_df)
        if not np.isfinite(pval):
            return float("nan"), val
        return float(min(max(pval, 0.0), 1.0)), val
