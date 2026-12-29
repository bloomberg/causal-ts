# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""causal-learn's Fisher-z, chi-squared and G-squared CI tests, in NumPy.

The p-values follow causal-learn's ``FisherZ`` and ``Chisq_or_Gsq`` step for
step (the same table layout and arithmetic, so they agree to the last bit),
without needing causal-learn installed. One deliberate exception: with so many
conditioning columns that causal-learn's int64 stratum key overflows, it merges
distinct strata; these tests keep them apart. Each returns the ``(p_value,
statistic)`` pair every causal-ts CI test returns.
"""

from math import log, sqrt

import numpy as np
from scipy.stats import chi2, norm

from .cit_test import CIT_Base


def _independent_columns(data, cols, rtol=None):
    """``cols`` without those in the span of an intercept and the earlier kept
    ones, judged on standardised columns with relative tolerance ``rtol``
    (default: the square root of the data dtype's machine epsilon, since
    collinear columns carry their storage rounding, e.g. ~1e-7 in float32)."""
    if len(cols) < 2:
        return list(cols)
    if rtol is None:
        dt = data.dtype if np.issubdtype(data.dtype, np.floating) else np.float64
        rtol = float(np.sqrt(np.finfo(dt).eps))
    kept, basis = [], []
    for c in cols:
        v = np.asarray(data[:, c], dtype=np.float64)
        v = v - v.mean()
        norm = np.linalg.norm(v)
        if norm == 0:
            continue
        v = v / norm
        r = v
        if basis:
            Q = np.column_stack(basis)
            r = v - Q @ (Q.T @ v)
            r = r - Q @ (Q.T @ r)  # second pass: Gram-Schmidt loses orthogonality
        rn = np.linalg.norm(r)
        if rn > rtol:
            kept.append(c)
            basis.append(r / rn)
    return kept


def _compact(key):
    """Codes ``0..k-1`` of the distinct values of a non-negative int64 array:
    O(n) through ``bincount`` when the values are small, else a 1-D sort."""
    if key.size and int(key.max()) < 4 * key.size + 1024:
        present = np.bincount(key) > 0
        return (np.cumsum(present) - 1)[key]
    return np.unique(key, return_inverse=True)[1].ravel()


def _codes(col):
    """Integer codes ``0..k-1`` of a column's categories. Small non-negative
    integer labels (the usual case) are compacted in O(n); anything else goes
    through a 1-D ``np.unique``, which keeps the original dtype (so 3.1 and
    3.5, or integers above 2**53, stay apart) and puts every NaN in one
    category, as causal-learn does."""
    col = np.asarray(col)
    if col.dtype.kind in "iu" or (
        col.dtype.kind == "f"
        and np.isfinite(col).all()
        and (col == np.round(col)).all()
    ):
        if col.size and col.min() >= 0 and col.max() < 4 * col.size + 1024:
            return _compact(col.astype(np.int64))
    return np.unique(col, return_inverse=True)[1].ravel().astype(np.int64)


def _combine(*codes):
    """Codes ``0..k-1`` of the distinct tuples of the given code arrays."""
    key = codes[0]
    for c in codes[1:]:
        # Re-compact after each step: each factor stays below n, so the key
        # stays below n**2 (causal-learn's full-cardinality key can overflow).
        key = _compact(key * (int(c.max()) + 1) + c)
    return key


def _check_disjoint(X, Y, condition_set):
    """Refuse a query with X or Y in the conditioning set, as causal-learn
    does (explicitly raised, so ``python -O`` keeps it)."""
    S = set(int(c) for c in condition_set)
    if int(X) in S or int(Y) in S:
        raise AssertionError("X, Y cannot be in condition_set.")


def _column_codes(data):
    """Per-column category codes (``_codes``) of ``data`` and their counts."""
    codes = np.empty(data.shape, dtype=np.int64)
    for j in range(data.shape[1]):
        codes[:, j] = _codes(data[:, j])
    return codes, codes.max(axis=0) + 1


def _contingency(codes, card, X, Y, condition_set):
    """Count table ``(strata, kx, ky)`` of X and Y in each observed stratum of Z.

    Laid out as causal-learn lays it out, so sums over it round the same way:
    X is the lower column index, the strata present are in lexicographic order
    of the sorted conditioning columns' codes, and X and Y span all their
    categories in every stratum.
    """
    if X > Y:
        X, Y = Y, X
    S = sorted(set(int(c) for c in condition_set))
    kx, ky = int(card[X]), int(card[Y])
    if S:
        z = _combine(*(codes[:, c] for c in S))  # order-preserving codes
        k = int(z.max()) + 1
        idx = (z * kx + codes[:, X]) * ky + codes[:, Y]
    else:
        k = 1
        idx = codes[:, X] * ky + codes[:, Y]
    return np.bincount(idx, minlength=k * kx * ky).reshape(k, kx, ky), bool(S)


def _table_test(counts, conditioned, n, need_chi2=True):
    """``(chi2, G2, df)`` of a count table, computed as causal-learn's
    ``Chisq_or_Gsq`` computes them (``chi2`` is None unless ``need_chi2``).

    Expected counts are ``n_xz * n_yz / n_z``; cells whose expected count is
    zero (a category absent from a stratum) are left out, and each stratum
    contributes ``(r_z - 1)(c_z - 1)`` degrees of freedom, ``r_z`` and ``c_z``
    being the X and Y categories present in it.
    """
    if conditioned:
        sz = counts.sum(axis=(1, 2))
        sx = counts.sum(axis=2)
        sy = counts.sum(axis=1)
        expected = sx[:, :, None] * sy[:, None, :] / sz[:, None, None]
    else:
        table = counts[0]
        expected = (np.outer(table.sum(axis=1), table.sum(axis=0)) / n)[None]
    zero = expected == 0
    safe = np.where(zero, 1, expected)
    chi2_stat = None
    if need_chi2:
        chi2_stat = float(np.sum(((counts - expected) ** 2) / safe))
    ratio = np.divide(counts, safe)
    ratio[ratio == 0] = 1
    g2 = float(2 * np.sum(counts * np.log(ratio)))
    kx, ky = counts.shape[1:]
    rows = zero.all(axis=2).sum(axis=1)
    cols = zero.all(axis=1).sum(axis=1)
    df = int(np.sum((kx - 1 - rows) * (ky - 1 - cols)))
    return chi2_stat, g2, df


def _plugin_cmi(data, X, Y, condition_set):
    """Plug-in conditional mutual information of categorical X and Y given Z.

    Returns ``(stat, df)``: ``stat`` is, in nats,
    ``(1/n) * sum n_xyz * log(n_xyz * n_z / (n_xz * n_yz))`` over the cells
    with a positive count, with ``n`` the number of rows of ``data`` (that is,
    ``G^2 / (2n)``), and ``df = sum_z (r_z - 1)(c_z - 1)`` over the strata,
    where ``r_z`` and ``c_z`` count the X and Y categories present in stratum
    ``z``.

    A stratum with a single X or Y category gets ``r_z - 1 = 0`` or
    ``c_z - 1 = 0`` and each of its terms is ``log 1 = 0``, so degenerate
    strata contribute nothing to either value, as in causal-learn.
    """
    n = data.shape[0]
    if n == 0:
        return 0.0, 0
    S = [] if condition_set is None else list(condition_set)
    _check_disjoint(X, Y, S)
    # The tests' canonical layout (see _contingency), so the result is theirs.
    cols = [min(X, Y), max(X, Y), *sorted(set(int(c) for c in S))]
    codes, card = _column_codes(np.asarray(data)[:, cols])
    counts, conditioned = _contingency(codes, card, 0, 1, range(2, len(cols)))
    _, g2, df = _table_test(counts, conditioned, n, need_chi2=False)
    return g2 / (2 * n), df


def _drop_causallearn_state(self, state):
    """Unpickling: forget the causal-learn test object kept by causal-ts 0.29.0
    and earlier (unused now), so re-pickling a loaded object leaves no
    causal-learn reference and it then loads without causal-learn."""
    state = dict(state)
    state.pop("_cl_test", None)
    state.pop("_cl_data_id", None)
    CIT_Base.__setstate__(self, state)


class _DiscreteTable(CIT_Base):
    """Shared machinery of the chi-squared and G-squared tests: category codes
    of every column, computed once per data array, and one count table per
    query, from which both the p-value and the statistic come."""

    handles_discrete = True  # CDNOTS does not wrap it in StratifiedCIT
    _g_squared = False
    __setstate__ = _drop_causallearn_state

    def __init__(self, data=None, **kwargs):
        kwargs.pop("device", None)
        super().__init__(data=data, method=self._method_name, **kwargs)
        self._coded = None

    def set_data(self, data, data_hash=None):
        super().set_data(data, data_hash)
        self._coded = None

    def _ensure_codes(self):
        # Keyed on the array's identity too: callers may assign ``.data``.
        # getattr: test objects pickled before this cache existed lack it.
        coded = getattr(self, "_coded", None)
        if coded is None or coded[0] is not self.data:
            self._coded = (self.data, *_column_codes(self.data))
        return self._coded[1], self._coded[2]

    def _compute(self, X, Y, condition_set):
        codes, card = self._ensure_codes()
        n = codes.shape[0]
        counts, conditioned = _contingency(codes, card, X, Y, condition_set)
        chi2_stat, g2, df = _table_test(
            counts, conditioned, n, need_chi2=not self._g_squared
        )
        stat = g2 if self._g_squared else chi2_stat
        pval = 1.0 if df == 0 else float(chi2.sf(stat, df))
        return pval, g2 / (2 * n)

    def __call__(self, X, Y, condition_set=None):
        self.n_tests += 1
        # Materialised once: a generator must not be used up by the checks.
        condition_set = [] if condition_set is None else list(condition_set)
        _check_disjoint(X, Y, condition_set)

        cache_key = self._get_array_hash(X, Y, condition_set)
        # Versioned: rows cached before the statistic was added carry 0.0, and
        # "-cmi" rows from causal-learn-backed releases (0.29.0 and earlier)
        # hold its p-value, which differs where its stratum key overflows.
        param_hash = f"{self._method_name}-cmi-native-v1"
        cached = self.pvalue_cache.get((cache_key, param_hash))
        if cached is not None:
            return cached[0], cached[1]

        pval, stat = self._compute(X, Y, condition_set)

        self.pvalue_cache[(cache_key, param_hash)] = [pval, stat]
        self.save_incremental_cache(cache_key, param_hash, pval, stat)
        return pval, stat


def _fisherz_pvalue(corr, n, X, Y, condition_set):
    """Fisher-z p-value of the partial correlation of X and Y given Z, from the
    full correlation matrix ``corr``, computed as causal-learn's ``FisherZ``:
    ``z = atanh(r) * sqrt(n - |Z| - 3)``, two-sided normal p-value."""
    if X > Y:
        X, Y = Y, X
    S = sorted(set(int(c) for c in condition_set))
    var = [int(X), int(Y), *S]
    sub = corr[np.ix_(var, var)]
    try:
        inv = np.linalg.inv(sub)
    except np.linalg.LinAlgError:
        raise ValueError(
            "Data correlation matrix is singular. Cannot run fisherz test. "
            "Please check your data."
        )
    r = -inv[0, 1] / sqrt(abs(inv[0, 0] * inv[1, 1]))
    if abs(r) >= 1:  # tiny samples or a deterministic relation
        r = (1.0 - np.finfo(float).eps) * np.sign(r)
    z = 0.5 * log((1 + r) / (1 - r))
    stat = sqrt(n - len(S) - 3) * abs(z)
    return float(2 * (1 - norm.cdf(abs(stat))))


class CausalLearnFisherZ(CIT_Base):
    """Fisher-Z CI test (Gaussian, analytic p-value), as in causal-learn.

    The p-value is causal-learn's: the partial correlation ``r`` from the
    inverse of the correlation submatrix, ``z = atanh(r) * sqrt(n - |Z| - 3)``
    and a two-sided normal p-value (``ParCorr`` uses the exact Student-t
    distribution of the same ``r`` instead). The statistic is the partial
    correlation from least-squares residuals.
    """

    rejects_inf = True  # an infinite tested value raises ValueError
    __setstate__ = _drop_causallearn_state

    def __init__(self, data=None, **kwargs):
        kwargs.pop("device", None)
        super().__init__(data=data, method="fisherz", **kwargs)
        self._corr = None

    def _ensure_corr(self):
        # Keyed on the array's identity too: callers may assign ``.data``.
        # getattr: test objects pickled before this cache existed lack it.
        corr = getattr(self, "_corr", None)
        if corr is None or corr[0] is not self.data:
            if np.isnan(self.data).any():
                raise AssertionError("Input data contains NaN. Please check.")
            if np.isinf(self.data).any():
                raise AssertionError("Input data contains Inf. Please check.")
            self._corr = (self.data, np.corrcoef(self.data.T))
        return self._corr[1]

    def set_data(self, data, data_hash=None):
        super().set_data(data, data_hash)
        self._corr = None

    def __call__(self, X, Y, condition_set=None):
        self.n_tests += 1
        # Materialised once: a generator must not be used up by the checks.
        condition_set = [] if condition_set is None else list(condition_set)
        _check_disjoint(X, Y, condition_set)
        # Before the cache, and as a ValueError: the constructor's
        # assert_input_data_is_valid is an assert, which python -O drops.
        self._reject_inf(X, Y, condition_set)

        # A constant column is independent of everything: p = 1, never NaN
        # (NaN > alpha is False, so the skeleton search would keep the edge).
        # A constant conditioning column carries no information, so drop it.
        # Without data, fall through to _get_array_hash's 'Data not set' error.
        # min == max rather than np.ptp, which raises on boolean data.
        if self.data is not None:

            def constant(c):
                col = self.data[:, c]
                return col.min() == col.max()

            if constant(X) or constant(Y):
                return 1.0, 0.0
            condition_set = [c for c in condition_set if not constant(c)]
            # A conditioning column that is an exact linear combination of the
            # intercept and the columns before it (e.g. a ramp and its lagged
            # copy) adds nothing to the partial correlation but makes the
            # correlation matrix singular: inverting it raises on some BLAS
            # builds and inverts rounding noise on others. Drop it.
            condition_set = _independent_columns(self.data, condition_set)

        cache_key = self._get_array_hash(X, Y, condition_set)
        # Versioned: rows cached before the intercept fix carry the old statistic.
        param_hash = "fisherz-intercept"
        cached = self.pvalue_cache.get((cache_key, param_hash))
        if cached is not None:
            return cached[0], cached[1]

        pval = _fisherz_pvalue(
            self._ensure_corr(), self.data.shape[0], X, Y, condition_set
        )

        # float64: centring and scaling float32 data can overflow.
        x = self.data[:, X].astype(np.float64)
        y = self.data[:, Y].astype(np.float64)
        if len(condition_set) > 0:
            from numpy.linalg import lstsq

            # Centre (the same fit as an intercept): otherwise the residuals
            # still depend on Z whenever Z has a nonzero mean, and the statistic
            # no longer matches the partial correlation behind the p-value.
            # Scaling to unit variance keeps lstsq's rank cutoff from dropping
            # a column only because of its units.
            Z = self.data[:, condition_set].astype(np.float64)
            Z = Z - Z.mean(axis=0)
            sd = Z.std(axis=0)
            Z = Z / np.where(sd > 0, sd, 1.0)
            x = x - x.mean()
            y = y - y.mean()
            x = x - Z @ lstsq(Z, x, rcond=None)[0]
            y = y - Z @ lstsq(Z, y, rcond=None)[0]
        stat = float(np.corrcoef(x, y)[0, 1])

        self.pvalue_cache[(cache_key, param_hash)] = [pval, stat]
        self.save_incremental_cache(cache_key, param_hash, pval, stat)
        return pval, stat


class CausalLearnChisq(_DiscreteTable):
    """Chi-squared CI test (categorical data), as in causal-learn.

    The p-value is causal-learn's: Pearson's chi-squared summed over the
    strata of Z, with ``sum_z (r_z - 1)(c_z - 1)`` degrees of freedom. The
    statistic is the plug-in conditional mutual information ``I(X;Y|Z)`` in
    nats (see ``_plugin_cmi``), not ``chi^2 / (2n)``, which only approximates
    it near independence. It is the same for ``chisq`` and ``gsquared``: the
    two tests differ only in their p-value. Strata in which X or Y takes a
    single value contribute 0 to it and to the degrees of freedom; if every
    stratum does, the result is ``(1.0, 0.0)``. No bias correction is applied:
    for a fixed, finite category support and adequately populated tables, its
    first-order upward bias under conditional independence is ``df / (2n)``.
    This is an asymptotic approximation, not a finite-sample identity, and does
    not hold for sparse strata. The
    p-value comes from the asymptotic chi-squared reference distribution, as in
    causal-learn: no minimum-expected-count check or sparse-table correction is
    applied, so calibration can be poor with many small strata or
    high-cardinality variables, and ``p = 1`` with no degrees of freedom means
    no testable variation, not evidence of independence.
    """

    _method_name = "chisq"


class CausalLearnGsq(_DiscreteTable):
    """G-squared (likelihood ratio) CI test (categorical data), as in causal-learn.

    The statistic, ``G^2 / (2n)``, is the plug-in conditional mutual
    information ``I(X;Y|Z)`` in nats (see ``_plugin_cmi``), the same for
    ``chisq`` and ``gsquared``: the two tests differ only in their p-value.
    Strata in which X or Y takes a single value contribute 0 to it and to the
    degrees of freedom; if every stratum does, the result is ``(1.0, 0.0)``.
    No bias correction is applied: for a fixed, finite category support and
    adequately populated tables, its first-order upward bias under conditional
    independence is ``df / (2n)``. This is an asymptotic approximation, not a
    finite-sample identity, and does not hold for sparse strata. The
    p-value comes from the asymptotic chi-squared reference distribution, as in
    causal-learn: no minimum-expected-count check or sparse-table correction is
    applied, so calibration can be poor with many small strata or
    high-cardinality variables, and ``p = 1`` with no degrees of freedom means
    no testable variation, not evidence of independence.
    """

    _method_name = "gsquared"
    _g_squared = True
