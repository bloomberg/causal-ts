# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A custom CI test: partial correlation on ranks, registered as "rank-parcorr".

Importing this module registers the test. See docs/extending.md.
"""

import numpy as np
from scipy import stats

from causalts.ci_tests import register_ci_test
from causalts.ci_tests.cit_test import CIT_Base, is_constant


@register_ci_test("rank-parcorr")
class RankParCorr(CIT_Base):
    """Test X _|_ Y | Z with a partial correlation of the ranks.

    Ranking first makes any monotone relationship linear. With ``n_perm > 0``
    the p-value comes from a permutation null instead of the t distribution.
    """

    # The test raises ValueError for +/-inf in a tested column.
    rejects_inf = True
    # Bump whenever the numbers __call__ returns change, so p-values cached on
    # disk by an older version of this class are not reused.
    CACHE_VERSION = "v1"

    def __init__(self, data=None, n_perm=0, **kwargs):
        # ``kwargs`` carries seed, cache_dir, min_samples, device, ... to CIT_Base.
        kwargs.setdefault("method", "rank-parcorr")
        super().__init__(data=data, **kwargs)
        self.n_perm = int(n_perm)

    def _cache_param(self):
        """Everything besides the data that changes the answer."""
        param = (
            f"{self.method}-perm{self.n_perm}-ms{self._min_samples}"
            f"-{self.CACHE_VERSION}{self._oi_tag}"
        )
        if self.n_perm > 0:  # a permutation p-value also depends on the seed
            param += f"-seed{self._base_seed}"
        return param

    def __call__(self, X, Y, condition_set=None):
        self.n_tests += 1
        # condition_set may be None, a list or a NumPy array (Cedar passes one).
        Z = sorted(int(c) for c in (() if condition_set is None else condition_set))
        self._reject_inf(X, Y, Z)  # before the cache lookup

        # The key hashes the tested columns' values, so it survives the engine
        # swapping in lagged data, and treats (X, Y, Z) and (Y, X, Z) as one test.
        key = (self._get_array_hash(X, Y, Z), self._cache_param())
        if key in self.pvalue_cache:
            p, stat = self.pvalue_cache[key]
            return p, stat

        # The cache treats (X, Y) and (Y, X) as one test. With
        # order_independent=True, compute it in one canonical order too, so the
        # permutation p-value does not depend on which orientation came first.
        X, Y, Z = self._canonical_query(X, Y, Z)
        p, stat = self._compute(X, Y, Z, seed=self._test_seed(key[0]))
        self.pvalue_cache[key] = [p, stat]
        self.save_incremental_cache(key[0], key[1], p, stat)  # no-op without cache_dir
        return p, stat

    def _compute(self, X, Y, Z, seed):
        # Read self.data here, never in __init__: engines replace it between calls.
        rows = self._pairwise_complete(X, Y, Z)  # drop rows with NaN in X, Y or Z
        n = int(rows.sum())
        self._check_rows(n, Z)  # strict mode: raises CIUntestableError
        if n < max(self._min_samples, len(Z) + 4):
            return 1.0, 0.0  # too few rows: report "no evidence of dependence"
        block = self.data[rows]
        x, y = block[:, X], block[:, Y]
        if is_constant(x) or is_constant(y):
            return 1.0, 0.0  # a constant is independent of everything

        design = np.column_stack([np.ones(n), stats.rankdata(block[:, Z], axis=0)])
        basis = _column_basis(design)  # redundant Z columns add nothing
        rank_x, rank_y = stats.rankdata(x), stats.rankdata(y)
        rx, ry = _residual(rank_x, basis), _residual(rank_y, basis)
        # Check each residual against its own ranks: if Z explains X or Y, what
        # is left is rounding noise, and correlating it would be meaningless.
        if _explained(rx, rank_x) or _explained(ry, rank_y):
            self._raise_untestable("numerical_failure", "Z explains X or Y exactly")
            return 1.0, 0.0
        denom = np.sqrt((rx @ rx) * (ry @ ry))
        r = float(rx @ ry / denom)

        if self.n_perm > 0:
            # Draw from a generator seeded by the test itself: the p-value then
            # depends on ``seed`` and the query, not on the order of the calls.
            rng = np.random.default_rng(seed)
            null = np.empty(self.n_perm)
            for k in range(self.n_perm):
                # Residualise the shuffled X again, so the null stays in the
                # space left after removing Z (with a large Z, shuffling alone
                # gives a null that is too narrow).
                px = _residual(rng.permutation(rx), basis)
                null[k] = (px @ ry) / np.sqrt((px @ px) * (ry @ ry))
            p = (1 + np.sum(np.abs(null) >= abs(r))) / (1 + self.n_perm)
        else:
            # Degrees of freedom from the rank of [1, Z], not len(Z): repeated
            # or constant columns of Z must not change the p-value.
            dof = n - 1 - basis.shape[1]
            t = r * np.sqrt(dof / max(1.0 - r * r, 1e-12))
            p = 2.0 * stats.t.sf(abs(t), dof)
        return float(min(max(p, 0.0), 1.0)), r


def _column_basis(design):
    """Orthonormal basis of the column space of ``design`` (its rank columns)."""
    u, s, _ = np.linalg.svd(design, full_matrices=False)
    return u[:, s > s[0] * max(design.shape) * np.finfo(float).eps]


def _residual(v, basis):
    """``v`` minus its projection onto the columns of ``basis``."""
    return v - basis @ (basis.T @ v)


def _explained(resid, v):
    """True when ``resid`` is negligible next to the spread of ``v``."""
    centred = v - v.mean()
    return resid @ resid <= 1e-10 * (centred @ centred)
