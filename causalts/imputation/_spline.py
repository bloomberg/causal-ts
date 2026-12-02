# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Bayesian natural-spline imputer behind ``mi_impute(model="spline")``.

Experimental, and not recommended for discovery yet: its lag-0 spline terms
add spurious contemporaneous dependence. Model, priors and sampler are
described in :func:`causalts.imputation.mi_impute`.
"""

import warnings

import numpy as np
import pandas as pd

from ._bvar import _INTERCEPT_PRIOR_VAR, _check_and_standardise, _interpolate_fill
from ._single import var_em_impute

#: Knots of the natural cubic splines, as quantiles of each variable's
#: starting (VAR-EM) fill; 5 knots give 3 nonlinear columns per input.
_SPLINE_KNOT_Q = (0.05, 0.275, 0.5, 0.725, 0.95)
#: Inputs at lags ``0 .. _SPLINE_NL_MAXLAG`` get spline terms; deeper lags
#: enter linearly. ``-1`` makes every input linear (a Gaussian VAR).
_SPLINE_NL_MAXLAG = 1
#: ``sigma^2 ~ IG(a, b)`` per equation.
_SPLINE_SIG2_PRIOR = (1.0, 0.5)
#: Smoothing precision ``lam ~ Gamma(shape, rate)`` per equation.
_SPLINE_LAM_PRIOR = (1.0, 1.0)
#: Random-walk Metropolis steps per cell after the independence proposal.
_SPLINE_RW_STEPS = 2
#: SD of the jitter added to the starting fill of each chain (standardised).
_SPLINE_JITTER = 0.5
#: Prior variance (standardised units) of a missing cell in the first
#: ``n_lags`` rows, which have no equation of their own: ``N(c, 1)`` with ``c``
#: the cell's VAR-EM fill, a fixed empirical-Bayes centre (as the VAR
#: imputer's pre-sample prior). Without it the target of such a cell is
#: improper when its descendants barely depend on it.
_SPLINE_HEAD_VAR = 1.0

#: Named lag-0 orders of the spline model's DAG.
SPLINE_ORDERS = ("most_missing", "least_missing", "given")


def _resolve_order(order, miss, columns):
    """Column indices of the lag-0 DAG order (first = no lag-0 parents)."""
    counts = miss.sum(axis=0)
    d = miss.shape[1]
    if isinstance(order, str):
        if order == "most_missing":
            return [int(v) for v in np.argsort(-counts, kind="stable")]
        if order == "least_missing":
            return [int(v) for v in np.argsort(counts, kind="stable")]
        if order == "given":
            return list(range(d))
        raise ValueError(
            f"mi_impute: order must be one of {SPLINE_ORDERS} or a list of columns, "
            f"got {order!r}"
        )
    cols = list(columns)
    idx = []
    for c in order:
        if c in cols:
            idx.append(cols.index(c))
        elif (
            isinstance(c, (int, np.integer)) and not isinstance(c, bool) and 0 <= c < d
        ):
            idx.append(int(c))
        else:
            raise ValueError(f"mi_impute: unknown column {c!r} in order")
    if sorted(idx) != list(range(d)):
        raise ValueError(
            f"mi_impute: order must list every column exactly once, got {list(order)!r}"
        )
    return idx


def _max_gap(col_miss):
    best = run = 0
    for v in col_miss:
        run = run + 1 if v else 0
        best = max(best, run)
    return best


def _ns_knots(x, q):
    k = np.quantile(x, q)
    return np.maximum.accumulate(k + 1e-9 * np.arange(len(k)))


def _ns_nonlin(x, knots):
    """Nonlinear columns of the natural cubic spline basis (ESL eq. 5.4-5.5).

    ``x`` of any shape; returns ``x.shape + (K - 2,)``. With ``1`` and ``x``
    they span the natural cubic splines on ``knots``, which are linear beyond
    the boundary knots.
    """
    K = len(knots)
    last_knot = knots[-1]

    def dk(k):
        return (
            np.maximum(x - knots[k], 0.0) ** 3 - np.maximum(x - last_knot, 0.0) ** 3
        ) / (last_knot - knots[k])

    last = dk(K - 2)
    return np.stack([dk(k) - last for k in range(K - 2)], axis=-1)


class _SplineGibbs:
    """Batched Metropolis-within-Gibbs chains for the spline imputation model.

    One chain per generator in ``rngs``; every random draw of chain ``c``
    comes from ``rngs[c]``, so a copy does not depend on the other chains.
    ``Z`` is the standardised ``(T, d)`` series with NaN gaps, ``init`` its
    standardised starting fill, ``exog`` standardised ``(T, q)`` or ``None``.
    """

    def __init__(self, Z, miss, p, init, exog, ridge, order):
        self.T, self.d = Z.shape
        self.miss = miss
        self.p = int(p)
        self.exog = exog
        self.ridge = float(ridge)
        self.init = init
        self.order = list(order)
        self.head_mu = init[: self.p]
        pos = {v: i for i, v in enumerate(self.order)}
        self.knots = [_ns_knots(init[:, v], _SPLINE_KNOT_Q) for v in range(self.d)]
        self.nl_scale = [
            np.maximum(_ns_nonlin(init[:, v], self.knots[v]).std(axis=0), 1e-8)
            for v in range(self.d)
        ]
        self.nb = len(_SPLINE_KNOT_Q) - 2
        q = 0 if exog is None else exog.shape[1]
        # equation inputs (var, lag, spline?): DAG order at lag 0, all at 1..p
        self.inputs, self.k, self.nl_idx, self.prec_fixed = [], [], [], []
        for j in range(self.d):
            inp = [(v, 0) for v in range(self.d) if pos[v] < pos[j]]
            inp += [(v, lag) for lag in range(1, self.p + 1) for v in range(self.d)]
            inp = [(v, lag, lag <= _SPLINE_NL_MAXLAG) for v, lag in inp]
            self.inputs.append(inp)
            prec = [1.0 / _INTERCEPT_PRIOR_VAR] + [self.ridge] * q
            nl, c = [], 1 + q
            for _v, _lag, isnl in inp:
                prec.append(self.ridge)
                c += 1
                if isnl:
                    nl.extend(range(c, c + self.nb))
                    prec.extend([0.0] * self.nb)  # set to lam at each draw
                    c += self.nb
            self.k.append(c)
            self.nl_idx.append(np.array(nl, dtype=int))
            self.prec_fixed.append(np.array(prec))
        # equations (k, row offset s) that contain cell (j, t)
        self.aff = []
        for j in range(self.d):
            a = [(j, 0)]
            a += [
                (k, 0)
                for k in range(self.d)
                if k != j and any(v == j and lag == 0 for v, lag, _ in self.inputs[k])
            ]
            a += [(k, s) for s in range(1, self.p + 1) for k in range(self.d)]
            self.aff.append(a)

    # ------------------------------------------------------------- draws
    @staticmethod
    def _normal(rngs, shape):
        return np.stack([r.standard_normal(shape) for r in rngs])

    @staticmethod
    def _uniform(rngs, shape):
        return np.stack([r.random(shape) for r in rngs])

    # ---------------------------------------------------------- features
    def feats(self, D, v):
        """``(m, T, 1 + nb)``: ``[x, scaled spline columns]`` of variable ``v``."""
        x = D[:, :, v]
        nl = _ns_nonlin(x, self.knots[v]) / self.nl_scale[v]
        return np.concatenate([x[..., None], nl], axis=-1)

    def design(self, F, j):
        """``(m, T - p, k_j)`` design of equation ``j`` for rows ``p .. T-1``."""
        p, T = self.p, self.T
        m = F[0].shape[0]
        cols = [np.ones((m, T - p, 1))]
        if self.exog is not None:
            cols.append(np.broadcast_to(self.exog[p:], (m,) + self.exog[p:].shape))
        for v, lag, isnl in self.inputs[j]:
            f = F[v][:, p - lag : T - lag]
            cols.append(f if isnl else f[..., :1])
        return np.concatenate(cols, axis=-1)

    def row_ll(self, D, F):
        """``(m, T, d)`` Gaussian log density of each equation at each row."""
        LL = np.zeros((D.shape[0], self.T, self.d))
        for j in range(self.d):
            mu = np.einsum("mtk,mk->mt", self.design(F, j), self.beta[j])
            r = D[:, self.p :, j] - mu
            s2 = self.sig2[j][:, None]
            LL[:, self.p :, j] = -0.5 * np.log(s2) - 0.5 * r * r / s2
        return LL

    # -------------------------------------------------------- parameters
    def draw_params(self, D, F, rngs):
        a0, b0 = _SPLINE_SIG2_PRIOR
        a_lam, b_lam = _SPLINE_LAM_PRIOR
        m = D.shape[0]
        for j in range(self.d):
            A = self.design(F, j)
            y = D[:, self.p :, j]
            n = y.shape[1]
            prec = np.tile(self.prec_fixed[j], (m, 1))
            if len(self.nl_idx[j]):
                prec[:, self.nl_idx[j]] = self.lam[j][:, None]
            Lam = np.einsum("mtk,mtl->mkl", A, A)
            Lam[:, np.arange(self.k[j]), np.arange(self.k[j])] += prec
            Aty = np.einsum("mtk,mt->mk", A, y)
            mun = np.linalg.solve(Lam, Aty[..., None])[..., 0]
            bn = b0 + 0.5 * (
                np.einsum("mt,mt->m", y, y) - np.einsum("mk,mk->m", mun, Aty)
            )
            bn = np.maximum(bn, 1e-10)
            s2 = bn / np.array([r.gamma(a0 + 0.5 * n) for r in rngs])
            L = np.linalg.cholesky(Lam)
            eps = self._normal(rngs, self.k[j])
            dev = np.linalg.solve(np.swapaxes(L, 1, 2), eps[..., None])[..., 0]
            self.beta[j] = mun + np.sqrt(s2)[:, None] * dev
            self.sig2[j] = s2
            if len(self.nl_idx[j]):
                bnl = self.beta[j][:, self.nl_idx[j]]
                rate = b_lam + 0.5 * np.einsum("mk,mk->m", bnl, bnl) / s2
                shape = a_lam + 0.5 * bnl.shape[1]
                self.lam[j] = np.array(
                    [r.gamma(shape, 1.0 / rt) for r, rt in zip(rngs, rate)]
                )

    # ------------------------------------------------------------- cells
    def cell_target(self, D, LL, j, cells):
        """``(m, n_cells)`` log target of ``cells`` of variable ``j``.

        Every equation that contains the cell, plus the pre-sample prior
        ``N(c, _SPLINE_HEAD_VAR)`` of a cell in the first ``p`` rows (which
        have no equation of their own; ``c`` its VAR-EM fill).
        """
        tot = np.zeros((LL.shape[0], len(cells)))
        for k, s in self.aff[j]:
            t = cells + s
            ok = t < self.T
            if s == 0:
                ok &= cells >= self.p
            tot[:, ok] += LL[:, t[ok], k]
        head = cells < self.p
        if head.any():
            c = self.head_mu[cells[head], j]
            tot[:, head] += -0.5 * (D[:, cells[head], j] - c) ** 2 / _SPLINE_HEAD_VAR
        return tot

    def update_cells(self, D, F, j, cells, rngs, step, counts):
        m, n = D.shape[0], len(cells)
        own = cells >= self.p
        mu = np.zeros((m, n))
        sd = np.ones((m, n))
        if own.any():
            mu_all = np.einsum("mtk,mk->mt", self.design(F, j), self.beta[j])
            mu[:, own] = mu_all[:, cells[own] - self.p]
            sd[:, own] = np.sqrt(self.sig2[j])[:, None]
        if (~own).any():  # first p rows: propose from the pre-sample prior
            mu[:, ~own] = self.head_mu[cells[~own], j]
            sd[:, ~own] = np.sqrt(_SPLINE_HEAD_VAR)
        cur = self.cell_target(D, self.row_ll(D, F), j, cells)
        z0 = D[:, cells, j].copy()

        def logq(z):
            return -0.5 * ((z - mu) / sd) ** 2

        # one independence proposal from the cell's own equation (the prior
        # for the first p rows), then random-walk steps
        for move in range(1 + _SPLINE_RW_STEPS):
            if move == 0:
                zp = mu + sd * self._normal(rngs, n)
            else:
                zp = z0 + step[:, j][:, None] * self._normal(rngs, n)
            D[:, cells, j] = zp
            Fn = list(F)
            Fn[j] = self.feats(D, j)
            new = self.cell_target(D, self.row_ll(D, Fn), j, cells)
            la = new - cur
            if move == 0:
                la += logq(z0) - logq(zp)
            acc = np.log(self._uniform(rngs, n)) < la
            z0 = np.where(acc, zp, z0)
            cur = np.where(acc, new, cur)
            D[:, cells, j] = z0
            F[j] = self.feats(D, j)
            kind = "ind" if move == 0 else "rw"
            counts[kind][0] += acc.sum(axis=1)
            counts[kind][1] += n

    def run(self, n_sweeps, rngs):
        m = len(rngs)
        D = np.repeat(self.init[None], m, axis=0)
        gaps = [np.flatnonzero(self.miss[:, j]) for j in range(self.d)]
        for j in range(self.d):
            if len(gaps[j]):
                D[:, gaps[j], j] += _SPLINE_JITTER * self._normal(rngs, len(gaps[j]))
        self.beta = [np.zeros((m, self.k[j])) for j in range(self.d)]
        self.sig2 = [np.ones(m) for _ in range(self.d)]
        self.lam = [np.ones(m) for _ in range(self.d)]
        F = [self.feats(D, v) for v in range(self.d)]
        step = np.full((m, self.d), 0.5)
        total = {kind: np.zeros((m, self.d, 2)) for kind in ("ind", "rw")}
        # cells p + 1 rows apart share no equation: update each class at once
        classes = {
            j: [
                c
                for c in (g[g % (self.p + 1) == r] for r in range(self.p + 1))
                if len(c)
            ]
            for j, g in enumerate(gaps)
        }
        for it in range(int(n_sweeps)):
            self.draw_params(D, F, rngs)
            for j in self.order:
                if not len(gaps[j]):
                    continue
                counts = {"ind": [np.zeros(m), 0], "rw": [np.zeros(m), 0]}
                for cells in classes[j]:
                    self.update_cells(D, F, j, cells, rngs, step, counts)
                if it < n_sweeps // 2 and counts["rw"][1]:
                    # adapt each chain's step towards 44% acceptance, burn-in only
                    rate = counts["rw"][0] / counts["rw"][1]
                    step[:, j] *= np.exp(rate - 0.44)
                for kind in total:
                    total[kind][:, j, 0] += counts[kind][0]
                    total[kind][:, j, 1] += counts[kind][1]
        info = []
        for c in range(m):
            acc, outside = {}, {}
            for j in range(self.d):
                if not len(gaps[j]):
                    continue
                n_i, n_r = total["ind"][c, j, 1], total["rw"][c, j, 1]
                acc[j] = {
                    "independence": float(total["ind"][c, j, 0] / max(n_i, 1)),
                    "random_walk": float(total["rw"][c, j, 0] / max(n_r, 1)),
                }
                v = D[c, gaps[j], j]
                lo, hi = self.knots[j][0], self.knots[j][-1]
                outside[j] = float(np.mean((v < lo) | (v > hi)))
            info.append(
                {"acceptance": acc, "outside_knots": outside, "sweeps": int(n_sweeps)}
            )
        return D, info


def _spline_copies(Z, miss, p, n_sweeps, seed, m, exog, ridge, order):
    """``m`` standardised completions from the spline model, plus chain info."""
    from ..ci_tests.cit_test import stable_seed

    Zn = np.where(miss, np.nan, Z)
    if Z.shape[1] == 1:
        # a VAR needs >= 2 variables; start a single series from interpolation
        init = _interpolate_fill(Zn)
        init_kind = "interpolation (single series)"
    else:
        # VAR-EM is only a starting value for the Gibbs sampler. Some gap
        # patterns make it unfittable (e.g. a long gap leaves a constant lag
        # predictor that statsmodels rejects); fall back to interpolation then.
        init = None
        why = None
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                init = var_em_impute(pd.DataFrame(Zn), p=max(p, 1)).to_numpy(
                    dtype=float, copy=True
                )
        except (ValueError, np.linalg.LinAlgError) as exc:
            init, why = None, f"{type(exc).__name__}: {exc}"
        if init is None or not np.all(np.isfinite(init)):
            why = why or "VAR-EM fill not finite"
            warnings.warn(
                f"mi_impute(model='spline'): the VAR-EM starting fill failed "
                f"({why}); the chains start from linear interpolation instead "
                "(recorded in attrs['mi_spline']['init']).",
                UserWarning,
                stacklevel=4,
            )
            init = _interpolate_fill(Zn)
            init_kind = "interpolation (VAR-EM failed)"
        else:
            init_kind = "var_em"
    init[~miss] = Z[~miss]
    rngs = [
        np.random.default_rng(stable_seed(seed, "mi-spline", k)) for k in range(int(m))
    ]
    model = _SplineGibbs(Zn, miss, p, init, exog, ridge, order)
    D, info = model.run(n_sweeps, rngs)
    for inf in info:
        inf["init"] = init_kind
    return [D[c] for c in range(int(m))], info


def _spline_impute(df, m, seed, n_lags, n_sweeps, exog, ridge, order="most_missing"):
    """``mi_impute(model="spline")``; arguments as there, ``n_sweeps`` resolved."""
    miss0 = df.isna().to_numpy()
    order_idx = _resolve_order(order, miss0, df.columns)
    if len(set(df.columns)) != len(df.columns):
        raise ValueError("mi_impute(model='spline'): column names must be unique")
    prep = _check_and_standardise(df, m, seed, n_lags, n_sweeps, exog, ridge)
    if prep is None:
        return [df.copy() for _ in range(int(m))]
    X, miss, Z, mu, sd, E, p, seed = prep
    copies, info = _spline_copies(
        Z, miss, p, int(n_sweeps), seed, int(m), E, ridge, order_idx
    )
    cols = list(df.columns)
    common = {
        "order": [cols[j] for j in order_idx],
        "head_missing": int(miss[:p].sum()),
        "max_gap": {cols[j]: _max_gap(miss[:, j]) for j in range(len(cols))},
    }
    out = []
    for full, inf in zip(copies, info):
        inf = {
            **common,
            "acceptance": {cols[j]: a for j, a in inf["acceptance"].items()},
            "outside_knots": {cols[j]: f for j, f in inf["outside_knots"].items()},
            "sweeps": inf["sweeps"],
            "init": inf["init"],
        }
        full = full * sd + mu
        full[~miss] = X[~miss]
        frame = pd.DataFrame(full, index=df.index, columns=df.columns)
        frame.attrs["mi_spline"] = inf
        out.append(frame)
    return out
