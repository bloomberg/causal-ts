# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Stochastic-process synthetic datasets where value-based CI tests fail.

These datasets encode causal structure in the *path* of a series (its increments
or its volatility) rather than in instantaneous values. On them, value-based CI
tests (partial correlation, KCI on the raw values) lose power or become
mis-calibrated by non-stationary levels.

Only two regimes are included -- **increment coupling** and **volatility
coupling** -- because they are the genuine signature wins on regularly-sampled
data. A lead-lag regime is deliberately omitted: on a regular grid any integer
lead is resolvable and plain cross-correlation wins; the signature advantage for
lead-lag only appears under coarse / asynchronous sampling (the Epps regime),
which a synthetic regular grid cannot exhibit.

Ground-truth convention matches the rest of the library: ``G[cause, effect, lag]``
(consumed by ``causalts.utils.helpers.evaluate_graph``).
"""

import numpy as np
import pandas as pd


def proc_increment(seed=42, T=300):
    """Increment (derivative) coupling: children track a parent's *increment*.

    Variables (all observed as levels):
        X0 : random-walk driver (X0_t = X0_{t-1} + u0_t)
        X1 : tracks the increment of X0 (X1_t ~ X0_{t-1} - X0_{t-2}), + AR(1)
        X2 : independent random-walk distractor
        X3 : tracks the increment of X2

    Because X1/X3 depend on the *increment* dX (not the level), the level-vs-level
    correlation corr(X0_t, X1_t) is weak -> value-based tests have low power on the
    X0->X1 / X2->X3 edges, and the two independent random walks X0, X2 are
    spuriously correlated in levels -> value-based tests tend to add a false X0-X2
    edge. Signature tests read the increment directly.

    True edges (cause -> effect, lag):
        X0 -> X0 (1, RW self)     X2 -> X2 (1, RW self)
        X0 -> X1 (1 and 2)        X2 -> X3 (1 and 2)     X1 -> X1 (1, AR self)

    Returns dict with keys: df, ground_truth, max_lag, weights (None), name.
    """
    rng = np.random.default_rng(seed)
    max_lag = 2
    n = T + max_lag

    u0 = rng.standard_normal(n)
    u2 = rng.standard_normal(n)
    X0 = np.cumsum(u0)
    X2 = np.cumsum(u2)
    X1 = np.zeros(n)
    X3 = np.zeros(n)
    e = rng.standard_normal((n, 2))
    for t in range(max_lag, n):
        X1[t] = 0.9 * (X0[t - 1] - X0[t - 2]) + 0.2 * X1[t - 1] + 0.3 * e[t, 0]
        X3[t] = 0.9 * (X2[t - 1] - X2[t - 2]) + 0.3 * e[t, 1]

    df = pd.DataFrame(
        {
            "X0": X0[max_lag:],
            "X1": X1[max_lag:],
            "X2": X2[max_lag:],
            "X3": X3[max_lag:],
        }
    )

    N = df.shape[1]
    G = np.zeros((N, N, max_lag + 1), dtype=np.int8)
    idx = {c: i for i, c in enumerate(df.columns)}
    G[idx["X0"], idx["X0"], 1] = 1  # random-walk self
    G[idx["X2"], idx["X2"], 1] = 1
    G[idx["X1"], idx["X1"], 1] = 1  # AR self
    for lag in (1, 2):  # increment spans lags 1 and 2 of the level
        G[idx["X0"], idx["X1"], lag] = 1
        G[idx["X2"], idx["X3"], lag] = 1

    return {
        "df": df,
        "ground_truth": G,
        "max_lag": max_lag,
        "weights": None,
        "name": "Increment-Coupling Process",
    }


def proc_volatility(seed=42, T=300, a=3.0):
    """Volatility spillover: a driver's increment magnitude sets children's variance.

    Variables (all observed as levels):
        D  : random-walk driver
        X0 : random walk whose increment *variance* is ``exp(a*|dD_{t-1}|)``
        X1 : random walk whose increment *variance* is ``exp(a*|dD_{t-1}|)``
        X2 : independent random-walk distractor

    The driver's recent increment magnitude ``|dD|`` modulates only the *scale* of X0
    and X1 increments, not their mean -- a GARCH-style second-moment (volatility)
    spillover. A mean/linear test sees no D->X0 signal, and cannot distinguish the
    true D-X0-X1 dependence from the spurious level correlation among the
    non-stationary random walks (all pairs look ~equally "significant"). A
    signature test reads increment magnitude via its depth-2 (quadratic) terms:
    it detects D->X0, D->X1 and the induced X0-X1 coupling, and X0 becomes
    independent of X1 given D.

    Because the coupling is increment-based (``|dD|``), it is within reach of the
    translation-invariant signature features; a *level*-based volatility driver
    (variance = f(D_t) itself) would instead be a blind spot -- hence this
    increment-magnitude formulation.

    True edges (cause -> effect, lag):
        D -> D (1, RW self)   D -> X0 (1,2)   D -> X1 (1,2)
        X0 -> X0 (1, RW self) X1 -> X1 (1)    X2 -> X2 (1)

    The variance uses ``|D[t-1] - D[t-2]|``, so the driver enters at lags 1 and 2,
    as in `proc_increment`.

    Returns dict with keys: df, ground_truth, max_lag, weights (None), name.
    """
    rng = np.random.default_rng(seed)
    max_lag = 2
    n = T + max_lag

    D = np.cumsum(rng.standard_normal(n))
    X0 = np.zeros(n)
    X1 = np.zeros(n)
    X2 = np.cumsum(rng.standard_normal(n))
    z0 = rng.standard_normal(n)
    z1 = rng.standard_normal(n)
    for t in range(max_lag, n):
        sig = np.exp(0.5 * a * abs(D[t - 1] - D[t - 2]))  # vol set by |dD_{t-1}|
        X0[t] = X0[t - 1] + sig * z0[t]
        X1[t] = X1[t - 1] + sig * z1[t]

    df = pd.DataFrame(
        {
            "D": D[max_lag:],
            "X0": X0[max_lag:],
            "X1": X1[max_lag:],
            "X2": X2[max_lag:],
        }
    )

    N = df.shape[1]
    G = np.zeros((N, N, max_lag + 1), dtype=np.int8)
    idx = {c: i for i, c in enumerate(df.columns)}
    G[idx["D"], idx["D"], 1] = 1
    for lag in (1, 2):  # |dD_{t-1}| spans lags 1 and 2 of the level
        G[idx["D"], idx["X0"], lag] = 1
        G[idx["D"], idx["X1"], lag] = 1
    G[idx["X0"], idx["X0"], 1] = 1
    G[idx["X1"], idx["X1"], 1] = 1
    G[idx["X2"], idx["X2"], 1] = 1

    return {
        "df": df,
        "ground_truth": G,
        "max_lag": max_lag,
        "weights": None,
        "name": "Volatility-Spillover Process",
    }


def proc_increment_wide(seed=42, T=300, coupling=0.6, noise=0.6):
    """Increment coupling at higher dimension / weaker signal (overfitting check).

    Six variables, two independent random-walk drivers each with an
    increment-coupled child plus two independent random-walk distractors -- same
    mechanism as ``proc_increment`` but a different topology, weaker default
    coupling, and more noise, so a win here is not just re-testing the exact
    ``proc_increment`` numbers.

    True edges (cause -> effect, lag): X0->X0(1), X2->X2(1), X4->X4(1), X5->X5(1)
    (RW/AR self-loops), X0->X1(1,2), X2->X3(1,2) (increment coupling).
    """
    rng = np.random.default_rng(seed)
    max_lag = 2
    n = T + max_lag

    X0 = np.cumsum(rng.standard_normal(n))
    X2 = np.cumsum(rng.standard_normal(n))
    X4 = np.cumsum(rng.standard_normal(n))  # distractor RW
    X5 = np.zeros(n)  # distractor AR(1), independent
    X1 = np.zeros(n)
    X3 = np.zeros(n)
    e = rng.standard_normal((n, 3))
    for t in range(max_lag, n):
        X1[t] = coupling * (X0[t - 1] - X0[t - 2]) + 0.2 * X1[t - 1] + noise * e[t, 0]
        X3[t] = coupling * (X2[t - 1] - X2[t - 2]) + 0.2 * X3[t - 1] + noise * e[t, 1]
        X5[t] = 0.5 * X5[t - 1] + noise * e[t, 2]

    df = pd.DataFrame(
        {
            "X0": X0[max_lag:],
            "X1": X1[max_lag:],
            "X2": X2[max_lag:],
            "X3": X3[max_lag:],
            "X4": X4[max_lag:],
            "X5": X5[max_lag:],
        }
    )

    N = df.shape[1]
    G = np.zeros((N, N, max_lag + 1), dtype=np.int8)
    idx = {c: i for i, c in enumerate(df.columns)}
    for v in ("X0", "X2", "X4", "X5"):
        G[idx[v], idx[v], 1] = 1
    G[idx["X1"], idx["X1"], 1] = 1
    G[idx["X3"], idx["X3"], 1] = 1
    for lag in (1, 2):
        G[idx["X0"], idx["X1"], lag] = 1
        G[idx["X2"], idx["X3"], lag] = 1

    return {
        "df": df,
        "ground_truth": G,
        "max_lag": max_lag,
        "weights": None,
        "name": "Increment-Coupling Process (wide)",
    }


def proc_mixed(seed=42, T=300, a=2.5, coupling=0.9):
    """Mixed increment + volatility coupling in one graph (overfitting check).

    Combines both process mechanisms `proc_increment` and `proc_volatility` are
    tested separately with in a single, more realistic multi-edge-type graph::

        D  : random-walk driver
        X0 : increment-coupled child of D (X0 tracks dD)
        X1 : volatility-spillover child of D (X1's variance set by |dD|)
        X2 : independent random-walk distractor

    True edges (cause -> effect, lag):
        D->D(1), X0->X0(1), X1->X1(1), X2->X2(1) (self-loops)
        D->X0 (1,2) increment coupling; D->X1 (1,2) volatility coupling.
    """
    rng = np.random.default_rng(seed)
    max_lag = 2
    n = T + max_lag

    D = np.cumsum(rng.standard_normal(n))
    X0 = np.zeros(n)
    X1 = np.zeros(n)
    X2 = np.cumsum(rng.standard_normal(n))
    e0 = rng.standard_normal(n)
    z1 = rng.standard_normal(n)
    for t in range(max_lag, n):
        X0[t] = coupling * (D[t - 1] - D[t - 2]) + 0.2 * X0[t - 1] + 0.4 * e0[t]
        sig = np.exp(0.5 * a * abs(D[t - 1] - D[t - 2]))
        X1[t] = X1[t - 1] + sig * z1[t]

    df = pd.DataFrame(
        {
            "D": D[max_lag:],
            "X0": X0[max_lag:],
            "X1": X1[max_lag:],
            "X2": X2[max_lag:],
        }
    )

    N = df.shape[1]
    G = np.zeros((N, N, max_lag + 1), dtype=np.int8)
    idx = {c: i for i, c in enumerate(df.columns)}
    G[idx["D"], idx["D"], 1] = 1
    G[idx["X0"], idx["X0"], 1] = 1
    G[idx["X1"], idx["X1"], 1] = 1
    G[idx["X2"], idx["X2"], 1] = 1
    for lag in (1, 2):  # both couplings use D[t-1] - D[t-2]
        G[idx["D"], idx["X0"], lag] = 1
        G[idx["D"], idx["X1"], lag] = 1

    return {
        "df": df,
        "ground_truth": G,
        "max_lag": max_lag,
        "weights": None,
        "name": "Mixed Increment+Volatility Process",
    }


PROCESS_DATASETS = {
    "proc_increment": proc_increment,
    "proc_volatility": proc_volatility,
    "proc_increment_wide": proc_increment_wide,
    "proc_mixed": proc_mixed,
}
