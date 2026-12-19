# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

import copy
import functools
import math
import numbers
import random
from contextlib import contextmanager
from typing import Callable, Dict, Optional, Tuple

import numpy as np
import pandas as pd

from .interventions import (  # noqa: F401  (re-exported)
    HARD_ASSIGNMENTS,
    INTERVENTION_TYPES,
    ancestor_graphs,
    canonical_interventions,
    simulate_intervention_blocks,
)
from .structural_causal_processes import (  # noqa: F401  (re-exported)
    _REGIME_IDX,
    NOISE_REGIMES,
    check_link_budget,
    check_stationarity,
    generate_structural_causal_process,
    simulate_scp_with_noise,
    simulate_scp_with_scale_edges,
    structural_causal_process,
)


def ex1_nl(seed=42, T=300):
    """Nonlinear 5-variable dataset with linear AR and squared terms.

    ``X0`` is an AR(2) process; ``X0`` drives ``X1`` (through ``X0**2`` at lag
    2), ``X2`` (linearly at lag 3) and ``X3`` (through ``X0**2`` at lag 2);
    ``X3`` and ``X4`` are AR(1) and drive each other linearly at lag 1. Noise
    is standard normal and there are no lag-0 links.

    Reference: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4196918/ (2014).

    Parameters
    ----------
    seed : int, default 42
        Seed of the noise.
    T : int, default 300
        Number of rows returned (the ``max_lag`` start-up rows are dropped).

    Returns
    -------
    dict
        ``"df"`` (DataFrame ``X0``..``X4``, shape ``(T, 5)``), ``"max_lag"``
        (3), ``"ground_truth"`` (int8 array ``[cause, effect, lag]``, lag
        ``0..max_lag``, 1 for every link, linear or squared),
        ``"weights_lin"`` (same shape: the coefficient of every link,
        including the squared ones, so it is not a linear model of the data),
        ``"weights_sq"`` (same shape: the coefficient of the ``x**2`` terms
        only, 0 elsewhere) and ``"name"``.
    """
    max_lag = 3
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((T + max_lag, 5))
    c = np.sqrt(2.0)

    for t in range(max_lag, T + max_lag):
        # X0 AR(2)
        x[t, 0] += 0.95 * c * x[t - 1, 0] - 0.9025 * x[t - 2, 0]

        # Nonlinear: X0^2 -> X1 (lag 2)
        x[t, 1] += 0.5 * x[t - 2, 0] ** 2.0

        # Linear: X0 -> X2 (lag 3)
        x[t, 2] += -0.4 * x[t - 3, 0]

        # Mixed: X3 AR(1), X0^2 (lag 2), X4 -> X3 (lag 1)
        x[t, 3] += (
            0.25 * c * x[t - 1, 3] - 0.50 * x[t - 2, 0] ** 2 + 0.25 * c * x[t - 1, 4]
        )

        # Linear: X4 AR(1), X3 -> X4 (lag 1)
        x[t, 4] += 0.25 * c * x[t - 1, 4] - 0.25 * c * x[t - 1, 3]

    var_names = [f"X{i}" for i in range(x.shape[1])]
    df_nl = pd.DataFrame(x[max_lag:], columns=var_names)

    d = len(var_names)
    L = max_lag

    # --- Adjacency and weights ---
    G = np.zeros(
        (d, d, L + 1), dtype=np.int8
    )  # 1 if a link exists (linear or nonlinear)
    W_lin = np.zeros((d, d, L + 1), dtype=float)  # linear and nonlinear coefficients
    W_sq = np.zeros((d, d, L + 1), dtype=float)  # squared-term coefficients (power=2)

    # X0 -> X0 (lag 1, 2) linear
    G[0, 0, 1] = 1
    W_lin[0, 0, 1] = 0.95 * c
    G[0, 0, 2] = 1
    W_lin[0, 0, 2] = -0.9025

    # X0^2 -> X1 (lag 2)
    G[0, 1, 2] = 1
    W_sq[0, 1, 2] = 0.5
    W_lin[0, 1, 2] = 0.5

    # X0 -> X2 (lag 3) linear
    G[0, 2, 3] = 1
    W_lin[0, 2, 3] = -0.4

    # X3 -> X3 (lag 1) linear
    G[3, 3, 1] = 1
    W_lin[3, 3, 1] = 0.25 * c

    # X0^2 -> X3 (lag 2)
    G[0, 3, 2] = 1
    W_sq[0, 3, 2] = -0.50
    W_lin[0, 3, 2] = -0.50

    # X4 -> X3 (lag 1) linear
    G[4, 3, 1] = 1
    W_lin[4, 3, 1] = 0.25 * c

    # X4 -> X4 (lag 1) linear
    G[4, 4, 1] = 1
    W_lin[4, 4, 1] = 0.25 * c

    # X3 -> X4 (lag 1) linear
    G[3, 4, 1] = 1
    W_lin[3, 4, 1] = -0.25 * c

    return {
        "df": df_nl,
        "max_lag": max_lag,
        "ground_truth": G,
        "weights_lin": W_lin,
        "weights_sq": W_sq,
        "name": "5-Node Nonlinear System",
    }


def ex1_nonstationary(seed=32, T=300, trend_strength=1.0):
    """Nonstationary time series with explicit time dependence (C node).

    5 variables with contemporaneous and lagged dependence, plus
    nonstationarity via t-squared and sin(t) terms. Designed to demonstrate
    CDNOTS's ability to discover the time node C and orient edges
    using nonstationarity information.

    Parameters
    ----------
    seed : int
        Random seed.
    T : int
        Number of time steps.
    trend_strength : float, optional
        Multiplier for nonstationarity terms. Default 1.0 reproduces the
        original system. Higher values (e.g. 3.0) make the trend dominate,
        causing more spurious edges without C.

    Notes
    -----
    Equations::

        X0 = 0.6*X0_{t-1} + 0.3*X1_{t-2} + s*3*(t^2/100000) + eps
        X1 = 0.8*X1_{t-1} + s*1.5*(t^2/100000) + eps
        X2 = 0.6*X2_{t-1} + s*sin(t/20) + eps
        X3 = 0.5*X3_{t-1} + 0.7*X2_{t-2} + eps
        X4 = 0.5*X4_{t-1} + 0.3*X3_{t-1} + eps

    where s = trend_strength.
    """
    s = trend_strength
    max_lag = 2
    rng = np.random.default_rng(seed)
    ts = rng.standard_normal((T + max_lag, 5))
    for i in range(max_lag, T + max_lag):
        ts[i, 0] += (
            0.6 * ts[i - 1, 0]
            + 0.3 * ts[i - 2, 1]
            + s * 3 * ((i - max_lag) ** 2 / 100000)
        )
        ts[i, 1] += 0.8 * ts[i - 1, 1] + s * 1.5 * ((i - max_lag) ** 2 / 100000)
        ts[i, 2] += 0.6 * ts[i - 1, 2] + s * np.sin((i - max_lag) / 20)
        ts[i, 3] += 0.5 * ts[i - 1, 3] + 0.7 * ts[i - 2, 2]
        ts[i, 4] += 0.5 * ts[i - 1, 4] + 0.3 * ts[i - 1, 3]

    df = pd.DataFrame(ts[max_lag:], columns=[f"X{i}" for i in range(5)])

    # Ground truth includes C node (index 5)
    d = 6  # 5 vars + C
    gt = np.zeros((d, d, max_lag + 1))
    gt[0, 0, 1] = 1  # X0,t-1 -> X0,t
    gt[1, 0, 2] = 1  # X1,t-2 -> X0,t
    gt[5, 0, 0] = 1  # C,t -> X0,t
    gt[1, 1, 1] = 1  # X1,t-1 -> X1,t
    gt[5, 1, 0] = 1  # C,t -> X1,t
    gt[2, 2, 1] = 1  # X2,t-1 -> X2,t
    gt[5, 2, 0] = 1  # C,t -> X2,t
    gt[3, 3, 1] = 1  # X3,t-1 -> X3,t
    gt[2, 3, 2] = 1  # X2,t-2 -> X3,t
    gt[4, 4, 1] = 1  # X4,t-1 -> X4,t
    gt[3, 4, 1] = 1  # X3,t-1 -> X4,t

    return {
        "df": df,
        "max_lag": max_lag,
        "ground_truth": gt,
        "var_names": df.columns.tolist() + ["C"],
        "include_C": True,
        "name": "5-Node Nonstationary System",
    }


def confounded_trends(seed=42, T=500, trend_strength=10.0):
    """7-variable system with shared quadratic trend causing spurious confounding.

    Five variables share a quadratic time trend driven by population growth.
    None of them cause each other -- the trend is an omitted confounder.
    Without conditioning on C, the algorithm links them via spurious edges.
    A C node with the matching ``linear+quad`` basis removes most of the
    spurious edges (see the multi-C nonstationarity notebook); Temp->Energy is
    the only genuine causal link.

    Parameters
    ----------
    seed : int
        Random seed.
    T : int
        Number of time steps.
    trend_strength : float, optional
        Amplitude of the shared quadratic trend.

    Notes
    -----
    Variables:

    - Chocolate : trend only (root) -- chocolate sales grow with population
    - IceCream  : trend only (root) -- ice cream sales grow with population
    - Sunburn   : trend + self-lag (root) -- sunburn cases grow with population
    - Airline   : trend only (root) -- air travel grows with population
    - Fuel      : trend + self-lag (root) -- fuel consumption grows with population
    - Temp      : self-lag only (root, no trend)
    - Energy    : Temp(t-2) + self-lag -- the only true causal link
    """
    max_lag = 2
    rng = np.random.default_rng(seed)
    d = 7
    ts = rng.standard_normal((T + max_lag, d)) * 0.3

    for i in range(max_lag, T + max_lag):
        t_norm = (i - max_lag) / T
        trend = trend_strength * t_norm**2

        ts[i, 0] += trend  # Chocolate
        ts[i, 1] += 0.9 * trend  # IceCream
        ts[i, 2] += 0.5 * ts[i - 1, 2] + 0.85 * trend  # Sunburn (trend + self-lag)

        ts[i, 3] += 0.8 * trend  # Airline
        ts[i, 4] += 0.6 * ts[i - 1, 4] + 0.75 * trend  # Fuel (trend + self-lag)

        ts[i, 5] += 0.5 * ts[i - 1, 5]  # Temp
        ts[i, 6] += 0.4 * ts[i - 1, 6] + 0.6 * ts[i - 2, 5]  # Energy

    names = ["Chocolate", "IceCream", "Sunburn", "Airline", "Fuel", "Temp", "Energy"]
    df = pd.DataFrame(ts[max_lag:], columns=names)

    gt = np.zeros((d, d, max_lag + 1))
    gt[2, 2, 1] = 1  # Sunburn self-lag
    gt[4, 4, 1] = 1  # Fuel self-lag
    gt[5, 5, 1] = 1  # Temp self-lag
    gt[5, 6, 2] = 1  # Temp(t-2) -> Energy  (only true causal link)
    gt[6, 6, 1] = 1  # Energy self-lag

    return {
        "df": df,
        "max_lag": max_lag,
        "ground_truth": gt,
        "var_names": names,
        "include_C": True,
        "name": "Confounded Trends (7-Node)",
    }


def ex2(seed=42, T=300):
    """Six-variable linear VAR(3) with Gaussian noise ("6-Node Linear VAR").

    Eleven lagged links (lags 1-3), including AR(1) self-links on X0, X3, X4
    and X5 and a feedback loop X3 <-> X4 at lag 1. No contemporaneous links.

    Parameters
    ----------
    seed : int, default 42
        Seed for ``numpy.random.default_rng``.
    T : int, default 300
        Number of returned samples (a 3-step burn-in is discarded).

    Returns
    -------
    dict
        Keys ``"df"`` (DataFrame (T, 6), columns ``X0``..``X5``),
        ``"max_lag"`` (3), ``"ground_truth"`` (binary ndarray (6, 6, 4),
        indexed ``[cause, effect, lag]``), ``"weights"`` (linear coefficients,
        same shape) and ``"name"``. There is no ``"var_names"`` key; use
        ``df.columns``.
    """
    max_lag = 3
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((T + max_lag, 6))
    c = np.sqrt(2.0)
    for t in range(max_lag, T + max_lag):
        x[t, 0] += 0.5 * c * x[t - 1, 0]  # X0,t-1 -> X0
        x[t, 1] += 0.5 * x[t - 2, 0]  # X0,t-2 -> X1
        x[t, 2] += -0.4 * x[t - 3, 0]  # X0,t-3 -> X2
        x[t, 3] += (
            0.25 * c * x[t - 1, 3] - 0.50 * x[t - 2, 0] + 0.45 * c * x[t - 1, 4]
        )  # X3,t-1 -> X3     X0,t-2 -> X3   X4,t-1 -> X3
        x[t, 4] += (
            0.25 * c * x[t - 1, 4] - 0.5 * c * x[t - 1, 3]
        )  # X4,t-1 -> X4    X3,t-1 -> X4
        x[t, 5] += (
            -0.1 * x[t - 1, 2] - 0.55 * x[t - 2, 4] + 0.65 * x[t - 1, 5]
        )  # X2,t-1 -> X5    X4,t-2 -> X5    X5,t-1 -> X5
    df_ex2 = pd.DataFrame(
        x[max_lag:], columns=["X" + str(i) for i in range(x.shape[1])]
    )

    gt = np.zeros((df_ex2.shape[1], df_ex2.shape[1], max_lag + 1))
    gt[0, 0, 1] = 1  # X0,t-1 -> X0,t
    gt[0, 1, 2] = 1  # X0,t-2 -> X1,t
    gt[0, 2, 3] = 1  # X0,t-3 -> X2,t
    gt[3, 3, 1] = 1  # X3,t-1 -> X3,t
    gt[0, 3, 2] = 1  # X0,t-2 -> X3,t
    gt[4, 3, 1] = 1  # X4,t-1 -> X3,t
    gt[4, 4, 1] = 1  # X4,t-1 -> X4,t
    gt[3, 4, 1] = 1  # X3,t-1 -> X4,t
    gt[5, 5, 1] = 1  # X5,t-1 -> X5,t
    gt[2, 5, 1] = 1  # X2,t-1 -> X5,t
    gt[4, 5, 2] = 1  # X4,t-2 -> X5,t

    d = 6
    c = np.sqrt(2.0)
    W = np.zeros((d, d, max_lag + 1), dtype=float)

    # From the equations:
    W[0, 0, 1] = 0.5 * c  # X0,t-1 -> X0,t
    W[0, 1, 2] = 0.5  # X0,t-2 -> X1,t
    W[0, 2, 3] = -0.4  # X0,t-3 -> X2,t

    W[3, 3, 1] = 0.25 * c  # X3,t-1 -> X3,t
    W[0, 3, 2] = -0.50  # X0,t-2 -> X3,t
    W[4, 3, 1] = 0.45 * c  # X4,t-1 -> X3,t

    W[4, 4, 1] = 0.25 * c  # X4,t-1 -> X4,t
    W[3, 4, 1] = -0.50 * c  # X3,t-1 -> X4,t

    W[5, 5, 1] = 0.65  # X5,t-1 -> X5,t
    W[2, 5, 1] = -0.10  # X2,t-1 -> X5,t
    W[4, 5, 2] = -0.55  # X4,t-2 -> X5,t

    return {
        "df": df_ex2,
        "max_lag": max_lag,
        "ground_truth": gt,
        "weights": W,
        "name": "6-Node Linear VAR",
    }


def ex3(seed=42, T=300):
    """Eleven-variable linear VAR(3) cascade ("Cascade Network (11-Node)").

    Variables are named after the protein-signalling network of Sachs et al.
    (Plcg, Pip3, Pip2, PKC, PKA, P38, Jnk, Raf, Mek, Erk, Akt), but the links
    are a synthetic lagged cascade, not the Sachs graph. Every variable has an
    AR(1) self-link; cross links are at lags 1-3 with Gaussian noise. No
    contemporaneous links.

    Parameters
    ----------
    seed : int, default 42
        Seed for ``numpy.random.default_rng``.
    T : int, default 300
        Number of returned samples (a 3-step burn-in is discarded).

    Returns
    -------
    dict
        Keys ``"df"`` (DataFrame (T, 11) with the names above),
        ``"max_lag"`` (3), ``"ground_truth"`` (binary int8 ndarray
        (11, 11, 4), indexed ``[cause, effect, lag]``), ``"weights"`` (linear
        coefficients, same shape) and ``"name"``. There is no ``"var_names"``
        key; use ``df.columns``.
    """
    rng = np.random.default_rng(seed)
    maxlag = 3
    x = rng.standard_normal((T + maxlag, 11))
    for t in range(maxlag, T + maxlag):
        x[t, 0] += 0.9 * x[t - 1, 0]  # Plcg
        x[t, 1] += 0.6 * x[t - 1, 1] + 0.5 * x[t - 2, 0]  # PIP3
        x[t, 2] += 0.4 * x[t - 1, 2] + 0.4 * x[t - 3, 0] + 0.3 * x[t - 1, 1]  # PIP2
        x[t, 3] += 0.25 * x[t - 1, 3]  # PKC
        x[t, 4] += 0.25 * x[t - 1, 4] - 0.25 * x[t - 1, 3]  # PKA
        x[t, 5] += 0.25 * x[t - 1, 5] + 0.50 * x[t - 2, 3] - 0.50 * x[t - 1, 4]  # P38
        x[t, 6] += 0.30 * x[t - 1, 6] - 0.25 * x[t - 3, 3] + 0.25 * x[t - 3, 4]  # Jnk
        x[t, 7] += 0.40 * x[t - 1, 7] + 0.35 * x[t - 1, 3] + 0.25 * x[t - 2, 4]  # Raf
        x[t, 8] += (
            0.50 * x[t - 1, 8]
            - 0.5 * x[t - 1, 3]
            + 0.25 * x[t - 1, 4]
            + 0.6 * x[t - 2, 7]
        )  # Mek
        x[t, 9] += 0.6 * x[t - 1, 9] + 0.45 * x[t - 1, 4] - 0.35 * x[t - 2, 8]  # Erk
        x[t, 10] += 0.7 * x[t - 1, 10] - 0.25 * x[t - 1, 4] + 0.25 * x[t - 2, 9]  # Akt
    var_names = [
        "Plcg",
        "Pip3",
        "Pip2",
        "PKC",
        "PKA",
        "P38",
        "Jnk",
        "Raf",
        "Mek",
        "Erk",
        "Akt",
    ]
    df_ex3 = pd.DataFrame(x[maxlag:], columns=var_names)

    d = len(var_names)

    # adjacency and weights: [cause, effect, lag], lag 0..maxlag
    G = np.zeros((d, d, maxlag + 1), dtype=np.int8)
    W = np.zeros((d, d, maxlag + 1), dtype=float)

    def link(cause, effect, lag, w):
        G[cause, effect, lag] = 1
        W[cause, effect, lag] = w

    # ---- edges from the equations ----
    # x[t,0]  += 0.9 * x[t-1,0]
    link(0, 0, 1, 0.9)

    # x[t,1]  += 0.6 * x[t-1,1] + 0.5 * x[t-2,0]
    link(1, 1, 1, 0.6)
    link(0, 1, 2, 0.5)

    # x[t,2]  += 0.4 * x[t-1,2] + 0.4 * x[t-3,0] + 0.3 * x[t-1,1]
    link(2, 2, 1, 0.4)
    link(0, 2, 3, 0.4)
    link(1, 2, 1, 0.3)

    # x[t,3]  += 0.25 * x[t-1,3]
    link(3, 3, 1, 0.25)

    # x[t,4]  += 0.25 * x[t-1,4] - 0.25 * x[t-1,3]
    link(4, 4, 1, 0.25)
    link(3, 4, 1, -0.25)

    # x[t,5]  += 0.25 * x[t-1,5] + 0.50 * x[t-2,3] - 0.50 * x[t-1,4]
    link(5, 5, 1, 0.25)
    link(3, 5, 2, 0.50)
    link(4, 5, 1, -0.50)

    # x[t,6]  += 0.30 * x[t-1,6] - 0.25 * x[t-3,3] + 0.25 * x[t-3,4]
    link(6, 6, 1, 0.30)
    link(3, 6, 3, -0.25)
    link(4, 6, 3, 0.25)

    # x[t,7]  += 0.40 * x[t-1,7] + 0.35 * x[t-1,3] + 0.25 * x[t-2,4]
    link(7, 7, 1, 0.40)
    link(3, 7, 1, 0.35)
    link(4, 7, 2, 0.25)

    # x[t,8]  += 0.50 * x[t-1,8] - 0.5 * x[t-1,3] + 0.25 * x[t-1,4] + 0.6 * x[t-2,7]
    link(8, 8, 1, 0.50)
    link(3, 8, 1, -0.50)
    link(4, 8, 1, 0.25)
    link(7, 8, 2, 0.60)

    # x[t,9]  += 0.6 * x[t-1,9] + 0.45 * x[t-1,4] - 0.35 * x[t-2,8]
    link(9, 9, 1, 0.60)
    link(4, 9, 1, 0.45)
    link(8, 9, 2, -0.35)

    # x[t,10] += 0.7 * x[t-1,10] - 0.25 * x[t-1,4] + 0.25 * x[t-2,9]
    link(10, 10, 1, 0.70)
    link(4, 10, 1, -0.25)
    link(9, 10, 2, 0.25)

    return {
        "df": df_ex3,
        "max_lag": maxlag,
        "ground_truth": G,
        "weights": W,
        "name": "Cascade Network (11-Node)",
    }


def tutorial_system(seed=7, T=500, trend=3.0):
    """Six-variable system used by the tutorial notebook.

    Sparse, stable and fully observed (no hidden common causes, no missing
    values, all continuous), with one of each feature the tutorial explains:
    autoregressive self-links, lagged cross-links, one contemporaneous link,
    one nonlinear link, one variable with a time trend (so the C node helps),
    and one linear lagged effect whose true size is known.

    Parameters
    ----------
    seed : int
        Random seed.
    T : int
        Number of time steps.
    trend : float
        Size of the linear trend in ``X4`` over the whole sample (0 removes it).

    Notes
    -----
    Equations, with independent standard-normal noise ``e`` per variable and
    ``s = t / T``::

        X0 = 0.5*X0_{t-1} + e
        X1 = 0.4*X1_{t-1} + 0.6*X0_{t-1} + e                 (planted effect)
        X2 = 0.5*X2_{t-1} + 0.5*X1_t + e                     (contemporaneous)
        X3 = 0.4*X3_{t-1} + 1.2*cos(X2_{t-2}) + e             (nonlinear)
        X4 = 0.5*X4_{t-1} + 0.4*X3_{t-1} + trend*s + e        (time trend)
        X5 = 0.4*X5_{t-1} + 0.5*X4_{t-1} - 0.4*X0_{t-2} + e

    Returns
    -------
    dict
        ``"df"`` (T rows, columns ``X0``-``X5``), ``"max_lag"`` (2),
        ``"ground_truth"`` (``(6, 6, 3)``, ``[cause, effect, lag]``, links among
        the six variables only), ``"weights"`` (same shape; linear coefficients,
        NaN for the nonlinear link), ``"c_targets"`` (the variables the time
        trend enters directly), ``"effect"`` (the planted effect:
        ``treatment``, ``outcome``, ``lag`` and its true ``value``, which is
        also the total effect of ``X0(t-1)`` on ``X1(t)``), ``"var_names"`` and
        ``"name"``.
    """
    max_lag = 2
    d = 6
    rng = np.random.default_rng(seed)
    burn = 100
    n = T + burn
    e = rng.standard_normal((n, d))
    x = np.zeros((n, d))
    for t in range(max_lag, n):
        s = max(t - burn, 0) / T
        x[t, 0] = 0.5 * x[t - 1, 0] + e[t, 0]
        x[t, 1] = 0.4 * x[t - 1, 1] + 0.6 * x[t - 1, 0] + e[t, 1]
        x[t, 2] = 0.5 * x[t - 1, 2] + 0.5 * x[t, 1] + e[t, 2]
        x[t, 3] = 0.4 * x[t - 1, 3] + 1.2 * np.cos(x[t - 2, 2]) + e[t, 3]
        x[t, 4] = 0.5 * x[t - 1, 4] + 0.4 * x[t - 1, 3] + trend * s + e[t, 4]
        x[t, 5] = 0.4 * x[t - 1, 5] + 0.5 * x[t - 1, 4] - 0.4 * x[t - 2, 0] + e[t, 5]
    var_names = [f"X{i}" for i in range(d)]
    df = pd.DataFrame(x[burn:], columns=var_names)

    G = np.zeros((d, d, max_lag + 1), dtype=np.int8)
    W = np.zeros((d, d, max_lag + 1), dtype=float)
    links = [
        (0, 0, 1, 0.5),
        (1, 1, 1, 0.4),
        (0, 1, 1, 0.6),
        (2, 2, 1, 0.5),
        (1, 2, 0, 0.5),
        (3, 3, 1, 0.4),
        (2, 3, 2, np.nan),  # 1.2 * cos(X2_{t-2})
        (4, 4, 1, 0.5),
        (3, 4, 1, 0.4),
        (5, 5, 1, 0.4),
        (4, 5, 1, 0.5),
        (0, 5, 2, -0.4),
    ]
    for i, j, lag, w in links:
        G[i, j, lag] = 1
        W[i, j, lag] = w

    return {
        "df": df,
        "max_lag": max_lag,
        "ground_truth": G,
        "weights": W,
        "c_targets": ["X4"] if trend else [],
        "effect": {"treatment": "X0", "outcome": "X1", "lag": 1, "value": 0.6},
        "var_names": var_names,
        "name": "Tutorial System (6-Node)",
    }


def henon_chain(seed=42, T=200, Q=0.5, M=5, bounded_start=False):
    """Coupled (Henon-style) chain with nearest-neighbor nonlinear coupling.

    Parameters
    ----------
    seed : int
        RNG seed.
    T : int
        Number of samples returned (after burn-in of max_lag).
    Q : float
        Coupling strength (as in the provided equations).
    M : int
        Number of variables in the chain.
    bounded_start : bool, default False
        False (default) starts from a standard-normal state, as earlier
        releases did, so output is unchanged for every seed; that start lies
        outside the map's basin for about 20% of seeds, and those runs diverge
        to -inf. True starts at U(-0.1, 0.1), inside the basin, and redraws the
        start (up to 100 times, then raises) if a value escapes past 1e6, so
        the data stays finite.

    Returns
    -------
    dict
        Dict with keys:

        - 'df': DataFrame of shape [T, M], columns 'X0'..'X{M-1}'
        - 'max_lag': int (=2)
        - 'ground_truth': ndarray [cause, effect, lag] with lag in [0..2];
          (1 marks an edge; includes nonlinear parents for lag 1,
          and self linear AR term at lag 2)
        - 'weights': None (nonlinear mixture, no single linear weight
          per edge)
    """
    max_lag = 2
    rng = np.random.default_rng(seed)

    def _simulate(x, check_escape):
        for t in range(max_lag, T + max_lag):
            for m in range(M):
                if m in (0, M - 1):
                    # boundaries: self-only nonlinear at lag 1 + linear AR at lag 2
                    x[t, m] = 1.4 - x[t - 1, m] ** 2 + 0.3 * x[t - 2, m]
                else:
                    # interior: nonlinear mix of neighbors + self at lag 1, plus
                    # linear AR at lag 2
                    mix = (
                        0.5
                        * Q
                        * (x[t - 1, m - 1] + x[t - 1, m + 1] + (1 - Q) * x[t - 1, m])
                    )
                    x[t, m] = 1.4 - mix**2 + 0.3 * x[t - 2, m]
                if check_escape and abs(x[t, m]) > 1e6:  # diverges to inf
                    return False
        return True

    if not bounded_start:
        # Legacy start: the whole array is drawn, as earlier releases did, so
        # the output is byte-identical for every seed (including the ~20% that
        # diverge to -inf).
        x = rng.standard_normal((T + max_lag, M))
        _simulate(x, check_escape=False)
    else:
        # The map is deterministic, so start near 0, inside the attractor's
        # basin, and redraw the start in the unlikely case it escapes.
        for _ in range(100):
            x = np.zeros((T + max_lag, M))
            x[:max_lag] = rng.uniform(-0.1, 0.1, size=(max_lag, M))
            if _simulate(x, check_escape=True):
                break
        else:
            raise RuntimeError(
                f"henon_chain diverged from 100 initial states "
                f"(seed={seed}, Q={Q}, M={M})"
            )

    var_names = [f"X{i}" for i in range(M)]
    df = pd.DataFrame(x[max_lag:], columns=var_names)

    # ---- Ground-truth adjacency: [cause, effect, lag], lag=0 is instantaneous (unused here) ----
    G = np.zeros((M, M, max_lag + 1), dtype=np.int8)

    # All nodes have linear self AR term at lag=2 (coefficient 0.3)
    for m in range(M):
        G[m, m, 2] = 1

    # Nonlinear parents at lag=1:
    # - boundaries: self at lag=1 (since x_{t-1,m}^2 term)
    # - interior: (m-1), m, (m+1) at lag=1 (since squared mix of those three)
    for m in range(M):
        if m == 0 or m == M - 1:
            G[m, m, 1] = 1
        else:
            G[m - 1, m, 1] = 1
            G[m, m, 1] = 1
            G[m + 1, m, 1] = 1

    return {
        "df": df,
        "max_lag": max_lag,
        "ground_truth": G,  # [cause, effect, lag]
        "weights": None,  # nonlinear mixture => no single linear weights
        "name": "Hénon Chain",
    }


from causalts.synthetic_data.mixed_datasets import (  # noqa: E402
    mixed_a,
    mixed_b,
    mixed_c,
)
from causalts.synthetic_data.weather_datasets import ercot_weather  # noqa: E402

DATASET_FUNCS = {
    "ex2": ex2,
    "ex3": ex3,
    "ex1": ex1_nl,
    "ex1_nonstationary": ex1_nonstationary,
    "tutorial": tutorial_system,
    "confounded_trends": confounded_trends,
    "henon": henon_chain,
    "ercot_weather": ercot_weather,
    "mixed_a": mixed_a,
    "mixed_b": mixed_b,
    "mixed_c": mixed_c,
}


def load_dataset(name, **kwargs):
    """Generate a named synthetic dataset.

    Parameters
    ----------
    name : str
        One of ``"ex1"`` (:func:`ex1_nl`), ``"ex2"`` (:func:`ex2`), ``"ex3"``
        (:func:`ex3`), ``"henon"`` (:func:`henon_chain`), ``"lorenz96"``
        (:func:`lorenz96`), ``"ex1_nonstationary"`` (:func:`ex1_nonstationary`),
        ``"confounded_trends"`` (:func:`confounded_trends`), ``"tutorial"``
        (:func:`tutorial_system`), ``"ercot_weather"``
        (:func:`~causalts.synthetic_data.weather_datasets.ercot_weather`),
        ``"mixed_a"``, ``"mixed_b"``, ``"mixed_c"``
        (:mod:`~causalts.synthetic_data.mixed_datasets`), or
        ``"scale_free"``, ``"scale_free_dense"``, ``"erdos_renyi"``,
        ``"erdos_renyi_dense"``, ``"small_world"``, ``"small_world_dense"``
        (:func:`topology_scp` presets).
    **kwargs
        Forwarded to the generator, e.g. ``seed`` and ``T``.

    Returns
    -------
    dict
        The generator's bundle. Every bundle has ``"df"``, ``"max_lag"`` and
        ``"ground_truth"`` (``[cause, effect, lag]``). Coefficients are in
        ``"weights"`` (``None`` for ``henon``, ``lorenz96`` and the topology
        presets), except ``ex1`` (which has ``"weights_lin"`` and
        ``"weights_sq"``) and ``ex1_nonstationary``, ``confounded_trends`` and
        ``mixed_*`` (which omit ``"weights"``). ``"name"`` is omitted on
        ``mixed_*`` and the topology presets. ``"var_names"`` is present for
        ``ex1_nonstationary`` (which includes ``"C"`` to match its ``(d+1)``
        ground truth and sets ``"include_C": True``), ``confounded_trends``
        (also ``"include_C": True``), ``ercot_weather`` and the topology presets
        (which also add ``"meta"``); ``mixed_*`` include ``"discrete_cols"``.
        Use ``bundle["df"].columns`` for data-frame column names in general.

    Raises
    ------
    ValueError
        If ``name`` is not a registered dataset.
    """
    if name not in DATASET_FUNCS:
        raise ValueError(
            f"Unknown dataset {name!r}. Available: {sorted(DATASET_FUNCS)}"
        )
    return DATASET_FUNCS[name](**kwargs)


# ---- safe nonlinearities (avoid overflow/NaNs) ----
def lin(x):
    return x


def nl1(x):
    # x + 0.5 x^2 with clipping so large magnitudes don't blow up
    z = np.clip(x, -50.0, 50.0)
    return z + 0.5 * (z * z)


def nl2(x):
    # x + sin(0.1 x) with wide clip for safety
    z = np.clip(x, -1e6, 1e6)
    return z + np.sin(0.1 * z)


def nl_sq(x):
    """Pure quadratic (no linear component)."""
    return np.clip(x**2, -50, 50)


def nl_abs(x):
    """Absolute value."""
    return np.abs(x)


def nl_sin(x):
    """Pure sinusoidal."""
    return np.sin(x)


DEFAULT_FUNC_MAP = {
    "lin": lin,
    "nl1": nl1,
    "nl2": nl2,
    "nl_sq": nl_sq,
    "nl_abs": nl_abs,
    "nl_sin": nl_sin,
}
DEFAULT_FUNC_NAMES = ("lin", "lin", "nl1", "nl2")  # names passed to the generator
NL_FUNC_NAMES = (
    "nl_sq",
    "nl_abs",
    "nl_sin",
    "nl_sq",
)  # purely nonlinear (no linear component)


def make_mlp_func(
    rng, hidden: int = 8, w1_scale: float = 1.5, out_target_std: float = 1.0
):
    """Return a randomly-initialized 1-hidden-layer tanh MLP scalar mechanism f: R -> R.

    f(x) = scale * ( tanh(W1 * x + b1) . W2 ),  W1,b1,W2 ~ N(0, .)

    A random function class, as opposed to a random *choice* from the fixed
    analytic pool in :data:`DEFAULT_FUNC_MAP` (``x+0.5x^2``, ``sin``, ``abs``,
    ...): every edge gets its own mechanism, so a method cannot do well by
    happening to suit one of five shapes.

    Two properties make this usable as a generator. ``tanh`` is bounded, so the
    output is bounded by ``||W2||_1`` whatever the input magnitude and a
    mechanism cannot drive explosive dynamics -- magnitude stays controlled
    without imposing stationarity, which a linear spectral-radius test cannot
    check here anyway. And the output is centred and normalised to unit
    standard deviation on standard-normal input, so the per-edge coefficient
    keeps the scale it was drawn to have and signal strength stays comparable to
    the linear generators.

    The centring is not cosmetic. Scaling without it left 63% of draws with
    ``|E[f]| > 0.5`` and a tail out to 14.6: a constant that large does not
    create an edge, but it shifts the child process, moves the input support of
    every downstream nonlinearity, and pushes clipped mechanisms onto their
    plateau -- which is how a true edge ends up carrying no signal at all.
    """
    W1 = rng.normal(0.0, w1_scale, size=hidden)
    b1 = rng.normal(0.0, 1.0, size=hidden)
    W2 = rng.normal(0.0, 1.0, size=hidden)
    # normalize output std to out_target_std on N(0,1) input
    probe = rng.normal(0.0, 1.0, size=4096)
    raw = np.tanh(probe[:, None] * W1 + b1) @ W2
    scale = out_target_std / (raw.std() + 1e-8)
    centre = float(raw.mean())

    def f(x):
        xa = np.atleast_1d(np.asarray(x, dtype=float))
        out = scale * ((np.tanh(xa[:, None] * W1 + b1) @ W2) - centre)
        return float(out[0]) if np.ndim(x) == 0 else out.reshape(np.shape(x))

    f.params = {
        "kind": "mlp",
        "W1": W1,
        "b1": b1,
        "W2": W2,
        "scale": scale,
        "centre": centre,
    }
    return f


def _check_dependency_funcs(names, func_map) -> Tuple[str, ...]:
    """Return ``names`` as a tuple, or raise ValueError if any is not in ``func_map``.

    Names are drawn at random per link, so an unknown one would otherwise
    fail later (or not at all) depending on the seed.
    """
    names = tuple(names)
    valid = ", ".join(func_map)
    if not names:
        raise ValueError(f"dependency_funcs is empty; choose from {valid}")
    for name in names:
        if name not in func_map:
            raise ValueError(f"unknown function {name!r}; choose from {valid}")
    return names


class SCPGraphGenerator:
    """
    Generate ONE structural causal process (SCP): data, links, and ground-truth adjacency.

    Build the generator once, then call :meth:`sample` with a seed. ``sample``
    returns a dict:

      - df            : DataFrame [T, n_vars]
      - max_lag       : int
      - links         : raw links dict (from generator)
      - noises        : noise spec (from generator)
      - ground_truth  : ndarray [cause, effect, lag], lag in [0..max_lag]
      - var_names     : list of 'X0'..'X{n_vars-1}'
      - name          : str
      - meta          : dict (n_links, funcs_count, attempt, seed_used,
        deterministic, density)
      - weights       : None  (kept for interface compatibility; edges can be nonlinear)

    Parameters
    ----------
    n_vars : int
        Number of variables.
    max_lag : int, default 5
        Maximum lag of a link.
    auto_range : tuple of float, default (0.30, 0.79)
        Range of the self-loop (autoregressive) coefficients, sampled on a grid
        of spacing ``step``, both ends included.
    dep_pos_range, dep_neg_range : tuple of float, default (0.40, 0.89) and (-0.40, -0.89)
        Ranges of the positive and negative cross-link coefficients.
    step : float, default 0.01
        Grid spacing of the coefficient pools.
    dependency_funcs : tuple of str, default ("lin", "lin", "nl1", "nl2")
        Mechanism names a cross link draws from (repeat a name to weight it);
        each must be a key of ``func_map``.
    func_map : dict, optional
        Name -> callable used to simulate the mechanisms (default: the shipped
        ``DEFAULT_FUNC_MAP``).
    enforce_stationary : bool, default True
        Reject (sparse) or rescale (dense) a draw whose linear spectral radius
        is at least 1, and rescale every draw to at most
        ``max_spectral_radius``.
    max_spectral_radius : float, default 0.85
        Target spectral radius of the linear part.
    max_std_ratio : float, default 20.0
        Reject a draw if the largest column standard deviation exceeds this
        multiple of the smallest.
    density : {"sparse", "dense"}, default "sparse"
        ``"dense"`` draws about 2-3.5 links per variable (instead of about
        one to two) with weaker coefficients and a lower spectral radius:
        ``auto_range`` (0.15, 0.50), ``dep_pos_range`` (0.15, 0.45),
        ``dep_neg_range`` (-0.45, -0.15) and ``max_spectral_radius`` 0.70.
        Each of these four replaces the sparse default only when the argument
        is left at that default: an argument passed explicitly but equal to
        the sparse default (e.g. ``auto_range=(0.30, 0.79)``) is also replaced,
        because the two cases cannot be told apart.
    """

    # Default coefficient ranges (used to detect caller overrides in dense mode)
    _DEFAULT_AUTO_RANGE = (0.30, 0.79)
    _DEFAULT_DEP_POS_RANGE = (0.40, 0.89)
    _DEFAULT_DEP_NEG_RANGE = (-0.40, -0.89)
    _DEFAULT_MAX_SPECTRAL_RADIUS = 0.85

    def __init__(
        self,
        n_vars: int,
        max_lag: int = 5,
        # coefficient pools (defaults mirror your script)
        auto_range: Tuple[float, float] = _DEFAULT_AUTO_RANGE,
        dep_pos_range: Tuple[float, float] = _DEFAULT_DEP_POS_RANGE,
        dep_neg_range: Tuple[float, float] = _DEFAULT_DEP_NEG_RANGE,
        step: float = 0.01,
        dependency_funcs: Tuple[
            str, ...
        ] = DEFAULT_FUNC_NAMES,  # names the generator expects
        func_map: Optional[Dict[str, Callable]] = None,  # callables for simulation
        enforce_stationary: bool = True,
        max_spectral_radius: float = _DEFAULT_MAX_SPECTRAL_RADIUS,
        max_std_ratio: float = 20.0,  # reject if max(std)/min(std) exceeds this
        density: str = "sparse",  # "sparse" (default) or "dense"
    ):
        if density not in ("sparse", "dense"):
            raise ValueError(f"density must be 'sparse' or 'dense', got {density!r}")

        self.n_vars = int(n_vars)
        self.max_lag = int(max_lag)
        self.density = density
        self.step = float(step)
        self.func_map = func_map if func_map is not None else DEFAULT_FUNC_MAP
        self.dependency_funcs = _check_dependency_funcs(dependency_funcs, self.func_map)
        self.enforce_stationary = bool(enforce_stationary)
        self.max_std_ratio = float(max_std_ratio)

        # In dense mode, override defaults only if caller hasn't explicitly set them
        if density == "dense":
            self.auto_range = (
                auto_range if auto_range != self._DEFAULT_AUTO_RANGE else (0.15, 0.50)
            )
            self.dep_pos_range = (
                dep_pos_range
                if dep_pos_range != self._DEFAULT_DEP_POS_RANGE
                else (0.15, 0.45)
            )
            self.dep_neg_range = (
                dep_neg_range
                if dep_neg_range != self._DEFAULT_DEP_NEG_RANGE
                else (-0.45, -0.15)
            )
            self.max_spectral_radius = (
                max_spectral_radius
                if max_spectral_radius != self._DEFAULT_MAX_SPECTRAL_RADIUS
                else 0.70
            )
        else:
            self.auto_range = auto_range
            self.dep_pos_range = dep_pos_range
            self.dep_neg_range = dep_neg_range
            self.max_spectral_radius = float(max_spectral_radius)

    # ---------- public API ----------
    def sample(
        self,
        seed: int,
        T: int = 3000,
        n_links: Optional[int] = None,
        max_tries: int = 200,
    ):
        """Draw one SCP and simulate it.

        Draws the links (graph, coefficients and mechanisms) from ``seed``,
        then simulates ``T`` rows. A draw that fails the stationarity checks
        (see the class parameters) is redrawn with the next attempt's seeds,
        so the same ``seed`` always returns the same bundle.

        Parameters
        ----------
        seed : int
            Random seed for the links, the noise and the simulation.
        T : int, default 3000
            Number of rows to simulate.
        n_links : int, optional
            Number of cross links. By default it is drawn from ``seed``
            within bounds that grow with ``n_vars`` (sparse or dense, per
            ``density``).
        max_tries : int, default 200
            Number of draws to try before giving up.

        Returns
        -------
        dict
            The bundle described in the class docstring.

        Raises
        ------
        RuntimeError
            If no draw is accepted within ``max_tries`` attempts.
        """
        rng = np.random.default_rng(seed)

        auto_coeffs = self._arange_inclusive(*self.auto_range, self.step).tolist()
        pos = self._arange_inclusive(*self.dep_pos_range, self.step).tolist()
        neg = self._arange_inclusive(*self.dep_neg_range, self.step).tolist()
        dependency_coeffs = pos + neg
        rng.shuffle(dependency_coeffs)

        if n_links is None:
            if self.density == "dense":
                lb, ub = self._default_links_bounds_dense(self.n_vars)
            else:
                lb, ub = self._default_links_bounds(self.n_vars)
            n_links = int(rng.integers(lb, ub + 1))

        attempt = 0
        target_sr = self.max_spectral_radius
        while attempt < max_tries:
            gen_seed = int((seed * 1009 + attempt) & 0xFFFFFFFF)
            noise_seed = int((seed * 9176 + attempt) & 0xFFFFFFFF)
            sim_seed = int((seed * 9176 + attempt) & 0xFFFFFFFF)

            # deterministic generator
            with self._seed_scope(gen_seed):
                links, noises = generate_structural_causal_process(
                    N=self.n_vars,
                    L=n_links,
                    max_lag=self.max_lag,
                    dependency_funcs=list(self.dependency_funcs),
                    auto_coeffs=auto_coeffs,
                    dependency_coeffs=dependency_coeffs,
                    seed=gen_seed,
                    noise_seed=noise_seed,
                )

            if self.enforce_stationary:
                sr = self._spectral_radius(links)
                if sr >= 1.0:
                    if self.density == "dense":
                        # Rescue rescaling: pull sr down instead of rejecting
                        links = self._rescale_links(links, 0.6 / sr)
                    else:
                        attempt += 1
                        continue
                # Rescale coefficients to target spectral radius
                if sr > target_sr:
                    links = self._rescale_links(links, target_sr / sr)

            # deterministic simulator (seed passed + global RNG scoped)
            with self._seed_scope(sim_seed):
                data, nonstat = structural_causal_process(
                    links, T=T, noises=noises, func_map=self.func_map, seed=sim_seed
                )
            if not nonstat:
                # Check std ratio to reject wild variance from nonlinear amplification
                stds = np.std(data, axis=0)
                std_ratio = stds.max() / (stds.min() + 1e-10)
                if std_ratio <= self.max_std_ratio:
                    break
                # Progressively tighten spectral radius to dampen nonlinear cascades
                target_sr = max(0.3, target_sr * 0.97)
            attempt += 1

        if attempt >= max_tries:
            raise RuntimeError(
                "Failed to generate a stationary process in max_tries attempts."
            )

        var_names = [f"X{i}" for i in range(self.n_vars)]
        df = pd.DataFrame(data, columns=var_names)
        gt = self._links_to_gt(links, self.n_vars, self.max_lag)
        funcs_count = self._func_usage(links)

        return {
            "df": df,
            "max_lag": self.max_lag,
            "links": links,
            "noises": noises,
            "ground_truth": gt,
            "var_names": var_names,
            "name": f"SCP Random Graph (d={self.n_vars})",
            "meta": {
                "n_links": int(n_links),
                "funcs_count": funcs_count,
                "attempt": attempt,
                "seed_used": int(seed),
                "deterministic": True,
                "density": self.density,
            },
            "weights": None,
        }

    # ---------- helpers ----------
    @contextmanager
    def _seed_scope(self, seed: int):
        """Temporarily set NumPy and Python RNG states; restore afterward."""
        # Save current states
        py_state = random.getstate()
        try:
            np_state = np.random.get_state()  # works for NumPy ≤/≥ 2 via legacy API
        except Exception:
            np_state = None

        # Set seeds (mask to 32-bit for safety)
        s = int(seed) & 0xFFFFFFFF
        random.seed(s)
        try:
            np.random.seed(s)
        except Exception:
            pass  # very old/odd NumPy—safe to ignore

        try:
            yield  # run the seeded code block
        finally:
            # Restore previous states
            random.setstate(py_state)
            if np_state is not None:
                try:
                    np.random.set_state(np_state)
                except Exception:
                    pass

    @staticmethod
    def _arange_inclusive(a: float, b: float, step: float) -> np.ndarray:
        if step <= 0:
            raise ValueError("step must be > 0")
        if a <= b:
            n = int(round((b - a) / step)) + 1
            vals = a + step * np.arange(n)
        else:
            n = int(round((a - b) / step)) + 1
            vals = a - step * np.arange(n)
        return np.round(vals, 6)

    @staticmethod
    def _rescale_links(links, scale: float):
        """Multiply all coefficients by scale, preserving graph structure."""
        new_links = {}
        for j, edges in links.items():
            new_links[j] = [
                (link_props[0], link_props[1] * scale, link_props[2])
                for link_props in edges
            ]
        return new_links

    @staticmethod
    def _spectral_radius(links) -> float:
        """Compute spectral radius of the companion VAR matrix."""
        N = len(links)
        max_lag = 0
        for j in range(N):
            for link_props in links[j]:
                _, lag = link_props[0]
                max_lag = max(max_lag, abs(lag))
        if max_lag == 0:
            return 0.0
        graph = np.zeros((N, N, max_lag))
        for j in range(N):
            for link_props in links[j]:
                var, lag = link_props[0]
                coeff = link_props[1]
                if abs(lag) > 0:
                    graph[j, var, abs(lag) - 1] = coeff
        stabmat = np.zeros((N * max_lag, N * max_lag))
        for idx in range(max_lag):
            i = idx * N
            stabmat[:N, i : i + N] = graph[:, :, idx]
            if idx < max_lag - 1:
                stabmat[i + N : i + 2 * N, i : i + N] = np.identity(N)
        return float(np.max(np.abs(np.linalg.eig(stabmat)[0])))

    @staticmethod
    def _default_links_bounds(n_vars: int) -> Tuple[int, int]:
        # Original heuristic, capped to keep large networks in sparse regime
        if n_vars < 2:
            # A single variable has no pair to link: draw zero cross links,
            # not one, which the link-budget check rejects.
            return 0, 0
        lb = int(n_vars - 1.9 - 0.009 * (n_vars**2))
        ub = int(np.round(2.25 * n_vars - 4))
        lb = max(lb, 1)
        # For d>=20, cap at d + 5*sqrt(d) to avoid nonlinear cascade blowup
        sparse_cap = int(n_vars + 4 * np.sqrt(n_vars))
        ub = min(ub, sparse_cap)
        ub = max(ub, lb)
        return lb, ub

    @staticmethod
    def _default_links_bounds_dense(n_vars: int) -> Tuple[int, int]:
        """Link bounds for dense mode: ~3-5 edges per variable."""
        lb = int(2.0 * n_vars)
        ub = int(3.5 * n_vars)
        # Can't exceed total directed pairs (excluding self-loops which are AR)
        max_pairs = n_vars * (n_vars - 1) // 2
        ub = min(ub, max_pairs)
        lb = min(lb, ub)
        lb = max(lb, min(1, ub))  # 0 when there is no pair (n_vars=1)
        return lb, ub

    # ---- robust parsing for your link shape: ((cause, -lag), coef, func) ----
    @staticmethod
    def _num_from_any(x):
        """int from int/float/np types or strings like 'X3'/'3'."""
        if isinstance(x, (int, np.integer, float, np.floating)):
            return int(x)
        if isinstance(x, str):
            import re

            m = re.search(r"-?\d+", x)
            if m:
                return int(m.group(0))
        return None

    def _links_to_gt(self, links: dict, n_vars: int, max_lag: int) -> np.ndarray:
        """
        Convert 'links' to binary adjacency G[cause, effect, lag] with lag in [0..max_lag].
        Accepts entries like: [ ((cause, -lag), coef, func), ... ].
        (No unconditional skipping of index 0; add only when parsing succeeds.)
        """
        G = np.zeros((n_vars, n_vars, max_lag + 1), dtype=np.int8)

        for e_key, lst in links.items():
            e = self._num_from_any(e_key)
            if e is None or not (0 <= e < n_vars):
                continue

            for entry in lst:
                # Expect tuple/list with ((cause, -lag), coef, func)
                if not (isinstance(entry, (list, tuple)) and len(entry) >= 3):
                    continue
                pair, coef, func = entry[0], entry[1], entry[2]  # noqa: F841
                if not (isinstance(pair, (list, tuple)) and len(pair) >= 2):
                    continue

                c = self._num_from_any(pair[0])
                neg_lag = self._num_from_any(pair[1])
                if c is None or neg_lag is None:
                    continue

                lag = -int(neg_lag)  # convert negative lag to positive index
                if 0 <= c < n_vars and 0 <= e < n_vars and 0 <= lag <= max_lag:
                    G[c, e, lag] = 1

        return G

    def _func_usage(self, links: dict) -> Dict[str, int]:
        from collections import Counter

        names = []
        for _, lst in links.items():
            for entry in lst:
                if isinstance(entry, (list, tuple)) and len(entry) >= 3:
                    fn = entry[2]
                    if isinstance(fn, (str, np.str_)):
                        names.append(str(fn))
        return dict(Counter(names))


def make_threshold_func(rng, out_target_std: float = 1.0):
    """Return a random two-regime (TAR-style) scalar mechanism ``f: R -> R``.

    ``f(x) = s * (a*(x-c) if x <= c else b*(x-c))`` -- a kink at a random
    threshold with a different slope either side.

    Every other mechanism in this module is smooth: ``tanh``, ``x^2``, ``sin``
    and the MLP all have continuous derivatives, and ``|x|`` is the sole
    exception. Real transmission is often regime-dependent instead -- an effect
    that switches on past a level, or moves further on the way down than on the
    way up. A kink also stresses bandwidth selection differently from a smooth
    curve, which is the point of having it alongside the others.

    Normalised to ``out_target_std`` on standard-normal input, like
    :func:`make_mlp_func`, so per-edge coefficients keep their intended scale --
    but never past unit gain, and mean-centred on the probe. Both matter because
    this family is the only *unbounded* one: ``tanh`` and the clipped spline
    saturate, whereas a kink keeps growing linearly. Stationarity here is
    guarded on a linear surrogate, so a mechanism with asymptotic slope > 1
    inflates the realised spectral radius above the target and diverges -- a
    lopsided draw such as ``a=0.1, b=1.5`` has std close to 1 yet gain 1.4, and
    that combination blew up every noise regime it was paired with. The
    uncentred version additionally injected a constant drift through every such
    edge.

    The cap is an EMPIRICAL stabilisation, not a proof. ``|f'| <= 1`` does not
    give ``rho(J(x)) <= rho(A)``: the surrogate uses the signed coefficients,
    and letting each derivative vary in sign and magnitude can destroy signed
    cancellation, so the spectral radius is not entrywise monotone. Measured
    counterexamples exist -- a dense 6-node lag-1 threshold draw with surrogate
    radius 0.60 reached a local Jacobian radius of 1.04 on 1% of its
    trajectory, while still staying bounded over 20000 steps. A genuine global
    guarantee would need an absolute-coefficient companion bound, an induced-
    norm contraction, or a joint-spectral-radius condition over the slope
    modes; none of those is implemented. What is claimed here is only that the
    cap removes the divergences this family otherwise produces.
    """
    probe = rng.normal(0.0, 1.0, size=4096)
    # Redraw until the mechanism both differs from a line and carries signal
    # once the gain cap is applied. Without the floor the cap can leave an edge
    # with output std ~0.07 on standard-normal input -- present in the ground
    # truth, invisible in the data, and so an automatic false negative for every
    # test scored against it.
    c = a = b = None
    for _ in range(500):
        c = float(rng.normal(0.0, 0.7))
        a = float(rng.uniform(-1.5, 1.5))
        b = float(rng.uniform(-1.5, 1.5))
        if abs(a - b) < 0.8:
            continue
        raw = np.where(probe <= c, a * (probe - c), b * (probe - c))
        scale = min(out_target_std / (raw.std() + 1e-8), 1.0 / max(abs(a), abs(b)))
        if scale * raw.std() >= 0.45 * out_target_std:
            break
    else:  # pragma: no cover -- probability is negligible, but the advertised
        # output floor has to be a guarantee rather than an expectation.
        c, a, b = 0.0, -1.0, 1.0
        raw = np.where(probe <= c, a * (probe - c), b * (probe - c))
        scale = min(out_target_std / (raw.std() + 1e-8), 1.0)
    offset = float(scale * raw.mean())

    def f(x):
        xa = np.atleast_1d(np.asarray(x, dtype=float))
        out = scale * np.where(xa <= c, a * (xa - c), b * (xa - c)) - offset
        return float(out[0]) if np.ndim(x) == 0 else out.reshape(np.shape(x))

    f.params = {
        "kind": "threshold",
        "c": c,
        "a": a,
        "b": b,
        "scale": scale,
        "offset": offset,
    }
    return f


def make_spline_func(
    rng,
    grid: int = 8,
    order: int = 3,
    span: float = 4.0,
    out_target_std: float = 1.0,
):
    """Return a random B-spline scalar mechanism ``f: R -> R``.

    The edge-function construction from Kolmogorov-Arnold Networks (Liu et al.,
    `arXiv:2404.19756 <https://arxiv.org/abs/2404.19756>`_), used here as a data
    generator rather than a model: a cubic B-spline on a uniform grid with
    coefficients drawn i.i.d. normal.

    This exists because :func:`make_mlp_func` cannot be made hard. A sum of
    ``tanh`` units is globally smooth, so it saturates around linear
    ``R^2 = 0.78`` whatever the width or input scale, and a degree-5 polynomial
    recovers 97% of it -- it is a low-order polynomial wearing a network's
    clothes. B-spline bases are *local*, so ``grid`` is a genuine difficulty
    dial: median linear ``R^2`` runs 0.42 / 0.32 / 0.21 / 0.10 / 0.06 at
    ``grid`` 3 / 5 / 8 / 12 / 20, essentially every draw is non-monotone, and by
    ``grid=12`` a quintic explains only half the variance.

    Inputs are clipped to ``[-span, span]``, which bounds the output the way
    ``tanh`` does and keeps the process stable. Note that ``span=4`` covers
    standard-normal input but not the tails of ``student_t`` (or of the
    variance-modulating regimes), where the clip becomes a visible plateau.
    """
    from scipy.interpolate import BSpline

    lo, hi = -float(span), float(span)
    knots = np.concatenate([[lo] * order, np.linspace(lo, hi, grid + 1), [hi] * order])
    coeffs = rng.normal(0.0, 1.0, size=len(knots) - order - 1)
    spline = BSpline(knots, coeffs, order, extrapolate=False)

    probe = rng.normal(0.0, 1.0, size=4096)
    raw = np.nan_to_num(spline(np.clip(probe, lo, hi)))
    centre = raw.mean()
    scale = out_target_std / (raw.std() + 1e-8)

    def f(x):
        xa = np.atleast_1d(np.asarray(x, dtype=float))
        out = scale * (np.nan_to_num(spline(np.clip(xa, lo, hi))) - centre)
        return float(out[0]) if np.ndim(x) == 0 else out.reshape(np.shape(x))

    f.params = {
        "kind": "spline",
        "knots": knots,
        "coeffs": coeffs,
        "order": order,
        "lo": lo,
        "hi": hi,
        "centre": float(centre),
        "scale": float(scale),
    }
    return f


def generate_mlp_scp(
    n_vars: int,
    T: int,
    seed: int,
    max_lag: int = 5,
    hidden: int = 8,
    contemp_fraction: float = 0.0,
    n_links: Optional[int] = None,
    max_tries: int = 50,
    max_mean_ratio: float = 30.0,
):
    """Generate an SCP whose CROSS-edge mechanisms are distinct random 1-hidden-layer
    tanh MLPs (self-loops kept linear as a stable AR backbone).

    Reuses :class:`SCPGraphGenerator`'s structure generator -- same graph
    distribution, coefficient pools and link-count logic -- so results are
    comparable with the analytic-mechanism datasets, and swaps only the
    mechanism family.

    The stationarity acceptance test is replaced by a magnitude-only one: a
    sample is accepted iff it is finite and every variable satisfies
    ``max(|x|)/mean(|x|) <= max_mean_ratio``. A spectral radius is not defined
    for an MLP mechanism, so the linear guard would silently pass everything;
    non-stationary drift is deliberately allowed and only blow-ups rejected.
    Bounded MLP outputs make acceptance the common case.

    Parameters
    ----------
    n_vars : int
        Number of variables.
    T : int
        Number of rows to simulate.
    seed : int
        Random seed for the graph, coefficients, MLPs, noise and simulation.
    max_lag : int, default 5
        Maximum lag of a link.
    hidden : int, default 8
        Hidden units of each cross-edge MLP (see :func:`make_mlp_func`).
    contemp_fraction : float, default 0.0
        Fraction of the links that are contemporaneous (lag 0).
    n_links : int, optional
        Number of cross links. By default it is drawn from ``seed`` within
        :class:`SCPGraphGenerator`'s sparse bounds.
    max_tries : int, default 50
        Number of draws to try before raising ``RuntimeError``.
    max_mean_ratio : float, default 30.0
        Accept a draw only if every variable has
        ``max(|x|) / mean(|x|) <= max_mean_ratio``.

    Returns
    -------
    dict
        The same bundle shape as :meth:`SCPGraphGenerator.sample`, with
        ``noises=None`` and MLP details in ``meta``.
        As in :func:`generate_scp`, ``meta["n_links"]`` is the requested
        (or drawn) number of cross links, ``meta["n_links_requested"]``
        the ``n_links`` argument (``None`` when drawn) and
        ``meta["n_cross_edges_realised"]`` the realised number. No drawn
        coefficient is zero, so all three agree when ``n_links`` is given.
    """
    n_links_arg = None if n_links is None else int(n_links)
    rng = np.random.default_rng(seed)
    _g = SCPGraphGenerator(
        n_vars=n_vars, max_lag=max_lag
    )  # reuse ranges + _links_to_gt
    auto = _g._arange_inclusive(*_g.auto_range, _g.step).tolist()
    pos = _g._arange_inclusive(*_g.dep_pos_range, _g.step).tolist()
    neg = _g._arange_inclusive(*_g.dep_neg_range, _g.step).tolist()
    dep = pos + neg
    if n_links is None:
        lb, ub = _g._default_links_bounds(n_vars)
        n_links = int(rng.integers(lb, ub + 1))

    for attempt in range(max_tries):
        gseed = int((seed * 1009 + attempt) & 0xFFFFFFFF)
        nseed = int((seed * 9176 + attempt) & 0xFFFFFFFF)
        sseed = int((seed * 7331 + attempt) & 0xFFFFFFFF)

        links, noises = generate_structural_causal_process(
            N=n_vars,
            L=n_links,
            max_lag=max_lag,
            dependency_funcs=["lin"],  # placeholder; cross funcs swapped below
            auto_coeffs=auto,
            dependency_coeffs=dep,
            contemp_fraction=contemp_fraction,
            seed=gseed,
            noise_seed=nseed,
        )

        # Swap each cross-edge (cause != effect) to a UNIQUE random MLP; keep
        # auto self-loops linear so the AR backbone stays well-behaved.
        func_map = {"lin": lin}
        mrng = np.random.default_rng((gseed ^ 0xA5A5A5A5) & 0xFFFFFFFF)
        k = 0
        new_links = {}
        for j, lst in links.items():
            nl = []
            for entry in lst:
                pair, coeff = entry[0], entry[1]
                cause = pair[0]
                if cause != j:
                    key = f"mlp_{k}"
                    func_map[key] = make_mlp_func(mrng, hidden=hidden)
                    k += 1
                    nl.append((pair, coeff, key))
                else:
                    nl.append((pair, coeff, "lin"))
            new_links[j] = nl
        links = new_links

        data, nonvalid = structural_causal_process(
            links,
            T=T,
            noises=noises,
            func_map=func_map,
            seed=sseed,
        )
        if nonvalid or not np.isfinite(data).all():
            continue
        mx = np.abs(data).max(axis=0)
        mean = np.abs(data).mean(axis=0) + 1e-9
        if np.all(mx / mean <= max_mean_ratio):
            break
    else:
        raise RuntimeError(
            f"generate_mlp_scp: no finite, magnitude-bounded sample in {max_tries} tries "
            f"(d={n_vars}, seed={seed})."
        )

    var_names = [f"X{i}" for i in range(n_vars)]
    gt = _g._links_to_gt(links, n_vars, max_lag)
    return {
        "df": pd.DataFrame(data, columns=var_names),
        "max_lag": max_lag,
        "links": links,
        "noises": None,
        "ground_truth": gt,
        "var_names": var_names,
        "meta": {
            "mechanism": "mlp",
            "hidden": hidden,
            # Same keys and meanings as generate_scp: the requested or drawn
            # count, the caller's argument (None when drawn) and the realised
            # count. The coefficient pools exclude 0, so no link is dropped
            # and n_links equals the realised count.
            "n_links": int(n_links),
            "n_links_requested": n_links_arg,
            "n_cross_edges_realised": sum(
                1 for j, pl in links.items() for (i, _l), _c, _f in pl if i != j
            ),
            "contemp_fraction": contemp_fraction,
            "seed_used": int(seed),
            "attempt": attempt,
            "n_cross_mlp": k,
            "max_over_mean": float((mx / mean).max()),
        },
        "weights": None,
    }


#: Mechanism families selectable through :func:`generate_scp`.
MECHANISM_NAMES = (
    "linear",
    "preset",
    "mlp",
    "threshold",
    "spline",
    "interaction",
)

#: Graph families selectable through :func:`generate_scp`.
TOPOLOGY_NAMES = ("scp", "scale_free", "erdos_renyi", "small_world")


class RejectedSCPError(RuntimeError):
    """Base class for a seed ``generate_scp`` refuses to return.

    Raised instead of rescaling the coefficients: a condition-specific rescale
    would make the realised DGP depend on the mechanism and the noise regime,
    breaking the pairing this generator exists to provide. Callers should skip
    the seed, and record that they did.
    """


class UnstableSCPError(RejectedSCPError):
    """The realised trajectory diverged: non-finite, or absurd magnitude."""


class IllConditionedSCPError(RejectedSCPError):
    """The realised variables differ wildly in scale, without diverging.

    Split out of :class:`UnstableSCPError` because it is not instability and
    labelling it so made the reported instability rate wrong. Measured: preset
    seed 18 was rejected as "unstable" at T=1000 with ``max|x| = 653`` and
    ACCEPTED at T=20000 with ``max|x| = 654`` -- the trajectory was finite and
    far below the magnitude threshold both times; only the cross-variable
    standard-deviation ratio differed. That is a benchmark-difficulty filter,
    and it deserves its own name so its selection effect can be reported.
    """


class DegenerateSCPError(RejectedSCPError):
    """A ground-truth edge exists whose mechanism is flat on the realised support.

    A distinct failure from divergence and worth distinguishing in a rejection
    log: an unstable seed is a graph that was too strong, a degenerate one is a
    graph carrying an edge no method could ever find. Reporting both as
    "unstable" hid which was which.
    """


class StructuralInfeasibleSCPError(IllConditionedSCPError):
    """The request cannot be satisfied by ANY draw of this structure.

    Candidate exhaustion is not ill-conditioning -- nothing about the realised
    variables is badly scaled, the graph simply cannot supply what was asked
    for, e.g. ``scale_frac`` needing more distinct variance-only parents per
    target than there are non-mean-edge sources. Subclassed rather than
    introduced beside :class:`IllConditionedSCPError` so existing
    ``except IllConditionedSCPError`` handlers keep working.
    """


class ScaleCalibrationSCPError(UnstableSCPError):
    """The variance-edge calibration did not reach its fixed point.

    Distinct from a diverged trajectory: ``log sigma`` is bounded by
    construction for finite coefficients, so a calibration residual over
    tolerance means the fixed-point map did not contract, the pilot mixed
    badly, or the offsets are simply inaccurate -- not that the realised sample
    blew up. Subclassed under :class:`UnstableSCPError` to keep existing
    handlers working.
    """


#: Stream identifiers for :func:`_stream`. Affine seed arithmetic (``seed*A+B``)
#: was used here first and collides: ``7919*277+3 == 1009*2174``, so the
#: mechanism stream at one master seed was bit-identical to the structure stream
#: at another.
_STREAM_IDS = {
    "structure": 1,
    "mechanism": 2,
    "scale": 3,
    "interaction": 4,
    "simulation": 5,
    "interaction_addon": 6,
    "intervention": 7,
    "coefficients": 8,
}


def _stream(seed, name, *extra):
    """A named, collision-free RNG stream derived from the master seed.

    The namespace goes in ``spawn_key``, not in the entropy list. Putting it in
    the entropy list looks equivalent and is not: NumPy drops trailing zero
    entropy words, so ``SeedSequence([s, 1])`` and ``SeedSequence([s, 1, 0])``
    are bit-identical generators. That aliased the link-budget draw
    (``_stream(seed, "structure")``) onto the first structure attempt
    (``_stream(seed, "structure", 0)``) -- two draws that are supposed to be
    independent, starting from the same state. ``spawn_key`` preserves tuple
    length, so ``(1,)`` and ``(1, 0)`` are distinct namespaces by construction
    rather than by an empirical collision sweep.
    """
    return np.random.default_rng(
        np.random.SeedSequence(
            int(seed), spawn_key=(_STREAM_IDS[name], *map(int, extra))
        )
    )


def _spectral_radius_contemp(links, n_vars):
    """Companion spectral radius that accounts for contemporaneous links.

    With a lag-0 matrix ``B0`` the recursion solves to
    ``x_t = (I - B0)^-1 [sum_i A_i x_{t-i} + e]``, so stability is governed by
    the companion matrix of ``(I - B0)^-1 A_i``, not of ``A_i``.
    :meth:`SCPGraphGenerator._spectral_radius` drops lag-0 terms and therefore
    understates the radius whenever ``contemp_fraction > 0``.

    ``(I - B0)`` is always invertible here: the lag-0 subgraph must be a DAG, so
    ``B0`` is nilpotent under a topological permutation and the determinant is 1.
    """
    max_lag = 0
    for j in range(n_vars):
        for (_, lag), _c, _f in links.get(j, []):
            max_lag = max(max_lag, abs(int(lag)))
    if max_lag == 0:
        return 0.0

    B0 = np.zeros((n_vars, n_vars))
    A = np.zeros((max_lag, n_vars, n_vars))
    for j in range(n_vars):
        for (i, lag), coeff, _f in links.get(j, []):
            lag = abs(int(lag))
            if lag == 0:
                B0[j, int(i)] = float(coeff)
            else:
                A[lag - 1, j, int(i)] = float(coeff)
    A = np.einsum("ab,lbc->lac", np.linalg.inv(np.eye(n_vars) - B0), A)

    comp = np.zeros((n_vars * max_lag, n_vars * max_lag))
    comp[:n_vars] = np.concatenate([A[k] for k in range(max_lag)], axis=1)
    if max_lag > 1:
        comp[n_vars:, : n_vars * (max_lag - 1)] = np.eye(n_vars * (max_lag - 1))
    return float(np.max(np.abs(np.linalg.eigvals(comp))))


def _scale_to_spectral_radius(links, target, n_vars, tol=1e-4, max_iter=80):
    """Rescale coefficients so the companion spectral radius actually hits target.

    Multiplying every lag matrix by ``c`` scales the companion eigenvalues by
    ``c`` only when ``max_lag == 1``; past that the map is nonlinear, so the
    one-shot ``target/sr`` rescale used first undershot badly -- 0.68 measured
    against a target of 0.85. Bisection on the multiplier attains it.
    """
    sr0 = _spectral_radius_contemp(links, n_vars)
    if sr0 <= 0 or not np.isfinite(sr0):
        return links
    lo, hi = 0.0, max(1.0, target / sr0)
    for _ in range(60):
        scaled = SCPGraphGenerator._rescale_links(links, hi)
        if _spectral_radius_contemp(scaled, n_vars) >= target:
            break
        hi *= 1.5
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        sr = _spectral_radius_contemp(
            SCPGraphGenerator._rescale_links(links, mid), n_vars
        )
        if abs(sr - target) < tol:
            return SCPGraphGenerator._rescale_links(links, mid)
        if sr < target:
            lo = mid
        else:
            hi = mid
    return SCPGraphGenerator._rescale_links(links, 0.5 * (lo + hi))


def _apply_coefficient_knobs(
    links, n_vars, seed, auto_range, no_self_frac, coupling_scale
):
    """Set the lag-1 self-loops and scale the cross edges of a guarded structure.

    Applied to the structure the default spectral-radius guard has already
    produced, so the cross-edge skeleton, its signs and its relative cross
    coefficients are the default ones; only the AR backbone and the overall effect size move.

    Each knob draws from its own substream, and each draw has a fixed size, so
    changing one knob never changes another's draws: one AR coefficient per
    variable whether or not its self-loop survives, and one permutation of the
    variables whose prefix is the set without a self-loop -- nested in
    ``no_self_frac``, as ``scale_frac`` is.

    Returns ``(links, dropped)``, ``dropped`` the sorted variables left with no
    self-loop.
    """
    ar = None
    if auto_range is not None:
        ar = _stream(seed, "coefficients", 0).uniform(*auto_range, size=n_vars)
    n_drop = int(round(no_self_frac * n_vars))
    order = _stream(seed, "coefficients", 1).permutation(n_vars)
    dropped = set(int(i) for i in order[:n_drop]) if n_drop else set()

    out = {}
    for j, plist in links.items():
        new = []
        for (cause, lagneg), coeff, f in plist:
            if cause == j and lagneg == -1:
                if j in dropped:
                    continue
                if ar is not None:
                    coeff = float(ar[j])
                    if coeff == 0.0:
                        # A zero self-loop would sit in links but not in the
                        # ground truth.
                        dropped.add(j)
                        continue
            elif cause != j:
                coeff = float(coeff) * coupling_scale
            new.append(((cause, lagneg), coeff, f))
        out[j] = new
    return out, sorted(dropped)


def _resize_edges(edges, n_want, n_vars, rng, weights_fn):
    """Add or drop undirected edges until there are exactly ``n_want`` of them.

    The named families only reach a coarse lattice of edge counts -- Barabasi-
    Albert gives ``m(n-m)`` and Watts-Strogatz ``n*k/2`` -- so ``n_links`` used
    to be accepted, recorded in metadata, and then ignored: requesting 1, 5 or
    50 links on a 15-node scale-free graph all returned 26 edges while the
    metadata dutifully reported 1, 5 and 50. Rather than drop the knob, pick the
    closest family parameter and then adjust to the exact count here, weighting
    the adjustment so the property that makes the family interesting survives:
    ``weights_fn`` scores candidate pairs (degree for scale-free, ring distance
    for small-world), so added edges keep attaching preferentially and dropped
    edges come off the least characteristic end.
    """
    edges = list(edges)
    if n_want is None or n_want == len(edges):
        return edges
    if n_want < len(edges):
        w = np.asarray([weights_fn(u, v, edges) for u, v in edges], dtype=float)
        # Drop the LEAST characteristic edges: sample what to keep, favouring
        # high weight, so hubs and ring structure survive the thinning.
        w = w / w.sum() if w.sum() > 0 else None
        keep = rng.choice(len(edges), size=n_want, replace=False, p=w)
        return [edges[int(k)] for k in keep]

    present = set(edges)
    cand = [
        (u, v)
        for u in range(n_vars)
        for v in range(u + 1, n_vars)
        if (u, v) not in present
    ]
    if not cand:
        return edges
    w = np.asarray([weights_fn(u, v, edges) for u, v in cand], dtype=float)
    w = w / w.sum() if w.sum() > 0 else None
    n_add = min(n_want - len(edges), len(cand))
    add = rng.choice(len(cand), size=n_add, replace=False, p=w)
    return edges + [cand[int(a)] for a in add]


def _draw_topology_links(
    topology,
    n_vars,
    max_lag,
    seed,
    attempt,
    auto_coeffs,
    dep_coeffs,
    topology_kwargs,
    contemp_fraction=0.0,
    n_links=None,
):
    """Draw links for a named graph family, with ``"lin"`` in every function slot.

    Mechanisms are assigned afterwards from a separate RNG, so the structure a
    seed produces does not depend on which mechanism family was requested --
    that is what makes a mechanism comparison paired.

    What this builds, stated precisely, because the short names overclaim: an
    UNDIRECTED skeleton drawn from the Barabasi-Albert, Erdos-Renyi or
    Watts-Strogatz family, randomly relabelled, resized to ``n_links`` if one
    was requested, then ORIENTED -- lag-0 edges forward in a seed-specific
    random causal order, lagged edges in an independently random direction. It
    is therefore a DAG orientation of a family skeleton, not a draw from a
    generic *directed* BA / ER / WS model: there are no reciprocal or cyclic
    contemporaneous motifs, and ``erdos_renyi`` here is an oriented ``G(n, m)``
    or ``G(n, p)`` skeleton rather than the directed graph ``topology_scp``
    builds. Resizing away from the family's native edge count moves the
    realised clustering and connectivity too -- at ``n_vars=15, n_links=20`` the
    ws-derived skeleton measured LESS clustered than the er-derived one -- so
    check the structural statistics of the exact configuration you benchmark on
    rather than trusting the label.

    Returns ``(links, n_realised_cross_edges)``.
    """
    import networkx as nx

    kw = dict(ba_m=2, er_p=0.08, ws_k=4, ws_p=0.3)
    kw.update(topology_kwargs or {})
    attempt_rng = _stream(seed, "structure", attempt)
    nx_seed = int(attempt_rng.integers(2**31))

    if topology == "scale_free":
        # BA yields m*(n-m) edges; pick the m closest to the request, then
        # adjust exactly in _resize_edges.
        m = kw["ba_m"]
        if n_links is not None:
            ms = range(1, max(1, n_vars - 1))
            m = min(ms, key=lambda mm: abs(mm * (n_vars - mm) - n_links))
        g = nx.barabasi_albert_graph(n_vars, m=max(1, int(m)), seed=nx_seed)
        edges = [(min(u, v), max(u, v)) for u, v in g.edges()]
        deg = np.bincount(
            np.asarray(edges, dtype=int).ravel() if edges else np.zeros(0, int),
            minlength=n_vars,
        )

        def weights(u, v, _e):
            # preferential attachment: keep/attach to high-degree nodes
            return 1.0 + deg[u] + deg[v]

    elif topology == "erdos_renyi":
        # G(n, m) hits the requested count exactly, so no adjustment is needed.
        if n_links is not None:
            g = nx.gnm_random_graph(
                n_vars, min(int(n_links), n_vars * (n_vars - 1) // 2), seed=nx_seed
            )
        else:
            g = nx.erdos_renyi_graph(n_vars, p=kw["er_p"], seed=nx_seed)
        edges = [(min(u, v), max(u, v)) for u, v in g.edges() if u != v]

        def weights(u, v, _e):
            return 1.0

    elif topology == "small_world":
        k = kw["ws_k"]
        if n_links is not None:
            ks = [kk for kk in range(2, max(3, n_vars), 2)]
            k = min(ks, key=lambda kk: abs(n_vars * kk // 2 - n_links)) if ks else 2
        g = nx.watts_strogatz_graph(
            n_vars, k=max(2, int(k)), p=kw["ws_p"], seed=nx_seed
        )
        edges = [(min(u, v), max(u, v)) for u, v in g.edges()]

        def weights(u, v, _e):
            # ring locality: short hops along the ring are what makes it a
            # small world, so favour them when adding and keep them when
            # thinning.
            d = abs(u - v)
            return 1.0 / (1.0 + min(d, n_vars - d))

    else:
        raise ValueError(
            f"Unknown topology {topology!r}. Choose from {TOPOLOGY_NAMES}."
        )
    edges = sorted(set(edges))
    edges = _resize_edges(edges, n_links, n_vars, attempt_rng, weights)

    # Relabel. NetworkX BA labels encode ARRIVAL ORDER, so low-index nodes tend
    # to be the hubs: measured Spearman(label, degree) = -0.65 over 200 draws at
    # n=15. Without relabelling, variable index carries structural information
    # that no method should be able to exploit, and it is not exchangeable.
    perm = attempt_rng.permutation(n_vars)
    edges = [(int(perm[u]), int(perm[v])) for u, v in edges]

    # A random topological order per seed, with every lag-0 edge pointing
    # forward in it. The previous version relied on the edge lists being
    # oriented low-index -> high-index, which is true for BA and WS but not for
    # directed Erdos-Renyi: 69/200 seeds at contemp_fraction=0.5, d=20 produced
    # a lag-0 cycle and an uncaught ValueError out of the simulator. Fixing the
    # orientation here also removes the low-index-is-always-a-cause bias that
    # tied hub status to source status in the BA family.
    order = attempt_rng.permutation(n_vars)
    rank = np.empty(n_vars, dtype=int)
    rank[order] = np.arange(n_vars)

    links = {j: [] for j in range(n_vars)}
    for j in range(n_vars):
        a = float(attempt_rng.choice(auto_coeffs))
        if a != 0.0:
            links[j].append(((int(j), -1), a, "lin"))
    n_cross = 0
    for u, v in edges:
        at_lag0 = contemp_fraction > 0 and attempt_rng.random() < contemp_fraction
        if at_lag0:
            cause, effect = (u, v) if rank[u] < rank[v] else (v, u)
            lag = 0
        else:
            cause, effect = (u, v) if attempt_rng.random() < 0.5 else (v, u)
            lag = int(attempt_rng.integers(1, max_lag + 1))
        coeff = float(attempt_rng.choice(dep_coeffs))
        if coeff != 0.0:
            links[effect].append(((int(cause), -lag), coeff, "lin"))
            n_cross += 1
    return links, n_cross


#: Deterministic reference sample for :func:`_standardise_func`. Fixed, not
#: drawn from the caller's stream, so normalising a mechanism consumes no
#: randomness and cannot shift any other stream.
_PROBE = np.random.default_rng(20240917).normal(0.0, 1.0, size=8192)


def _standardise_func(f, probe=_PROBE):
    """Centre and scale ``f`` to zero mean, unit std on standard-normal input.

    Only for the shipped analytic pool behind ``preset``, which is used raw
    everywhere else. ``nl1`` is ``x + 0.5x**2``, whose quadratic part is
    non-negative, so each such edge injects a positive constant into its
    effect; fed back through the AR self-loop the process drifts off zero, and
    at a large enough level ``nl1``'s own ``clip(x, -50, 50)`` saturates and
    the mechanism goes EXACTLY CONSTANT -- a true edge with no signal at all,
    an automatic false negative for every method scored against it. Centring is
    what stops that. The unit scaling additionally puts the pool on the same footing
    as the mlp/threshold/spline families, so a coefficient means the same thing
    whichever mechanism is requested.

    Neither operation is a change of shape: an affine map of ``f`` leaves every
    conditional independence in the graph exactly as it was.
    """
    y = np.asarray(f(probe), dtype=float)
    mu, sd = float(y.mean()), float(y.std())
    scale = 1.0 / sd if sd > 1e-8 else 1.0

    def g(x):
        return (np.asarray(f(x), dtype=float) - mu) * scale

    return g


def _flattest_mechanism_gain(X, links, func_map, max_lag):
    """Smallest ``sd(f(x_i)) / sd(x_i)`` over cross mean-edges, on the REALISED support.

    Measures whether a mechanism is degenerate -- flat on the support the
    process actually visits -- and deliberately not whether its edge is weak. A
    small coefficient is a legitimately hard edge and belongs in a benchmark; a
    constant ``f`` is a ground-truth edge with nothing behind it, an automatic
    false negative for every method scored against the graph. Dividing by
    ``sd(x_i)`` rather than by the effect's sd keeps the two apart; an earlier
    version used the effect and rejected ordinary weak LINEAR edges, which would
    have biased the benchmark towards easy graphs.

    The realised support is the whole point: a mechanism can be well-behaved on
    standard-normal input and constant on the support in play. ``nl_sq`` is
    ``clip(x**2, -50, 50)``, and pure even mechanisms feeding each other settle
    on a fixed point far from zero -- measured ``E[X] ~ 40``, where that clip is
    always active and the edge carries exactly zero signal.
    """
    worst = np.inf
    for j, plist in links.items():
        for (i, lagneg), _coeff, fname in plist:
            if int(i) == int(j):
                continue
            lag = abs(int(lagneg))
            col = X[max_lag - lag : X.shape[0] - lag, int(i)]
            sd_i = float(col.std())
            if sd_i < 1e-12:
                return 0.0
            fx = np.asarray(func_map[fname](col), dtype=float)
            if not np.all(np.isfinite(fx)):
                return 0.0
            worst = min(worst, float(fx.std()) / sd_i)
    # A graph with no cross edges has nothing to be degenerate.
    return 1.0 if not np.isfinite(worst) else float(worst)


def _scale_edge_activity(X, scale_links, max_lag):
    """Per-edge activity of every variance-only edge: ``(min_activity, n_points)``.

    A variance-only edge is a ground-truth edge whose entire signal lives in the
    noise scale. Under the additive log-scale model,

        log sigma_j(t) = -0.5 v_j + sum_s coeff_s * tanh(x_s(t - lag_s)),

    edge ``s`` contributes ``coeff_s * tanh(x_s)``, so its activity is the
    standard deviation of that term -- how much of the log scale this parent
    actually moves on the realised support -- measured CONDITIONALLY on the
    other scale parents of the same target.

    Both halves matter and both were wrong before:

    * The unconditional version passed two scale parents that are affine
      functions of each other. Their separate direct effects are then not
      identifiable from observational data however large the structural
      derivative is, so scoring the edge against a recovered graph is unfair.
    * The earlier clipped model made this a question about cap occupancy at
      all. With ``g = 0.3 + 0.7*min(|sum|, 5)`` a saturated target had every
      scale edge exactly dead, and a one-sided finite difference scored such an
      edge 0.454 while scoring a perfectly active one 0.015 -- wrong in both
      directions. The log-scale model has no cap, so the statistic is simply
      the realised contribution.
    """
    worst, n_points = np.inf, X.shape[0]
    for j, plist in scale_links.items():
        if not plist:
            continue
        cols = []
        for (i, lg), _c, _f in plist:
            lag = int(lg)
            if lag >= 0 or -lag > max_lag:
                # Refuse rather than mis-measure. A lag outside 1..max_lag made
                # X[max_lag-lag : n-lag] an EMPTY slice, whose mean is nan, so
                # min(inf, nan) returned inf and the function took its "no scale
                # edges" branch -- reporting activity 1.0 and a full point count
                # for an edge it had measured on zero observations.
                raise ValueError(
                    f"scale edge into {j} has lag {lag}, outside the supported "
                    f"range -{max_lag}..-1 (contemporaneous scale parents are "
                    f"not implemented)."
                )
            cols.append(X[max_lag + lag : X.shape[0] + lag, int(i)])
        terms = [float(c) * np.tanh(col) for (_it, c, _f), col in zip(plist, cols)]
        for k, term in enumerate(terms):
            if not np.all(np.isfinite(term)):
                return 0.0, 0
            others = [t for m, t in enumerate(terms) if m != k]
            other_cols = [c for m, c in enumerate(cols) if m != k]
            if other_cols:
                # Non-identifiability is a property of the PARENTS, not of the
                # tanh terms, and has to be tested as one. If x2 = 2*x1 + 1
                # exactly then the two direct scale effects cannot be told apart
                # by any amount of observational data -- yet tanh(2x+1) is not
                # an affine function of tanh(x), so a fit in term space leaves a
                # large residual and the edge was accepted at activity 0.19
                # (0.11 even after adding the raw parents as regressors). Test
                # the parent directly.
                Zp = np.column_stack(other_cols + [np.ones(cols[k].size)])
                rp = cols[k] - Zp @ np.linalg.lstsq(Zp, cols[k], rcond=None)[0]
                if float(rp.std()) < 1e-6 * max(float(cols[k].std()), 1e-12):
                    return 0.0, 0
            if others:
                Z = np.column_stack(others + other_cols + [np.ones(term.size)])
                resid = term - Z @ np.linalg.lstsq(Z, term, rcond=None)[0]
            else:
                resid = term - term.mean()
            worst = min(worst, float(resid.std()))
            n_points = min(n_points, int(term.size))
    if not np.isfinite(worst):
        # No scale edges: vacuously active, so callers need no special case.
        return 1.0, int(X.shape[0] - max_lag)
    return float(worst), int(n_points)


def _late_window_gain(X, links, func_map, max_lag, n_windows=4, min_window=100):
    """Worst mean-mechanism gain over LATE, non-overlapping windows.

    :func:`_flattest_mechanism_gain` averages over the whole trajectory, and
    that hides the failure it exists to catch. A process can pass through a
    transient where a mechanism varies and then settle into a regime where it is
    permanently clipped: measured on accepted ``preset`` bundles at T=20000,
    seeds 13 / 18 / 38 had whole-sample minimum gains of 0.43 / 1.00 / 1.00 and
    last-5000-observation gains of EXACTLY zero, all on ``nl1`` edges whose
    parent had drifted past the ``clip(x, -50, 50)`` boundary for good.

    Either reading of such a sample is bad for a benchmark: it contains a large
    unequilibrated transition, or its equilibrated part carries scored edges
    with no signal. Windowing the second half catches both.

    Each window needs enough points to say anything. With a two- or three-point
    window an ordinary smooth mechanism looks flat by chance: at T=20 this guard
    rejected 3/20 mlp, 3/20 spline and 4/20 threshold seeds whose raw data are
    an exact PREFIX of a T=300 sample it accepts -- seed 0's worst mlp window
    scored 0.0128 at T=20 and 0.5037 at T=300 on the same DGP. That made
    acceptance a function of sample size, which silently changes the graph
    population along the very axis a T-curve measures. Below the minimum the
    check falls back to the whole-sample statistic rather than guessing.
    """
    n = X.shape[0] - max_lag
    if n < 2 * n_windows * min_window:
        return _flattest_mechanism_gain(X, links, func_map, max_lag)
    bounds = np.linspace(n // 2, n, n_windows + 1).astype(int)
    worst = np.inf
    for j, plist in links.items():
        for (i, lagneg), _coeff, fname in plist:
            if int(i) == int(j):
                continue
            lag = abs(int(lagneg))
            col = X[max_lag - lag : X.shape[0] - lag, int(i)]
            fx = np.asarray(func_map[fname](col), dtype=float)
            if not np.all(np.isfinite(fx)):
                return 0.0
            for w in range(n_windows):  # noqa: B007
                a, b = bounds[w], bounds[w + 1]
                sd_i = float(col[a:b].std())
                if sd_i < 1e-12:
                    return 0.0
                worst = min(worst, float(fx[a:b].std()) / sd_i)
    # A graph with no cross edges has nothing to be degenerate.
    return 1.0 if not np.isfinite(worst) else float(worst)


def _assign_mechanisms(links, mechanism, rng, mlp_hidden=8, spline_grid=8):
    """Replace the function slot of every CROSS edge; self-loops stay linear.

    Self-loops are the AR backbone: making them nonlinear destabilises the
    process without testing anything about edge detection.
    """
    if mechanism not in MECHANISM_NAMES:
        raise ValueError(
            f"mechanism must be one of {MECHANISM_NAMES}, got {mechanism!r}"
        )

    func_map = {"lin": lin}
    pool = DEFAULT_FUNC_NAMES
    out, k = {}, 0
    for j, plist in links.items():
        new = []
        for (cause, lagneg), coeff, _f in plist:
            if cause == j:
                new.append(((cause, lagneg), coeff, "lin"))
                continue
            if mechanism in ("linear", "interaction"):
                # "interaction" keeps linear MAIN effects; the product terms are
                # added by the simulator, so the nonlinearity is purely the
                # cross-parent interaction and not confounded with edge shape.
                name = "lin"
            elif mechanism == "spline":
                name = f"spl_{k}"
                func_map[name] = make_spline_func(rng, grid=spline_grid)
                k += 1
            elif mechanism == "threshold":
                name = f"thr_{k}"
                func_map[name] = make_threshold_func(rng)
                k += 1
            elif mechanism == "mlp":
                name = f"mlp_{k}"
                func_map[name] = make_mlp_func(rng, hidden=mlp_hidden)
                k += 1
            else:
                name = str(rng.choice(list(pool)))
                func_map.setdefault(name, _standardise_func(DEFAULT_FUNC_MAP[name]))
            new.append(((cause, lagneg), coeff, name))
        out[j] = new
    return out, func_map, k


def _draw_scale_edges(links, n_vars, max_lag, scale_frac, rng, dep_coeffs):
    """Designate variance-only edges: parents that drive the noise scale only.

    Returns ``(scale_links, n_added, n_candidate_sources)``. Chosen from
    (cause, effect, lag) triples that are not already mean edges, so the
    resulting edge carries variance signal and no mean signal.

    ``scale_frac`` sets a per-target in-degree, ``round(scale_frac * (d - 1))``
    distinct source variables -- it is not a fraction of the candidate edges.
    Raises :class:`IllConditionedSCPError` if any target cannot supply that
    many, rather than returning a smaller number.

    Nested in ``scale_frac``. One permutation of the candidate list is drawn per
    seed, and every fraction is a prefix of it, with each candidate's
    coefficient drawn before the prefix is taken. Calling ``rng.choice``
    afresh with a size that depends on ``scale_frac`` would redraw a different
    scale graph with different coefficients for each fraction (at
    ``scale_frac`` 0.2 / 0.4 / 0.8 the 0.2 edges are a subset of neither
    larger set), so a sweep over that knob would vary which causal
    relationships exist, not how much variance-only signal is present, and
    the two effects could not be told apart.
    """
    if scale_frac <= 0:
        return {j: [] for j in range(n_vars)}, 0, 0

    existing = {
        (cause, j, -lagneg)
        for j, plist in links.items()
        for (cause, lagneg), _c, _f in plist
    }
    # CONSTANT scale in-degree: every target gets the same number of
    # variance-only parents, so the count cannot be read off the data. With a
    # varying in-degree k, log sigma is a sum of k terms and the residual is a
    # scale mixture whose SHAPE depends on k -- excess kurtosis -0.02/1.88/
    # 4.81/8.11 for k=0..3, giving AUC 0.999 for "has a scale parent" from a
    # single target-level statistic, which hands a method the degree sequence
    # of the subgraph it is scored on recovering. Moment matching does not
    # substitute: matching log-scale variance, its autocorrelation, the latent
    # term count and the second moment in turn still leaves AUC 0.78 from
    # E[|r/sd(r)|], a latent tanh(AR(1)) driver not sharing the law of a
    # transformed real parent. With k constant the benchmark question becomes
    # WHICH parents drive the variance, not how many.
    #
    # Residual laws are not thereby equalised. Targets still differ in
    # coefficient multiset, total scale energy, and the marginals, persistence
    # and correlation of their sources: at d=8, degree 2, above-median
    # sum(c_s^2) is recoverable from oracle residual features at AUC 0.92. Some
    # of that is unavoidable, since a variance parent must affect its child's
    # residual process. The claim is narrow -- constant in-degree and distinct
    # sources close the COUNT and REPEATED-SOURCE channels. Equalising the laws
    # outright would need coefficient energy normalised and source persistence
    # controlled across targets, a materially different DGP.
    #
    # scale_frac maps to an INTEGER in-degree. More scale parents per target
    # means each explains less of log sigma, so per-edge activity falls
    # (bundle-minimum 0.25 at in-degree 2, 0.21 at 3, 0.12 at 5): high values
    # are a harder regime, not merely a denser one.
    per_target = max(1, int(round(scale_frac * (n_vars - 1))))

    # DISTINCT SOURCE VARIABLES, one lag each -- not (source, lag) triples.
    # Drawing triples let the same source be selected at several lags, which
    # equalises the nominal edge count while leaving the number of approximately
    # independent scale drivers unequal: 67/360 targets at d=12, max_lag=3,
    # in-degree 3. Squared-residual autocorrelation then separates "three
    # distinct sources" from "one source repeated" at AUC 0.69 -- a weaker
    # version of the same leak the constant in-degree was meant to close.
    by_target = {}
    for j in range(n_vars):
        avail = {
            i: [lag for lag in range(1, max_lag + 1) if (i, j, lag) not in existing]
            for i in range(n_vars)
            if i != j
        }
        by_target[j] = {i: lags for i, lags in avail.items() if lags}

    # No graph-dependent clamp: a nominal scale_frac is realised exactly or the
    # seed is rejected, never quietly downgraded. Reducing per_target to what
    # the sparsest target can supply holds the in-degree constant within a
    # bundle but makes it a function of the mean graph across bundles -- at
    # d=6, max_lag=1, scale_frac=1.0 the realised degree is exactly
    # (d-1) - max_j indeg(j) on 20/20 seeds, and residual kurtosis alone then
    # separates degree 3 from 2 at AUC 0.994.
    short = {j: len(c) for j, c in by_target.items() if len(c) < per_target}
    if short:
        raise StructuralInfeasibleSCPError(
            f"scale_frac={scale_frac} needs {per_target} distinct variance-only "
            f"parents per target, but {len(short)} target(s) can supply fewer "
            f"(minimum {min(short.values())}): every other variable is already a "
            f"mean parent at every lag. Lower scale_frac, raise max_lag or "
            f"n_vars, or use a sparser graph."
        )

    scale_links, n_added, n_cand = {j: [] for j in range(n_vars)}, 0, 0
    for j in range(n_vars):
        sources = sorted(by_target[j])
        n_cand += len(sources)
        # Order, lag and coefficient fixed per SOURCE, independent of
        # per_target, so raising scale_frac extends a prefix of the same source
        # permutation instead of redrawing a different scale graph.
        order = rng.permutation(len(sources))
        lag_pick = [int(rng.integers(len(by_target[j][i]))) for i in sources]
        coeffs = [abs(float(c)) for c in rng.choice(dep_coeffs, size=len(sources))]
        for t in order[:per_target]:
            i = sources[int(t)]
            lag = by_target[j][i][lag_pick[int(t)]]
            scale_links[j].append(((int(i), -int(lag)), coeffs[int(t)], "lin"))
            n_added += 1
    return scale_links, int(n_added), int(n_cand)


def _has_interaction_target(links):
    """Does some target have two cross parents, so a product term can exist?

    Checked at STRUCTURE time, before mechanisms are assigned, so the constraint
    lands on every mechanism equally. Deciding it after simulation would give
    ``interaction`` a denser graph population than the families it is compared
    against.
    """
    return any(
        sum(1 for (i, _l), _c, _f in plist if int(i) != int(j)) >= 2
        for j, plist in links.items()
    )


def _draw_interaction_terms(links, rng, dep_coeffs, strength=1.0):
    """Pair up existing cross parents of each effect into product terms.

    Built from parents the effect already has, so the ground-truth edge set is
    untouched -- this changes the functional form, not the graph. Returns
    ``{j: [(((a, -la), (b, -lb)), coeff), ...]}`` and the number of terms.
    """
    out, n = {}, 0
    for j, plist in links.items():
        cross = [(it, c) for (it, c, _f) in plist if it[0] != j]
        out[j] = []
        if len(cross) < 2:
            continue
        idx = rng.permutation(len(cross))
        for k in range(0, len(idx) - 1, 2):
            ita, itb = cross[idx[k]][0], cross[idx[k + 1]][0]
            coeff = strength * float(rng.choice(dep_coeffs))
            out[j].append(((ita, itb), coeff))
            n += 1
    return out, n


#: Forms of the interaction add-on (``interaction_frac`` /
#: ``interaction_shared_frac``), each a bounded g(u, v) on two parents:
#:
#: * ``prod``: tanh(u) tanh(v) (the ``mechanism="interaction"`` term);
#: * ``tanh_prod``: tanh(u v), saturating joint effect;
#: * ``gate``: tanh(u) tanh(k v / 2), k ~ U(2, 6): the effect of u switched by v;
#: * ``spl_prod``: s1(u) s2(v), random centred B-spline factors (separable, rank 1);
#: * ``spl_lowrank``: sum of 3 such products (non-separable).
#:
#: Every form is odd or has factors centred under N(0,1), so on independent
#: standard-normal inputs it adds no main effect of its own: an additive model fits
#: the mains and misses exactly the interaction. Each is centred and scaled to unit
#: sd on N(0,1)^2. Realised parents are neither standard normal nor independent, so
#: in a simulated series a term can keep some additive projection and its sd
#: differs from 1 (recorded per term as ``sd_realised``).
INTERACTION_FORMS = ("prod", "tanh_prod", "gate", "spl_prod", "spl_lowrank")
_DEFAULT_ADDON_FORMS = ("tanh_prod", "gate", "spl_prod", "spl_lowrank")
#: Soft cap on a spline factor, c * tanh(s / c), in units of its N(0,1) sd. A raw
#: B-spline with a large boundary coefficient is barely weighted by the Normal
#: moments, so after normalisation its clip plateau reached |g| ~ 140 (median sup 13
#: over draws); the cap keeps the bulk shape and bounds a product by c^2 / sd.
_ADDON_SPLINE_CAP = 2.5
#: Spline factors are tabulated on this many points over their clip range and
#: interpolated linearly: the table IS the factor (moments, simulation and archive
#: all use it), and a scalar lookup is ~50x cheaper than a BSpline call. Step 0.004
#: on [-4, 4]; 8001 points made a dense spl_lowrank bundle ~90 MiB for no gain.
_ADDON_TABLE_N = 2001
#: Effect-size range for the add-on's interaction_strength (a new keyword, so no
#: legacy values to keep): below it the terms vanish against unit-scale noise in
#: float64, above it they swamp every main effect. Checked in the canonicaliser, so
#: a cache can never name a strength the generator would reject.
_ADDON_STRENGTH_RANGE = (1e-6, 1e6)
#: Below the smallest dependency-pool magnitude (~0.2), so ``strength * this > 0``
#: guarantees no coefficient of mechanism="interaction" underflows to zero (5e-324
#: did, after a cache name had been built). Larger tiny strengths keep HEAD's
#: behaviour: valid, and as near-linear as they ask for.
_MIN_POOL_COEFF = 0.01


def canonical_interaction_addon(
    interaction_frac=0.0,
    interaction_shared_frac=0.0,
    interaction_forms=_DEFAULT_ADDON_FORMS,
    interaction_strength=1.0,
    *,
    mechanism,
):
    """Validated, canonical interaction add-on settings.

    The single place these are checked and normalised, used by :func:`generate_scp`
    and by any cache that names data by them, so a cache key can never be built from
    a value the generator would reject or read differently. Fractions and strength
    become Python floats (``bool`` and non-real types such as ``Decimal`` are
    rejected: a Decimal compared exactly against the selection uniforms while its
    float name did not); forms become a tuple in :data:`INTERACTION_FORMS` order, so
    an unordered or reordered pool gives the same data. ``mechanism`` is required:
    whether the strength is used at all (add-on or ``mechanism="interaction"``)
    depends on it, so without it a cache could name an unused strength, or reject
    one the generator accepts.
    """

    def _real(name, value):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
            raise TypeError(f"{name} must be a real number, got {value!r}")
        try:
            return float(value)
        except OverflowError:  # e.g. 10**400: out of range, not the wrong type
            raise ValueError(f"{name}={value!r} is too large for a float") from None

    frac = _real("interaction_frac", interaction_frac)
    shared = _real("interaction_shared_frac", interaction_shared_frac)
    for name, value in (
        ("interaction_frac", frac),
        ("interaction_shared_frac", shared),
    ):
        if not 0.0 <= value <= 1.0:  # also rejects NaN
            raise ValueError(f"{name} must be in [0, 1], got {value}")
    addon = frac > 0 or shared > 0
    # Strength is read only by the add-on and by mechanism="interaction"; anywhere
    # else it is ignored (and was never validated), so it is normalised to 1.0
    # rather than checked -- an unused strength does not change the data and must
    # not change a cache name either.
    if addon and mechanism == "interaction":
        raise ValueError(
            "the interaction add-on (interaction_frac / interaction_shared_frac) "
            "goes on top of an additive mechanism; mechanism='interaction' already "
            "has its own product terms"
        )
    if addon or mechanism == "interaction":
        strength = _real("interaction_strength", interaction_strength)
        who = "the interaction add-on" if addon else "mechanism='interaction'"
        if not (math.isfinite(strength) and strength > 0):
            # Terms are created and counted, then multiplied by zero, so the guard
            # against zero-term bundles passed while every coefficient was 0.0 --
            # the base mechanism wearing an interaction label.
            raise ValueError(
                f"{who} needs a finite interaction_strength > 0, got "
                f"{interaction_strength}: the interaction terms would all be zero "
                f"and the bundle identical to the base mechanism."
            )
        if addon:
            lo_s, hi_s = _ADDON_STRENGTH_RANGE
            if not lo_s <= strength <= hi_s:
                raise ValueError(
                    f"the interaction add-on needs interaction_strength in "
                    f"[{lo_s:g}, {hi_s:g}], got {interaction_strength}: below it the "
                    f"terms vanish against the noise in float64 (the data were "
                    f"byte-identical to the base at 1e-20), above it they swamp "
                    f"every main effect"
                )
        elif not strength * _MIN_POOL_COEFF > 0.0:
            raise ValueError(
                f"mechanism='interaction' with interaction_strength="
                f"{interaction_strength}: too small, coefficients would underflow "
                f"toward zero (guard: strength * 0.01 must be > 0)"
            )
    else:
        strength = 1.0
    forms = interaction_forms
    if isinstance(forms, str):
        forms = (forms,)
    if not isinstance(forms, (list, tuple, set, frozenset)):
        raise TypeError(
            f"interaction_forms must be a name or a collection of names, got {forms!r}"
        )
    forms = list(forms)
    if (
        not forms
        or any(not isinstance(f, str) or f not in INTERACTION_FORMS for f in forms)
        or len(set(forms)) < len(forms)
    ):
        raise ValueError(
            f"interaction_forms must be distinct names from {INTERACTION_FORMS}, "
            f"got {interaction_forms!r}"
        )
    return {
        "interaction_frac": frac,
        "interaction_shared_frac": shared,
        # Validated either way (a typo should still raise), but with the add-on
        # off the pool is unused, so like the strength it must not change a name.
        "interaction_forms": (
            tuple(f for f in INTERACTION_FORMS if f in forms)
            if addon
            else _DEFAULT_ADDON_FORMS
        ),
        "interaction_strength": strength,
    }


@functools.lru_cache(maxsize=None)
def _norm_grid(n):
    """Deterministic N(0,1) quantile grid: E[f(Z)] as a midpoint rule on
    probabilities. No Monte Carlo, so a form's normalisation is the same on every
    machine and does not consume RNG draws. Cached: treat as read-only."""
    from scipy.special import ndtri

    q = ndtri((np.arange(n) + 0.5) / n)
    q.setflags(write=False)  # cached and shared by every caller
    return q


@functools.lru_cache(maxsize=None)
def _tanh_prod_moments():
    """(mean, E[g^2]) of tanh(u v) on N(0,1)^2 -- a constant, computed once."""
    q = _norm_grid(2000)
    r = np.tanh(q[:, None] * q[None, :])
    return float(r.mean()), float(np.mean(r * r))


def _tanh(x):
    # np.tanh, not math.tanh, on scalars too: math.tanh differs from the array
    # path in the last bit on ~20% of inputs, np.tanh on a float64 matches it.
    return np.tanh(x)


class _Immutable:
    """Frozen after construction, so it can be copied by reference.

    apply_confounding deep-copies interaction_links into interaction_links_full;
    copying the tables there doubled a dense spline bundle (92 -> 198 MiB). The same
    sharing already applies to the closures used for edge mechanisms, which deepcopy
    returns as is. Ordinary rebinding raises, arrays are read-only and each object
    owns them (nothing mutable is shared between objects), and unpickling
    re-validates and re-freezes. Deliberate bypasses (``__dict__`` edits,
    re-enabling an array's write flag) are unsupported, as they are for those
    closures; ``params`` is an archival record the function never reads.
    Subclassing is refused: the freeze and copy semantics are not designed for it.
    """

    _frozen = False

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if cls.__module__ != __name__:
            raise TypeError(
                f"{cls.__mro__[1].__name__} is not designed for subclassing"
            )

    def __setstate__(self, state):
        for k, v in state.items():
            if k != "_frozen":
                object.__setattr__(self, k, v)
        self._freeze()

    def _freeze(self):
        object.__setattr__(self, "_frozen", True)

    def __setattr__(self, name, value):
        if self._frozen:
            raise AttributeError(f"{type(self).__name__} is immutable")
        object.__setattr__(self, name, value)

    def __delattr__(self, name):
        if self._frozen:
            raise AttributeError(f"{type(self).__name__} is immutable")
        object.__delattr__(self, name)

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self


class _ScaledTanh(_Immutable):
    """tanh(a x), picklable (a closure is not)."""

    def __init__(self, a):
        self.a = float(a)
        self._freeze()

    def __call__(self, x):
        return _tanh(self.a * x)


class _TableFactor(_Immutable):
    """Piecewise-linear table on ``[lo, hi]``, constant outside; fast on floats.

    Scalar and array calls use the same interval rule (``g[i] <= x < g[i+1]``) and
    the same unfused ``slope * (x - g[i]) + v[i]``, so they agree to the bit.
    ``np.interp`` is not used: its compiled loop may fuse the multiply-add (arm64),
    which pure Python cannot reproduce.
    """

    def __init__(self, grid, values, params=None):
        self._build(grid, values, params)

    @staticmethod
    def _validate(grid, values):
        if grid.ndim != 1 or grid.size < 2 or values.shape != grid.shape:
            raise ValueError(
                "_TableFactor needs 1-D grid and values of one length >= 2"
            )
        with np.errstate(all="ignore"):
            steps = np.diff(grid)
            slopes = np.diff(values) / steps
            inv_h = (grid.size - 1) / (grid[-1] - grid[0])
        if not (
            np.all(np.isfinite(grid))
            and np.all(np.isfinite(values))
            and np.all(np.isfinite(steps))
            and np.all(steps > 0)
            and np.allclose(steps, steps[0], rtol=1e-9, atol=0.0)
            and np.all(np.isfinite(slopes))
            and np.isfinite(inv_h)
            and inv_h > 0  # a span that overflows gives 0 here
        ):
            raise ValueError("_TableFactor needs a finite, increasing, uniform grid")

    def _build(self, grid, values, params):
        # Own copies, validated, so neither a caller's array nor a crafted pickle
        # state can reach the table unchecked or be shared with another table.
        grid = np.array(grid, dtype=float)
        values = np.array(values, dtype=float)
        self._validate(grid, values)
        grid.setflags(write=False)
        values.setflags(write=False)
        g_t = tuple(grid.tolist())
        slopes = np.diff(values) / np.diff(grid)
        slopes.setflags(write=False)
        self.grid = grid
        self.values = values
        self.slopes = slopes
        self._g = g_t
        self._v = tuple(values.tolist())
        self._s = tuple(slopes.tolist())
        self._lo = float(grid[0])
        self._hi = float(grid[-1])
        self._inv_h = (len(grid) - 1) / (self._hi - self._lo)
        self._last = len(grid) - 1
        if params is not None:
            self.params = params
        self._freeze()

    def __getstate__(self):
        # Pickle the table only; the derived lists/slopes are rebuilt on load
        # (they doubled the pickled size).
        return {
            "grid": self.grid,
            "values": self.values,
            "params": self.__dict__.get("params"),
        }

    def __setstate__(self, state):
        self._build(state["grid"], state["values"], state.get("params"))

    def __call__(self, x):
        if not isinstance(x, float) and np.ndim(x) == 0 and not isinstance(x, bool):
            x = float(x)  # ints, float32, 0-d arrays: same scalar path and type
        if isinstance(x, float):  # np.float64 included: the simulator's path
            if not x > self._lo:
                return self._v[0] if x == x else math.nan
            if x >= self._hi:
                return self._v[-1]
            i = min(int((x - self._lo) * self._inv_h), self._last - 1)
            if x < self._g[i]:
                i -= 1
            elif x >= self._g[i + 1]:
                i += 1
            return self._s[i] * (x - self._g[i]) + self._v[i]
        xa = np.asarray(x, dtype=float)
        # Clip BEFORE the arithmetic: a huge input otherwise overflows in
        # slope * (x - g) before the clamp below replaces it.
        xc = np.clip(xa, self._lo, self._hi)
        i = np.clip(np.searchsorted(self.grid, xc, side="right") - 1, 0, self._last - 1)
        out = self.slopes[i] * (xc - self.grid[i])
        out = out + self.values[i]
        out = np.where(xa <= self._lo, self._v[0], out)
        out = np.where(xa >= self._hi, self._v[-1], out)
        return np.where(np.isnan(xa), np.nan, out)


def _addon_spline_factor(rng, spline_grid):
    """Centred, soft-capped, tabulated spline factor (zero mean under N(0,1))."""
    s = make_spline_func(rng, grid=spline_grid)
    lo, hi = s.params["lo"], s.params["hi"]
    grid = np.linspace(lo, hi, _ADDON_TABLE_N)
    c = _ADDON_SPLINE_CAP
    vals = c * np.tanh(s(grid) / c)
    shift = float(np.mean(_TableFactor(grid, vals)(_norm_grid(20000))))
    params = {
        "coeffs": np.asarray(s.params["coeffs"]).tolist(),
        "order": s.params["order"],
        "lo": lo,
        "hi": hi,
        "centre": s.params["centre"],
        "scale": s.params["scale"],
        "cap": c,
        "shift": shift,
    }
    return _TableFactor(grid, vals - shift, params)


class _InteractionForm(_Immutable):
    """``g(u, v) = (sum_r f_r(u) h_r(v) - centre) / scale`` (or tanh(u v))."""

    def __init__(self, form, pairs, centre, scale, params):
        self.form = form
        self.pairs = None if pairs is None else tuple(tuple(p) for p in pairs)
        self.centre = float(centre)
        self.scale = float(scale)
        self.params = params
        self._freeze()

    def __setstate__(self, state):
        # Normalise containers, so an older pickle (pairs as a list) cannot load
        # with mutable structure that every shared reference would see.
        state = dict(state)
        if state.get("pairs") is not None:
            state["pairs"] = tuple(tuple(p) for p in state["pairs"])
        super().__setstate__(state)

    def __call__(self, u, v):
        if not (isinstance(u, float) and isinstance(v, float)):
            # Integer arrays would wrap in u * v before tanh.
            u = np.asarray(u, dtype=float)
            v = np.asarray(v, dtype=float)
            if u.ndim == 0 and v.ndim == 0:
                u, v = float(u), float(v)
        if self.pairs is None:
            if isinstance(u, float):
                raw = _tanh(u * v)
            else:
                # tanh(+-inf) = +-1 is the right limit; only the product overflows.
                with np.errstate(over="ignore"):
                    raw = _tanh(u * v)
        else:
            raw = sum(f(u) * h(v) for f, h in self.pairs)
        return (raw - self.centre) / self.scale


def _make_interaction_form(form, rng, spline_grid=8):
    """One random bounded ``g(u, v)`` of ``form``, centred, unit sd on N(0,1)^2.

    Works on scalars (the simulator's inner loop) and arrays. ``g.params`` holds
    everything drawn, plus ``sup``: the largest |g| sampled on a 401 x 401 grid
    over the spline clip box [-4, 4]^2 (a sampled bound: it can miss a table knot,
    measured within 0.1% of the exact maximum). Moments come from a fine 1-D quantile grid (separable forms,
    ``sum_r f_r(u) h_r(v)``: exact up to quadrature) or a 2-D one (``tanh_prod``);
    a coarse 2-D grid misses enough of a local spline to leave ~10% scale error and
    a visible main effect.
    """
    params = {"form": form}
    pairs = None  # separable forms: [(f_r, h_r)]
    if form == "prod":
        pairs = [(_tanh, _tanh)]
    elif form == "tanh_prod":
        pass
    elif form == "gate":
        k = float(rng.uniform(2.0, 6.0))
        params["k"] = k
        pairs = [(_tanh, _ScaledTanh(0.5 * k))]
    elif form in ("spl_prod", "spl_lowrank"):
        rank = 1 if form == "spl_prod" else 3
        pairs = [
            (
                _addon_spline_factor(rng, spline_grid),
                _addon_spline_factor(rng, spline_grid),
            )
            for _ in range(rank)
        ]
        params["splines"] = [[f.params, h.params] for f, h in pairs]
    else:
        raise ValueError(f"interaction form must be one of {INTERACTION_FORMS}")

    if pairs is None:
        mu, m2 = _tanh_prod_moments()
    else:
        q = _norm_grid(20000)
        F = np.array([f(q) for f, _h in pairs])
        H = np.array([h(q) for _f, h in pairs])
        mu = float(F.mean(axis=1) @ H.mean(axis=1))
        m2 = float(np.sum((F @ F.T / q.size) * (H @ H.T / q.size)))
    sd = math.sqrt(max(m2 - mu * mu, 0.0))
    if not sd > 1e-8:
        # A flat draw would be a term in name only.
        raise ValueError(f"interaction form {form!r} drew a flat function")
    params.update(centre=mu, scale=sd)
    g = _InteractionForm(form, pairs, mu, sd, params)
    box = np.linspace(-4.0, 4.0, 401)
    params["sup"] = float(np.abs(g(box[:, None], box[None, :])).max())
    return g


def _draw_interaction_addon(
    links, seed, frac, shared_frac, forms, strength, dep_coeffs, spline_grid=8
):
    """Interaction terms added on top of any mechanism's main effects.

    Two kinds, both built on parents the target already has (the ground-truth edge
    set is unchanged):

    * **independent**: each target with >= 2 cross-parent variables gets, with
      probability ``frac``, one term g(p_a, p_b) on two of them, its own g;
    * **shared driver**: each unordered parent-variable pair (a, b) that is a parent
      pair of >= 2 targets is selected with probability ``shared_frac``; ONE g then
      feeds every such target, each with its own coefficient. Children of one
      effect-modified driver is the case an additive nuisance cannot condition
      away: the unfitted g sits in both residuals. The children use one common
      ``(lag_a, lag_b)`` -- the one most of them have -- so those terms are the
      SAME series; a child without it uses its own lags (``exact`` in the spec).

    Every selection and draw comes from a substream keyed by the target, the pair,
    or the (pair, child) (``_stream(seed, "interaction_addon", kind, ...)``), with
    the selection uniform drawn first. So raising ``frac`` / ``shared_frac`` only
    ADDS terms (nested), and a term's draw does not depend on which other terms
    exist.

    Coefficients are ``strength * c / sqrt(K_j)``, ``c`` from the dependency pool,
    ``K_j`` the number of terms target ``j`` would get with both fractions at 1 --
    a fixed property of the graph, so the scaling never changes when a fraction
    moves (nesting holds), while a hub with many candidate pairs does not
    accumulate interaction variance without bound.

    Returns ``(interaction_links, spec, term_funcs)``: records
    ``(((a, -la), (b, -lb)), coeff, g)``, the JSON-able spec, and the term
    functions in ``spec["terms"]`` order.
    """
    by_var = {}
    for j, plist in links.items():
        cross = {}
        for it, _c, _f in plist:
            i = int(it[0])
            if i != int(j):
                cross.setdefault(i, []).append((i, int(it[1])))
        by_var[int(j)] = cross

    def _lagged(r, j, var):
        items = by_var[j][var]
        return items[int(r.integers(len(items)))]

    def _form(r):
        name = forms[int(r.integers(len(forms)))]
        return name, _make_interaction_form(name, r, spline_grid)

    pairs = {}
    for j in sorted(by_var):
        vs = sorted(by_var[j])
        for x in range(len(vs)):
            for y in range(x + 1, len(vs)):
                pairs.setdefault((vs[x], vs[y]), []).append(j)
    shared_cands = {p: ch for p, ch in sorted(pairs.items()) if len(ch) >= 2}
    eligible = [j for j in sorted(by_var) if len(by_var[j]) >= 2]
    k_max = {j: 0 for j in by_var}
    for j in eligible:
        k_max[j] += 1
    for children in shared_cands.values():
        for j in children:
            k_max[j] += 1

    out = {int(j): [] for j in links}
    terms, drivers = [], {}
    for (a, b), children in shared_cands.items():
        r = _stream(seed, "interaction_addon", 1, a, b)
        if not r.random() < shared_frac:
            continue
        sid = f"{a}-{b}"  # stable whatever else is selected
        name, g = _form(r)
        if r.random() < 0.5:  # role order matters for gate / splines
            a, b = b, a
        count = {}
        for j in children:
            for ia in by_var[j][a]:
                for ib in by_var[j][b]:
                    count[(ia, ib)] = count.get((ia, ib), 0) + 1
        best = max(count.values())
        tied = sorted(k for k, v in count.items() if v == best)
        ref = tied[int(r.integers(len(tied)))]
        drivers[sid] = {
            "form": name,
            "a": a,
            "b": b,
            "params": copy.deepcopy(g.params),
            "children": list(children),
        }
        for j in children:
            rj = _stream(seed, "interaction_addon", 3, min(a, b), max(a, b), j)
            exact = ref[0] in by_var[j][a] and ref[1] in by_var[j][b]
            ita, itb = ref if exact else (_lagged(rj, j, a), _lagged(rj, j, b))
            coeff = strength * float(rj.choice(dep_coeffs)) / math.sqrt(k_max[j])
            out[j].append(((ita, itb), coeff, g))
            terms.append((j, ita, itb, coeff, name, g, sid, exact))

    for j in eligible:
        r = _stream(seed, "interaction_addon", 2, j)
        if not r.random() < frac:
            continue
        vs = sorted(by_var[j])
        a, b = (vs[int(k)] for k in r.choice(len(vs), size=2, replace=False))
        name, g = _form(r)
        ita, itb = _lagged(r, j, a), _lagged(r, j, b)
        coeff = strength * float(r.choice(dep_coeffs)) / math.sqrt(k_max[j])
        out[j].append(((ita, itb), coeff, g))
        terms.append((j, ita, itb, coeff, name, g, None, None))

    term_funcs = [t[5] for t in terms]
    spec = {
        "frac": float(frac),
        "shared_frac": float(shared_frac),
        "forms": list(forms),
        "strength": float(strength),
        "n_eligible_targets": len(eligible),
        "n_eligible_shared_pairs": len(shared_cands),
        "n_independent_terms": sum(1 for t in terms if t[6] is None),
        "n_shared_drivers": len(drivers),
        "n_shared_terms": sum(1 for t in terms if t[6] is not None),
        "n_shared_terms_exact": sum(1 for t in terms if t[7]),
        "max_terms_per_target": max((len(v) for v in out.values()), default=0),
        # Shared parameters once per driver; terms point at them by shared_id.
        "drivers": drivers,
        "terms": [
            {
                "target": int(j),
                "a": [int(ita[0]), int(ita[1])],
                "b": [int(itb[0]), int(itb[1])],
                "coeff": float(c),
                "form": name,
                "shared_id": sid,
                "exact": exact,
                "k_max": k_max[j],
                **({} if sid is not None else {"params": copy.deepcopy(g.params)}),
            }
            for j, ita, itb, c, name, g, sid, exact in terms
        ],
    }
    return out, spec, term_funcs


def _addon_realised_stats(X, spec, term_funcs, max_lag):
    """Realised sd of each add-on term, and each target's interaction share.

    The forms are unit-sd on N(0,1)^2, but endogenous parents are neither
    standardised nor independent, so the realised scale differs (measured 0.15 to
    1+); recorded so results can be stratified by the signal actually present.
    """
    n = X.shape[0]
    lo = max(max_lag, 1)
    # The rows these statistics describe, so a sliced bundle cannot silently
    # carry statistics of observations it no longer has.
    spec["realised_stats_T"] = int(n)
    if n - lo < 2:
        # Too short to measure; None rather than NaN keeps the meta strict JSON.
        for t in spec["terms"]:
            t["sd_realised"] = None
        spec["interaction_sd_share"] = []
        return
    totals = {}
    for t, g in zip(spec["terms"], term_funcs):
        (ia, la), (ib, lb) = t["a"], t["b"]
        term = g(X[lo + la : n + la, ia], X[lo + lb : n + lb, ib])
        t["sd_realised"] = float(np.std(term))
        j = t["target"]
        totals[j] = totals.get(j, 0.0) + t["coeff"] * term
    # A list of records, not an int-keyed dict: JSON turns int keys into strings,
    # so lookups would differ between a fresh bundle and its cached copy.
    spec["interaction_sd_share"] = [
        {"target": int(j), "share": float(np.std(tot) / (np.std(X[lo:, j]) + 1e-12))}
        for j, tot in sorted(totals.items())
    ]


def generate_scp(
    n_vars: int,
    T: int,
    seed: int,
    *,
    mechanism: str = "linear",
    topology: str = "scp",
    noise_regime: str = "gaussian",
    density: str = "sparse",
    max_lag: int = 3,
    contemp_fraction: float = 0.0,
    confound_fraction: float = 0.0,
    confounder_plan: Optional[list] = None,
    scale_frac: float = 0.0,
    mlp_hidden: int = 8,
    interaction_strength: float = 1.0,
    spline_grid: int = 8,
    standardize: bool = True,
    n_links: Optional[int] = None,
    topology_kwargs: Optional[Dict] = None,
    max_tries: int = 50,
    max_mean_ratio: float = 30.0,
    min_mechanism_gain: float = 0.02,
    min_scale_activity: float = 0.05,
    min_scale_points: int = 50,
    require_interaction_feasible: Optional[bool] = None,
    interaction_frac: float = 0.0,
    interaction_shared_frac: float = 0.0,
    interaction_forms=_DEFAULT_ADDON_FORMS,
    interventions=None,
    auto_range: Optional[Tuple[float, float]] = None,
    no_self_frac: float = 0.0,
    coupling_scale: float = 1.0,
):
    """Random SCP with mechanism, topology, noise regime and latents on one call.

    The axes divide in two. ``topology``, ``n_vars``, ``density``, ``max_lag``,
    ``contemp_fraction``, ``n_links``, ``auto_range``, ``no_self_frac`` and
    ``coupling_scale`` *are* the graph: comparisons across them are
    between-structure, the way ``n_vars`` is. ``mechanism``,
    ``noise_regime``, ``scale_frac`` and ``confound_fraction`` are applied on
    top of one fixed draw, so comparisons along them are paired -- the same
    ``seed`` gives the identical graph and coefficients whichever you pick.

    One exception, and it is not optional to know about. ``confound_fraction``
    is paired across ``mechanism`` and across noise regimes that leave the
    ground truth unchanged, but not against ``scale_frac`` or entry into the
    decoupled regime: latent eligibility is read off a ground truth that
    includes variance-only edges, so changing them changes which nodes can be
    hidden. Measured at d=8, ``confound_fraction=0.4``, same seed: gaussian
    hid ``[3, 5]`` while ``scale_frac=0.45`` hid ``[2, 4]`` -- different
    observed variables in what was meant to be one paired comparison. For such
    a design build a shared plan with
    :func:`~causalts.synthetic_data.confounding.make_confounding_plan` and pass
    it as ``confounder_plan`` to every condition.

    Stationarity is enforced on a *linear surrogate*: structure is drawn with
    ``"lin"`` in every slot and rejected or rescaled on spectral radius before
    mechanisms are assigned. A spectral radius is not defined for an MLP
    mechanism, so this both keeps the guard meaningful and keeps it identical
    across mechanisms. The realised sample is then checked for finiteness and
    bounded magnitude.

    Parameters
    ----------
    mechanism : str, one of :data:`MECHANISM_NAMES`
        Link nonlinearity ``f`` in ``x_j(t) = sum coeff * f(x_i(t-lag)) + noise``.
        ``linear`` is ``f(x)=x`` everywhere; ``preset`` draws from
        :data:`DEFAULT_FUNC_NAMES`; ``mlp``
        gives every cross edge its own random tanh network; ``threshold`` gives
        each a random kink (the only non-smooth family); ``spline`` gives each a
        random B-spline whose wiggliness is set by ``spline_grid``, the only
        family with a genuine difficulty dial; ``interaction`` keeps
        linear main effects and adds cross-parent products, which is the one
        family that is not additive in the parents.

        The default is ``linear``. ``preset`` was the default and is no longer
        recommended: its ``nl1`` is ``clip(x, -50, 50) + 0.5*clip**2``, which is
        both superlinear (so the linear surrogate cannot bound it) and flat past
        ``|x| = 50``. Centring and scaling the pool does not remove the hard
        clip -- it only changes the constant the edge collapses to -- so
        ``preset`` both diverges on some seeds and, worse, drifts into a
        late-time regime where a scored edge is exactly constant. The
        late-window guard now rejects those, at the cost of a materially higher
        rejection rate. The other families are saturating (``tanh``, clipped
        spline) or gain-capped (``threshold``) and reject nothing over 8 regimes
        x 20 seeds.
    topology : {"scp", "scale_free", "erdos_renyi", "small_world"}
        ``scp`` places a random link budget uniformly; the rest are the named
        graph families.
    noise_regime : str
        One of :data:`NOISE_REGIMES`, or ``"heteroscedastic_decoupled"`` -- see
        ``scale_frac``.
    scale_frac : float
        Per-target in-degree of **variance-only** edges, as a fraction of the
        ``n_vars - 1`` possible sources: each target gets exactly
        ``round(scale_frac * (n_vars - 1))`` distinct variance-only parents, or
        the seed is rejected. It is not a fraction of the cross edges, and the
        count is constant across targets on purpose -- a varying scale in-degree
        is readable off a single residual statistic. Active when
        ``noise_regime="heteroscedastic_decoupled"``. These edges enter the
        ground truth and carry no mean signal, so only a test sensitive to
        conditional variance can find them. Plain ``heteroscedastic`` cannot:
        there ``g`` is a function of ``f``, so variance signal only ever sits on
        edges that already carry mean signal.
    min_scale_activity : float
        Reject the seed unless every variance-only edge moves ``log sigma`` by
        at least this standard deviation, measured conditionally on the other
        scale parents of the same target. Catches both a parent that barely
        varies and one that is an affine function of its co-parents, which is
        not separately identifiable from observational data. A separate knob
        from ``min_mechanism_gain`` because it is a different quantity on a
        different scale -- sharing one number between a slope ratio and a
        log-scale standard deviation was meaningless.
    min_scale_points : int
        Minimum usable observations behind that measurement.
    confound_fraction : float
        Fraction of the feasible latent CAPACITY removed as latent confounders,
        via :func:`~causalts.synthetic_data.confounding.apply_confounding` --
        not a fraction of the eligible forks, which is not satisfiable once
        every latent must keep two observed children. Raises
        :class:`DegenerateSCPError` if it would remove nothing.
    confounder_plan : list of int, optional
        Shared latent priority order from
        :func:`~causalts.synthetic_data.confounding.make_confounding_plan`.
        REQUIRED for a paired joint design: see the pairing note above.
    min_mechanism_gain : float
        Reject the seed unless every cross edge's mechanism varies at least
        this much, as ``sd(f(x_i)) / sd(x_i)`` on the realised support. Set to
        ``0`` to disable. Variance-only edges have their own floors, see
        ``min_scale_activity``.

        This is an ANTI-DEGENERACY guard, not a detectability guarantee. It
        deliberately ignores the coefficient, the target's residual noise,
        collinearity with the other parents, and T -- all of which detectability
        depends on. So it can admit an edge that is hard or impossible to find
        at realistic T (an MLP that is flat across the central 90% of its
        parent's support still passes on the strength of its tails), and it can
        reject a strong bounded effect whose parent happens to be wide
        (``tanh`` on a parent with sd 100 scores ~0.01). Stratify results by a
        signal-to-noise measure if difficulty matters; do not read a passing
        gain as "this edge is findable". See :func:`_flattest_mechanism_gain`
        and :func:`_scale_edge_activity`.
    interaction_frac : float
        Interaction add-on, usable with any ``mechanism`` except
        ``"interaction"``: each target with >= 2 cross-parent variables gets, with
        this probability, one bounded interaction term g(p_a, p_b) on two of its
        parents, added to its unchanged main effects. Default 0: off, and the
        bundle is identical to one generated without the argument. A graph where
        no requested kind of term can exist raises :class:`DegenerateSCPError`;
        a fraction below 1 can still select nothing by chance, which is accepted
        (``meta["n_interaction_terms"] == 0``) so that seed sets nest across
        fractions.
    interaction_shared_frac : float
        Shared-driver add-on: each parent-variable pair that is a parent pair of
        >= 2 targets is selected with this probability, and ONE g of it then
        feeds all those targets, each with its own coefficient. Default 0 (off).
    interaction_forms : tuple of str
        Pool the add-on draws g from, a subset of :data:`INTERACTION_FORMS`.

        Add-on terms use parents a target already has, so the ground truth is
        unchanged; they come from their own RNG streams, so for a fixed seed the
        graph, main effects and noise draws are the same with the add-on on or
        off (a paired comparison), and raising either fraction only adds terms.
        Term coefficients are ``interaction_strength * c / sqrt(K_j)``, ``c`` a
        draw from the dependency-coefficient pool and ``K_j`` the number of terms
        target ``j`` would get with both fractions at 1 (a fixed graph property,
        so hubs do not pile up interaction variance and nesting holds);
        With the add-on on, ``interaction_strength`` must lie in [1e-6, 1e6]. In state-dependent
        noise regimes (``heteroscedastic``, ``history_dependent``,
        ``heteroscedastic_decoupled``) the noise scale depends on the trajectory,
        terms included, so pairing holds for the random shocks but not the
        realised noise. The terms are
        recorded in ``interaction_links`` and in ``meta["interaction_addon"]``
        (present only when the add-on is on); R_do-style consumers that only
        simulate ``links`` must skip such bundles, as ``n_interaction_terms`` > 0
        signals.
    auto_range : (float, float), optional
        Range for the lag-1 self-loop (AR) coefficients, each drawn uniformly
        from ``[low, high]``; needs ``-1 < low <= high < 1`` and
        ``max_lag >= 1``. A draw of exactly 0 (``auto_range=(0, 0)``) means no
        self-loop, in ``links`` and ``ground_truth`` alike, and is refused under
        ``noise_regime="history_dependent"`` as ``no_self_frac`` is. Default ``None``: the self-loops the structure draw
        gives, from :class:`SCPGraphGenerator`'s pool (``(0.30, 0.79)`` sparse,
        ``(0.15, 0.50)`` dense) and shrunk with every other coefficient when
        the spectral-radius guard fires -- so ``None`` is not the same as
        passing that pool.
    no_self_frac : float
        Fraction of the variables, ``round(no_self_frac * n_vars)`` of them,
        with NO lag-1 self-loop: removed from ``links`` and ``ground_truth``.
        The set is a prefix of one permutation per seed, so it is nested in the
        fraction. Needs ``max_lag >= 1``, and is refused under
        ``noise_regime="history_dependent"``, whose noise scale depends on each
        variable's own previous value whatever the self-loop. Default 0.
    coupling_scale : float
        Multiplier on every cross-edge (non-self) coefficient in ``links``,
        lagged and contemporaneous: the effect size. In ``[1e-6, 1e6]``;
        default 1. It scales the additive main effects only: the product
        terms of ``mechanism="interaction"`` and of the interaction add-on keep
        their own size (set by ``interaction_strength``), and variance-only
        edges (``scale_frac``) are not scaled either. So on interaction or
        decoupled-variance bundles ``coupling_scale`` is not the whole effect
        size; scale ``interaction_strength`` alongside it if that is wanted.

        These three are structural axes, like ``density``: for one setting,
        mechanism and noise-regime comparisons are paired exactly as above. At
        their defaults they draw nothing, and the bundle is identical to one
        generated without them. Otherwise they are applied to the structure
        the default guard produced, from their own RNG streams, so the
        cross-edge skeleton, the mechanism draws and the noise shocks are those
        of the default bundle for the same seed; only the coefficients, the
        removed self-loops and the realised trajectory change.
        ``meta["coefficient_knobs"]`` records the setting, the variables left
        without a self-loop (``no_self_vars``) and the default bundle's radius
        (``spectral_radius_default``); ``meta["spectral_radius"]`` is then the
        radius after the knobs. ``no_self_vars`` are indices in the FULL
        system: with ``confound_fraction > 0`` some may be hidden, so map them
        to ``df`` / ``ground_truth`` columns with ``full_to_observed``. The
        coefficients are never
        rescaled: a setting whose linear surrogate has spectral radius >= 1
        raises :class:`UnstableSCPError`, and the realised-sample checks below
        apply as usual, so strong AR or coupling raises the rejection rate
        rather than being quietly damped. Rejection is per seed, so seed sets
        can differ across settings; intersect them with
        :func:`select_common_seeds` for a matched design.
    interventions : list of dict, optional
        Interventional blocks, simulated on the realised DGP after the
        observational sample. Default ``None``: off, and the bundle is identical
        to one generated without the argument. Each dict describes one block --
        targets, type (``"hard"``, ``"mechanism"``, ``"shift"``, ``"noise"``),
        strength, length, off-target leak, switched-off edges, onset -- see
        :func:`~causalts.synthetic_data.interventions.canonical_interventions`
        for the keys and :mod:`~causalts.synthetic_data.interventions` for the
        semantics. Blocks come from their own RNG stream, one substream per
        block, so the observational sample, ground truth and pre-existing meta
        entries are unchanged by them, and appending blocks (or truncating the
        list) never changes the blocks kept; streams are keyed by position, so
        deleting a block from the middle redraws every block after it. Explicit
        targets are indices in the full variable space; a target that
        ``confound_fraction`` hid, or a block that cannot be realised on this
        graph, raises :class:`DegenerateSCPError`; a block whose equations are
        not stationary or whose trajectory diverges raises
        :class:`UnstableSCPError` (catch :class:`RejectedSCPError` to skip the
        seed). With interventions on the
        bundle also carries ``interventional`` (one entry per block: ``df`` in
        the observational standardisation, ``ground_truth_block`` -- that
        block's direct graph, observed variables only -- plus its realised
        record, whose ``removed_edges`` lists the cells of the FULL graph the
        block cut and so may name latent variables; filter by ``var_names`` to
        compare with ``ground_truth_block``. ``uninformative_edges``, in the
        same space, lists edges still in the block's equations that its data
        cannot show -- the out-edges of a constant-clamped target, which never
        varies -- for a scorer to exclude; only exact constancy is flagged, so
        at extreme strengths, e.g. a randomised assignment of amplitude near
        ``1e-6`` sds or a mechanism factor near ``1/1001``, the block truth can
        hold edges too weak to detect),
        ``ground_truth_total_effect`` and ``total_effect_pairs`` (ancestry
        through any interior, latent or observed; see
        :func:`~causalts.synthetic_data.interventions.ancestor_graphs`), and
        ``meta["interventions"]``. On a confounded bundle the total-effect
        fields are not ``ground_truth_ancestral``, which closes only through
        latent interiors; that field and ``confounded_pairs`` describe the
        observational regime only -- a block that severs a target also cuts
        the target's latent confounding.
    max_mean_ratio : float
        Ignored; kept so existing call sites keep working. It would trigger
        adaptive coefficient damping, which this function refuses -- see
        ``Raises``.

    Returns
    -------
    dict
        ``df``, ``max_lag``, ``links``, ``ground_truth``, ``var_names``,
        ``name``, ``meta``, ``weights`` -- plus the extra ground-truth variants
        from ``apply_confounding`` when ``confound_fraction > 0``.

        Also ``func_map``, ``interaction_links``, ``scale_links``,
        ``standardize_center`` and ``standardize_scale``: together with ``links``
        these are the realised DGP, enough to regenerate the data rather than
        merely describe it. With the interaction add-on on, also
        ``interaction_addon_funcs``: the term functions in
        ``meta["interaction_addon"]["terms"]`` order (used by
        :func:`subsample_scp` to recompute the realised statistics).

    Raises
    ------
    UnstableSCPError
        If the realised sample diverges. The coefficients are deliberately never
        rescaled to rescue it -- that would make the DGP depend on ``mechanism``
        and ``noise_regime`` and break pairing. Skip the seed instead.
    """
    # Validate before generating. An out-of-range "fraction" would change the
    # graph SIZE rather than fail: contemp_fraction=1.2 returned 54 cross edges
    # against a link budget of 11, and n_links=-1 returned 209.
    if T <= 0:
        raise ValueError(f"T must be positive, got {T}")
    if n_vars < 1:
        raise ValueError(f"n_vars must be >= 1, got {n_vars}")
    if max_lag < 0:
        raise ValueError(f"max_lag must be >= 0, got {max_lag}")
    for name, value in (
        ("contemp_fraction", contemp_fraction),
        ("confound_fraction", confound_fraction),
        ("scale_frac", scale_frac),
    ):
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be in [0, 1], got {value}")
    if n_links is not None:
        max_pairs = n_vars * (n_vars - 1) // 2
        if not isinstance(n_links, (int, np.integer)) or n_links < 0:
            raise ValueError(f"n_links must be a non-negative integer, got {n_links!r}")
        if topology != "scp" and n_links > max_pairs:
            # One direction per pair in the named skeletons, so this is the
            # ceiling, rather than clamping silently (46 requested -> 45).
            raise ValueError(
                f"n_links={n_links} exceeds the {max_pairs} available pairs for "
                f"n_vars={n_vars} with topology={topology!r}, which places at "
                f"most one edge per pair."
            )
        if topology == "scp":
            # The generator's own limit (N(N-1), or N(N-1)/2 at max_lag=0),
            # checked up front in this function's parameter names.
            check_link_budget(
                n_vars, n_links, max_lag, "n_vars", "n_links", " (topology='scp')"
            )

    def _real(value):
        # A real scalar as a float, or None: rejects bools, strings, arrays and
        # integers too large for a float.
        if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, float, np.integer, np.floating)
        ):
            return None
        try:
            return float(value)
        except OverflowError:
            return None

    if auto_range is not None:
        try:
            lo_ar, hi_ar = (_real(v) for v in auto_range)
        except (TypeError, ValueError):
            lo_ar = hi_ar = None
        if lo_ar is None or hi_ar is None:
            raise ValueError(
                f"auto_range must be a (low, high) pair of floats, got {auto_range!r}"
            )
        if not (-1.0 < lo_ar <= hi_ar < 1.0):
            raise ValueError(
                f"auto_range must satisfy -1 < low <= high < 1, got {auto_range!r}"
            )
        auto_range = (lo_ar, hi_ar)
    for name, value in (
        ("no_self_frac", no_self_frac),
        ("coupling_scale", coupling_scale),
    ):
        if _real(value) is None:
            raise ValueError(f"{name} must be a real number, got {value!r}")
    no_self_frac, coupling_scale = _real(no_self_frac), _real(coupling_scale)
    if not 0.0 <= no_self_frac <= 1.0:
        raise ValueError(f"no_self_frac must be in [0, 1], got {no_self_frac}")
    # Same bounds as interaction_strength: a tiny scale underflows to zero
    # coefficients on edges the ground truth still lists, a huge one overflows
    # the spectral-radius computation.
    if not 1e-6 <= coupling_scale <= 1e6:
        raise ValueError(f"coupling_scale must be in [1e-6, 1e6], got {coupling_scale}")
    if no_self_frac > 0 and noise_regime == "history_dependent":
        # ARCH(1) on the variable's own previous value: every variable depends
        # on itself at lag 1 through its variance, self-loop or not, so the
        # ground truth would drop an edge the data carry.
        raise ValueError(
            "no_self_frac > 0 is not supported with "
            "noise_regime='history_dependent', whose noise scale depends on "
            "each variable's own previous value"
        )
    if (auto_range is not None or no_self_frac > 0) and max_lag < 1:
        # Self-loops sit at lag 1, so max_lag=0 has none to set or remove.
        raise ValueError(
            "auto_range and no_self_frac act on the lag-1 self-loops and need "
            f"max_lag >= 1, got max_lag={max_lag}"
        )
    coef_knobs = auto_range is not None or no_self_frac > 0 or coupling_scale != 1.0
    if topology == "scale_free" and n_vars < 3:
        raise ValueError(f"topology='scale_free' needs n_vars >= 3, got {n_vars}")
    if topology == "small_world" and n_vars < 3:
        raise ValueError(f"topology='small_world' needs n_vars >= 3, got {n_vars}")
    # One validator for the add-on keywords, shared with the experiment cache keys.
    _addon_kw = canonical_interaction_addon(
        interaction_frac,
        interaction_shared_frac,
        interaction_forms,
        interaction_strength,
        mechanism=mechanism,
    )
    interaction_frac = _addon_kw["interaction_frac"]
    interaction_shared_frac = _addon_kw["interaction_shared_frac"]
    interaction_forms = _addon_kw["interaction_forms"]
    # The float the cache keys name, for mechanism="interaction" too: a float16
    # strength and its float value otherwise shared a key and differed in the data.
    interaction_strength = _addon_kw["interaction_strength"]
    addon = interaction_frac > 0 or interaction_shared_frac > 0
    int_spec = canonical_interventions(
        interventions, n_vars=n_vars, T=T, max_lag=max_lag
    )

    decoupled = noise_regime == "heteroscedastic_decoupled"
    # Homoscedastic base for the decoupled regime, not the mean-coupled one.
    # With "heteroscedastic" here, a target that had no scale parents got
    # variance driven by its own conditional mean, so raising scale_frac
    # switched each newly touched target's whole noise model rather than only
    # adding an edge to it -- measured corr(|mean|, |residual|) = 0.45 on
    # supposedly variance-only-free targets. The sweep then confounded "more
    # variance-only edges" with "a different noise process".
    sim_regime = "gaussian" if decoupled else noise_regime
    if sim_regime not in _REGIME_IDX:
        raise ValueError(
            f"noise_regime must be one of {NOISE_REGIMES} "
            f"or 'heteroscedastic_decoupled', got {noise_regime!r}"
        )
    if decoupled and scale_frac <= 0:
        raise ValueError(
            "noise_regime='heteroscedastic_decoupled' needs scale_frac > 0, "
            "otherwise it is identical to 'heteroscedastic'"
        )
    if topology != "scp" and max_lag < 1:
        # The named helper always gives each node a lag-1 AR self-link, and
        # _links_to_gt only keeps lags 0..max_lag, so max_lag=0 returned a
        # bundle whose links and ground_truth disagreed -- measured 11 links
        # against 6 ground-truth edges. Refuse rather than return the two.
        raise ValueError(
            f"topology={topology!r} needs max_lag >= 1: the named families "
            f"carry a lag-1 AR backbone that a lag-0 ground truth cannot "
            f"represent, so links and ground_truth would disagree."
        )
    if decoupled and max_lag < 1:
        # Scale-edge candidates are drawn from lags 1..max_lag, so max_lag=0
        # produced ZERO variance-only edges while still labelling the bundle
        # "heteroscedastic_decoupled". Refuse rather than return an empty
        # promise; contemporaneous scale parents are not implemented.
        raise ValueError(
            "noise_regime='heteroscedastic_decoupled' needs max_lag >= 1: "
            "variance-only edges are drawn at lags 1..max_lag, so max_lag=0 "
            "would silently yield none. Contemporaneous scale parents are not "
            "implemented."
        )
    if sim_regime == "history_dependent" and max_lag < 1:
        # ARCH(1): each variable's noise scale depends on its own previous
        # value, a lag-1 self-dependence that a lag-0 ground truth cannot
        # hold, so data and ground_truth would disagree.
        raise ValueError(
            "noise_regime='history_dependent' needs max_lag >= 1: its noise "
            "scale depends on each variable's own previous value, which a "
            "max_lag=0 ground truth cannot represent."
        )
    gen = SCPGraphGenerator(n_vars=n_vars, max_lag=max_lag, density=density)
    auto = gen._arange_inclusive(*gen.auto_range, gen.step).tolist()
    dep = (
        gen._arange_inclusive(*gen.dep_pos_range, gen.step).tolist()
        + gen._arange_inclusive(*gen.dep_neg_range, gen.step).tolist()
    )

    # --- structure: mechanism-independent, guarded on the linear surrogate ---
    struct_rng = _stream(seed, "structure")
    if n_links is None and topology == "scp":
        lb, ub = (
            gen._default_links_bounds_dense(n_vars)
            if density == "dense"
            else gen._default_links_bounds(n_vars)
        )
        n_links_use = int(struct_rng.integers(lb, ub + 1))
    else:
        n_links_use = n_links

    # Default False, and deliberately not keyed on ``mechanism``: a structural
    # option has to be passed identically to every condition in a paired
    # comparison, or it stops being structural. Setting it True gives the
    # interaction-feasible graph population; it is then the caller's job to use
    # the same value for every mechanism being compared.
    need_interaction_feasible = bool(require_interaction_feasible)
    links, n_realised, structure_attempt = None, None, None
    for attempt in range(max_tries):
        if topology == "scp":
            # Derive the two 32-bit seeds this helper needs from the named
            # stream, so they inherit its collision-freedom instead of the
            # affine arithmetic, which wraps modulo 2**32.
            sseq = _stream(seed, "structure", attempt)
            gseed = int(sseq.integers(2**32))
            nseed = int(sseq.integers(2**32))
            cand, _noises = generate_structural_causal_process(
                N=n_vars,
                L=n_links_use,
                max_lag=max_lag,
                dependency_funcs=["lin"],
                auto_coeffs=auto,
                dependency_coeffs=dep,
                contemp_fraction=contemp_fraction,
                seed=gseed,
                noise_seed=nseed,
            )
            n_realised = sum(
                1 for j, pl in cand.items() for (i, _l), _c, _f in pl if i != j
            )
        else:
            cand, n_realised = _draw_topology_links(
                topology,
                n_vars,
                max_lag,
                seed,
                attempt,
                auto,
                dep,
                topology_kwargs,
                contemp_fraction=contemp_fraction,
                n_links=n_links,
            )
        # Bisection, not a one-shot ``target/sr`` rescale: past max_lag == 1 the
        # companion eigenvalues are not linear in the multiplier, so the
        # one-shot version undershot (0.68 realised against a 0.85 target).
        sr = _spectral_radius_contemp(cand, n_vars)
        if sr > gen.max_spectral_radius:
            cand = _scale_to_spectral_radius(cand, gen.max_spectral_radius, n_vars)
            sr = _spectral_radius_contemp(cand, n_vars)
        # Interaction feasibility is never inferred from ``mechanism``: this
        # condition depends only on structural arguments, and a seed whose
        # structure cannot carry a product term is rejected below rather than
        # redrawn. Rejection is paired; redrawing is not.
        #
        # Redrawing for every mechanism conditions the whole graph population on
        # a two-cross-parent target, which makes n_vars=1, n_vars=2 and
        # n_links=0 impossible though the argument validation permits them.
        # Redrawing only for the interaction mechanism makes the structure
        # attempt count mechanism-dependent, so one seed yields different graphs
        # under "linear" and "interaction" (8/80 seeds at d=6 scp, 73/80 at d=6
        # erdos_renyi) -- and select_common_seeds cannot catch that, since it
        # intersects on acceptance rather than on realised structure.
        if need_interaction_feasible and not _has_interaction_target(cand):
            continue
        links, spectral_radius, structure_attempt = cand, sr, attempt
        break
    if links is None:
        # A RejectedSCPError subclass, not a bare RuntimeError: structure
        # exhaustion is a rejected SEED, and select_common_seeds intersects on
        # RejectedSCPError, so the bare version slipped past it and the seed
        # stayed in a paired comparison it could not participate in. Still a
        # RuntimeError by inheritance, so existing handlers are unaffected.
        raise StructuralInfeasibleSCPError(
            f"generate_scp: no structure with a two-cross-parent target in "
            f"{max_tries} attempts (n_vars={n_vars}, seed={seed}, "
            f"topology={topology!r}, density={density!r}). The graph is too "
            f"sparse for any target to have two cross parents; raise n_links, "
            f"n_vars, or use density='dense'."
        )

    # --- AR backbone and effect size: off unless asked for, own stream ---
    coef_spec = None
    if coef_knobs:
        links, no_self_vars = _apply_coefficient_knobs(
            links, n_vars, seed, auto_range, no_self_frac, coupling_scale
        )
        if no_self_vars and noise_regime == "history_dependent":
            # Reached through auto_range=(0, 0): the up-front no_self_frac
            # check cannot see a self-loop removed by a zero draw.
            raise ValueError(
                "removing self-loops is not supported with "
                "noise_regime='history_dependent', whose noise scale depends on "
                f"each variable's own previous value (auto_range={auto_range} "
                f"drew a zero self-loop for variables {no_self_vars})"
            )
        coef_spec = {
            # A list, not a tuple, so the meta survives a JSON round trip.
            "auto_range": list(auto_range) if auto_range is not None else None,
            "no_self_frac": no_self_frac,
            "coupling_scale": coupling_scale,
            "no_self_vars": no_self_vars,
            "spectral_radius_default": spectral_radius,
        }
        spectral_radius = _spectral_radius_contemp(links, n_vars)
        if spectral_radius >= 1.0:
            # Refuse rather than rescale: pulling the radius back down would
            # undo the very coefficients the knobs set.
            raise UnstableSCPError(
                f"generate_scp: auto_range={auto_range}, "
                f"no_self_frac={no_self_frac}, coupling_scale={coupling_scale} "
                f"give a nonstationary linear surrogate (spectral radius "
                f"{spectral_radius:.3f} >= 1; n_vars={n_vars}, seed={seed}). "
                f"Skip the seed or lower the coefficients."
            )

    # --- mechanisms and scale edges, from their own RNGs ---
    mech_rng = _stream(seed, "mechanism")
    links, func_map, n_mech = _assign_mechanisms(
        links, mechanism, mech_rng, mlp_hidden, spline_grid
    )
    inter_rng = _stream(seed, "interaction")
    interaction_links, n_inter = (
        _draw_interaction_terms(links, inter_rng, dep, interaction_strength)
        if mechanism == "interaction"
        else (None, 0)
    )
    if mechanism == "interaction" and n_inter == 0:
        # Product terms need a target with >= 2 cross parents; sparse small
        # graphs often have none (72/100 accepted bundles at d=3). Such a
        # bundle IS the linear mechanism, and scoring it as "interaction"
        # silently dilutes the condition with cases it does not test.
        raise DegenerateSCPError(
            f"mechanism='interaction' produced no interaction terms "
            f"(n_vars={n_vars}, seed={seed}): no target has two cross parents, "
            f"so this bundle is identical to mechanism='linear'. Skip the seed "
            f"or use more variables / a denser graph."
        )
    addon_spec = None
    if addon:
        interaction_links, addon_spec, addon_funcs = _draw_interaction_addon(
            links,
            seed,
            interaction_frac,
            interaction_shared_frac,
            interaction_forms,
            interaction_strength,
            dep,
            spline_grid,
        )
        n_inter = addon_spec["n_independent_terms"] + addon_spec["n_shared_terms"]
        possible = (interaction_frac > 0 and addon_spec["n_eligible_targets"] > 0) or (
            interaction_shared_frac > 0 and addon_spec["n_eligible_shared_pairs"] > 0
        )
        if not possible:
            # Structural: no requested kind of term can exist in this graph, so the
            # bundle would be the base mechanism under an add-on label. It depends on
            # which fractions are on, not on their values, so rejecting keeps the
            # nesting across fraction values. (Zero terms by chance at a fraction
            # below 1 is accepted: rejecting it would make the seed set depend on
            # the fraction; check ``n_interaction_terms``.)
            kinds = " or ".join(
                kind
                for kind, on in (
                    ("target with two cross parents", interaction_frac > 0),
                    ("shared parent pair", interaction_shared_frac > 0),
                )
                if on
            )
            raise DegenerateSCPError(
                f"interaction add-on requested but this graph has no {kinds} "
                f"(n_vars={n_vars}, seed={seed}); the bundle would be identical to "
                f"mechanism={mechanism!r}. Skip the seed or use a denser graph."
            )
    if any(
        rec[1] == 0.0 or not math.isfinite(rec[1])
        for recs in (interaction_links or {}).values()
        for rec in recs
    ):
        # A positive strength small enough to underflow (5e-324) zeroes every
        # coefficient: the bundle is the base mechanism under an interaction label
        # and a different cache name.
        raise ValueError(
            f"interaction_strength={interaction_strength!r} gives zero or non-finite "
            f"interaction coefficients; use a strength of ordinary magnitude"
        )

    scale_rng = _stream(seed, "scale")
    scale_links, n_scale, n_scale_candidates = _draw_scale_edges(
        links, n_vars, max_lag, scale_frac if decoupled else 0.0, scale_rng, dep
    )
    if decoupled and n_scale == 0:
        # Candidate exhaustion: every permissible (cause, effect, lag) triple is
        # already a mean edge. Returning a bundle labelled "decoupled" with no
        # variance-only edges in it is the failure mode this regime exists to
        # avoid.
        raise ValueError(
            f"noise_regime='heteroscedastic_decoupled' produced no variance-only "
            f"edges (n_vars={n_vars}, max_lag={max_lag}, seed={seed}): every "
            f"candidate (cause, effect, lag) triple is already a mean edge. "
            f"Use more variables, a larger max_lag, or a sparser graph."
        )

    # --- simulate ---
    # NO adaptive damping. Rescaling the coefficients because a realised sample
    # looks bad makes the rescale a function of the mechanism and the noise
    # regime, which silently breaks the pairing this generator exists to give
    # and pulls the realised spectral radius away from its target. The
    # structural guard above is the only knob; a seed it cannot handle is
    # rejected loudly. Measured cost of the strictness: 0 rejections over
    # 7 mechanisms x 8 regimes x 20 seeds.
    sim_rng = _stream(seed, "simulation", _REGIME_IDX[sim_regime])
    heavy = sim_regime in ("student_t", "heteroscedastic", "history_dependent")
    scale_log_offset = None
    if n_scale or n_inter:
        X, scale_log_offset = simulate_scp_with_scale_edges(
            links,
            scale_links,
            n_vars,
            max_lag,
            T,
            sim_regime,
            sim_rng,
            func_map,
            interaction_links=interaction_links,
            return_offsets=True,
        )
    else:
        X = simulate_scp_with_noise(
            links, n_vars, max_lag, T, sim_regime, sim_rng, func_map
        )
    stds = X.std(axis=0)
    # Heavy-tailed and variance-modulating regimes legitimately produce large
    # excursions; rejecting a trajectory for having them would truncate the very
    # distribution the regime exists to test. Only divergence is rejected.
    if (
        not np.all(np.isfinite(X))
        or np.abs(X).max() > (1e9 if heavy else 1e6)
        or stds.min() < 1e-6
    ):
        raise UnstableSCPError(
            f"generate_scp: unstable sample (n_vars={n_vars}, seed={seed}, "
            f"mechanism={mechanism!r}, topology={topology!r}, "
            f"noise_regime={noise_regime!r}); max|x|={np.abs(X).max():.3g}. "
            f"Skip this seed rather than rescaling it -- a rescale would make "
            f"the coefficients depend on the mechanism and the regime."
        )
    sd_ratio = float(stds.max() / max(stds.min(), 1e-12))
    if sd_ratio > (400.0 if heavy else 100.0):
        raise IllConditionedSCPError(
            f"generate_scp: variables differ wildly in scale (sd ratio "
            f"{sd_ratio:.0f}; n_vars={n_vars}, seed={seed}, "
            f"mechanism={mechanism!r}, noise_regime={noise_regime!r}). The "
            f"trajectory is finite -- max|x|={np.abs(X).max():.3g} -- so this "
            f"is a difficulty filter, not instability."
        )

    flattest = _flattest_mechanism_gain(X, links, func_map, max_lag)
    late = _late_window_gain(X, links, func_map, max_lag)
    if min(flattest, late) < min_mechanism_gain:
        raise DegenerateSCPError(
            f"generate_scp: a ground-truth edge's mechanism is flat on the "
            f"realised support (whole-sample gain {flattest:.2e}, worst late "
            f"window {late:.2e}, floor {min_mechanism_gain:g}; n_vars={n_vars}, "
            f"seed={seed}, mechanism={mechanism!r}, "
            f"noise_regime={noise_regime!r}). Scoring against this graph would "
            f"count an undetectable edge as a false negative for every method. "
            f"Skip the seed."
        )
    scale_active, n_scale_points = _scale_edge_activity(X, scale_links, max_lag)
    if n_scale and (
        scale_active < min_scale_activity or n_scale_points < min_scale_points
    ):
        raise DegenerateSCPError(
            f"generate_scp: a variance-only ground-truth edge carries no usable "
            f"signal (conditional log-scale contribution {scale_active:.3g} < "
            f"{min_scale_activity:g} over {n_scale_points} points, floor "
            f"{min_scale_points}; n_vars={n_vars}, seed={seed}, "
            f"noise_regime={noise_regime!r}). Either the parent barely varies "
            f"on the realised support, or it is an affine function of this "
            f"target's other scale parents and the two direct effects are not "
            f"separately identifiable. Skip the seed."
        )

    if addon_spec is not None:
        _addon_realised_stats(X, addon_spec, addon_funcs, max_lag)

    centre = X.mean(axis=0)
    spread = X.std(axis=0) + 1e-12
    X_raw = X
    if standardize:
        X = (X - centre) / spread

    var_names = [f"X{i}" for i in range(n_vars)]
    gt = gen._links_to_gt(links, n_vars, max_lag)
    # Variance-only edges are real causal edges and belong in the ground truth.
    for j, plist in scale_links.items():
        for (i, lagneg), _c, _f in plist:
            gt[i, j, -lagneg] = 1

    bundle = {
        "df": pd.DataFrame(X, columns=var_names),
        "max_lag": max_lag,
        "links": links,
        "noises": None,
        "ground_truth": gt,
        "var_names": var_names,
        "name": f"{topology}/{mechanism}/{noise_regime} (d={n_vars})"
        + (
            f" +interactions(frac={interaction_frac!r}, "
            f"shared={interaction_shared_frac!r})"
            if addon
            else ""
        )
        + (
            f" +coefficients(auto_range={auto_range!r}, "
            f"no_self_frac={no_self_frac!r}, coupling_scale={coupling_scale!r})"
            if coef_knobs
            else ""
        ),
        # Everything needed to reproduce the realised DGP, not just describe it:
        # ``links`` holds the coefficients that were actually simulated (there is
        # no post-hoc damping any more) and ``func_map`` resolves the ``"mlp_3"``
        # style names inside them, which a caller otherwise cannot. The random
        # mechanisms are closures, so the bundle is reconstructive IN MEMORY but
        # not picklable; each carries a ``.params`` dict (weights, knots,
        # thresholds, centre, scale) for archival reproducibility.
        "func_map": func_map,
        "interaction_links": interaction_links,
        "scale_links": scale_links,
        # The calibrated per-target log-scale offsets. Part of the realised
        # DGP, not a derived quantity: they are the solution of a numerical
        # fixed point, so without them the bundle cannot be reproduced except
        # by rerunning the calibration algorithm itself.
        "scale_log_offset": scale_log_offset,
        "standardize_center": centre,
        "standardize_scale": spread,
        "meta": {
            "mechanism": mechanism,
            "topology": topology,
            "noise_regime": noise_regime,
            "density": density,
            # Requested and realised, separately: a named topology produces
            # whatever its family parameter gives, which can differ from the
            # request (1/5/50 requested -> 26/26/26 realised).
            "n_links": n_links_use,
            "n_links_requested": n_links,
            "n_cross_edges_realised": n_realised,
            # Counts every randomly-drawn mechanism edge -- mlp, threshold or
            # spline.
            "n_random_mechanism_edges": n_mech,
            "n_scale_edges": n_scale,
            # Per-target in-degree, and the total it implies. Constant across
            # targets by construction, and EQUAL to the request on every
            # accepted bundle -- candidate exhaustion is now a rejection, not a
            # shortfall, so these two never disagree. Both are kept because a
            # silent divergence between them was the original defect.
            "scale_in_degree": ((n_scale // n_vars) if (decoupled and n_scale) else 0),
            "n_scale_requested": (
                max(1, int(round(scale_frac * (n_vars - 1)))) * n_vars
                if decoupled
                else 0
            ),
            "n_scale_candidates": n_scale_candidates,
            "n_interaction_terms": n_inter,
            "scale_links": scale_links,
            "contemp_fraction": contemp_fraction,
            "spectral_radius": spectral_radius,
            # Which draw the structure came from. A mechanism-dependent value
            # here means a mechanism-dependent graph population, i.e. a pairing
            # failure.
            "structure_attempt": structure_attempt,
            "standardized": standardize,
            "seed": int(seed),
        },
        "weights": None,
    }
    if coef_spec is not None:
        bundle["meta"]["coefficient_knobs"] = coef_spec
    if addon:
        bundle["meta"]["interaction_addon"] = addon_spec
        # The term functions in meta["interaction_addon"]["terms"] order, so
        # subsample_scp can recompute the realised statistics on a prefix.
        bundle["interaction_addon_funcs"] = addon_funcs

    if confound_fraction > 0:
        from .confounding import apply_confounding

        bundle = apply_confounding(
            bundle, confound_fraction, seed=seed, confounder_plan=confounder_plan
        )
        # A positive fraction that hides nothing is the "interaction mechanism
        # with zero interaction terms" failure again: the bundle is labelled
        # confounded, is identical to the unconfounded one, and silently
        # dilutes the condition. Common on small graphs -- 86/120 accepted
        # seeds at d=3, 57/120 at d=4 -- so it has to be rejected here rather
        # than discovered in the results. The post-processing utility itself
        # stays permissive; this is the benchmark-facing entry point.
        if bundle["n_confounders"] == 0:
            # Two different causes, and saying the wrong one sends the caller
            # looking at their graph when the real problem is their argument.
            why = (
                "the supplied confounder_plan is empty"
                if confounder_plan is not None and not list(confounder_plan)
                else "no node is a fork that can be hidden while keeping two "
                "observed children"
            )
            raise DegenerateSCPError(
                f"confound_fraction={confound_fraction} removed no variables "
                f"(n_vars={n_vars}, seed={seed}): {why}, so this bundle is "
                f"identical to the unconfounded one. Use more variables, a "
                f"denser graph, or a non-empty plan."
            )
    if int_spec is not None:
        observed = list(bundle.get("observed_indices", range(n_vars)))
        blocks, records = simulate_intervention_blocks(
            int_spec,
            seed=seed,
            stream=_stream,
            links=links,
            func_map=func_map,
            interaction_links=interaction_links,
            scale_links=scale_links,
            scale_log_offset=scale_log_offset,
            n_vars=n_vars,
            max_lag=max_lag,
            regime=sim_regime,
            X_obs=X_raw,
            observed=observed,
            heavy=heavy,
            errors=(DegenerateSCPError, UnstableSCPError),
            spectral_radius=_spectral_radius_contemp,
        )
        obs_names = list(bundle["var_names"])
        entries = []
        for Xb, rec in zip(blocks, records):
            graph = rec.pop("_graph")
            base_graph = rec.pop("_base_graph")
            if not np.array_equal(base_graph, gt != 0):
                raise AssertionError(
                    "interventions: the simulated equations disagree with "
                    "ground_truth; the per-block graphs would be wrong"
                )
            Zb = (Xb - centre) / spread if standardize else Xb
            entries.append(
                {
                    "df": pd.DataFrame(Zb[:, observed], columns=obs_names),
                    # This block's direct truth, observed variables only. A
                    # latent-mediated path is not an edge here, as in
                    # ground_truth for the observational df.
                    "ground_truth_block": graph[np.ix_(observed, observed)],
                    **copy.deepcopy(rec),
                }
            )
        bundle["interventional"] = entries
        # Total-effect truth, over the FULL graph and then restricted to the
        # observed variables: a path through ANY interior, latent or observed,
        # is ancestry. Not `ground_truth_ancestral` (confounded bundles), which
        # closes only through latent interiors.
        lagged, pairs = ancestor_graphs(gt)
        bundle["ground_truth_total_effect"] = lagged[np.ix_(observed, observed)]
        bundle["total_effect_pairs"] = pairs[np.ix_(observed, observed)]
        bundle["meta"]["interventions"] = {
            "spec": [
                {
                    **blk,
                    "targets": (
                        list(blk["targets"])
                        if isinstance(blk["targets"], tuple)
                        else blk["targets"]
                    ),
                    "edges_off": [list(e) for e in blk["edges_off"]],
                }
                for blk in int_spec
            ],
            "blocks": copy.deepcopy(records),
        }
        bundle["name"] = bundle["name"] + f" +interventions({len(blocks)} blocks)"
    return bundle


def subsample_scp(bundle, T, restandardize=False):
    """Take the first ``T`` rows of a bundle.

    For a sample-size curve, generate ONE bundle at the largest T and slice it
    with this, rather than calling :func:`generate_scp` once per T.

    Two reasons, both measured. The raw trajectory is already an exact prefix --
    ``generate_scp(6, 300, s, standardize=False)`` equals the first 300 rows of
    the ``T=1000`` call to the bit -- but ``standardize=True`` recomputes the
    mean and sd from whatever sample it was given, so the standardised prefix
    differs by up to 0.24. A T-curve built that way is not "the same data plus
    more observations", and the transform uses observations from the future of
    any train/test split. Second, acceptance is data-dependent: at T=300 / 1000
    / 5000 the accepted seed sets differ, so calling per T silently changes the
    graph population along the very axis being measured.

    The recommended workflow is to build the bundle with ``standardize=False``
    and slice raw prefixes, which are exact by construction. Keeping the
    maximum-T standardisation makes the numerical rows nested but hands the
    shorter sample location and scale estimated from ITS OWN FUTURE. That is
    harmless for an exactly affine-invariant test and not harmless for the many
    that are not -- kernel bandwidths, neighbour distances and regularisation
    all move with scale.

    Parameters
    ----------
    bundle : dict
        A bundle from :func:`generate_scp`.
    T : int
        Number of rows to keep. Must not exceed the bundle's length.
    restandardize : bool
        Re-derive the transform from the prefix alone, so no information from
        beyond row ``T`` enters. Only meaningful for a standardised bundle;
        with ``standardize=False`` the rows are raw either way.

    Returns
    -------
    dict
        A shallow copy with ``df`` truncated. ``links``, ``ground_truth`` and
        ``func_map`` are shared, unchanged.

    Notes
    -----
    Interventional blocks are not re-derived from the prefix. Their sizes
    (shift, clamp level, randomised-assignment mean and amplitude, off-target
    leak) and the records' ``obs_mean``,
    ``obs_sd``, ``mean_shift_sd``, ``sd_ratio`` and ``L_ref`` were set against
    the full observational sample, and their length is unchanged, so they
    differ from ``generate_scp(T=T, interventions=...)``; ``restandardize``
    changes only their units. ``meta["interventions_calibrated_on_T"]`` records
    the sample length they were calibrated on.
    """
    n = len(bundle["df"])
    if not 0 < T <= n:
        raise ValueError(f"T must be in (0, {n}], got {T}")
    out = dict(bundle)
    df = bundle["df"].iloc[:T].reset_index(drop=True)
    out["meta"] = dict(bundle["meta"])
    if restandardize and bundle["meta"].get("standardized"):
        # Compose back to RAW coordinates. Storing the second-stage mean and sd
        # is wrong: they map the already-standardised prefix, not the raw
        # trajectory, so the bundle described a transform that could not
        # reconstruct its own data (measured max|diff| 0.9393). With
        # Z = (X - c0)/s0 and Z' = (Z - c1)/s1, the raw-coordinate parameters
        # are c0 + s0*c1 and s0*s1. ddof=0 throughout, matching the generator;
        # DataFrame.std defaults to ddof=1 and would introduce a second,
        # quieter inconsistency.
        c1 = df.to_numpy().mean(axis=0)
        s1 = df.to_numpy().std(axis=0) + 1e-12
        df = (df - c1) / s1
        # Prefer the observed-space arrays when present: a bundle from
        # apply_confounding has the latent columns dropped from df but keeps the
        # full-length transform, and the two do not broadcast together.
        #
        # Whichever key is READ must also be the one WRITTEN, or the next call
        # reads a stale transform -- writing only the unqualified keys pins
        # ``standardize_center_observed`` at its pre-subsample value, and a
        # second restandardised prefix then reconstructs to 0.1832 rather than
        # to machine precision.
        observed_keys = "standardize_center_observed" in bundle
        ckey = "standardize_center_observed" if observed_keys else "standardize_center"
        skey = "standardize_scale_observed" if observed_keys else "standardize_scale"
        c0 = np.asarray(bundle[ckey], dtype=float)
        s0 = np.asarray(bundle[skey], dtype=float)
        out[ckey] = c0 + s0 * c1
        out[skey] = s0 * s1
        out["meta"]["restandardized_on_prefix"] = True
        if "interventional" in bundle:
            # Interventional blocks share the observational transform, so they
            # take the same second stage; otherwise they would stay in the old
            # units while df moved. Their rows are not sliced: T applies to the
            # observational sample only.
            out["interventional"] = [
                {**e, "df": (e["df"] - c1) / s1} for e in bundle["interventional"]
            ]
    out["df"] = df
    out["meta"]["subsampled_from"] = n
    if "interventional" in bundle:
        out["meta"]["interventions_calibrated_on_T"] = bundle["meta"].get(
            "interventions_calibrated_on_T", n
        )
    if "interaction_addon" in bundle["meta"]:
        out["meta"]["interaction_addon"] = _addon_stats_on_prefix(bundle, T)
    return out


def _addon_stats_on_prefix(bundle, T):
    """A copy of the add-on spec with its realised statistics on the first T rows.

    Recomputed from the raw prefix when the bundle holds the term functions and its
    columns are the full variable space; otherwise (a confounded bundle drops latent
    columns the terms may read) the statistics are cleared, never left describing
    rows the bundle no longer has.
    """
    spec = copy.deepcopy(bundle["meta"]["interaction_addon"])
    funcs = bundle.get("interaction_addon_funcs")
    vals = bundle["df"].to_numpy()[:T]
    full_space = "observed_indices" not in bundle
    if funcs is not None and full_space and len(funcs) == len(spec["terms"]):
        if bundle["meta"].get("standardized"):
            vals = vals * np.asarray(bundle["standardize_scale"]) + np.asarray(
                bundle["standardize_center"]
            )
        _addon_realised_stats(vals, spec, funcs, int(bundle["max_lag"]))
    else:
        for t in spec["terms"]:
            t["sd_realised"] = None
        spec["interaction_sd_share"] = []
        spec["realised_stats_T"] = None
    return spec


def select_common_seeds(conditions, seeds, *, report=False, **common):
    """Seeds that :func:`generate_scp` accepts under EVERY condition.

    Rejection is data-dependent, so the accepted seed set differs by mechanism,
    by noise regime and by T. Comparing conditions on their own accepted sets
    compares different graph populations; this returns the intersection, which
    is the only set on which a paired comparison is a paired comparison.

    Be aware of what that costs, and report it. The common subset is not a
    random sample of the original population -- it is selected toward graphs
    that survive every condition, which in an audit of 100 preset seeds across
    8 regimes meant lower spectral radius (0.789 vs 0.846) and fewer links
    (12.2 vs 14.5) than the excluded seeds. The estimand becomes "performance
    on graphs stable and non-degenerate under all compared conditions", and
    that should be stated rather than left implicit. Pass ``report=True`` to
    get the comparison alongside the seed list.

    Parameters
    ----------
    conditions : list of dict
        Keyword overrides, one dict per condition, each merged over ``common``.
    seeds : iterable of int
        Candidate seeds.
    report : bool
        Also return a dict comparing selected against excluded seeds.
    **common
        Arguments shared by every condition, e.g. ``n_vars``, ``T``.

    Returns
    -------
    list of int, or (list of int, dict)
    """
    seeds = list(seeds)
    kept, rejections = [], {}
    for seed in seeds:
        ok = True
        for cond in conditions:
            kwargs = {**common, **cond}
            # EVERY condition is evaluated, with no early break: recording only
            # the first failure made the map depend on condition order -- 14 of
            # 16 rejected seeds changed their recorded reason when the list was
            # reversed, even though the kept set was identical. The key is the
            # condition's own content, not its position in the list.
            key = (seed, tuple(sorted((k, repr(v)) for k, v in cond.items())))
            try:
                generate_scp(seed=seed, **kwargs)
            except RejectedSCPError as exc:
                rejections[key] = type(exc).__name__
                ok = False
        if ok:
            kept.append(seed)
    if not report:
        return kept

    # Structural statistics come from a CONDITION-INDEPENDENT draw, not from
    # whichever condition happened to succeed first. Collecting them inside the
    # loop made the report depend on condition ORDER: on 40 preset seeds across
    # 8 regimes, gaussian-first and pnl-first returned the identical kept set
    # but dropped-seed mean link counts of 13.75 and 16.00, because a seed
    # rejected by the first condition never contributed any statistics.
    radius, links_n = {}, {}
    for seed in seeds:
        try:
            b = generate_scp(seed=seed, **{**common, "mechanism": "linear"})
        except RejectedSCPError:
            continue
        radius[seed] = b["meta"]["spectral_radius"]
        links_n[seed] = sum(len(v) for v in b["links"].values())
    dropped = [s for s in seeds if s not in set(kept)]
    summary = {
        "n_candidates": len(seeds),
        "n_kept": len(kept),
        "dropped": dropped,
        # (seed, condition index) -> exception name, so the rejection pattern
        # can be inspected rather than summarised away.
        "rejections": rejections,
        # Only seeds that got at least one successful draw have stats.
        "mean_radius_kept": (
            float(np.mean([radius[s] for s in kept])) if kept else float("nan")
        ),
        "mean_radius_dropped": (
            float(np.mean([radius[s] for s in dropped if s in radius]))
            if any(s in radius for s in dropped)
            else float("nan")
        ),
        "mean_links_kept": (
            float(np.mean([links_n[s] for s in kept])) if kept else float("nan")
        ),
        "mean_links_dropped": (
            float(np.mean([links_n[s] for s in dropped if s in links_n]))
            if any(s in links_n for s in dropped)
            else float("nan")
        ),
    }
    return kept, summary


def generate_noise_scp(
    n_vars: int,
    T: int,
    seed: int,
    noise_regime: str = "gaussian",
    max_lag: int = 5,
    func_map: Optional[Dict[str, Callable]] = None,
    standardize: bool = True,
):
    """Random SCP data under a specified NOISE / MECHANISM regime.

    The graph, coefficients and mechanism functions are drawn ONCE via
    :class:`SCPGraphGenerator` (regime-independent) so every regime — including
    the ``gaussian`` control — shares the identical structure and only the NOISE
    differs. That fixed graph is then re-simulated with the requested regime via
    :func:`simulate_scp_with_noise`. A stationarity guard damps coefficients if a
    heavy-tailed / heteroscedastic regime would otherwise blow up.

    If ``standardize`` (default), each variable is z-scored (a single global
    linear rescale, so the time-varying variance of the heteroscedastic / ARCH
    regimes is preserved). This centers the large DC offsets the ``nl_sq``/
    ``nl_abs`` mechanisms can produce under heavy-tailed regimes and puts every
    regime on a comparable scale, so method differences reflect noise *shape*
    rather than raw magnitude.

    Parameters
    ----------
    n_vars : int
        Number of variables.
    T : int
        Number of rows to simulate.
    seed : int
        Random seed. The graph depends on it only, not on ``noise_regime``.
    noise_regime : str, default "gaussian"
        One of ``NOISE_REGIMES``: ``"gaussian"``, ``"laplace"``,
        ``"student_t"``, ``"uniform"``, ``"exponential"``,
        ``"heteroscedastic"``, ``"history_dependent"`` (needs ``max_lag >= 1``)
        or ``"pnl"``.
    max_lag : int, default 5
        Maximum lag of a link.
    func_map : dict, optional
        Mechanism name -> callable (default: the shipped ``DEFAULT_FUNC_MAP``).
    standardize : bool, default True
        z-score each variable (see above).

    Returns
    -------
    dict
        The same bundle shape as :meth:`SCPGraphGenerator.sample` (``df``,
        ``max_lag``, ``links``, ``ground_truth``, ``var_names``, ``name``,
        ``meta``, ``weights``) so runners can treat it interchangeably.
    """
    if noise_regime not in _REGIME_IDX:
        raise ValueError(f"noise_regime must be one of {NOISE_REGIMES}")
    if noise_regime == "history_dependent" and max_lag < 1:
        # Same lag-1 self-dependence as in generate_scp.
        raise ValueError(
            "noise_regime='history_dependent' needs max_lag >= 1: its noise "
            "scale depends on each variable's own previous value, which a "
            "max_lag=0 ground truth cannot represent."
        )
    fmap = func_map if func_map is not None else DEFAULT_FUNC_MAP

    # Draw the stable graph + ground truth once, regime-independently.
    # max_tries mirrors run_paper_baselines (10000) so no seed is silently
    # dropped — dropped seeds would shrink n below the Wilcoxon significance
    # floor (n>=6) downstream.
    gen = SCPGraphGenerator(n_vars=n_vars, max_lag=max_lag, func_map=fmap)
    base = gen.sample(seed=seed, T=max(2500, T), max_tries=10000)
    links, gt = base["links"], base["ground_truth"]

    reg_rng = np.random.default_rng(seed * 7919 + _REGIME_IDX[noise_regime] * 101 + 1)
    factor = 1.0
    X = None
    for _ in range(6):
        cand = simulate_scp_with_noise(
            SCPGraphGenerator._rescale_links(links, factor),
            n_vars,
            max_lag,
            T,
            noise_regime,
            reg_rng,
            fmap,
        )
        if np.all(np.isfinite(cand)) and np.abs(cand).max() < 1e4:
            stds = cand.std(axis=0)
            if stds.min() > 1e-6 and stds.max() / stds.min() < 50.0:
                X = cand
                break
        factor *= 0.85  # damp and retry for stability
    if X is None:
        raise RuntimeError(
            f"generate_noise_scp: could not stabilize {noise_regime!r} "
            f"(d={n_vars}, seed={seed})"
        )

    X = X[:T]
    if standardize:
        X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-12)

    var_names = [f"X{i}" for i in range(n_vars)]
    df = pd.DataFrame(X, columns=var_names)
    return {
        "df": df,
        "max_lag": max_lag,
        # The coefficients the returned df was actually simulated from. The
        # stability loop damps by ``factor`` before simulating, so returning the
        # undamped draw describes a process that produced no observation here --
        # on a damped seed every coefficient is off by 1/factor. Damping is
        # rare (2/96 bundles over 8 regimes x 12 seeds, both at 0.85) and
        # regime-dependent, which is why generate_scp refuses to damp at all;
        # ``meta["stability_factor"]`` still records that it happened.
        "links": SCPGraphGenerator._rescale_links(links, factor),
        "ground_truth": gt,
        "var_names": var_names,
        "name": f"SCP Noise={noise_regime} (d={n_vars})",
        "meta": {
            **base.get("meta", {}),
            "noise_regime": noise_regime,
            "stability_factor": factor,
            "standardized": standardize,
        },
        "weights": None,
    }


def lorenz96(seed=42, T=1000, N=10, F=10.0, dt=0.1, obs_noise=0.1, burn_in=1000):
    """Lorenz-96 model with multiplicative interactions.

    ODE: dx_i/dt = (x_{i+1} - x_{i-2}) * x_{i-1} - x_i + F

    Each variable x_i has 4 causal parents at lag 1: x_{i-2}, x_{i-1}, x_i, x_{i+1}
    (cyclic boundary). Mechanism is multiplicative — violates additive assumptions.
    Used as a robustness benchmark for causal discovery methods.

    Parameters match the CUTS+ implementation (Cheng et al., 2024):
    F=10, dt=0.1, obs_noise=0.1, burn_in=1000, scipy odeint integrator.

    Parameters
    ----------
    seed : int
    T : int
        Number of time steps returned (after burn-in).
    N : int
        Number of variables.
    F : float
        Forcing constant (F=10 is standard chaotic regime).
    dt : float
        Integration step.
    obs_noise : float
        Std of additive Gaussian observation noise.
    burn_in : int
        Integration steps to discard as transient.

    Returns
    -------
    dict with 'df' [T, N], 'ground_truth' [N, N, 2], 'max_lag' (=1), 'weights' (None)
    """
    from scipy.integrate import odeint

    rng = np.random.default_rng(seed)

    def _rhs(x_state, t, F_val):
        p = len(x_state)
        dxdt = np.zeros(p)
        for i in range(p):
            dxdt[i] = (
                (x_state[(i + 1) % p] - x_state[(i - 2) % p]) * x_state[(i - 1) % p]
                - x_state[i]
                + F_val
            )
        return dxdt

    x0 = rng.standard_normal(N) * 0.01
    t_span = (
        np.arange(T + burn_in) * dt
    )  # exact dt steps so data is reproducible across different T values
    X = odeint(_rhs, x0, t_span, args=(F,))
    X += rng.normal(scale=obs_noise, size=X.shape)
    data = X[burn_in:]

    var_names = [f"X{i}" for i in range(N)]
    df = pd.DataFrame(data, columns=var_names)

    G = np.zeros((N, N, 2), dtype=np.int8)
    for i in range(N):
        G[(i - 2) % N, i, 1] = 1
        G[(i - 1) % N, i, 1] = 1
        G[i, i, 1] = 1
        G[(i + 1) % N, i, 1] = 1

    return {
        "df": df,
        "max_lag": 1,
        "ground_truth": G,
        "weights": None,
        "name": "Lorenz-96",
    }


# Yeast-glycolysis SDE parameters (Daniels & Nemenman 2015; Bellot et al. 2022),
# matching the reference generator in microsoft/causica SCOTCH
# (research_experiments/scotch/.../example_sdes/yeast_glycolysis.py).
_GLYCO_PARAMS = dict(
    k1=0.52,
    K1=100.0,
    K2=6.0,
    K3=16.0,
    K4=100.0,
    K5=1.28,
    K6=12.0,
    K=1.8,
    kappa=13.0,
    phi=0.1,
    q=4.0,
    A=4.0,
    N=1.0,
    J0=2.5,
)
# Physiological initial-condition ranges for the 7 species (SCOTCH generator).
_GLYCO_INIT_RANGES = np.array(
    [
        [0.15, 1.60],
        [0.19, 2.16],
        [0.04, 0.20],
        [0.10, 0.35],
        [0.08, 0.30],
        [0.14, 2.67],
        [0.05, 0.10],
    ]
)
# Ground-truth directed graph in [cause, effect] convention: entry [i, j] = 1
# iff species i appears in species j's drift equation (verified term-by-term
# against the drift below). Diagonal = self-dependence (AR self-loops at lag 1).
_GLYCO_GRAPH = np.array(
    [
        [1, 1, 0, 0, 0, 1, 0],
        [0, 1, 1, 0, 1, 0, 0],
        [0, 0, 1, 1, 0, 1, 0],
        [0, 0, 0, 1, 1, 0, 1],
        [0, 1, 1, 1, 1, 0, 0],
        [1, 1, 1, 1, 0, 1, 0],
        [0, 0, 0, 1, 0, 0, 1],
    ],
    dtype=np.int8,
)


def _glyco_drift(y, p):
    """Yeast-glycolysis drift f(y) for a single 7-D state (ported from the
    SCOTCH reference `YeastGlycolysisSDE.f`)."""
    d = np.empty(7)
    s = (p["K1"] * y[0] * y[5]) / (1.0 + (y[5] / p["k1"]) ** p["q"])
    d[0] = p["J0"] - s
    d[1] = 2.0 * s - p["K2"] * y[1] * (p["N"] - y[4]) - p["K6"] * y[1] * y[4]
    d[2] = p["K2"] * y[1] * (p["N"] - y[4]) - p["K3"] * y[2] * (p["A"] - y[5])
    d[3] = (
        p["K3"] * y[2] * (p["A"] - y[5])
        - p["K4"] * y[3] * y[4]
        - p["kappa"] * (y[3] - y[6])
    )
    d[4] = (
        p["K2"] * y[1] * (p["N"] - y[4]) - p["K4"] * y[3] * y[4] - p["K6"] * y[1] * y[4]
    )
    d[5] = -2.0 * s + 2.0 * p["K3"] * y[2] * (p["A"] - y[5]) - p["K5"] * y[5]
    d[6] = p["phi"] * p["kappa"] * (y[3] - y[6]) - p["K"] * y[6]
    return d


def glycolysis(seed=42, T=1000, noise_scale=0.05, dt=0.01, subsample=5, burn_in=2000):
    """Yeast glycolytic-oscillator SDE — a standard 7-variable SDE causal-
    discovery benchmark (Daniels & Nemenman 2015; used by SCOTCH, Wang et al.
    ICLR 2024, and Bellot et al. 2022).

    Integrated as a single trajectory via Euler-Maruyama (matching the SCOTCH
    generator's `method="euler"`, `dt=0.01`, diagonal constant diffusion
    `g = noise_scale`), then subsampled and standardized. NB: SCOTCH generates
    N=10 short series; we produce one long series suited to constraint-based
    time-series discovery (the SDE and its ground-truth graph are identical, so
    recovered-graph AUROC is comparable in spirit, not byte-identical protocol).

    Returns the standard dataset dict (``df``, ``ground_truth`` as a
    ``(7, 7, 2)`` [cause, effect, lag] array with the graph at lag 1,
    ``max_lag=1``).
    """
    rng = np.random.default_rng(seed)
    p = _GLYCO_PARAMS
    lo, hi = _GLYCO_INIT_RANGES[:, 0], _GLYCO_INIT_RANGES[:, 1]
    y = lo + (hi - lo) * rng.random(7)

    n_steps = burn_in + T * subsample
    sqrt_dt = np.sqrt(dt)
    out = np.empty((T, 7))
    k = 0
    for i in range(n_steps):
        y = y + _glyco_drift(y, p) * dt + noise_scale * sqrt_dt * rng.standard_normal(7)
        if i >= burn_in and (i - burn_in) % subsample == 0 and k < T:
            out[k] = y
            k += 1

    # Standardize per variable (SCOTCH normalizes; also stabilizes CI tests).
    out = (out - out.mean(axis=0)) / (out.std(axis=0) + 1e-9)
    df = pd.DataFrame(out, columns=[f"X{i}" for i in range(7)])

    G = np.zeros((7, 7, 2), dtype=np.int8)
    G[:, :, 1] = _GLYCO_GRAPH
    return {
        "df": df,
        "max_lag": 1,
        "ground_truth": G,
        "weights": None,
        "name": "Yeast-Glycolysis",
    }


def topology_scp(
    topology: str,
    seed: int,
    n_vars: int = 15,
    max_lag: int = 3,
    T: int = 500,
    dependency_funcs=DEFAULT_FUNC_NAMES,
    auto_range=(0.30, 0.79),
    dep_pos_range=(0.40, 0.89),
    dep_neg_range=(-0.40, -0.89),
    max_spectral_radius: float = 0.85,
    max_std_ratio: float = 20.0,
    max_tries: int = 200,
    ba_m: int = 2,
    er_p: float = 0.08,
    ws_k: int = 4,
    ws_p: float = 0.3,
    coef_pools: str = "legacy",
) -> dict:
    """Generate SCP time-series data with a structured graph topology.

    Topologies:

    - ``'scale_free'``  -- Barabasi-Albert hub-and-spoke (ba_m edges per new node)
    - ``'erdos_renyi'`` -- random directed graph (er_p edge probability)
    - ``'small_world'`` -- Watts-Strogatz clustered ring (ws_k neighbours,
      ws_p rewiring)

    Uses the same SCP coefficient pools, nonlinear functions, and stability
    checks as SCPGraphGenerator. Returns the same bundle format.

    Parameters
    ----------
    topology : str
        One of 'scale_free', 'erdos_renyi', 'small_world'.
    seed : int
        Random seed.
    n_vars : int
        Number of variables.
    max_lag : int
        Maximum lag depth.
    T : int
        Number of time steps.
    ba_m : int
        BA edges added per new node (scale_free density control).
    er_p : float
        ER edge probability (erdos_renyi density control).
    ws_k : int
        WS nearest neighbours (small_world density control). NetworkX joins
        each node to ``ws_k // 2`` neighbours on each side of the ring, so an
        odd ``ws_k`` builds the same graph as ``ws_k - 1``.
    ws_p : float
        WS rewiring probability.
    coef_pools : {'legacy', 'fixed'}, default 'legacy'
        How the coefficient pools are built from ``auto_range``,
        ``dep_pos_range`` and ``dep_neg_range``. ``'legacy'`` (default) keeps
        earlier releases' ``np.arange(lo, hi + 0.005, 0.01)``, so data is
        byte-identical for every seed; with the default downward
        ``dep_neg_range`` that pool is empty and **every cross edge is
        positive**, and a descending ``auto_range`` / ``dep_pos_range`` gives an
        empty pool. ``'fixed'`` builds all three pools inclusively in either
        direction, as ``SCPGraphGenerator.sample()`` does, so cross edges draw
        negative coefficients too. The wrappers (``scale_free``,
        ``erdos_renyi``, ``small_world`` and the ``_dense`` variants) forward it.
    """
    import networkx as nx

    rng = np.random.default_rng(seed)  # noqa: F841

    if coef_pools == "legacy":
        # Earlier releases' pools, kept byte-identical. dep_neg_range runs
        # downwards (-0.40 to -0.89), so its pool is empty: all cross edges > 0.
        auto_coeffs = np.arange(auto_range[0], auto_range[1] + 0.005, 0.01).tolist()
        pos_coeffs = np.arange(
            dep_pos_range[0], dep_pos_range[1] + 0.005, 0.01
        ).tolist()
        neg_coeffs = np.arange(
            dep_neg_range[0], dep_neg_range[1] + 0.005, 0.01
        ).tolist()
    elif coef_pools == "fixed":
        # Inclusive in either direction, as SCPGraphGenerator.sample() does.
        auto_coeffs = SCPGraphGenerator._arange_inclusive(*auto_range, 0.01).tolist()
        pos_coeffs = SCPGraphGenerator._arange_inclusive(*dep_pos_range, 0.01).tolist()
        neg_coeffs = SCPGraphGenerator._arange_inclusive(*dep_neg_range, 0.01).tolist()
    else:
        raise ValueError(f"coef_pools must be 'legacy' or 'fixed', got {coef_pools!r}")
    dep_coeffs = pos_coeffs + neg_coeffs
    func_list = list(_check_dependency_funcs(dependency_funcs, DEFAULT_FUNC_MAP))

    def _make_directed_edges(topo, n, attempt_rng):
        nx_seed = int(attempt_rng.integers(2**31))
        if topo == "scale_free":
            G_nx = nx.barabasi_albert_graph(n, m=ba_m, seed=nx_seed)
            edges = [(min(u, v), max(u, v)) for u, v in G_nx.edges()]
        elif topo == "erdos_renyi":
            G_nx = nx.erdos_renyi_graph(n, p=er_p, directed=True, seed=nx_seed)
            edges = [(u, v) for u, v in G_nx.edges() if u != v]
        elif topo == "small_world":
            G_nx = nx.watts_strogatz_graph(n, k=ws_k, p=ws_p, seed=nx_seed)
            edges = [(min(u, v), max(u, v)) for u, v in G_nx.edges()]
        else:
            raise ValueError(
                f"Unknown topology: {topo!r}. Choose from 'scale_free', 'erdos_renyi', 'small_world'."
            )
        return list(set(edges))

    attempt = 0
    target_sr = max_spectral_radius

    while attempt < max_tries:
        attempt_rng = np.random.default_rng(seed * 1009 + attempt)
        directed_edges = _make_directed_edges(topology, n_vars, attempt_rng)

        links = {j: [] for j in range(n_vars)}
        for j in range(n_vars):
            a = float(attempt_rng.choice(auto_coeffs))
            if a != 0.0:
                links[j].append(((int(j), -1), a, "lin"))
        for cause, effect in directed_edges:
            lag = int(attempt_rng.integers(1, max_lag + 1))
            coeff = float(attempt_rng.choice(dep_coeffs))
            func = str(attempt_rng.choice(func_list))
            if coeff != 0.0:
                links[effect].append(((int(cause), -lag), coeff, func))

        sr = SCPGraphGenerator._spectral_radius(links)
        if sr >= 1.0:
            links = SCPGraphGenerator._rescale_links(links, 0.6 / sr)
            sr = SCPGraphGenerator._spectral_radius(links)
        if sr > target_sr:
            links = SCPGraphGenerator._rescale_links(links, target_sr / sr)

        sim_seed = int((seed * 9176 + attempt) & 0xFFFFFFFF)
        sim_rng = np.random.RandomState(sim_seed)
        noises = []
        for _ in range(n_vars):
            sigma = float(attempt_rng.uniform(0.5, 2.0))

            def _make_noise(s, rng_ref=sim_rng):
                def noise(T):
                    return s * rng_ref.randn(T)

                return noise

            noises.append(_make_noise(sigma))

        from .structural_causal_processes import structural_causal_process

        data, nonstat = structural_causal_process(
            links,
            T=T,
            noises=noises,
            func_map=DEFAULT_FUNC_MAP,
            seed=sim_seed,
        )

        if not nonstat:
            stds = np.std(data, axis=0)
            if stds.min() > 1e-10 and stds.max() / stds.min() <= max_std_ratio:
                break
            target_sr = max(0.3, target_sr * 0.97)
        attempt += 1

    if attempt >= max_tries:
        raise RuntimeError(
            f"Failed to generate stationary {topology!r} process in {max_tries} attempts."
        )

    var_names = [f"X{i}" for i in range(n_vars)]
    df = pd.DataFrame(data, columns=var_names)
    gen = SCPGraphGenerator(n_vars=n_vars, max_lag=max_lag)
    gt = gen._links_to_gt(links, n_vars, max_lag)
    n_cross = len(directed_edges)
    possible = n_vars * (n_vars - 1) * max_lag
    edge_density = n_cross / possible if possible > 0 else 0.0

    # Degree stats from the undirected topology (cause+effect count per node)
    from collections import Counter

    deg_count = Counter()
    for u, v in directed_edges:
        deg_count[u] += 1
        deg_count[v] += 1
    degrees = [deg_count.get(i, 0) for i in range(n_vars)]
    mean_degree = sum(degrees) / n_vars if n_vars > 0 else 0.0
    max_degree = max(degrees) if degrees else 0

    return {
        "df": df,
        "max_lag": max_lag,
        "ground_truth": gt,
        "var_names": var_names,
        "weights": None,
        "meta": {
            "topology": topology,
            "n_cross_edges": n_cross,
            "edge_density": round(edge_density, 4),
            "mean_degree": round(mean_degree, 2),
            "max_degree": int(max_degree),
            "spectral_radius": round(
                float(SCPGraphGenerator._spectral_radius(links)), 4
            ),
            "seed_used": int(seed),
            "attempt": attempt,
        },
    }


def _topology_preset(name, topology, knob, value, seed, n_vars, T, kw):
    """Run ``topology_scp`` for a preset that fixes one density knob."""
    if knob in kw:
        # Without this check Python raises a bare "got multiple values for
        # keyword argument" TypeError from inside topology_scp.
        raise TypeError(
            f"{name}() fixes {knob}={value}, so it cannot be passed; to choose "
            f"{knob}, call topology_scp({topology!r}, seed=..., {knob}=...) instead"
        )
    return topology_scp(topology, seed=seed, n_vars=n_vars, T=T, **{knob: value}, **kw)


def scale_free(seed=42, n_vars=15, T=500, **kw):
    """Scale-free (Barabasi-Albert) sparse topology, ba_m=2.

    Other keyword arguments go to :func:`topology_scp`. ``ba_m`` is fixed by
    the preset; pass it to :func:`topology_scp` instead.
    """
    return _topology_preset("scale_free", "scale_free", "ba_m", 2, seed, n_vars, T, kw)


def scale_free_dense(seed=42, n_vars=15, T=500, **kw):
    """Scale-free (Barabasi-Albert) dense topology, ba_m=4.

    Other keyword arguments go to :func:`topology_scp`. ``ba_m`` is fixed by
    the preset; pass it to :func:`topology_scp` instead.
    """
    return _topology_preset(
        "scale_free_dense", "scale_free", "ba_m", 4, seed, n_vars, T, kw
    )


def erdos_renyi(seed=42, n_vars=15, T=500, **kw):
    """Erdos-Renyi sparse topology, er_p=0.06.

    Other keyword arguments go to :func:`topology_scp`. ``er_p`` is fixed by
    the preset; pass it to :func:`topology_scp` instead.
    """
    return _topology_preset(
        "erdos_renyi", "erdos_renyi", "er_p", 0.06, seed, n_vars, T, kw
    )


def erdos_renyi_dense(seed=42, n_vars=15, T=500, **kw):
    """Erdos-Renyi dense topology, er_p=0.18.

    Other keyword arguments go to :func:`topology_scp`. ``er_p`` is fixed by
    the preset; pass it to :func:`topology_scp` instead.
    """
    return _topology_preset(
        "erdos_renyi_dense", "erdos_renyi", "er_p", 0.18, seed, n_vars, T, kw
    )


def small_world(seed=42, n_vars=15, T=500, **kw):
    """Small-world (Watts-Strogatz) sparse topology, ws_k=3.

    NetworkX joins each node to ``ws_k // 2`` neighbours on each side of the
    ring, so ``ws_k=3`` builds the same graph as ``ws_k=2`` (a ring with one
    neighbour per side before rewiring): the data equal
    ``topology_scp("small_world", ws_k=2, ...)`` for the same seed.

    Other keyword arguments go to :func:`topology_scp`. ``ws_k`` is fixed by
    the preset; pass it to :func:`topology_scp` instead.
    """
    return _topology_preset(
        "small_world", "small_world", "ws_k", 3, seed, n_vars, T, kw
    )


def small_world_dense(seed=42, n_vars=15, T=500, **kw):
    """Small-world (Watts-Strogatz) dense topology, ws_k=6.

    Other keyword arguments go to :func:`topology_scp`. ``ws_k`` is fixed by
    the preset; pass it to :func:`topology_scp` instead.
    """
    return _topology_preset(
        "small_world_dense", "small_world", "ws_k", 6, seed, n_vars, T, kw
    )


DATASET_FUNCS.update(
    {
        "lorenz96": lorenz96,
        "scale_free": scale_free,
        "scale_free_dense": scale_free_dense,
        "erdos_renyi": erdos_renyi,
        "erdos_renyi_dense": erdos_renyi_dense,
        "small_world": small_world,
        "small_world_dense": small_world_dense,
    }
)


# ---------- Example usage ----------
if __name__ == "__main__":
    gen = SCPGraphGenerator(
        n_vars=6,
        max_lag=5,
        # You can customize ranges; defaults match your script
        # auto_range=(0.30, 0.79),
        # dep_pos_range=(0.40, 0.89),
        # dep_neg_range=(-0.40, -0.89),
        # dependency_funcs=("lin", "lin", "nl1", "nl2"),
    )

    sample = gen.sample(seed=123, T=1000, n_links=None, max_tries=200)
    print("Data shape:", sample["df"].shape)
    print("Adj nonzeros:", int(sample["ground_truth"].sum()))
    print("Func counts:", sample["meta"]["funcs_count"])
