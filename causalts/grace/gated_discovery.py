# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""
Gated Causal Discovery with Stability Selection.

Replaces softmax attention with independent Hard Concrete gates (Louizos et al. 2018)
and uses Stability Selection (Meinshausen & Bühlmann 2010) across L0 penalty strengths
to determine the causal graph without requiring a manual threshold.
"""

import inspect
import logging
import math
import numbers
import warnings
from typing import TYPE_CHECKING, Optional, Tuple, Union

import numpy as np
import pandas as pd

from .._warnings import external_stacklevel

if TYPE_CHECKING:
    from ._neural import (  # bound at runtime by _require_neural()
        DataLoader,
        GatedCausalDiscovery,
        StabilitySelector,
        _detect_accelerator,
        compute_lambda_cv,
        fit_model,
        prepare_data,
        seed_everything,
    )
    from .result import GraceResult

logger = logging.getLogger(__name__)

# The neural model and its training helpers live in ``_neural`` (torch). This
# module imports without it so REAP (``refine="shrink"``) runs
# torch-free; the names below are bound here when torch is installed (see the end
# of the module) and are importable from here as before.
_NEURAL_NAMES = (
    "DataLoader",
    "F",
    "GatedCausalDiscovery",
    "StabilitySelector",
    "TensorDataset",
    "_MLPDecoder",  # model pickles made before the split refer to these here
    "_NonlinearEncoder",
    "_detect_accelerator",
    "compute_lambda_cv",
    "fit_model",
    "nn",
    "prepare_data",
    "seed_everything",
    "torch",
)


def _require_neural():
    """Bind the neural names here, or raise the "GRACE needs PyTorch" ImportError.

    Called at the start of every gated path. A name already bound (e.g. by a
    test's monkeypatch) is left alone.
    """
    from ..utils._optional import require_torch

    require_torch("GRACE")
    from . import _neural

    g = globals()
    for name in _NEURAL_NAMES:
        if name not in g:
            g[name] = getattr(_neural, name)


def __getattr__(name):
    """``from causalts.grace.gated_discovery import GatedCausalDiscovery`` without
    torch raises the install hint rather than a bare ``cannot import name``."""
    if name in _NEURAL_NAMES:
        _require_neural()
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _get_parcorr_class():
    """The class of the registered ``"parcorr"`` test, the default CI test."""
    from ..ci_tests import ci_test_class

    return ci_test_class("parcorr")


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------


#: Constant of the ``"dT"`` lambda rule, ``LAMBDA_DT_CONSTANT / (d * T)``.
LAMBDA_DT_CONSTANT = 300.0
#: d and T range where the ``"dT"`` rule matched or beat ``"density"`` in calibration
#: (it was fitted on d 5-100, but lost to ``"density"`` at d=5); it warns outside it.
LAMBDA_DT_RANGE = {"d": (10, 100), "T": (250, 1000)}
#: Coefficients of the ``"xcorr"`` lambda rule (see :func:`compute_lambda`).
LAMBDA_XCORR = dict(c=53.0, a=1.12, b=0.58, e=0.16, ref=0.05, floor=0.3, cap=0.5)
#: d and T range of the ``"xcorr"`` calibration; it warns outside it.
LAMBDA_XCORR_RANGE = {"d": (5, 100), "T": (250, 10000)}
#: Default minimum effect of an edge (``effect_floor``): adjusted partial R^2 of
#: 1 - exp(-0.02), i.e. 0.01 nats of predictive gain per observation.
EFFECT_FLOOR = 1.0 - math.exp(-0.02)
#: ``shrink_effect_floor="adaptive"``: per target, drop lagged cross edges whose unique
#: effect (adjusted partial R^2) is below ``max(floor, relative * strongest)``.
SHRINK_EFFECT_FLOOR_ADAPTIVE = dict(floor=0.01, relative=0.2)


def background_xcorr(X, max_lag: int) -> float:
    """Mean ``|corr(x_j(t), x_i(t-k))|`` over ``i != j`` and ``k = 1..max_lag``.

    The background lagged dependence of the data, used by the ``"xcorr"`` lambda
    rule. Rows with a missing value in any lag are dropped.
    """
    X = np.asarray(X, dtype=float)
    T, d = X.shape
    L = max(int(max_lag), 1)
    if d < 2 or T <= L + 2:
        return 0.0
    Z = np.stack([X[L - k : T - k] for k in range(1, L + 1)], axis=2)  # (T-L, d, L)
    Y = X[L:]
    ok = ~(np.isnan(Y).any(axis=1) | np.isnan(Z).any(axis=(1, 2)))
    Y, Z = Y[ok], Z[ok]
    if len(Y) < 3:
        return 0.0
    with np.errstate(invalid="ignore", divide="ignore"):
        Ys = (Y - Y.mean(0)) / Y.std(0)
        Zs = (Z - Z.mean(0)) / Z.std(0)
        C = np.abs(np.einsum("tj,tik->ijk", Ys, Zs) / len(Y))  # [cause, effect, lag]
    off = C[~np.eye(d, dtype=bool)]
    return float(np.nanmean(off)) if np.isfinite(off).any() else 0.0


def compute_lambda(
    d: int,
    T: int,
    skeleton_density: float,
    rule: str = "density",
    xcorr: Optional[float] = None,
) -> float:
    """Auto-select L0 penalty lambda from problem dimensions and skeleton density.

    ``rule="density"`` (Eq. 11 from arXiv:2606.23880)::

        max(0.007 + 0.16*rho_S,  1/d + 4/T - 0.4*rho_S^0.8)

    The main term adapts to problem scale; the floor ensures sufficient
    regularization for dense skeletons (Lorenz-96, Erdos-Renyi topologies).
    At large d the floor binds, so lambda stops falling with d.

    ``rule="dT"``: ``300 / (d * T)``, with no density term. Motivation: the
    likelihood is averaged over the d modelled variables, so one edge's
    evidence enters the loss scaled by 1/d while its gate cost is not, and a
    false edge's in-sample gain shrinks like 1/T. The constant was fitted on a
    separate calibration grid (GRACE with ``ar_path``, rank data, Student-t
    likelihood; linear, spline and MLP mechanisms; sparse and dense graphs;
    d 5-100, T 250-1000), where the optimal lambda fell with d and T and showed
    no significant dependence on the mechanism or the skeleton density. F1 falls
    steeply once lambda exceeds its optimum on dense graphs, so the constant
    sits just below the fitted one. Refining a loose supplied skeleton (lagged
    precision ~0.65) on sparse graphs, the optimum was ~1.3x larger; the number
    of candidates per target did not predict this. It warns outside
    ``LAMBDA_DT_RANGE``: below it lambda grows like 1/(d*T), much faster than
    under ``"density"``, and can close every gate.

    ``rule="xcorr"``: ``53 * (e / 0.05)^0.16 / (d^1.12 * T^0.58)``, clipped to
    ``[0.3 / d, 0.5]``, with ``e = max(xcorr - 0.8 / sqrt(T), 0.005)`` the mean
    lagged cross-correlation of the data (:func:`background_xcorr`) above its
    level under independence. Background dependence (strong autoregression,
    persistent latent drivers) calls for more pruning, and the floor keeps lambda
    from vanishing on long series, where ``"dT"`` tends to 0. Fitted on GRACE
    calibration runs over d 5-100 and T 250-10000 (the 1/d trend of the
    optimal lambda held up to d=200 in separate runs), with and without latent
    drivers and interactions; on the d 10-100, T 250-1000 grid it is within
    0.005 F1 of ``"dT"``. It warns outside ``LAMBDA_XCORR_RANGE``.

    Parameters
    ----------
    d : int
        Number of variables.
    T : int
        Number of time steps.
    skeleton_density : float
        Fraction of non-zero edges in the skeleton (``"density"`` only).
    rule : {"density", "dT", "xcorr"}, default "density"
    xcorr : float, optional
        Background lagged cross-correlation, required by ``"xcorr"``.

    Returns
    -------
    float
        Selected lambda value.
    """
    if rule == "dT":
        (d_lo, d_hi), (t_lo, t_hi) = LAMBDA_DT_RANGE["d"], LAMBDA_DT_RANGE["T"]
        if not (d_lo <= d <= d_hi and t_lo <= T <= t_hi):
            warnings.warn(
                f"lambda_rule='dT' was calibrated for d in [{d_lo}, {d_hi}] and T in "
                f"[{t_lo}, {t_hi}]; got d={d}, T={T}. Outside that range "
                f"{LAMBDA_DT_CONSTANT:g}/(d*T) is "
                "an extrapolation (below it, lambda can close every gate).",
                UserWarning,
                stacklevel=2,
            )
        return LAMBDA_DT_CONSTANT / (d * T)
    if rule == "xcorr":
        if xcorr is None:
            raise ValueError("rule='xcorr' needs xcorr (see background_xcorr)")
        if not np.isfinite(xcorr):
            raise ValueError(f"xcorr must be finite, got {xcorr!r}")
        (d_lo, d_hi), (t_lo, t_hi) = LAMBDA_XCORR_RANGE["d"], LAMBDA_XCORR_RANGE["T"]
        if not (d_lo <= d <= d_hi and t_lo <= T <= t_hi):
            warnings.warn(
                f"lambda_rule='xcorr' was calibrated for d in [{d_lo}, {d_hi}] and T "
                f"in [{t_lo}, {t_hi}]; got d={d}, T={T}. Outside that range lambda is "
                "an extrapolation, bounded to [0.3/d, 0.5].",
                UserWarning,
                stacklevel=2,
            )
        p = LAMBDA_XCORR
        e = max(xcorr - 0.8 / np.sqrt(T), 0.005)
        lam = p["c"] * (e / p["ref"]) ** p["e"] / (d ** p["a"] * T ** p["b"])
        return float(min(max(lam, p["floor"] / d), p["cap"]))
    if rule != "density":
        raise ValueError(f"rule must be 'density', 'dT' or 'xcorr', got {rule!r}")
    rho = skeleton_density
    floor = 0.007 + 0.16 * rho
    main = 1.0 / d + 4.0 / T - 0.4 * rho**0.8
    return max(floor, main)


def li_threshold(
    values: np.ndarray, floor: float = 0.05, min_per_side: int = 3
) -> Optional[float]:
    """Li minimum cross-entropy threshold on gate values.

    Iterates ``t = (m_hi - m_lo) / (ln m_hi - ln m_lo)`` from the mean, where
    ``m_lo`` / ``m_hi`` are the means below / above ``t`` (Li & Tam 1998).
    Values at or below ``floor`` are dropped first, so the spike of gates
    clamped to zero does not drag the cutoff down.

    Parameters
    ----------
    values : numpy.ndarray
        Gate values of the candidate edges (any shape; flattened).
    floor : float
        Values ``<= floor`` are excluded before thresholding.
    min_per_side : int
        Minimum number of values required on each side of the cutoff.

    Returns
    -------
    float or None
        The cutoff (an edge is kept if its gate is strictly above it), or
        None if fewer than ``min_per_side`` values fall on either side.
    """
    v = np.asarray(values, dtype=float).ravel()
    v = v[v > floor]
    if len(v) < 2 * min_per_side:
        return None
    # Li needs positive values: shift so the minimum sits just above zero.
    shift = v.min() - 1e-3
    w = v - shift
    t = w.mean()
    for _ in range(200):
        lo, hi = w[w <= t], w[w > t]
        if len(lo) == 0 or len(hi) == 0:
            break
        m_lo, m_hi = lo.mean(), hi.mean()
        t_new = (m_hi - m_lo) / (np.log(m_hi) - np.log(m_lo))
        if abs(t_new - t) < 1e-6:
            break
        t = t_new
    cut = float(t + shift)
    n_hi = int((v > cut).sum())
    if n_hi < min_per_side or len(v) - n_hi < min_per_side:
        return None
    return cut


def gates_bimodal(
    values: np.ndarray,
    floor: float = 0.05,
    min_bic_gain: float = 10.0,
    stretch_gamma: float = -0.1,
    stretch_zeta: float = 1.1,
) -> bool:
    """Whether the candidate gate values form two distinct clusters.

    Fits one- and two-component Gaussian mixtures to the gates above ``floor``
    on the logit scale of the Hard Concrete stretch, and returns True when the
    two-component BIC is lower by more than ``min_bic_gain`` (10 = "very
    strong" evidence, Kass & Raftery 1995). Li's cutoff assumes two clusters;
    on a precise skeleton the true edges form one cluster and Li would split it.

    Parameters
    ----------
    values : numpy.ndarray
        Gate values of the candidate edges (any shape; flattened).
    floor : float
        Values ``<= floor`` are excluded.
    min_bic_gain : float
        Required BIC improvement of two components over one.
    stretch_gamma, stretch_zeta : float
        Hard Concrete stretch limits used for the logit transform.

    Returns
    -------
    bool
        False when fewer than 6 values remain.
    """
    from sklearn.mixture import GaussianMixture

    v = np.asarray(values, dtype=float).ravel()
    v = v[v > floor]
    if len(v) < 6:
        return False
    s = np.clip((v - stretch_gamma) / (stretch_zeta - stretch_gamma), 1e-4, 1 - 1e-4)
    u = np.log(s / (1 - s)).reshape(-1, 1)
    bic1 = GaussianMixture(1, random_state=0).fit(u).bic(u)
    bic2 = GaussianMixture(2, n_init=3, random_state=0).fit(u).bic(u)
    return bool(bic1 - bic2 > min_bic_gain)


def build_smart_lambda_grid(n_lambdas: int = 10) -> np.ndarray:
    """Build a transition-concentrated lambda grid for stability selection.

    Places ~60% of points in the transition region [10^-2, 10^-0.5] where
    edges actually open/close, with sparser coverage of the extremes.
    This gives better resolution where it matters most.

    Parameters
    ----------
    n_lambdas : int
        Total number of lambda values (default 10).

    Returns
    -------
    numpy.ndarray
        Sorted array of lambda values.
    """
    if n_lambdas <= 3:
        return np.logspace(-3, 0, n_lambdas)

    low, high = -3.0, 0.0

    # Concentrate ~60% of points in the transition region [-2, -0.5]
    n_transition = max(2, int(n_lambdas * 0.6))
    n_explore = n_lambdas - n_transition

    # Exploration points: sparse coverage of full range (exclude endpoints,
    # they're added explicitly)
    explore_pts = np.linspace(low, high, n_explore + 2)[1:-1]

    # Transition points: dense in [-2, -0.5]
    transition_pts = np.linspace(-2.0, -0.5, n_transition)

    all_pts = np.unique(np.concatenate([[low], explore_pts, transition_pts, [high]]))
    # Take up to n_lambdas (unique may give us more or fewer)
    lambdas = np.sort(10.0**all_pts)
    if len(lambdas) > n_lambdas:
        # Subsample uniformly to keep n_lambdas
        idx = np.round(np.linspace(0, len(lambdas) - 1, n_lambdas)).astype(int)
        lambdas = lambdas[idx]
    return lambdas


from ..utils.helpers import evaluate_graph  # noqa: E402,F401

# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------


def run_ci_skeleton(
    df: pd.DataFrame,
    max_lag: int,
    alpha: float = 0.05,
    ci_test_class=None,
    normalize: bool = True,
    max_degree: int = 1,
    include_C: bool = True,
    c_preset: str = "linear",
    cache_dir: str | None = None,
    verbose: bool = True,
    return_pvalues: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """Run CI-based skeleton discovery and return binary skeleton.

    Self-contained implementation using causalts directly (no qfr_ml
    dependency).

    Parameters
    ----------
    df : pandas.DataFrame
        Input data with shape [T, num_vars].
    max_lag : int
        Maximum lag to include.
    alpha : float
        Significance level for CI tests.
    ci_test_class : class or None
        CI test class. Defaults to the registered ``"parcorr"`` test.
    normalize : bool
        Z-score normalize data.
    max_degree : int
        Maximum conditioning set size.
    include_C : bool
        Include the C nonstationarity basis as extra variable(s).
    c_preset : str, default ``'linear'``
        C basis preset (same options as ``run_cdnots``). Multi-column presets
        such as ``'linear+sin'`` add one variable per basis column; all of them
        are trimmed from the returned skeleton.
    cache_dir : str
        Directory for caching CI test results.
    verbose : bool
        Print progress.
    return_pvalues : bool
        If True, also return p-value matrix [cause, effect, lag].

    Returns
    -------
    skeleton : numpy.ndarray
        Binary adjacency with shape [cause, effect, lag] as int8,
        with lag 0..max_lag.
    pval_matrix : numpy.ndarray
        P-values per edge with shape [cause, effect, lag]. 1.0 for
        untested/insignificant edges. Only returned if
        return_pvalues=True.
    """
    try:
        from ..cdnots.skeleton_discovery import (
            initialize_graph,
            skeleton_cnst,
            skeleton_discovery,
        )
    except ImportError as e:
        raise ImportError(
            "causalts package required for CI skeleton. "
            "Install with: pip install causalts\n"
            f"Original error: {e}"
        )

    # Normalize
    df_input = df.copy()
    if normalize:
        df_input = pd.DataFrame(
            (df.values - df.values.mean(0)) / (df.values.std(0) + 1e-8),
            columns=df.columns,
            index=df.index,
        )

    if ci_test_class is None:
        ci_test_class = _get_parcorr_class()

    # Some CI tests (e.g. RCoT, KCI) need numpy arrays, not DataFrames
    ci_data = df_input.values if hasattr(df_input, "values") else df_input
    ci_data = np.ascontiguousarray(ci_data)

    # Add the C nonstationarity basis if requested
    num_c_cols = 0
    if include_C:
        from ..cdnots._prep import _C_PRESET_LABELS, make_c_array

        C_data = make_c_array(df_input.shape[0], c_preset)
        num_c_cols = C_data.shape[1]
        C = pd.DataFrame(
            C_data,
            columns=_C_PRESET_LABELS.get(
                c_preset, [f"C{i}" for i in range(C_data.shape[1])]
            ),
        )
        df_input = pd.concat([df_input.reset_index(drop=True), C], axis=1)

    # Create lagged data
    data = (
        pd.concat([df_input.shift(i) for i in range(max_lag + 1)], axis=1)
        .dropna()
        .values
    )
    # The cache key follows the array the CI test runs on: the normalized,
    # lagged data with the C columns. A key from df.shape alone let different
    # data of the same shape read each other's cached p-values (#241).
    from ..ci_tests.cit_test import _hash_array

    ci_test = ci_test_class(ci_data, cache_dir=cache_dir, data_hash=_hash_array(data))
    ci_test.data = data

    # Run skeleton discovery
    cg_i = initialize_graph(data, None)
    cg_i_cnst = skeleton_cnst(
        cg_i, data, max_lag, include_C=include_C, num_c_cols=num_c_cols
    )
    cg_skel, pvals = skeleton_discovery(
        cg=cg_i_cnst,
        ci_test=ci_test,
        alpha=alpha,
        stable=True,
        verbose=False,  # suppress per-pair p-value spam
        show_progress=False,
        return_pvals=True,
        max_degree=max_degree,
        num_lags=max_lag,
    )

    # Remove duplicates from pvals
    pvals = list(dict.fromkeys(pvals))

    # Build M matrix from pvals (same logic as attention_discovery._build_M_matrix_from_pvals)
    num_vars_with_c = df_input.shape[1]
    M = np.full((num_vars_with_c, num_vars_with_c, max_lag + 1), -np.inf, dtype=float)

    def node_to_var_lag(idx):
        idx = int(idx)
        return idx % num_vars_with_c, idx // num_vars_with_c

    for eff_node, cause_node, cond_set, p in pvals:
        p = float(p)
        e_var, e_lag = node_to_var_lag(eff_node)
        c_var, c_lag = node_to_var_lag(cause_node)
        if e_lag != 0:
            continue
        if not (0 <= c_lag <= max_lag):
            continue
        if c_lag < e_lag:
            continue
        k = max_lag - int(c_lag)  # lag_to_axis_index
        if p > M[e_var, c_var, k]:
            M[e_var, c_var, k] = p

    # Set never-filled entries to 1.0 (not significant)
    M[np.isneginf(M)] = 1.0

    # Trim to original variables (exclude C column if added)
    num_vars_orig = df.shape[1]
    M = M[:num_vars_orig, :num_vars_orig, :]

    # M is [effect, cause, lag(L..0)] — significant edges: p-value <= alpha
    skel_internal = (M <= alpha).astype(np.int8)

    # Convert to [cause, effect, lag(0..L)]
    skeleton = np.transpose(skel_internal, (1, 0, 2))[:, :, ::-1].copy()

    n_edges = int(skeleton.sum())
    if verbose:
        print(f"CI skeleton: {n_edges} edges at alpha={alpha}")

    if return_pvalues:
        # Convert M from [effect, cause, lag(L..0)] to [cause, effect, lag(0..L)]
        pval_matrix = np.transpose(M, (1, 0, 2))[:, :, ::-1].copy()
        return skeleton, pval_matrix

    return skeleton


def run_stability_selection(
    df: pd.DataFrame,
    max_lag: int,
    lambda_grid: Optional[np.ndarray] = None,
    n_subsamples: int = 1,
    subsample_frac: float = 0.8,
    skeleton: Optional[np.ndarray] = None,
    use_ci_skeleton: bool = False,
    ci_alpha: float = 0.05,
    ci_test_class=None,
    include_C: bool = True,
    c_preset: str = "linear",
    use_skeleton_mask: bool = False,
    stability_threshold: float = 0.6,
    normalize: bool = True,
    normalize_l0: bool = True,
    max_epochs: int = 150,
    batch_size: Optional[int] = None,
    patience: int = 20,
    device: Optional[str] = None,
    verbose: bool = True,
    ground_truth: Optional[np.ndarray] = None,
    warm_start: bool = True,
    warm_start_epochs: int = 75,
    model_seed: Optional[int] = None,
    impute: Optional[str] = None,
    impute_kwargs: Optional[dict] = None,
    discrete_cols=None,
    ci_test=None,
    **model_kwargs,
) -> "GraceResult":
    """One-line interface for gated causal discovery with stability selection.

    Parameters
    ----------
    df : pandas.DataFrame
        Input data with shape [T, num_vars].
    max_lag : int
        Maximum lag to include.
    lambda_grid : numpy.ndarray or None
        Array of L0 penalties (default: None, ``np.logspace(-3, 0, 20)``).
    n_subsamples : int
        Number of data subsamples per lambda.
    subsample_frac : float
        Fraction of data per subsample.
    skeleton : numpy.ndarray or None
        Pre-computed CI skeleton with shape [cause, effect, lag],
        binary.
    use_ci_skeleton : bool
        If True and skeleton is None, run CI tests to get skeleton.
    ci_alpha : float
        Significance level for CI skeleton (only used if
        use_ci_skeleton=True).
    ci_test_class : class or None
        CI test class (only used if use_ci_skeleton=True).
    include_C : bool, default True
        Include the C nonstationarity node in the CI skeleton (only used
        if use_ci_skeleton=True). True matches the historical behaviour.
    c_preset : str, default ``'linear'``
        C basis preset for the CI skeleton's nonstationarity node (same
        options as ``run_cdnots``; only used if use_ci_skeleton=True).
    use_skeleton_mask : bool
        If True, hard-mask non-skeleton edges (cannot open). Default
        False: skeleton only used for initialization (recommended for
        stability selection).
    stability_threshold : float
        Threshold for final graph.
    normalize : bool
        Z-score per variable.
    normalize_l0 : bool
        If True, scale L0 penalty by 1/steps_per_epoch so that
        regularization strength is independent of batch size. When
        True, batch_size is a pure compute knob; when False, legacy
        behaviour where batch size affects effective sparsity pressure.
    max_epochs : int
        Maximum training epochs; -1 trains until early stopping ends the fit.
    batch_size : int or None
        Training batch size. Auto-selected if None.
    patience : int
        Early stopping patience.
    device : str or None
        Accelerator ('cpu', 'cuda[:N]' / 'gpu', 'mps', or None / 'auto').
        One device per fit: ``'cuda'`` / ``'gpu'`` and auto-detection use
        ``cuda:0`` even when several GPUs are visible (pick another with
        ``'cuda:N'``); there is no multi-GPU (DDP) training, and under a
        ``torchrun`` launch every rank fits its own model.
    verbose : bool
        Print progress.
    ground_truth : numpy.ndarray or None
        Ground truth with shape [cause, effect, lag], binary. If
        provided, print the evaluation when ``verbose``; the metrics are not
        stored on the result (call
        ``causalts.utils.helpers.evaluate_graph(result.cg_tig, ground_truth)``).
    impute : str or None
        Missing-value strategy applied before discovery.
        ``None`` — no imputation. ``'var_em'`` — iterative VAR-EM.
        ``'causal_iterative'`` falls back to ``'var_em'`` with a warning;
        ``'pairwise_complete'`` (like ``None``) needs complete data. Any
        other value, ``'mi'`` included, raises ``ValueError``.
    impute_kwargs : dict or None
        Extra keyword arguments forwarded to the imputer.
    discrete_cols : list or None
        Column names or indices of discrete variables.
    ci_test : object, optional
        Accepted so ``causalts.algorithms.run_algorithm`` can pass its CI-test
        instance; not used (a warning says so). GRACE builds its CI test on its
        transformed data; choose the test with ``ci_test_class``.
    **model_kwargs : dict
        Passed to GatedCausalDiscovery. ``max_lags_per_pair`` defaults to 1
        here: in the final graph each (cause, effect) pair keeps at most one
        lag, the one with the highest stability score, so a cause acting at
        several lags is reported at one of them only. Pass a larger integer
        (``max_lags_per_pair=max_lag + 1`` keeps every lag that passes
        ``stability_threshold``); ``None`` is not supported and raises.

    Returns
    -------
    GraceResult
        Result object with attributes ``cg_tig`` (binary graph),
        ``stability_scores`` (edge frequencies in [0, 1]), and
        inherited plotting / DoWhy bridge methods.
    """
    _warn_unused_ci_test(ci_test, "run_stability_selection")
    _check_impute(impute, "run_stability_selection")
    _check_model_kwargs(
        model_kwargs,
        "run_stability_selection",
        reserved=(
            "num_vars",
            "max_lag",
            "lambda_l0",
            "normalize_l0",
            "steps_per_epoch",
        ),
    )
    if (
        model_kwargs.get("ar_path")
        or model_kwargs.get("ar_hidden") is not None
        or model_kwargs.get("ar_exog_cols")
    ):
        # The AR head would be trained but no self-loop test run, so self-loops
        # (masked out of the gates) could never be selected.
        raise ValueError(
            "ar_path / ar_hidden / ar_exog_cols are supported by run_cdnots_gated only"
        )
    _require_neural()  # after the option checks
    from ._train import check_device, check_epochs, check_seed

    check_device(device)  # fail before the skeleton, not at the first fit
    if model_seed is not None:
        check_seed(model_seed)
    for name, value in (("max_epochs", max_epochs),
                        ("warm_start_epochs", warm_start_epochs)):  # fmt: skip
        if value is not None:  # None warns at the fit
            check_epochs(value, name)
    num_vars = df.shape[1]

    # ---- Pre-impute df so both skeleton and neural model use clean data ----
    if impute is not None and df.isna().any().any():
        import warnings as _w

        if impute in ("var_em", "causal_iterative"):
            if impute == "causal_iterative":
                _w.warn(
                    "impute='causal_iterative' is not supported in GRACE "
                    "(circular dependency with cdnots). Falling back to 'var_em'.",
                    UserWarning,
                    stacklevel=2,
                )
            from ..imputation import var_em_impute

            df = var_em_impute(df, **(impute_kwargs or {}))

    dataset = prepare_data(df, max_lag, normalize=normalize)
    N = len(dataset)

    # Batch size selection.
    # With normalize_l0=True the L0 penalty is divided by steps_per_epoch,
    # making regularization strength independent of batch size.  Batch size
    # becomes a pure compute/noise knob so we can use larger batches.
    # With normalize_l0=False (legacy), smaller batches = more steps = stronger
    # effective sparsity, so we target ~15-20 steps/epoch.
    if batch_size is None:
        if normalize_l0:
            # L0 normalization decouples regularization from batch size,
            # but we still want enough steps per epoch for good training
            # dynamics (~8+ steps).  Cap at N//8 so small datasets don't
            # degenerate to near-full-batch.
            batch_size = max(32, min(N // 8, 256))
        else:
            batch_size = max(16, min(N // 15, 64))
        if verbose:
            steps_per_epoch = math.ceil(N / batch_size)
            print(
                f"Auto batch_size={batch_size} (N={N}, ~{steps_per_epoch} steps/epoch)"
            )

    # Check if problem is underdetermined and warn (but don't auto-enable)
    num_candidates = num_vars * num_vars * (max_lag + 1) - num_vars  # exclude self@lag0
    samples_per_edge = N / num_candidates
    if skeleton is None and not use_ci_skeleton and samples_per_edge < 2.0:
        if verbose:
            print(
                f"WARNING: Underdetermined problem — {N} samples for "
                f"{num_candidates} candidate edges ({samples_per_edge:.1f} "
                f"samples/edge). Consider use_ci_skeleton=True for better results."
            )

    # Run CI skeleton if requested (or auto-enabled)
    ci_pval_matrix = None
    if skeleton is None and use_ci_skeleton:
        if verbose:
            print("Running CI-based skeleton discovery...")
        skeleton, ci_pval_matrix = run_ci_skeleton(
            df,
            max_lag=max_lag,
            alpha=ci_alpha,
            ci_test_class=ci_test_class,
            include_C=include_C,
            c_preset=c_preset,
            normalize=normalize,
            verbose=verbose,
            return_pvalues=True,
        )

    # Default: 1 lag per (cause, effect) pair — real-world systems rarely
    # have a cause acting at multiple lags.  User can override via model_kwargs.
    default_mlpp = model_kwargs.pop("max_lags_per_pair", 1)

    # Auto-set per-pair max_lags_per_pair from CI p-values when available.
    # The skeleton at alpha=0.05 is loose (high recall). Use a strict alpha
    # to count only confidently significant lags, then cap at default_mlpp.
    if ci_pval_matrix is not None and model_kwargs.get("lambda_lag_group", 0) > 0:
        strict_alpha = ci_alpha / 10  # e.g., 0.005 when ci_alpha=0.05
        confident_edges = (ci_pval_matrix <= strict_alpha).astype(np.int8)
        per_pair_max = np.clip(
            confident_edges.sum(axis=2), 1, int(default_mlpp)
        )  # [cause, effect]
        if verbose:
            skel_lags = skeleton.sum(axis=2)
            n_reduced = int((per_pair_max < skel_lags).sum())
            print(
                f"Per-pair lag budget (strict α={strict_alpha:.4f}, max={default_mlpp}): "
                f"{n_reduced} pairs tightened vs skeleton"
            )
        model_kwargs["max_lags_per_pair"] = per_pair_max
    else:
        model_kwargs["max_lags_per_pair"] = default_mlpp

    selector = StabilitySelector(
        num_vars=num_vars,
        max_lag=max_lag,
        lambda_grid=lambda_grid,
        n_subsamples=n_subsamples,
        subsample_frac=subsample_frac,
        skeleton=skeleton,
        use_skeleton_mask=use_skeleton_mask,
        model_kwargs=model_kwargs,
        normalize_l0=normalize_l0,
        warm_start=warm_start,
        warm_start_epochs=warm_start_epochs,
        seed=model_seed,
    )

    selector.run(
        dataset,
        max_epochs=max_epochs,
        batch_size=batch_size,
        device=device,
        patience=patience,
        verbose=verbose,
    )

    G_hat, scores = selector.get_graph(threshold=stability_threshold)

    if verbose:
        n_edges = int(G_hat.sum())
        efp = selector.expected_false_positives(stability_threshold)
        print(f"\nResult: {n_edges} edges at threshold={stability_threshold}")
        print(f"Expected false positives (upper bound): {efp:.2f}")

    if ground_truth is not None:
        metrics = evaluate_graph(G_hat, ground_truth)
        if verbose:
            print("\n--- Evaluation vs Ground Truth ---")
            print(
                f"  TP={metrics['TP']}  FP={metrics['FP']}  "
                f"FN={metrics['FN']}  TN={metrics['TN']}"
            )
            print(
                f"  TPR={metrics['TPR']:.3f}  FPR={metrics['FPR']:.3f}  "
                f"Precision={metrics['Precision']:.3f}  F1={metrics['F1']:.3f}"
            )
            print(f"  SHD={metrics['SHD']}  SHD_pair={metrics['SHD_pair']}")

    from .result import GraceResult

    result = GraceResult(
        graph=G_hat,
        df=df,
        var_names=list(df.columns),
        stability_scores=scores,
    )
    result.algorithm = "grace-ss"
    return result


# ---------------------------------------------------------------------------
# CDNOTS + Gated Refinement (single-run, no stability selection)
# ---------------------------------------------------------------------------


def _check_ar_hidden(ar_hidden) -> None:
    if (
        isinstance(ar_hidden, (bool, np.bool_))
        or not isinstance(ar_hidden, (int, np.integer))
        or ar_hidden < 1
    ):
        raise ValueError(f"ar_hidden must be a positive integer, got {ar_hidden!r}")


_GRACE_IMPUTE = (None, "pairwise_complete", "var_em", "causal_iterative")


def _check_impute(impute, caller: str) -> None:
    """Refuse an ``impute`` value GRACE does not handle.

    ``"causal_iterative"`` falls back to VAR-EM; ``"pairwise_complete"`` only
    applies to complete data (the neural model needs every row). Anything else,
    ``"mi"`` included, would be skipped and fail later on the NaNs.
    """
    if impute not in _GRACE_IMPUTE:
        raise ValueError(
            f"{caller}: unsupported impute={impute!r}; use one of "
            "None, 'pairwise_complete', 'var_em' or 'causal_iterative' "
            "(multiple imputation, 'mi', is not supported)."
        )


def _check_grace_inputs(
    df,
    max_lag,
    alpha,
    skeleton,
    gate_threshold,
    discrete_cols,
    data_transform,
    lag0_reads_discrete=False,
) -> None:
    """Clear errors for inputs that would fail later with a cryptic one, and
    warnings for inputs that are accepted but have no effect."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            f"df must be a pandas DataFrame, got {type(df).__name__}; wrap an "
            "array as pd.DataFrame(X)"
        )
    if isinstance(max_lag, bool) or not isinstance(max_lag, numbers.Integral):
        raise TypeError(
            f"max_lag must be an integer, got {type(max_lag).__name__} {max_lag!r}"
        )
    if skeleton is None and (
        isinstance(alpha, bool)
        or not (isinstance(alpha, numbers.Real) and 0 < alpha < 1)
    ):
        # Only the CDNOTS candidate graph uses alpha (a bare AssertionError there).
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    if (
        isinstance(gate_threshold, numbers.Real)
        and not isinstance(gate_threshold, bool)
        and not 0 <= gate_threshold <= 1
    ):
        warnings.warn(
            f"gate_threshold={gate_threshold!r} is outside [0, 1], the range of "
            "the gates: "
            + (
                "every candidate cross edge is kept"
                if gate_threshold < 0
                else "every gated cross edge is cut"
            ),
            UserWarning,
            stacklevel=external_stacklevel(),
        )
    if discrete_cols is not None:
        d = df.shape[1]
        unknown = [
            c
            for c in discrete_cols
            if c not in df.columns
            and not (
                isinstance(c, (int, np.integer))
                and not isinstance(c, bool)
                and 0 <= c < d
            )
        ]
        if unknown:
            warnings.warn(
                f"discrete_cols {unknown} are neither columns nor positions of df "
                f"(columns: {[str(c) for c in df.columns]}); they are ignored",
                UserWarning,
                stacklevel=external_stacklevel(),
            )
        # The lag-0 search of contemporaneous=True can still read them.
        if (
            skeleton is not None
            and data_transform is None
            and not lag0_reads_discrete
            and len(discrete_cols)
        ):
            warnings.warn(
                "discrete_cols is not used with a supplied candidate graph and "
                "data_transform=None (it only exempts columns from the rank "
                "transform and tells the CDNOTS candidate search about them, and "
                "the contemporaneous search when its contemporaneous_test does not "
                "handle discrete columns itself, unlike the default 'spline')",
                UserWarning,
                stacklevel=external_stacklevel(),
            )


def _lag0_test_reads_discrete(ci_test) -> bool:
    """Whether the ``contemporaneous=True`` lag-0 search uses ``discrete_cols``
    with this ``contemporaneous_test``.

    CDNOTS+ wraps a test that does not handle discrete columns in
    ``StratifiedCIT``, which reads them, and ``CMIknnMixed`` reads them itself.
    A test that declares ``handles_discrete`` without either (the default
    ``"spline"``, which finds the discrete columns on its own) does not.
    """
    from ..ci_tests.cmiknn_mixed import CMIknnMixed
    from ..ci_tests.stratified_cit import StratifiedCIT

    if isinstance(ci_test, str):
        if ci_test == "spline":
            return False
        from ..ci_tests import ci_test_class

        try:
            ci_test = ci_test_class(ci_test)
        except Exception:  # an unknown name raises later, with its own message
            return True
    check = issubclass if isinstance(ci_test, type) else isinstance
    if check(ci_test, (StratifiedCIT, CMIknnMixed)):
        return True
    if not isinstance(ci_test, type) and hasattr(ci_test, "discrete_cols"):
        return True
    return not getattr(ci_test, "handles_discrete", False)


def _warn_unused_ci_test(ci_test, caller: str) -> None:
    # causalts.algorithms.run_algorithm passes every algorithm a CI-test instance.
    # GRACE builds its own on the transformed data (``ci_test_class``), so an
    # instance is not used; say so rather than ignore it silently.
    if ci_test is not None:
        warnings.warn(
            f"{caller}() does not use the ci_test instance; GRACE builds its CI "
            "test on its transformed data. Pass ci_test_class to choose the test.",
            UserWarning,
            stacklevel=3,
        )


# GatedCausalDiscovery.__init__ keyword names, for checking model_kwargs without
# torch (tests check it against the signature when torch is installed).
_MODEL_PARAMS = frozenset(
    {
        "ar_exog_cols",
        "ar_hidden",
        "ar_path",
        "basis_expansion",
        "decoder_hidden",
        "decoder_layers",
        "embed_dim",
        "encoder_hidden",
        "hidden_size",
        "include_instantaneous",
        "lambda_l0",
        "lambda_lag_group",
        "lr",
        "max_lag",
        "max_lags_per_pair",
        "noise_model",
        "nonlinear_encoder",
        "normalize_l0",
        "num_vars",
        "steps_per_epoch",
        "stretch_gamma",
        "stretch_zeta",
        "temperature",
        "wd",
    }
)


def _check_model_kwargs(
    model_kwargs: dict, caller: str, reserved=(), needs_model: bool = True
) -> None:
    """Fail fast on keyword arguments ``GatedCausalDiscovery`` does not take, or that
    ``caller`` sets itself, before any expensive skeleton or training run.

    The keys are checked against the model's signature when torch imports, and
    against ``_MODEL_PARAMS`` (a static copy, tested against the signature) when
    it does not, so a call fails the same way with or without torch. Without
    torch only ``needs_model=False`` (``refine="shrink"``, which never builds the
    model) gets that far; otherwise the install hint is raised.
    """
    for key in ("knowledge", "background_knowledge"):
        if key in model_kwargs:
            # The gates, grow rounds and shrink each add or remove edges, so
            # constraints passed to the skeleton alone would not hold;
            # run_cdnots_gated (run_grace / run_reap) enforces knowledge= itself.
            hint = (
                "use run_grace or run_reap (knowledge=) for edge knowledge"
                if caller == "run_stability_selection"
                else "pass a CausalKnowledge as knowledge= instead"
            )
            raise NotImplementedError(f"{caller}() does not support {key}=; {hint}")
    if not model_kwargs:
        return
    try:
        _require_neural()
    except ImportError:
        if needs_model:
            raise
        allowed = _MODEL_PARAMS
    else:
        allowed = set(inspect.signature(GatedCausalDiscovery.__init__).parameters) - {
            "self",
            "kwargs",
        }
    unknown = sorted(set(model_kwargs) - allowed)
    if unknown:
        raise TypeError(
            f"{caller}() got unexpected keyword argument(s): {', '.join(unknown)}"
        )
    clash = sorted(set(model_kwargs) & set(reserved))
    if clash:
        raise TypeError(f"{caller}() sets {', '.join(clash)} itself; do not pass it")


def _compile_knowledge(knowledge, var_names, max_lag: int, algorithm: str):
    """Compile ``knowledge`` once for this run; None without knowledge.

    Raises for constraint kinds ``algorithm`` does not enforce, and for
    invalid constraints (:meth:`~causalts.cdnots.ancestral.CausalKnowledge.compile`).
    """
    if knowledge is None:
        return None
    from ..knowledge_support import check_supported

    check_supported(knowledge, algorithm)
    return knowledge.compile(list(var_names), range(max_lag + 1), legacy_edges=True)


def _knowledge_masks(plan, max_lag: int):
    """Forbidden and required ``[cause, effect, lag]`` masks of a compiled plan.

    Returns ``(None, None)`` when there is no plan or it has no cell, so a run
    with empty knowledge takes exactly the path of a run without it.
    """
    if plan is None or not (plan.forbidden or plan.required):
        return None, None
    d = len(plan.var_names)
    forbid = np.zeros((d, d, max_lag + 1), dtype=bool)
    require = np.zeros_like(forbid)
    for c, e, lag in plan.forbidden:
        forbid[c, e, lag] = True
    for c, e, lag in plan.required:
        require[c, e, lag] = True
    # A required lag-0 edge fixes the direction: the reverse lag-0 cell is
    # forbidden, so the gates cannot also keep it (a 2-cycle).
    r0 = require[:, :, 0]
    forbid[:, :, 0] |= r0.T & ~r0
    return forbid, require


def _pairs(mask) -> list:
    """``(c, e)`` index pairs of a boolean (d, d) mask."""
    return [(int(c), int(e)) for c, e in np.argwhere(mask)]


def _check_knowledge_held(G, forbid, require, var_names) -> None:
    """Raise ``RuntimeError`` if the final graph breaks the knowledge.

    Every stage enforces it; this guards against a path that does not.
    """
    if forbid is None:
        return
    d = forbid.shape[0]
    G = np.asarray(G)[:d, :d] != 0
    names = list(var_names)

    def show(cells):
        return ", ".join(
            f"{names[c]} -> {names[e]} (lag {lag})" for c, e, lag in cells[:5]
        )

    bad, missing = np.argwhere(G & forbid), np.argwhere(require & ~G)
    if len(bad) or len(missing):
        raise RuntimeError(
            "GRACE/REAP result breaks the knowledge (an internal error; please "
            "report it): "
            + "; ".join(
                part
                for part in (
                    f"forbidden edges present: {show(bad)}" if len(bad) else "",
                    f"required edges missing: {show(missing)}" if len(missing) else "",
                )
                if part
            )
        )


def _cdnots_graph_to_binary(cg_tig, n_vars: int, max_lag: int) -> np.ndarray:
    """Convert tigramite/cdnots graph array to binary [cause, effect, lag]."""
    # Trim to original vars (cdnots may append a C variable)
    cg_trimmed = cg_tig[:n_vars, :n_vars, :]
    if cg_trimmed.dtype.kind in ("U", "S", "O"):
        # String graph (e.g. '-->', '<--')
        G = np.zeros((n_vars, n_vars, max_lag + 1), dtype=np.int8)
        for i in range(cg_trimmed.shape[0]):
            for j in range(cg_trimmed.shape[1]):
                for lag in range(min(cg_trimmed.shape[2], max_lag + 1)):
                    s = str(cg_trimmed[i, j, lag]).strip()
                    if s == "-->":
                        G[i, j, lag] = 1
                    elif s == "<--":
                        G[j, i, lag] = 1
        return G
    else:
        # Already binary int array — align lag dimension
        G = cg_trimmed.astype(np.int8)
        _, _, L = G.shape
        target_L = max_lag + 1
        if L < target_L:
            pad = np.zeros((n_vars, n_vars, target_L - L), dtype=np.int8)
            G = np.concatenate([G, pad], axis=2)
        elif L > target_L:
            G = G[:, :, :target_L]
        return G


def run_cdnots_gated(
    df: pd.DataFrame,
    max_lag: int,
    alpha: float = 0.05,
    ci_test_class=None,
    skeleton: Optional[np.ndarray] = None,
    skeleton_runtime: float = 0.0,
    gate_threshold: Union[float, str] = "auto",
    normalize: bool = True,
    max_epochs: int = 150,
    batch_size: Optional[int] = None,
    patience: int = 20,
    device: Optional[str] = None,
    verbose: bool = True,
    ground_truth: Optional[np.ndarray] = None,
    model_seed: Optional[int] = None,
    include_C: bool = True,
    include_C_in_model: bool = False,
    c_preset: str = "linear",
    lambda_cv: bool = False,
    lambda_rule: str = "xcorr",
    impute: Optional[str] = None,
    impute_kwargs: Optional[dict] = None,
    discrete_cols=None,
    grow_rounds: Optional[int] = None,
    grow_q: float = 0.1,
    grow_transform: Optional[str] = "auto",
    data_transform: Optional[str] = "rank",
    noise_model: str = "student_t",
    refine: str = "gates",
    shrink_alpha: float = 0.001,
    shrink_basis: str = "spline",
    shrink_robust: bool = True,
    shrink_interactions: bool = False,
    *,
    grow_variance: Optional[bool] = None,
    grow_nuisance_basis: Optional[str] = "spline",
    effect_floor: float = EFFECT_FLOOR,
    shrink_effect_floor: Union[None, str, float] = None,
    ar_path: Optional[bool] = None,
    self_loop_basis: str = "union",
    contemporaneous: bool = False,
    contemporaneous_test="spline",
    contemporaneous_alpha: float = 0.001,
    ci_test=None,
    knowledge=None,
    **model_kwargs,
) -> "GraceResult":
    """CDNOTS skeleton + refinement (no stability selection).

    1. Run CDNOTS to get a high-recall binary skeleton (or use ``skeleton``).
    2. Refine it: train a gated model on the candidates to get continuous gate
       values (``refine="gates"``), or prune each target's candidate parents by
       regression (``refine="shrink"``). Grow rounds test the lagged pairs
       outside the candidates, add the hits and refine again (by default one
       round under ``"gates"``, three under ``"shrink"``).
    3. Cut the gates into a graph (gates only; the shrink's survivors are the
       graph). Under the default ``ar_path`` self-loops are decided by an F-test,
       not by gates, and the effect floor then removes cross edges with a
       negligible effect, so ``gate_values`` alone do not determine ``cg_tig``.

    Parameters
    ----------
    df : pandas.DataFrame
        Input data with shape [T, num_vars].
    max_lag : int
        Maximum lag to include.
    alpha : float
        CDNOTS significance level.
    ci_test_class : class or None
        CI test class (default: the registered ``"parcorr"`` test).
    skeleton : numpy.ndarray or None
        Optional pre-computed binary skeleton array with shape
        (d, d, max_lag+1); with ``include_C_in_model=True`` and
        ``refine="gates"``, (d + n_C, d + n_C, max_lag+1), the C columns last.
        If provided, skips CDNOTS and uses this skeleton directly. Under the
        default ``grow_rounds`` (1 with ``refine="gates"``) the grow round can add
        lagged edges outside it, which repairs edges the supplied graph missed,
        and under the default ``ar_path`` the self-loop F-test can add self-loops
        it lacks; pass ``grow_rounds=0, ar_path=False`` to keep only edges inside
        the skeleton.
    skeleton_runtime : float
        Wall-clock time of the pre-computed skeleton. Not added to
        ``result.runtime`` (this call only); the training time printed under
        ``verbose`` is this call's time minus it, and can then be negative.
    gate_threshold : float, ``'auto'`` or ``'li'``, default ``'auto'``
        Cutoff on gate values for the final graph. A float keeps edges with
        gate ``>=`` the value (``0.5`` reproduces the old default). ``'li'``
        picks the cutoff from the data with :func:`li_threshold` on the
        candidate gates and keeps edges strictly above it (0.5 if too few
        gates sit on either side). ``'auto'`` uses ``'li'`` when GRACE builds
        its own skeleton, and for a supplied ``skeleton`` only when
        :func:`gates_bimodal` finds two clusters; otherwise 0.5, so a precise
        skeleton is not split in half. With ``ar_path`` (the default under
        ``refine="gates"``) a Li cutoff is never below 0.5 (see ``ar_path``). The
        applied cutoff is stored in ``result.gate_threshold`` and the rule in
        ``result.gate_threshold_rule``: ``'fixed'``, ``'li'``, ``'li_fallback'``
        or ``'auto_unimodal'``; with ``ar_path`` ``'ar_fixed'``,
        ``'ar_li_floor'`` (Li, floored at 0.5), ``'ar_li_fallback'`` or
        ``'ar_auto_unimodal'``.
    normalize : bool
        Z-score normalize data.
    max_epochs : int
        Maximum training epochs; -1 trains until early stopping ends the fit.
    batch_size : int or None
        Training batch size (auto if None).
    patience : int
        Early stopping patience.
    device : str or None
        Accelerator ('cpu', 'cuda[:N]' / 'gpu', 'mps', or None / 'auto').
        One device per fit: ``'cuda'`` / ``'gpu'`` and auto-detection use
        ``cuda:0`` even when several GPUs are visible (pick another with
        ``'cuda:N'``); there is no multi-GPU (DDP) training, and under a
        ``torchrun`` launch every rank fits its own model.
    verbose : bool
        Print progress.
    ground_truth : numpy.ndarray or None
        Optional ground truth; the evaluation is printed when ``verbose`` and
        not stored on the result (call
        ``causalts.utils.helpers.evaluate_graph(result.cg_tig, ground_truth)``).
    model_seed : int or None
        Seed for reproducibility.
    include_C : bool, default True
        Include the C nonstationarity node in the CDNOTS skeleton. True
        matches the historical behaviour (the skeleton always had a C
        node); set False for data you have already detrended or
        differenced. Ignored when ``skeleton`` is supplied.
    include_C_in_model : bool
        If True, append the C nonstationarity basis to the data before
        training the gated model (mirrors CDNOTS nonstationarity
        handling). C-related edges are stripped from the output graph.
        With ``refine="gates"`` it requires ``include_C=True``, since the
        model's C columns are masked by the skeleton's. It conditions the grow
        tests (and the ``ar_path`` self-loop test) on the C basis, also for a
        supplied skeleton; with ``refine="shrink"`` every shrink regression too,
        independently of ``include_C``.
    c_preset : str, default ``'linear'``
        C basis preset for the nonstationarity node, applied to the CDNOTS
        skeleton and, when ``include_C_in_model`` is True, to the columns
        appended for gated training. Same options as ``run_cdnots``: ``'linear'``,
        ``'linear+quad'``, ``'linear+sin'``, ``'linear+exp'``, ``'step'``,
        ``'step+linear'``. Presets that expand to more than one basis
        column (e.g. ``'linear+sin'``) add that many C columns; all of them
        are stripped from the returned graph.
    lambda_cv : bool
        If True, select lambda via cross-validation instead of the
        closed-form formula (Eq. 11, arXiv:2606.23880). Slower but
        data-driven.
    lambda_rule : {"density", "dT", "xcorr"}, default "xcorr"
        Closed-form rule for lambda when neither ``lambda_cv`` nor a
        ``lambda_l0`` override is given (see :func:`compute_lambda`); no effect
        under ``refine="shrink"``.
        ``"density"`` is the formula above. ``"dT"`` is ``300 / (d * T)``,
        with d the number of modelled variables and T the series length: it
        keeps the per-edge evidence needed to open a gate from growing with d,
        which under ``"density"`` drops true nonlinear edges at large d and T.
        ``"xcorr"`` also scales with the data's background lagged
        cross-correlation and is bounded to ``[0.3 / d, 0.5]``, so it does not
        vanish on long series (see :func:`compute_lambda`).
    impute : str or None
        Missing-value strategy applied before discovery.
        ``None`` — no imputation. ``'var_em'`` — iterative VAR-EM.
        ``'causal_iterative'`` falls back to ``'var_em'`` with a warning;
        ``'pairwise_complete'`` (like ``None``) needs complete data. Any
        other value, ``'mi'`` included, raises ``ValueError``.
    impute_kwargs : dict or None
        Extra keyword arguments forwarded to the imputer.
    discrete_cols : list or None
        Column names or indices of discrete variables.
    grow_rounds : int or None, default None
        Maximum grow-shrink rounds after the first fit (0 = off); None means 1
        under ``refine="gates"`` and 3 under ``refine="shrink"`` (the REAP
        configuration). Each round
        tests every lagged pair outside the candidate set with
        :func:`~causalts.grace.grow.grow_candidates`, adds the hits to the
        candidates, and refines again on the enlarged set (retrains the gates,
        or re-runs the shrink with ``refine="shrink"``). Stops early once a
        round adds nothing. Repairs edges the skeleton missed, which pruning
        alone cannot recover; a missing parent that acts only through an
        interaction with other parents is not reliably recovered. Under
        ``"gates"`` each round costs one more training run.
    grow_q : float, default 0.1
        Benjamini-Hochberg level for the grow tests.
    grow_transform : {"auto", None, "rank"}, default "auto"
        Passed to :func:`~causalts.grace.grow.grow_candidates`; ``"rank"``
        runs the grow tests on rank-Gaussianized data. ``"auto"`` means None
        under ``refine="gates"`` and ``"rank"`` under ``refine="shrink"``.
    data_transform : {"rank", None}, default "rank"
        ``"rank"`` maps every continuous column to normal scores of its ranks
        (missing values stay missing) before the skeleton, training and grow
        steps, which tames heavy-tailed noise; discrete columns keep their codes,
        except that under ``refine="shrink"`` with the spline basis the shrink and
        grow see them rank-transformed too. ``None`` uses the raw data.
    noise_model : {"student_t", "gaussian"}, default "student_t"
        Likelihood of the gated model's prediction errors. ``"student_t"``
        learns a per-variable degrees-of-freedom, so a few extreme residuals
        cannot dominate the fit; ``"gaussian"`` is the previous default.
    refine : {"gates", "shrink"}, default "gates"
        How the candidate skeleton is refined. ``"gates"`` trains the neural
        gated model (Hard Concrete gates with an L0 penalty) and cuts the gates.
        ``"shrink"`` trains nothing: each target's candidate parents are pruned
        by regression-based backward elimination
        (:func:`~causalts.grace.shrink.shrink_parents`), and ``grow_rounds``
        alternate grow and shrink. Every shrink and grow regression conditions on
        the C basis on GRACE's own skeleton (``include_C``), and on a supplied
        skeleton when ``include_C_in_model=True``. Typically an order of magnitude faster than
        ``"gates"``. Under ``"shrink"`` the gate and training options
        (``gate_threshold``, ``noise_model``, ``lambda_cv``, ``lambda_rule``, ``max_epochs``,
        ``batch_size``, ``patience``, ``device``, ``normalize``, ``model_seed``,
        ``**model_kwargs``) have no effect; lagged edges only (lag >= 1) unless
        ``contemporaneous=True``.
    shrink_alpha : float, default 0.001
        ``refine="shrink"``: significance level for keeping a parent. The shrink's
        p-values are approximate (fixed-basis F-tests) and become liberal at large
        T when effects are strongly curved; see
        :func:`~causalts.grace.shrink.shrink_parents`.
    shrink_basis : {"spline", "rff", "linear"}, default "spline"
        ``refine="shrink"``: feature block per lagged parent, used by both the
        shrink and the grow tests. ``"spline"`` (natural cubic spline, knots from
        the sample minimum to maximum), on rank-transformed data, gives extreme
        rows much lower leverage than ``"rff"``. ``"linear"``: one column per
        continuous parent, so the shrink and grow tests are linear partial
        F-tests; it assumes linear lagged effects and misses effects with no
        linear partial signal (``grow_nuisance_basis`` keeps its own default).
        Under ``"spline"`` and ``"linear"`` with ``data_transform="rank"``, the
        shrink and grow see every column rank-transformed. Variables with at most
        8 distinct values get level indicators, after levels seen in fewer than 5 rows are
        merged into a neighbour; a variable whose levels all merge into one (e.g.
        a binary one whose rare level has fewer than 5 rows) gets none (with a
        warning), so it cannot be selected.
    shrink_robust : bool, default True
        ``refine="shrink"``: Huber-clip residuals before each shrink test, which
        limits the influence of heavy-tailed noise.
    shrink_interactions : bool, default False
        ``refine="shrink"``: add pairwise products of each target's parents to the
        shrink and grow regressions (see
        :func:`~causalts.grace.shrink.shrink_parents`). Keeps precision when
        parents interact (non-additive mechanisms), where the additive fit lets
        correlated non-parents in as T grows; costs some power when targets
        have many parents.
    grow_variance : bool or None, default None
        None means True under ``refine="gates"`` with ``grow_rounds >= 1``, else
        False. Each grow round also proposes lagged edges that change a
        target's noise scale rather than its mean
        (:func:`~causalts.grace.grow.grow_variance_candidates`); the gated model's
        likelihood can keep them, a mean-based test cannot see them. Needs
        ``refine="gates"`` and ``grow_rounds >= 1``. Its test always runs on
        rank-Gaussianized data, whatever ``grow_transform``.
    grow_nuisance_basis : {"spline", "rff", "linear", None}, default "spline"
        Basis of the conditioning (parent) terms in the grow tests and, with
        ``ar_path``, the self-loop test; the tested candidate keeps its own block.
        ``"spline"``: a natural cubic spline with boundary knots at the sample
        minimum and maximum. ``"linear"``: each parent itself (discrete parents
        through level indicators); misspecified when a parent's effect is curved,
        which makes the grow tests over-reject like any fixed basis that cannot
        fit it. ``None``: the tested block's basis (the RFF block
        under ``refine="gates"``) and a linear C, as before this option (the
        conditioning on kept lag-0 parents and, with ``include_C_in_model``, on
        C for a supplied skeleton still applies). With a fixed
        RFF block the part of a persistent parent's effect it cannot fit becomes
        significant at large T, and a candidate that proxies the same drivers
        absorbs it: on null configurations (T=1000, driver autocorrelation 0.9)
        the RFF version rejected up to 32% of true nulls at level 0.001, the
        spline version about 2% or less in the tested settings. Any fixed basis
        can still over-reject at large T when a parent's effect is more wiggly
        than it can fit. A discrete parent enters the spline nuisance through one
        indicator per level, without merging rare levels.
        Under the gates the tests also take each C column through a 4-knot spline
        (with ``data_transform="rank"`` a linear trend is curved on the
        transformed scale), so they remove smooth trends C describes, at some
        cost in self-loop power at small T; a trend C does not describe, or a
        nearly noise-free one, can still make lagged proxies look causal, so
        detrend first or use ``data_transform=None`` there. Under
        ``refine="shrink"`` with the spline basis, ``"spline"`` and ``None`` give
        the same results on continuous data and differ only for a discrete
        parent with a level seen in fewer than 5 rows.
    effect_floor : float, default ``EFFECT_FLOOR`` (= 1 - exp(-0.02), about 0.0198)
        Minimum effect of an edge, as an adjusted partial R^2: the share of its
        target's unexplained variance (after the target's own lags and other parents)
        the edge explains, corrected for chance fit. Free of units and of T. It is
        applied twice: the grow tests add a BH-rejected candidate only if its effect
        reaches the floor, and after the gates (and the lag-0 step) every lagged cross
        edge whose unique effect on the mean or the scale of its target is below it is
        pruned (:func:`~causalts.grace.grow.prune_effect_floor`; self-loops and lag-0
        edges stay). The default is 0.01 nats of predictive gain per observation.
        Significance tests and the L0 gates keep any real dependence once T is large,
        so on long real series (only approximately sparse) the graph otherwise fills
        with real but negligible edges. ``0`` turns both off (the behaviour before
        this option). Applies with ``refine="gates"``.
        ``gate_values`` and ``gate_threshold`` of the result describe the gates
        before this pruning; ``effect_pruned`` marks the edges it removed, so a
        gate-based score that should agree with ``cg_tig`` must zero those.
    shrink_effect_floor : None, 'adaptive' or float, default None
        ``refine="shrink"`` only. After the shrink and grow rounds (before the lag-0
        step), prune lagged cross edges whose unique effect on their target is
        small (:func:`~causalts.grace.grow.prune_effect_floor` with the shrink's
        blocks and C conditioning; self-loops stay). ``'adaptive'``: per target,
        backward elimination of edges below ``max(0.01, 0.2 * strongest)``,
        ``strongest`` the largest effect among the target's cross edges
        (``SHRINK_EFFECT_FLOOR_ADAPTIVE``), so the threshold scales with each
        target's signal; a float is a fixed floor. It also drops real parents
        weaker than a fifth of the target's strongest (or below 0.01), so leave it
        off when such weak parents matter more than precision. Not available with
        ``shrink_interactions=True`` (it scores additive blocks). ``None`` keeps the
        shrink's graph (the behaviour before this option). On long series (T in the
        thousands) the shrink and grow tests keep real but negligible
        dependencies; on held-out CausalRivers river graphs (T=7304) ``'adaptive'``
        cut SHD per graph from 11.4 to 6.4 and raised F1 from 0.40 to 0.44, and on
        simulated graphs with T up to 1000 it changed lagged F1 by +0.004 on
        average (no setting lost more than 0.007). ``edge_pvalue`` and
        ``edge_strength`` still describe the shrink's tests; ``effect_pruned``
        marks the edges this step removed.
    ar_path : bool or None, default None
        None means True under ``refine="gates"`` with ``max_lag >= 1``, else
        False. ``refine="gates"`` only. The gated model gets an ungated
        per-target head on the target's own lags (linear plus a small MLP), and
        self-loops leave the gated part. Cross edges are cut at the larger of
        the Li cutoff of the cross gates and 0.5 under ``gate_threshold`` 'li'
        and, for GRACE's own skeleton, 'auto'; a supplied skeleton under 'auto'
        gets that cut only when its cross gates form two clusters, else 0.5
        (as without ``ar_path``). A float cuts at that value. Each self-loop lag
        is then kept if a partial F-test of adding it (the lag alone and a
        4-knot spline of it, Bonferroni over the tests run;
        ``self_loop_test(test_basis="union")``) to an additive regression of the target on its kept cross parents (lag-0
        ones under ``include_instantaneous`` if not kept in both directions), its
        other own lags and the C basis (when the grow tests use it or the model
        includes C) gives p < 0.001 (per test, not family-wise: nominally
        0.001 * d * max_lag false self-loops when none are real, more where the
        null is misspecified, e.g. a trend C does not fully remove;
        :func:`~causalts.grace.grow.self_loop_test`). Strongly autoregressive
        targets otherwise make the gates of real cross edges collapse, and the
        gated self-loop absorbs signal. The test always runs on rank-Gaussianized
        data, whatever ``data_transform`` (on raw heavy-tailed data the F-test
        over-rejects), and warns when a test is undefined (too few rows for the
        kept parents and lags); that self-loop is then not kept. It is on the
        conditional mean, so an own lag that acts only on the noise scale
        (ARCH-type) is not found under ``ar_path``; grow rounds leave self-loops
        to the test. Self-loop entries of ``gate_values`` are 0 under
        ``ar_path``: they are not gated, and the formula lambda's density counts
        the cross candidates only.
    self_loop_basis : {"union", "rff"}, default "union"
        Tested block of the ``ar_path`` self-loop test
        (``self_loop_test(test_basis=...)``). ``"rff"`` reproduces ``ar_path``
        output from before the union test. Ignored without ``ar_path``.
    contemporaneous : bool, default False
        ``refine="shrink"`` only. After the shrink and grow rounds, find
        contemporaneous (lag-0) edges with CDNOTS+
        (:func:`~causalts.cdnots.phase3_utils.run_cdnots_plus`) on the shrink's
        data, with every lagged edge pinned to the shrink's selection (kept edges
        required, all others forbidden) and C included exactly when the shrink
        conditioned on it: CDNOTS+ tests lag-0 adjacencies conditioning on the
        selected lagged parents, and orients them by its collider and Meek rules
        (which use the selected lagged arrows) and, with C, its nonstationarity
        rule. Oriented lag-0 edges go into ``cg_tig[:, :, 0]``;
        unoriented ones are dropped there, as in CDNOTS+, and kept in
        ``to_marks()`` (``"o-o"``) and in ``contemporaneous_result``. The lagged
        edges are unchanged. With the default False, the shrink stays lagged-only and
        its output is unchanged.
    contemporaneous_test : str or CIT_Base, default "spline"
        CI test for the lag-0 step. ``"spline"`` is the natural-spline block
        partial F with Huber-clipped residuals (the shrink's own test under
        ``shrink_basis="spline"``), both directions Cauchy-combined, on every
        column rank-transformed (with ``data_transform="rank"``); its p-values
        share the shrink's approximations: liberal when effects are wiggly. Otherwise a registered
        name (:func:`~causalts.ci_tests.create_ci_test`), e.g. ``"raft"`` for a
        calibrated test at some cost in power at small T, or an instance.
    contemporaneous_alpha : float, default 0.001
        Significance level of the lag-0 step.
    ci_test : object, optional
        Accepted so ``causalts.algorithms.run_algorithm`` can pass its CI-test
        instance; not used (a warning says so). GRACE builds its CI test on its
        transformed data; choose the test with ``ci_test_class``.
    knowledge : CausalKnowledge or None
        Edge knowledge at fixed lags (``forbid_edge``, ``require_edge`` at one
        lag or with ``quantifier="all"``, and the deprecated ``add_*_edge``);
        ``quantifier="any"`` ranges and ancestor constraints raise
        ``NotImplementedError``. Enforced through the whole run: the CDNOTS
        skeleton gets the knowledge; forbidden cells are removed from the
        candidates, their gates stay closed and the grow rounds never test them;
        required cells join the candidates, their gates are pinned open (under
        ``refine="shrink"`` they are never eliminated) and no cutoff, effect
        floor or self-loop test removes them. Under ``ar_path`` self-loops are
        set by the knowledge where it names them, and a forbidden self-lag is
        dropped from the AR head's inputs and from the self-loop test, so it is
        not a model input either. A required lag-0 edge needs a
        run that models lag 0 (``include_instantaneous=True`` under ``"gates"``,
        ``contemporaneous=True`` under ``"shrink"``), else ``ValueError``; under
        ``contemporaneous`` the lag-0 cells go to CDNOTS+ as background
        knowledge. Raw ``background_knowledge=`` is not accepted.
    **model_kwargs : dict
        Forwarded to GatedCausalDiscovery.

    Returns
    -------
    GraceResult
        Result object with attributes ``cg_tig`` (binary graph),
        ``gate_values`` (continuous gate values; ``None`` under
        ``refine="shrink"``, which sets ``edge_pvalue`` and ``edge_strength``
        instead), ``skeleton``, ``lambda_l0``, ``gate_threshold``, ``refine``,
        ``runtime``, and inherited plotting / DoWhy bridge methods.
    """
    import time as _time
    import warnings

    from ..cdnots.phase3_utils import _C_PRESET_LABELS, make_c_array, run_cdnots

    _check_impute(impute, "run_cdnots_gated")
    _check_grace_inputs(
        df,
        max_lag,
        alpha,
        skeleton,
        gate_threshold,
        discrete_cols,
        data_transform,
        lag0_reads_discrete=contemporaneous
        and _lag0_test_reads_discrete(contemporaneous_test),
    )

    # Defaults that depend on the refinement: the gated configuration of the GRACE
    # paper (AR head, one grow round with scale candidates) under "gates"; the REAP
    # configuration (three grow rounds on rank-transformed data) under "shrink".
    gates = refine == "gates"
    if grow_rounds is None:
        grow_rounds = 1 if gates else 3
    if grow_transform == "auto":
        grow_transform = None if gates else "rank"
    if grow_variance is None:
        grow_variance = gates and grow_rounds >= 1
    if ar_path is None:
        ar_path = gates and max_lag >= 1

    t0 = _time.time()
    num_vars = df.shape[1]
    _warn_unused_ci_test(ci_test, "run_cdnots_gated")
    _check_model_kwargs(
        model_kwargs,
        "run_cdnots_gated",
        reserved=(
            "num_vars",
            "max_lag",
            "noise_model",
            "normalize_l0",
            "steps_per_epoch",
            "ar_exog_cols",
        ),
        needs_model=gates,
    )
    if isinstance(gate_threshold, str) and gate_threshold not in ("auto", "li"):
        raise ValueError(
            f"gate_threshold must be a float, 'auto' or 'li', got {gate_threshold!r}"
        )
    own_skeleton = skeleton is None
    if lambda_rule not in ("density", "dT", "xcorr"):
        raise ValueError(
            f"lambda_rule must be 'density', 'dT' or 'xcorr', got {lambda_rule!r}"
        )
    if refine not in ("gates", "shrink"):
        raise ValueError(f"refine must be 'gates' or 'shrink', got {refine!r}")
    if refine == "shrink":
        if model_kwargs.get("include_instantaneous"):
            raise ValueError("refine='shrink' handles lagged edges only (lag >= 1)")
        if max_lag < 1:
            raise ValueError("refine='shrink' needs max_lag >= 1 (lagged edges only)")
        from .grow import _check_basis

        _check_basis(shrink_basis, "shrink_basis")
        if not 0 < shrink_alpha < 1:
            raise ValueError(f"shrink_alpha must be in (0, 1), got {shrink_alpha!r}")
        if impute not in ("var_em", "causal_iterative") and df.isna().any().any():
            raise ValueError(
                "refine='shrink' needs data without missing values; impute first "
                "(e.g. impute='var_em')"
            )
    if contemporaneous:
        if refine != "shrink":
            raise ValueError("contemporaneous=True needs refine='shrink'")
        if not 0 < contemporaneous_alpha < 1:
            raise ValueError(
                "contemporaneous_alpha must be in (0, 1), got "
                f"{contemporaneous_alpha!r}"
            )
        from .contemporaneous import check_ci_test

        check_ci_test(contemporaneous_test)
    if not 0 <= effect_floor < 1:
        raise ValueError(f"effect_floor must be in [0, 1), got {effect_floor!r}")
    if shrink_effect_floor is not None:
        if refine != "shrink":
            raise ValueError("shrink_effect_floor applies with refine='shrink' only")
        if shrink_interactions:
            # the floor scores each parent's additive block alone, so a parent that
            # acts only through an interaction would be pruned
            raise ValueError(
                "shrink_effect_floor does not support shrink_interactions=True"
            )
        if isinstance(shrink_effect_floor, str):
            if shrink_effect_floor != "adaptive":
                raise ValueError(
                    "shrink_effect_floor must be None, 'adaptive' or a float in "
                    f"[0, 1), got {shrink_effect_floor!r}"
                )
        elif isinstance(shrink_effect_floor, bool) or not (
            isinstance(shrink_effect_floor, numbers.Real)
            and 0 <= shrink_effect_floor < 1
        ):
            raise ValueError(
                "shrink_effect_floor must be None, 'adaptive' or a float in [0, 1), "
                f"got {shrink_effect_floor!r}"
            )
    if grow_rounds > 0:  # checked here so a typo fails before the skeleton run
        if not 0 < grow_q < 1:
            raise ValueError(f"grow_q must be in (0, 1), got {grow_q!r}")
        if grow_transform not in (None, "rank"):
            raise ValueError(
                f"grow_transform must be None or 'rank', got {grow_transform!r}"
            )
    from .grow import _check_nuisance

    _check_nuisance(grow_nuisance_basis, "grow_nuisance_basis")
    if self_loop_basis not in ("union", "rff"):
        raise ValueError(
            f"self_loop_basis must be 'union' or 'rff', got {self_loop_basis!r}"
        )
    if grow_variance and (refine != "gates" or grow_rounds < 1):
        raise ValueError(
            "grow_variance needs refine='gates' and grow_rounds >= 1, got "
            f"refine={refine!r}, grow_rounds={grow_rounds!r}"
        )
    if model_kwargs.get("ar_hidden") is not None:
        if not ar_path:
            raise ValueError("ar_hidden only applies with ar_path=True")
        _check_ar_hidden(model_kwargs["ar_hidden"])
    if ar_path:
        if refine != "gates":
            raise ValueError("ar_path is a gated-model option; it needs refine='gates'")
        if max_lag < 1:
            raise ValueError("ar_path needs max_lag >= 1 (self-loops are lagged)")
        model_kwargs["ar_path"] = True
    elif (
        gates
        and isinstance(gate_threshold, numbers.Real)
        and not isinstance(gate_threshold, bool)
        and gate_threshold <= 0
    ):
        from .._warnings import external_stacklevel

        # Without ar_path the fixed cut is applied to every gate cell, and a
        # masked (closed) gate is 0, so a cut <= 0 selects closed gates too.
        warnings.warn(
            f"gate_threshold={gate_threshold!r} with ar_path=False also selects "
            "closed gates (gate value 0), including lag-0 cells and cells "
            "outside the candidate skeleton; use a positive cutoff, 'auto' or "
            "'li'",
            UserWarning,
            stacklevel=external_stacklevel(),
        )
    if data_transform not in (None, "rank"):
        raise ValueError(
            f"data_transform must be None or 'rank', got {data_transform!r}"
        )
    knowledge_plan = _compile_knowledge(
        knowledge, df.columns, max_lag, "GRACE" if gates else "REAP"
    )
    kn_forbid, kn_require = _knowledge_masks(knowledge_plan, max_lag)
    if kn_require is not None and kn_require[:, :, 0].any():
        if not (
            model_kwargs.get("include_instantaneous") if gates else contemporaneous
        ):
            c, e = np.argwhere(kn_require[:, :, 0])[0]
            raise ValueError(
                f"knowledge requires the lag-0 edge {df.columns[c]} -> "
                f"{df.columns[e]}, but this run finds lagged edges only; use "
                + ("include_instantaneous=True" if gates else "contemporaneous=True")
                + " to model lag-0 edges"
            )
    # Validate the preset up front (and learn its width) so a typo fails before
    # the expensive skeleton run rather than after it.
    if include_C or include_C_in_model:
        c_width = make_c_array(len(df), c_preset).shape[1]
    n_c_cols = c_width if include_C else 0
    if include_C_in_model and not include_C and refine == "gates":
        raise ValueError(
            "include_C_in_model=True requires include_C=True: the model's C "
            "columns are masked by the skeleton's, so a skeleton without C "
            "leaves them permanently closed."
        )

    # ---- Pre-impute df so both skeleton and neural model use clean data ----
    if impute is not None and df.isna().any().any():
        if impute in ("var_em", "causal_iterative"):
            if impute == "causal_iterative":
                warnings.warn(
                    "impute='causal_iterative' is not supported in GRACE "
                    "(circular dependency with cdnots). Falling back to 'var_em'.",
                    UserWarning,
                    stacklevel=2,
                )
            from ..imputation import var_em_impute

            n_missing = int(df.isna().sum().sum())
            df = var_em_impute(df, **(impute_kwargs or {}))
            if verbose:
                print(f"  Imputed {n_missing} NaN values via VAR-EM")

    df_input = df  # the result keeps the caller's data, not the transformed copy
    # "xcorr" lambda rule: background dependence of the caller's (imputed) data,
    # measured before any rank transform. The rule was calibrated on Pearson
    # correlations of the untransformed series, also for runs whose model saw ranks.
    xcorr = (
        background_xcorr(df.to_numpy(dtype=float), max_lag)
        if lambda_rule == "xcorr"
        and refine == "gates"
        and not lambda_cv
        and model_kwargs.get("lambda_l0") is None
        else None
    )
    spline_refine = refine == "shrink" and shrink_basis == "spline"
    # The linear basis is fed the same fully ranked data as the spline one under
    # data_transform="rank" (bounded tails for every column, including discrete
    # ones with more than 8 levels), but raw values need no warning for it.
    rank_all_refine = refine == "shrink" and shrink_basis in ("spline", "linear")
    X_refine = None  # shrink and grow data; None means use df as is
    lag0_spline = contemporaneous and isinstance(contemporaneous_test, str)
    lag0_spline = lag0_spline and contemporaneous_test == "spline"
    X_lag0 = None  # lag-0 step data when it differs from X_refine / df
    if lag0_spline and data_transform is None and not spline_refine:
        warnings.warn(
            "contemporaneous_test='spline' with data_transform=None builds spline "
            "features on raw values, whose boundary knots sit at the sample minimum "
            "and maximum, so an outlier can get leverage near 1 and decide a test. "
            "Use data_transform='rank' unless the data have no outliers.",
            UserWarning,
            stacklevel=2,
        )
    if spline_refine and data_transform is None:
        warnings.warn(
            "refine='shrink' with data_transform=None feeds raw values to the shrink "
            "and grow spline features, whose boundary knots sit at the sample "
            "minimum and maximum, so an outlier (or a rare extreme level of an "
            "integer column) can get leverage near 1 and decide its tests. Use "
            "data_transform='rank' unless the data have no outliers.",
            UserWarning,
            stacklevel=2,
        )
    if data_transform == "rank":
        from scipy.stats import norm, rankdata

        from ..cdnots._prep import _detect_discrete_cols

        # Resolve discrete columns on the raw data: ranking would turn their
        # integer codes into Gaussian scores and hide them from CDNOTS's own
        # detection. They stay unranked and are passed on explicitly.
        if discrete_cols is None:
            discrete_cols = _detect_discrete_cols(df, len(df))
            if discrete_cols and skeleton is None:
                # run_cdnots only warns when it detects them itself; keep the hint.
                warnings.warn(
                    f"Detected discrete columns: {discrete_cols}. CDNOTS will wrap "
                    "its CI test in StratifiedCIT for them (unless the test handles "
                    "discrete data natively). Pass discrete_cols=[] to disable.",
                    UserWarning,
                    stacklevel=2,
                )
        else:
            # A selector is a column label first; an integer that is not a label
            # is a position.
            discrete_cols = [
                (
                    df.columns[c]
                    if c not in df.columns and isinstance(c, (int, np.integer))
                    else c
                )
                for c in discrete_cols
            ]
        X = df.to_numpy(dtype=float)
        X_all = X.copy()  # every column rank-transformed
        for j in range(X.shape[1]):
            ok = ~np.isnan(X[:, j])
            X_all[ok, j] = norm.ppf((rankdata(X[ok, j]) - 0.5) / ok.sum())
        disc = [j for j, col in enumerate(df.columns) if col in discrete_cols]
        Xr = X_all.copy()
        Xr[:, disc] = X[:, disc]
        if rank_all_refine:
            # The shrink's and grow's spline or linear features need bounded tails
            # (a rare extreme value of a raw integer column would get leverage near
            # 1), so both see every column rank-transformed; only CDNOTS keeps the
            # codes.
            X_refine = X_all
        elif lag0_spline:
            X_lag0 = X_all  # the lag-0 spline test needs the same bounded tails
        df = pd.DataFrame(Xr, index=df.index, columns=df.columns)

    if gates:
        _require_neural()  # after the option checks, before the skeleton
        from ._train import check_device, check_epochs, check_seed

        check_device(device)  # fail here, not at the first fit
        if model_seed is not None:
            check_seed(model_seed)
        if max_epochs is not None:  # None warns at the fit
            check_epochs(max_epochs)

    # ---- Step 1: CDNOTS Skeleton ----
    if skeleton is not None and refine == "gates":
        want = num_vars + (n_c_cols if include_C_in_model else 0)
        if np.shape(skeleton) != (want, want, max_lag + 1):
            raise ValueError(
                f"skeleton must have shape {(want, want, max_lag + 1)} for "
                "refine='gates'"
                + (
                    f" (the {num_vars} variables followed by the {n_c_cols} C "
                    "columns, since include_C_in_model=True)"
                    if include_C_in_model
                    else ""
                )
                + f", got {np.shape(skeleton)}"
            )
    skeleton_bk = None  # the plan's cells, over CDNOTS's window
    if skeleton is not None:
        t_skeleton = skeleton_runtime
        if verbose:
            print("Step 1: Using pre-computed skeleton")
    else:
        if verbose:
            print("Step 1: CDNOTS skeleton discovery...")

        if ci_test_class is None:
            ci_test_class = _get_parcorr_class()

        skeleton_test = ci_test_class(np.ascontiguousarray(df.values))
        if knowledge_plan is not None and (
            knowledge_plan.forbidden or knowledge_plan.required
        ):
            from ..cdnots.phase3_utils import plan_background_knowledge

            skeleton_bk = plan_background_knowledge(
                knowledge_plan, max_lag, include_C, num_c_cols=n_c_cols
            )
        cdnots_res = run_cdnots(
            df=df,
            indep_test=skeleton_test,
            num_lags=max_lag,
            include_C=include_C,
            c_preset=c_preset,
            alpha=alpha,
            stable=True,
            show_progress=verbose,
            discrete_cols=discrete_cols,
            background_knowledge=skeleton_bk,
        )

        skel_vars = num_vars + n_c_cols if include_C_in_model else num_vars
        skeleton = _cdnots_graph_to_binary(cdnots_res.cg_tig, skel_vars, max_lag)
        t_skeleton = _time.time() - t0
    kn_domain = None  # forbidden cells that were candidates before knowledge
    if kn_forbid is not None:
        # A skeleton run here had the knowledge applied, and CDNOTS searches its
        # whole window, so every forbidden cell left it because of the knowledge.
        # A caller's skeleton was built without it: only its own cells count.
        kn_domain = kn_forbid.copy()
        if skeleton_bk is None:
            kn_domain &= np.asarray(skeleton)[:num_vars, :num_vars] != 0
        # Forbidden cells leave the candidates (so their gates are masked closed
        # and the shrink never sees them); required cells join them.
        skeleton = np.array(skeleton, copy=True)
        block = skeleton[:num_vars, :num_vars]
        block[kn_forbid] = 0
        block[kn_require] = 1

    # Optionally append the C basis columns to the model data
    if include_C_in_model:
        C_cols = pd.DataFrame(
            make_c_array(len(df), c_preset),
            columns=_C_PRESET_LABELS.get(c_preset, [f"C{i}" for i in range(n_c_cols)]),
        )
        df_model = pd.concat([df.reset_index(drop=True), C_cols], axis=1)
        model_num_vars = num_vars + n_c_cols
        if ar_path:  # C is an input, not a target with its own autoregression
            model_kwargs["ar_exog_cols"] = n_c_cols
    else:
        df_model = df
        model_num_vars = num_vars

    n_possible = model_num_vars * model_num_vars * (max_lag + 1) - model_num_vars
    pinned = None  # required cells over the model's variables (C columns last)
    if kn_require is not None and kn_require.any():
        pinned = np.zeros((model_num_vars, model_num_vars, max_lag + 1), dtype=bool)
        pinned[:num_vars, :num_vars] = kn_require

    ar_forbidden = None  # forbidden self-lags, kept out of the AR head
    if ar_path and kn_forbid is not None and kn_forbid[:, :, 1:].any():
        diag = kn_forbid[np.arange(num_vars), np.arange(num_vars), 1:]
        if diag.any():
            ar_forbidden = np.zeros(
                (model_num_vars, model_num_vars, max_lag + 1), dtype=bool
            )
            ar_forbidden[:num_vars, :num_vars] = kn_forbid

    def _unpinned(gate_values):
        """Gate values with the required cells zeroed, for choosing a cutoff."""
        if kn_require is None:
            return gate_values
        return np.where(kn_require, 0.0, gate_values)

    def _apply_knowledge(G):
        """Required cells set, forbidden cells cleared, over the d variables."""
        if kn_forbid is None:
            return G
        G = np.array(G, copy=True)
        G[:num_vars, :num_vars][kn_forbid] = 0
        G[:num_vars, :num_vars][kn_require] = 1
        return G

    # neural training state; the regression-based shrink needs none
    if refine == "gates":
        # Prepare data (before lambda selection — CV needs the dataset)
        dataset = prepare_data(df_model, max_lag, normalize=normalize)
        N = len(dataset)
        if batch_size is None:
            batch_size = max(32, min(N // 8, 256))
        steps_per_epoch = math.ceil(N / batch_size)

        # No lag concentration penalty by default — the skeleton already
        # determines lag structure.  Set lambda_lag_group > 0 to enforce
        # at most max_lags_per_pair active lags per pair.
        model_kwargs.setdefault("lambda_lag_group", 0.0)
        # Allow callers to override the computed lambda via model_kwargs
        lambda_override = model_kwargs.pop("lambda_l0", None)

        if device is None or device == "auto":
            accelerator = _detect_accelerator()
        else:
            accelerator = device

    self_loop_pv = None  # p-values of the last self-loop test (ar_path)
    self_loop_defined = None  # its defined tests, forbidden own lags included

    def _fit_and_cut(skeleton):
        """Train the gated model on ``skeleton``; return gates, lambda and graph."""
        nonlocal self_loop_pv, self_loop_defined
        if ar_path:  # density over the gates the model trains: cross, lag-0 masked
            m = skeleton.shape[0]  # unless include_instantaneous
            lags = slice(0 if model_kwargs.get("include_instantaneous") else 1, None)
            trained = (np.asarray(skeleton) != 0)[:, :, lags] & ~np.eye(m, dtype=bool)[
                :, :, None
            ]
            n_cand = m * (m - 1) * trained.shape[2]
            density = int(trained.sum()) / n_cand if n_cand > 0 else 0.0
        else:
            density = int(skeleton.sum()) / n_possible if n_possible > 0 else 0.0
        # Select lambda: cross-validation or closed-form formula (Eq. 11, arXiv:2606.23880)
        if lambda_override is not None:
            lambda_l0, lambda_src = lambda_override, "override"
        elif lambda_cv:
            lambda_src = "CV"
            lambda_l0 = compute_lambda_cv(
                dataset,
                model_num_vars,
                max_lag,
                skeleton,
                model_kwargs=dict(model_kwargs, noise_model=noise_model),
                batch_size=batch_size,
                model_seed=model_seed,
                device=device,
                verbose=verbose,
                pinned=pinned,
                ar_forbidden=ar_forbidden,
            )
        else:
            lambda_src = "formula"
            lambda_l0 = compute_lambda(
                model_num_vars, len(df_model), density, rule=lambda_rule, xcorr=xcorr
            )
        if verbose:
            print(f"  lambda_L0={lambda_l0:.4f} ({lambda_src})")

        if model_seed is not None:
            seed_everything(model_seed)

        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        model = GatedCausalDiscovery(
            num_vars=model_num_vars,
            noise_model=noise_model,
            max_lag=max_lag,
            lambda_l0=float(lambda_l0),
            normalize_l0=True,
            steps_per_epoch=steps_per_epoch,
            **model_kwargs,
        )
        model.init_from_skeleton(skeleton)
        model.set_skeleton_mask(skeleton)
        if pinned is not None:
            model.set_pinned_mask(pinned)
        if ar_forbidden is not None:
            model.set_ar_forbidden(ar_forbidden)

        fit_model(
            model,
            loader,
            max_epochs=max_epochs,
            accelerator=accelerator,
            monitor="train_loss",
            patience=patience,
            deterministic=model_seed is not None,
        )

        _, gate_values = model.get_estimated_graph(threshold=None)
        # Strip C columns if include_C_in_model — keep only the original d variables
        if include_C_in_model:
            gate_values = gate_values[:num_vars, :num_vars, :]

        if ar_path:
            # Self-loops are not gated. Cross edges are cut at max(Li of the cross
            # gates, 0.5) under 'auto'/'li' (0.5 is the gate's decision boundary;
            # with the AR head, gates of edges without signal fall below it),
            # self-loops by a partial F-test given them.
            from .grow import self_loop_test

            n_gated = gate_values.shape[0]
            off_diag = ~np.eye(n_gated, dtype=bool)[:, :, None]
            cand = off_diag & (np.asarray(skeleton)[:n_gated, :n_gated] != 0)
            # Pinned (required) gates are left out of the cutoff, as below.
            cross_g = np.where(cand, _unpinned(gate_values), 0.0)
            # As below: a supplied skeleton under 'auto' gets Li only when the
            # cross gates form two clusters, else the plain 0.5 cut.
            unimodal = (
                gate_threshold == "auto"
                and not own_skeleton
                and not gates_bimodal(
                    cross_g,
                    stretch_gamma=model_kwargs.get("stretch_gamma", -0.1),
                    stretch_zeta=model_kwargs.get("stretch_zeta", 1.1),
                )
            )
            if unimodal:  # at or above, as for 'auto_unimodal'
                cut, rule = 0.5, "ar_auto_unimodal"
                G_hat = ((cross_g >= cut) & cand).astype(np.int8)
            elif gate_threshold in ("auto", "li"):  # strictly above, as for Li
                c_li = li_threshold(cross_g)
                cut = max(0.5 if c_li is None else c_li, 0.5)
                rule = "ar_li_fallback" if c_li is None else "ar_li_floor"
                G_hat = ((cross_g > cut) & cand).astype(np.int8)
            else:  # at or above, as for the 'fixed' rule
                cut, rule = float(gate_threshold), "ar_fixed"
                G_hat = ((cross_g >= cut) & cand).astype(np.int8)
            # Required cells are exempt from the cutoff (and condition the
            # self-loop test); a required lag-0 cell implies include_instantaneous.
            G_hat = _apply_knowledge(G_hat)
            if not model_kwargs.get("include_instantaneous"):
                G_hat[:, :, 0] = 0
            self_loops, self_loop_pv, self_loop_defined = self_loop_test(
                # Always on rank-Gaussianized data: the F-test is not robust to
                # heavy tails, and re-ranking data_transform="rank" output is a no-op.
                df.to_numpy(dtype=float),
                G_hat[:num_vars, :num_vars].astype(bool),
                max_lag,
                transform="rank",
                exog=c_tests,
                nuisance_basis=grow_nuisance_basis,
                test_basis=self_loop_basis,
                exclude=kn_forbid,
                return_pvalues=True,
                return_defined=True,
            )
            G_hat = (G_hat.astype(bool) | self_loops).astype(np.int8)
            G_hat = _apply_knowledge(G_hat)  # forbidden / required self-loops
            np.fill_diagonal(G_hat[:, :, 0], 0)
            return gate_values, lambda_l0, G_hat, cut, rule

        # Gates outside the skeleton are masked to 0, so Li sees only candidates.
        # Pinned (required) gates are left out of the cutoff: they are kept anyway
        # and must not move the cut of the other edges.
        thr_g = _unpinned(gate_values)
        # 'auto': GRACE's own CDNOTS skeleton is loose by construction, so Li;
        # a supplied skeleton may already be precise (one cluster of open
        # gates), so Li only when the gates form two clusters, else 0.5.
        use_li = gate_threshold == "li" or (
            gate_threshold == "auto"
            and (
                own_skeleton
                or gates_bimodal(
                    thr_g,
                    stretch_gamma=model_kwargs.get("stretch_gamma", -0.1),
                    stretch_zeta=model_kwargs.get("stretch_zeta", 1.1),
                )
            )
        )
        if use_li:
            cut = li_threshold(thr_g)
            rule = "li" if cut is not None else "li_fallback"
            if cut is None:
                cut = 0.5
            G_hat = (thr_g > cut).astype(np.int8)
        elif gate_threshold == "auto":
            cut, rule = 0.5, "auto_unimodal"
            G_hat = (thr_g >= cut).astype(np.int8)
        else:
            cut = float(gate_threshold)
            rule = "fixed"
            G_hat = (thr_g >= cut).astype(np.int8)
        # Required cells are exempt from the cutoff; forbidden gates are masked
        # closed, cleared here too so a cutoff of 0 cannot select them.
        G_hat = _apply_knowledge(G_hat)
        # Zero self-loops at lag 0
        np.fill_diagonal(G_hat[:, :, 0], 0)
        return gate_values, lambda_l0, G_hat, cut, rule

    # The C basis CDNOTS used conditions the grow tests, the AR path's self-loop
    # test and the regression-based shrink on GRACE's own skeleton. A supplied skeleton
    # never used C, unless include_C_in_model puts C in the model (in the gated
    # model, or in every shrink regression); then those tests condition on it too.
    use_c = (include_C and own_skeleton) or include_C_in_model
    c_exog = make_c_array(len(df), c_preset) if use_c else None
    # Under the gates the grow and self-loop tests take C through the spline
    # nuisance basis too: with data_transform="rank" a linear trend is curved on
    # the transformed scale, which a linear C column cannot remove, and a lagged
    # proxy of the trend then looks causal. The shrink keeps C linear, as in its
    # own regressions.
    # Four knots: a smooth function of time also absorbs the slow part of an
    # autoregression, so more flexibility costs self-loop power at small T (pure
    # AR(1), phi 0.5, T=100: 0.49 with linear C, 0.36 with 4 knots, 0.10 with 8)
    # for little extra trend protection (false self-loops on a ranked quadratic
    # trend, noise sd 0.1: 95% linear C, 4.4% with 4 knots, 1.9% with 8).
    c_tests = c_exog
    if c_exog is not None and refine == "gates" and grow_nuisance_basis == "spline":
        from .grow import _is_discrete, _level_indicators, spline_basis

        c_tests = np.column_stack(
            [
                _level_indicators(c) if _is_discrete(c) else spline_basis(c, n_knots=4)
                for c in np.asarray(c_exog, float).T
            ]
        )
    edge_pvalue = edge_strength = None

    def _refine(skeleton):
        """Refine ``skeleton``: gates (train + cut) or regression-based shrink."""
        nonlocal edge_pvalue, edge_strength
        if refine == "gates":
            return _fit_and_cut(skeleton)
        from .shrink import shrink_parents

        G, edge_pvalue, edge_strength = shrink_parents(
            X_refine if X_refine is not None else df.to_numpy(dtype=float),
            skeleton[:num_vars, :num_vars, :],
            max_lag,
            alpha=shrink_alpha,
            robust=shrink_robust,
            basis=shrink_basis,
            exog=c_exog,
            interactions=shrink_interactions,
            protect=kn_require,
        )
        if kn_require is not None:
            # A required parent with no feature columns is never tested; keep it.
            G[:, :, 1:] |= kn_require[:, :, 1:]
        return None, None, G.astype(np.int8), None, None

    if verbose:
        print(
            f"  Skeleton: {int(skeleton.sum())} edges, "
            f"density={int(skeleton.sum()) / max(n_possible, 1):.3f} "
            f"({t_skeleton:.1f}s)"
        )
        if refine == "gates":
            print("\nStep 2: Single gated training with skeleton mask...")
        else:
            print("\nStep 2: Regression-based shrink of the skeleton...")

    # ---- Steps 2-3: gated training then cutoff, or regression-based shrink ----
    gate_values, lambda_l0, G_hat, cut, threshold_rule = _refine(skeleton)
    t_training = _time.time() - t0 - t_skeleton
    if verbose:
        if refine == "gates":
            print(
                f"  Training done: {int(G_hat.sum())} edges kept at cutoff {cut:.3f} "
                f"[{threshold_rule}] ({t_training:.1f}s)"
            )
        else:
            print(f"  Shrink done: {int(G_hat.sum())} edges kept ({t_training:.1f}s)")

    # ---- Step 4 (optional): grow-shrink recall repair ----
    grow_history = []
    grow_tested = np.zeros((num_vars, num_vars, max_lag + 1), dtype=bool)
    if grow_rounds > 0:
        from .grow import grow_candidates, grow_variance_candidates

        X_grow = X_refine if X_refine is not None else df.to_numpy(dtype=float)
        if np.isnan(X_grow).any():
            raise ValueError("grow_rounds > 0 needs data without missing values")
        # Condition the grow tests on the same C basis as the refinement (``c_exog``,
        # see ``use_c`` above), so series that share only a trend are not re-added.
        for rnd in range(1, grow_rounds + 1):
            sk_d = skeleton[:num_vars, :num_vars, :].astype(bool)
            if ar_path:  # self-loops are decided by the F-test, never grown
                sk_d = sk_d | np.eye(num_vars, dtype=bool)[:, :, None]
            if kn_forbid is not None:  # not candidates: not tested, not grown
                sk_d = sk_d | kn_forbid
            add, n_tests, tested = grow_candidates(
                X_grow,
                G_hat.astype(bool),
                sk_d,
                max_lag,
                grow_q,
                grow_transform,
                exog=c_tests,
                basis=shrink_basis if refine == "shrink" else "rff",
                interactions=refine == "shrink" and shrink_interactions,
                nuisance_basis=grow_nuisance_basis,
                effect_floor=effect_floor if refine == "gates" else 0.0,
                return_tested=True,
            )
            grow_tested |= tested
            n_tests_var = n_added_var = None
            if grow_variance:
                add_v, n_tests_var, tested_v = grow_variance_candidates(
                    X_grow,
                    G_hat.astype(bool) | add,  # fresh mean parents enter the fit
                    sk_d | add,
                    max_lag,
                    grow_q,
                    "rank",
                    exog=c_tests,
                    nuisance_basis=grow_nuisance_basis,
                    effect_floor=effect_floor if refine == "gates" else 0.0,
                    return_tested=True,
                )
                grow_tested |= tested_v
                n_added_var = int((add_v & ~add).sum())
                add = add | add_v
            n_added = int(add.sum())
            grow_history.append({"round": rnd, "n_tests": n_tests, "n_added": n_added})
            if n_tests_var is not None:  # a separate BH family, also at grow_q
                grow_history[-1]["n_tests_variance"] = n_tests_var
                grow_history[-1]["n_added_variance"] = n_added_var
            if verbose and n_tests_var is None:
                print(f"  Grow round {rnd}: {n_added} of {n_tests} tested edges added")
            elif verbose:
                print(
                    f"  Grow round {rnd}: {n_added - n_added_var} of {n_tests} mean "
                    f"tests and {n_added_var} of {n_tests_var} variance tests added"
                )
            if n_added == 0:
                break
            skeleton = skeleton.copy()
            block = skeleton[:num_vars, :num_vars, :]
            skeleton[:num_vars, :num_vars, :] = ((block != 0) | add).astype(
                skeleton.dtype
            )
            gate_values, lambda_l0, G_hat, cut, threshold_rule = _refine(skeleton)
            grow_history[-1]["n_kept"] = int((G_hat.astype(bool) & add).sum())
            if verbose and refine == "gates":
                print(
                    f"    retrained: {int(G_hat.sum())} edges at cutoff {cut:.3f} "
                    f"[{threshold_rule}], {grow_history[-1]['n_kept']} grown kept"
                )
            elif verbose:
                print(
                    f"    shrunk: {int(G_hat.sum())} edges, "
                    f"{grow_history[-1]['n_kept']} grown kept"
                )
        t_training = _time.time() - t0 - t_skeleton

    n_effect_pruned = 0
    effect_pruned = None
    if shrink_effect_floor is not None:
        from .grow import prune_effect_floor

        if shrink_effect_floor == "adaptive":
            floor = SHRINK_EFFECT_FLOOR_ADAPTIVE["floor"]
            relative = SHRINK_EFFECT_FLOOR_ADAPTIVE["relative"]
        else:
            floor, relative = float(shrink_effect_floor), 0.0
        # Before the lag-0 step, so CDNOTS+ pins the pruned lagged graph. Same blocks
        # and C conditioning as the shrink (which already rejected missing values).
        X_prune = X_refine if X_refine is not None else df.to_numpy(dtype=float)
        G_pruned = prune_effect_floor(
            X_prune,
            G_hat[:num_vars, :num_vars],
            max_lag,
            floor,
            exog=c_exog,
            basis=shrink_basis,
            nuisance_basis=grow_nuisance_basis,
            relative=relative,
            protect=kn_require,
        )
        effect_pruned = (np.asarray(G_hat[:num_vars, :num_vars]) != 0) & (G_pruned == 0)
        n_effect_pruned = int(effect_pruned.sum())
        G_hat = np.array(G_hat, copy=True)
        G_hat[:num_vars, :num_vars] = G_pruned
        if verbose:
            print(
                f"  Effect floor ({shrink_effect_floor}): {n_effect_pruned} edges pruned"
            )

    contemporaneous_result = None
    if contemporaneous:
        from .contemporaneous import contemporaneous_edges

        if verbose:
            print("Step 3: CDNOTS+ contemporaneous edges (lagged edges pinned)...")
        t_lag0 = _time.time()
        # The shrink's data and C conditioning: every column rank-transformed
        # under the spline basis (see X_refine; X_lag0 for the spline test under
        # shrink_basis="rff"), C exactly when the shrink used it.
        X0 = X_refine if X_refine is not None else X_lag0
        lag0_df = (
            df if X0 is None else pd.DataFrame(X0, index=df.index, columns=df.columns)
        )
        contemporaneous_result = contemporaneous_edges(
            lag0_df,
            G_hat,
            max_lag,
            ci_test=contemporaneous_test,
            alpha=contemporaneous_alpha,
            include_C=use_c,
            c_preset=c_preset,
            discrete_cols=discrete_cols,
            show_progress=verbose,
            lag0_forbidden=(() if kn_forbid is None else _pairs(kn_forbid[:, :, 0])),
            lag0_required=(() if kn_require is None else _pairs(kn_require[:, :, 0])),
        )
        G_hat = np.array(G_hat, copy=True)
        G_hat[:, :, 0] = np.asarray(contemporaneous_result.cg_tig)[
            :num_vars, :num_vars, 0
        ]
        if verbose:
            print(
                f"  Lag-0: {int(G_hat[:, :, 0].sum())} oriented edges "
                f"({_time.time() - t_lag0:.1f}s)"
            )

    if refine == "gates" and effect_floor > 0:
        from .grow import prune_effect_floor

        X_prune = df.to_numpy(dtype=float)
        if np.isnan(X_prune).any():
            warnings.warn(
                "effect_floor: the data have missing values, so the final edges are "
                "not pruned (impute first, e.g. impute='var_em').",
                UserWarning,
                stacklevel=2,
            )
        else:
            G_pruned = prune_effect_floor(
                X_prune,
                G_hat[:num_vars, :num_vars],
                max_lag,
                effect_floor,
                exog=c_tests,
                nuisance_basis=grow_nuisance_basis,
                protect=kn_require,
            )
            effect_pruned = (np.asarray(G_hat[:num_vars, :num_vars]) != 0) & (
                G_pruned == 0
            )
            n_effect_pruned = int(effect_pruned.sum())
            G_hat = np.array(G_hat, copy=True)
            G_hat[:num_vars, :num_vars] = G_pruned
            if verbose:
                print(
                    f"  Effect floor {effect_floor:.4f}: {n_effect_pruned} edges pruned"
                )

    _check_knowledge_held(G_hat, kn_forbid, kn_require, df.columns)
    if knowledge_plan is not None:  # the invariant every algorithm checks
        from ..cdnots.ancestral import check_plan_output

        check_plan_output(
            np.asarray(G_hat)[:num_vars, :num_vars] != 0,
            knowledge_plan.forbidden,
            knowledge_plan.required,
            knowledge_plan.any_groups,
            list(df.columns),
            "GRACE" if gates else "REAP",
        )

    def _knowledge_probe(cells):
        """Which forbidden ``cells`` would have a defined test: the grow test of
        adding the cell's cause block to its effect's regression on the final
        graph (empty block, no new direction, no residual df or an exact fit:
        undefined). Nothing is tested; the graph is unchanged."""
        from .grow import grow_candidates

        X_p = X_refine if X_refine is not None else df.to_numpy(dtype=float)
        if np.isnan(X_p).any():  # no test runs on missing values
            return np.zeros_like(cells)
        G_p = np.asarray(G_hat)[:num_vars, :num_vars] != 0
        *_, defined = grow_candidates(
            X_p,
            G_p,
            np.ones_like(cells),  # every cell a candidate: nothing is tested
            max_lag,
            grow_q,
            grow_transform,
            exog=c_tests,
            basis=shrink_basis if refine == "shrink" else "rff",
            interactions=refine == "shrink" and shrink_interactions,
            nuisance_basis=grow_nuisance_basis,
            probe=cells,
        )
        return defined

    # The cells the refinement considered, for audits (conservative): the final
    # candidates the gates / shrink saw, the defined grow tests, the defined
    # self-loop tests under ar_path, and lag 0 only when it is modelled. It is
    # the domain before knowledge: a forbidden cell that a stage would have
    # considered but for the knowledge counts as searched where its test would
    # have been defined, so an audit finds the forbid satisfied rather than not
    # evaluated; where it would not, the cell is untestable (never definitive).
    searches_lag0 = bool(
        model_kwargs.get("include_instantaneous") if gates else contemporaneous
    )
    off_diag = ~np.eye(num_vars, dtype=bool)[:, :, None]
    searched_mask = np.asarray(skeleton)[:num_vars, :num_vars] != 0
    if ar_path:  # self-lags are not gated; the self-loop test decides them
        searched_mask &= off_diag
        if self_loop_pv is not None:
            searched_mask |= ~np.isnan(self_loop_pv) & ~off_diag
    searched_mask |= grow_tested
    # CDNOTS+ searched every lag-0 pair, except where its query could not run
    lag0_untestable = None
    if contemporaneous_result is not None:
        um = contemporaneous_result.untestable_mask
        if um is not None:
            lag0_untestable = np.asarray(um, dtype=bool)[:num_vars, :num_vars, 0]
    if searches_lag0 and contemporaneous:
        lag0 = ~np.eye(num_vars, dtype=bool)
        if lag0_untestable is not None:
            lag0 &= ~lag0_untestable
        searched_mask[:, :, 0] |= lag0
    kn_untestable = None
    if kn_forbid is not None:
        kn_restore = kn_domain.copy()  # candidates but for the knowledge
        if grow_rounds > 0:
            # The grow rounds test every lagged non-candidate (cross pairs only
            # under ar_path); forbidden cells were left out for the knowledge.
            grow_kn = kn_forbid.copy()
            grow_kn[:, :, 0] = False
            kn_restore |= grow_kn
        if searches_lag0 and contemporaneous:  # left out of CDNOTS+'s search
            kn_restore[:, :, 0] |= kn_forbid[:, :, 0]
        if ar_path:
            kn_restore &= off_diag
            if self_loop_pv is not None:  # left out of the self-loop test
                kn_restore |= kn_forbid & ~off_diag
        if not searches_lag0:
            kn_restore[:, :, 0] = False
        kn_restore[:, :, 0] &= off_diag[:, :, 0]
        testable = np.zeros_like(kn_restore)
        if ar_path and self_loop_defined is not None:
            testable |= self_loop_defined & ~off_diag
        probe = kn_restore & (off_diag if ar_path else True)
        if probe.any():
            testable |= _knowledge_probe(probe)
        searched_mask |= kn_restore & testable
        kn_untestable = kn_restore & ~testable
    if not searches_lag0:
        searched_mask[:, :, 0] = False
    searched_mask[:, :, 0] &= off_diag[:, :, 0]
    # Cells whose test could not run: knowledge-forbidden cells whose test would
    # have been undefined, and CDNOTS+'s untestable lag-0 pairs.
    untestable_mask = np.zeros_like(searched_mask)
    if kn_untestable is not None:
        untestable_mask |= kn_untestable
    if lag0_untestable is not None and searches_lag0:
        untestable_mask[:, :, 0] |= lag0_untestable & off_diag[:, :, 0]
    searched_mask &= ~untestable_mask
    if not untestable_mask.any():
        untestable_mask = None

    n_skeleton_edges = int(skeleton.sum())
    skeleton_density = n_skeleton_edges / n_possible if n_possible > 0 else 0.0

    total_runtime = _time.time() - t0
    n_edges = int(G_hat.sum())

    if verbose:
        if refine == "gates":
            print(
                f"\nResult: {n_edges} edges at threshold={cut:.3f} "
                f"({total_runtime:.1f}s total)"
            )
            print(f"  Skeleton: {t_skeleton:.1f}s, Training: {t_training:.1f}s")
        else:
            print(
                f"\nResult: {n_edges} edges after shrink"
                + (" and the lag-0 step" if contemporaneous else "")
                + f" ({total_runtime:.1f}s total)"
            )
            print(f"  Skeleton: {t_skeleton:.1f}s, Shrink: {t_training:.1f}s")

    if ground_truth is not None:
        metrics = evaluate_graph(G_hat, ground_truth)
        if verbose:
            print("\n--- Evaluation vs Ground Truth ---")
            print(
                f"  TP={metrics['TP']}  FP={metrics['FP']}  "
                f"FN={metrics['FN']}  TN={metrics['TN']}"
            )
            print(
                f"  TPR={metrics['TPR']:.3f}  FPR={metrics['FPR']:.3f}  "
                f"Precision={metrics['Precision']:.3f}  F1={metrics['F1']:.3f}"
            )
            print(f"  SHD={metrics['SHD']}  SHD_pair={metrics['SHD_pair']}")

    gated_or_floored = refine == "gates" or shrink_effect_floor is not None
    info = {
        # Under shrink the C rows/columns (include_C_in_model) were only
        # conditioning; report the skeleton over the d variables, like cg_tig.
        "skeleton": (
            skeleton[:num_vars, :num_vars, :] if refine == "shrink" else skeleton
        ),
        "grow_history": grow_history,
        # gates: the floor applied (0 = off); shrink: shrink_effect_floor (None = off)
        "effect_floor": effect_floor if refine == "gates" else shrink_effect_floor,
        "n_effect_pruned": n_effect_pruned,
        "skeleton_density": skeleton_density,
        "n_skeleton_edges": n_skeleton_edges,
        "lambda_l0": lambda_l0,
        "gate_threshold": cut,
        "gate_threshold_rule": threshold_rule,
        "runtime": total_runtime,
        "runtime_skeleton": t_skeleton,
        "runtime_training": t_training,
    }

    from .result import GraceResult

    result = GraceResult(
        graph=G_hat,
        df=df_input,
        var_names=list(df.columns),
        gate_values=gate_values,
        skeleton=info["skeleton"],
        lambda_l0=info.get("lambda_l0"),
        gate_threshold=cut,
        gate_threshold_rule=threshold_rule,
        grow_history=grow_history if grow_rounds > 0 else None,
        effect_floor=info["effect_floor"],
        n_effect_pruned=info["n_effect_pruned"] if gated_or_floored else None,
        effect_pruned=effect_pruned,
        ar_path=bool(ar_path),
        lambda_rule=lambda_rule if refine == "gates" else None,
        runtime=info.get("runtime"),
        refine=refine,
        edge_pvalue=edge_pvalue,
        edge_strength=edge_strength,
        contemporaneous_result=contemporaneous_result,
        knowledge_plan=knowledge_plan,
        searched_mask=searched_mask,
        untestable_mask=untestable_mask,
        searches_lag0=searches_lag0,
    )
    # The producer, which GraceResult alone does not tell apart, and the level
    # REAP's edge_pvalue was cut at.
    result.algorithm = "reap" if refine == "shrink" else "grace"
    result.shrink_alpha = shrink_alpha if refine == "shrink" else None
    return result


try:  # bind the neural names when torch imports (see _NEURAL_NAMES)
    _require_neural()
except ImportError:
    pass  # REAP still runs; the gated paths call _require_neural() and raise
