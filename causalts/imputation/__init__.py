# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Missing-value imputation: single fills and multiple imputation.

Submodules: ``_single`` (VAR-EM and causal-iterative fills), ``_bvar`` (the
Bayesian VAR imputer, ``mi_impute(model="var")``), ``_spline`` (the
experimental natural-spline imputer, ``model="spline"``). Import from
``causalts.imputation``; the submodules are private. ``_summary`` holds
:func:`mi_bands`.
"""

import warnings

from ._bvar import (  # noqa: F401
    _INTERCEPT_PRIOR_VAR,
    _IW_EXTRA_DF,
    _MAX_STATIONARY_TRIES,
    _PRESAMPLE_VAR,
    _band_matvec,
    _bvar_impute,
    _check_and_standardise,
    _coef_precision,
    _draw_unknowns,
    _draw_var,
    _initial_state,
    _interpolate_fill,
    _precision_bands,
    _prior_covariance,
    _simulate_forward,
    _spectral_radius,
    _var_design,
    _var_gibbs_chain,
)
from ._single import (  # noqa: F401
    _initial_fill,
    _markov_blanket_from_tigramite,
    iterative_causal_impute,
    var_em_impute,
)
from ._spline import SPLINE_ORDERS, _spline_impute  # noqa: F401
from ._summary import MIBands, mi_bands  # noqa: F401
from ._validate import check_unique_columns

__all__ = [
    "ExperimentalImputationWarning",
    "MI_MODELS",
    "MIBands",
    "iterative_causal_impute",
    "mi_bands",
    "mi_impute",
    "var_em_impute",
]

#: Imputation models of :func:`mi_impute`.
MI_MODELS = ("var", "spline")

#: Default sweeps per chain, per model.
_DEFAULT_SWEEPS = {"var": 50, "spline": 100}


class ExperimentalImputationWarning(UserWarning):
    """An experimental imputation model is in use (``mi_impute(model="spline")``).
    Shown every time by default (an ``"always"`` filter is appended for this
    class); a user's own warning filters still take precedence."""


def _always_show(cls):
    """Append an ``"always"`` filter for ``cls`` unless one is present.

    Appended, so any filter a user installs takes precedence; re-added before
    each warning because ``warnings.catch_warnings`` blocks (pytest wraps
    every test in one) drop filters added inside them.
    """
    if not any(f[2] is cls for f in warnings.filters):
        warnings.filterwarnings("always", category=cls, append=True)


_always_show(ExperimentalImputationWarning)


def mi_impute(
    df,
    m: int = 10,
    seed: int = 0,
    n_lags: int = 2,
    n_sweeps=None,
    exog=None,
    ridge: float = 1.0,
    model: str = "var",
    order="most_missing",
) -> list:
    """``m`` stochastic completions of ``df`` for multiple imputation.

    ``model="var"`` (default) is the linear-Gaussian VAR described below, and
    the only model discovery (``impute="mi"``) uses. ``model="spline"`` is an
    experimental nonlinear model available only from this standalone function
    (it warns with :class:`ExperimentalImputationWarning`; see "The spline
    model" at the end).

    Block-Gibbs data augmentation (Tanner & Wong 1987) for a Bayesian
    VAR(``n_lags``) with ``exog``, on the original ``(T, d)`` grid, so every
    missing cell holds one value per copy. Each sweep of a chain (1) draws the
    intercept, ``exog`` coefficients, lag matrices and innovation covariance
    from their posterior given the completed series, and (2) draws all
    missing cells jointly from their Gaussian conditional given the observed
    cells and those parameters, with a banded-Cholesky simulation smoother
    (equivalent to forward filtering, backward sampling on the VAR's
    state-space form). Rows after the last row with any observed value carry
    no information about the rest, so they are left out of both steps and
    simulated forward from the VAR at the end of each sweep. Each copy is an
    independent chain started from a dispersed fill (linear interpolation,
    one regression pass on the other variables and ``exog`` at the same time
    step, plus standard-normal noise in standardised units); the state after
    ``n_sweeps`` sweeps is returned.

    Priors, in standardised units (each column scaled by its observed mean
    and standard deviation): given the innovation covariance ``Sigma``, a
    weak normal intercept ``N(0, 100 Sigma_jj)`` (SD 10 innovation SDs) and
    normal ``exog`` and lag coefficients with precision ``ridge``; and
    ``Sigma`` inverse-Wishart with ``d + 2`` degrees of freedom and prior
    mean ``Sigma0``, so it weighs about as much as one observed equation.
    ``Sigma0`` is a fixed empirical-Bayes choice: a regularized pairwise
    residual covariance, estimated once from observed cells only, with 0 for
    pairs never observed together before its eigenvalues are floored (so a
    final zero there is not guaranteed; see :func:`_prior_covariance`). That
    covariance prior
    is proper, so a correlation the gap pattern says nothing about (say, two
    series never observed at the same time) stays near its prior instead of
    drifting to +-1, as it did under the improper ``|Sigma|^{-(d+1)/2}``.
    A centre of ``I`` was tried and rejected: it shrank contemporaneous
    correlations, so a null with 60% of the conditioning variable missing
    rejected 6-8% at 5%. The intercept prior is proper too: under a flat
    one, some gap patterns (an AR(1) observed only on every other row) give
    an improper posterior. The whole prior is truncated to stationary VARs
    (companion spectral radius below 1); the parameter step samples it by
    rejection, up to 50 draws, and keeps the previous parameters if none is
    stationary. The counts are in each frame's
    ``attrs["mi_stationarity"]``; a ``UserWarning`` is raised if more than
    10% of the sweeps kept the previous draw. Unit-root and explosive series
    are outside the model: difference them, or pass a trend basis as
    ``exog``.

    So that the first ``n_lags`` rows also have a VAR equation (with their
    ``exog`` term), the model includes ``n_lags`` latent pre-sample rows,
    drawn with the missing cells. Their prior is a fixed empirical-Bayes
    choice made once from the observed data before sampling: independent
    normal, centred on the regression fill of the first row, with variance 1
    in standardised units (the series' marginal variance). The uncertainty
    of that centre is not sampled, and the variance is not vague: it is the
    scale of the series itself.

    Both steps are full conditionals of one joint model, so the chain's
    stationary distribution is the posterior predictive of the missing cells
    under that model, and the copies carry parameter uncertainty as well as
    noise, as Rubin's rules need. The copies are approximate draws from it:
    ``n_sweeps=50`` is a fixed burn-in, not checked at run time. In several
    selected AR and long-gap checks, summary distributions stabilized
    quickly. Convergence is not diagnosed at runtime; disconnected or weakly
    identified gap patterns (say, two series never observed at the same
    time) can mix much more slowly.

    The model is linear-Gaussian with *direct* lag terms up to ``n_lags``, so
    a downstream CI test should condition on lags no deeper than ``n_lags``:
    a direct effect at a deeper lag is imputed as absent, which biases a test
    of it towards the null. (The VAR still carries indirect dependence at
    every lag.) Observed cells are never changed.

    Assumes the gaps are missing at random (MAR): whether a value is missing
    may depend on observed values but not on the missing value itself. Under
    MNAR the draws are biased and the pooled tests lose their calibration.

    The spline model (``model="spline"``, experimental). Each variable has
    its own equation, a Bayesian additive regression on an intercept, ``exog``
    (linear), the variables before it in a fixed order at lag 0 (``order``;
    the equations form one joint model, a DAG), and every variable at
    lags ``1..n_lags``. Inputs at lags 0 and 1 enter through natural cubic
    splines (linear term plus 3 nonlinear columns, knots at the 5/27.5/50/
    72.5/95% quantiles of a VAR-EM fill), deeper lags linearly; natural
    splines are linear beyond the boundary knots, so the model extrapolates
    linearly into the tails where value-dependent gaps put the missing cells.
    Priors, given the equation's variance ``sigma^2``: intercept ``N(0, 100
    sigma^2)``, linear and ``exog`` coefficients precision ``ridge``, spline
    coefficients precision ``lam`` with ``lam ~ Gamma(1, 1)`` drawn per
    equation, ``sigma^2 ~ IG(1, .5)``. A sweep draws every equation's
    coefficients, variance and ``lam`` from their conditionals, then updates
    the missing cells by a joint-model full-conditional update
    (Metropolis-within-Gibbs), variable by variable in the same order: a
    cell's target is the product of every equation that
    contains it (its own, the lag-0 equations it enters, and all equations at
    the next ``n_lags`` rows), with an independence proposal from its own
    equation and two adaptive random-walk steps (adapted during the first half
    of the sweeps only). Cells in the first ``n_lags`` rows have no equation of
    their own; they get a pre-sample prior ``N(c, 1)`` in standardised units,
    ``c`` their VAR-EM fill (a fixed empirical-Bayes centre, as in ``"var"``).
    Chains start from the VAR-EM fill plus
    ``N(0, .5^2)`` jitter on the gaps (linear interpolation if VAR-EM fails;
    warned, and recorded as ``attrs["mi_spline"]["init"]``) and run
    ``n_sweeps`` (default 100) sweeps.
    With every input linear it reduces to a Gaussian VAR with full innovation
    covariance, the ``"var"`` model without its stationarity restriction.

    The lag-0 order is a modelling choice with no general justification:
    ``"most_missing"`` (default) puts the most-missing variable first (no
    lag-0 parents), ``"least_missing"`` the reverse, ``"given"`` the column
    order, or pass a list of columns. To check sensitivity, impute with two
    orders and compare the bands (:func:`mi_bands`) or the pooled p-values.
    Each copy's ``attrs["mi_spline"]`` records ``order``, the acceptance rates
    per variable, the share of imputed values outside the boundary knots
    (where the model extrapolates linearly), ``head_missing`` (missing cells
    in the first ``n_lags`` rows) and ``max_gap`` per column.

    Supported regime: continuous, roughly stationary series, gaps MCAR or
    MAR, smooth additive relations, modest ``d`` (under about 20). Nothing is
    guaranteed for long gaps, interactions, heteroscedasticity,
    near-deterministic links, MNAR or discrete data; the copies need not be
    proper or calibrated outside the simulations below.

    Evidence (simulation). Single CI tests (X _||_ Y | Z with gaps in Z,
    T=500, ``m=10``): under nonlinear dependence with gaps driven by an
    observed variable at 40% missing and moderate overlap, the pooled
    nonlinear tests rejected .05-.10 at the 5% level against .25-.67 with
    ``"var"``; with weak overlap and a saturating or expanding tail it failed
    as well, like every other imputer tried (the result then rests on an
    untestable tail assumption). In discovery it was *worse* than ``"var"``:
    its lag-0 spline terms inject spurious contemporaneous dependence (.3-.6
    more false lag-0 edges per graph with PCMCI+), so it is not a discovery
    option. Complete case (``impute=None``) remains the default for nonlinear
    CI tests; it is calibrated where deletion is structurally valid. It is about 10x slower than ``"var"`` and
    a sweep costs about ``d^3 p^2 T`` (``p = n_lags``), so it gets slow well
    before ``d = 20``; the burn-in is fixed and not checked; there is no
    stationarity restriction.

    Parameters
    ----------
    df : pandas.DataFrame
        ``(T, d)`` numeric frame, NaN marking a missing value.
    m : int, default 10
        Number of completed copies.
    seed : int, default 0
        Base seed. Copy ``k`` is drawn with ``stable_seed(seed, "mi", k)``, so
        it does not depend on ``m`` or on the other copies, and no global
        random state is touched.
    n_lags : int, default 2
        VAR order of the imputation model. Use at least the largest lag the
        downstream CI tests condition on.
    n_sweeps : int, optional
        Gibbs sweeps per chain (a fixed burn-in, not a convergence check; see
        above). Default 50 for ``"var"``, 100 for ``"spline"``.
    exog : array-like, shape (T,) or (T, q), optional
        Fully observed covariates entering every VAR equation at time ``t``,
        never imputed: for example the C-node basis of a nonstationary
        model. A CI test that conditions on such a covariate needs it here,
        or the draws ignore its association with the imputed variable.
    ridge : float, default 1.0
        Prior precision on the standardised ``exog`` and lag coefficients
        (the intercept has a fixed weak prior), which keeps the coefficient posterior well defined when
        ``d * n_lags`` is large relative to ``T``. ``1.0`` is small next to
        ``T``. The spline model uses it for its linear and ``exog`` terms.
    model : {"var", "spline"}, default "var"
        Imputation model. ``"spline"`` is experimental, standalone only (not
        accepted by ``impute="mi"``), and warns (see above).
    order : str or list, default "most_missing"
        Lag-0 order of the spline model's equations: ``"most_missing"``,
        ``"least_missing"``, ``"given"`` or a list of columns. Only with
        ``model="spline"``.

    Returns
    -------
    list of pandas.DataFrame
        ``m`` frames with ``df``'s index and columns and no NaN. A frame
        without NaN is returned as ``m`` copies. Each imputed frame's
        ``attrs["mi_stationarity"]`` holds its chain's ``rejected_draws``
        (nonstationary parameter draws discarded), ``kept_previous`` (sweeps
        that kept the previous parameters) and ``sweeps``; with
        ``model="spline"``, ``attrs["mi_spline"]`` holds the chain's
        acceptance rates and ``sweeps`` instead.

    Raises
    ------
    TypeError
        If ``df`` is not a DataFrame.
    ValueError
        For non-numeric, boolean, complex or categorical columns (the
        linear-Gaussian model would treat category codes as quantities), an
        infinite observed value, a column with no observed value or constant
        observed values (equal up to rounding), an ``exog`` of the wrong
        length or with non-finite values, too few rows to fit the VAR, ``m``,
        ``seed``, ``n_lags`` or ``n_sweeps`` not an integer (booleans and
        floats are rejected) or out of range, ``ridge`` not a finite number
        ``> 0``, or duplicate column names.
    """
    import pandas as pd

    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"mi_impute: df must be a pandas DataFrame, got {type(df)}")
    check_unique_columns(df, "mi_impute")
    if model not in MI_MODELS:
        raise ValueError(f"mi_impute: model must be one of {MI_MODELS}, got {model!r}")
    if n_sweeps is None:
        n_sweeps = _DEFAULT_SWEEPS[model]
    if model == "var":
        if not (isinstance(order, str) and order == "most_missing"):
            raise ValueError("mi_impute: order applies to model='spline' only")
        return _bvar_impute(df, m, seed, n_lags, n_sweeps, exog, ridge)
    _always_show(ExperimentalImputationWarning)
    warnings.warn(
        "mi_impute(model='spline') is experimental: no stationarity restriction, "
        "a fixed burn-in, about 10x slower than 'var', and in discovery "
        "simulations it added spurious lag-0 dependence. It is not a discovery "
        "option (impute='mi' uses the BVAR model).",
        ExperimentalImputationWarning,
        stacklevel=2,
    )
    return _spline_impute(df, m, seed, n_lags, n_sweeps, exog, ridge, order)
