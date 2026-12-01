# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Per-edge lag profile for a discovered graph (descriptive, experimental)."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

from .core import (
    _POLY_KINDS,
    _ar_filter,
    _default_window,
    _features,
    _int_arg,
    _min_window,
    _prepare,
    _warmup,
    best_lag,
    blocked_lag_selection,
    fit_ar,
    huber_weights,
    lag_evidence,
    lag_instability,
    step_emissions,
    viterbi_path,
)

__all__ = ["LagProfile", "lead_lag_profile"]


@dataclass
class LagProfile:
    """Per-edge lag summary.

    Attributes
    ----------
    table : DataFrame
        One row per lagged edge of the discovered graph. Columns: ``cause``,
        ``effect`` (a name repeated in ``var_names`` gets its column position,
        ``"a[1]"``, here and in the dictionary keys below), ``evidence``, ``graph_lags`` (lags marked in the graph),
        ``best_predictive_lag`` (the lag with the highest summed evidence) and
        ``lag_score`` (that summed evidence divided by samples times window, after the
        BIC penalty ``0.5 q log n`` per window, ``q`` the number of identifiable cause terms: about
        ``R^2 / 2`` minus a small penalty; values at or below 0 mean the penalized
        model did not beat its reference. It is a pseudo-score: comparable between
        edges of one profile, not between evidence kinds, ``robust`` settings or
        kernels). ``lag_alias``
        is the smallest shift at which the scored cause resembles itself (first clear
        peak of ``|acf|`` within ``max_lag``; NaN if none) and ``lag_alias_acf`` the
        signed autocorrelation there. It is computed on the columns the evidence uses
        (after prewhitening, and including the squared and cubed terms for the
        polynomial kinds), the strongest one reported. The evidence is sign-blind, so lag ``k`` and lag
        ``k + lag_alias`` fit almost equally well when ``|lag_alias_acf|`` is large
        (for a single stationary linear edge the shifted lag keeps about
        ``lag_alias_acf**2`` of the true lag's ``R^2``, with the opposite sign when
        negative); a warning is raised from 0.5. For a
        sinusoid of period ``P``, ``lag_alias`` is ``P / 2``.
        ``identified_share`` is the share of time steps where the committed path
        names a lag.
        Optional columns: ``predictive_asymmetry`` (``predictive_asymmetry=True``),
        ``dist`` and ``speed`` (``positions`` given; ``speed`` is NaN when
        ``lag_score <= 0``, where the lag is not meaningful), ``tail_probability`` and
        ``instability_per_n`` (``instability=True``).
    lag_paths : dict
        ``{(cause, effect): committed lag path}``. A switching path over the lags and
        a no-dependence state at the resolution of single time steps: each step gets a
        local score per lag (a first-order local-centre contribution of the penalized
        window score at that step, from the residuals of the local fits with and without the lagged
        cause in the window centred on it), and a Viterbi pass with a switch penalty of
        ``0.5 log T`` picks the state at every step, so a lag that changes faster than
        the window is still followed. Steps where the chosen lag's window evidence does
        not beat no dependence by 2 abstain and split the segment; a remaining run of
        one lag is committed only if its summed scores beat every other state, no
        dependence included, by 3. Elsewhere the path is NaN (abstains). These are
        heuristic margins, not calibrated likelihood ratios. ``identified_share`` is the share of committed time steps. ``raw_lag_paths`` (``instability=True``) keeps
        the forced lag path of the instability test (no abstention, no null state).
    segment_gap : dict
        ``{(cause, effect): gap}``: the summed per-step scores of the committed lag
        minus the best other state over its run (a heuristic margin, not a probability;
        NaN where the path abstains).
    plausible_lags : dict
        ``{(cause, effect): (low, high)}``: the smallest and largest lag whose summed
        per-step scores are within 3 of the committed lag over its run (NaN where the
        path abstains).
        Plot it as a ribbon around the committed path.
    lag_surfaces : dict
        ``{(cause, effect): (lags, evidence)}``: the windowed (penalized)
        lag-score surface (time x lag) the path was fitted on, after the same
        conditioning and prewhitening. Plot it with :meth:`plot_surface`.
    params : dict
        The settings used (window, evidence, conditioning, seed, ...).

    Notes
    -----
    The numbers describe the supplied graph; they are not tests of it. The same data
    chose the edges and the lag, so any p-value ignores that selection.
    ``best_predictive_lag`` is the best *predictive* lag, not necessarily a structural transmission delay: changing
    target dynamics, distributed lags or confounding move it too.
    ``predictive_asymmetry`` compares forward and reverse predictability; it is not a
    causal-direction test (common drivers and feedback are not excluded).
    """

    table: pd.DataFrame
    max_lag: int
    evidence: str
    lag_paths: dict = field(default_factory=dict)
    params: dict = field(default_factory=dict)
    lag_surfaces: dict = field(default_factory=dict)
    raw_lag_paths: dict = field(default_factory=dict)
    segment_gap: dict = field(default_factory=dict)
    plausible_lags: dict = field(default_factory=dict)

    def to_frame(self) -> pd.DataFrame:
        return self.table.copy()

    def plot_surface(
        self,
        cause,
        effect,
        true=None,
        ax=None,
        figsize=(8.0, 2.4),
        shading="weight",
    ):
        """Lag-score surface of one edge over time, with its committed lag path.

        ``shading='weight'`` (default) colors each lag by its weight
        ``exp(S_k) / (1 + sum_j exp(S_j))`` among the lags and a no-dependence state
        (``S`` is the penalized window score against no dependence). A lag that
        clearly wins is dark, tied lags are mid-tone, and where nothing beats no
        dependence the color fades. It saturates once a lag wins clearly, so it shows
        *which* lag, not how strong. It is an uncalibrated softmax weight, not a
        probability (windows overlap, rows are dependent and the lag range was chosen
        from the data).
        ``shading='evidence'`` colors the penalized evidence above 0 directly, on one
        scale shared by every edge of the profile, so strength over time and between
        edges is visible.

        The committed path is orange, with the plausible lags shaded around it;
        ``true`` overlays a known lag (synthetic data): a number for a constant lag or
        one value per time step. Returns ``(fig, ax)``.
        """
        from ...plotting import plot_lag_probability

        key = (cause, effect)
        if key not in self.lag_surfaces:
            raise KeyError(f"no surface for {key}: not a profiled edge")
        lags, ev = self.lag_surfaces[key]
        if shading == "weight":
            full = np.column_stack([np.zeros(len(ev)), ev])  # column 0: no dependence
            full = np.exp(full - full.max(axis=1, keepdims=True))
            img = (full / full.sum(axis=1, keepdims=True))[:, 1:]
            vmax, label = 1.0, "relative weight"
        elif shading == "evidence":
            img = np.maximum(ev, 0.0)
            top = max(float(np.max(s)) for _, s in self.lag_surfaces.values())
            vmax, label = max(top, 1e-9), "penalized score per window"
        else:
            raise ValueError(f"shading must be 'weight' or 'evidence', got {shading!r}")
        return plot_lag_probability(
            img,
            lags,
            path=self.lag_paths.get(key),
            true=true,
            band=self.plausible_lags.get(key),
            title=f"{cause} -> {effect}",
            ax=ax,
            figsize=figsize,
            label=label,
            vmax=vmax,
        )

    def __repr__(self) -> str:
        return f"LagProfile({len(self.table)} edges, evidence={self.evidence!r})"


_ALIAS_WARN = 0.5  # |acf| at the alias: the shifted lag keeps acf^2 >= 25% of the R^2


def _lag_alias(cause: np.ndarray, max_lag: int) -> tuple[float, float]:
    """Smallest shift ``A`` in ``[2, max_lag]`` at which the cause resembles itself.

    The lag evidence is sign-blind (it uses ``R^2``), so lag ``k`` and lag ``k + A``
    fit almost equally well when ``|acf(A)|`` is large: for a linear edge the shifted
    lag keeps ``acf(A)^2`` of the true lag's ``R^2`` (with the opposite sign when
    ``acf(A) < 0``). Returns ``(A, acf(A))`` for the first local peak of ``|acf|``
    above ``max(0.2, 3 / sqrt(n))``, or ``(nan, nan)``. For a sinusoid of period
    ``P`` this is ``P / 2`` (where ``acf`` is about -1).
    """
    c = np.asarray(cause, float) - np.mean(cause)
    n, var = len(c), float(c @ c)
    max_lag = min(max_lag, n - 2)  # the peak test reads acf at max_lag + 1
    if var <= 0 or max_lag < 3:
        return float("nan"), float("nan")
    acf = np.array([c[: n - k] @ c[k:] / var for k in range(max_lag + 2)])
    mag = np.abs(acf)
    floor = max(0.2, 3 / np.sqrt(n))
    for k in range(2, max_lag + 1):
        if mag[k] > floor and mag[k] >= mag[k - 1] and mag[k] >= mag[k + 1]:
            return float(k), float(acf[k])
    return float("nan"), float("nan")


# evidence kinds -> whether prewhiten='auto' prewhitens; the polynomial kinds use
# basis-first prewhitening (see lag_evidence), which keeps a nonlinear mechanism intact
_LINEAR_PW = {
    "pearson": True,
    # own lags of a prewhitened effect carry moving-average noise, which pulls
    # 'partial' to lag k + 1 (validation: false lag-change rate 0.13 vs 0.03 off)
    "partial": False,
    "poly": True,
    "partial_poly": True,
    "auto": True,
}


def _normal_scores(v: np.ndarray) -> np.ndarray:
    """Normal scores of the finite values; NaN stays NaN."""
    out = np.full(len(v), np.nan)
    ok = np.isfinite(v)
    out[ok] = norm.ppf((rankdata(v[ok]) - 0.5) / ok.sum())
    return out


_STEP_PENALTY_C = 0.5  # path switch penalty, c * log T on per-step terms (dev-chosen)
_WINDOW_CHECK = (
    2.0  # a committed lag must also beat no dependence by this in its window
)
_MARGIN = 3.0  # committed-path margin in penalized score units (heuristic)


def _committed_segments(
    em: np.ndarray,
    lags: np.ndarray,
    penalty: float,
    margin: float,
    window_ok: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Step-resolution path: Viterbi over per-step emissions of the lags plus a
    no-dependence state (emission 0), ``penalty`` per switch. Each segment of one lag
    is split wherever ``window_ok`` (time x lag, optional) is False for that lag;
    those steps abstain. A remaining run is committed when its summed emission beats
    every other state, no dependence included, over the same run by ``margin``.
    Returns ``(committed, gap, low, high)``: the committed lag, the run's margin and
    the lags within ``margin`` of the committed one over its run, all NaN where the
    path abstains."""
    n = em.shape[0]
    full = np.column_stack([np.zeros(n), em])
    state = viterbi_path(full, penalty)
    committed = np.full(n, np.nan)
    gap = np.full(n, np.nan)
    low, high = np.full(n, np.nan), np.full(n, np.nan)
    ok = np.ones(n, bool)
    if window_ok is not None:
        lag_ok = np.column_stack([np.zeros(n, bool), window_ok])
        ok = lag_ok[np.arange(n), state]
    run = np.where(ok, state, -1)  # -1: a lag step that fails the window check
    cuts = np.flatnonzero(np.diff(run)) + 1
    for a, b in zip(np.r_[0, cuts], np.r_[cuts, n]):
        st = int(run[a])
        if st <= 0:
            continue
        seg = full[a:b].sum(axis=0)
        g = seg[st] - np.delete(seg, st).max()
        if g >= margin:
            committed[a:b] = lags[st - 1]
            gap[a:b] = g
            close = np.flatnonzero(seg[1:] >= seg[st] - margin)
            low[a:b], high[a:b] = lags[close.min()], lags[close.max()]
    return committed, gap, low, high


def _committed_path(
    surface: np.ndarray, lags: np.ndarray, penalty: float, margin: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Switching path over the lags plus a no-dependence state, with abstention.

    ``surface`` holds BIC-penalized window evidence (time x lag); the no-dependence
    state scores 0. The Viterbi path (``penalty`` per switch) gives the reported state
    at each time. It is committed only where it is a lag, wins that window locally and
    beats every other state, no dependence included, by ``margin`` penalized score
    units (a heuristic, uncalibrated margin). The check is
    therefore about the state the path reports, not about whichever lag happens to win
    locally.

    Returns ``(committed, gap, low, high)``: the committed lag (NaN when abstaining),
    the local gap of the reported state over the best other state (negative when it
    does not win locally), and the smallest and largest lag within ``margin`` of the
    local best state (NaN where the path reports no dependence or only no dependence
    is that close).
    """
    n = surface.shape[0]
    e = np.column_stack([np.zeros(n), surface])
    state = viterbi_path(e, penalty)
    rows = np.arange(n)
    own = e[rows, state]
    others = e.copy()
    others[rows, state] = -np.inf
    gap = own - others.max(axis=1)
    grid = np.concatenate([[np.nan], lags.astype(float)])
    committed = np.where((state > 0) & (gap >= margin), grid[state], np.nan)
    near = surface >= e.max(axis=1, keepdims=True) - margin
    lag_mat = np.where(near, lags[None, :].astype(float), np.nan)
    with warnings.catch_warnings():  # all-NaN rows: only no dependence is plausible
        warnings.simplefilter("ignore", RuntimeWarning)
        low, high = np.nanmin(lag_mat, axis=1), np.nanmax(lag_mat, axis=1)
    reports_lag = state > 0  # where the path reports no dependence there is no band
    low, high = np.where(reports_lag, low, np.nan), np.where(reports_lag, high, np.nan)
    return committed, gap, low, high


def _scored_alias(
    cause: np.ndarray, max_lag: int, prewhiten: bool, evidence: str
) -> tuple[float, float]:
    """Strongest lag alias among the cause columns the evidence actually scores.

    The linear term, plus ``z^2 - 1`` and ``z^3 - 3z`` for the polynomial kinds, each
    passed through the cause's AR(2) filter when prewhitening is on (the filter can
    remove an oscillation from the linear term but not from its square, whose period
    is halved). Returns the ``(shift, acf)`` with the largest ``|acf|``.
    """
    c = np.asarray(cause, float)
    cols = _features(c, 3 if evidence in _POLY_KINDS else 1)
    if prewhiten:
        coef = fit_ar([c])
        cols = [_ar_filter(col - col.mean(), coef)[len(coef) :] for col in cols]
    best = (float("nan"), float("nan"))
    for col in cols:
        shift, r = _lag_alias(col, max_lag)
        if np.isfinite(r) and not (abs(best[1]) >= abs(r)):
            best = (shift, r)
    return best


def _data_columns(result, df: pd.DataFrame) -> tuple[list[str], np.ndarray]:
    """Names and values of the data (non-C) variables in graph order.

    Cedar appends its context nodes to ``var_names`` (they are not columns of the data),
    while CDNOTS keeps ``var_names`` to the observed columns. So trailing names equal to
    ``c_node_names`` are dropped only when they are not columns of ``df``; an observed
    column that happens to share a context node's name is kept. The graph may have been
    cropped to the observed nodes, so only its first ``len(names)`` rows are used.
    """
    names = list(result.var_names)
    c_names = list(getattr(result, "c_node_names", None) or [])
    n_c = len(c_names)
    appended = len(names) == df.shape[1] + n_c  # Cedar adds context slots to var_names
    if (
        n_c
        and names[-n_c:] == c_names
        and (appended or not all(nm in df.columns for nm in c_names))
    ):
        names = names[: len(names) - n_c]
    unique = df.columns.is_unique and len(set(names)) == len(names)
    if unique and all(nm in df.columns for nm in names):
        return names, df[names].to_numpy(dtype=float)
    if df.shape[1] == len(names):  # same width: match by position
        if unique:
            warnings.warn(
                f"df columns {list(df.columns)} do not match the graph variables "
                f"{names}; matching by position",
                UserWarning,
                stacklevel=3,
            )
        return names, df.to_numpy(dtype=float)
    missing = [nm for nm in names if nm not in df.columns]
    raise ValueError(
        f"cannot match the graph variables to the columns of df (missing: {missing}, "
        f"duplicate labels: {not unique}); pass the data the graph was learned from "
        f"(unique column names, or exactly {len(names)} columns)"
    )


def _edge_labels(names: list[str]) -> list[str]:
    """Names that identify each variable: a repeated name gets its position,
    ``"a[0]"``, ``"a[1]"``, so edges from different columns keep separate keys. A
    generated label that is already taken gets a ``'`` until it is unique."""
    seen = pd.Series(names).duplicated(keep=False).to_numpy()
    taken = {nm for nm, dup in zip(names, seen) if not dup}
    labels = []
    for k, (nm, dup) in enumerate(zip(names, seen)):
        if dup:
            nm = f"{nm}[{k}]"
            while nm in taken:
                nm += "'"
            taken.add(nm)
        labels.append(nm)
    return labels


def _lag_values(result, graph: np.ndarray) -> np.ndarray:
    """Actual lag of each graph slot (CDNOTS with ``lag_list`` skips lags)."""
    lag_list = getattr(result, "lag_list", None)
    if lag_list is None:
        return np.arange(graph.shape[2])
    raw = list(lag_list)
    ok = len(raw) == graph.shape[2] - 1 and all(
        not isinstance(v, bool) and float(v).is_integer() and v > 0 for v in raw
    )
    values = np.array([0] + [int(v) for v in raw]) if ok else None
    if values is None or np.any(np.diff(values) <= 0):
        raise ValueError(
            f"result.lag_list {raw!r} does not match the graph: need "
            f"{graph.shape[2] - 1} positive, increasing integer lags (one per lagged "
            "slot of cg_tig)"
        )
    return values


def _parent_design(
    x: np.ndarray, j: int, i: int, graph: np.ndarray, d: int, lag_values: np.ndarray
) -> np.ndarray | None:
    """Columns for the other discovered parents of ``j``: directed lag-0 parents as
    they are, lagged parents at every discovered lag (centred before lagging, unit-free).
    """
    n = x.shape[0]
    cols = []
    for p in range(d):
        if p in (i, j):
            continue
        if graph[p, j, 0] and not graph[j, p, 0]:  # directed lag-0 parent
            cols.append(x[:, p] - x[:, p].mean())
        slots = np.flatnonzero(graph[p, j, 1:]) + 1
        for slot in slots:  # every discovered lag of the parent
            k = int(lag_values[slot])
            parent = x[:, p] - x[:, p].mean()  # center before zero-padding the lag
            col = np.zeros(n)
            col[k:] = parent[: n - k]
            cols.append(col)
    if not cols:
        return None
    design = np.column_stack(cols)
    return design / np.maximum(design.std(axis=0), 1e-300)


def _condition_effect(y: np.ndarray, design: np.ndarray, warm: int) -> np.ndarray:
    """Remove the other discovered parents from the effect ``y``.

    The regression (with an intercept) is fitted on the rows where every lagged parent
    is observed (``t >= warm``), so the zero-padded warm-up rows do not bias the
    coefficients; those rows get the residual of the observed terms only.
    """
    rows = slice(warm, None)
    full = np.column_stack([np.ones(len(y)), design])
    n_rows = len(y) - warm
    rank = np.linalg.matrix_rank(full[rows])
    if n_rows - rank < max(20, rank):
        raise ValueError(
            f"conditioning on the other parents fits {rank} columns on {n_rows} rows, "
            "too few to leave the effect anything to explain; use conditional=False "
            "or a sparser graph"
        )
    coef = np.linalg.lstsq(full[rows], y[rows], rcond=None)[0]
    return y - full @ coef


def lead_lag_profile(
    result,
    df: pd.DataFrame | None = None,
    *,
    max_lag: int | None = None,
    evidence: str = "auto",
    prewhiten: bool | str = "auto",
    conditional: bool = True,
    predictive_asymmetry: bool = False,
    cross_fit: bool = False,
    n_folds: int = 2,
    positions: dict | None = None,
    step: float = 1.0,
    instability: bool = False,
    window: int | None = None,
    kernel: str = "boxcar",
    robust: bool = False,
    normal_scores: bool | None = None,
    huber: bool | None = None,
    n_boot: int = 100,
    seed: int = 0,
    allow_seams: bool = False,
) -> LagProfile:
    """Summarize the predictive lag of every lagged edge of a discovery result.

    Parameters
    ----------
    result : CausalResult
        Any result with ``cg_tig``, ``var_names`` (and ideally ``_df``).
    df : DataFrame, optional
        The data the graph was learned from; default ``result._df``. Must have no
        missing values (impute first).
    max_lag : int, optional
        Largest lag scored; default the graph's ``max_lag`` (at least 1).
    evidence : {'pearson', 'partial', 'poly', 'partial_poly', 'auto'}
        How each lag is scored (see :func:`causalts.experimental.leadlag.lag_evidence`);
        reported in the ``evidence`` column. ``'auto'`` (default) averages a linear and
        a polynomial local model in every window and lag with BIC weights, so
        nonlinear edges are seen without a global nonlinearity decision and a
        time-varying linear gain is not read as nonlinearity. In our synthetic
        validation it had higher committed-path accuracy and coverage than
        ``'pearson'`` on average, though not in every cell, and fewer false lag-change
        alarms; with heavy-tailed noise and no edge it commits more often (see the API
        page). ``'pearson'`` is linear only.
    prewhiten : bool or 'auto'
        Fit an AR(2) filter to the cause. ``'pearson'`` applies it to both series
        before scoring (``'partial'`` is not prewhitened under ``'auto'``: its own-lag
        model already handles persistence, and the own lags of a filtered effect
        pulled it to the wrong lag). Polynomial kinds use basis-first prewhitening: the basis is built on
        the raw cause, then the effect and each basis column are filtered, because
        filtering the cause before squaring it distorts a nonlinear mechanism (for an
        ``x**2`` effect of an oscillating cause that moved the best lag from the true 2
        to 6 at T=3000; basis-first keeps 2). ``'auto'`` (default) is ``True``
        except for ``'partial'``. For ``'auto'`` and ``'partial_poly'``,
        ``prewhiten=False`` also adds the effect's own lags to the reference model (the
        filtered version drops them), so the score becomes conditional on the
        effect's history, not just unfiltered.
    conditional : bool
        Remove the effect's other discovered parents (at every discovered lag) before
        scoring the edge. An approximation of conditioning on the rest of the graph
        (it does not remove the effect's own history).
    predictive_asymmetry : bool
        Add a forward-versus-reverse predictability comparison in ``[-1, 1]``. Off by
        default: the forward and reverse runs prewhiten with different filters, so it is
        a rough screen, not a direction test.
    cross_fit : bool
        Add ``cf_lag_score`` (the lag is chosen on the other ``n_folds`` contiguous
        blocks and the held-out block is scored at it, so the score is not inflated by
        picking the best of several lags on the same data; see :func:`blocked_lag_selection`
        for what it does not correct) and ``cf_agree`` (the share of blocks that chose
        the most common lag; low values mean the lag is not stable across the sample). The cross-fit window equals ``window`` unless that is too large for a
        purged fold, in which case it is capped (``params['cf_window']``). Both scores
        carry the same BIC penalty, so 0 means no dependence for each; their values
        are directly comparable only when the windows match.
    positions : dict, optional
        ``{variable: (x, y)}`` coordinates in one planar distance unit. Adds ``dist``
        and ``speed = dist / (best_predictive_lag * step)`` (distance unit per time unit of
        ``step``). Use projected coordinates; the function does not convert
        latitude and longitude.
    step : float
        Sampling interval in the time unit you want the speed in.
    instability : bool
        Also run the experimental constant-lag test (``tail_probability``, ``instability_per_n``,
        and the estimated path). A rejection indicates that the lag-score surface is
        unstable under the fitted null; it is not verified evidence of a physical delay
        change and does not validate the path as a trajectory.
    allow_seams : bool
        Pooled results (``block_id`` with several runs) are refused by default because
        lags and windows would span the block seams.
    window, n_boot, seed
        Window length, bootstrap draws and seed for ``instability``. The default
        window is ``max(8 * max_lag, T // 10)``, capped at ``T // 2`` but never
        below the evidence model's minimum (which wins on very short series). At short T (a few hundred steps) it is short
        and moderate edges often stay unidentified; for a lag expected to be constant,
        pass a larger window (e.g. 100 to 150), at the cost of committing through
        short gaps in an edge (see the API page).
    robust : bool
        Experimental, off by default. Shortcut for ``normal_scores=True`` and
        ``huber=True``. It cuts commits without an edge on heavy-tailed data but costs
        coverage on data without outliers.
    normal_scores : bool, optional
        Replace the cause by its normal scores (rank-based Gaussian scores), so an
        extreme value of the cause has no extreme leverage. This changes what
        ``'pearson'`` measures (a rank association); the scores are computed on the
        whole record, also for ``cross_fit``, and the asymmetry then scores both series
        on normal scores. Defaults to ``robust``.
    huber : bool, optional
        Refit every window by weighted least squares with one-step Huber weights
        (``c = 1.345``) from the residuals of the reduced model (the effect without
        the cause), so a spike in the effect loses influence and the weighting favours
        no lag. The weights are held fixed in the ``instability`` bootstrap (a warning
        is raised when both are on). Defaults to ``robust``.
    kernel : {'boxcar', 'gaussian'}
        Window weights. ``'boxcar'`` (default) weighs the ``window`` samples around
        each time equally. ``'gaussian'`` weighs samples by distance from the window
        centre (bandwidth about ``0.28 * window``, truncated at 4 bandwidths) so
        samples fade in and out and the surface changes smoothly; its evidence uses
        the Kish effective sample size, matched to ``window`` in the interior. Near the
        series edges the kernel is one-sided and its effective size shrinks, so edge
        windows carry less evidence. It does not add information: weak or ambiguous
        lags stay unidentified.

    Returns
    -------
    LagProfile
    """
    if df is None:
        df = getattr(result, "_df", None)
    if df is None:
        raise ValueError("pass df: the result does not carry its data")
    block_id = getattr(result, "block_id", None)
    # seams exist only in data as long as the pooled series; a shorter caller-supplied
    # frame (one block) cannot contain them
    if (
        block_id is not None
        and len(block_id)
        and len(df) == len(block_id)
        and not allow_seams
    ):
        labels = pd.Series(np.asarray(block_id))
        # more than one contiguous run of block labels means at least one seam
        if bool((labels != labels.shift()).iloc[1:].any()):
            raise ValueError(
                "the result was discovered on pooled blocks (block_id) and this "
                "function would run lags and windows across the block seams; pass "
                "df= one contiguous block, or allow_seams=True to accept seam "
                "artefacts"
            )
    graph = np.asarray(result.cg_tig)
    names, x = _data_columns(result, df)
    labels = _edge_labels(names)
    d = len(names)
    if graph.ndim != 3 or graph.shape[0] != graph.shape[1] or graph.shape[0] < d:
        raise ValueError(
            f"cg_tig must have shape (d, d, max_lag + 1) with d >= {d} variables, "
            f"got {graph.shape}"
        )
    if not np.isfinite(x).all():
        raise ValueError("data contain NaN or Inf; impute before profiling edges")
    lag_values = _lag_values(result, graph)
    normal_scores = robust if normal_scores is None else bool(normal_scores)
    huber = robust if huber is None else bool(huber)
    if huber and instability:
        warnings.warn(
            "huber=True (or robust=True) with instability=True: the Huber weights are "
            "held fixed in "
            "every bootstrap replicate, so tail_probability ignores their estimation",
            stacklevel=2,
        )
    ml = (
        max(int(lag_values.max()), 1)
        if max_lag is None
        else _int_arg("max_lag", max_lag, 1)
    )
    # only lags of profiled edges (no self-loops) must fit, not every graph slot
    sub = graph[:d, :d, 1:].copy()
    sub[np.arange(d), np.arange(d)] = 0
    used = np.flatnonzero(sub.any(axis=(0, 1))) + 1
    top = int(lag_values[used].max()) if used.size else 0
    if ml < top:
        raise ValueError(
            f"max_lag={ml} is smaller than the largest discovered lag ({top}); "
            "profile at least the discovered lags"
        )
    if evidence not in _LINEAR_PW:
        raise ValueError(
            f"evidence must be one of {sorted(_LINEAR_PW)}, got {evidence!r}"
        )
    if kernel not in ("boxcar", "gaussian"):
        raise ValueError(f"kernel must be 'boxcar' or 'gaussian', got {kernel!r}")
    if prewhiten != "auto" and not isinstance(prewhiten, bool):
        raise ValueError(f"prewhiten must be True, False or 'auto', got {prewhiten!r}")
    if not np.isfinite(step) or step <= 0:
        raise ValueError(f"step must be a finite positive number, got {step!r}")
    win = _default_window(x.shape[0], ml, evidence) if window is None else window
    if ml >= x.shape[0]:
        raise ValueError(f"max_lag={ml} must be smaller than the series length")

    # same window as lag_score so the two columns are comparable; capped so a
    # fold keeps one window after purging the training samples next to it
    fold = x.shape[0] // max(n_folds, 1)
    cf_win = max(min(win, 2 * (fold - ml) // 3), _min_window(evidence, 3))
    if cross_fit:  # the fold rule of blocked_lag_selection, stated in profile terms
        pw0 = _LINEAR_PW.get(evidence, False) if prewhiten == "auto" else prewhiten
        need = _warmup(pw0, evidence) + ml + max(cf_win, 20 if pw0 else 1)
        if fold < need:
            raise ValueError(
                f"cross_fit needs folds of at least {need} samples (filter start-up "
                f"+ max_lag + max(window, 20)), got {fold} with n_folds={n_folds}; "
                "use fewer n_folds, a smaller max_lag or a longer series"
            )
    if positions is not None:
        absent = [nm for nm in names if nm not in positions]
        if absent:
            raise ValueError(f"positions has no coordinates for {absent}")

    rows, lag_paths, lag_surfaces, raw_paths = [], {}, {}, {}
    segment_gap, plausible_lags = {}, {}
    for i in range(d):
        for j in range(d):
            if i == j:
                continue
            slots = np.flatnonzero(graph[i, j, 1:]) + 1
            if slots.size == 0:
                continue
            lags = lag_values[slots]
            cause = x[:, i]
            if normal_scores:  # no extreme leverage in the basis
                cause = _normal_scores(cause)
            design = (
                _parent_design(x, j, i, graph, d, lag_values) if conditional else None
            )
            if design is not None:
                warm = max(
                    (
                        int(lag_values[sl])
                        for p in range(d)
                        if p not in (i, j)
                        for sl in np.flatnonzero(graph[p, j, 1:]) + 1
                    ),
                    default=0,
                )
                effect = _condition_effect(x[:, j], design, warm)
            else:
                effect = x[:, j]
            ev_kind = evidence
            pw = _LINEAR_PW.get(ev_kind, False) if prewhiten == "auto" else prewhiten
            pc, pe, coef = _prepare(cause, effect, pw, ev_kind)
            pw_warm = _warmup(pw, ev_kind)  # zeros left by linear prewhitening
            lag_grid, surf = lag_evidence(
                pc,
                pe,
                ml,
                win,
                evidence=ev_kind,
                penalized=True,
                basis_filter=coef,
                kernel=kernel,
                warmup=pw_warm,
            )
            weights = None
            if huber:  # weights from the reduced model: no lag is favoured
                weights = huber_weights(
                    pc, pe, None, win, ev_kind, coef, kernel, warmup=pw_warm
                )
                lag_grid, surf = lag_evidence(
                    pc,
                    pe,
                    ml,
                    win,
                    evidence=ev_kind,
                    penalized=True,
                    basis_filter=coef,
                    kernel=kernel,
                    sample_weight=weights,
                    warmup=pw_warm,
                )
            tot = surf.sum(axis=0)
            k = int(lag_grid[tot.argmax()])
            alias, alias_acf = _scored_alias(cause, ml, pw, ev_kind)
            row = {
                "cause": labels[i],
                "effect": labels[j],
                "evidence": ev_kind,
                "graph_lags": [int(v) for v in lags],
                "best_predictive_lag": k,
                "lag_score": float(tot.max()) / (x.shape[0] * win),
                "lag_alias": alias,
                "lag_alias_acf": alias_acf,
            }
            if cross_fit:
                chosen, cf = blocked_lag_selection(
                    cause,
                    x[:, j],
                    ml,
                    cf_win,
                    prewhiten=pw,
                    evidence=ev_kind,
                    n_folds=n_folds,
                    controls=design,
                    penalized=True,
                    kernel=kernel,
                    sample_weight=weights,
                )
                row["cf_lag_score"] = float(np.mean(cf))
                row["cf_agree"] = max(chosen.count(v) for v in set(chosen)) / len(
                    chosen
                )
            if predictive_asymmetry:
                # unpenalized totals: the ratio needs nonnegative scores. With
                # normal scores both series get them so neither direction gets
                # the heavier-tailed polynomial basis
                eff_a = _normal_scores(effect) if normal_scores else effect
                _, ev = best_lag(
                    cause,
                    eff_a,
                    ml,
                    win,
                    prewhiten=pw,
                    evidence=ev_kind,
                    kernel=kernel,
                )
                _, ev_rev = best_lag(
                    eff_a,
                    cause,
                    ml,
                    win,
                    prewhiten=pw,
                    evidence=ev_kind,
                    kernel=kernel,
                )
                # 'auto' totals can be negative where nothing beats no dependence; a
                # direction with no evidence counts as 0, so the value stays in [-1, 1]
                ev, ev_rev = max(ev, 0.0), max(ev_rev, 0.0)
                both = ev + ev_rev
                row["predictive_asymmetry"] = (ev - ev_rev) / both if both > 0 else 0.0
            if positions is not None:
                a, b = np.asarray(positions[names[i]]), np.asarray(positions[names[j]])
                dist = float(np.hypot(*(a - b)))
                row["dist"] = dist
                # no speed for a lag that does not beat no dependence
                row["speed"] = (
                    dist / (k * step) if row["lag_score"] > 0 else float("nan")
                )
            if instability:
                res = lag_instability(
                    cause,
                    effect,
                    max_lag=ml,
                    window=win,
                    n_boot=n_boot,
                    prewhiten=pw,
                    evidence=ev_kind,
                    seed=[seed, i, j],  # independent Monte Carlo stream per edge
                    kernel=kernel,
                    sample_weight=weights,
                )
                row["tail_probability"] = res.tail_probability
                row["instability_per_n"] = res.instability_per_n
                raw_paths[(labels[i], labels[j])] = np.asarray(
                    res.lag_path, dtype=float
                )
            # the committed path needs only the surface, not the bootstrap
            key = (labels[i], labels[j])
            lag_surfaces[key] = (lag_grid, surf)
            # step-resolution path; a committed lag must also show in its window
            _, em = step_emissions(
                pc,
                pe,
                ml,
                win,
                evidence=ev_kind,
                basis_filter=coef,
                kernel=kernel,
                sample_weight=weights,
                warmup=pw_warm,
            )
            pen_s = _STEP_PENALTY_C * np.log(x.shape[0])
            committed, gap, low, high = _committed_segments(
                em, lag_grid, pen_s, _MARGIN, window_ok=surf >= _WINDOW_CHECK
            )
            lag_paths[key] = committed
            segment_gap[key] = gap
            plausible_lags[key] = (low, high)
            row["identified_share"] = float(np.isfinite(committed).mean())
            rows.append(row)
    cols = [
        "cause",
        "effect",
        "evidence",
        "graph_lags",
        "best_predictive_lag",
        "lag_score",
        "lag_alias",
        "lag_alias_acf",
        "identified_share",
    ]
    if cross_fit:
        cols += ["cf_lag_score", "cf_agree"]
    if predictive_asymmetry:
        cols += ["predictive_asymmetry"]
    if positions is not None:
        cols += ["dist", "speed"]
    if instability:
        cols += ["tail_probability", "instability_per_n"]
    table = pd.DataFrame(rows) if rows else pd.DataFrame(columns=cols)
    strong = (
        table[table["lag_alias_acf"].abs() >= _ALIAS_WARN] if rows else table.iloc[:0]
    )
    if len(strong):
        warnings.warn(
            "the lag is only identified up to a shift for "
            + ", ".join(
                f"{c} -> {e} (shift {int(a)}, cause autocorrelation {r:+.2f})"
                for c, e, a, r in zip(
                    strong["cause"],
                    strong["effect"],
                    strong["lag_alias"],
                    strong["lag_alias_acf"],
                )
            )
            + ": lag k and lag k + shift fit almost equally well (with the opposite "
            "sign when the autocorrelation is negative), and the reverse direction "
            "can score high at shift - lag; see the lag_alias columns",
            stacklevel=2,
        )
    params = {
        "max_lag": ml,
        "window": win,
        "kernel": kernel,
        # the settings actually used: robust means both options were on
        "robust": bool(normal_scores and huber),
        "normal_scores": normal_scores,
        "huber": huber,
        "evidence": evidence,
        "prewhiten": prewhiten,
        "conditional": conditional,
        "predictive_asymmetry": predictive_asymmetry,
        "cross_fit": cross_fit,
        "cf_window": cf_win,
        "n_folds": n_folds,
        "instability": instability,
        "n_boot": n_boot,
        "seed": seed,
        "n_samples": int(x.shape[0]),
    }
    return LagProfile(
        table,
        ml,
        evidence,
        lag_paths,
        params,
        lag_surfaces,
        raw_paths,
        segment_gap,
        plausible_lags,
    )
