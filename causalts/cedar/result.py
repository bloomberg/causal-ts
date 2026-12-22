# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""CEDAR result object."""

from __future__ import annotations

import warnings

import numpy as np

from .._warnings import external_stacklevel
from ..result import CausalResult


def _warn_clipped_lag_importance(scores, minimum, maximum):
    """Warn when lag-importance bars fall visibly outside the fixed y-range.

    Unbiased dcor scores sit a little below 0 under independence, so a
    tolerance of 5% of the axis span keeps that noise from warning.
    ``compute_lag_importance`` pins the lag-0 diagonal at 1.0 as a
    placeholder, not a score, so it is left out.
    """
    values = np.array(scores, dtype=float)
    if values.ndim == 3:
        idx = np.arange(min(values.shape[:2]))
        values[idx, idx, 0] = np.nan
    values = values[np.isfinite(values)]
    if values.size == 0:
        return
    lo, hi = float(values.min()), float(values.max())
    tol = 0.05 * abs(maximum - minimum)
    if hi > maximum + 1e-9 or lo < minimum - tol:
        warnings.warn(
            f"Lag-importance scores span [{lo:.3g}, {hi:.3g}], outside the "
            f"y-range [{minimum:g}, {maximum:g}]; the bars beyond it are "
            f"drawn outside the axes. Pass minimum= / maximum= to show them whole.",
            UserWarning,
            stacklevel=external_stacklevel(),
        )


class CedarResult(CausalResult):
    """Result from CEDAR causal discovery.

    Inherits plotting and DoWhy bridge methods from :class:`CausalResult`.

    Attributes
    ----------
    cg_tig : np.ndarray, shape (d, d, max_lag+1)
        Binary adjacency. ``cg_tig[cause, effect, lag] == 1`` means
        variable *cause* at lag *tau* causes variable *effect*.
    val_matrix : np.ndarray, shape (d, d, max_lag+1)
        Edge strength: the statistic the CI test returned for the Cond1
        (dependence) test of each accepted edge (and of a
        ``quantifier="any"`` lag kept without being accepted). MCI pruning
        does not overwrite it; a pruned edge is reset to 0. Edges added
        without a Cond1 test (autoregressive self-loops, required edges)
        hold 0, as do all other cells.
    pvalue_matrix : np.ndarray, shape (d, d, max_lag+1)
        Cond1 p-value of each accepted edge (and of a ``quantifier="any"``
        lag kept without being accepted); it stays set for an edge MCI
        pruning later removed. NaN for an edge in the graph added without
        that test (autoregressive self-loops, required edges); 1.0 for
        every other cell, including candidates Cond1 or Cond2 rejected.
    lag_importance : np.ndarray, shape (d, d, max_lag+1)
        Phase-0 lag scores of ``lag_method``, ``[cause, effect, lag]``:
        for ``"partial_dcor"`` (Cedar's default) the unbiased squared
        distance correlation of cause(t-lag) with the OLS residual of
        effect(t) on effect(t-1); for ``"dcor"`` the unbiased squared
        distance correlation (both can be negative); for ``"dcor_biased"``
        the biased distance correlation; for ``"pearson"`` the absolute
        Pearson correlation; for ``"lasso"`` the absolute LassoCV
        coefficient; for a callable its value. The lag-0 slot is 0 unless
        lag 0 was scored (``include_lag0`` or ``include_C``), with 1.0 on
        its diagonal. With ``target_var`` only the pairs involving the
        target are scored (the rest hold 0), and ``lag_filter="ar_relative"``
        sets the pairs it filters out to 0.
    lag_pvalues : np.ndarray, shape (d, d, max_lag+1)
        Raw (not FDR-adjusted) p-values of the ``lag_importance`` scores
        (``lag_pvalue_method``); lag selection compares their
        Benjamini-Hochberg adjusted values with ``lag_alpha``. Cells not
        tested (self-pairs, scores <= 0, pairs not involving ``target_var``)
        hold 1.0. With ``include_C`` and a resampling method, the cells
        outside the lag-selection family (C rows and columns, and X-X lag 0
        unless ``include_lag0``) are not tested and hold NaN.
    selected_lags : np.ndarray, shape (d, d)
        Lag chosen per (cause, effect) pair by lag selection: among the lags
        significant after BH-FDR correction, the one with the largest
        ``lag_importance`` (not the smallest lag). NaN if no lag is
        significant, and on the diagonal. Then overridden: C rows are set
        to 0 (``include_C``); with ``sweep_all_lags`` every non-NaN entry is
        set to ``max_lag``; a ``require_edge(..., quantifier="any")`` pair
        gets its most important lag in the required range. A non-NaN entry
        makes the cause a candidate for the effect and sets where it enters
        the other candidates' conditioning sets. With ``multi_lag`` the
        edges may be found at other significant lags; the discovered lags
        are in ``cg_tig``.
    var_names : list[str]
        Variable names.
    max_lag : int
        Maximum lag considered.
    alpha_cond1 : float
        Significance threshold for Condition 1 (dependence).
    alpha_cond2 : float
        Significance threshold for Condition 2 (independence).
    n_tests : int
        Total CI tests performed.
    pruned : bool
        Whether pruning was applied.
    required_any : list of tuple
        ``(cause_idx, effect_idx, lags)`` for each ``require_edge(..., quantifier="any")``
        group with more than one admissible lag.
    knowledge_unsupported : list of dict
        ``quantifier="any"`` groups kept without a significant lag (also warned).
    knowledge_plan : ConstraintPlan or None
        The compiled ``knowledge=`` constraints the run enforced
        (:meth:`CausalKnowledge.compile`); None without ``knowledge=``.
    lag_tests : dict or None
        ``(cause, effect, lag) -> (p_cond1, p_cond2)`` for every cell that
        reached the Cond1 / Cond2 tests (``None`` value: untestable;
        ``p_cond2`` is 1.0 when Cond1 failed and Cond2 was not run). Read by
        :meth:`explain_edge`. None for results built before the field.
    mci_removed : dict or None
        ``(cause, effect, lag) -> p`` of the edges MCI pruning removed.
    alpha_mci : float or None
        The MCI pruning threshold.
    multi_lag : bool or None
        Whether every significant lag of a pair was a candidate.
    multi_lag_keep : str or None
        ``"first"`` (stop at the first accepted lag) or ``"all"``.
    excluded_pairs : dict or None
        ``(cause, effect) -> reason`` for candidates dropped before any CI
        test: ``"children"`` (the children filter) or ``"samples"`` (too few
        samples for the target after lagging).
    sweep_all_lags : bool
        Whether every lag of a kept pair was tested (its ``selected_lags``
        entry is then ``max_lag``).
    lag_method, lag_pvalue_method : str or callable
        The lag-selection settings of the run (:class:`Cedar` passes its
        own, ``"partial_dcor"`` and ``"t_test"`` by default). The
        ``lag_method="dcor"`` default of ``__init__`` only applies to a
        result built directly without it.
    """

    knowledge_plan = None  # also for results pickled before the field
    lag_tests = None  # likewise; (cause, effect, lag) -> (p_cond1, p_cond2) or None
    mci_removed = None  # likewise; (cause, effect, lag) -> MCI p-value
    alpha_mci = None  # likewise
    multi_lag = None  # likewise
    sweep_all_lags = False  # likewise
    excluded_pairs = None  # likewise
    multi_lag_keep = None  # likewise
    algorithm = "cedar"

    # Cedar tests each lag-0 direction on its own (cause -> target) and skips
    # a forbidden one, so a one-way lag-0 forbid leaves that direction
    # untested: its p-value is NaN like any other excluded cell.
    _lag0_pvalues_per_adjacency = False

    @property
    def internal_var_names(self) -> tuple:
        """The generated C nodes (:attr:`c_node_names`) among
        :attr:`var_names`; ``knowledge=`` and :meth:`check_knowledge` do not
        cover them."""
        c_names = getattr(self, "c_node_names", None) or []
        return tuple(v for v in self.var_names if v in c_names)

    def __init__(
        self,
        graph: np.ndarray,
        val_matrix: np.ndarray,
        pvalue_matrix: np.ndarray,
        lag_importance: np.ndarray,
        lag_pvalues: np.ndarray,
        selected_lags: np.ndarray,
        var_names: list[str],
        max_lag: int,
        alpha_cond1: float,
        alpha_cond2: float,
        n_tests: int,
        pruned: bool,
        df,
        lag_method: str = "dcor",
        lag_pvalue_method: str = "t_test",
        forbidden: list | None = None,
        required: list | None = None,
        c_node_names: list | None = None,
        ar_violations: dict | None = None,
        ar_order: dict | None = None,
        required_any: list | None = None,
        knowledge_unsupported: list | None = None,
    ):
        self.cg_tig = graph
        self.val_matrix = val_matrix
        self.pvalue_matrix = pvalue_matrix
        self.lag_importance = lag_importance
        self.lag_pvalues = lag_pvalues
        self.selected_lags = selected_lags
        self.var_names = list(var_names)
        self.max_lag = max_lag
        self.alpha_cond1 = alpha_cond1
        self.alpha_cond2 = alpha_cond2
        self.n_tests = n_tests
        self.pruned = pruned
        self.lag_method = lag_method
        self.lag_pvalue_method = lag_pvalue_method
        self.forbidden = list(forbidden or [])
        self.required = list(required or [])
        self.c_node_names = list(c_node_names or [])
        self.ar_violations = ar_violations or {}
        self.ar_order = ar_order or {}
        self.required_any = list(required_any or [])
        self.knowledge_unsupported = list(knowledge_unsupported or [])
        self._df = df
        self._scm_cache = {}

    def explain_edge(self, source, target, lag=None):
        """Why ``source(t-lag) -> target(t)`` is in or out of the graph.

        Reads what discovery recorded; nothing is re-tested.

        Parameters
        ----------
        source, target : str or int
            Names or indices into :attr:`var_names` (C nodes included).
        lag : int, optional
            The lag to explain. ``None`` explains every lag of the pair. At lag
            0 the cell is the unordered pair; the mark is read from
            ``source``'s end.

        Returns
        -------
        EdgeExplanation or EdgeExplanations
            ``str()`` gives a readable account; the fields hold the raw
            records: ``present``, ``mark``, ``removal`` (the stage and, when
            recorded, the CI test that removed it: conditioning set, p-value,
            alpha, CI test), ``evidence`` (what kept it) and ``orientation``
            (the step that set the direction; Cedar's lag-0 edges are directed by its per-target search).
            A list of them (one per lag) when ``lag`` is None.
        Notes
        -----
        Reads :attr:`lag_tests` and :attr:`mci_removed`: an absent edge is
        explained by the Cond1, Cond2 or MCI test that rejected it, or as never
        tested at that lag (not a lag-selection candidate, or an earlier lag of
        the pair was accepted first). Results built before these fields only
        say that the rejecting stage is unknown.

        Examples
        --------
        >>> print(result.explain_edge("X", "Y", lag=1))  # doctest: +SKIP
        """
        from ..explain import explain_cedar

        return explain_cedar(self, source, target, lag)

    def _bridge(self):
        """DoWhy bridge with implicit AR(1) self-lags restored.

        CEDAR excludes Xi(t-1)->Xi from discovery by design (it conditions on
        them but never tests them). Without these edges DoWhy's backdoor
        criterion omits a key confounder. We restore lag-1 self-edges here.

        C columns are stripped before passing to DoWhy — C has no meaningful
        backdoor path and its deterministic structure breaks DoWhy's graph.
        """
        from ..effects.wrap import wrap_graph

        n_c = len(self.c_node_names)
        d_x = len(self.var_names) - n_c
        g = self.cg_tig[:d_x, :d_x, :].copy()
        if g.shape[2] > 1:
            np.fill_diagonal(g[:, :, 1], 1)
        x_var_names = self.var_names[:d_x]
        return wrap_graph(g, self._df, x_var_names)

    def plot(self, val_matrix="default", **kwargs):
        """Plot the discovered causal graph.

        Parameters
        ----------
        val_matrix : ndarray or None, optional
            Edge-strength matrix passed to the plotting layer.  Pass
            ``None`` to suppress edge-width/color encoding (plain graph).
            Defaults to ``self.val_matrix``.
        """
        kwargs.setdefault("show_colorbar", False)
        kwargs.setdefault("link_colorbar_label", "strength")
        kwargs.setdefault("node_colorbar_label", "auto-dep")
        if val_matrix == "default":
            vm = self.val_matrix
            if self.c_node_names and vm is not None:
                # Lag-0 val_matrix is asymmetric when C is present (C→X
                # values, X→C zeros).  The plotting layer requires lag-0
                # symmetry, so zero it out here.
                vm = vm.copy()
                vm[:, :, 0] = 0.0
            elif vm is not None:
                # A lag-0 pair kept in both directions carries one Cond1
                # statistic per direction; the plotting layer requires lag-0
                # symmetry, so show the larger-magnitude one on both.
                vm = vm.copy()
                v0, v0t = vm[:, :, 0], vm[:, :, 0].T
                vm[:, :, 0] = np.where(np.abs(v0) >= np.abs(v0t), v0, v0t)
        else:
            vm = val_matrix
        return super().plot(val_matrix=vm, **kwargs)

    def plot_lag_importance(
        self,
        figsize=(10, 10),
        maximum=1.0,
        minimum=0.0,
        show_gridlines=True,
        x_base=1,
        y_base=0.2,
        fig_name=None,
        add_lagfunc_args=None,
        wrap_labels=None,
    ):
        """Plot lag importance (``lag_method`` scores) as a matrix of bar charts.

        Each cell (i, j) shows the importance of variable i at each lag for
        predicting variable j. Wraps :func:`causalts.plotting.plot_lagfuncs`.

        Parameters
        ----------
        figsize : tuple, default (10, 10)
        maximum : float, default 1.0
            Y-axis upper bound.
        minimum : float, default 0.0
            Y-axis lower bound. The y-range is fixed: bars beyond it are
            drawn outside the axes, which happens for ``lag_method="lasso"``
            scores above 1 or strongly negative ``"pearson"`` / unbiased ``"dcor"`` scores.
            The axis ends are ``minimum`` / ``maximum`` rounded out to
            ``y_base``. A warning names the score range when a bar is visibly
            out of that range (the fixed lag-0 self-link placeholder is
            ignored; no warning with ``y_base=None``, which leaves the range
            to matplotlib); widen ``minimum`` / ``maximum`` to show it whole.
        show_gridlines : bool, default True
        x_base : int, default 1
            X-tick spacing (in lags).
        y_base : float, default 0.2
            Y-tick spacing.
        fig_name : str or None
            If given, save figure to this path instead of showing.
        add_lagfunc_args : dict or None
            Extra kwargs forwarded to ``matrix.add_lagfuncs``.
        wrap_labels : int or None
            Wrap variable names longer than this many characters (see
            :func:`causalts.plotting.plot_lag_dependence`).

        Returns
        -------
        matplotlib.figure.Figure
        """
        from ..plotting._core import lag_grid_layout, plot_lagfuncs

        if y_base is not None:
            # setup_matrix sets the y-limits only with a y_base, rounded out to
            # it; without one matplotlib autoscales and nothing is cut off.
            from ..plotting._core import _myround

            _warn_clipped_lag_importance(
                self.lag_importance,
                _myround(minimum, y_base, "down"),
                _myround(maximum, y_base, "up"),
            )
        matrix = plot_lagfuncs(
            val_matrix=self.lag_importance,
            name=fig_name,
            setup_args={
                **lag_grid_layout(self.var_names, figsize, wrap_labels),
                "x_base": x_base,
                "y_base": y_base,
                "minimum": minimum,
                "maximum": maximum,
                "plot_gridlines": show_gridlines,
            },
            add_lagfunc_args=add_lagfunc_args or {},
        )
        return matrix.fig

    def make_knowledge(
        self,
        forbidden_edges=None,
        required_edges=None,
        required_ancestors=None,
        forbidden_ancestors=None,
    ):
        """Build an :class:`~causalts.cdnots.ancestral.CausalKnowledge` object.

        Edge constraints are in Cedar's native 3-tuple or 4-tuple format.
        Path constraints are (ancestor, descendant) name pairs; they are for
        CDNOTS / CDNOTS+, and ``run_cedar`` raises if the knowledge has any.

        Returns
        -------
        CausalKnowledge
        """
        from ..cdnots.ancestral import CausalKnowledge

        ak = CausalKnowledge()
        for e in forbidden_edges or []:
            ak._add_legacy_edge(False, *e[:3], effect_lag=e[3] if len(e) > 3 else 0)
        for e in required_edges or []:
            ak._add_legacy_edge(True, *e[:3], effect_lag=e[3] if len(e) > 3 else 0)
        for a, d in required_ancestors or []:
            ak.add_required_ancestor(a, d)
        for a, d in forbidden_ancestors or []:
            ak.add_forbidden_ancestor(a, d)
        return ak

    def make_background_knowledge(self, forbidden=None, required=None):
        """Normalize edge constraints for reuse with run_cedar.

        Accepts 3-tuples ``(cause, effect, lag)`` or 4-tuples
        ``(cause, effect, cause_lag, effect_lag)``, read as the relative lag
        ``cause_lag - effect_lag``, so users can pass the same edge lists built
        for CDNOTS.

        Returns a :class:`types.SimpleNamespace` with ``.forbidden`` and
        ``.required`` attributes (lists of 3-tuples). ``run_cedar``'s
        ``forbidden=`` / ``required=`` are deprecated; prefer
        :meth:`make_knowledge` and ``knowledge=``::

            kn = result.make_knowledge(forbidden_edges=fps, required_edges=fns)
            run_cedar(..., knowledge=kn)
        """
        from types import SimpleNamespace

        from .discovery import _relative_edge

        def _norm(edges, req):
            return [_relative_edge(e, required=req) for e in (edges or [])]

        return SimpleNamespace(
            forbidden=_norm(forbidden, False), required=_norm(required, True)
        )

    # backward-compat alias
    plot_lag_dependancy = plot_lag_importance

    def __repr__(self):
        d = len(self.var_names)
        edges = int((self.cg_tig == 1).sum())
        extras = []
        if self.c_node_names:
            extras.append(f"C={self.c_node_names}")
        if self.ar_violations:
            extras.append(f"AR(2+)={list(self.ar_violations.keys())}")
        if self.forbidden or self.required:
            extras.append(
                f"forbidden={len(self.forbidden)}, required={len(self.required)}"
            )
        extra_str = (", " + ", ".join(extras)) if extras else ""
        return (
            f"CedarResult(vars={d}, max_lag={self.max_lag}, edges={edges}, "
            f"lag_method={self.lag_method!r}, lag_pvalue_method={self.lag_pvalue_method!r}, "
            f"alpha_cond1={self.alpha_cond1}, alpha_cond2={self.alpha_cond2}, "
            f"pruned={self.pruned}, n_tests={self.n_tests}{extra_str})"
        )
