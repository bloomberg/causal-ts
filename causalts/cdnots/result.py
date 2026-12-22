# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Self-contained result object returned by run_cdnots and run_cdnots_plus."""

from __future__ import annotations

import numpy as np

from ..result import CausalResult, _fill_c_nodes, _resolve_var_names


def cdnots_structural_domain(shape, d):
    """The cells a CDNOTS window can hold, before knowledge: every
    observed ``cause -> effect`` cell except the lag-0 self-loops, and
    ``C -> observed`` at lag 0 only (``skeleton_cnst`` drops every lagged C
    edge and every C-C pair, and C has no parents). ``None`` for a shape
    that is not ``(n, n, L + 1)`` with ``n >= d``."""
    if len(shape) != 3 or shape[0] != shape[1] or shape[0] < d:
        return None
    n = shape[0]
    mask = np.zeros(shape, dtype=bool)
    mask[:d, :d, :] = True
    mask[np.arange(d), np.arange(d), 0] = False
    mask[d:n, :d, 0] = True
    return mask


class CdnotsResult(CausalResult):
    """Self-contained causal discovery result.

    Returned by :func:`run_cdnots` and :func:`run_cdnots_plus`.  All outputs
    live on a single object — no tuple unpacking required.

    Attributes
    ----------
    graph : CausalGraph
        Raw causal-learn graph (for low-level inspection).
    cg_tig : np.ndarray, shape (d, d, max_lag+1)
        Tigramite-format graph.  ``cg_tig[i, j, tau] == 1`` means
        variable i at lag tau causes variable j at lag 0. The third axis is
        always the real lag ``0..max_lag``.
    pvalue_matrix : np.ndarray, shape (d, d, max_lag+1)
        Largest p-value over the conditioning sets tested for each link in
        the skeleton phase (lag-0 links between observed variables combine
        the tests from both directions, so those cells are symmetric): at
        most ``alpha`` for a link that passed every skeleton test
        (``max(alpha, alpha_mci)`` for CDNOTS+, whose MCI tests are
        included). It is not the graph thresholded at ``alpha``; see
        :func:`~causalts.cdnots.phase3_utils.build_pvalue_matrix` for the
        exceptions and for the smallest p-value instead. Links that the
        CDNOTS+ lag refinement added or removed (``lag_refinements``) hold the
        p-value of their latest refinement test. ``NaN`` where nothing was
        tested, and always ``NaN`` outside :attr:`search_domain_mask`.
        Evidence for ranking, not a calibrated p-value.
    pvals : list
        Raw ``(effect, cause, condition_set, p_value)`` records.
    var_names : list[str]
        Original column names from the input DataFrame.
    num_lags : int
        Maximum lag used in the time embedding (the window is ``0..num_lags``).
    allowed_lags : list[int] | None
        Lags at which lagged edges between different variables were allowed
        (``allowed_lags=``); None when every lag was. Self-lags and lag 0 are
        not restricted by it.
    search_domain_mask : np.ndarray of bool, shape like ``cg_tig``
        Cells the run could have put an edge in; False where ``allowed_lags``,
        other knowledge or time order excluded the cell before any test.
    include_C : bool
        Whether the time-index node C was included.
    alpha : float
        Significance level used for skeleton CI tests.
    priority : int
        Collider conflict resolution strategy (0–4).
    stable : bool
        Whether stable skeleton discovery was used.
    lag_verify_stats : dict | None
        Stats from the multi-lag redundancy pass, or None if not run.
    cpdag_superseded : bool
        Set when a later stage edited :attr:`cg_tig` without updating
        :attr:`graph`.
        :meth:`to_binary`, :meth:`to_marks` and :meth:`plot` then render from
        ``cg_tig`` via the base reconstruction instead of the stale CPDAG.
    cpdag_removed : numpy.ndarray of bool or None
        Cells a filter (:meth:`tetrad_filter`, :meth:`pds_filter`) removed.
        Rendering stays on the CPDAG with these cells cleared, so its ``o-o``
        pairs that no filter touched are kept.
    lag0_orientations : list[dict] | None
        CDNOTS+ ``lag0_orient`` decisions, one per undirected lag-0 pair
        between non-discrete, non-C variables (pairs touching those get no
        record):
        ``cause`` / ``effect`` (lag-0 indices) and ``cause_name`` /
        ``effect_name``, ``agreement``, ``normality_p``, ``oriented``. None
        when the step did not run.
    lag_refinements : list[dict] | None
        CDNOTS+ ``addback_alpha`` / ``veto_alpha`` net changes to lagged
        links: ``cause`` / ``effect`` (indices), ``cause_name`` /
        ``effect_name``, ``lag``, ``action`` (``"added"`` or ``"removed"``)
        and ``p`` (its latest refinement p-value). None when the step did
        not run. Only changes the finished graph shows are listed.
    ancestral_violations : dict | None
        Path constraints (``CausalKnowledge``) the result does not
        satisfy. ``"required"``: ``(ancestor, descendant)`` variable names.
        ``"forbidden"``: one ``(ancestor, descendant)`` pair per lag copy
        that still reaches the descendant, with lag-labelled names, e.g.
        ``("A(t-1)", "X")`` (``"A"`` for lag 0, ``"C0"`` for a C column),
        so one constraint can give several entries. ``"ignored"``:
        ``(kind, ancestor, descendant)`` constraints naming unknown
        variables. A warning is raised when any is unsatisfied. None without
        path constraints.
    knowledge_unsupported : list[dict] | None
        ``require_edge(..., quantifier="any")`` groups kept only because the prior
        asserts them: every lag copy failed a skeleton test, so the copy with
        the smallest max p-value was kept (also warned). Keys ``cause``,
        ``effect``, ``lags``, ``kept_lags``, ``max_pvalue`` (as in
        ``CedarResult``). None for results built before the field.
    knowledge_dropped : list[tuple] | None
        Lag-0 adjacencies the data kept but the knowledge removed, with their
        lag copies: one direction is forbidden and the other would close a
        directed cycle or complete a forbidden-ancestor path, so no
        orientation is allowed. Each ``(cause, effect, 0, reason)``, the
        refused allowed direction (also warned).
        None for results built before the field.
    knowledge_plan : ConstraintPlan | None
        The compiled ``knowledge`` constraints the run enforced (see
        :meth:`CausalKnowledge.compile`); None without ``knowledge``.
    c_condition_active : bool | None
        CDNOTS+ ``c_condition``: whether tests between observed variables
        were conditioned on C everywhere (always for ``"always"``; for
        ``"auto"``, whether the trend gate fired). None for CDNOTS and for
        results pickled before the field.
    c_gate_pvalue : float | None
        For ``c_condition="auto"``, the trend gate's smallest per-variable
        HAC p-value (it fires below ``c_gate_alpha / d``); None otherwise.
    """

    #: The skeleton search tests every cell of the window. A raw
    #: ``background_knowledge`` is knowledge (what ``knowledge=`` compiles to),
    #: not a search limit, so the cells it forbids count as searched, as
    #: knowledge-forbidden cells do for every engine.
    searches_full_window = True

    @property
    def untestable_mask(self):
        """Adjacencies kept because a CI query on them was untestable.

        ``result.untested_queries`` lists window-node queries ``(X, Y, Z,
        reason)``; an untestable query keeps its adjacency, so a pair counts
        here only while it is still adjacent (another test may have removed
        it, which decides it). ``None`` when there are none.
        """
        queries = getattr(self, "untested_queries", None) or []
        if not queries:
            return None
        from .ancestral import count_c_cols

        d = len(self.var_names)
        n_per = d + count_c_cols(self.include_C, self.num_c_cols)
        marks = np.asarray(self.to_marks()).astype(str)
        mask = np.zeros(np.shape(self.cg_tig), dtype=bool)
        for x, y, _z, _reason in queries:
            if not isinstance(x, (int, np.integer)) or not isinstance(
                y, (int, np.integer)
            ):
                continue
            (sx, vx), (sy, vy) = divmod(int(x), n_per), divmod(int(y), n_per)
            if vx >= d or vy >= d:
                continue  # a C node
            if sx < sy:
                (sx, vx), (sy, vy) = (sy, vy), (sx, vx)  # x is the earlier node
            s = sx - sy
            if s >= mask.shape[2]:
                continue
            if s == 0:
                if marks[vx, vy, 0] or marks[vy, vx, 0]:
                    mask[vx, vy, 0] = mask[vy, vx, 0] = True
            elif marks[vx, vy, s]:
                mask[vx, vy, s] = True
        return mask if mask.any() else None

    cpdag_superseded = False
    cpdag_removed = None  # cells a filter removed from the CPDAG rendering
    lag0_orientations = None  # also for results pickled before the field
    lag_refinements = None  # likewise
    ancestral_violations = None  # likewise
    knowledge_unsupported = None  # likewise
    knowledge_plan = None  # likewise
    knowledge_dropped = None  # likewise
    c_condition_active = None  # likewise
    c_gate_pvalue = None  # likewise

    def __init__(
        self,
        graph,
        cg_tig: np.ndarray,
        pvalue_matrix,
        pvals: list,
        var_names: list,
        num_lags: int,
        include_C: bool,
        alpha: float,
        priority: int,
        stable: bool,
        lag_verify_stats,
        df,
        num_c_cols: int = 1,
        c_node_names=None,
        undirected_policy: str = "bidirected",
        lag0_orientations=None,
    ):
        self.graph = graph
        self.cg_tig = cg_tig
        self.pvalue_matrix = pvalue_matrix
        self.pvals = pvals
        self.var_names = var_names
        self.num_lags = num_lags
        self.include_C = include_C
        self.alpha = alpha
        self.priority = priority
        self.stable = stable
        self.lag_verify_stats = lag_verify_stats
        self._df = df
        self.num_c_cols = num_c_cols
        self.c_node_names = c_node_names
        self.undirected_policy = undirected_policy
        self.lag0_orientations = lag0_orientations
        self._scm_cache = {}
        self.searched_mask = cdnots_structural_domain(np.shape(cg_tig), len(var_names))

    def __setstate__(self, state):
        # A result pickled from an older gapped lag_list run holds a
        # slot-indexed graph that every consumer would read as real lags.
        from .ancestral import refuse_slot_indexed

        attrs = state[0] if isinstance(state, tuple) else state
        if isinstance(attrs, dict):
            refuse_slot_indexed(attrs, "this pickled CdnotsResult")
            attrs = {k: v for k, v in attrs.items() if k != "lag_list"}
            self.__dict__.update(attrs)
        if isinstance(state, tuple) and state[1]:
            for k, v in state[1].items():
                setattr(self, k, v)
        if "searched_mask" not in self.__dict__ and hasattr(self, "cg_tig"):
            # Saved before results recorded their structural domain (C cells
            # included): rebuild it, and bring the p-values to the NaN
            # contract a fresh result has.
            names = getattr(self, "var_names", None) or []
            self.searched_mask = cdnots_structural_domain(
                np.shape(self.cg_tig), len(names)
            )
            self._mask_pvalues_outside_domain()

    # ------------------------------------------------------------------
    # CPDAG rendering
    # ------------------------------------------------------------------

    def to_binary(self, undirected=None, conflict=None):
        """Render the discovered CPDAG as a binary ``[cause, effect, lag]`` array.

        Called with no arguments this returns :attr:`cg_tig` unchanged --
        whatever the engine produced, bit for bit. Pass a policy to re-render
        from :attr:`graph`, which carries the full CPDAG including the
        ``o-o`` marks that :attr:`cg_tig` may have discarded.

        Parameters
        ----------
        undirected : {"bidirected", "drop"}, optional
            How to render an unoriented contemporaneous edge. ``"bidirected"``
            writes symmetric 1s (adjacency preserved, 1 TP + 1 FP against a
            directed ground truth); ``"drop"`` zeroes both cells (1 FN).
            Both cost ``SHD = 1``.
        conflict : {"drop", "bidirected"}, optional
            How to render a conflicting (``x-x``) contemporaneous edge.
            Defaults to ``"drop"``.

        Returns
        -------
        numpy.ndarray
            ``int8``, shape ``(d, d, max_lag+1)``. For the lossless view use
            :meth:`to_marks`.

        Notes
        -----
        The engines disagree on the default and that is deliberate:
        ``run_cdnots`` keeps ``o-o``, ``run_cdnots_plus`` drops it. The policy
        this result was built with is recorded on
        :attr:`undirected_policy`, so ``to_binary(undirected=r.undirected_policy)``
        reproduces ``cg_tig``.

        Examples
        --------
        >>> import numpy as np
        >>> import pandas as pd
        >>> from causalts import run_cdnots_plus
        >>> from causalts.ci_tests import ParCorr
        >>> rng = np.random.default_rng(0)
        >>> x = rng.standard_normal((300, 3))
        >>> x[1:, 1] += 0.6 * x[:-1, 0]
        >>> df = pd.DataFrame(x, columns=["X0", "X1", "X2"])
        >>> res = run_cdnots_plus(df, ParCorr(df.values), num_lags=2, include_C=False)
        >>> G = res.to_binary(undirected="bidirected")
        >>> G.shape
        (3, 3, 3)
        """
        if undirected is None and conflict is None:
            return self.cg_tig
        if self.cpdag_superseded:
            return CausalResult.to_binary(self, undirected, conflict)

        from .phase3_utils import cdnots_to_tigramite_graph

        return self._clear_removed(
            cdnots_to_tigramite_graph(
                self.graph,
                num_lags=self.num_lags,
                include_C=self.include_C,
                num_c_cols=self.num_c_cols,
                # getattr: results pickled before undirected_policy existed.
                undirected=(
                    undirected
                    if undirected is not None
                    else getattr(self, "undirected_policy", "bidirected")
                ),
                conflict=conflict if conflict is not None else "drop",
            )
        )

    def _clear_removed(self, rendered, marks=False):
        """Clear the cells a filter removed from a CPDAG rendering."""
        removed = self.cpdag_removed
        if removed is None:
            return rendered
        out = np.array(rendered, copy=True)
        now = np.asarray(self.cg_tig).astype(bool)
        for i, j, k in zip(*np.nonzero(removed)):
            if marks and k == 0:
                # Marks describe one lag-0 adjacency from both ends: clear it
                # only once neither direction survives. A filter dropping one
                # direction of an o-o pair is not orientation evidence, so the
                # pair stays unoriented rather than turning into an arrow.
                if not now[i, j, 0] and not now[j, i, 0]:
                    out[i, j, 0] = out[j, i, 0] = ""
                continue
            out[i, j, k] = "" if marks else 0
        return out

    def to_marks(self):
        """Render the discovered CPDAG **losslessly** as tigramite edge marks.

        Same ``[cause, effect, lag]`` layout as :meth:`to_binary`, but dtype
        ``<U3`` carrying ``"-->"``, ``"<--"``, ``"o-o"``, ``"x-x"`` or ``""``
        instead of 0/1 -- so an unoriented contemporaneous edge survives as
        itself rather than being forced into a binary cell.

        This is the view that makes CDNOTS output comparable to tigramite's
        ``run_pcmciplus`` mark for mark.

        Returns
        -------
        numpy.ndarray
            ``<U3``, shape ``(d, d, max_lag+1)``. Cannot be passed to
            :func:`~causalts.utils.helpers.evaluate_graph` -- use
            :meth:`to_binary` for scoring. It *can* be passed straight to
            plotting, or reached via ``result.plot(undirected="keep")``.
        """
        if self.cpdag_superseded:
            return CausalResult.to_marks(self)
        from .phase3_utils import cdnots_to_tigramite_marks

        return self._clear_removed(
            cdnots_to_tigramite_marks(
                self.graph,
                num_lags=self.num_lags,
                include_C=self.include_C,
                num_c_cols=self.num_c_cols,
            ),
            marks=True,
        )

    def explain_edge(self, source, target, lag=None):
        """Why ``source(t-lag) -> target(t)`` is in or out of the graph.

        Reads what discovery recorded; nothing is re-tested.

        Parameters
        ----------
        source, target : str or int
            Names or indices into :attr:`var_names` (the C nodes by their labels, e.g. ``"C"``).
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
            (the step that set the direction: time order, C node, knowledge, collider with its third variable and separating set, Meek rule, C-node rule, LiNGAM, or why it stayed unoriented).
            A list of them (one per lag) when ``lag`` is None.
        Notes
        -----
        The p-values of the skeleton tests are kept only with
        ``return_pvals=True``; without them a removed edge is explained by its
        recorded separating set. With ``skeleton_early_stop=True`` the test
        records are incomplete. Results built before this method existed carry
        no stage record and get a partial explanation.

        Examples
        --------
        >>> print(result.explain_edge("X", "Y", lag=1))  # doctest: +SKIP
        """
        from ..explain import explain_cdnots

        return explain_cdnots(self, source, target, lag)

    # ------------------------------------------------------------------
    # Background knowledge
    # ------------------------------------------------------------------

    def make_knowledge(
        self,
        forbidden_edges=None,
        required_edges=None,
        required_ancestors=None,
        forbidden_ancestors=None,
    ):
        """Build an :class:`~causalts.cdnots.ancestral.CausalKnowledge` object.

        Accepts edge constraints (enforced during skeleton discovery) and
        path constraints (enforced during orientation).

        Parameters
        ----------
        forbidden_edges, required_edges : list of (cause, effect, cause_lag, effect_lag)
            Direct edge constraints — same format as :meth:`make_background_knowledge`.
        required_ancestors : list of (ancestor, descendant)
            Pairs where a directed path must exist.
        forbidden_ancestors : list of (ancestor, descendant)
            Pairs where no directed path may exist.

        Returns
        -------
        CausalKnowledge
        """
        from .ancestral import CausalKnowledge

        ak = CausalKnowledge()
        for e in forbidden_edges or []:
            ak._add_legacy_edge(False, *e)
        for e in required_edges or []:
            ak._add_legacy_edge(True, *e)
        for a, d in required_ancestors or []:
            ak.add_required_ancestor(a, d)
        for a, d in forbidden_ancestors or []:
            ak.add_forbidden_ancestor(a, d)
        return ak

    def make_background_knowledge(self, forbidden=None, required=None):
        """Build a BackgroundKnowledge object using this result's graph settings.

        Equivalent to calling :func:`make_background_knowledge` with
        ``var_names``, ``num_lags``, and ``include_C`` taken from this result.

        Parameters
        ----------
        forbidden : list of (cause, effect, cause_lag, effect_lag), optional
            Edges to forbid.  Each element is a tuple of two variable names
            and two non-negative lag integers.
        required : list of (cause, effect, cause_lag, effect_lag), optional
            Edges to require.

        Returns
        -------
        BackgroundKnowledge
        """
        from .phase3_utils import make_background_knowledge as _mk

        return _mk(
            var_names=self.var_names,
            num_lags=self.num_lags,
            include_C=self.include_C,
            forbidden=forbidden,
            required=required,
            num_c_cols=self.num_c_cols,
        )

    # ------------------------------------------------------------------
    # Plotting (override to handle C-node)
    # ------------------------------------------------------------------

    def plot(self, var_names=None, exclude_C=False, undirected=None, **kwargs):
        """Plot the discovered causal graph.

        Parameters
        ----------
        var_names : list[str] | None
            Override variable names shown on the plot.
        exclude_C : bool
            Strip the C node(s) from the plot. Otherwise they are filled with
            the theme's ``c_node`` colour, unless ``special_nodes`` or
            ``val_matrix`` is given.
        undirected : {"keep", "bidirected", "drop"} | None
            How to render unoriented contemporaneous (``o-o``) edges. Left
            unset the plot shows ``cg_tig`` exactly as the engine produced it
            -- which for :func:`run_cdnots_plus` means o-o edges are already
            gone. ``"keep"`` draws them as genuine ``o-o`` marks via
            :meth:`to_marks`; the other two re-render the binary graph via
            :meth:`to_binary`.
        """
        from ..plotting._core import plot_graph as _plot_graph

        if undirected is None:
            # Where cg_tig is only the directed part,
            # drawing it would hide the unresolved pairs.
            graph = self.cg_tig if self.graph_marks is None else self.to_marks()
        elif undirected == "keep":
            graph = self.to_marks()
        else:
            graph = self.to_binary(undirected=undirected)
        names = _resolve_var_names(var_names, getattr(self, "var_names", None))

        # Read the C rows off the graph itself: a superseding stage may write a
        # cg_tig over the caller's variables only (pds_filter) or
        # keep the C rows (tetrad_filter), and the flag cannot tell which.
        n_c = graph.shape[0] - len(self.var_names)
        if self.include_C and n_c > 0:
            if exclude_C:
                graph = graph[: -self.num_c_cols, : -self.num_c_cols, :]
            elif names is not None and len(names) < graph.shape[0]:
                # Label the C rows unless the caller's names already cover them.
                if self.c_node_names is not None:
                    names = names + list(self.c_node_names)
                elif self.num_c_cols == 1:
                    names = names + ["C"]
                else:
                    names = names + [f"C{i + 1}" for i in range(self.num_c_cols)]
            if not exclude_C:
                _fill_c_nodes(kwargs, graph.shape[0], n_c, names)

        return _plot_graph(graph=graph, var_names=names, **kwargs)

    def plot_pvalues(self, graph_true, **kwargs):
        """Plot p-value distribution against a ground-truth graph.

        Needs the skeleton p-values, which discovery stores only with
        ``return_pvals=True``. With ``include_C=True`` the stored matrix also
        has the C row(s) and column(s), so ``graph_true`` must cover them too
        (pad it with zeros).
        """
        from ..plotting.compare import plot_pvalue_distribution as _plot_pval
        from .ancestral import count_c_cols

        pm = self.pvalue_matrix
        if pm is None:
            raise ValueError(
                "this result holds no p-values; run discovery with "
                "return_pvals=True to use plot_pvalues"
            )
        n_c = count_c_cols(self.include_C, self.num_c_cols)
        d_obs = np.shape(pm)[0] - n_c
        g_shape = np.shape(graph_true)
        if n_c and d_obs > 1 and len(g_shape) == 3 and g_shape[:2] == (d_obs, d_obs):
            raise ValueError(
                f"pvalue_matrix has shape {np.shape(pm)}: the {d_obs} variables "
                f"followed by {n_c} C row(s), but graph_true has shape {g_shape}. "
                f"Pad graph_true with zeros for C, e.g. np.pad(graph_true, "
                f"((0, {n_c}), (0, {n_c}), (0, 0)))"
            )
        return _plot_pval(pm, graph_true, **kwargs)

    # ------------------------------------------------------------------
    # DoWhy bridge (override to handle C-node exclusion)
    # ------------------------------------------------------------------

    def _bridge(self):
        from ..effects.wrap import wrap_graph

        g = self.cg_tig
        if self.include_C:
            n = len(self.var_names)
            g = g[:n, :n, :]
        return wrap_graph(g, self._df, self.var_names)

    def _c_preset(self):
        """The ``make_c_array`` preset discovery built C from, or ``None``.

        CDNOTS records preset labels in ``c_node_names`` only when it built C
        from a preset; a custom ``c_array`` leaves them ``None``. So the labels
        identify the preset here (they do not for CEDAR, which labels a custom
        ``c_array`` like a preset).
        """
        from .phase3_utils import _C_PRESET_LABELS

        if self.c_node_names is None:
            return None
        for preset, labels in _C_PRESET_LABELS.items():
            if list(labels) == list(self.c_node_names):
                return preset
        return None

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------

    def __repr__(self):
        d = len(self.var_names)
        edges = int((self.cg_tig == 1).sum())
        return (
            f"CdnotsResult(vars={d}, num_lags={self.num_lags}, edges={edges},"
            f" alpha={self.alpha}, include_C={self.include_C})"
        )
