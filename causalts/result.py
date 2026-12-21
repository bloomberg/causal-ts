# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import functools
import numbers
import warnings

import numpy as np


def unresolved_marks(marks, names, present=None) -> list[dict]:
    """Every adjacency ``marks`` leaves without a direction, once each.

    ``{"a", "b", "lag", "mark"}`` per adjacency; a lag-0 one is listed from its
    first end only. With ``present`` (a binary ``[cause, effect, lag]`` graph,
    such as a tigramite ``cg_tig``), only the adjacencies it does not hold are listed:
    a PAG's ``o->`` rendered as the arrow is left out, an ``o-o``, ``x-x`` or
    ``<->`` (an adjacency a latent common cause explains, no direct edge
    either way) is listed, and so is a mark an edit relaxed while the binary
    graph kept nothing there.
    """
    marks = np.asarray(marks)
    g = None if present is None else np.asarray(present).astype(bool)
    out = []
    for i, j, k in zip(*np.nonzero(~np.isin(marks, ["", "-->", "<--"]))):
        if k == 0 and i > j:
            continue
        if g is not None and i < g.shape[0] and j < g.shape[1] and k < g.shape[2]:
            if g[i, j, k] or (k == 0 and g[j, i, 0]):
                continue
        out.append(
            {"a": names[i], "b": names[j], "lag": int(k), "mark": str(marks[i, j, k])}
        )
    return out


def _numeric_graph(graph):
    """An object array whose entries are all numbers (or bools) as a float
    array (complex if any entry is); any other array as is."""
    graph = np.asarray(graph)
    if graph.dtype.kind != "O" or graph.size == 0:
        return graph
    vals = graph.ravel().tolist()
    if not all(isinstance(v, (numbers.Number, np.bool_)) for v in vals):
        return graph
    if any(not isinstance(v, (numbers.Real, np.bool_)) for v in vals):
        return graph.astype(complex)
    return graph.astype(float)


def edge_cells(graph):
    """A numeric ``[cause, effect, lag]`` graph as edges: its finite, nonzero
    cells. A plugin's ``cg_tig`` may hold weights, or NaN for an undefined
    cell, which is not an edge. An object array of numbers counts as numeric;
    other dtypes (marks, bool) pass through."""
    graph = _numeric_graph(graph)
    if graph.dtype.kind not in "iufc":
        return graph
    return np.isfinite(graph) & (graph != 0)


def _binary_copy(cg_tig):
    """A copy of ``cg_tig`` holding only its :func:`edge_cells`: same dtype,
    or int for a numeric object or complex graph."""
    cells = edge_cells(cg_tig)
    dtype = np.asarray(cg_tig).dtype
    if dtype.kind == "c" or (dtype.kind == "O" and cells.dtype == bool):
        dtype = np.dtype(int)
    return np.array(cells, dtype=dtype)


def _fill_c_nodes(kwargs, n_nodes, n_c, names=None):
    """Give the last *n_c* of *n_nodes* graph nodes (the C nodes, which the
    algorithm adds) the theme's ``c_node`` fill, unless the caller set
    ``special_nodes`` or ``val_matrix``: plot_graph stops colouring nodes by
    value once ``special_nodes`` is set. Keys are the plotted *names* when
    they cover every node (plot_graph resolves keys as names first, so an
    index key could hit an integer-named variable), else indices."""
    if n_c <= 0 or kwargs.get("special_nodes") is not None:
        return
    if kwargs.get("val_matrix") is not None:
        return
    from .plotting._theme import theme_color

    fill = theme_color(None, "c_node")
    use_names = names is not None and len(names) == n_nodes
    kwargs["special_nodes"] = {
        (names[i] if use_names else i, 0): fill for i in range(n_nodes - n_c, n_nodes)
    }


def _resolve_var_names(var_names, fallback):
    """Return ``var_names`` as a list, falling back without truthiness checks.

    ``pd.Index`` and ``np.ndarray`` raise ``ValueError`` on ``bool(...)``, so
    ``var_names or fallback`` fails whenever a caller passes ``df.columns`` or
    an array.
    """
    if var_names is not None:
        names = list(var_names)
        if len(names) > 0:
            return names
    if fallback is None:
        return None
    return list(fallback)


class CausalResult:
    """Base result object for all causal discovery algorithms.

    Subclasses must set at minimum:

    * ``cg_tig`` — np.ndarray of shape ``(d, d, max_lag+1)``
    * ``var_names`` — list of variable name strings
    * ``_df`` — the original input DataFrame (used by the DoWhy bridge)

    All plotting and DoWhy bridge methods are inherited automatically.
    """

    cg_tig: np.ndarray
    var_names: list[str]
    #: The producer (``"cdnots"``, ``"cdnots+"``, ``"grace"``, ``"reap"``, ...)
    #: where the result class is shared between algorithms; ``None`` if unset.
    algorithm = None

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        # Ensure every concrete subclass has _scm_cache as an instance dict,
        # not shared at the class level. Subclasses set self._scm_cache = {}
        # in their own __init__; this guard catches any that forget.
        original_init = cls.__init__

        # wraps keeps the constructor's signature and docstring visible to
        # inspect.signature, help() and Sphinx.
        @functools.wraps(original_init)
        def _patched_init(self, *args, **kw):
            original_init(self, *args, **kw)
            if not hasattr(self, "_scm_cache"):
                self._scm_cache = {}

        cls.__init__ = _patched_init

    # ------------------------------------------------------------------
    # Plotting
    # ------------------------------------------------------------------

    def plot(self, var_names=None, undirected=None, **kwargs):
        """Draw the discovered graph.

        Parameters
        ----------
        var_names : list of str, optional
            Node labels passed to :func:`~causalts.plotting.plot_graph`;
            default the result's ``var_names``.
        undirected : {"keep", "bidirected", "drop"}, optional
            How to render unoriented contemporaneous (``o-o``) edges. Left
            unset the plot uses the edges of ``cg_tig`` (its finite, nonzero cells),
            or the marks when :attr:`graph_marks` holds the full graph.
            ``"keep"`` draws the marks of :meth:`to_marks`, available on every
            result: results that carry a CPDAG (CDNOTS / CDNOTS+) read it
            directly and tell ``o-o`` from ``x-x``; the others draw a symmetric
            lag-0 pair of ``cg_tig`` as ``o-o``. ``"bidirected"`` and
            ``"drop"`` re-render the binary graph (see :meth:`to_binary`).
        **kwargs
            Passed to :func:`~causalts.plotting.plot_graph`. C nodes, which
            the algorithm adds, are filled with the theme's ``c_node`` colour
            unless ``special_nodes`` or ``val_matrix`` is given (plot_graph
            stops colouring nodes by value once ``special_nodes`` is set).
        """
        from .plotting._core import plot_graph

        if undirected is None:
            # Where cg_tig is only the directed part, drawing it would hide
            # the unresolved pairs.
            graph = (
                edge_cells(self.cg_tig) if self.graph_marks is None else self.to_marks()
            )
        elif undirected == "keep":
            graph = self.to_marks()
        else:
            graph = self.to_binary(undirected=undirected)
        n_obs = len(_resolve_var_names(None, getattr(self, "var_names", None)) or [])
        if n_obs:
            _fill_c_nodes(kwargs, graph.shape[0], graph.shape[0] - n_obs)

        return plot_graph(
            graph=graph,
            var_names=_resolve_var_names(var_names, getattr(self, "var_names", None)),
            **kwargs,
        )

    def report(
        self,
        path,
        df=None,
        title=None,
        settings=None,
        interactive=False,
        preview=False,
    ):
        """Write a one-file HTML report of this result.

        The file is self-contained (figures embedded as base64 PNG, no
        external CSS and, by default, no JavaScript): run settings, the
        data-health facts of :func:`~causalts.inspection.inspect_df` when
        ``df`` is given, the graph figure from :meth:`plot`, an edge table
        (source, target, lag, mark, p-value) read from :meth:`to_marks`, and a
        p-value histogram when the result holds p-values (``pvalue_matrix``,
        tigramite's ``p_matrix`` or REAP's ``edge_pvalue``).

        Parameters
        ----------
        path : str or path-like
            Output file (overwritten).
        df : pandas.DataFrame, optional
            The data the run used, for the data summary (index span and
            ``describe()`` per numeric column, aggregates only) and the
            data-health section.
        title : str, optional
            Page title (default ``"Causal discovery report"``).
        settings : dict, optional
            Run settings to show, overriding what the result records. Results
            do not all record their CI test, C preset or runtime; pass them
            here (e.g. ``{"ci_test": "parcorr", "runtime_seconds": 12.3}``)
            or they show as ``not recorded``.
        interactive : bool, str or path-like, default False
            Also embed the :meth:`plot_interactive` viewer of this result
            below the static figure. ``True`` or ``"offline"`` inline
            Cytoscape.js, so the report stays one file that opens without a
            network (the pinned build is downloaded once and cached; a
            :class:`RuntimeError` says how to pass a local copy when that
            fails); ``"cdn"`` loads it from the pinned CDN build when the
            page is opened; a path to a local ``cytoscape.min.js`` inlines
            that file. See :func:`causalts.report.write_report`.
        preview : bool, default False
            With ``df``, also show its first and last 5 rows as pandas
            prints them. Off by default, since it puts raw values in the file.

        Returns
        -------
        str
            ``path`` as a string.

        See Also
        --------
        causalts.report.write_report
        """
        from .report import _pvalue_source, _report_settings, _viewer_js, write_report

        js = _viewer_js(interactive)  # fail before drawing anything
        marks, names, c_idx = self._report_graph()
        pv, _ = _pvalue_source(self)
        found, line = _report_settings(self, settings)

        viewer = None
        if js is not None:
            try:
                viewer = self.plot_interactive(var_names=names, title=title)
            except Exception:
                viewer = None  # write_report builds one from the table's graph
        return write_report(
            path,
            marks,
            names,
            pvalue_matrix=pv,
            settings=found,
            df=df,
            title=title,
            figure=self._report_figure(names),
            alpha=line,
            c_nodes=sorted(c_idx),
            interactive=js if js is not None else False,
            viewer=viewer,
            preview=preview,
        )

    def _report_graph(self):
        """``(marks, names, c_idx)`` as :meth:`report` shows them: read as
        :meth:`plot_interactive` reads the result."""
        from .plotting.interactive import _from_result

        marks, names, c_idx, _ = _from_result(self)
        return marks, names, c_idx

    def _report_figure(self, names=None):
        """The report's graph figure: :meth:`plot` of the marks of
        :meth:`to_marks` (``undirected="keep"``), labelled with ``names``;
        ``None`` if it cannot be drawn (the report then draws the marks)."""
        # The resolved names, so a renamed C node matches the table.
        kw = {"var_names": list(names)} if names else {}
        try:
            drawn = self.plot(undirected="keep", **kw)  # same marks as the table
        except Exception:
            # No retry without undirected="keep": CDNOTS+'s cg_tig would drop
            # the o-o pairs the table lists.
            return None
        return drawn[0] if isinstance(drawn, tuple) else drawn

    def plot_interactive(self, **kwargs):
        """Interactive view of the discovered graph (HTML / notebook widget).

        Passes :meth:`to_marks`, the variable names, the C nodes, the lag list
        and every per-edge statistic the result holds (``val_matrix``,
        ``pvalue_matrix``, ``gate_values``, ...) to
        :func:`~causalts.plotting.interactive.plot_interactive`; ``kwargs``
        (``mode``, ``edge_stats``, ``include_c``, ``filename``, ...) go there
        too. Add bootstrap persistence with
        ``edge_stats={"persistence": boot["persistence"]}``.

        Returns
        -------
        InteractiveGraph
            Renders inline in Jupyter; ``.save(path)`` writes one HTML file.
        """
        from .plotting.interactive import plot_interactive

        return plot_interactive(self, **kwargs)

    # ------------------------------------------------------------------
    # CPDAG rendering (overridden where a CPDAG is available)
    # ------------------------------------------------------------------

    def to_binary(self, undirected=None, conflict=None):
        """Binary ``[cause, effect, lag]`` rendering of the discovered graph.

        With no arguments this returns :attr:`cg_tig` unchanged (a plugin's
        weights or NaN cells included). With a policy the result holds only the
        edges (finite, nonzero cells, see :func:`edge_cells`) as 0/1. With a
        policy, the base implementation applies it to whatever symmetric lag-0
        pairs are present in :attr:`cg_tig` -- all it can see, since a binary
        array is the only record these engines keep.

        :class:`~causalts.cdnots.result.CdnotsResult` overrides this with a
        re-render off the stored CPDAG, which is strictly richer: it can
        recover ``o-o`` edges that ``cg_tig`` already discarded.

        Parameters
        ----------
        undirected : {"bidirected", "drop"}, optional
            How to render a symmetric lag-0 pair. Defaults to leaving it in
            place.
        conflict : {"drop", "bidirected"}, optional
            How to render a conflicting ``x-x`` pair. With :attr:`graph_marks`
            set it defaults to ``undirected``, so every unresolved pair is
            rendered alike unless asked otherwise. Without it, ``cg_tig``
            records ``x-x`` and ``o-o`` identically, as symmetric 1s, so the
            value is only validated (a typo still surfaces).
        """
        if undirected is None and conflict is None:
            return self.cg_tig
        import numpy as np

        undirected = undirected or "bidirected"
        if undirected not in ("bidirected", "drop"):
            raise ValueError(
                f"undirected must be 'bidirected' or 'drop', got {undirected!r}"
            )
        if conflict is not None and conflict not in ("drop", "bidirected"):
            raise ValueError(
                f"conflict must be 'drop' or 'bidirected', got {conflict!r}"
            )
        stored = getattr(self, "graph_marks", None)
        if stored is not None:
            # The marks are the full graph; cg_tig holds only its directed
            # edges, so render the unresolved lag-0 pairs (o-o, x-x) from the
            # marks and take every other cell from cg_tig. A PAG's o-> (a
            # relaxed <->, say) is not a directed edge cg_tig holds, and must
            # not come back as one here.
            from .tigramite_discovery import tigramite_graph_to_binary

            marks = np.asarray(stored)
            rendered = tigramite_graph_to_binary(
                marks, undirected=undirected, conflict=conflict or undirected
            )
            out = _binary_copy(self.cg_tig)
            pair = np.isin(marks[:, :, 0], ("o-o", "x-x"))
            out[:, :, 0][pair] = np.asarray(rendered)[:, :, 0][pair]
            return out
        cg = _binary_copy(self.cg_tig)
        if undirected == "drop":
            g0 = cg[:, :, 0].astype(bool)
            sym = g0 & g0.T
            cg[:, :, 0][sym] = 0
        return cg

    def to_marks(self):
        """Tigramite edge-mark (``<U3``) rendering of the discovered graph.

        A DAG is a CPDAG with nothing left unoriented, so this is well defined
        for every result type -- it is a *string format* of the graph, not an
        ambiguity report. Reads :attr:`cg_tig`:

        - one-way at lag 0        -> ``"-->"`` / ``"<--"``
        - symmetric at lag 0      -> ``"o-o"``
        - present at lag >= 1     -> ``"-->"`` (time-ordered, never mirrored)

        This is the same reconstruction :func:`~causalts.plotting._core.plot_graph`
        already applies to any binary graph, so plots and marks agree.

        :class:`~causalts.cdnots.result.CdnotsResult` overrides this to read
        the stored CPDAG directly, which is lossless rather than
        reconstructed: it distinguishes ``o-o`` from ``x-x`` and survives
        ``cg_tig`` having dropped the unoriented edges outright. For CEDAR,
        GRACE and LUCID -- all directed by construction -- the reconstruction
        is exact, and a symmetric lag-0 pair would indicate a conflict rather
        than genuine Markov equivalence.
        """
        import numpy as np

        stored = getattr(self, "graph_marks", None)
        if stored is not None:
            # Set where cg_tig holds only directed edges and the marks are the
            # full graph (tigramite PAGs): o-o and x-x live only here.
            return np.array(stored, copy=True)
        cg = edge_cells(self.cg_tig).astype(bool)
        marks = np.full(cg.shape, "", dtype="<U3")
        marks[cg] = "-->"
        g0 = cg[:, :, 0]
        sym = g0 & g0.T
        rev = g0.T & ~g0
        marks[:, :, 0][sym] = "o-o"
        marks[:, :, 0][rev] = "<--"
        return marks

    def to(self, fmt, **kwargs):
        """Convert the graph to another tool's format.

        ``fmt`` is one of ``"networkx"``, ``"tigramite"``, ``"causallearn"``,
        ``"dot"``, ``"graphml"``, ``"edges"`` or ``"json"``; ``kwargs`` go to
        the matching ``causalts.convert.to_<fmt>`` function. The C node(s)
        are left out unless ``include_c=True``. See :mod:`causalts.convert`
        for what each format keeps.

        Examples
        --------
        >>> result.to("edges")             # doctest: +SKIP
        >>> result.to("dot", include_c=True)  # doctest: +SKIP
        """
        from .convert import to_format

        return to_format(self, fmt, **kwargs)

    def check_knowledge(self, knowledge):
        """Audit the discovered graph against a :class:`CausalKnowledge`.

        Checks every constraint kind (``forbid_edge``, ``require_edge``,
        ``add_forbidden_edge`` / ``add_required_edge``, ``require_ancestor``,
        ``forbid_ancestor``) on any result, whether or not the algorithm
        enforced it. Nothing is changed or enforced. ``knowledge`` is compiled
        fresh against the result's observed names and its reconstructed search
        window; ``knowledge_plan``, the exact record of what the run
        received, is not read.

        The graph is read from :meth:`to_marks`: ``-->`` is an edge, an empty
        cell or an arrowhead at the cause is no edge, and an unoriented or
        conflicting link (``o-o``, ``x-x``, ``o->``, ...) leaves a constraint
        that turns on it ``unresolved``, whether it requires or forbids the
        edge. A constraint none of whose lags was searched is
        ``not_evaluated``. A cell in :attr:`untestable_mask` (its CI query
        could not run) is ``unresolved`` whatever its mark, even a kept
        ``-->`` on a forbidden edge; gate on ``.ok`` to catch it. Ancestors are directed paths in the summary graph
        (any lags, self-loops ignored). See :mod:`causalts.knowledge_check`.

        Returns
        -------
        KnowledgeCheck
            Lists ``satisfied``, ``violated``, ``unresolved`` and
            ``not_evaluated`` of :class:`~causalts.knowledge_check.ConstraintCheck`
            (the constraint as written, the offending lags, a reason), ``.ok``
            (every constraint satisfied) and ``.no_violations``.

        Raises
        ------
        ValueError
            If a constraint names a variable not in the result's names or
            one of its :attr:`internal_var_names` (Cedar's C nodes, which
            the knowledge never covers), the names are not unique, or the knowledge is malformed the way the
            algorithms reject it (a required edge backwards in time or at a
            lag-0 self-loop, a lag both required and forbidden, two
            ``quantifier="any"`` ranges for one pair, a required lag-0 cycle).
            A ``quantifier="any"`` range naming lag 0 also raises on a result
            whose lag 0 cannot satisfy it (PCMCI, a run with ``tau_min >= 1``,
            Cedar without ``include_lag0``), as those algorithms reject it. Also
            if ``result.searched_mask`` does not match the marks.

        Examples
        --------
        >>> import numpy as np
        >>> import pandas as pd
        >>> from causalts import CausalKnowledge, run_cdnots
        >>> from causalts.ci_tests import ParCorr
        >>> rng = np.random.default_rng(0)
        >>> x = rng.standard_normal((300, 2))
        >>> x[1:, 0] += 0.6 * x[:-1, 1]  # X1(t-1) -> X0(t)
        >>> df = pd.DataFrame(x, columns=["X0", "X1"])
        >>> result = run_cdnots(df, ParCorr(df.values), num_lags=2, include_C=False)
        >>> kn = CausalKnowledge().forbid_edge("X1", "X0", lags=[1])
        >>> result.check_knowledge(kn).violated
        [ConstraintCheck(constraint="forbid_edge('X1', 'X0', lags=[1])", ...)]
        """
        from .knowledge_check import check_knowledge

        return check_knowledge(self, knowledge)

    def explain_edge(self, source, target, lag=None):
        """Why an edge is in or out of the graph, and how it was oriented.

        Supported by :class:`~causalts.cdnots.result.CdnotsResult` (CDNOTS,
        CDNOTS+) and :class:`~causalts.cedar.result.CedarResult`; see
        :meth:`CdnotsResult.explain_edge`.

        Raises
        ------
        NotImplementedError
            For every other result type.
        """
        from .explain import SUPPORTED

        raise NotImplementedError(
            f"explain_edge is supported for {SUPPORTED}, not " f"{type(self).__name__}"
        )

    # ------------------------------------------------------------------
    # DoWhy bridge
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Latent-confounding corrections
    # ------------------------------------------------------------------

    def _max_lag(self):
        return int(self.cg_tig.shape[2] - 1)

    def _obs_slice(self):
        """``(graph, d, max_lag)`` restricted to observed variables.

        ``cg_tig`` carries extra C-node rows/columns when discovery ran with
        ``include_C=True``; the deconfounding layer works on observed variables only.
        """
        d = self._df.shape[1]
        max_lag = self._max_lag()
        return self.cg_tig[:d, :d, : max_lag + 1], d, max_lag

    def deconfound(self, **kwargs):
        """Apply LUCID to this already-discovered graph, returning a ``LucidResult``.

        Reuses this result's skeleton instead of re-running discovery: LUCID runs the
        same base engine on both branches, so the routing decision never changes what
        would be discovered, making reuse exact. Equivalent to
        ``run_lucid(df, max_lag, discovery=self)``.

        Compatibility is checked where the information is recorded -- a ``num_lags``
        mismatch raises, differing ``alpha``/``include_C`` warn. See
        :func:`~causalts.confounders.run_lucid`.
        """
        from .confounders.routed_deconf import run_lucid

        self._warn_if_seams("deconfound()")
        self._warn_if_unseen_pairs("deconfound()", kept=False)
        graph, _d, max_lag = self._obs_slice()
        out = run_lucid(self._df, max_lag, discovery=self, **kwargs)
        return out

    def tetrad_filter(self, threshold=0.25):
        """Drop lag-0 edges between variable pairs that share a latent factor.

        A fixed (non-adaptive) deconfounding strategy, in contrast to
        :meth:`deconfound`'s regime-adaptive routing. Returns a **new result of the
        same type** with the pruned graph, so it chains:
        ``res.tetrad_filter().deconfound()``.
        """
        from .utils.tetrad import apply_tetrad_lag0_filter

        self._warn_if_unseen_pairs("tetrad_filter()")
        pruned = apply_tetrad_lag0_filter(
            self.cg_tig, self._df, list(self._df.columns), threshold=threshold
        )
        return self._with_graph(pruned)

    def pds_filter(self, alpha=1e-10):
        """Prune edges that fail a post-double-selection test against observed controls.

        Returns a **new result of the same type**. Note this conditions on *observed*
        variables only -- it does not make an unobserved common cause observable.
        """
        from .confounders.routed_deconf import pds_filter as _pds

        self._warn_if_seams("pds_filter()")
        self._warn_if_unseen_pairs("pds_filter()")
        graph, d, max_lag = self._obs_slice()
        filtered = np.asarray(_pds(self._df, graph, max_lag, alpha=alpha))
        # The filter tests observed variables only. Write its verdicts back into
        # the full graph, so C-node cells it never tested are kept and the shape
        # is unchanged -- a cropped graph would read as a reshape, and a CDNOTS
        # result would stop rendering its CPDAG (dropping untouched o-o pairs).
        full = np.array(self.cg_tig, copy=True)
        full[:d, :d, : max_lag + 1] = filtered
        return self._with_graph(full)

    def _warn_if_unseen_pairs(self, what, kept=True):
        """Warn when the full graph has adjacencies ``cg_tig`` does not hold.

        With :attr:`graph_marks` set, ``cg_tig`` carries only the directed
        edges; ``what`` reads ``cg_tig``, so it never tests the unresolved
        pairs. ``kept``: whether its result carries them forward in the marks
        (the filters) or drops them (``deconfound()``, whose LUCID result has
        no marks).
        """
        if getattr(self, "graph_marks", None) is None:
            return
        unresolved = unresolved_marks(
            self.to_marks(), list(self.var_names), present=self.cg_tig
        )
        if unresolved:
            pairs = ", ".join(
                f"{u['a']} {u['mark']} {u['b']} (lag {u['lag']})"
                for u in unresolved[:5]
            )
            more = f" and {len(unresolved) - 5} more" if len(unresolved) > 5 else ""
            fate = (
                "are neither tested nor removed and stay in to_marks()"
                if kept
                else "are not tested and are absent from the returned result"
            )
            warnings.warn(
                f"{what} reads cg_tig, which holds only the directed edges: the "
                f"unresolved adjacencies {pairs}{more} {fate}.",
                UserWarning,
                stacklevel=3,
            )

    def _warn_if_seams(self, what, entity_id=None):
        """Warn when discovery ran on pooled blocks that ``what`` will join.

        Discovery shifted lags within ``block_id`` runs; the post-hoc methods
        re-embed ``_df`` as one series, so their lagged rows span the seams.
        With ``entity_id`` (panel effect estimation, whose lags never cross
        entities) no warning is needed when runs and entities coincide (each
        run is exactly one entity), so every seam is an entity boundary.
        """
        block_id = getattr(self, "block_id", None)
        if block_id is None or len(block_id) == 0:
            return
        from .utils._embedding import block_run_ids

        runs = block_run_ids(block_id)
        if entity_id is not None and len(entity_id) == len(runs):
            import pandas as pd

            # list(), not np.asarray: equal-length tuple labels would become
            # a 2-D array (as check_entity_id also avoids).
            ent = pd.factorize(pd.Series(list(entity_id), dtype=object))[0]
            # Silent only when runs and entities coincide: each run holds one
            # entity and each entity one run, so every discovery seam is an
            # entity boundary (which the panel embedding never lags across).
            runs_arr = np.asarray(runs)
            per_run = pd.Series(ent).groupby(runs_arr).nunique()
            per_entity = pd.Series(runs_arr).groupby(ent).nunique()
            if bool((per_run == 1).all()) and bool((per_entity == 1).all()):
                return
        if int(runs.max()) > 0:
            warnings.warn(
                f"{what} re-embeds the pooled data as one series and does not "
                f"honour block_id: its lagged rows span the block seams that "
                f"discovery kept apart. Run it on a single contiguous block.",
                UserWarning,
                stacklevel=3,
            )

    def _with_graph(self, graph):
        """Shallow copy of this result carrying a *filtered* graph.

        Assumes filter semantics, as from :meth:`tetrad_filter` and
        :meth:`pds_filter`: ``graph`` only removes cells. A lag-0 direction
        dropped from a symmetric pair is put back until both directions go,
        and the CPDAG bookkeeping records removals only. Do not use it to
        hand over an *oriented* graph: the orientation would be undone.
        """
        import copy

        new = copy.copy(self)
        new.cg_tig = np.asarray(graph)
        new._scm_cache = {}
        old, now = np.asarray(self.cg_tig), new.cg_tig
        if old.ndim == 3 and now.ndim == 3 and old.shape[2] == now.shape[2]:
            # A lag-0 pair present both ways is unresolved. A filter dropping
            # one direction is not orientation evidence, so keep both cells
            # until both directions are gone; otherwise the binary graph would
            # turn the pair into an arrow while its marks still read `o-o`.
            # Node counts may still differ (a caller passing an observed-only
            # slice of an include_C result), so compare on the variables both
            # graphs share.
            d0 = min(old.shape[0], now.shape[0])
            o0 = old[:d0, :d0, 0].astype(bool)
            n0 = now[:d0, :d0, 0].astype(bool)
            keep = o0 & o0.T & (n0 ^ n0.T)
            if keep.any():
                now = np.array(now, copy=True)
                now[:d0, :d0, 0][keep] = old[:d0, :d0, 0][keep]
                new.cg_tig = now
        if old.shape == np.shape(now):
            # Cells this and earlier filters removed (explain_edge reads it).
            removed = old.astype(bool) & ~np.asarray(now).astype(bool)
            prev = getattr(self, "filter_removed", None)
            new.filter_removed = (
                removed
                if prev is None or prev.shape != removed.shape
                else prev | removed
            )
        if hasattr(new, "cpdag_superseded"):
            # A CDNOTS result renders from its stored CPDAG, whose `o-o` pairs
            # CDNOTS+'s `cg_tig` drops. A filter only removes cells, so record
            # them and keep rendering from the CPDAG with those cells zeroed:
            # pairs the filter never touched survive. Anything else (an added
            # cell, a reshaped graph, an earlier supersession) cannot be laid
            # over the CPDAG, so rendering falls back to `cg_tig`.
            old_b, now_b = old.astype(bool), now.astype(bool)
            prev = getattr(self, "cpdag_removed", None)
            if (
                getattr(self, "cpdag_superseded", False)
                or old_b.shape != now_b.shape
                or (now_b & ~old_b).any()
            ):
                new.cpdag_superseded = True
                new.cpdag_removed = None
            else:
                removed = old_b & ~now_b
                new.cpdag_removed = removed if prev is None else (prev | removed)
        stored = getattr(self, "graph_marks", None)
        if stored is not None and old.ndim == 3 and now.ndim == 3:
            # The full graph's marks: a directed edge the filter removed goes
            # from them too (with its lag-0 mirror). Unresolved pairs are not
            # in cg_tig, so a filter cannot reach them. A reshaped graph (an
            # observed-only slice, say) gets marks of its own shape: the
            # shared cells carried over, any cell outside them read from it.
            src = np.asarray(stored)
            sh = tuple(min(a, b, c) for a, b, c in zip(src.shape, old.shape, now.shape))
            marks = np.full(now.shape, "", dtype="<U3")
            marks[now.astype(bool)] = "-->"
            if now.shape[2] and now.shape[0]:
                m0 = now[:, :, 0].astype(bool)
                marks[:, :, 0][m0.T & ~m0] = "<--"
            marks[: sh[0], : sh[1], : sh[2]] = src[: sh[0], : sh[1], : sh[2]]
            o_s = old[: sh[0], : sh[1], : sh[2]].astype(bool)
            n_s = now[: sh[0], : sh[1], : sh[2]].astype(bool)
            for i, j, k in zip(*np.nonzero(o_s & ~n_s)):
                if marks[i, j, k] == "-->":
                    marks[i, j, k] = ""
                    if k == 0 and marks[j, i, 0] == "<--":
                        marks[j, i, 0] = ""
            new.graph_marks = marks
        pag = getattr(self, "pag", None)
        if pag is not None:
            # Marks describe edges: wherever an edge's presence or direction
            # changed, re-render the mark from the new graph. Cells whose edges
            # did not change keep theirs -- a `<->` has no binary edge for a
            # filter to remove, so it is left alone.
            pag = np.array(pag, copy=True)
            d = min(pag.shape[0], now.shape[0])
            for i in range(d):
                for j in range(i + 1, d):
                    was = (bool(old[i, j, 0]), bool(old[j, i, 0]))
                    is_ = (bool(now[i, j, 0]), bool(now[j, i, 0]))
                    if was == is_:
                        continue
                    pag[i, j, 0], pag[j, i, 0] = {
                        (False, False): ("", ""),
                        (True, False): ("-->", "<--"),
                        (False, True): ("<--", "-->"),
                        (True, True): ("o-o", "o-o"),
                    }[is_]
            for k in range(1, min(pag.shape[2], now.shape[2])):
                for i in range(d):
                    for j in range(d):
                        if bool(old[i, j, k]) != bool(now[i, j, k]):
                            pag[i, j, k] = "-->" if now[i, j, k] else ""
            new.pag = pag
            if stored is not None:
                # A PAG result's full graph is its PAG: one record, not two.
                new.graph_marks = pag
        if getattr(new, "unresolved_adjacencies", None) is not None:
            new.unresolved_adjacencies = unresolved_marks(
                new.to_marks(), list(new.var_names), present=new.cg_tig
            )
        return new

    #: Which cells the algorithm's search domain held, before knowledge: a
    #: boolean array like :attr:`cg_tig`, ``searched_mask[cause, effect, lag]``
    #: true when its own settings (lag window, ``tau_min``, ``target_var``,
    #: raw ``link_assumptions``, C-node rows) let it consider that cell. A cell
    #: a test screened out counts as searched. ``None``: every cell of the
    #: window when :attr:`searches_full_window` is true, and nothing
    #: otherwise. Read by :meth:`check_knowledge`.
    searched_mask = None
    #: Whether :attr:`searched_mask` reflects only priors (knowledge,
    #: ``allowed_lags``, time order, settings). False when a data-driven stage
    #: chose it (GRACE / REAP's candidate skeleton): scoring a ground truth on
    #: it would leave out true edges the data pruned, so
    #: :attr:`search_domain_mask` leaves such a mask out.
    searched_mask_is_prior = True

    def _compiled_plan(self):
        """The run's :class:`~causalts.cdnots.ancestral.ConstraintPlan`
        (``knowledge_plan``, or ``info["knowledge_plan"]``), or None."""
        plan = getattr(self, "knowledge_plan", None)
        if plan is None:
            info = getattr(self, "info", None)
            if isinstance(info, dict):
                plan = info.get("knowledge_plan")
        return plan

    @property
    def allowed_lags(self):
        """The lags at which lagged edges between different variables were
        allowed (``allowed_lags=`` / ``CausalKnowledge.allowed_lags``), as a
        sorted list; None when every lag was allowed."""
        plan = CausalResult._compiled_plan(self)
        if plan is None:
            return None
        for src in plan.sources:
            if src.method == "allowed_lags":
                return list(src.raw)
        return None

    @property
    def search_domain_mask(self):
        """Which cells of :attr:`cg_tig` the run could have put an edge in.

        A boolean array like :attr:`cg_tig` (third axis = real lag):
        ``False`` where the cell was excluded before any test, by
        ``allowed_lags``, other knowledge (forbidden cells), time order (a
        lag-0 self-loop) or the algorithm's own settings
        (:attr:`searched_mask`). An empty cell outside the domain is a prior,
        not a finding of the data. Unlike :attr:`searched_mask`, knowledge
        narrows it. A data-driven :attr:`searched_mask` (GRACE / REAP's
        candidate skeleton, :attr:`searched_mask_is_prior` False) is not a
        prior, so it is left out; only those runs' settings apply (lag 0 when
        ``searches_lag0`` is False). Otherwise scoring on this mask would drop
        true edges the data pruned and flatter recall.

        It is orientation-level: a one-way lag-0 forbid makes that direction
        False even though the pair was tested. The NaN p-value contract is
        adjacency-level at lag 0 for engines that test a lag-0 pair once
        (CDNOTS, CDNOTS+, PCMCI+): a p-value there is NaN only when both
        directions are outside the domain (see
        :meth:`_mask_pvalues_outside_domain`).
        """
        shape = np.shape(self.cg_tig)
        mask = np.ones(shape, dtype=bool)
        searched = getattr(self, "searched_mask", None)
        if not getattr(self, "searched_mask_is_prior", True):
            if getattr(self, "searches_lag0", None) is False:
                mask[:, :, 0] = False  # a setting: lag 0 not searched
        elif searched is not None and np.shape(searched) == shape:
            mask &= np.asarray(searched, dtype=bool)
        n = min(shape[0], shape[1])
        mask[np.arange(n), np.arange(n), 0] = False
        for cell in self._knowledge_excluded_cells():
            mask[cell] = False
        return mask

    #: Whether the engine tests a lag-0 pair once, as an adjacency (CDNOTS,
    #: CDNOTS+, PCMCI+): a one-way lag-0 forbid then only orients the pair, so
    #: :meth:`_mask_pvalues_outside_domain` keeps its p-value in both
    #: directions. False for engines that test each lag-0 direction on its own
    #: (Cedar), where a forbidden direction was never tested.
    _lag0_pvalues_per_adjacency = True

    def _mask_pvalues_outside_domain(self, *attrs):
        """Set NaN outside the search domain in each named p-value array
        (default ``pvalue_matrix``), on a float copy. Arrays of another shape,
        and missing ones, are left alone. Every engine calls this on its
        finished result, so a cell excluded before any test never shows a
        p-value.

        At lag 0 the contract is adjacency-level for engines that test a pair
        once (:attr:`_lag0_pvalues_per_adjacency`): a cell is NaN only when
        both directions are outside :attr:`search_domain_mask`. A one-way
        forbid (``exogenous``, ``sink``, ``tiers``, a lag-0 ``forbid_edge``)
        leaves the pair tested, so both directions keep that test's p-value.
        """
        drop = ~self.search_domain_mask
        if (
            self._lag0_pvalues_per_adjacency
            and drop.ndim == 3
            and drop.shape[0] == drop.shape[1]
        ):
            drop[:, :, 0] &= drop[:, :, 0].T
        for attr in attrs or ("pvalue_matrix",):
            pm = getattr(self, attr, None)
            if pm is None or np.shape(pm) != drop.shape:
                continue
            pm = np.array(pm, dtype=float, copy=True)
            pm[drop] = np.nan
            setattr(self, attr, pm)
        return self

    def _knowledge_excluded_cells(self):
        """The run's knowledge-forbidden cells ``(cause, effect, lag)`` in
        :attr:`cg_tig` indices: the compiled knowledge (``allowed_lags``
        included) and raw ``background_knowledge=``
        (``background_knowledge_forbidden``, CDNOTS / CDNOTS+)."""
        shape = np.shape(getattr(self, "cg_tig", None))
        raw = {
            tuple(int(v) for v in cell)
            for cell in getattr(self, "background_knowledge_forbidden", None) or ()
            if len(shape) == 3 and all(0 <= c < s for c, s in zip(cell, shape))
        }
        plan = CausalResult._compiled_plan(self)
        if plan is None or not plan.forbidden or len(shape) != 3:
            return raw
        n = min(shape[0], shape[1])
        names = list(getattr(self, "var_names", []) or [])
        pos = {}
        for k, v in enumerate(plan.var_names):
            if v in names and names.index(v) < n:
                pos[k] = names.index(v)
        return raw | {
            (pos[c], pos[e], lag)
            for c, e, lag in plan.forbidden
            if c in pos and e in pos and lag < shape[2]
        }

    def _check_treatment_lag(self, treatment, outcome, treatment_lag):
        """Warn when the direct edge ``treatment(t - treatment_lag) ->
        outcome(t)`` is outside :attr:`search_domain_mask`: excluded by
        ``allowed_lags``, other knowledge or the algorithm's settings.
        Estimation still runs under the constrained graph, where the total
        effect can only flow through indirect paths; the direct cell is empty
        by the prior, not by a finding of the data, so the estimate is valid
        only if that exclusion is right (and the usual identification
        assumptions hold)."""
        names = list(getattr(self, "var_names", []) or [])
        if treatment not in names or outcome not in names:
            return
        if isinstance(treatment_lag, bool) or not isinstance(
            treatment_lag, (int, np.integer)
        ):
            return
        cell = (names.index(treatment), names.index(outcome), int(treatment_lag))
        if cell[0] == cell[1] and cell[2] == 0:
            return  # not an effect; the effect code rejects it
        knowledge_cells = CausalResult._knowledge_excluded_cells(self)
        excluded = cell in knowledge_cells
        if not excluded and isinstance(self, CausalResult):
            # the domain also carries the algorithm's settings (Cedar without
            # lag 0, tigramite's tau_min, the CDNOTS C cells)
            try:
                domain = self.search_domain_mask
            except Exception:  # noqa: BLE001 - a warning helper must not raise
                domain = None
            if domain is not None and all(
                c < n for c, n in zip(cell, np.shape(domain))
            ):
                excluded = not domain[cell]
        if excluded:
            allowed = CausalResult.allowed_lags.fget(self)
            if allowed is not None and cell[2] > 0 and cell[2] not in allowed:
                why = f"allowed_lags={allowed}"
            elif cell in knowledge_cells:
                why = "the knowledge"
            else:
                why = "the algorithm's settings"
            warnings.warn(
                f"the direct edge {treatment}(t-{cell[2]}) -> {outcome}(t) was "
                f"excluded from the search domain by {why}, so this estimate "
                "covers only indirect paths (through other variables or lags); "
                "the missing direct edge is the prior, not a finding of the data, "
                "and the estimate is valid only if that exclusion is right.",
                UserWarning,
                stacklevel=3,
            )

    #: Whether the algorithm searched every cell of its lag window (CDNOTS /
    #: CDNOTS+). Without a :attr:`searched_mask`, :meth:`check_knowledge` reads
    #: an empty cell as absent only when this is true, and as not searched
    #: otherwise.
    searches_full_window = False

    #: Cells whose CI query could not be run (too few complete rows, a
    #: numerical failure): a boolean array like :attr:`cg_tig`, or ``None``.
    #: :meth:`check_knowledge` reports constraints on them as unresolved.
    untestable_mask = None

    #: Whether the run searched lag-0 links between variables (Cedar:
    #: ``include_lag0``; tigramite: ``tau_min == 0``). ``None``: not recorded,
    #: and :meth:`check_knowledge` infers it from :attr:`searched_mask`.
    searches_lag0 = None

    #: Names in :attr:`var_names` that the algorithm generated rather than
    #: read from the data (Cedar's time-index C nodes, e.g. ``C_lin``). The
    #: run compiled ``knowledge=`` over the other names, so
    #: :meth:`check_knowledge` does too: no constraint expands onto these
    #: nodes, and a constraint naming one raises. Empty for most algorithms.
    internal_var_names = ()

    #: The full graph as tigramite marks, when :attr:`cg_tig` holds only its
    #: directed edges (tigramite PAGs): :meth:`to_marks` returns it and
    #: :meth:`to_binary` renders unresolved pairs from it. ``None`` elsewhere.
    graph_marks = None

    def _bridge(self):
        from .effects.wrap import wrap_graph

        return wrap_graph(self.cg_tig, self._df, self.var_names)

    def _c_names_of(self, g):
        """Names of the C nodes in ``g``'s trailing dimensions, or ``None``.

        Labelled as :meth:`plot` labels them: ``c_node_names`` when discovery
        recorded them, else ``C`` (or ``C1``, ``C2``, ...) when it ran with
        ``include_C=True``. ``None`` leaves an extra dimension undeclared, so the
        effect bridge treats it as a possibly missing column.
        """
        n_extra = np.shape(g)[0] - len(self.var_names)
        if n_extra <= 0:
            return None
        names = getattr(self, "c_node_names", None)
        if names is not None and len(names) == n_extra:
            return list(names)
        if getattr(self, "include_C", False):
            return ["C"] if n_extra == 1 else [f"C{i + 1}" for i in range(n_extra)]
        return None

    def estimate_effect(self, treatment, outcome, treatment_lag=1, **kwargs):
        """Estimate the causal effect of treatment(t - lag) on outcome(t).

        Parameters
        ----------
        treatment : str
            Treatment variable name.
        outcome : str
            Outcome variable name.
        treatment_lag : int, default 1
            Lag of the treatment in time steps (the real lag; the graph's third
            axis). The estimate is the total effect; at a lag whose direct
            edge ``treatment -> outcome`` was excluded by ``allowed_lags`` or
            other knowledge it covers only indirect paths, and a
            ``UserWarning`` says so.
        **kwargs
            Passed to :func:`causalts.effects.effect.estimate_effect`, e.g.
            ``method``, ``confidence_intervals`` or ``n_bootstraps``.

        Returns
        -------
        DoWhy estimate object
            The estimated effect.

        Notes
        -----
        Requires DoWhy (``pip install causalts[dowhy]``).

        See Also
        --------
        causalts.effects.wrap.WrappedGraph.estimate_effect
        """
        CausalResult._check_treatment_lag(self, treatment, outcome, treatment_lag)
        return self._bridge().estimate_effect(
            treatment, outcome, treatment_lag, **kwargs
        )

    def fit_scm(self, mechanism_type="auto", force=False):
        """Fit a structural causal model (SCM) to this result's graph.

        The fitted model is cached on the result per ``mechanism_type``. Later
        calls with the same ``mechanism_type`` return the cached model without
        refitting, unless ``force=True``.

        Parameters
        ----------
        mechanism_type : str, default "auto"
            Mechanism type for the fit.
        force : bool, default False
            Refit even if a model is cached for ``mechanism_type``.

        Returns
        -------
        tuple
            ``(scm, dag, lagged_df)``.

        Notes
        -----
        Requires DoWhy (``pip install causalts[dowhy]``).

        See Also
        --------
        causalts.effects.wrap.WrappedGraph.fit_scm
        """
        if not force and mechanism_type in self._scm_cache:
            return self._scm_cache[mechanism_type]
        result = self._bridge().fit_scm(mechanism_type=mechanism_type)
        self._scm_cache[mechanism_type] = result
        return result

    def counterfactual(self, intervention, target, mechanism_type="auto"):
        """Estimate counterfactual values for target under do(intervention).

        Fits the SCM automatically if not already cached (see :meth:`fit_scm`).

        Parameters
        ----------
        intervention : dict
            Dict of {node: value}, e.g. ``{"X0_lag1": 0.0}``.
        target : str
            Current-time variable to query, e.g. ``"X2"``.
        mechanism_type : str, default "auto"
            Passed to :meth:`fit_scm`.

        Returns
        -------
        pd.Series
            Counterfactual values for ``target``, one per row of the lag-embedded data.

        Notes
        -----
        Requires DoWhy (``pip install causalts[dowhy]``).

        See Also
        --------
        causalts.effects.wrap.WrappedGraph.counterfactual
        """
        from .effects.scm import counterfactual

        scm, _, lagged_df = self.fit_scm(mechanism_type=mechanism_type)
        return counterfactual(scm, lagged_df, intervention=intervention, target=target)

    def attribute_anomaly(self, anomaly, target, mechanism_type="auto", n_samples=2000):
        """Attribute an anomaly in target to its upstream causes.

        Fits the SCM automatically if not already cached (see :meth:`fit_scm`).

        Parameters
        ----------
        anomaly : pd.Series or pd.DataFrame
            Anomalous observation(s).
        target : str
            Variable to explain, e.g. ``"X2"``.
        mechanism_type : str, default "auto"
            Passed to :meth:`fit_scm`.
        n_samples : int, default 2000
            Monte Carlo samples for Shapley attribution.

        Returns
        -------
        pd.DataFrame
            Columns ``[node, variable, lag, mean_attribution]``.

        Notes
        -----
        Requires DoWhy (``pip install causalts[dowhy]``).

        See Also
        --------
        causalts.effects.wrap.WrappedGraph.attribute_anomaly
        """
        from .effects.root_cause import attribute_anomaly

        scm, _, lagged_df = self.fit_scm(mechanism_type=mechanism_type)
        return attribute_anomaly(
            scm, lagged_df, anomaly=anomaly, target=target, n_samples=n_samples
        )

    def falsify(self, **kwargs):
        """Test whether the graph is consistent with the data's independence structure.

        No ground truth required. Deprecated in favour of
        :meth:`validate_transition_graph`, which reads the lag embedding correctly.

        Parameters
        ----------
        **kwargs
            Passed to :func:`causalts.effects.validate.falsify_graph`, e.g.
            ``significance_level``, ``n_permutations`` or ``suggestions``.

        Returns
        -------
        dict
            Falsification results.

        Notes
        -----
        Requires DoWhy (``pip install causalts[dowhy]``).

        See Also
        --------
        causalts.effects.wrap.WrappedGraph.falsify
        """
        return self._bridge().falsify(**kwargs)

    def validate_transition_graph(self, **kwargs):
        """Test the local Markov condition at every current-time node.

        Does not need DoWhy.

        Parameters
        ----------
        **kwargs
            Passed to :func:`causalts.effects.validate.validate_transition_graph`,
            e.g. ``significance_level`` or ``include_c``.

        Returns
        -------
        TransitionValidationResult
            Test results, including ``rejected`` and ``rejected_nodes``.

        See Also
        --------
        causalts.effects.wrap.WrappedGraph.validate_transition_graph
        """
        return self._bridge().validate_transition_graph(**kwargs)

    def history_sufficiency(self, extra_lags=2, **kwargs):
        """Test whether history older than the graph's max lag still informs.

        Does not need DoWhy.

        Parameters
        ----------
        extra_lags : int, default 2
            Number of lags beyond the graph's max lag to test.
        **kwargs
            Passed to :func:`causalts.effects.validate.history_sufficiency`,
            e.g. ``significance_level``.

        Returns
        -------
        HistorySufficiencyResult
            Test results for each variable.

        See Also
        --------
        causalts.effects.wrap.WrappedGraph.history_sufficiency
        """
        return self._bridge().history_sufficiency(extra_lags=extra_lags, **kwargs)

    def to_dowhy_transition(self, **kwargs):
        """Export the one-step transition graph and its lag-embedded data.

        Does not need DoWhy: it only builds the inputs for it.

        Parameters
        ----------
        **kwargs
            Passed to :func:`causalts.effects.export.build_transition_artifacts`,
            e.g. ``include_c`` or ``cycle_resolution``.

        Returns
        -------
        DoWhyArtifacts
            The graph and data to pass to DoWhy's ``gcm.StructuralCausalModel``.

        See Also
        --------
        causalts.effects.wrap.WrappedGraph.to_dowhy_transition
        """
        return self._bridge().to_dowhy_transition(**kwargs)

    def to_dowhy_identification(self, treatment, outcome, treatment_lag=1, **kwargs):
        """Export an unrolled graph and data frame for one effect query.

        Does not need DoWhy: it only builds the inputs for it.

        Parameters
        ----------
        treatment : str
            Treatment variable name.
        outcome : str
            Outcome variable name.
        treatment_lag : int, default 1
            Lag of the treatment in time steps.
        **kwargs
            Passed to :func:`causalts.effects.export.build_identification_artifacts`,
            e.g. ``include_c`` or ``cycle_resolution``.

        Returns
        -------
        DoWhyArtifacts
            The unrolled graph and data for the query.

        See Also
        --------
        causalts.effects.wrap.WrappedGraph.to_dowhy_identification
        """
        CausalResult._check_treatment_lag(self, treatment, outcome, treatment_lag)
        return self._bridge().to_dowhy_identification(
            treatment, outcome, treatment_lag=treatment_lag, **kwargs
        )

    def refute_effect(self, treatment, outcome, treatment_lag=1, **kwargs):
        """Stress-test an estimated effect with one of DoWhy's refuters.

        Parameters
        ----------
        treatment : str
            Treatment variable name.
        outcome : str
            Outcome variable name.
        treatment_lag : int, default 1
            Lag of the treatment in time steps.
        **kwargs
            Passed to :func:`causalts.effects.validate.refute_effect`, e.g.
            ``method`` or ``estimation_method``.

        Returns
        -------
        dict
            Refutation results.

        Notes
        -----
        Requires DoWhy (``pip install causalts[dowhy]``).

        See Also
        --------
        causalts.effects.wrap.WrappedGraph.refute_effect
        """
        CausalResult._check_treatment_lag(self, treatment, outcome, treatment_lag)
        return self._bridge().refute_effect(
            treatment, outcome, treatment_lag=treatment_lag, **kwargs
        )

    def sensitivity_analysis(self, treatment, outcome, treatment_lag=1, **kwargs):
        """How strong would an omitted confounder have to be to overturn the effect?

        Parameters
        ----------
        treatment : str
            Treatment variable name.
        outcome : str
            Outcome variable name.
        treatment_lag : int, default 1
            Lag of the treatment in time steps.
        **kwargs
            Passed to :func:`causalts.effects.validate.sensitivity_analysis`, e.g.
            ``simulation_method`` or ``estimation_method``.

        Returns
        -------
        dict
            Sensitivity results.

        Notes
        -----
        Requires DoWhy (``pip install causalts[dowhy]``).

        See Also
        --------
        causalts.effects.wrap.WrappedGraph.sensitivity_analysis
        """
        CausalResult._check_treatment_lag(self, treatment, outcome, treatment_lag)
        return self._bridge().sensitivity_analysis(
            treatment, outcome, treatment_lag=treatment_lag, **kwargs
        )

    def refute_structure(self, **kwargs):
        """Test structural assumptions: edge dependencies and local Markov conditions.

        No ground truth required.

        Parameters
        ----------
        **kwargs
            Passed to :func:`causalts.effects.validate.refute_structure`, e.g.
            ``significance_level`` or ``include_c``.

        Returns
        -------
        pd.DataFrame
            One row per structural test.

        Notes
        -----
        Requires DoWhy (``pip install causalts[dowhy]``).

        See Also
        --------
        causalts.effects.wrap.WrappedGraph.refute_structure
        """
        return self._bridge().refute_structure(**kwargs)

    def evaluate_model(self, mechanism_type="auto", **kwargs):
        """Evaluate the fitted mechanisms: fit quality and invertibility.

        No ground truth required.

        Parameters
        ----------
        mechanism_type : str, default "auto"
            Mechanism type for the fit.
        **kwargs
            Passed to :func:`causalts.effects.validate.evaluate_model`, e.g.
            ``evaluate_overall_kl_divergence`` or ``evaluate_causal_structure``.

        Returns
        -------
        dict
            Evaluation results.

        Notes
        -----
        Requires DoWhy (``pip install causalts[dowhy]``).

        See Also
        --------
        causalts.effects.wrap.WrappedGraph.evaluate_model
        """
        return self._bridge().evaluate_model(mechanism_type=mechanism_type, **kwargs)

    def arrow_strength(self, target, **kwargs):
        """Quantify how strongly each parent influences a target.

        Parameters
        ----------
        target : str
            Target variable name.
        **kwargs
            Passed to :func:`causalts.effects.influence.arrow_strength`, e.g.
            ``mechanism_type``.

        Returns
        -------
        pd.DataFrame
            One row per parent, with its ``strength``.

        Notes
        -----
        Requires DoWhy (``pip install causalts[dowhy]``).

        See Also
        --------
        causalts.effects.wrap.WrappedGraph.arrow_strength
        """
        return self._bridge().arrow_strength(target, **kwargs)

    def causal_influence(self, target, **kwargs):
        """Shapley decomposition of target's variability by upstream noise sources.

        Parameters
        ----------
        target : str
            Target variable name.
        **kwargs
            Passed to :func:`causalts.effects.influence.causal_influence`, e.g.
            ``mechanism_type`` or ``num_training_samples``.

        Returns
        -------
        pd.DataFrame
            Share of the target's variability from each upstream noise source.

        Notes
        -----
        Requires DoWhy (``pip install causalts[dowhy]``).

        See Also
        --------
        causalts.effects.wrap.WrappedGraph.causal_influence
        """
        return self._bridge().causal_influence(target, **kwargs)

    def parent_relevance(self, target, **kwargs):
        """Rank direct parents of target by explanatory power.

        Parameters
        ----------
        target : str
            Target variable name.
        **kwargs
            Passed to :func:`causalts.effects.influence.parent_relevance`, e.g.
            ``mechanism_type``.

        Returns
        -------
        pd.DataFrame
            One row per parent, plus a noise entry.

        Notes
        -----
        Requires DoWhy (``pip install causalts[dowhy]``).

        See Also
        --------
        causalts.effects.wrap.WrappedGraph.parent_relevance
        """
        return self._bridge().parent_relevance(target, **kwargs)

    def distribution_change(self, data_new, target, **kwargs):
        """Identify which upstream mechanisms changed between two data sets.

        Parameters
        ----------
        data_new : pd.DataFrame
            New data to compare against this result's data.
        target : str
            Target variable name.
        **kwargs
            Passed to :func:`causalts.effects.influence.distribution_change`, e.g.
            ``mechanism_type`` or ``robust``.

        Returns
        -------
        pd.DataFrame
            One row per upstream mechanism.

        Notes
        -----
        Requires DoWhy (``pip install causalts[dowhy]``).

        See Also
        --------
        causalts.effects.wrap.WrappedGraph.distribution_change
        """
        return self._bridge().distribution_change(data_new, target, **kwargs)

    def lead_lag_profile(self, df=None, **kwargs):
        """Per-edge lag summary (experimental); see :func:`causalts.experimental.leadlag.lead_lag_profile`."""
        from .experimental.leadlag import lead_lag_profile

        return lead_lag_profile(self, df, **kwargs)

    def summary(self, mechanism_type="linear", top_k=5):
        """Print a one-page diagnostic report of the discovered graph.

        Prints edge counts, transition-structure validation and arrow strength
        for the most-connected node.

        Parameters
        ----------
        mechanism_type : str, default "linear"
            Passed to the arrow-strength step.
        top_k : int, default 5
            Number of strongest edges to show.

        Returns
        -------
        dict
            Computed metrics, including ``"transition_validation"`` when that step runs.

        Notes
        -----
        The arrow-strength section requires DoWhy (``pip install causalts[dowhy]``).
        If it fails, the section is skipped and the report says so.

        See Also
        --------
        causalts.effects.wrap.WrappedGraph.summary
        """
        return self._bridge().summary(mechanism_type=mechanism_type, top_k=top_k)
