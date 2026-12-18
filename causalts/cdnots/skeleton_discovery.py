"""
This file has been modified by Mohammad Fesanghary on July 28 2025.
Original Package: causal-learn 1.9.0
Original License: MIT License
"""

# SPDX-License-Identifier: MIT

from __future__ import annotations

import inspect
import time
from itertools import combinations, islice
from typing import TYPE_CHECKING, List

import numpy as np
from numpy import ndarray
from tqdm.auto import tqdm

from ..ci_tests.abstain import last_outcome
from ._graph_copy import copy_graph
from .lag_groups import AnyLagGroups

if TYPE_CHECKING:  # pragma: no cover - annotations only
    from causallearn.graph.GraphClass import CausalGraph
    from causallearn.utils.PCUtils.BackgroundKnowledge import BackgroundKnowledge


def append_value(array, i, j, value):
    """causal-learn's ``Helper.append_value``, imported on first use.

    causal-learn's ``GraphClass`` and ``PCUtils.Helper`` import matplotlib and
    scikit-learn at module level, so they stay off the ``import causalts`` path.
    """
    from causallearn.utils.PCUtils.Helper import append_value as impl

    impl(array, i, j, value)


def _check_alpha(alpha):
    """Raise a clear error where ``assert 0 < alpha < 1`` used to fail."""
    try:
        ok = 0 < alpha < 1
    except TypeError:
        raise TypeError(
            f"alpha must be a number strictly between 0 and 1, got {alpha!r}"
        ) from None
    if not ok:
        raise ValueError(
            f"alpha must be a number strictly between 0 and 1, got {alpha!r}"
        )


def _depth_reached(depth, max_degree):
    """``depth >= max_degree``, with a clear error for a non-number."""
    try:
        return depth >= max_degree
    except TypeError:
        raise TypeError(
            f"max_degree must be None or an integer, got {max_degree!r}"
        ) from None


def _cap_combinations(comb_iter, max_combinations):
    """``islice(comb_iter, max_combinations)``, with a clear error message."""
    try:
        return islice(comb_iter, max_combinations)
    except ValueError:
        raise ValueError(
            "max_combinations must be None or an integer >= 0, got "
            f"{max_combinations!r}"
        ) from None


def _conds_dims(max_d, max_degree):
    """``range(max_d + 1)``, with a clear error for a non-integer max_degree."""
    try:
        return range(max_d + 1)
    except TypeError:
        raise TypeError(
            f"max_degree must be None or an integer, got {max_degree!r}"
        ) from None


def _partial_answer(ci_test, Z, p_val, alpha):
    """How a search reads a CI answer that was not the requested full query.

    Returns None for a full answer (the caller's ordinary rule applies), the
    tested part of ``Z`` (a tuple) for an independence found on a reduced set
    -- it removes the edge, with that set as the separating set -- or
    ``False`` for no usable answer: a dependence on a reduced set (a dropped
    node can leave a path open, so it answers a different query) or an
    untestable query. That keeps the edge and updates no numeric strength or
    p-value record (a parent with no usable full answer yet is ranked last).

    Sepset convention: the separating set holds only the explicit separating
    variables, i.e. the part of the tested set inside the engine's ``Z``.
    Columns a proxy adds implicitly (the lag-0 C columns under
    ``c_condition``) are left out of ``cg.sepset``; the p-value records
    (after ``rewrite_records``) and ``ci_audit`` list the set as tested,
    with them.
    """
    oc = last_outcome(ci_test)
    if oc is None or oc.status == "full":
        return None
    if oc.status == "reduced" and p_val > alpha:
        tested = set(oc.tested)
        return tuple(v for v in Z if v in tested)
    return False


def _rank_key(val_min, unknown):
    """Sort key (strongest first, with reverse=True): a parent with no full
    answer yet ranks last; required parents (never tested) keep inf."""

    def key(p):
        v = val_min.get(p, 0)
        if p in unknown and v == np.inf:
            return -1.0
        return v

    return key


# Tests per batch_test call on the batched skeleton path (whole pairs, so a
# call can exceed it by one pair's tests). Read at call time. Larger chunks
# cut few more calls but keep more test tuples alive across allocations, which
# triggers more full garbage collections: with ParCorr (NumPy), 512 was
# fastest or within 2% of it at d=20, 40 and 80, and 2048 was 8-14% slower.
_BATCH_CHUNK = 512


def _composition_invariant(ci_test):
    """Whether ``ci_test.batch_test`` certifies that each answer depends only
    on its own query, never on the other queries of the call, their order or
    the number of calls (``batch_composition_invariant`` is True). Read
    statically, so a wrapper forwarding attributes through ``__getattr__``
    does not inherit its inner test's claim; any doubt reads as False.

    Contract for a test that sets it: the attribute (or property) is
    side-effect-free, deterministic for the test's current configuration and
    O(1), since the skeleton reads it once per depth and after uncertified
    calls; and a True answer stays valid for the whole discovery run, so a CI
    instance must not be reconfigured (backend, method, data, patched
    methods) while a discovery uses it."""
    try:
        attr = inspect.getattr_static(ci_test, "batch_composition_invariant", False)
        if isinstance(attr, property):
            attr = getattr(ci_test, "batch_composition_invariant")
    except Exception:
        return False
    return attr is True


def initialize_graph(
    data: ndarray,
    # indep_test: None
    node_names: List[str] | None = None,
) -> CausalGraph:
    """Initialize a CausalGraph object for the given data.

    Parameters
    ----------
    data : numpy.ndarray, shape (n_samples, n_features)
        The lag-embedded input data (includes lagged copies and optional C column).
    node_names : list of str, optional
        Name for each feature (used as node labels in the graph).

    Returns
    -------
    cg : CausalGraph
        Fully connected graph where:
        ``cg.G.graph[j,i]=0`` and ``cg.G.graph[i,j]=1`` indicates i → j,
        ``cg.G.graph[i,j] = cg.G.graph[j,i] = -1`` indicates i — j,
        ``cg.G.graph[i,j] = cg.G.graph[j,i] = 1`` indicates i ↔ j.
    """
    assert isinstance(data, np.ndarray)
    no_of_var = data.shape[1]

    if node_names is None:
        node_names = [f"X{i}" for i in range(no_of_var)]

    from causallearn.graph.GraphClass import CausalGraph

    cg = CausalGraph(no_of_var, node_names)
    # cg.set_ind_test(indep_test)
    return cg


def _abstained(ci_test, x, y, S):
    """Whether the latest ``(x, y, S)`` query was abstained on (missing
    values); its ``UNTESTED_P`` answer is no evidence."""
    check = getattr(ci_test, "is_untested", None)
    return bool(check is not None and check(x, y, list(S)))


def required_in_shift_class(background_knowledge, cg, a, b, num_lags):
    """Whether knowledge requires the edge ``a - b`` or one of its copies.

    Removing an edge also removes its time-shifted copies in the window, so
    an edge whose copy is required (e.g. ``make_background_knowledge`` with
    ``("A", "B", 2, 1)``) must be kept too.

    Copies are shifts by whole window slots, as in the removal itself. Under
    a gapped ``lag_list`` two copies can stand for different real lags (with
    ``[1, 3]``, ``X(t-1) - Y(t)`` and ``X(t-3) - Y(t-1)``); the window keeps
    or drops them together either way, and ``cg_tig`` reads only the copy
    anchored at slot 0, which carries the real lag.
    """
    if background_knowledge is None:
        return False
    n_inst = cg.G.num_vars // (num_lags + 1)
    lo, hi = sorted((a // n_inst, b // n_inst))
    nodes = cg.G.nodes
    for k in range(-lo, num_lags - hi + 1):
        na, nb = nodes[a + k * n_inst], nodes[b + k * n_inst]
        if background_knowledge.is_required(na, nb) or background_knowledge.is_required(
            nb, na
        ):
            return True
    return False


def _required_checker(background_knowledge, cg, num_lags):
    """Memoised :func:`required_in_shift_class` for one graph: causal-learn's
    pattern knowledge scans every rule (a regex each) per lookup."""
    if background_knowledge is None:
        return lambda a, b: False
    n_inst = cg.G.num_vars // (num_lags + 1)
    memo = {}

    def check(a, b):
        lo = min(a, b) // n_inst
        key = tuple(sorted((a - lo * n_inst, b - lo * n_inst)))
        if key not in memo:
            memo[key] = required_in_shift_class(
                background_knowledge, cg, a, b, num_lags
            )
        return memo[key]

    return check


class _KnowledgeRecord:
    """The pairs one skeleton search removed or kept because of the background
    knowledge, whatever the CI tests said: ``forbidden`` (forbidden in both
    directions, so removed; ``forbidden_tested`` those of them the stable
    unbatched search still CI-tested) and ``required`` (kept, so not tested).

    Pairs are window keys: ``(min, max)`` for two same-time nodes,
    ``(lagged, current)`` otherwise. :meth:`store` puts them on the returned
    graph as ``cg.knowledge_decisions``, a record of the run read by
    :meth:`explain_edge`; discovery itself never reads it.
    """

    def __init__(self, n_inst):
        self.n_inst = n_inst
        self.forbidden = set()
        self.forbidden_tested = set()
        self.required = set()

    def _key(self, a, b):
        a, b = int(a), int(b)
        if a < self.n_inst and b < self.n_inst:
            return (min(a, b), max(a, b))
        return (max(a, b), min(a, b))

    def forbid(self, a, b, tested=False):
        self.forbidden.add(self._key(a, b))
        if tested:
            self.forbidden_tested.add(self._key(a, b))

    def require(self, a, b):
        self.required.add(self._key(a, b))

    def store(self, cg):
        cg.knowledge_decisions = {
            "forbidden": frozenset(self.forbidden),
            "forbidden_tested": frozenset(self.forbidden_tested),
            "required": frozenset(self.required),
        }


class _SepsetCompleter:
    """What the lazy separating sets of one skeleton search share: the CI
    test, ``alpha`` and a count of the tests they ran. Copies of the graph
    share it (``deepcopy`` returns it unchanged); :meth:`release` drops the
    CI test once nothing will read the separating sets any more."""

    __slots__ = ("ci_test", "alpha", "n_tests")

    def __init__(self, ci_test, alpha):
        self.ci_test, self.alpha, self.n_tests = ci_test, alpha, 0

    def __deepcopy__(self, memo):
        return self

    def release(self):
        self.ci_test = None


class LazySepset:
    """The rest of a pair's separating-set union, computed when first read.

    ``skeleton_early_stop`` stops testing a pair at its first separating set, where the
    full search goes on and records the union of every separating set it
    finds at that depth. This entry of ``cg.sepset[x, y]`` holds what the full
    search would still have tested (the conditioning sets left in the
    candidate lists frozen at that depth, the same cap, then the reverse
    visit of a lag-0 pair) and runs those tests only when a collider rule
    reads it. It behaves as the tuple of the union: ``v in entry`` tests
    until ``v`` turns up, iterating finishes the scan. With a deterministic
    CI test the union is the one the full search records.

    ``segments`` lists ``(a, b, candidates, start)``: test ``a`` and ``b``
    given each ``depth``-subset of ``candidates`` in ``combinations`` order,
    from index ``start`` up to ``cap``; or ``(a, b, (cands1, cands2), None)``:
    one ``batch_test`` of those subsets of ``cands1`` then of ``cands2``.
    """

    __slots__ = ("_completer", "_segments", "_depth", "_cap", "_found", "_pos")

    def __init__(self, completer, segments, depth, cap, found=()):
        self._completer = completer
        self._segments = list(segments)
        self._depth, self._cap = depth, cap
        self._found = {int(v) for v in found}
        self._pos = [0, None]  # segment, next index within it

    def __deepcopy__(self, memo):
        return self  # the union is a fact about the data; share its progress

    @property
    def complete(self):
        return self._pos[0] >= len(self._segments)

    def known(self):
        """The union found so far, without running any test."""
        return frozenset(self._found)

    def _advance(self, target=None):
        """Run the remaining tests until ``target`` is in the union (or to
        the end). After :meth:`_SepsetCompleter.release`, stop where it is."""
        c = self._completer
        while self._pos[0] < len(self._segments):
            if c.ci_test is None:
                return
            a, b, cands, start = self._segments[self._pos[0]]
            if start is None:  # one batch, as the full search sends it
                specs = [
                    S
                    for side in cands
                    for S in islice(combinations(side, self._depth), self._cap)
                ]
                c.n_tests += len(specs)
                res = c.ci_test.batch_test([(a, b, list(S)) for S in specs])
                for S, r in zip(specs, res):
                    if r[0] > c.alpha:
                        self._found.update(int(s) for s in S)
                self._pos = [self._pos[0] + 1, None]
            else:
                idx = start if self._pos[1] is None else self._pos[1]
                stop = self._cap
                for S in islice(combinations(cands, self._depth), idx, stop):
                    p, _ = c.ci_test(a, b, list(S))
                    c.n_tests += 1
                    idx += 1
                    self._pos[1] = idx
                    if p > c.alpha:
                        self._found.update(int(s) for s in S)
                        if target is not None and target in self._found:
                            return
                self._pos = [self._pos[0] + 1, None]
            if target is not None and target in self._found:
                return

    def __contains__(self, v):
        v = int(v)
        if v not in self._found:
            self._advance(v)
        return v in self._found

    def __iter__(self):
        self._advance()
        return iter(sorted(self._found))

    def __len__(self):
        self._advance()
        return len(self._found)

    def __repr__(self):
        state = "complete" if self.complete else "pending"
        return f"LazySepset({sorted(self._found)}, {state})"


def release_sepsets(cg, *graphs):
    """Drop the CI test the lazy separating sets of ``cg`` hold (see
    :class:`LazySepset`); unread ones keep the union found so far.

    In ``cg`` and each of ``graphs`` (copies that share the entries), every
    lazy entry is then replaced by the plain sorted tuple of what it found,
    so ``sepset`` holds tuples as with ``skeleton_early_stop=False``.
    """
    completer = getattr(cg, "sepset_completer", None)
    if completer is None:
        return
    completer.release()
    # Fold the tests the lazy entries ran into ``skeleton_stats`` before the
    # completer is dropped, so ``n_tests`` counts every CI test run. Each graph
    # may hold its own (deep-copied) stats dict; update each dict once.
    seen = set()
    for g in (cg, *graphs):
        stats = getattr(g, "skeleton_stats", None)
        if isinstance(stats, dict) and id(stats) not in seen:
            seen.add(id(stats))
            stats.setdefault("n_tests_skeleton", stats.get("n_tests", 0))
            stats["n_tests_lazy"] = completer.n_tests
            stats["n_tests"] = stats["n_tests_skeleton"] + completer.n_tests
    for g in (cg, *graphs):
        sep = getattr(g, "sepset", None)
        if sep is not None:
            for idx, cell in np.ndenumerate(sep):
                if isinstance(cell, list) and any(
                    isinstance(e, LazySepset) for e in cell
                ):
                    sep[idx] = [
                        tuple(sorted(e.known())) if isinstance(e, LazySepset) else e
                        for e in cell
                    ]
        if hasattr(g, "sepset_completer"):
            g.sepset_completer = None


def skeleton_cnst(cgg, data, num_lags, include_C=True, num_c_cols=1):
    """Modify the causal graph by removing edges based on temporal constraints.

    Parameters
    ----------
    cgg : CausalGraph
        The input causal graph object.
    data : ndarray
        The dataset associated with the causal graph.
    num_lags : int
        The number of lagged variables in the time series.
    include_C : bool
        Whether the time index variable C is included in the data.
    num_c_cols : int
        Number of C columns (nonstationarity indicators). Default 1.

    Returns
    -------
    CausalGraph
        A modified causal graph with updated edges.
    """
    no_of_var = cgg.G.num_vars
    assert no_of_var % (num_lags + 1) == 0
    num_of_inst_vars = no_of_var // (num_lags + 1)

    cg = copy_graph(cgg)

    if include_C:
        # Remove cross-lag C↔X edges (for all C columns, all non-C X)
        for i in range(num_lags + 1):
            for j in range(num_lags + 1):
                if i == j:
                    continue

                for c_col in range(num_c_cols):
                    c_indx = (i + 1) * num_of_inst_vars - num_c_cols + c_col
                    for x_indx in range(
                        j * num_of_inst_vars, (j + 1) * num_of_inst_vars - num_c_cols
                    ):
                        edge1 = cg.G.get_edge(cg.G.nodes[c_indx], cg.G.nodes[x_indx])
                        if edge1 is not None:
                            cg.G.remove_edge(edge1)

        # Remove all C↔C edges (same and cross lag — C cols are deterministic)
        all_c_nodes = [
            (lag + 1) * num_of_inst_vars - num_c_cols + col
            for lag in range(num_lags + 1)
            for col in range(num_c_cols)
        ]
        for a in range(len(all_c_nodes)):
            for b in range(a + 1, len(all_c_nodes)):
                edge1 = cg.G.get_edge(
                    cg.G.nodes[all_c_nodes[a]], cg.G.nodes[all_c_nodes[b]]
                )
                if edge1 is not None:
                    cg.G.remove_edge(edge1)

    return cg


def skeleton_discovery(
    cg: CausalGraph,
    #     data: ndarray,
    alpha: float,
    ci_test: None,
    stable: bool = True,
    background_knowledge: BackgroundKnowledge | None = None,
    verbose: bool = False,
    show_progress: bool = True,
    return_pvals=False,
    max_degree=None,
    num_lags=0,
    max_combinations: int | None = 20,
    *,
    skeleton_early_stop: bool = False,
    _freeze_ranking: bool | None = None,
    _lazy_sepsets: bool = True,
    any_groups=None,
) -> CausalGraph:
    """
    Perform skeleton discovery.

    Parameters
    ----------
    cg : CausalGraph
        Initial fully connected graph (apply temporal constraints first).
    alpha : float
        Significance level for independence tests, in (0, 1).
    stable : bool
        If True, run stabilised skeleton discovery (default True).
    background_knowledge : BackgroundKnowledge, optional
        Domain constraints on forbidden/required edges.
    verbose : bool
        If True, print each CI test result.
    show_progress : bool
        If True, show a tqdm progress bar.
    return_pvals : bool
        If True, also return all CI test results as a list of
        ``(effect, cause, condition_set, p_value)`` tuples.
    max_degree : int, optional
        Maximum conditioning-set depth.
    num_lags : int
        Number of lags used in the time embedding.
    max_combinations : int or None
        Maximum conditioning-set combinations to test per pair per depth.
        Default 20 (prevents combinatorial explosion at hub nodes).
    skeleton_early_stop : bool
        Opt-in speed-up, stable mode only (default False). Faster: it skips
        CI tests that cannot change the result and records separating sets
        lazily. **It can change the skeleton when the** ``max_combinations``
        **cap is active** (see below).

        Once a pair is found independent at a depth, no further conditioning
        sets are tested for it at that depth (neither the rest of its own
        side, the other endpoint's side, nor the reverse visit of a lag-0
        pair). Removals are still applied at the end of the depth, so the
        result stays order-independent. The rest of each separating-set
        union is recorded lazily (:class:`LazySepset`): a collider rule that
        reads a pair's separating set runs the tests the full search would
        still have run then.

        With ``max_combinations=None`` and a deterministic CI test, the
        skeleton and every collider rule's output equal those of
        ``skeleton_early_stop=False``. Under the cap, the sequential path freezes the
        neighbour ranking at the start of each depth (canonical PC-stable,
        Colombo & Maathuis 2014), where ``skeleton_early_stop=False`` keeps updating
        it within the depth; the output then equals ``skeleton_early_stop=False``
        with a frozen ranking, not the default. In a benchmark at cap 20,
        about 4-6% of skeletons differed with GCM and SplitKCI, at
        equivalent accuracy. The batched path (e.g. ParCorr) already ranks
        once per depth, so its output does not change. Lag copies in a
        ``require_edge(..., quantifier="any")`` group (``any_groups``) are always searched
        fully, so the veto's choice of the surviving copy is unchanged.

        Not identical even uncapped: p-values and separating sets. Skipped
        tests leave ``pvals`` / ``pvalue_matrix`` cells NaN (for example, one
        side of a lag-0 pair separated on its forward visit). Because later
        sets are not tested, a removed edge's max-aggregated p-value (the
        ``pvalue_matrix`` default) can be lower, though still at least the
        separating test's, and its min-aggregated one can be higher.
        ``graph.sepset`` entries hold only the part of each union
        that a collider rule read; after the run they are not completed.
    _freeze_ranking : bool or None
        Internal (benchmarks and tests). Rank neighbours on the sequential
        path from strengths frozen at the start of each depth. None (default)
        follows ``skeleton_early_stop``.
    _lazy_sepsets : bool
        Internal (benchmarks and tests). With ``skeleton_early_stop``, record the rest
        of each separating-set union lazily (default True); False records
        only the first separating set found.
    any_groups : AnyLagGroups, optional
        ``require_edge(..., quantifier="any")`` groups: a removal that would delete the
        last lag copy of a group is vetoed (see :mod:`.lag_groups`).

    Returns
    -------
    cg : CausalGraph
        Skeleton graph where:
        ``cg.G.graph[j,i]=0`` and ``cg.G.graph[i,j]=1`` indicates i → j,
        ``cg.G.graph[i,j] = cg.G.graph[j,i] = -1`` indicates i — j,
        ``cg.G.graph[i,j] = cg.G.graph[j,i] = 1`` indicates i ↔ j.
        ``cg.skeleton_stats`` counts the CI tests requested (``n_tests``).
        ``cg.knowledge_decisions`` records the pairs knowledge removed or
        kept (see :class:`_KnowledgeRecord`).
        With lazy separating sets, ``cg.sepset_completer.n_tests`` counts
        the tests they ran; :func:`release_sepsets` adds those into
        ``skeleton_stats["n_tests"]`` (keeping the split as
        ``"n_tests_skeleton"`` and ``"n_tests_lazy"``), and ``cg.sepset`` may hold :class:`LazySepset`
        entries that keep a reference to ``ci_test`` and run CI tests when
        read. Call :func:`release_sepsets` (``release_sepsets(cg)``) once
        nothing needs them, to drop the CI test and store plain tuples
        (``run_cdnots`` does this itself).

    """

    #     assert type(data) == np.ndarray
    _check_alpha(alpha)
    assert ci_test is not None, "ci_test must be provided"
    skeleton_early_stop = bool(skeleton_early_stop) and stable
    freeze_ranking = (
        skeleton_early_stop if _freeze_ranking is None else bool(_freeze_ranking)
    )
    lazy = skeleton_early_stop and bool(_lazy_sepsets)

    def _stops(x, y):
        """Whether skeleton_early_stop may stop testing x - y once it is separated.

        Lag copies in a ``require_edge(..., quantifier="any")`` group are always searched
        fully: the end-of-depth veto keeps the copy with the smallest max p,
        and skipped tests could lower a copy's max p and change that choice.
        """
        return skeleton_early_stop and not (any_groups and any_groups.is_copy(x, y))

    no_of_var = cg.G.num_vars
    assert no_of_var % (num_lags + 1) == 0
    no_of_inst_var = no_of_var // (num_lags + 1)

    cg = copy_graph(cg)
    is_required = _required_checker(background_knowledge, cg, num_lags)
    kn_record = _KnowledgeRecord(no_of_inst_var)
    completer = _SepsetCompleter(ci_test, alpha) if lazy else None

    depth = -1
    pbar = tqdm(total=no_of_inst_var) if show_progress else None
    use_batch = (
        stable
        and hasattr(ci_test, "batch_test")
        and getattr(ci_test, "enable_batching", True)
    )

    def naive_remove_edge(x, y):
        edge = cg.G.get_edge(cg.G.nodes[x], cg.G.nodes[y])
        if edge is not None:
            cg.G.remove_edge(edge)
        edge = cg.G.get_edge(cg.G.nodes[y], cg.G.nodes[x])
        if edge is not None:
            cg.G.remove_edge(edge)

    def remove_edge(x, y):
        # Assumption: x < no_of_inst_var
        naive_remove_edge(x, y)
        if num_lags > 0:
            y_time_step = y // no_of_inst_var

            for i in range(num_lags - y_time_step):
                naive_remove_edge(
                    x + (i + 1) * no_of_inst_var, y + (i + 1) * no_of_inst_var
                )

    pvals = []
    parent_strengths = {}  # (x, y) -> min |stat| across depths, for sorting
    # Strengths the ranking reads: the live dict, or (freeze_ranking) a copy
    # taken at the start of each depth.
    rank = {"s": parent_strengths}

    def _sort_neighbors(neighbors, node):
        """Sort neighbors by cached test statistic strength (strongest first).

        Required neighbours are never tested, so they have no strength; they
        rank first, as untested required parents do in CDNOTS+.
        """
        strengths = rank["s"]
        if max_combinations is None or not strengths:
            return neighbors
        return sorted(
            neighbors,
            key=lambda n: (
                np.inf
                if is_required(node, n)
                else strengths.get((min(node, n), max(node, n)), 0)
            ),
            reverse=True,
        )

    def _update_strength(x, y, stat):
        """Track minimum |stat| for neighbor sorting."""
        val = abs(stat) if stat is not None and stat != 0 else 0
        key = (min(x, y), max(x, y))
        if key not in parent_strengths or val < parent_strengths[key]:
            parent_strengths[key] = val

    def _side(a, b):
        """Candidates for conditioning a - b on a's side, ranked."""
        neigh = cg.neighbors(a)
        return tuple(_sort_neighbors(np.delete(neigh, np.where(neigh == b)), a))

    def _reverse_visit(x, y):
        """Whether the full search would visit the pair again from y at this
        depth (a lag-0 pair seen first from x) and with which segments."""
        neigh_y = cg.neighbors(y)
        if y >= no_of_inst_var or y < x or len(neigh_y) < depth - 1:
            return []
        # Arguments typed as that visit passes them (a test may hash them).
        a, b = int(y), neigh_y[neigh_y == x][0]
        return [(a, b, _side(y, x), 0), (a, b, _side(x, y), 0)]

    def _add_lazy(x, y, segments, found):
        # At depth 0 the only conditioning set is (): a deferred test could
        # only re-run the empty-set test that separated the pair, and the
        # union can never gain a node, so record nothing lazily.
        if not segments or depth == 0:
            return
        entry = LazySepset(completer, segments, depth, max_combinations, found)
        append_value(cg.sepset, x, y, entry)
        append_value(cg.sepset, y, x, entry)

    stats = {"n_tests": 0}
    # Pairs found independent at the current depth (skeleton_early_stop).
    indep_now = set()

    while cg.max_degree() - 1 > depth:
        if max_degree is not None and _depth_reached(depth, max_degree):
            break

        depth += 1
        edge_removal = []
        indep_now.clear()
        if freeze_ranking:
            rank["s"] = dict(parent_strengths)
        # Unstable mode: removals of "require any" lag copies wait for the end
        # of the depth, where veto() keeps the smallest-max-p copy of a group.
        deferred_any = {}
        if show_progress:
            pbar.reset()

        if use_batch:
            # --- Batched path (stable mode + ci_test supports batch_test) ---
            # One batch_test call per (x, y) pair, unless the test certifies
            # that an answer does not depend on the rest of its batch
            # (_composition_invariant, e.g. ParCorr precision on NumPy). Then
            # the depth's tests go in chunks of about _BATCH_CHUNK tests made
            # of whole pairs: one call per pair pays a vectorised test's
            # per-call cost on batches of ~10, while one call per depth would
            # build multi-GB Python structures at high d (a d=50 hub with
            # degree 23 generates 600K+ tests at depth=5). Edge removals are
            # still deferred to the end of the depth (stable mode) and each
            # pair's results are read in pair order, as one call per pair did.
            # If a chunk's call raises, the pairs before the failing one have
            # not been cached, where one call per pair would have cached them.
            pair_results = {}
            lazy_batched = {}
            pending = []  # (x, y, specs) whose tests are in pending_tests
            pending_tests = []
            pending_pairs = set()
            certified = _composition_invariant(ci_test)
            # Non-lazy skeleton_early_stop updates strengths while reading a
            # pair's results; with a live ranking the next pair must see them.
            per_pair = skeleton_early_stop and not lazy and not freeze_ranking

            def _read_pair(x, y, batch, batch_results):
                # A pair's tests are never split to stop early (a vectorised
                # test pays per call, so that costs more than the sets it
                # saves); this reads the pair's slice of a chunk's results.
                # skeleton_early_stop then keeps only the results up to the
                # first independence (the rest are computed and counted in
                # n_tests, but ignored) and skips the reverse visit of a
                # separated lag-0 pair.
                tested = []
                separated = False
                stops = _stops(x, y)
                for spec, res in zip(batch, batch_results):
                    if separated and not lazy:
                        # Computed but past the first independence: keep
                        # its strength so the next depth ranks neighbours
                        # as lazy mode does (the ranking within this depth
                        # is frozen), drop only the sepset bookkeeping.
                        _update_strength(x, y, res[1])
                        continue
                    tested.append((spec, res))
                    if stops and res[0] > alpha:
                        indep_now.add(frozenset((x, y)))
                        separated = True

                if not tested:
                    return
                if lazy and frozenset((x, y)) in indep_now:
                    # The forward batch is kept whole; the reverse visit
                    # of a lag-0 pair is one batch, as the full search
                    # sends it.
                    rev = _reverse_visit(x, y)
                    sides = tuple(seg[2] for seg in rev)
                    if any(len(c) >= depth for c in sides) and (
                        max_combinations is None or max_combinations > 0
                    ):
                        a, b = rev[0][:2]
                        lazy_batched[(x, y)] = [(a, b, sides, None)]

                key = (x, y)
                pair_results[key] = ([], [])
                for (_, _, S, phase), res in tested:
                    pair_results[key][phase - 1].append((S, res))

            def _flush():
                nonlocal pending_tests
                if not pending:
                    return
                tests, pairs = pending_tests, list(pending)
                pending_tests = []  # a new list: the test may keep the old one
                pending.clear()
                pending_pairs.clear()
                results = list(ci_test.batch_test(tests))
                if len(results) != len(tests):
                    raise ValueError(
                        f"{type(ci_test).__name__}.batch_test returned "
                        f"{len(results)} results for {len(tests)} tests"
                    )
                pos = 0
                for x, y, batch in pairs:
                    _read_pair(x, y, batch, results[pos : pos + len(batch)])
                    pos += len(batch)

            for x in range(no_of_inst_var):
                neigh_x = cg.neighbors(x)
                if len(neigh_x) < depth - 1:
                    continue
                for y in neigh_x:
                    if background_knowledge is not None and (
                        background_knowledge.is_forbidden(cg.G.nodes[x], cg.G.nodes[y])
                        and background_knowledge.is_forbidden(
                            cg.G.nodes[y], cg.G.nodes[x]
                        )
                    ):
                        edge_removal.append((x, y))
                        # The removal below keeps a required pair.
                        if is_required(x, y):
                            kn_record.require(x, y)
                        else:
                            kn_record.forbid(x, y)
                        continue
                    if is_required(x, y):
                        kn_record.require(x, y)
                        continue  # kept regardless, so not tested (as in MCI)
                    if skeleton_early_stop:
                        pair = frozenset((x, y))
                        if pair in pending_pairs:
                            _flush()  # the forward visit decides this one
                        if pair in indep_now:
                            continue  # reverse visit of a pair already separated

                    pair_specs = []

                    neigh_x_noy = neigh_x[neigh_x != y]  # np.delete of the match
                    neigh_x_noy = _sort_neighbors(neigh_x_noy, x)
                    comb_iter = combinations(neigh_x_noy, depth)
                    if max_combinations is not None:
                        comb_iter = _cap_combinations(comb_iter, max_combinations)
                    for S in comb_iter:
                        pair_specs.append((x, y, S, 1))

                    neigh_y = cg.neighbors(y)
                    neigh_y_nox = neigh_y[neigh_y != x]  # np.delete of the match
                    neigh_y_nox = _sort_neighbors(neigh_y_nox, y)
                    comb_iter = combinations(neigh_y_nox, depth)
                    if max_combinations is not None:
                        comb_iter = _cap_combinations(comb_iter, max_combinations)
                    for S in comb_iter:
                        pair_specs.append((x, y, S, 2))

                    if not pair_specs:
                        continue
                    stats["n_tests"] += len(pair_specs)
                    if not certified:
                        # One call per pair, its results read as returned.
                        batch_results = ci_test.batch_test(
                            [(x, y, list(spec[2])) for spec in pair_specs]
                        )
                        _read_pair(x, y, pair_specs, batch_results)
                        # e.g. ParCorr once a pending device probe has run
                        certified = _composition_invariant(ci_test)
                        continue
                    pending.append((x, y, pair_specs))
                    pending_tests.extend((x, y, list(spec[2])) for spec in pair_specs)
                    if skeleton_early_stop:
                        pending_pairs.add(frozenset((x, y)))
                    if per_pair or len(pending_tests) >= _BATCH_CHUNK:
                        _flush()
            _flush()

            if show_progress:
                pbar.reset()
            for x in range(no_of_inst_var):
                if show_progress:
                    pbar.update()
                    pbar.set_description(f"Depth={depth}, working on node {x}")
                neigh_x = cg.neighbors(x)
                if len(neigh_x) < depth - 1:
                    continue
                for y in neigh_x:
                    key = (x, y)
                    if key not in pair_results:
                        continue
                    phase1_results, phase2_results = pair_results[key]
                    sepsets = set()

                    for S, (p, stat) in phase1_results:
                        if return_pvals:
                            pvals.append((x, y, S, p))
                        if any_groups:
                            any_groups.record(x, y, p, _abstained(ci_test, x, y, S))
                        _update_strength(x, y, stat)
                        if p > alpha:
                            if verbose:
                                print(f"{x} ind {y} | {S} with p-value {p:.6f}")
                            edge_removal.append((x, y))
                            for s in S:
                                sepsets.add(s)
                        else:
                            if verbose:
                                print(f"{x} dep {y} | {S} with p-value {p:.6f}")
                    append_value(cg.sepset, x, y, tuple(sepsets))
                    append_value(cg.sepset, y, x, tuple(sepsets))

                    for S, (p, stat) in phase2_results:
                        if return_pvals:
                            pvals.append((x, y, S, p))
                        if any_groups:
                            any_groups.record(x, y, p, _abstained(ci_test, x, y, S))
                        _update_strength(x, y, stat)
                        if p > alpha:
                            if verbose:
                                print(f"{x} ind {y} | {S} with p-value {p:.6f}")
                            edge_removal.append((x, y))
                            for s in S:
                                sepsets.add(s)
                        else:
                            if verbose:
                                print(f"{x} dep {y} | {S} with p-value {p:.6f}")
                    append_value(cg.sepset, x, y, tuple(sepsets))
                    append_value(cg.sepset, y, x, tuple(sepsets))
                    if key in lazy_batched:
                        _add_lazy(x, y, lazy_batched[key], sepsets)
            pair_results.clear()

        else:
            # --- Sequential path (non-stable or no batch_test) ---
            for x in range(no_of_inst_var):
                if show_progress:
                    pbar.update()
                if show_progress:
                    pbar.set_description(f"Depth={depth}, working on node {x}")
                neigh_x = cg.neighbors(x)
                if len(neigh_x) < depth - 1:
                    continue
                for y in neigh_x:
                    if is_required(x, y):
                        kn_record.require(x, y)
                        continue  # kept regardless, so not tested (as in MCI)
                    if skeleton_early_stop and frozenset((x, y)) in indep_now:
                        continue  # reverse visit of a pair already separated
                    knowledge_ban_edge = False
                    sepsets = set()
                    if background_knowledge is not None and (
                        background_knowledge.is_forbidden(cg.G.nodes[x], cg.G.nodes[y])
                        and background_knowledge.is_forbidden(
                            cg.G.nodes[y], cg.G.nodes[x]
                        )
                    ):
                        knowledge_ban_edge = True
                    if knowledge_ban_edge:
                        # Removed whatever the tests say; in stable mode they
                        # still run below (and are recorded).
                        kn_record.forbid(x, y, tested=stable)
                        if not stable:
                            remove_edge(x, y)
                            append_value(cg.sepset, x, y, ())
                            append_value(cg.sepset, y, x, ())
                            break
                        else:
                            edge_removal.append((x, y))

                    neigh_x_noy = np.delete(neigh_x, np.where(neigh_x == y))
                    neigh_x_noy = _sort_neighbors(neigh_x_noy, x)
                    edge_removed = False
                    stop_at = None
                    for comb_idx, S in enumerate(combinations(neigh_x_noy, depth)):
                        if (
                            max_combinations is not None
                            and comb_idx >= max_combinations
                        ):
                            break
                        p, stat = ci_test(x, y, list(S))
                        stats["n_tests"] += 1
                        _update_strength(x, y, stat)
                        if return_pvals:
                            pvals.append((x, y, S, p))
                        if any_groups:
                            any_groups.record(x, y, p, _abstained(ci_test, x, y, S))

                        if p > alpha:
                            if verbose:
                                print(f"{x} ind {y} | {S} with p-value {p:.6f}")
                            if not stable:
                                if any_groups and any_groups.is_copy(x, y):
                                    deferred_any.setdefault((x, y), S)
                                    edge_removed = True
                                    break
                                remove_edge(x, y)
                                append_value(cg.sepset, x, y, S)
                                append_value(cg.sepset, y, x, S)
                                edge_removed = True
                                break
                            else:
                                edge_removal.append((x, y))
                                for s in S:
                                    sepsets.add(s)
                                if _stops(x, y):
                                    indep_now.add(frozenset((x, y)))
                                    edge_removed = True
                                    stop_at = (1, comb_idx + 1)
                                    break
                        else:
                            if verbose:
                                print(f"{x} dep {y} | {S} with p-value {p:.6f}")
                    append_value(cg.sepset, x, y, tuple(sepsets))
                    append_value(cg.sepset, y, x, tuple(sepsets))
                    if edge_removed:
                        if lazy and stop_at is not None:
                            segs = [(x, y, tuple(neigh_x_noy), stop_at[1])]
                            segs += [(x, y, _side(y, x), 0)] + _reverse_visit(x, y)
                            _add_lazy(x, y, segs, sepsets)
                        continue

                    neigh_y = cg.neighbors(y)
                    neigh_y_nox = np.delete(neigh_y, np.where(neigh_y == x))
                    neigh_y_nox = _sort_neighbors(neigh_y_nox, y)
                    for comb_idx, S in enumerate(combinations(neigh_y_nox, depth)):
                        if (
                            max_combinations is not None
                            and comb_idx >= max_combinations
                        ):
                            break
                        p, stat = ci_test(x, y, list(S))
                        stats["n_tests"] += 1
                        _update_strength(x, y, stat)
                        if return_pvals:
                            pvals.append((x, y, S, p))
                        if any_groups:
                            any_groups.record(x, y, p, _abstained(ci_test, x, y, S))

                        if p > alpha:
                            if verbose:
                                print(f"{x} ind {y} | {S} with p-value {p:.6f}")
                            if not stable:
                                if any_groups and any_groups.is_copy(x, y):
                                    deferred_any.setdefault((x, y), S)
                                    break
                                remove_edge(x, y)
                                append_value(cg.sepset, x, y, S)
                                append_value(cg.sepset, y, x, S)
                                break
                            else:
                                edge_removal.append((x, y))
                                for s in S:
                                    sepsets.add(s)
                                if _stops(x, y):
                                    indep_now.add(frozenset((x, y)))
                                    stop_at = (2, comb_idx + 1)
                                    break
                        else:
                            if verbose:
                                print(f"{x} dep {y} | {S} with p-value {p:.6f}")
                    append_value(cg.sepset, x, y, tuple(sepsets))
                    append_value(cg.sepset, y, x, tuple(sepsets))
                    if lazy and stop_at is not None:
                        segs = [(x, y, tuple(neigh_y_nox), stop_at[1])]
                        _add_lazy(x, y, segs + _reverse_visit(x, y), sepsets)

        if show_progress:
            pbar.refresh()

        to_remove = list(set(edge_removal))
        keep_any = any_groups.veto(cg, to_remove) if any_groups else ()
        for x, y in to_remove:
            if is_required(x, y):
                continue
            if keep_any and AnyLagGroups._key(x, y) in keep_any:
                continue  # the last lag copy of a "require any" group
            remove_edge(x, y)
        if deferred_any:
            keep_any = any_groups.veto(cg, list(deferred_any))
            done = set()
            for (x, y), S in deferred_any.items():
                key = AnyLagGroups._key(x, y)
                if key in keep_any or key in done:
                    continue
                done.add(key)
                remove_edge(x, y)
                append_value(cg.sepset, x, y, S)
                append_value(cg.sepset, y, x, S)

    if show_progress:
        pbar.close()

    cg.skeleton_stats = stats
    kn_record.store(cg)
    if completer is not None:
        cg.sepset_completer = completer
    if return_pvals:
        return cg, pvals
    return cg


def skeleton_discovery_pervar(
    cg: CausalGraph,
    alpha: float,
    ci_test,
    max_combinations: int = 1,
    background_knowledge: BackgroundKnowledge | None = None,
    verbose: bool = False,
    show_progress: bool = True,
    return_pvals=False,
    max_degree=None,
    num_lags=0,
    *,
    include_C: bool = False,
    num_c_cols: int = 0,
    any_groups=None,
    rank_hook=None,
) -> CausalGraph:
    """Per-variable PC skeleton discovery (CDNOTS+ phase 1).

    Like PCMCI+'s run_pc_stable: for each target variable j, tests each
    candidate parent conditioning only on OTHER parents of j (not arbitrary
    neighbors from the full lag-embedded graph). This avoids over-conditioning
    from irrelevant lag-copies.

    Parents are sorted by test statistic strength after each conditioning
    dimension, so max_combinations=1 picks the strongest conditioning set.

    Parameters
    ----------
    cg : CausalGraph
        Initial fully-connected lag-embedded structure.
    alpha : float
        Significance level.
    ci_test : object
        CI test instance.
    max_combinations : int
        Max conditioning sets per edge per depth (default 1).
    background_knowledge : BackgroundKnowledge, optional
        Domain constraints on forbidden/required edges.
    verbose : bool
        If True, print each CI test result.
    show_progress : bool
        If True, show a tqdm progress bar.
    return_pvals : bool
        If True, also return all CI test results.
    max_degree : int, optional
        Max conditioning dimension.
    num_lags : int
        Number of lags in embedding.
    include_C, num_c_cols : bool, int
        Screen the lag-0 C nodes (the last ``num_c_cols`` of each slice) as
        candidate parents too. Off by default.
    any_groups : AnyLagGroups, optional
        ``require_edge(..., quantifier="any")`` groups, as in :func:`skeleton_discovery`.
    rank_hook : callable, optional
        ``rank_hook(j, val_min, unknown)`` is called once per target ``j``
        with the live strength map of its candidate parents and the set of
        parents with no full answer yet (e.g. for a reduced-conditioning plan
        that drops the currently weakest parents first).

    Returns
    -------
    CausalGraph
        Skeleton graph after per-variable discovery. If ``return_pvals``
        is True, returns ``(cg, pvals)`` instead. ``cg.parent_order`` ranks
        the surviving parents of each variable, strongest first; with a
        ``rank_hook``, ``cg.parent_strength`` holds their strengths
        (``{j: {parent: s}}``; 0 for a parent with no full answer, inf for one
        never tested).

    Notes
    -----
    With an :class:`~causalts.ci_tests.abstain.AbstainingCIT`, an answer
    that is not the requested full query is read asymmetrically: an
    independence on a reduced set removes the parent (separating set and
    p-value record: the set tested); a dependence on a reduced set, or an
    untestable query, keeps the parent and updates no strength or record. A
    parent with no full answer ranks last.
    """
    _check_alpha(alpha)
    assert ci_test is not None

    no_of_var = cg.G.num_vars
    assert no_of_var % (num_lags + 1) == 0
    no_of_inst_var = no_of_var // (num_lags + 1)

    cg = copy_graph(cg)
    is_required = _required_checker(background_knowledge, cg, num_lags)
    kn_record = _KnowledgeRecord(no_of_inst_var)
    pbar = tqdm(total=no_of_inst_var) if show_progress else None
    pvals = []

    def naive_remove_edge(x, y):
        edge = cg.G.get_edge(cg.G.nodes[x], cg.G.nodes[y])
        if edge is not None:
            cg.G.remove_edge(edge)
        edge = cg.G.get_edge(cg.G.nodes[y], cg.G.nodes[x])
        if edge is not None:
            cg.G.remove_edge(edge)

    def remove_edge(x, y):
        """Remove edge x->y and all its time-shifted copies."""
        naive_remove_edge(x, y)
        if num_lags > 0:
            # Both x and y can be lagged; find the max time step
            x_step = x // no_of_inst_var
            y_step = y // no_of_inst_var
            max_step = max(x_step, y_step)
            for i in range(1, num_lags - max_step + 1):
                nx = x + i * no_of_inst_var
                ny = y + i * no_of_inst_var
                if nx < no_of_var and ny < no_of_var:
                    naive_remove_edge(nx, ny)

    # Per-variable skeleton: each variable j is processed independently
    # with its own parent list, matching PCMCI+'s run_pc_stable. LAGGED
    # parents (tau >= 1) are tested here, and so are the lag-0 C nodes: C is
    # exogenous (it can only be a cause), so it is screened with the past.
    # Other contemporaneous edges are handled in Phase 2 (MCI). Edge removals
    # are deferred until ALL variables are processed so that each variable
    # starts from the same initial graph.
    c_start = no_of_inst_var - num_c_cols if include_C else no_of_inst_var

    # Cache initial candidate parents for each variable BEFORE any removals.
    initial_parents = {}
    for j in range(no_of_inst_var):
        initial_parents[j] = [p for p in cg.neighbors(j) if p >= no_of_inst_var]
        if j < c_start:
            initial_parents[j] += [
                p for p in cg.neighbors(j) if c_start <= p < no_of_inst_var
            ]

    # Per-variable results: surviving parents after PC testing
    surviving_parents = {}
    parent_strength = {}

    for j in range(no_of_inst_var):
        if show_progress:
            pbar.update()
            pbar.set_description(f"Per-var skeleton, node {j}")

        parents = list(initial_parents[j])
        val_min = {p: np.inf for p in parents}
        unknown = set()  # parents with no full answer yet
        if rank_hook is not None:
            rank_hook(j, val_min, unknown)
        max_d = max_degree if max_degree is not None else len(parents)

        for conds_dim in _conds_dims(max_d, max_degree):
            if len(parents) - 1 < conds_dim:
                break

            nonsig_parents = []

            for parent in list(parents):
                if background_knowledge is not None and (
                    background_knowledge.is_forbidden(cg.G.nodes[parent], cg.G.nodes[j])
                    and background_knowledge.is_forbidden(
                        cg.G.nodes[j], cg.G.nodes[parent]
                    )
                ):
                    nonsig_parents.append(parent)
                    kn_record.forbid(parent, j)
                    continue
                if is_required(parent, j):
                    kn_record.require(parent, j)
                    continue  # always keep required edges — skip CI testing

                other_parents = [p for p in parents if p != parent]

                for comb_idx, S in enumerate(combinations(other_parents, conds_dim)):
                    if comb_idx >= max_combinations:
                        break

                    p_val, stat = ci_test(parent, j, list(S))
                    part = _partial_answer(ci_test, S, p_val, alpha)
                    if part is False:
                        unknown.add(parent)
                        continue
                    if part is not None:
                        if return_pvals:
                            pvals.append((j, parent, part, p_val))
                        if any_groups:
                            any_groups.record(parent, j, p_val)
                        if verbose:
                            print(
                                f"  {parent} ind {j} | {list(part)} (reduced from "
                                f"{list(S)}) p={p_val:.6f} [dim={conds_dim}]"
                            )
                        nonsig_parents.append(parent)
                        append_value(cg.sepset, parent, j, part)
                        append_value(cg.sepset, j, parent, part)
                        break
                    if return_pvals:
                        # (effect, cause, cond, p), matching build_pvalue_matrix's
                        # convention and the plain (non-per-var) skeleton function
                        # above -- NOT the (X, Y) argument order ci_test was called
                        # with.
                        pvals.append((j, parent, S, p_val))
                    if any_groups:
                        any_groups.record(parent, j, p_val)

                    s = abs(stat) if stat is not None and stat != 0 else 0
                    val_min[parent] = min(val_min[parent], s)

                    if p_val > alpha:
                        if verbose:
                            print(
                                f"  {parent} ind {j} | {list(S)} "
                                f"p={p_val:.6f} [dim={conds_dim}]"
                            )
                        nonsig_parents.append(parent)
                        append_value(cg.sepset, parent, j, S)
                        append_value(cg.sepset, j, parent, S)
                        break
                    else:
                        if verbose:
                            print(
                                f"  {parent} dep {j} | {list(S)} "
                                f"p={p_val:.6f} [dim={conds_dim}]"
                            )

            for parent in nonsig_parents:
                if parent in parents:
                    parents.remove(parent)
                    val_min.pop(parent, None)

            parents.sort(key=_rank_key(val_min, unknown), reverse=True)

        surviving_parents[j] = list(parents)  # strongest first, as PCMCI ranks them
        parent_strength[j] = {
            p: 0.0 if (p in unknown and val_min[p] == np.inf) else val_min[p]
            for p in parents
        }

    # Apply all removals at once (after all variables processed). Lag-0
    # edges other than C's are untouched here — handled in Phase 2 (MCI).
    keep_any = ()
    if any_groups:
        keep_any = any_groups.veto(
            cg,
            [
                (parent, j)
                for j in range(no_of_inst_var)
                for parent in initial_parents[j]
                if parent not in set(surviving_parents[j])
            ],
        )
    for j in range(no_of_inst_var):
        keep = set(surviving_parents[j])
        for parent in initial_parents[j]:
            if parent not in keep:
                if keep_any and AnyLagGroups._key(parent, j) in keep_any:
                    # the last lag copy of a "require any" group: ranked
                    # first, so a max_conds_py cap never drops it from the
                    # effect's MCI conditioning sets
                    surviving_parents[j] = [parent] + list(surviving_parents[j])
                    parent_strength[j][parent] = np.inf
                    continue
                remove_edge(parent, j)
    # The ranking is what max_conds_py / max_conds_px truncate in phase 2;
    # graph neighbours alone come back in node order.
    cg.parent_order = surviving_parents
    if rank_hook is not None:
        cg.parent_strength = parent_strength
    kn_record.store(cg)

    if show_progress:
        pbar.close()

    if return_pvals:
        return cg, pvals
    return cg


def mci_skeleton(
    cg: CausalGraph,
    ci_test,
    alpha: float,
    lagged_parents: dict,
    num_lags: int = 0,
    include_C: bool = True,
    num_c_cols: int = 1,
    max_conds_py: int | None = None,
    max_conds_px: int | None = None,
    verbose: bool = False,
    show_progress: bool = True,
    return_pvals: bool = False,
    no_of_var_ext: int | None = None,
    background_knowledge=None,
    *,
    legacy_mci_conds: bool = False,
    lags: list | None = None,
    any_groups=None,
) -> CausalGraph:
    """MCI skeleton pruning (phase 2 of CDNOTS+).

    Like PCMCI+ phase 2: for each edge (parent -> j), tests conditioning
    on subsets of OTHER parents of j (from phase 1), iterating through
    all conditioning set sizes with max_combinations=inf. Lagged parents
    of the tested parent are always included as base conditions.

    This is a full per-variable PC on the restricted graph from phase 1.

    Parameters
    ----------
    cg : CausalGraph
        CausalGraph from phase 1 skeleton discovery.
    ci_test : object
        Conditional independence test.
    alpha : float
        Significance threshold.
    lagged_parents : dict
        Mapping ``{j: [list of neighbor indices]}`` from phase 1.
    num_lags : int
        Number of lags in embedding.
    include_C : bool
        Whether C node is present.
    num_c_cols : int
        Number of C columns.
    max_conds_py : int, optional
        Max parents of Y to include in base conditions.
    max_conds_px : int, optional
        Max parents of X to include in base conditions.
    verbose : bool
        If True, print each CI test result.
    show_progress : bool
        If True, show a tqdm progress bar.
    return_pvals : bool
        If True, also return all CI test results.
    no_of_var_ext : int, optional
        Upper bound for shifted-parent column indices: the column count of
        ``ci_test.data``. ``run_cdnots_plus`` deepens that array (see
        ``lags``) so shifted parents beyond the window's deepest lag are
        accessible, matching PCMCI+'s ability to condition on variables
        beyond tau_max.
    background_knowledge : BackgroundKnowledge, optional
        A required edge (or one whose shifted copy is required) is kept
        without CI tests, so it has no MCI p-value; it ranks first as a
        conditioning candidate, as in phase 1.
    legacy_mci_conds : bool
        If True, restore the pre-alignment conditioning rule that dropped
        every lag-copy of X from Y's parent set and every lag-copy of Y
        from X's shifted parent set. The default (False) matches PCMCI+,
        which drops only the tested node itself.
    lags : list of int, optional
        Lag of each slice of ``ci_test.data``, the window's own lags first
        (``[0] + lag_list``, then the deeper ones). Needed only for a gapped
        ``lag_list``, where slice position and lag differ: a parent's
        lagged parents are shifted by its real lag, and dropped if that lag
        has no slice. Defaults to contiguous lags.
    any_groups : AnyLagGroups, optional
        ``require_edge(..., quantifier="any")`` groups, as in :func:`skeleton_discovery`.

    Returns
    -------
    CausalGraph
        Pruned skeleton graph. If ``return_pvals`` is True, returns
        ``(cg, pvals)`` instead.
    """
    no_of_var = cg.G.num_vars
    assert no_of_var % (num_lags + 1) == 0
    no_of_inst_var = no_of_var // (num_lags + 1)
    if no_of_var_ext is None:
        no_of_var_ext = no_of_var
    if lags is None or list(lags) == list(range(len(lags))):
        slice_lag = None  # slice position == lag
    else:
        slice_lag = list(lags)
        lag_slice = {lag: s for s, lag in enumerate(slice_lag)}

    # c_start: first C column index within a lag slice; nodes >= c_start are C nodes
    c_start = no_of_inst_var - num_c_cols if include_C else no_of_inst_var

    cg = copy_graph(cg)
    is_required = _required_checker(background_knowledge, cg, num_lags)
    kn_record = _KnowledgeRecord(no_of_inst_var)
    pbar = tqdm(total=no_of_inst_var) if show_progress else None
    pvals = []

    def naive_remove_edge(x, y):
        edge = cg.G.get_edge(cg.G.nodes[x], cg.G.nodes[y])
        if edge is not None:
            cg.G.remove_edge(edge)
        edge = cg.G.get_edge(cg.G.nodes[y], cg.G.nodes[x])
        if edge is not None:
            cg.G.remove_edge(edge)

    def remove_edge(x, y):
        naive_remove_edge(x, y)
        if num_lags > 0:
            x_step = x // no_of_inst_var
            y_step = y // no_of_inst_var
            max_step = max(x_step, y_step)
            for i in range(1, num_lags - max_step + 1):
                nx = x + i * no_of_inst_var
                ny = y + i * no_of_inst_var
                if nx < no_of_var and ny < no_of_var:
                    naive_remove_edge(nx, ny)

    def _is_c_node(idx):
        """Return True if node index idx is a C column (in any lag slice)."""
        return idx % no_of_inst_var >= c_start

    def _is_lag0_c(idx):
        """Return True if node index idx is a C column of the lag-0 slice."""
        return c_start <= idx < no_of_inst_var

    # Phase 2: per-DEPTH (breadth-first) skeleton — matches PCMCI+'s approach.
    # At each conditioning depth, all (parent→j) pairs across ALL variables are
    # tested before any edges are removed. This ensures every test at depth k
    # sees the same graph state, avoiding the per-variable bias where early
    # variables deplete the conditioning pool for later ones.

    # --- Initialise per-variable state ---
    all_parents = {}  # {j: [current parent indices]}
    all_contemp = {}  # {j: [current contemp parent indices]}
    all_val_min = {}  # {j: {p: min |stat|}}
    all_unknown = {}  # {j: parents with no full answer yet}
    all_base_j = {}  # {j: base lagged conditions for Y}

    # Pairs forbidden in both directions go before any test, as in
    # skeleton_discovery. Phase 1 screens only lagged and C parents, so a
    # contemporaneous pair would otherwise survive and condition other tests.
    # A pair whose shift class holds a required copy stays: remove_edge would
    # delete that copy too.
    if background_knowledge is not None:
        nodes = cg.G.nodes
        for j in range(no_of_inst_var):
            for p in list(cg.neighbors(j)):
                if (
                    background_knowledge.is_forbidden(nodes[p], nodes[j])
                    and background_knowledge.is_forbidden(nodes[j], nodes[p])
                    and not is_required(p, j)
                ):
                    remove_edge(p, j)
                    kn_record.forbid(p, j)

    for j in range(no_of_inst_var):
        if _is_c_node(j):
            continue
        # C nodes are tested as parents too (they can only be causes), but
        # never enter the contemporaneous conditioning subsets: they are
        # always conditioned on through the base set below.
        p_list = [p for p in cg.neighbors(j) if not _is_c_node(p) or _is_lag0_c(p)]
        all_parents[j] = p_list
        all_val_min[j] = {p: np.inf for p in p_list}
        all_unknown[j] = set()
        all_contemp[j] = [p for p in p_list if p < no_of_inst_var and not _is_lag0_c(p)]
        base_j = [p for p in lagged_parents.get(j, []) if not _is_c_node(p)]
        if max_conds_py is not None:
            base_j = base_j[:max_conds_py]
        # Include C-node parents discovered in phase 1 in the base conditioning
        # set. Without this, MCI never conditions on C, so C-mediated spurious
        # paths (X ← C → Y) are never blocked in phase 2.
        c_parents_j = [p for p in cg.neighbors(j) if _is_c_node(p)]
        all_base_j[j] = base_j + c_parents_j

    # --- Per-depth loop ---
    conds_dim = 0
    while True:
        if show_progress:
            pbar.set_description(f"MCI phase 2, depth {conds_dim}")

        removals = []  # (parent, j, sepset) — collected globally before any removal
        tested_any = False

        for j in range(no_of_inst_var):
            if _is_c_node(j):
                continue

            parents = all_parents[j]
            contemp = all_contemp[j]
            val_min = all_val_min[j]
            base_j = all_base_j[j]

            for parent in list(parents):
                if is_required(parent, j):
                    kn_record.require(parent, j)
                    # Kept whatever the test says, so not tested (as in phase
                    # 1); its val_min stays inf, so it ranks first as a
                    # conditioning candidate, again as in phase 1.
                    continue
                parent_inst = parent % no_of_inst_var
                parent_lag = parent // no_of_inst_var

                # Use pre-sorted order of `contemp` (sorted at end of previous
                # depth) — do NOT re-sort mid-depth (same fix as phase 1).
                other_contemp = [p for p in contemp if p != parent]

                if conds_dim > len(other_contemp):
                    continue  # not enough contemporaneous conditions for this parent

                tested_any = True

                # Drop the tested node itself from Y's lagged parents. PCMCI+
                # (tigramite ``_run_pcalg_test``) excludes only the exact node
                # ``(i, -abstau)``; ``legacy_mci_conds`` restores the older
                # CDNOTS+ behaviour of dropping every lag-copy of X's variable,
                # which under-conditions on autocorrelated series.
                if legacy_mci_conds:
                    base_for_this = [
                        p for p in base_j if p % no_of_inst_var != parent_inst
                    ]
                else:
                    base_for_this = [p for p in base_j if p != parent]

                base_conds_x = []
                for p in lagged_parents.get(parent_inst, []):
                    p_inst = p % no_of_inst_var
                    p_lag = p // no_of_inst_var
                    if slice_lag is None:
                        shifted_slot = p_lag + parent_lag
                    else:
                        shifted_slot = lag_slice.get(
                            slice_lag[parent_lag] + slice_lag[p_lag]
                        )
                        if shifted_slot is None:
                            continue
                    # PCMCI+ keeps every shifted lagged parent of X, including
                    # lag-copies of Y (the shift can never produce (j, 0)).
                    # Legacy CDNOTS+ dropped them all.
                    if legacy_mci_conds and p_inst == j:
                        continue
                    if not _is_c_node(p_inst):
                        shifted_idx = p_inst + shifted_slot * no_of_inst_var
                        if shifted_idx < no_of_var_ext and shifted_idx != j:
                            base_conds_x.append(shifted_idx)
                if max_conds_px is not None:
                    base_conds_x = base_conds_x[:max_conds_px]

                for S in combinations(other_contemp, conds_dim):
                    Z = list(S)
                    Z += [p for p in base_for_this if p not in Z]
                    Z += [p for p in base_conds_x if p not in Z]

                    p_val, stat = ci_test(parent, j, Z)
                    part = _partial_answer(ci_test, Z, p_val, alpha)
                    if part is False:
                        all_unknown[j].add(parent)
                        continue
                    if part is not None:
                        if return_pvals:
                            pvals.append((j, parent, part, p_val))
                        if any_groups:
                            any_groups.record(parent, j, p_val)
                        if verbose:
                            print(
                                f"  MCI: {parent} ind {j} | {list(part)} (reduced "
                                f"from {list(Z)}) p={p_val:.6f} [dim={conds_dim}]"
                            )
                        removals.append((parent, j, part))
                        append_value(cg.sepset, parent, j, part)
                        append_value(cg.sepset, j, parent, part)
                        break
                    if return_pvals:
                        # (effect, cause, cond, p) -- see the matching fix/comment
                        # in skeleton_discovery_pervar above.
                        pvals.append((j, parent, tuple(Z), p_val))
                    if any_groups:
                        any_groups.record(parent, j, p_val)

                    s = abs(stat) if stat is not None and stat != 0 else 0
                    val_min[parent] = min(val_min[parent], s)

                    if p_val > alpha:
                        if verbose:
                            print(
                                f"  MCI: {parent} ind {j} | {list(Z)} "
                                f"p={p_val:.6f} [dim={conds_dim}]"
                            )
                        removals.append((parent, j, tuple(Z)))
                        append_value(cg.sepset, parent, j, tuple(Z))
                        append_value(cg.sepset, j, parent, tuple(Z))
                        break
                    else:
                        if verbose:
                            print(
                                f"  MCI: {parent} dep {j} | {list(Z)} "
                                f"p={p_val:.6f} [dim={conds_dim}]"
                            )

        # --- Apply all removals at once (stable / breadth-first) ---
        keep_any = (
            any_groups.veto(cg, [(pa, j) for pa, j, _ in removals])
            if any_groups
            else ()
        )
        for parent, j, _ in removals:
            if keep_any and AnyLagGroups._key(parent, j) in keep_any:
                continue  # the last lag copy of a "require any" group
            if parent in all_parents.get(j, []):
                all_parents[j].remove(parent)
                all_val_min[j].pop(parent, None)
                if parent in all_contemp.get(j, []):
                    all_contemp[j].remove(parent)
                # A removed C parent leaves the base set; lagged parents stay,
                # as in PCMCI+ (the base is fixed by phase 1).
                if _is_c_node(parent) and parent in all_base_j.get(j, []):
                    all_base_j[j].remove(parent)
            # Contemporaneous edges are undirected: also remove j from parent's lists
            if parent < no_of_inst_var:
                if j in all_parents.get(parent, []):
                    all_parents[parent].remove(j)
                    all_val_min[parent].pop(j, None)
                    if j in all_contemp.get(parent, []):
                        all_contemp[parent].remove(j)
            remove_edge(parent, j)

        # Re-sort all variables by updated strength
        for j in range(no_of_inst_var):
            if _is_c_node(j):
                continue
            key = _rank_key(all_val_min[j], all_unknown[j])
            all_parents[j].sort(key=key, reverse=True)
            all_contemp[j].sort(key=key, reverse=True)

        if not tested_any:
            break
        conds_dim += 1

    if show_progress:
        pbar.close()
    kn_record.store(cg)

    if return_pvals:
        return cg, pvals
    return cg


def lag_verification_pass(
    cg: CausalGraph,
    ci_test,
    alpha: float,
    num_lags: int,
    include_C: bool = True,
    num_c_cols: int = 1,
    verbose: bool = False,
    alpha_lv: float | None = None,
    background_knowledge=None,
) -> tuple:
    """Multi-lag redundancy test: remove spurious lags between the same variable pair.

    Only activates for variable pairs that have **2 or more surviving lagged
    skeleton edges** (multi-lag pairs). For each such pair and each lag τ, tests
    whether that lag is **rendered redundant** by the other lags of the same
    variable in the pair:

        X_j(t-τ) ⊥? X_i(t) | { X_j at other lags of this pair, other_parents }

    Removal (spurious): p > alpha_lv — lag τ is independent of X_i(t) once
    we condition on the other lags of X_j. It is an autocorrelation artifact
    (e.g. X_j(t-3) → X_j(t-2) → X_i(t) makes lag-3 look causal when lag-2 is
    the true cause; conditioning on X_j(t-2) renders X_j(t-3) redundant).

    Keep (genuine): p ≤ alpha_lv — lag τ retains a direct association with
    X_i(t) even after accounting for all other lags of X_j in the pair.

    This avoids the collider-bias problem of CEDAR's Condition 2 (which conditions on
    X_i(t-1), a descendant of X_j(t-τ-1) for genuine lag-τ edges, opening
    spurious paths). Here we condition only on other lags of the **cause**
    variable, not the effect variable's history.

    Single-lag pairs are left untouched. With an
    :class:`~causalts.ci_tests.abstain.AbstainingCIT`, an answer on a reduced
    set that dropped one of the other lags is no answer (the lag stays); a
    :class:`~causalts.ci_tests.abstain.ReducingCIT` is asked to keep them.

    Parameters
    ----------
    cg : CausalGraph
        Skeleton CausalGraph (undirected). Modified on a deep copy.
    ci_test : object
        CI test instance with ``ci_test.data`` already set.
    alpha : float
        Main significance level (fallback when alpha_lv is None).
    num_lags : int
        Number of lags in the causal graph embedding.
    include_C : bool
        Whether the C (time-index) node is present.
    num_c_cols : int
        Number of C columns.
    verbose : bool
        Print each removal decision.
    alpha_lv : float, optional
        Significance level for the redundancy test. A lag is removed
        when p > alpha_lv (independent = redundant). Defaults to ``alpha / 5``.
    background_knowledge : BackgroundKnowledge, optional
        Required edges are neither tested nor removed; they still enter the
        other lags' conditioning sets.

    Returns
    -------
    cg : CausalGraph
        Updated skeleton with spurious lags removed.
    stats : dict
        Dictionary with keys ``n_multilag_pairs``, ``n_edges_tested``,
        ``n_edges_removed``, ``n_ci_tests``, ``runtime_s``.
    """
    from collections import defaultdict

    if alpha_lv is None:
        alpha_lv = alpha / 5

    t0 = time.perf_counter()
    cg = copy_graph(cg)
    is_required = _required_checker(background_knowledge, cg, num_lags)

    no_of_var = cg.G.num_vars
    no_of_inst_var = no_of_var // (num_lags + 1)
    # c_start: first C column index within a lag slice
    c_start = (no_of_inst_var - num_c_cols) if include_C else no_of_inst_var

    def _is_c_node(idx):
        return idx % no_of_inst_var >= c_start

    n_edges_tested = 0
    n_edges_removed = 0
    n_ci_tests = 0
    edges_to_remove = []

    def naive_remove(x, y):
        e = cg.G.get_edge(cg.G.nodes[x], cg.G.nodes[y])
        if e is not None:
            cg.G.remove_edge(e)
        e = cg.G.get_edge(cg.G.nodes[y], cg.G.nodes[x])
        if e is not None:
            cg.G.remove_edge(e)

    def remove_edge(x, y):
        naive_remove(x, y)
        if num_lags > 0:
            max_step = max(x // no_of_inst_var, y // no_of_inst_var)
            for k in range(1, num_lags - max_step + 1):
                nx, ny = x + k * no_of_inst_var, y + k * no_of_inst_var
                if nx < no_of_var and ny < no_of_var:
                    naive_remove(nx, ny)

    # Step 1: find variable pairs (i, j) with 2+ lagged skeleton edges.
    pair_to_lags = defaultdict(list)  # (x, j) -> [(tau, y_node_idx), ...]
    for x in range(no_of_inst_var):
        if _is_c_node(x):
            continue
        for y in list(cg.neighbors(x)):
            if y < no_of_inst_var or _is_c_node(y):
                continue
            j = y % no_of_inst_var
            tau = y // no_of_inst_var
            pair_to_lags[(x, j)].append((tau, y))

    multi_lag_pairs = {k: v for k, v in pair_to_lags.items() if len(v) >= 2}
    n_multilag_pairs = len(multi_lag_pairs)

    # Step 2: for each lag in each multi-lag pair, test whether it is redundant
    # given the other lags of the same variable.
    for (x, j), lag_list in multi_lag_pairs.items():
        y_nodes = [y for _, y in lag_list]  # all lag-node indices for X_j → X_i

        # Other lagged parents of X_i(t) from the skeleton (excluding X_j lags):
        # condition on these to block alternative causal paths X_j(t-τ)→X_k→X_i.
        other_parents = [
            n
            for n in cg.neighbors(x)
            if n >= no_of_inst_var and not _is_c_node(n) and n not in y_nodes
        ]
        # Surviving lag-0 C neighbours too: otherwise lags created only by a
        # shared trend or season are never explained away.
        other_parents += [
            n for n in cg.neighbors(x) if n < no_of_inst_var and _is_c_node(n)
        ]

        for tau, y in lag_list:
            if is_required(x, y):
                continue
            # Conditioning set: the OTHER lags of X_j in this pair + other parents.
            other_y = [n for n in y_nodes if n != y]
            cond_set = other_y + other_parents

            n_edges_tested += 1
            n_ci_tests += 1
            protect = getattr(ci_test, "set_protected", None)
            if protect is not None:
                protect(other_y)  # the reducer keeps the other lags
            try:
                p, _ = ci_test(y, x, cond_set)
            finally:
                if protect is not None:
                    protect(())
            oc = last_outcome(ci_test)
            if (
                oc is not None
                and oc.status == "reduced"
                and not set(other_y) <= set(oc.tested)
            ):
                # A reduced set without the other lags no longer asks whether
                # this lag is redundant given them: no answer, keep the lag.
                continue

            if p > alpha_lv:
                # X_j(t-τ) becomes independent of X_i(t) given the other lags
                # of X_j → this lag is redundant (spurious autocorrelation artifact).
                edges_to_remove.append((x, y))
                n_edges_removed += 1
                if verbose:
                    print(
                        f"MultiLagVerify: remove X[{j}](t-{tau}) — X[{x}](t)"
                        f"  [p={p:.4f} > {alpha_lv:.4f}, redundant given"
                        f" other lags {[n // no_of_inst_var for n in other_y]}]"
                    )

    for x, y in edges_to_remove:
        if (
            cg.G.get_edge(cg.G.nodes[x], cg.G.nodes[y]) is not None
            or cg.G.get_edge(cg.G.nodes[y], cg.G.nodes[x]) is not None
        ):
            remove_edge(x, y)

    stats = {
        "n_multilag_pairs": n_multilag_pairs,
        "n_edges_tested": n_edges_tested,
        "n_edges_removed": n_edges_removed,
        "n_ci_tests": n_ci_tests,
        "runtime_s": time.perf_counter() - t0,
    }
    return cg, stats


def _remove_forbidden_c_edge(cg, c_idx, c_node, x_node):
    """Drop a C - X edge that survived the CI tests but is forbidden.

    The pair is recorded in ``cg.knowledge_removed`` so the collider step does
    not read the placeholder empty sepset as a statistical separation.
    """
    _remove_knowledge_edge(cg, c_idx, cg.G.nodes.index(x_node))


def _remove_knowledge_edge(cg, a, b):
    """Drop the a - b adjacency because background knowledge rules it out.

    The pair is recorded in ``cg.knowledge_removed`` so the collider step does
    not read the placeholder empty sepset as a statistical separation.
    """
    nodes = cg.G.nodes
    cg.G.remove_edge(cg.G.get_edge(nodes[a], nodes[b]))
    append_value(cg.sepset, a, b, ())
    append_value(cg.sepset, b, a, ())
    if not hasattr(cg, "knowledge_removed"):
        cg.knowledge_removed = set()
    cg.knowledge_removed.update({(a, b), (b, a)})


def c_lag_cnst(
    cgg,
    num_lags=0,
    include_C=True,
    num_c_cols=1,
    background_knowledge=None,
    forbidden_ancestor_pairs=None,
):
    """Adjust the causal graph by orienting edges based on lagged variables.

    Parameters
    ----------
    cgg : CausalGraph
        The causal graph object to modify.
    num_lags : int
        Number of lagged variables to consider.
    include_C : bool
        Whether the time index variable C is included in the data.
    num_c_cols : int
        Number of C columns (nonstationarity indicators). Default 1.
    background_knowledge : BackgroundKnowledge, optional
        C can only be a cause, so a C - X edge whose C -> X is forbidden (and
        not required) is removed instead of oriented. Same-slice edges the
        knowledge decides are oriented (see :func:`_orient_by_knowledge`).
    forbidden_ancestor_pairs : list, optional
        Resolved forbidden-ancestor pairs; a knowledge orientation that would
        complete one of these paths is skipped, as in Meek.

    Returns
    -------
    CausalGraph
        Modified causal graph with directed edges based on lag constraints.
    """
    no_of_var = cgg.G.num_vars
    assert no_of_var % (num_lags + 1) == 0
    num_of_inst_vars = no_of_var // (num_lags + 1)
    cg = copy_graph(cgg)

    if include_C:
        for time_index in range(num_lags + 1):
            for c_col in range(num_c_cols):
                c_indx_id = (time_index + 1) * num_of_inst_vars - num_c_cols + c_col
                # orient the direction from c_indx to X
                c_node = cg.G.nodes[c_indx_id]
                for i in cg.G.get_adjacent_nodes(c_node):
                    if (
                        background_knowledge is not None
                        and background_knowledge.is_forbidden(c_node, i)
                        and not background_knowledge.is_required(c_node, i)
                    ):
                        _remove_forbidden_c_edge(cg, c_indx_id, c_node, i)
                    else:
                        cg.G.add_directed_edge(c_node, i)

    if num_lags > 0:
        for t in range(num_lags):
            for i in range(
                num_of_inst_vars * t,
                num_of_inst_vars * (t + 1),
            ):
                for j in range(
                    num_of_inst_vars * (t + 1), num_of_inst_vars * (num_lags + 1)
                ):
                    if cg.G.is_adjacent_to(
                        cg.G.nodes[i],
                        cg.G.nodes[j],
                    ):
                        cg.G.add_directed_edge(
                            cg.G.nodes[j],
                            cg.G.nodes[i],
                        )
    if background_knowledge is not None:
        _orient_by_knowledge(
            cg,
            background_knowledge,
            num_lags,
            num_of_inst_vars,
            forbidden_ancestor_pairs,
        )
    return cg


def _remove_knowledge_class(cg, x, y, num_of_inst_vars, n_copies, knowledge, reason):
    """Remove every lag copy of the same-slice pair (x, y) (see
    :func:`_orient_by_knowledge`); raise if a copy is required either way.
    ``(x, y, reason)`` is appended to ``cg.knowledge_dropped`` (x -> y the
    refused allowed direction), which the result reports."""
    nodes = cg.G.nodes
    copies = [
        (x + k * num_of_inst_vars, y + k * num_of_inst_vars) for k in range(n_copies)
    ]
    for cx, cy in copies:
        if knowledge.is_required(nodes[cx], nodes[cy]) or knowledge.is_required(
            nodes[cy], nodes[cx]
        ):
            raise ValueError(
                f"background knowledge forbids {nodes[cy].get_name()} -> "
                f"{nodes[cx].get_name()} and the allowed "
                f"{nodes[cx].get_name()} -> {nodes[cy].get_name()} would close "
                "a directed cycle or complete a forbidden-ancestor path, but a "
                "copy of the pair is required, so no graph satisfies it"
            )
    for cx, cy in copies:
        if cg.G.get_edge(nodes[cx], nodes[cy]) is not None:
            _remove_knowledge_edge(cg, cx, cy)
    if not hasattr(cg, "knowledge_dropped"):
        cg.knowledge_dropped = []
    cg.knowledge_dropped.append((x, y, reason))


def _orient_by_knowledge(
    cg, background_knowledge, num_lags, num_of_inst_vars, forbidden_ancestor_pairs=None
):
    """Orient the same-slice edges background knowledge decides, with lag copies.

    An undirected x - y becomes x -> y when x -> y is required or y -> x is
    forbidden (and the knowledge does not also point the other way), as in
    causal-learn's ``orient_by_background_knowledge`` after the PC skeleton.
    Without this a required contemporaneous edge stayed unoriented: the later
    steps only refuse the opposite direction. The orientation is copied onto
    the time-shifted pairs later in the window where ``lag_copy_allowed``
    permits, as Meek does. Like Meek, it skips an orientation that would
    complete a forbidden-ancestor path. Required edges are oriented first.

    An orientation implied only by a forbid (y -> x forbidden, so x -> y) can
    be refused when x -> y would close a directed cycle or complete a
    forbidden-ancestor path (possible when the skeleton keeps an extra
    adjacency). Leaving x - y undirected would still permit the forbidden
    y -> x, so the adjacency is removed instead, with every lag copy in its
    shift class to keep the window time-invariant. Removal is the only graph
    the knowledge allows; if a copy of the class is also required, no such
    graph exists and a ``ValueError`` is raised.
    """
    from .meek import (
        completes_forbidden_path,
        lag_copy_allowed,
        reaches,
        rebuild_dpath,
    )

    nodes = cg.G.nodes

    def _points(a, b):
        return background_knowledge.is_required(
            nodes[a], nodes[b]
        ) or background_knowledge.is_forbidden(nodes[b], nodes[a])

    # One decision per shift class, from its shallowest slice the knowledge
    # decides, applied from the class's lag-0 copy (the one cg_tig reports)
    # down the window, so every slice gets the same direction. Raw knowledge
    # may name only deeper nodes; lag_copy_allowed gates each copy.
    decided, seen = [], set()
    for t in range(num_lags + 1):
        lo = t * num_of_inst_vars
        for x in range(lo, lo + num_of_inst_vars):
            for y in range(lo, lo + num_of_inst_vars):
                if x == y or not cg.is_undirected(x, y):
                    continue
                if (x - lo, y - lo) in seen:
                    continue
                if _points(x, y) and not _points(y, x):
                    seen.add((x - lo, y - lo))
                    req = background_knowledge.is_required(nodes[x], nodes[y])
                    decided.append((x - lo, y - lo, req))
    # Required edges first, so a forbid-implied orientation sees them below.
    decided.sort(key=lambda e: not e[2])
    n_copies = cg.G.num_vars // num_of_inst_vars
    for x, y, _ in decided:
        k = 0
        while y + k * num_of_inst_vars < cg.G.num_vars:
            cx, cy = x + k * num_of_inst_vars, y + k * num_of_inst_vars
            if not (
                cg.is_undirected(cx, cy)
                and lag_copy_allowed(cg, cx, cy, background_knowledge)
            ):
                # A refused pair (or one already oriented, with its copies)
                # ends the copying: going on would give deeper slices a
                # direction a shallower one lacks, breaking time invariance.
                break
            # An exactly required edge is oriented regardless; the ancestral
            # cleanup cuts a non-required hop if needed.
            cycle = reaches(cg.G.graph, cy, cx)
            if not background_knowledge.is_required(nodes[cx], nodes[cy]) and (
                cycle
                or completes_forbidden_path(
                    cg.G.graph, cx, cy, forbidden_ancestor_pairs
                )
            ):
                if background_knowledge.is_forbidden(nodes[cy], nodes[cx]):
                    # The allowed x -> y is impossible and an undirected pair
                    # still permits the forbidden y -> x: drop the class.
                    _remove_knowledge_class(
                        cg,
                        x,
                        y,
                        num_of_inst_vars,
                        n_copies,
                        background_knowledge,
                        (
                            "allowed direction closes a lag-0 cycle"
                            if cycle
                            else "allowed direction completes a forbidden-ancestor path"
                        ),
                    )
                break
            cg.G.graph[cx, cy] = -1
            cg.G.graph[cy, cx] = 1
            k += 1
    if decided:
        rebuild_dpath(cg)  # the direct writes above bypass GeneralGraph's cache
