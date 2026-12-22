# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Ancestral (path-level) background knowledge for causal discovery.

Provides :class:`CausalKnowledge`, a unified knowledge container that
supports both direct edge constraints (path length = 1, enforced during
skeleton discovery) and ancestral path constraints (any length, enforced
during orientation).
"""

from __future__ import annotations

import functools
import inspect
import warnings
from collections import deque
from dataclasses import dataclass
from functools import cached_property
from itertools import combinations
from typing import NamedTuple

import numpy as np

from ._graph_copy import copy_graph

# Cut-set search for forbidden ancestors the greedy cleanup leaves violated.
_CUT_SEARCH_MAX_SIZE = 4
_CUT_SEARCH_BUDGET = 5000  # cuts tried per round (with lag copies, then single)


def count_c_cols(include_C, num_c_cols=None):
    """Number of C columns per lag slice (``num_c_cols`` wins if given)."""
    if not include_C:
        return 0
    return 1 if num_c_cols is None else int(num_c_cols)


KIND_EDGE = "edge"
KIND_LAG_EDGE = "lag_edge"
KIND_ANY_LAG = "any_lag"
KIND_ANCESTOR = "ancestor"
#: User-facing names of the constraint kinds, for error messages and docs.
KIND_LABELS = {
    KIND_EDGE: "add_forbidden_edge / add_required_edge",
    KIND_LAG_EDGE: (
        "forbid_edge (incl. exogenous / sink / tiers / allowed_lags) / require_edge "
        "at fixed lags"
    ),
    KIND_ANY_LAG: 'require_edge(..., quantifier="any") over a lag range',
    KIND_ANCESTOR: "require_ancestor / forbid_ancestor",
}


def _warn_legacy_edge(old, new, cause, effect, cause_lag, effect_lag):
    """Deprecation warning naming the exact replacement call (a forbid written
    backwards in time swaps cause and effect, as the deprecated method reads it)."""
    if cause_lag is None or effect_lag is None:
        lag = None
    else:
        lag = int(cause_lag) - int(effect_lag)
    if lag is not None and lag < 0 and new == "forbid_edge":
        cause, effect, lag = effect, cause, -lag
    if lag is not None and lag < 0:
        hint = (
            f"this required edge runs backwards in time and has no {new} "
            "equivalent; drop it."
        )
    else:
        # A None lag required every lag >= 1, which is quantifier="all".
        quant = ", quantifier='all'" if lag is None and new == "require_edge" else ""
        hint = f"use {new}({cause!r}, {effect!r}, lags={lag}{quant})."
    warnings.warn(
        f"CausalKnowledge.{old} is deprecated and will be removed in 0.31; {hint}",
        DeprecationWarning,
        stacklevel=3,
    )


def _lag0_cycle(arcs):
    """A directed cycle among ``(a, b)`` arcs as a node list, or None."""
    adj = {}
    for a, b in sorted(arcs):
        adj.setdefault(a, []).append(b)
    state, stack = {}, []  # state: 1 on the DFS path, 2 done

    def visit(u):
        state[u] = 1
        stack.append(u)
        for v in adj.get(u, ()):
            if state.get(v) == 1:
                return stack[stack.index(v) :]
            if v not in state:
                found = visit(v)
                if found:
                    return found
        stack.pop()
        state[u] = 2
        return None

    for u in sorted(adj):
        if u not in state:
            found = visit(u)
            if found:
                return found
    return None


class LagConstraints(NamedTuple):
    """Resolved lag-range constraints (see
    :meth:`CausalKnowledge.resolve_lag_constraints`)."""

    forbidden: set
    required: set
    any_groups: dict


def strict_lag(lag, what="lag") -> int:
    """One public lag input as an ``int``: an integral number (Python or NumPy)
    >= 0. ``bool``, floats (even ``1.0``) and strings raise ``TypeError``, a
    negative lag ``ValueError``."""
    if isinstance(lag, (bool, np.bool_)) or not isinstance(lag, (int, np.integer)):
        raise TypeError(
            f"{what} must be an integer, got {lag!r} ({type(lag).__name__})"
        )
    lag = int(lag)
    if lag < 0:
        raise ValueError(f"{what} must be >= 0, got {lag}")
    return lag


def strict_lag_domain(lags, what="lags") -> tuple:
    """A public lag domain (one lag or an iterable of lags) as a sorted tuple of
    unique ``int``; every lag is checked by :func:`strict_lag`, and an empty
    domain raises ``ValueError``."""
    if lags is None or isinstance(lags, (str, bytes)):
        raise TypeError(f"{what} must be an integer or an iterable of integers")
    if isinstance(lags, (int, float, np.integer, np.floating, np.bool_)):
        lags = [lags]
    try:
        items = list(lags)
    except TypeError:
        raise TypeError(
            f"{what} must be an integer or an iterable of integers, got {lags!r}"
        ) from None
    out = tuple(sorted({strict_lag(lg, f"each of {what}") for lg in items}))
    if not out:
        raise ValueError(f"{what} must not be empty")
    return out


def slot_indexed_lags(lag_list=None, lags=None):
    """The gapped lag list that marks an object from an older ``lag_list``
    run (its lag axis held window slots ``[0] + lag_list``, not lags), or
    None. A contiguous ``1..L`` list put each lag in its own slot, so it is
    not one. ``lags`` is the window (``[0] + lag_list``) a CDNOTS+ prefix
    recorded."""
    if lag_list is not None and list(lag_list) != list(range(1, len(lag_list) + 1)):
        return list(lag_list)
    if lags is not None and list(lags) != list(range(len(lags))):
        return [lg for lg in lags if lg]
    return None


def refuse_slot_indexed(state, what):
    """Raise ``ValueError`` when the attribute dict ``state`` is from an
    older gapped ``lag_list`` run (see :func:`slot_indexed_lags`)."""
    old = slot_indexed_lags(state.get("lag_list"), state.get("lags"))
    if old is not None:
        raise ValueError(
            f"{what} is from an older lag_list run (lag_list={old}): its lag "
            "axis holds window slots, not lags, and the lags discovery skipped "
            "cannot be recovered. Re-run discovery with num_lags (and "
            "allowed_lags to restrict the lags of cross-variable edges)."
        )


def reject_lag_list(func):
    """Make ``func`` raise a pointed ``TypeError`` for the removed ``lag_list``.

    ``lag_list`` made CDNOTS embed only some time slices and returned a
    slot-indexed graph; it is gone. Use ``num_lags`` (the contiguous window)
    and ``allowed_lags`` (a hard prior on cross-variable lags).
    ``allowed_lags`` sits in ``lag_list``'s old positional slot (so later
    positional arguments keep their places), which makes an old positional
    ``lag_list`` look like a hard prior: a non-None value there raises too,
    so ``allowed_lags`` is keyword-only in effect (None, the old default,
    still works positionally or as ``lag_list=None``). The slot is read from
    ``func``'s signature (following ``__wrapped__``), so apply this outside any
    signature-copying wrapper.
    """
    kinds = (
        inspect.Parameter.POSITIONAL_ONLY,
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
    )
    positional = [
        p.name for p in inspect.signature(func).parameters.values() if p.kind in kinds
    ]
    if "allowed_lags" not in positional:
        raise TypeError(
            f"reject_lag_list: {func.__name__} has no positional allowed_lags"
        )
    slot = positional.index("allowed_lags")
    hint = (
        "the window is always the contiguous 0..num_lags and the graph is "
        "indexed by real lag. Pass allowed_lags=[...] (lagged edges between "
        "different variables only at these lags; num_lags defaults to "
        "max(allowed_lags)) or CausalKnowledge().allowed_lags([...])."
    )

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        if kwargs.get("lag_list") is not None:
            raise TypeError(f"{func.__name__}() no longer takes lag_list: {hint}")
        kwargs.pop("lag_list", None)  # the old default requested nothing
        if len(args) > slot and args[slot] is not None:
            raise TypeError(
                f"{func.__name__}() no longer takes lag_list: positional argument "
                f"{slot + 1} was lag_list and is now allowed_lags, which must be "
                f"passed by keyword; {hint}"
            )
        return func(*args, **kwargs)

    return wrapper


def merge_allowed_lags(
    knowledge, allowed_lags, num_lags, default_num_lags=1, background_knowledge=None
):
    """``(knowledge, num_lags)`` with ``allowed_lags`` merged in.

    ``allowed_lags`` becomes a :meth:`CausalKnowledge.allowed_lags` entry on
    a copy of ``knowledge`` (the caller's object is not changed). A
    ``num_lags`` of None is ``max(allowed_lags)`` (from the argument or the
    knowledge), else ``default_num_lags``. Lags above ``num_lags`` raise,
    and so does ``allowed_lags`` with a ``background_knowledge`` (it compiles
    to ``CausalKnowledge``, which cannot be combined with one).
    """
    import copy

    if allowed_lags is not None and background_knowledge is not None:
        raise ValueError(
            "allowed_lags compiles to CausalKnowledge, which cannot be combined "
            "with background_knowledge: pass the edge constraints as knowledge= "
            "(a CausalKnowledge, e.g. forbid_edge / require_edge) together with "
            "allowed_lags instead of background_knowledge."
        )
    if allowed_lags is not None:
        if isinstance(allowed_lags, (str, bytes)):
            raise TypeError(
                f"allowed_lags must be an iterable of integers, got {allowed_lags!r}"
            )
        if knowledge is not None and not isinstance(knowledge, CausalKnowledge):
            raise TypeError(
                "knowledge must be a CausalKnowledge to merge allowed_lags into, "
                f"got {type(knowledge).__name__}"
            )
        knowledge = CausalKnowledge() if knowledge is None else copy.deepcopy(knowledge)
        knowledge.allowed_lags(allowed_lags)
    # anything else (e.g. a compiled plan) is rejected by check_supported later
    allowed = (
        knowledge.get_allowed_lags() if isinstance(knowledge, CausalKnowledge) else None
    )
    if num_lags is None:
        num_lags = max(allowed) if allowed else default_num_lags
    if allowed and max(allowed) > num_lags:
        raise ValueError(
            f"allowed_lags {allowed} exceed num_lags={num_lags}; raise num_lags "
            "or drop those lags"
        )
    return knowledge, num_lags


def _legacy_lags(cause_lag, effect_lag):
    """``add_*_edge`` lags: each ``None`` (Cedar's every-lag triple) or a
    :func:`strict_lag`."""
    return tuple(
        None if lg is None else strict_lag(lg, what)
        for lg, what in ((cause_lag, "cause_lag"), (effect_lag, "effect_lag"))
    )


def check_unique_names(names) -> list:
    """``names`` as a list; raise ``ValueError`` on duplicates (knowledge binds
    by name, so it would reach only the first column of a duplicate)."""
    names = list(names)
    seen, dup = set(), []
    for n in names:
        if n in seen and n not in dup:
            dup.append(n)
        seen.add(n)
    if dup:
        raise ValueError(
            f"duplicate variable names {sorted(dup, key=str)}; rename the columns"
        )
    return names


#: forbid_edge shorthands; their ConstraintSource keeps the variables in raw
#: (``allowed_lags``: the allowed lags).
_SHORTHANDS = ("exogenous", "sink", "tiers", "allowed_lags")


class ConstraintSource(NamedTuple):
    """One user call that a :class:`ConstraintPlan` compiled.

    ``method`` is the call (``"forbid_edge"``, ``"require_edge"``,
    ``"add_forbidden_edge"``, ``"add_required_edge"``, ``"require_ancestor"``,
    ``"forbid_ancestor"``) and ``index`` its position among that method's
    calls. ``lags`` is the requested lag domain (None: every searched lag); for
    the deprecated ``add_*_edge`` it is ``cause_lag - effect_lag`` and
    ``raw`` keeps ``(cause_lag, effect_lag)``. The ``forbid_edge`` shorthands
    (``"exogenous"``, ``"sink"``, ``"tiers"``, ``"allowed_lags"``) have no
    single cause / effect: ``raw`` keeps their variables (for ``tiers``, the
    tiers; for ``allowed_lags``, the allowed lags) and ``lags`` is ``(0,)``
    for ``contemporaneous_only=True``.
    """

    method: str
    index: int
    cause: object
    effect: object
    lags: tuple | None = None
    quantifier: str | None = None
    raw: tuple = ()

    def label(self) -> str:
        """The call as the user wrote it, for messages."""
        if self.method in _SHORTHANDS:
            if self.method == "allowed_lags":
                return f"allowed_lags({list(self.raw)!r})"
            if self.method != "tiers":
                return f"{self.method}({', '.join(map(repr, self.raw))})"
            extra = ", contemporaneous_only=True" if self.lags else ""
            return f"tiers({[list(t) for t in self.raw]!r}{extra})"
        if self.raw:
            args = f"{self.cause!r}, {self.effect!r}, {self.raw[0]!r}, {self.raw[1]!r}"
        elif self.method.endswith("ancestor"):
            args = f"{self.cause!r}, {self.effect!r}"
        else:
            lags = None if self.lags is None else list(self.lags)
            args = f"{self.cause!r}, {self.effect!r}, lags={lags}"
            if self.quantifier is not None and not (lags and len(lags) == 1):
                args += f", quantifier={self.quantifier!r}"
        return f"{self.method}({args})"


def _kind_of(source) -> str:
    """The :func:`~causalts.knowledge_support.check_supported` kind of a source.
    An unknown method is its own kind, so it is unsupported everywhere."""
    m = source.method
    if m in ("add_forbidden_edge", "add_required_edge"):
        return KIND_EDGE
    if m == "forbid_edge" or m in _SHORTHANDS:  # shorthands are forbid_edge
        return KIND_LAG_EDGE
    if m == "require_edge":
        lags = source.lags
        if source.quantifier == "any" and (lags is None or len(lags) > 1):
            return KIND_ANY_LAG
        return KIND_LAG_EDGE
    if m in ("require_ancestor", "forbid_ancestor"):
        return KIND_ANCESTOR
    return m


@dataclass(frozen=True)
class ConstraintPlan:
    """The constraints of one run, compiled once by :meth:`CausalKnowledge.compile`.

    The algorithms that take ``knowledge=`` compile it into a plan before
    running and store it on the result (``result.knowledge_plan``, or
    ``info["knowledge_plan"]``) as a record of the constraints they were
    given. Their edge enforcement reads its cells, though some steps still
    read the knowledge object (ancestor constraints in CDNOTS, Cedar's
    deprecated ``forbidden=`` / ``required=`` lists, which are merged in
    afterwards). Cells are ``(cause_idx, effect_idx, lag)`` over
    :attr:`var_names` and :attr:`lags`; ``cause(t-lag) → effect(t)``.

    Attributes
    ----------
    var_names : tuple
        Variable names, unique.
    lags : tuple of int
        The lags the algorithm searches.
    forbidden, required : frozenset
        Forbidden and required cells; they never overlap. ``forbidden`` also
        holds the lags outside each ``quantifier="any"`` range.
    any_groups : tuple
        ``((cause_idx, effect_idx), lags)`` for ``quantifier="any"`` ranges
        with two or more admissible lags; the algorithm picks one at run time.
    required_ancestors, forbidden_ancestors : tuple
        ``(ancestor, descendant)`` names, as given.
    sources : tuple of ConstraintSource
        Every call compiled, with its requested lag domain.
    provenance : tuple
        ``((kind, key), source_indices)``: for each forbidden / required cell
        (``kind`` ``"forbidden"`` / ``"required"``, ``key`` the cell), each
        any-lag group (``"any"``, ``(cause_idx, effect_idx)``) and each
        ancestor pair (``"required_ancestor"`` / ``"forbidden_ancestor"``),
        the indices into :attr:`sources` of the calls that produced it.
    vacuous : tuple of int
        Sources with nothing to enforce here: a forbid whose lags are all
        unsearched (or a lag-0 self-loop).
    any_lag0 : bool
        Whether lag 0 can satisfy a ``quantifier="any"`` range.
    legacy_required_slots : tuple
        ``(cause_idx, effect_idx, cause_lag, effect_lag)`` of each
        ``add_required_edge`` as given; CDNOTS also requires that copy,
        besides the lag-0-anchored one.
    """

    var_names: tuple
    lags: tuple
    forbidden: frozenset
    required: frozenset
    any_groups: tuple
    required_ancestors: tuple
    forbidden_ancestors: tuple
    sources: tuple
    provenance: tuple
    vacuous: tuple
    any_lag0: bool
    legacy_required_slots: tuple

    @property
    def any_lags(self) -> dict:
        """:attr:`any_groups` as a new ``{(cause_idx, effect_idx): lags}`` dict."""
        return dict(self.any_groups)

    def kinds(self) -> frozenset:
        """The constraint kinds compiled (see :meth:`CausalKnowledge.kinds`)."""
        return frozenset(_kind_of(s) for s in self.sources)

    @cached_property
    def _provenance_index(self) -> dict:
        return dict(self.provenance)

    def sources_of(self, kind, key) -> list:
        """The :class:`ConstraintSource` calls behind one compiled entry."""
        idx = self._provenance_index.get((kind, key), ())
        return [self.sources[i] for i in idx]

    def as_lag_constraints(self) -> LagConstraints:
        """The cells as mutable sets (the older :class:`LagConstraints`)."""
        return LagConstraints(set(self.forbidden), set(self.required), self.any_lags)


def lag0_cycle_names(arcs, names):
    """A directed cycle among lag-0 ``(cause_idx, effect_idx)`` arcs as
    ``"A -> B -> A"``, or None."""
    cycle = _lag0_cycle(set(arcs))
    if not cycle:
        return None
    return " -> ".join(str(names[v]) for v in cycle + cycle[:1])


def check_lag0_acyclic(arcs, names, algorithm):
    """Final invariant: the lag-0 edges knowledge forced or chose (``arcs``,
    ``(cause_idx, effect_idx)``) are acyclic. A cycle here is a bug."""
    path = lag0_cycle_names(arcs, names)
    if path:
        raise RuntimeError(
            f"{algorithm}: the lag-0 edges kept for the knowledge form a directed "
            f"cycle {path}; please report this."
        )


def check_plan_output(
    graph,
    forbidden,
    required,
    any_groups,
    names,
    algorithm,
    cpdag_lag0=False,
    group_arcs=True,
):
    """Final invariant on an output graph ``graph[cause, effect, lag]``: no
    ``forbidden`` cell is possible, every ``required`` cell is present, every
    ``((cause, effect), lags)`` any-group has a witness in its range, and the
    lag-0 edges the knowledge forced or chose (required lag-0 cells and
    lag-0 witnesses) are acyclic. Lag-0 cycles among other edges (from the
    data) are not checked.

    With ``cpdag_lag0`` a lag-0 pair set both ways is an undirected edge: it
    does not witness a required or any-lag cell (that needs a definite
    direction) but it does break a forbid (it still permits the forbidden
    direction). With ``group_arcs=False`` a group's lag-0 witness is left out
    of the cycle check (the caller cannot tell the chosen witness from a copy
    the data oriented). A failure here is a bug: raise ``RuntimeError``."""
    g = np.asarray(graph)

    def possible(c, e, lag):
        # the direction c -> e at this lag is not ruled out by the graph
        return bool(0 <= lag < g.shape[2] and g[c, e, lag])

    def definite(c, e, lag):
        if not possible(c, e, lag):
            return False
        return not (cpdag_lag0 and lag == 0 and g[e, c, 0])

    problems = []
    bad = sorted(cell for cell in forbidden if possible(*cell))
    if bad:
        c, e, lag = bad[0]
        problems.append(f"forbidden {names[c]} -> {names[e]} at lag {lag} is present")
    missing = sorted(cell for cell in required if not definite(*cell))
    if missing:
        c, e, lag = missing[0]
        problems.append(f"required {names[c]} -> {names[e]} at lag {lag} is missing")
    for (c, e), lags in any_groups:
        if not any(definite(c, e, lag) for lag in lags):
            problems.append(f"{names[c]} -> {names[e]} has no lag in {list(lags)}")
            break
    arcs = {(c, e) for c, e, lag in required if lag == 0}
    if group_arcs:
        arcs |= {
            (c, e) for (c, e), lags in any_groups if 0 in lags and definite(c, e, 0)
        }
    path = lag0_cycle_names(arcs, names)
    if path:
        problems.append(f"the knowledge's lag-0 edges form a directed cycle {path}")
    if problems:
        raise RuntimeError(
            f"{algorithm} broke its knowledge: {'; '.join(problems)}; please "
            "report this."
        )


class CausalKnowledge:
    """Hard background knowledge for causal discovery, passed as ``knowledge=``.

    Holds edge constraints over lags and path (ancestor) constraints. Every
    algorithm that takes ``knowledge=`` either enforces each edge constraint or
    raises. A forbidden lag-0 direction is ruled out in the returned graph, not
    only left unoriented: CDNOTS / CDNOTS+ orient the pair the allowed way, or
    remove the adjacency if that would close a directed cycle or complete a
    forbidden-ancestor path. Contexts discovery raises for edge knowledge with
    a PAG-producing stage 1, and for ancestor knowledge unless stage 1 is CDNOTS
    / CDNOTS+. Cases that only warn: CDNOTS ancestor constraints that name
    unknown variables or that the result cannot satisfy (listed in
    ``result.ancestral_violations``). :meth:`validate` checks only the legacy
    constraints; :meth:`compile` validates them all.

    - Edges: :meth:`forbid_edge` and :meth:`require_edge` over a lag range
      (``lags=None`` means every searched lag). ``require_edge`` with
      ``quantifier="any"`` means "at some lag in the range".
    - Paths: :meth:`require_ancestor` and :meth:`forbid_ancestor` (CDNOTS /
      CDNOTS+; the other algorithms raise).

    Methods return ``self`` for chaining. ``AncestralKnowledge`` is the same
    class under its earlier name, and ``add_required_ancestor`` /
    ``add_forbidden_ancestor`` keep working. ``add_forbidden_edge`` /
    ``add_required_edge`` are deprecated (removed in 0.31). Which algorithm
    enforces which constraint kind: :mod:`causalts.knowledge_support`.

    Examples
    --------
    >>> kn = (
    ...     CausalKnowledge()
    ...     .require_edge("rain", "river", lags=range(1, 4))  # some lag in 1-3
    ...     .forbid_edge("river", "rain")                      # at no lag
    ...     .forbid_ancestor("river", "rain")                  # no path either
    ... )
    """

    def __init__(self):
        self._forbidden_edges: list[tuple] = []
        self._required_edges: list[tuple] = []
        self._required_ancestors: list[tuple[str, str]] = []
        self._forbidden_ancestors: list[tuple[str, str]] = []
        # Lag-range constraints from forbid_edge()/require_edge(): (cause,
        # effect, lags) and (cause, effect, lags, quantifier), lags a sorted
        # tuple or None (= every lag). Kept unexpanded because max_lag is only
        # known at run time.
        self._lag_forbidden: list[tuple] = []
        self._lag_required: list[tuple] = []
        # exogenous()/sink()/tiers(): (kind, variables, lags), expanded to
        # forbid_edge() entries once the variable list is known.
        self._forbid_sugar: list[tuple] = []

    # ------------------------------------------------------------------
    # Lag-range edge constraints (summary edges, lag ranges, "some lag")
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize_lags(lags):
        return None if lags is None else strict_lag_domain(lags)

    def forbid_edge(self, cause: str, effect: str, lags=None) -> "CausalKnowledge":
        """Forbid the edge ``cause(t-lag) → effect(t)`` at every lag in ``lags``.

        ``lags`` is an int, an iterable of ints (e.g. ``range(1, 3)``), or
        ``None`` for every lag, lag 0 included (a forbidden summary edge).
        At lag 0 only the named direction is forbidden. Consumed by Cedar,
        CDNOTS / CDNOTS+, PCMCI / PCMCI+, LGES / TGES / GES, GRACE and REAP
        through their ``knowledge`` parameter.

        Unlike ``require_edge(lags=None)``, which leaves lag 0 out for PCMCI,
        ``lags=None`` here includes lag 0 for every algorithm. PCMCI (with
        ``tau_min=0``) leaves lag-0 links unoriented, so it cannot keep one
        direction out and raises for a one-direction lag-0 forbid: pass
        ``lags=range(1, tau_max + 1)``, forbid both directions, or use PCMCI+.
        """
        self._lag_forbidden.append((cause, effect, self._normalize_lags(lags)))
        return self

    def require_edge(
        self, cause: str, effect: str, lags=None, quantifier: str = "any"
    ) -> "CausalKnowledge":
        """Require the edge ``cause → effect`` at some or all lags in ``lags``.

        Parameters
        ----------
        cause, effect : str
            Variable names.
        lags : int, iterable of int, or None
            Candidate lags. ``None`` means every lag the algorithm searches,
            except that ``quantifier="all"`` never forces lag 0:
            ``1..max_lag``, and, for ``quantifier="any"``, also lag 0 when the algorithm searches
            contemporaneous edges (CDNOTS, CDNOTS+, PCMCI+ with ``tau_min=0``,
            LGES / TGES / GES, Cedar with ``include_lag0``; never PCMCI, which
            does not orient lag-0 links).
            A single lag is a lag-specific required edge; ``quantifier`` is
            then irrelevant.
        quantifier : {"any", "all"}
            ``"any"`` (default): the edge exists at *some* lag in ``lags``.
            The pair is restricted to those lags, CI tests choose among them,
            and the last surviving lag is never removed. ``"all"``: the edge
            is forced at *every* lag in ``lags`` and never pruned (the legacy
            ``required=[(c, e, None)]`` behaviour of Cedar).

        How each algorithm keeps "some lag" under ``quantifier="any"``:

        - Cedar: tests every lag in the range and never prunes the last
          surviving one (the smallest max p-value is kept).
        - CDNOTS / CDNOTS+: a skeleton removal that would delete every lag
          copy of the pair is vetoed for the copy with the smallest max
          p-value; after the skeleton the strongest surviving copy is
          protected like a required edge.
        - PCMCI / PCMCI+: if no lag in the range is found, the lag with the
          smallest p-value is added as a parent and the MCI tests of that
          target are re-run (PCMCI+ re-runs the search with the link fixed).
        - LGES / TGES / GES: the lag with the best score gain is inserted
          before the search and never deleted.

        A kept lag that is not significant is reported (with a warning) in
        the result's ``knowledge_unsupported``.
        """
        if quantifier not in ("any", "all"):
            raise ValueError(f"quantifier must be 'any' or 'all', got {quantifier!r}")
        self._lag_required.append(
            (cause, effect, self._normalize_lags(lags), quantifier)
        )
        return self

    # ------------------------------------------------------------------
    # exogenous / sink / tiers: shorthand for forbid_edge()
    # ------------------------------------------------------------------

    @staticmethod
    def _is_name(v) -> bool:
        """A column label: a string or a hashable scalar (e.g. the integer
        columns of ``pd.DataFrame(array)``), never None, bytes or a container."""
        if isinstance(v, str):
            return True
        if v is None or isinstance(v, bytes):
            return False
        try:
            hash(v)
        except TypeError:
            return False
        return not hasattr(v, "__iter__")

    @classmethod
    def _sugar_names(cls, variables, method):
        names = list(variables)
        bad = [v for v in names if not cls._is_name(v)]
        if bad:
            raise TypeError(
                f"{method}(): variable names must be column labels (strings or "
                f"scalars), got {bad}"
            )
        if not names:
            raise ValueError(f"{method}(): give at least one variable")
        return tuple(dict.fromkeys(names))

    def exogenous(self, *variables: str) -> "CausalKnowledge":
        """Forbid every edge into each of ``variables`` from another variable.

        Shorthand for ``forbid_edge(other, var)`` for every other variable,
        at every searched lag (lag 0 included). Self-lags (autoregression)
        stay allowed. Expanded when the variable list is known, so a name
        not in the data raises ``ValueError`` at fit time. A variable can be
        both exogenous and a sink.
        """
        self._forbid_sugar.append(
            ("exogenous", self._sugar_names(variables, "exogenous"), None)
        )
        return self

    def sink(self, *variables: str) -> "CausalKnowledge":
        """Forbid every edge out of each of ``variables`` into another variable.

        Shorthand for ``forbid_edge(var, other)`` for every other variable,
        at every searched lag (lag 0 included). Self-lags stay allowed, and
        unknown names raise at fit time, as for :meth:`exogenous`.
        """
        self._forbid_sugar.append(("sink", self._sugar_names(variables, "sink"), None))
        return self

    def tiers(self, tiers, contemporaneous_only: bool = False) -> "CausalKnowledge":
        """Forbid edges from a later tier into an earlier one.

        ``tiers`` is a list of tiers, earliest first, each a list of variable
        names (a bare string is a one-variable tier). Every edge
        ``late(t-lag) → early(t)`` is forbidden at every searched lag, or at
        lag 0 only with ``contemporaneous_only=True``. Edges within a tier,
        edges from earlier to later tiers, self-lags and variables in no tier
        are not constrained. Shorthand for the matching :meth:`forbid_edge`
        calls, expanded at fit time (unknown names raise ``ValueError``
        then). Fewer than two tiers, or a variable listed in two tiers,
        raises here. Repeated calls build one order, chained across calls:
        ``tiers([[a], [b]]).tiers([[b], [c]])`` also forbids ``c → a`` (at
        lag 0 only if a call on the chain is ``contemporaneous_only``). A call
        that contradicts the order so far (a reversed pair, or a cycle such as
        a < b, b < c, c < a) raises.
        """
        if isinstance(tiers, (str, bytes, set, frozenset, dict)):
            # the order of the tiers decides which edges are forbidden
            raise TypeError(
                "tiers must be an ordered list of tiers, earliest first, "
                "e.g. [['a'], ['b', 'c']]"
            )
        groups, seen = [], {}
        for k, tier in enumerate(tiers):
            if isinstance(tier, bytes):
                raise TypeError(f"tiers(): a tier cannot be bytes, got {tier!r}")
            one = self._is_name(tier)  # a bare label is a one-variable tier
            tier = self._sugar_names([tier] if one else tier, "tiers")
            for v in tier:
                if v in seen:
                    raise ValueError(
                        f"tiers(): {v!r} is in tier {seen[v]} and in tier {k}"
                    )
                seen[v] = k
            groups.append(tier)
        if len(groups) < 2:
            raise ValueError(
                "tiers(): give at least two tiers, e.g. [['a'], ['b', 'c']]; "
                "one tier constrains nothing"
            )
        specs = [sp for kind, sp, _ in self._forbid_sugar if kind == "tiers"]
        cycle = self._tier_cycle(specs + [groups])
        if cycle:
            raise ValueError(
                "tiers(): this call contradicts an earlier tiers() call: "
                + " < ".join(map(repr, cycle))
            )
        lags = (0,) if contemporaneous_only else None
        self._forbid_sugar.append(("tiers", tuple(groups), lags))
        return self

    def allowed_lags(self, lags) -> "CausalKnowledge":
        """Allow lagged edges between different variables only at ``lags``.

        A hard structural prior: ``X(t-lag) → Y(t)`` with ``X != Y`` is
        forbidden at every lag >= 1 of the search window that is not in
        ``lags``. Self-lags (autoregression) stay allowed at every lag, and
        lag 0 is not touched (``lags`` holds lags >= 1). Expanded at fit time
        over the lags the algorithm searches; a lag in ``lags`` above the
        algorithm's ``max_lag`` raises then. A required edge at an excluded
        lag is a conflict and raises before discovery. A second call keeps
        only the lags both calls allow.

        It states that the excluded direct edges do not exist; it does not
        skip time slices. To only *show* some lags, search every lag and
        filter the output.
        """
        new = strict_lag_domain(lags, "allowed_lags")
        if new[0] < 1:
            raise ValueError(
                f"allowed_lags must be >= 1 (lag 0 is not restricted), got {list(new)}"
            )
        for k, (kind, spec, _) in enumerate(self._forbid_sugar):
            if kind == "allowed_lags":
                both = tuple(lg for lg in spec if lg in new)
                if not both:
                    raise ValueError(
                        f"allowed_lags({list(new)}) leaves no lag of the earlier "
                        f"allowed_lags({list(spec)})"
                    )
                self._forbid_sugar[k] = ("allowed_lags", both, None)
                return self
        self._forbid_sugar.append(("allowed_lags", new, None))
        return self

    def get_allowed_lags(self):
        """The lags :meth:`allowed_lags` allows, as a sorted list, or None."""
        for kind, spec, _ in self._forbid_sugar:
            if kind == "allowed_lags":
                return list(spec)
        return None

    @staticmethod
    def _tier_cycle(specs):
        """A cycle ``[a, b, ..., a]`` in the "comes before" order of several
        tier lists, or None when they can all hold at once."""
        later = {}
        for spec in specs:
            for k, early in enumerate(spec):
                for late in spec[k + 1 :]:
                    for a in early:
                        later.setdefault(a, set()).update(late)
        state = {}  # 1 = on the current path, 2 = finished
        for root in later:
            if root in state:
                continue
            path, stack = [root], [iter(sorted(later[root], key=repr))]
            state[root] = 1
            while stack:
                w = next(stack[-1], None)
                if w is None:
                    state[path.pop()] = 2
                    stack.pop()
                elif state.get(w) == 1:
                    return path[path.index(w) :] + [w]
                elif w not in state:
                    state[w] = 1
                    path.append(w)
                    stack.append(iter(sorted(later.get(w, ()), key=repr)))
        return None

    @property
    def has_lag_constraints(self) -> bool:
        """True when ``forbid_edge()`` or ``require_edge()`` constraints (or
        ``exogenous()`` / ``sink()`` / ``tiers()`` / ``allowed_lags()``) are
        present."""
        return bool(self._lag_forbidden or self._lag_required or self._forbid_sugar)

    def refuse_lag_constraints(self, algorithm: str = "this algorithm") -> None:
        """Raise if ``forbid_edge()``/``require_edge()`` constraints are present.

        For algorithms that do not consume them, so they are never silently
        ignored.
        """
        if self.has_lag_constraints:
            raise NotImplementedError(
                "forbid_edge()/require_edge() lag-range constraints (including "
                "exogenous()/sink()/tiers()/allowed_lags()) are not supported by "
                f"{algorithm}; use an algorithm that enforces them (see "
                "causalts.knowledge_support.SUPPORTS)."
            )

    def _forbid_entries(self, var_names, lags=(), default_lags=None) -> list[tuple]:
        """Forbid entries ``(cause, effect, lags, sources)`` for ``var_names``:
        one per ``forbid_edge()`` call, and the expansion of each
        :meth:`exogenous` / :meth:`sink` / :meth:`tiers` /
        :meth:`allowed_lags` call (the last over ``default_lags``, the run's
        window, default ``lags``; its lags are checked against ``lags``, the
        whole compile domain).
        ``sources`` is the tuple of :class:`ConstraintSource` calls an entry
        comes from; a pair implied by chained ``tiers()`` calls names every
        call on the chain. :meth:`compile` loops over them."""
        out = [
            (s.cause, s.effect, s.lags, (s,))
            for s in self._forbid_sources()
            if s.method == "forbid_edge"
        ]
        sugar = self._sugar_sources()
        if not sugar:
            return out
        names = list(var_names)
        for src in sugar:
            if src.method == "allowed_lags":
                top = max(lags) if len(lags) else 0
                above = [lg for lg in src.raw if lg > top]
                if above:
                    raise ValueError(
                        f"{src.label()}: lag(s) {above} exceed max_lag={top}; "
                        "raise max_lag or drop them"
                    )
                window = lags if default_lags is None else default_lags
                excluded = tuple(lg for lg in window if lg > 0 and lg not in src.raw)
                if excluded:
                    out += [
                        (o, v, excluded, (src,)) for o in names for v in names if o != v
                    ]
                continue
            used = (
                [v for tier in src.raw for v in tier]
                if src.method == "tiers"
                else src.raw
            )
            unknown = [v for v in used if v not in names]
            if unknown:
                raise ValueError(
                    f"{src.label()}: unknown variable(s) {unknown}; the data has "
                    f"{names}"
                )
            if src.method == "exogenous":
                out += [
                    (o, v, src.lags, (src,)) for v in src.raw for o in names if o != v
                ]
            elif src.method == "sink":
                out += [
                    (v, o, src.lags, (src,)) for v in src.raw for o in names if o != v
                ]
        out += self._tier_forbids([s for s in sugar if s.method == "tiers"])
        return out

    @staticmethod
    def _tier_forbids(tier_sources) -> list[tuple]:
        """Forbids from every tiers() call, chained into one order: with
        ``a < b`` and ``b < c`` (from any calls), ``c → a`` is forbidden too.
        A pair is forbidden at every lag if some chain uses only full calls,
        else at lag 0 only (a chain through a ``contemporaneous_only`` call).
        Each entry carries the tiers() calls with an edge on such a chain; a
        pair forbidden at every lag also gets a lag-0 entry naming every call
        with an edge on a chain to it (full calls included), when one of them
        is ``contemporaneous_only``."""
        owner, overlap = {}, False  # variable -> the one call that lists it
        for src in tier_sources:
            for v in (v for tier in src.raw for v in tier):
                overlap |= owner.setdefault(v, src) is not src
        if not overlap:
            # No variable in two calls: no chain crosses calls, so each call
            # expands on its own and is the only source of its pairs.
            return [
                (late_v, early_v, src.lags, (src,))
                for src in tier_sources
                for k, early in enumerate(src.raw)
                for late in src.raw[k + 1 :]
                for early_v in early
                for late_v in late
            ]

        def order_graph(srcs):
            """``earlier -> set(later)`` over ``srcs``, its topological order
            (iterative: no recursion limit), and the closure ``after``."""
            graph = {}
            for src in srcs:
                for k, early in enumerate(src.raw):
                    later = {v for tier in src.raw[k + 1 :] for v in tier}
                    for u in early:
                        graph.setdefault(u, set()).update(later)
            indeg = dict.fromkeys(graph, 0)
            for later in graph.values():
                for v in later:
                    indeg[v] = indeg.get(v, 0) + 1
            order = [n for n, d in indeg.items() if d == 0]
            for n in order:  # Kahn; acyclic, since tiers() rejects cycles
                for v in graph.get(n, ()):
                    indeg[v] -= 1
                    if not indeg[v]:
                        order.append(v)
            after = {}
            for n in reversed(order):
                out = set()
                for v in graph.get(n, ()):
                    out.add(v)
                    out |= after[v]
                after[n] = frozenset(out)
            return graph, order, after

        def provenance(srcs, graph, order):
            """For each call: the lowest tier it has among a node and the nodes
            after it (``lo``), and the highest among a node and the nodes before
            it (``hi``). The call has an edge on an a -> ... -> b chain exactly
            when ``lo[a] < hi[b]``."""
            preds = {}
            for n, later in graph.items():
                for v in later:
                    preds.setdefault(v, []).append(n)
            out = []
            for src in srcs:
                tier = {v: k for k, t in enumerate(src.raw) for v in t}
                lo, hi = {}, {}
                for n in reversed(order):
                    m = tier.get(n, len(src.raw))
                    for v in graph.get(n, ()):
                        m = min(m, lo[v])
                    lo[n] = m
                for n in order:
                    m = tier.get(n, -1)
                    for u in preds.get(n, ()):
                        m = max(m, hi[u])
                    hi[n] = m
                out.append((src, lo, hi))
            return out

        def calls(prov, a, b):
            found = [src for src, lo, hi in prov if lo[a] < hi[b]]
            return tuple(sorted(found, key=lambda s: (s.lags is not None, s.index)))

        full_srcs = [src for src in tier_sources if not src.lags]
        f_graph, f_order, f_after = order_graph(full_srcs)
        b_graph, b_order, b_after = order_graph(tier_sources)
        f_prov = provenance(full_srcs, f_graph, f_order)
        b_prov = provenance(tier_sources, b_graph, b_order)
        out = []
        for a in b_order:
            wide = f_after.get(a, frozenset())
            for b in sorted(b_after[a], key=repr):
                chain = calls(b_prov, a, b)
                if b in wide:
                    out.append((b, a, None, calls(f_prov, a, b)))
                    if not any(s.lags for s in chain):
                        continue  # no contemporaneous_only call behind lag 0
                out.append((b, a, (0,), chain))
        return out

    def _sugar_sources(self) -> list:
        """One :class:`ConstraintSource` per :meth:`exogenous` / :meth:`sink`
        / :meth:`tiers` call; ``raw`` holds its variables (tiers: the tiers)."""
        counts, out = {}, []
        for kind, spec, lags in self._forbid_sugar:
            k = counts[kind] = counts.get(kind, -1) + 1
            out.append(ConstraintSource(kind, k, None, None, lags, None, spec))
        return out

    def _forbid_sources(self) -> list:
        """One :class:`ConstraintSource` per ``forbid_edge()`` call and per
        :meth:`exogenous` / :meth:`sink` / :meth:`tiers` call."""
        return [
            ConstraintSource("forbid_edge", k, c, e, lg)
            for k, (c, e, lg) in enumerate(self._lag_forbidden)
        ] + self._sugar_sources()

    def _require_sources(self) -> list:
        return [
            ConstraintSource("require_edge", k, c, e, lg, q)
            for k, (c, e, lg, q) in enumerate(self._lag_required)
        ]

    def _legacy_sources(self, required) -> list:
        method = "add_required_edge" if required else "add_forbidden_edge"
        out = []
        edges = self._required_edges if required else self._forbidden_edges
        for k, (c, e, c_lag, e_lag) in enumerate(edges):
            lag = None if c_lag is None or e_lag is None else (int(c_lag) - int(e_lag),)
            out.append(ConstraintSource(method, k, c, e, lag, None, (c_lag, e_lag)))
        return out

    def _ancestor_sources(self) -> list:
        return [
            ConstraintSource("require_ancestor", k, a, d)
            for k, (a, d) in enumerate(self._required_ancestors)
        ] + [
            ConstraintSource("forbid_ancestor", k, a, d)
            for k, (a, d) in enumerate(self._forbidden_ancestors)
        ]

    def _sources(self) -> list:
        """Every constraint call as a :class:`ConstraintSource` (no variable
        list needed: shorthands appear as one source each)."""
        return (
            self._forbid_sources()
            + self._require_sources()
            + self._legacy_sources(False)
            + self._legacy_sources(True)
            + self._ancestor_sources()
        )

    def compile(
        self,
        var_names,
        lags,
        *,
        legacy_edges=True,
        any_lag0=True,
        default_lags=None,
    ) -> ConstraintPlan:
        """Compile every constraint for one run into a :class:`ConstraintPlan`.

        All validation happens here, so an algorithm that enforces the plan
        never meets an invalid constraint.

        Parameters
        ----------
        var_names : list
            Variable names; a constraint naming another variable raises, as
            do duplicate names.
        lags : iterable of int
            The lags the algorithm searches. ``lags=None`` constraints
            expand to it (without lag 0 for ``quantifier="all"``). Forbidden
            lags outside it are dropped (a forbid with no searched lag is
            listed in ``vacuous``); a ``quantifier="any"`` lag outside it
            raises, as does a single-lag or ``quantifier="all"`` required lag
            outside it or also forbidden. A ``quantifier="any"`` pair given
            twice raises, as do a required lag outside a ``quantifier="any"``
            range of the same pair (the range restricts the pair), an
            ``add_required_edge`` lag that ``forbid_edge()`` forbids, and
            required lag-0 edges (legacy ones included) that form a directed
            cycle.
        legacy_edges : bool
            Include ``add_forbidden_edge`` / ``add_required_edge`` cells in
            the plan (``lag = cause_lag - effect_lag``; a ``None`` lag means
            every searched lag, and every lag >= 1 for a required edge), and
            raise for a required one backwards in time, outside the window, or
            with a ``None`` lag and no lag >= 1 searched. Without it they are
            only checked against ``forbid_edge()`` / ``require_edge()``.
        any_lag0 : bool
            Whether lag 0 can satisfy a ``quantifier="any"`` range. False for
            algorithms that do not orient lag-0 links (PCMCI): ``lags=None``
            ranges then leave lag 0 out (and do not restrict it), and an
            explicit lag 0 in a range raises.
        default_lags : iterable of int, optional
            The lags that ``lags=None`` constraints (and ``None``-lag legacy
            edges) expand to, a subset of ``lags``; default ``lags``. An audit
            validates explicit lags over a wider domain than the run searched
            while keeping "every lag" bound to the run's own window.

        Returns
        -------
        ConstraintPlan
        """
        names = check_unique_names(var_names)
        searched = list(strict_lag_domain(lags, "compile lags"))
        if default_lags is None:
            base = searched
        else:
            base = list(strict_lag_domain(default_lags, "default_lags"))
            outside = sorted(set(base) - set(searched))
            if outside:
                raise ValueError(
                    f"default_lags {outside} are not in the compile lags {searched}"
                )
        prov = {}  # (kind, key) -> set of source indices
        sources, src_idx = [], {}

        def sid(src):
            if src not in src_idx:
                src_idx[src] = len(sources)
                sources.append(src)
            return src_idx[src]

        def note(kind, key, srcs):
            prov.setdefault((kind, key), set()).update(sid(s) for s in srcs)

        def idx(name, what):
            if name not in names:
                raise ValueError(f"{what}: unknown variable {name!r}")
            return names.index(name)

        def ok(ci, ei, lg):
            return lg in searched and not (ci == ei and lg == 0)

        leg_f_src = self._legacy_sources(False)
        leg_r_src = self._legacy_sources(True)

        forbidden, required, any_groups = set(), set(), {}
        forbid_cells = set()  # from forbid_edge() (and its shorthands) only
        vacuous = set()
        # A forbid source is vacuous when none of its entries enforces a cell
        # (a chained tiers() entry shares sources); every shorthand call is a
        # source even when it expands to nothing.
        forbid_seen = {sid(s) for s in self._sugar_sources()}
        forbid_hit = set()
        for cause, effect, lg, srcs in self._forbid_entries(names, searched, base):
            ids = {sid(s) for s in srcs}
            forbid_seen |= ids
            ci, ei = idx(cause, "forbid"), idx(effect, "forbid")
            for lag in base if lg is None else lg:
                if ok(ci, ei, lag):
                    forbid_cells.add((ci, ei, lag))
                    note("forbidden", (ci, ei, lag), srcs)
                    forbid_hit |= ids
        vacuous |= forbid_seen - forbid_hit
        forbidden |= forbid_cells
        # Legacy add_forbidden_edge / add_required_edge as lag cells: in the
        # plan only with legacy_edges, but always checked.
        leg_forb, leg_req, leg_slots = {}, {}, []
        for src in leg_f_src:
            sid(src)
            cause, effect, (c_lag, e_lag) = src.cause, src.effect, src.raw
            ci, ei = idx(cause, "forbidden edge"), idx(effect, "forbidden edge")
            if c_lag is None or e_lag is None:
                # Cedar's (cause, effect, None) triple: every lag
                cells = [(ci, ei, s) for s in base if ok(ci, ei, s)]
            else:
                s = int(c_lag) - int(e_lag)
                if s < 0:  # written backwards in time: the pair's one edge
                    ci, ei, s = ei, ci, -s
                cells = [(ci, ei, s)] if ok(ci, ei, s) else []
            for cell in cells:
                leg_forb.setdefault(cell, []).append(src)
            if not cells:
                vacuous.add(sid(src))
        for src in leg_r_src:
            sid(src)
            cause, effect, (c_lag, e_lag) = src.cause, src.effect, src.raw
            ci, ei = idx(cause, "required edge"), idx(effect, "required edge")
            if c_lag is None or e_lag is None:
                # Cedar's (cause, effect, None) triple: every lag >= 1, as
                # require_edge(quantifier="all")
                cells = [(ci, ei, s) for s in base if s > 0]
                if not cells and legacy_edges:
                    raise ValueError(
                        f"{src.label()}: a None lag requires every lag >= 1, and "
                        f"no lag >= 1 is searched ({searched})"
                    )
                for cell in cells:
                    leg_req.setdefault(cell, []).append(src)
                continue
            s = int(c_lag) - int(e_lag)
            where = f"required edge {cause}(t-{c_lag}) -> {effect}(t-{e_lag})"
            if s < 0 or not ok(ci, ei, s):
                if not legacy_edges:  # checked, but not compiled
                    continue
                if s < 0:
                    raise ValueError(f"{where} runs backwards in time")
                if s in searched:
                    why = "a self-loop at lag 0 is not an edge"
                else:
                    why = f"lag {s} is not among the searched lags {searched}"
                    if s > searched[-1]:
                        why += f" (it exceeds max_lag={searched[-1]})"
                raise ValueError(f"{where}: {why}")
            leg_req.setdefault((ci, ei, s), []).append(src)
            leg_slots.append((ci, ei, int(c_lag), int(e_lag)))
        if legacy_edges:
            for cell, srcs in leg_forb.items():
                forbidden.add(cell)
                note("forbidden", cell, srcs)
            for cell, srcs in leg_req.items():
                required.add(cell)
                note("required", cell, srcs)
        all_forb = forbidden | set(leg_forb)
        seen_any = set()
        ranges = {}  # every quantifier="any" pair -> (its range, its source)
        req_src = {}  # required cell -> sources (legacy ones included)
        for cell, srcs in leg_req.items():
            req_src.setdefault(cell, []).extend(srcs)
        for src in self._require_sources():
            sid(src)
            cause, effect, lg, quant = src.cause, src.effect, src.lags, src.quantifier
            ci, ei = idx(cause, "require"), idx(effect, "require")
            if quant == "all" or (lg is not None and len(lg) == 1):
                # Single-lag and quantifier="all" requires are checked lag by lag, as
                # in Cedar; quantifier="all" never forces lag 0 unless named.
                cand = [x for x in base if x > 0] if lg is None else lg
                if not cand:
                    raise ValueError(
                        f"require_edge({cause!r}, {effect!r}, quantifier='all'): no lag >= 1 "
                        f"among the searched lags {searched}."
                    )
                for lag in cand:
                    bad = None
                    if lag > searched[-1]:
                        bad = f"lag {lag} exceeds max_lag={searched[-1]}"
                    elif lag not in searched:
                        bad = f"lag {lag} is not searched"
                    elif ci == ei and lag == 0:
                        bad = "a lag-0 self-loop is not an edge"
                    elif (ci, ei, lag) in all_forb:
                        bad = f"lag {lag} is also forbidden"
                    if bad:
                        raise ValueError(
                            f"require_edge({cause!r}, {effect!r}, lags={lg}): {bad}."
                        )
                    required.add((ci, ei, lag))
                    note("required", (ci, ei, lag), [src])
                    req_src.setdefault((ci, ei, lag), []).append(src)
                continue
            if (ci, ei) in seen_any:
                raise ValueError(
                    f"require_edge({cause!r}, {effect!r}, quantifier='any') given twice; "
                    "merge the lag ranges into one call."
                )
            seen_any.add((ci, ei))
            cand = base if lg is None else lg
            outside = [lag for lag in cand if lag not in searched]
            if outside:
                raise ValueError(
                    f"require_edge({cause!r}, {effect!r}, lags={lg}, quantifier='any'): lags "
                    f"{outside} are outside the searched lags {searched}; the "
                    "prior would be forced into a narrower range than given. "
                    "Widen the search or narrow the range."
                )
            if not any_lag0:
                if lg is not None and 0 in lg:
                    raise ValueError(
                        f"require_edge({cause!r}, {effect!r}, lags={lg}, quantifier='any'): "
                        "lag 0 is outside the searched range: this algorithm "
                        "does not orient lag-0 links (PCMCI) or search them "
                        "(Cedar without include_lag0), so lag 0 cannot satisfy "
                        "the prior and the range would be narrowed silently; "
                        "leave 0 out of the range, or use run_pcmciplus / "
                        "include_lag0=True."
                    )
                cand = [lag for lag in cand if lag != 0]
            ranges[(ci, ei)] = (set(cand), src)
            kept = [
                lag for lag in cand if ok(ci, ei, lag) and (ci, ei, lag) not in all_forb
            ]
            if not kept:
                raise ValueError(
                    f"require_edge({cause!r}, {effect!r}, lags={lg}, quantifier='any'): no "
                    f"admissible lag among the searched lags {searched} after "
                    "removing forbidden lags."
                )
            if len(kept) == 1:
                required.add((ci, ei, kept[0]))
                note("required", (ci, ei, kept[0]), [src])
                req_src.setdefault((ci, ei, kept[0]), []).append(src)
                continue
            any_groups[(ci, ei)] = tuple(kept)
            note("any", (ci, ei), [src])
        conflict = sorted((required & forbidden) | (set(leg_req) & forbid_cells))
        if conflict:  # legacy required edges against forbid_edge()
            ci, ei, lag = conflict[0]
            raise ValueError(
                f"{names[ci]} -> {names[ei]} at lag {lag} is required and also "
                "forbidden"
            )
        # A range restricts its pair, so a fixed required lag outside it
        # contradicts it (lag 0 is unrestricted when any_lag0 is False).
        for ci, ei, lag in sorted(set(req_src)):
            if (ci, ei) not in ranges or lag == 0 and not any_lag0:
                continue
            rng, src = ranges[(ci, ei)]
            if lag not in rng:
                other = req_src[(ci, ei, lag)][0]
                raise ValueError(
                    f"{other.label()} requires lag {lag}, outside the range of "
                    f"{src.label()}, which restricts {names[ci]} -> {names[ei]} "
                    "to its lags; widen the range or drop one of them."
                )
        req_all = required | set(leg_req)
        for (ci, ei), group in list(any_groups.items()):
            src = ranges[(ci, ei)][1]
            hit = [lag for lag in group if (ci, ei, lag) in req_all]
            if hit:
                del any_groups[(ci, ei)]  # already satisfied by a required lag
                prov.pop(("any", (ci, ei)), None)
                for lag in hit:
                    if (ci, ei, lag) in required:  # a compiled cell
                        note("required", (ci, ei, lag), [src])
                continue
            if 0 in group and (ei, ci, 0) in req_all:
                # a required e -> c at lag 0 rules out c -> e at lag 0
                group = tuple(lag for lag in group if lag != 0)
                del any_groups[(ci, ei)]
                prov.pop(("any", (ci, ei)), None)
                forbidden.add((ci, ei, 0))
                note("forbidden", (ci, ei, 0), [src])
                if len(group) == 1:
                    required.add((ci, ei, group[0]))
                    req_all.add((ci, ei, group[0]))
                    note("required", (ci, ei, group[0]), [src])
                    continue
                any_groups[(ci, ei)] = group
                note("any", (ci, ei), [src])
        # Every "any" pair is restricted to its range, however many lags of
        # it are left, so adding a forbid never widens the search.
        for (ci, ei), (rng, src) in ranges.items():
            for lag in base if src.lags is None else searched:
                if lag == 0 and not any_lag0:
                    continue
                if lag not in rng and ok(ci, ei, lag):
                    forbidden.add((ci, ei, lag))
                    note("forbidden", (ci, ei, lag), [src])
        both = sorted(
            (ci, ei)
            for ci, ei, lag in req_all
            if lag == 0 and ci < ei and (ei, ci, 0) in req_all
        )
        both += sorted(
            (ci, ei)
            for (ci, ei), group in any_groups.items()
            if ci < ei and 0 in group and 0 in any_groups.get((ei, ci), ())
        )
        if both:
            ci, ei = both[0]
            raise ValueError(
                f"{names[ci]} -> {names[ei]} and {names[ei]} -> {names[ci]} can "
                "both be required at lag 0, a contemporaneous 2-cycle (lag 0 "
                "holds only one direction); "
                "leave lag 0 out of one of the two ranges."
            )
        path = lag0_cycle_names(
            {(ci, ei) for ci, ei, lag in req_all if lag == 0}, names
        )
        if path:
            raise ValueError(
                f"the required lag-0 edges form a directed cycle {path}; a "
                "contemporaneous graph is acyclic, so drop one of them."
            )
        for src in self._ancestor_sources():
            kind = src.method.replace("forbid_", "forbidden_").replace(
                "require_", "required_"
            )
            note(kind, (src.cause, src.effect), [src])
        return ConstraintPlan(
            var_names=tuple(names),
            lags=tuple(searched),
            forbidden=frozenset(forbidden),
            required=frozenset(required),
            any_groups=tuple(sorted(any_groups.items())),
            required_ancestors=tuple(self._required_ancestors),
            forbidden_ancestors=tuple(self._forbidden_ancestors),
            sources=tuple(sources),
            provenance=tuple(
                sorted(
                    ((k, tuple(sorted(v))) for k, v in prov.items()),
                    key=lambda kv: (kv[0][0], repr(kv[0][1])),
                )
            ),
            vacuous=tuple(sorted(vacuous)),
            any_lag0=bool(any_lag0),
            legacy_required_slots=tuple(leg_slots),
        )

    def resolve_lag_constraints(
        self, var_names, lags, *, legacy_edges=False, any_lag0=True
    ):
        """The cells of :meth:`compile` as a :class:`LagConstraints`
        (``forbidden`` / ``required`` sets, ``any_groups`` dict). Legacy
        ``add_*_edge`` cells are left out unless ``legacy_edges``."""
        return self.compile(
            var_names, lags, legacy_edges=legacy_edges, any_lag0=any_lag0
        ).as_lag_constraints()

    # ------------------------------------------------------------------
    # Edge constraints (→ skeleton phase via causal-learn BackgroundKnowledge)
    # ------------------------------------------------------------------

    def add_forbidden_edge(
        self,
        cause: str,
        effect: str,
        cause_lag: int = 0,
        effect_lag: int = 0,
    ) -> "CausalKnowledge":
        """Forbid the direct edge cause(t-cause_lag) → effect(t-effect_lag).

        .. deprecated:: 0.29
            Use ``forbid_edge(cause, effect, lags=cause_lag - effect_lag)`` (swap cause and
            effect when ``cause_lag < effect_lag``); removed in 0.31.
        """
        cause_lag, effect_lag = _legacy_lags(cause_lag, effect_lag)
        _warn_legacy_edge(
            "add_forbidden_edge", "forbid_edge", cause, effect, cause_lag, effect_lag
        )
        self._forbidden_edges.append((cause, effect, cause_lag, effect_lag))
        return self

    def add_required_edge(
        self,
        cause: str,
        effect: str,
        cause_lag: int = 0,
        effect_lag: int = 0,
    ) -> "CausalKnowledge":
        """Require the direct edge cause(t-cause_lag) → effect(t-effect_lag).

        .. deprecated:: 0.29
            Use ``require_edge(cause, effect, lags=cause_lag - effect_lag)``;
            removed in 0.31.
        """
        cause_lag, effect_lag = _legacy_lags(cause_lag, effect_lag)
        _warn_legacy_edge(
            "add_required_edge", "require_edge", cause, effect, cause_lag, effect_lag
        )
        self._required_edges.append((cause, effect, cause_lag, effect_lag))
        return self

    # ------------------------------------------------------------------
    # Ancestral / path constraints (→ orientation phase)
    # ------------------------------------------------------------------

    def require_ancestor(self, ancestor: str, descendant: str) -> "CausalKnowledge":
        """Require a directed path from any lag of *ancestor* to *descendant* at lag 0.

        An existing directed path from any ancestor copy, including lag 0,
        satisfies the constraint. Otherwise, orientation tries to complete a
        semi-directed path, then looks for a bridge through a neighbor of the
        highest-ranked ancestor copy (lags are ranked by absolute correlation
        with the descendant, AR(1)-residualized when enough data is available;
        without data, in ascending order). The bridge counts as found once the edge
        from that copy to the neighbor is oriented or is already directed
        that way, even if the neighbor's onward path is still semi-directed.
        A found bridge skips the direct force-add and can leave the constraint
        unsatisfied. If no semi-directed path is found from any candidate copy
        and no bridge is found, orientation force-adds a direct edge from the
        highest-ranked copy to the descendant, provided that copy exists.

        The lag-0 ancestor copy is eligible as the origin of the semi-directed
        path search or as the source of a bridge edge or force-added edge only
        when ``num_lags == 0``. With positive lags, the search can still pass
        through the lag-0 ancestor copy as an intermediate node.
        Use ``add_required_edge(ancestor, descendant, cause_lag=0)`` to explicitly
        require a contemporaneous edge.

        A constraint on known variables is reported as a violation if it is
        still unsatisfied in the final graph. Constraints on unknown variables
        are reported as ignored.
        """
        self._required_ancestors.append((ancestor, descendant))
        return self

    def forbid_ancestor(self, ancestor: str, descendant: str) -> "CausalKnowledge":
        """Prevent any directed path ancestor → … → descendant.

        Enforced proactively during Meek orientation: any edge orientation
        that would complete a forbidden path is blocked.
        """
        self._forbidden_ancestors.append((ancestor, descendant))
        return self

    def add_required_ancestor(self, ancestor: str, descendant: str):
        """Same as :meth:`require_ancestor` (earlier name)."""
        return self.require_ancestor(ancestor, descendant)

    def add_forbidden_ancestor(self, ancestor: str, descendant: str):
        """Same as :meth:`forbid_ancestor` (earlier name)."""
        return self.forbid_ancestor(ancestor, descendant)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def has_edge_constraints(self) -> bool:
        return bool(self._forbidden_edges or self._required_edges)

    @property
    def has_path_constraints(self) -> bool:
        return bool(self._required_ancestors or self._forbidden_ancestors)

    def _add_legacy_edge(self, required, cause, effect, cause_lag=0, effect_lag=0):
        """``add_*_edge`` without the deprecation warning, for library helpers
        that build knowledge from ``(cause, effect, cause_lag, effect_lag)``."""
        target = self._required_edges if required else self._forbidden_edges
        cause_lag, effect_lag = _legacy_lags(cause_lag, effect_lag)
        target.append((cause, effect, cause_lag, effect_lag))
        return self

    def kinds(self) -> frozenset:
        """The constraint kinds present, for :func:`causalts.knowledge_support.check_supported`.

        ``"edge"``: ``add_forbidden_edge`` / ``add_required_edge``.
        ``"lag_edge"``: ``forbid_edge`` (and its shorthands ``exogenous`` /
        ``sink`` / ``tiers``), and ``require_edge`` at one lag or with
        ``quantifier="all"``. ``"any_lag"``: ``require_edge(quantifier="any")``
        over more than one lag. ``"ancestor"``: ``require_ancestor`` /
        ``forbid_ancestor``.
        """
        return frozenset(_kind_of(s) for s in self._sources())

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def to_background_knowledge(
        self, var_names, num_lags, include_C=False, num_c_cols=None
    ):
        """Convert edge constraints to a causal-learn BackgroundKnowledge object.

        Used internally by run_cdnots / run_cdnots_plus for the skeleton phase.
        ``forbid_edge()`` and ``require_edge(quantifier="all")`` constraints become forbidden
        and required lag copies over the window ``0..num_lags``.
        ``require_edge(quantifier="any")`` groups need the skeleton search itself, so
        they raise here; :func:`run_cdnots` and :func:`run_cdnots_plus`
        handle them.
        """
        from .phase3_utils import plan_background_knowledge

        plan = self.compile(var_names, range(num_lags + 1), legacy_edges=True)
        if plan.any_groups:
            raise NotImplementedError(
                "require_edge(..., quantifier='any') cannot be expressed as "
                "BackgroundKnowledge; pass the knowledge to run_cdnots / "
                "run_cdnots_plus instead."
            )
        return plan_background_knowledge(plan, num_lags, include_C, num_c_cols)

    def _node_idx(
        self, var_name: str, lag: int, var_names: list, n_per_lag: int
    ) -> int:
        return var_names.index(var_name) + lag * n_per_lag

    def resolve_forbidden_ancestor_pairs(
        self,
        var_names: list,
        num_lags: int,
        include_C: bool = False,
        num_c_cols: int | None = None,
    ) -> list[tuple[int, int]]:
        """Return (a_idx, d_idx) pairs for all lag copies of each forbidden ancestor.

        Each ancestor variable is expanded to all lag copies (lag 0..num_lags).
        The descendant is always at lag 0 (current time).
        """
        if not self._forbidden_ancestors:
            return []
        n_per_lag = len(var_names) + count_c_cols(include_C, num_c_cols)
        pairs = []
        for ancestor, desc in self._forbidden_ancestors:
            if ancestor not in var_names or desc not in var_names:
                continue
            d_idx = self._node_idx(desc, 0, var_names, n_per_lag)
            for lag in range(num_lags + 1):
                a_idx = self._node_idx(ancestor, lag, var_names, n_per_lag)
                if a_idx != d_idx:
                    pairs.append((a_idx, d_idx))
        return pairs

    def resolve_required_ancestor_pairs(
        self,
        var_names: list,
        num_lags: int,
        include_C: bool = False,
        num_c_cols: int | None = None,
    ) -> list[tuple[int, int]]:
        """Return (a_idx, d_idx) pairs for all lag copies of each required ancestor."""
        if not self._required_ancestors:
            return []
        n_per_lag = len(var_names) + count_c_cols(include_C, num_c_cols)
        pairs = []
        for ancestor, desc in self._required_ancestors:
            if ancestor not in var_names or desc not in var_names:
                continue
            d_idx = self._node_idx(desc, 0, var_names, n_per_lag)
            for lag in range(num_lags + 1):
                a_idx = self._node_idx(ancestor, lag, var_names, n_per_lag)
                if a_idx != d_idx:
                    pairs.append((a_idx, d_idx))
        return pairs

    def validate(self) -> list[str]:
        """Return a list of conflict descriptions (empty = no conflicts).

        Checks only the legacy constraints: ``add_required_edge`` /
        ``add_forbidden_edge`` and the ancestor constraints. It does not see
        :meth:`forbid_edge` / :meth:`require_edge` (an empty list is no
        guarantee for those); :meth:`compile` with the run's variables and
        lags, ``compile(var_names, lags)``, validates every constraint and
        raises on the first problem.

        Detects:

        * ``required_ancestor(A, D)`` + ``forbidden_ancestor(A, D)``
        * ``required_edge(A, D, lag)`` + ``forbidden_edge(A, D, lag)``
        * ``required_edge(A, D, ...)`` + ``forbidden_ancestor(A, D)``
          — the required edge would create the forbidden path
        """
        issues = []
        req_anc = {(a, d) for a, d in self._required_ancestors}
        forb_anc = {(a, d) for a, d in self._forbidden_ancestors}
        req_edges = {(c, e, cl, el) for c, e, cl, el in self._required_edges}
        forb_edges = {(c, e, cl, el) for c, e, cl, el in self._forbidden_edges}

        for pair in req_anc & forb_anc:
            issues.append(
                f"required_ancestor{pair} conflicts with forbidden_ancestor{pair}"
            )
        for tup in req_edges & forb_edges:
            issues.append(
                f"required_edge({tup[0]}→{tup[1]} lag={tup[2]}) conflicts with "
                f"forbidden_edge at same lag"
            )
        for c, e, cl, el in self._required_edges:
            if (c, e) in forb_anc:
                issues.append(
                    f"required_edge({c}→{e}) conflicts with forbidden_ancestor({c},{e}): "
                    "the required edge creates the forbidden path"
                )
        return issues

    # ------------------------------------------------------------------
    # Plain-data form (a knowledge file, summary.json)
    # ------------------------------------------------------------------

    _DICT_KEYS = (
        "forbid",
        "require",
        "exogenous",
        "sink",
        "tiers",
        "tiers_contemporaneous_only",
        "allowed_lags",
        "require_ancestor",
        "forbid_ancestor",
    )
    _EDGE_KEYS = {
        "forbid": ("cause", "effect", "lags"),
        "require": ("cause", "effect", "lags", "quantifier"),
    }
    _ANCESTOR_KEYS = ("ancestor", "descendant")

    @staticmethod
    def _dict_lags(lags, where):
        """A ``lags`` value of a knowledge dict: None (every searched lag), an
        int, a list of ints, or ``{"min": a, "max": b}`` (inclusive). The lag
        values are checked by :func:`strict_lag_domain` when the constraint is
        added."""
        if lags is None or isinstance(lags, (int, list)):
            return lags
        if isinstance(lags, dict):
            if set(lags) != {"min", "max"}:
                raise ValueError(
                    f"{where}: a lag range is {{'min': a, 'max': b}}, got keys "
                    f"{sorted(lags)}"
                )
            lo, hi = lags["min"], lags["max"]
            for v in (lo, hi):
                if isinstance(v, bool) or not isinstance(v, int):
                    raise ValueError(
                        f"{where}: lag range bounds must be integers, got {v!r}"
                    )
            if lo > hi:
                raise ValueError(f"{where}: lag range min {lo} is above max {hi}")
            return range(lo, hi + 1)
        raise ValueError(
            f"{where}: lags must be null, an integer, a list of integers or "
            f"{{'min': a, 'max': b}}, got {lags!r}"
        )

    @staticmethod
    def _dict_list(data, key, item):
        """``data[key]`` as a list (empty when absent); ``item`` names one entry
        in messages."""
        value = data.get(key, [])
        if not isinstance(value, list):
            raise ValueError(f"{key} must be a list of {item}, got {value!r}")
        return value

    @staticmethod
    def _dict_entry(entry, allowed, required, where):
        if not isinstance(entry, dict):
            raise ValueError(f"{where} must be an object, got {entry!r}")
        unknown = sorted(set(entry) - set(allowed))
        if unknown:
            raise ValueError(
                f"{where}: unknown key(s) {unknown}; allowed: {list(allowed)}"
            )
        missing = [k for k in required if k not in entry]
        if missing:
            raise ValueError(f"{where}: missing key(s) {missing}")
        for k in required:
            if not isinstance(entry[k], str):
                raise ValueError(
                    f"{where}: {k} must be a variable name (a string), got "
                    f"{entry[k]!r}"
                )
        return entry

    @classmethod
    def from_dict(cls, data: dict) -> "CausalKnowledge":
        """Build a :class:`CausalKnowledge` from plain data, such as a JSON file.

        Keys, all optional::

            {
              "forbid": [{"cause": "river", "effect": "rain", "lags": [0, 1]}],
              "require": [{"cause": "rain", "effect": "river",
                           "lags": {"min": 1, "max": 3}, "quantifier": "any"}],
              "exogenous": ["temp"],
              "sink": ["river"],
              "tiers": [["temp"], ["rain", "river"]],
              "tiers_contemporaneous_only": false,
              "allowed_lags": [1, 5, 10],
              "require_ancestor": [{"ancestor": "temp", "descendant": "river"}],
              "forbid_ancestor": []
            }

        Each ``forbid`` / ``require`` entry is one :meth:`forbid_edge` /
        :meth:`require_edge` call. ``lags`` is omitted or null for every searched
        lag, an int, a list of ints, or ``{"min": a, "max": b}`` (inclusive);
        ``quantifier`` defaults to ``"any"``. ``exogenous`` and ``sink`` are one
        :meth:`exogenous` / :meth:`sink` call each, ``tiers`` one :meth:`tiers`
        call, ``allowed_lags`` one :meth:`allowed_lags` call. Unknown keys, at the top or in an entry, raise ``ValueError``, as do
        values the methods reject. :meth:`to_dict` writes the same shape.
        """
        if not isinstance(data, dict):
            raise ValueError(
                f"knowledge must be an object with keys {list(cls._DICT_KEYS)}, "
                f"got {type(data).__name__}"
            )
        unknown = sorted(set(data) - set(cls._DICT_KEYS))
        if unknown:
            raise ValueError(
                f"unknown knowledge key(s) {unknown}; allowed: {list(cls._DICT_KEYS)}"
            )
        kn = cls()
        for key, method in (("forbid", kn.forbid_edge), ("require", kn.require_edge)):
            allowed = cls._EDGE_KEYS[key]
            for k, entry in enumerate(cls._dict_list(data, key, "edge objects")):
                where = f"{key}[{k}]"
                e = cls._dict_entry(entry, allowed, ("cause", "effect"), where)
                kw = {"lags": cls._dict_lags(e.get("lags"), where)}
                if "quantifier" in e:
                    kw["quantifier"] = e["quantifier"]
                try:
                    method(e["cause"], e["effect"], **kw)
                except (TypeError, ValueError) as err:
                    raise ValueError(f"{where}: {err}") from None
        for key, method in (("exogenous", kn.exogenous), ("sink", kn.sink)):
            names = cls._dict_list(data, key, "variable names")
            if names:
                if not all(isinstance(v, str) for v in names):
                    raise ValueError(f"{key} must be a list of variable names")
                try:
                    method(*names)
                except (TypeError, ValueError) as err:
                    raise ValueError(f"{key}: {err}") from None
        flag = data.get("tiers_contemporaneous_only", False)
        if not isinstance(flag, bool):
            raise ValueError(
                f"tiers_contemporaneous_only must be true or false, got {flag!r}"
            )
        tiers = cls._dict_list(data, "tiers", "tiers")
        if tiers:
            if not all(
                isinstance(t, list) and all(isinstance(v, str) for v in t)
                for t in tiers
            ):
                raise ValueError(
                    "tiers must be a list of tiers, each a list of variable names"
                )
            try:
                kn.tiers(tiers, contemporaneous_only=flag)
            except (TypeError, ValueError) as err:
                raise ValueError(f"tiers: {err}") from None
        elif flag:
            raise ValueError("tiers_contemporaneous_only is set but tiers is empty")
        if data.get("allowed_lags") is not None:
            allowed = data["allowed_lags"]
            if not isinstance(allowed, list):
                raise ValueError(
                    f"allowed_lags must be a list of lags, got {allowed!r}"
                )
            try:
                kn.allowed_lags(allowed)
            except (TypeError, ValueError) as err:
                raise ValueError(f"allowed_lags: {err}") from None
        for key, method in (
            ("require_ancestor", kn.require_ancestor),
            ("forbid_ancestor", kn.forbid_ancestor),
        ):
            for k, entry in enumerate(cls._dict_list(data, key, "ancestor objects")):
                where = f"{key}[{k}]"
                e = cls._dict_entry(
                    entry, cls._ANCESTOR_KEYS, cls._ANCESTOR_KEYS, where
                )
                try:
                    method(e["ancestor"], e["descendant"])
                except (TypeError, ValueError) as err:
                    raise ValueError(f"{where}: {err}") from None
        return kn

    def to_dict(self) -> dict:
        """This knowledge as plain data, in the shape :meth:`from_dict` reads.

        One canonical form: ``lags`` is a sorted list or null, every
        ``require`` entry has its ``quantifier``, ``exogenous`` / ``sink`` list
        each name once, and empty keys are left out. Raises ``ValueError`` for
        what the file format cannot hold: the deprecated ``add_forbidden_edge``
        / ``add_required_edge`` constraints, more than one :meth:`tiers`
        call, or a variable name that is not a string.
        """
        bad = [v for v in self.variable_names() if not isinstance(v, str)]
        if bad:
            raise ValueError(
                f"variable names must be strings to have a plain-data form; got {bad!r}"
            )
        if self._forbidden_edges or self._required_edges:
            raise ValueError(
                "add_forbidden_edge / add_required_edge constraints have no "
                "plain-data form; use forbid_edge / require_edge"
            )
        tiers_calls = [
            (sp, lags) for kind, sp, lags in self._forbid_sugar if kind == "tiers"
        ]
        if len(tiers_calls) > 1:
            raise ValueError(
                "more than one tiers() call has no plain-data form; merge them "
                "into one call"
            )

        def lags_out(lags):
            return None if lags is None else list(lags)

        out = {}
        if self._lag_forbidden:
            out["forbid"] = [
                {"cause": c, "effect": e, "lags": lags_out(lags)}
                for c, e, lags in self._lag_forbidden
            ]
        if self._lag_required:
            out["require"] = [
                {"cause": c, "effect": e, "lags": lags_out(lags), "quantifier": q}
                for c, e, lags, q in self._lag_required
            ]
        for key in ("exogenous", "sink"):
            names = [v for kind, sp, _ in self._forbid_sugar if kind == key for v in sp]
            if names:
                out[key] = list(dict.fromkeys(names))
        if tiers_calls:
            spec, lags = tiers_calls[0]
            out["tiers"] = [list(t) for t in spec]
            out["tiers_contemporaneous_only"] = lags is not None
        allowed = self.get_allowed_lags()
        if allowed is not None:
            out["allowed_lags"] = allowed
        if self._required_ancestors:
            out["require_ancestor"] = [
                {"ancestor": a, "descendant": d} for a, d in self._required_ancestors
            ]
        if self._forbidden_ancestors:
            out["forbid_ancestor"] = [
                {"ancestor": a, "descendant": d} for a, d in self._forbidden_ancestors
            ]
        return out

    def variable_names(self) -> list:
        """Every variable name the constraints mention, in first-seen order
        (ancestor constraints included), for checking them against the data's
        columns before a run."""
        names = []
        for c, e, *_ in self._lag_forbidden + self._lag_required:
            names += [c, e]
        for c, e, *_ in self._forbidden_edges + self._required_edges:
            names += [c, e]
        for kind, spec, _ in self._forbid_sugar:
            if kind == "tiers":
                names += [v for tier in spec for v in tier]
            elif kind != "allowed_lags":  # its spec holds lags
                names += list(spec)
        for a, d in self._required_ancestors + self._forbidden_ancestors:
            names += [a, d]
        return list(dict.fromkeys(names))

    def __repr__(self) -> str:
        parts = []
        if self._forbidden_edges:
            parts.append(f"forbidden_edges={len(self._forbidden_edges)}")
        if self._required_edges:
            parts.append(f"required_edges={len(self._required_edges)}")
        if self._required_ancestors:
            parts.append(f"required_ancestors={self._required_ancestors}")
        if self._forbidden_ancestors:
            parts.append(f"forbidden_ancestors={self._forbidden_ancestors}")
        if self._lag_forbidden:
            parts.append(f"forbid_edge={self._lag_forbidden}")
        if self._lag_required:
            parts.append(f"require_edge={self._lag_required}")
        for kind, spec, lags in self._forbid_sugar:
            extra = ", contemporaneous_only=True" if lags else ""
            parts.append(f"{kind}={list(spec)}{extra}")
        return f"CausalKnowledge({', '.join(parts)})"


# Earlier name of the same class, kept so existing code keeps working.
AncestralKnowledge = CausalKnowledge


# ---------------------------------------------------------------------------
# Semi-directed BFS
# ---------------------------------------------------------------------------


def _semi_directed_bfs(
    cg,
    start: int,
    end: int,
    exclude_nodes: set | None = None,
    background_knowledge=None,
    n_per_lag: int | None = None,
) -> list[int] | None:
    """Find shortest semi-directed path from *start* to *end* in *cg*.

    Follows directed edges only in the forward direction and undirected edges
    in both directions.  Returns the list of node indices (inclusive) or
    ``None`` if no path exists.

    Parameters
    ----------
    exclude_nodes : set of int, optional
        Node indices that must not appear as INTERMEDIATE nodes (they can
        still be the start or end).  Used to block autoregressive stepping
        stones through past copies of the descendant variable.
    background_knowledge : BackgroundKnowledge, optional
        An undirected edge is not followed in a direction it forbids (or
        whose reverse it requires): the caller orients the path's edges along
        it. A one-sided lag-0 forbid keeps such an edge in the graph.
    n_per_lag : int, optional
        Nodes per lag slice, to check knowledge at the lag-0 anchor of a
        time-shifted pair as well.
    """
    n = cg.G.num_vars
    if start == end:
        return [start]

    visited = {start}
    queue = deque([[start]])

    while queue:
        path = queue.popleft()
        current = path[-1]
        for nxt in range(n):
            if nxt in visited:
                continue
            # Block excluded intermediate nodes (but always allow the endpoint)
            if nxt != end and exclude_nodes and nxt in exclude_nodes:
                continue
            # Can we traverse current → nxt?
            if (
                cg.is_undirected(current, nxt)
                and _knowledge_allows(cg, current, nxt, background_knowledge, n_per_lag)
            ) or cg.is_fully_directed(current, nxt):
                if nxt == end:
                    return path + [nxt]
                visited.add(nxt)
                queue.append(path + [nxt])
    return None


def _knowledge_allows(
    cg, x: int, y: int, background_knowledge, n_per_lag: int | None = None
) -> bool:
    """Whether background knowledge allows orienting x -> y.

    With ``n_per_lag`` the pair's shallowest shift-class copy is checked too:
    ``make_background_knowledge`` anchors edge knowledge there.
    """
    if background_knowledge is None:
        return True
    pairs = {(x, y)}
    if n_per_lag:
        shift = min(x, y) // n_per_lag * n_per_lag
        pairs.add((x - shift, y - shift))
    nodes = cg.G.nodes
    return not any(
        background_knowledge.is_forbidden(nodes[a], nodes[b])
        or background_knowledge.is_required(nodes[b], nodes[a])
        for a, b in pairs
    )


# ---------------------------------------------------------------------------
# Required-ancestor orientation pass
# ---------------------------------------------------------------------------


def _directed_path(graph, a, d):
    """Shortest directed path ``a -> ... -> d`` (node list) or None.

    ``i -> j`` is causal-learn's ``graph[i, j] == -1 and graph[j, i] == 1``.
    """
    prev = {a: None}
    queue = deque([a])
    while queue:
        u = queue.popleft()
        if u == d:
            path = [d]
            while prev[path[-1]] is not None:
                path.append(prev[path[-1]])
            return path[::-1]
        for v in np.flatnonzero((graph[u] == -1) & (graph[:, u] == 1)):
            v = int(v)
            if v not in prev:
                prev[v] = u
                queue.append(v)
    return None


def _shift_within(col, lag: int, block_id=None) -> np.ndarray:
    """``col`` moved down ``lag`` rows, NaN where the source row lies in another
    ``block_id`` run, so a lag never spans the seam between two datasets."""
    col = np.asarray(col, dtype=float)
    if block_id is not None and len(block_id) != len(col):
        raise ValueError(f"block_id has length {len(block_id)}, expected {len(col)}")
    out = np.full(len(col), np.nan)
    if lag < len(col):
        out[lag:] = col[: len(col) - lag]
        if block_id is not None and lag:
            # Runs, not labels: a label that recurs later is a new block, as
            # in the lag embedding itself.
            from ..utils._embedding import block_run_ids

            runs = block_run_ids(block_id).to_numpy()
            out[lag:][runs[lag:] != runs[: len(col) - lag]] = np.nan
    return out


def apply_ancestral_constraints(
    cg,
    knowledge: CausalKnowledge,
    var_names: list,
    num_lags: int,
    include_C: bool = False,
    background_knowledge=None,
    df=None,
    verbose: bool = False,
    num_c_cols: int | None = None,
    block_id=None,
) -> tuple:
    """Enforce ancestral constraints on an oriented CausalGraph.

    Called after the full CDNOTS orientation pipeline (uc_sepset + Meek +
    Phase 3).  Returns ``(cg, violations)`` where *violations* is a dict
    with ``"required"`` and ``"forbidden"`` lists of (ancestor, descendant)
    name pairs that could not be satisfied, and ``"ignored"``: the
    ``(kind, ancestor, descendant)`` constraints naming unknown variables.
    ``run_cdnots`` / ``run_cdnots_plus`` put it on
    ``result.ancestral_violations`` and warn about unsatisfied ones.

    Required ancestors
    ------------------
    See :meth:`CausalKnowledge.require_ancestor` for how existing
    paths, path orientation, bridge orientation, and direct edge addition
    handle a constraint.
    After any required-ancestor edge changes, Meek is re-run.

    Forbidden ancestors
    -------------------
    Proactive enforcement happens in Meek (``forbidden_ancestor_pairs``).
    This function checks for any remaining violations post-hoc and reports them.
    """
    import warnings

    from causallearn.graph.Edge import Edge
    from causallearn.graph.Endpoint import Endpoint

    from .meek import meek, reaches

    # Warn on conflicting constraints before doing anything
    conflicts = knowledge.validate()
    if conflicts:
        warnings.warn(
            "CausalKnowledge has conflicting constraints:\n  " + "\n  ".join(conflicts),
            UserWarning,
            stacklevel=3,
        )

    violations = {"required": [], "forbidden": [], "ignored": []}

    if not knowledge.has_path_constraints:
        return cg, violations

    # A constraint naming a variable the data does not have cannot be enforced;
    # it is recorded under violations["ignored"] and the callers warn about it.
    for kind, pairs in (
        ("required_ancestor", knowledge._required_ancestors),
        ("forbidden_ancestor", knowledge._forbidden_ancestors),
    ):
        for a, d in pairs:
            if a not in var_names or d not in var_names:
                violations["ignored"].append((kind, a, d))

    n = cg.G.num_vars
    n_per_lag = len(var_names) + count_c_cols(include_C, num_c_cols)
    forb_pairs = knowledge.resolve_forbidden_ancestor_pairs(
        var_names, num_lags, include_C, num_c_cols=num_c_cols
    )

    def _shift(col, lag: int) -> np.ndarray:
        return _shift_within(col, lag, block_id)

    def _var_label(idx: int) -> str:
        lag = idx // n_per_lag
        vi = idx % n_per_lag
        name = var_names[vi] if vi < len(var_names) else f"C{vi - len(var_names)}"
        return f"{name}(t-{lag})" if lag else name

    def _best_lag_order(anc_name: str, desc_name: str) -> list[int]:
        """Return ancestor lag candidates for path search, bridge, and force-add.

        With data for both variables, rank positive lags by absolute Pearson r
        with the descendant, using AR(1) residuals when enough observations
        are available. Without those data, use ascending positive lag order.
        Return only lag 0 when ``num_lags == 0``.
        """
        if num_lags == 0:
            return [0]

        lagged = list(range(1, num_lags + 1))

        if df is not None and anc_name in df.columns and desc_name in df.columns:
            d_raw = df[desc_name].values
            a_base = df[anc_name].values

            # AR(1) residualize the descendant: d_col = desc(t) - β·desc(t-1)
            d_col = d_raw.copy().astype(float)
            yp = _shift(d_raw, 1)
            mask_ar = ~np.isnan(d_raw) & ~np.isnan(yp)
            if mask_ar.sum() >= 10:
                A = np.column_stack([np.ones(mask_ar.sum()), yp[mask_ar]])
                coef, *_ = np.linalg.lstsq(A, d_raw[mask_ar], rcond=None)
                resid = np.full(len(d_raw), np.nan)
                resid[mask_ar] = d_raw[mask_ar] - A @ coef
                d_col = resid

            scores = []
            for lag in lagged:
                a_col = _shift(a_base, lag)
                mask = ~np.isnan(a_col) & ~np.isnan(d_col)
                r = (
                    abs(np.corrcoef(a_col[mask], d_col[mask])[0, 1])
                    if mask.sum() >= 5
                    else -1.0
                )
                scores.append((lag, r if np.isfinite(r) else -1.0))
            scores.sort(key=lambda x: x[1], reverse=True)
            lagged = [lag for lag, _ in scores]

        return lagged  # lag-0 excluded: use add_required_edge(cause_lag=0) for contemporaneous

    def _orient_edge(xi: int, xj: int) -> None:
        # Required-ancestor knowledge is a hard constraint: it may orient an
        # edge Meek left undirected as a conflict, which then is one no more.
        conflicts = getattr(cg, "conflict_edges", None)
        if conflicts:
            conflicts.discard((xi, xj))
            conflicts.discard((xj, xi))
        edge1 = cg.G.get_edge(cg.G.nodes[xi], cg.G.nodes[xj])
        if edge1 is not None:
            if not reaches(cg.G.graph, xj, xi):
                cg.G.remove_edge(edge1)
        cg.G.add_edge(
            Edge(cg.G.nodes[xi], cg.G.nodes[xj], Endpoint.TAIL, Endpoint.ARROW)
        )

    oriented_any = False

    # --- Required ancestor: Pearson-guided lag selection + BFS orientation ---
    for anc_name, desc_name in knowledge._required_ancestors:
        if anc_name not in var_names or desc_name not in var_names:
            continue

        d_idx = var_names.index(desc_name)  # lag-0 descendant node
        if d_idx >= n:
            continue

        # Already satisfied by any lag copy?
        already_satisfied = any(
            reaches(cg.G.graph, var_names.index(anc_name) + lag * n_per_lag, d_idx)
            for lag in range(num_lags + 1)
            if var_names.index(anc_name) + lag * n_per_lag < n
        )
        if already_satisfied:
            continue

        # Exclude other lag copies of the descendant as BFS intermediate nodes
        # to prevent autoregressive stepping-stone paths like X2(t-k)→X5(t-k)→…→X5(t)
        desc_var_idx = var_names.index(desc_name)
        exclude_desc_lags = {
            desc_var_idx + lag * n_per_lag
            for lag in range(1, num_lags + 1)
            if desc_var_idx + lag * n_per_lag < n
        }

        # Try lags in AR-residualized Pearson-ranked order; use first with a valid path
        lag_order = _best_lag_order(anc_name, desc_name)
        path_found = False
        for lag in lag_order:
            a_idx = var_names.index(anc_name) + lag * n_per_lag
            if a_idx >= n:
                continue
            path = _semi_directed_bfs(
                cg,
                a_idx,
                d_idx,
                exclude_nodes=exclude_desc_lags,
                background_knowledge=background_knowledge,
                n_per_lag=n_per_lag,
            )
            if path is not None:
                for k in range(len(path) - 1):
                    xi, xj = path[k], path[k + 1]
                    if cg.is_undirected(xi, xj):
                        _orient_edge(xi, xj)
                        oriented_any = True
                        if verbose:
                            print(
                                f"[CausalKnowledge] Oriented {_var_label(xi)} → "
                                f"{_var_label(xj)} (required_ancestor, lag={lag})"
                            )
                path_found = True
                break

        if not path_found:
            best_k = lag_order[0] if lag_order else 1
            a_idx_best = var_names.index(anc_name) + best_k * n_per_lag

            # --- Step 3: Bridge search —
            # Look for a direct skeleton neighbor of A(t-best_k) that already
            # has a semi-directed path to D(t). Orient the A→neighbor edge and
            # let the existing path handle the rest. Bounded to direct neighbors only.
            bridge_found = False
            if a_idx_best < n:
                neighbors_of_a = [
                    nb
                    for nb in range(n)
                    if nb != a_idx_best
                    and nb not in exclude_desc_lags
                    and (
                        (
                            cg.is_undirected(a_idx_best, nb)
                            and _knowledge_allows(
                                cg, a_idx_best, nb, background_knowledge, n_per_lag
                            )
                        )
                        or cg.is_fully_directed(a_idx_best, nb)
                    )
                ]
                reachable_bridges = [
                    nb
                    for nb in neighbors_of_a
                    if _semi_directed_bfs(
                        cg,
                        nb,
                        d_idx,
                        exclude_nodes=exclude_desc_lags,
                        background_knowledge=background_knowledge,
                        n_per_lag=n_per_lag,
                    )
                    is not None
                ]
                if reachable_bridges:
                    # Pick the bridge with highest |Pearson r| with ancestor variable
                    def _bridge_score(nb_idx: int) -> float:
                        vi = nb_idx % n_per_lag
                        nb_var = var_names[vi] if vi < len(var_names) else None
                        if nb_var is None or df is None or nb_var not in df.columns:
                            return -1.0
                        nb_lag = nb_idx // n_per_lag
                        nb_col = _shift(df[nb_var].values, nb_lag)
                        anc_col = _shift(df[anc_name].values, best_k)
                        mask = ~np.isnan(nb_col) & ~np.isnan(anc_col)
                        if mask.sum() < 5:
                            return -1.0
                        r = abs(np.corrcoef(nb_col[mask], anc_col[mask])[0, 1])
                        return r if np.isfinite(r) else -1.0

                    best_bridge = max(reachable_bridges, key=_bridge_score)

                    if cg.is_undirected(a_idx_best, best_bridge):
                        _orient_edge(a_idx_best, best_bridge)
                        oriented_any = True
                        bridge_found = True
                        if verbose:
                            print(
                                f"[CausalKnowledge] Bridge-oriented "
                                f"{_var_label(a_idx_best)} → {_var_label(best_bridge)} "
                                f"(required_ancestor via bridge to {desc_name})"
                            )
                    elif cg.is_fully_directed(a_idx_best, best_bridge):
                        # Edge already oriented A→bridge; the path exists implicitly
                        bridge_found = True

            # --- Step 4: Direct force-add as last resort ---
            if not bridge_found:
                # never force-add a direct edge the knowledge forbids: the
                # final check below reports the constraint instead
                if a_idx_best < n and _knowledge_allows(
                    cg, a_idx_best, d_idx, background_knowledge, n_per_lag
                ):
                    edge_ex = cg.G.get_edge(cg.G.nodes[a_idx_best], cg.G.nodes[d_idx])
                    if edge_ex is not None:
                        cg.G.remove_edge(edge_ex)
                    else:
                        # Provenance for explain_edge: an adjacency no test
                        # kept. A new frozenset, so a graph copied from this
                        # one is never changed through it.
                        cg.ancestral_added = frozenset(
                            getattr(cg, "ancestral_added", None) or ()
                        ) | {(a_idx_best, d_idx)}
                    cg.G.add_edge(
                        Edge(
                            cg.G.nodes[a_idx_best],
                            cg.G.nodes[d_idx],
                            Endpoint.TAIL,
                            Endpoint.ARROW,
                        )
                    )
                    oriented_any = True
                    if verbose:
                        print(
                            f"[CausalKnowledge] Force-added "
                            f"{_var_label(a_idx_best)} → {_var_label(d_idx)} "
                            f"(required_ancestor, no bridge, lag={best_k})"
                        )
                # else: no (allowed) copy; the final check below reports it.

    # Re-run Meek to propagate required_ancestor orientations
    if oriented_any:
        cg = meek(
            cg,
            background_knowledge=background_knowledge,
            num_lags=num_lags,
            forbidden_ancestor_pairs=forb_pairs if forb_pairs else None,
        )

    # --- Forbidden ancestor: reactive two-pass last-edge removal ---
    #
    # Pass 1: Remove A(t-k)→D AND all lag-shifted propagated copies
    #         A(t-k-1)→D(t-1), A(t-k-2)→D(t-2), ...
    #         This mirrors skeleton_discovery.remove_edge lag-propagation and
    #         prevents spurious Pass-2 triggers via autoregressive chains.
    # Pass 2: If a genuine multi-hop path still exists, remove last-hop Y→D.
    # Undirected Y—D is never touched; proactive Meek guard prevents →D.

    owned_origin = [None]  # the ambiguous_origin dict this step copied

    def _mark_new_triples_ambiguous(a: int, b: int) -> None:
        """Mark the triples a - m - b that removing a - b unshields as ambiguous.

        The collider step never classified them, so Meek must not treat them
        as known non-colliders and orient through them.
        """
        common = set(cg.neighbors(a)) & set(cg.neighbors(b))
        if not common:
            return
        if not hasattr(cg, "ambiguous_triples"):
            cg.ambiguous_triples = set()
        for m in common:
            if cg.is_fully_directed(a, m) and cg.is_fully_directed(b, m):
                continue  # already an oriented collider
            cg.ambiguous_triples.update({(a, int(m), b), (b, int(m), a)})
            origin = getattr(cg, "ambiguous_origin", None)
            if origin is not None:
                if origin is not owned_origin[0]:
                    # Copied once: it may be shared with the graph cg came from.
                    origin = cg.ambiguous_origin = owned_origin[0] = dict(origin)
                origin[(a, int(m), b)] = origin[(b, int(m), a)] = "unshielded"

    def _required(a: int, b: int) -> bool:
        return background_knowledge is not None and background_knowledge.is_required(
            cg.G.nodes[a], cg.G.nodes[b]
        )

    pending = []  # edges removed by the current cut, logged once it is kept
    cut_log = []  # removals not yet printed (the cut-set search may replace them)

    def _cuttable_copies(xi: int, xj: int, graph=None):
        """xi→xj and its lag-shifted copies that are fully directed, not required."""
        graph = cg.G.graph if graph is None else graph
        max_step = max(xi // n_per_lag, xj // n_per_lag)
        out = []
        for shift in range(num_lags - max_step + 1):
            nx = xi + shift * n_per_lag
            ny = xj + shift * n_per_lag
            if nx >= n or ny >= n:
                break
            if graph[nx, ny] == -1 and graph[ny, nx] == 1 and not _required(nx, ny):
                out.append((nx, ny))
        return out

    def _remove_edge_with_lags(xi: int, xj: int) -> bool:
        """Remove xi→xj and all lag-shifted copies; return True if anything removed.

        A required copy is kept.
        """
        did_remove = False
        for nx, ny in _cuttable_copies(xi, xj):
            e = cg.G.get_edge(cg.G.nodes[nx], cg.G.nodes[ny])
            if e is not None:
                cg.G.remove_edge(e)
                _mark_new_triples_ambiguous(nx, ny)
                did_remove = True
                pending.append((nx, ny))
        return did_remove

    def _satisfied_required_ancestors(graph=None):
        graph = cg.G.graph if graph is None else graph
        out = set()
        for anc_name, desc_name in knowledge._required_ancestors:
            if anc_name not in var_names or desc_name not in var_names:
                continue
            d = var_names.index(desc_name)
            a0 = var_names.index(anc_name)
            if any(
                reaches(graph, a0 + lag * n_per_lag, d)
                for lag in range(num_lags + 1)
                if a0 + lag * n_per_lag < n
            ):
                out.add((anc_name, desc_name))
        return out

    def _cut(remove, reason: str) -> bool:
        """Run ``remove()``; keep the cut only if it removed something and
        every satisfied required ancestor is still satisfied."""
        pending.clear()
        if not knowledge._required_ancestors:
            kept = remove()
        else:
            needed = _satisfied_required_ancestors()
            # remove() only deletes fully directed edges (listed in pending)
            # and adds ambiguous triples, so both are easy to undo.
            saved_amb = set(getattr(cg, "ambiguous_triples", set()))
            saved_origin = dict(getattr(cg, "ambiguous_origin", None) or {})
            kept = remove() and needed <= _satisfied_required_ancestors()
            if not kept:
                for u, v in pending:
                    cg.G.add_directed_edge(cg.G.nodes[u], cg.G.nodes[v])
                cg.ambiguous_triples = saved_amb
                if getattr(cg, "ambiguous_origin", None) is not None:
                    cg.ambiguous_origin = owned_origin[0] = saved_origin
        if kept:
            cut_log.extend((u, v, reason) for u, v in pending)
        return kept

    def _print_cut_log():
        if verbose:
            for u, v, reason in cut_log:
                print(
                    f"[CausalKnowledge] Removed {_var_label(u)} → "
                    f"{_var_label(v)} ({reason})"
                )

    def _remove_one(u: int, v: int) -> bool:
        e = cg.G.get_edge(cg.G.nodes[u], cg.G.nodes[v])
        if e is None:
            return False
        cg.G.remove_edge(e)
        _mark_new_triples_ambiguous(u, v)
        pending.append((u, v))
        return True

    def _violated(graph):
        return [
            (a, d) for a, d in forb_pairs if a < n and d < n and reaches(graph, a, d)
        ]

    def _search_cut_set(graph):
        """Fewest non-required directed edges (up to _CUT_SEARCH_MAX_SIZE) whose
        removal leaves no forbidden path and keeps every satisfied required
        ancestor, or None.

        Edges are cut with their lag copies, as in the passes above (the limit then
        counts an edge and its copies as one), if some such set works; otherwise
        one at a time.
        """
        pairs = _violated(graph)
        # For each satisfied required ancestor, the (lag copy, descendant) pairs
        # any one of which keeps it satisfied.
        needed = []
        for anc_name, desc_name in _satisfied_required_ancestors(graph):
            a0, d = var_names.index(anc_name), var_names.index(desc_name)
            needed.append(
                [
                    (a0 + lag * n_per_lag, d)
                    for lag in range(num_lags + 1)
                    if a0 + lag * n_per_lag < n
                ]
            )
        edges = [
            (int(u), int(v))
            for u, v in zip(*np.nonzero((graph == -1) & (graph.T == 1)))
            if not _required(int(u), int(v))
            and any(reaches(graph, a, u) and reaches(graph, v, d) for a, d in pairs)
        ]

        seen = set()  # cuts tried, shared by both rounds

        def smallest(groups):
            tried = 0  # per round, so the single-edge round always gets its turn
            for k in range(1, min(len(groups), _CUT_SEARCH_MAX_SIZE) + 1):
                for combo in combinations(groups, k):
                    cut = list(dict.fromkeys(e for group in combo for e in group))
                    if frozenset(cut) in seen:
                        continue  # overlapping groups give the same cut
                    tried += 1
                    if tried > _CUT_SEARCH_BUDGET:
                        return None
                    seen.add(frozenset(cut))
                    g = graph.copy()
                    for u, v in cut:
                        g[u, v] = g[v, u] = 0
                    # Cuts create no path, so only pairs violated in graph matter.
                    if not any(reaches(g, a, d) for a, d in pairs) and all(
                        any(reaches(g, a, d) for a, d in alts) for alts in needed
                    ):
                        return cut
            return None

        groups = [_cuttable_copies(u, v, graph) for u, v in edges]
        singles = [[e] for e in edges]
        found = smallest(groups)
        if found is None and groups != singles:
            found = smallest(singles)
        return found

    removed_any = False

    for anc_name, desc_name in knowledge._forbidden_ancestors:
        if anc_name not in var_names or desc_name not in var_names:
            continue
        d_idx = var_names.index(desc_name)
        if d_idx >= n:
            continue

        for lag in range(num_lags + 1):
            a_idx = var_names.index(anc_name) + lag * n_per_lag
            if a_idx >= n:
                continue
            reason = f"direct, forbidden_ancestor {anc_name}→{desc_name}"
            if _cut(lambda: _remove_edge_with_lags(a_idx, d_idx), reason):
                removed_any = True
                continue
            # A copy is needed by a required ancestor: cut the others one by one.
            for nx, ny in _cuttable_copies(a_idx, d_idx):
                if _cut(lambda: _remove_one(nx, ny), reason):
                    removed_any = True

    if removed_any:
        cg = meek(
            cg,
            background_knowledge=background_knowledge,
            num_lags=num_lags,
            forbidden_ancestor_pairs=forb_pairs if forb_pairs else None,
        )

    # Greedy cuts that respect required edges and ancestors can leave a
    # violation another cut set avoids; keep the state to search from.
    _print_cut_log()
    cut_log.clear()
    cg_p1 = (
        copy_graph(cg)
        if (knowledge._required_ancestors or background_knowledge is not None)
        and _violated(cg.G.graph)
        else None
    )

    # Pass 2: check for surviving genuine multi-hop paths; remove last-hop Y→D
    removed_any_p2 = False
    blocked = []  # (a_idx, d_idx) with a last hop that could not be cut
    for anc_name, desc_name in knowledge._forbidden_ancestors:
        if anc_name not in var_names or desc_name not in var_names:
            continue
        d_idx = var_names.index(desc_name)
        if d_idx >= n:
            continue

        for lag in range(num_lags + 1):
            a_idx = var_names.index(anc_name) + lag * n_per_lag
            if a_idx >= n:
                continue
            if not reaches(cg.G.graph, a_idx, d_idx):
                continue  # pass 1 already broke this path

            for y_idx in range(n):
                if y_idx == d_idx:
                    continue
                if not cg.is_fully_directed(y_idx, d_idx):
                    continue
                if y_idx == a_idx or reaches(cg.G.graph, a_idx, y_idx):
                    if _required(y_idx, d_idx) or not _cut(
                        lambda: _remove_one(y_idx, d_idx),
                        f"last-hop, forbidden_ancestor {anc_name}→{desc_name}",
                    ):
                        blocked.append((a_idx, d_idx))
                        continue
                    removed_any_p2 = True

    # A last hop that is required, or needed by a satisfied required ancestor,
    # stays: cut each remaining path at its last edge that can go (with its
    # lag copies, as in pass 1), a shortest path at a time.
    for a_idx, d_idx in blocked:
        while True:
            path = _directed_path(cg.G.graph, a_idx, d_idx)
            if path is None:
                break
            hops = [(u, v) for u, v in zip(path, path[1:]) if not _required(u, v)]
            reason = (
                f"blocked last hop, forbidden_ancestor "
                f"{_var_label(a_idx)}→{_var_label(d_idx)}"
            )
            for u, v in reversed(hops):
                # With its lag copies if possible, else the edge alone.
                if _cut(lambda: _remove_edge_with_lags(u, v), reason) or (
                    num_lags > 0 and _cut(lambda: _remove_one(u, v), reason)
                ):
                    removed_any_p2 = True
                    break
            else:
                break  # no admissible cut: reported as a violation below

    if removed_any_p2:
        cg = meek(
            cg,
            background_knowledge=background_knowledge,
            num_lags=num_lags,
            forbidden_ancestor_pairs=forb_pairs if forb_pairs else None,
        )

    if cg_p1 is not None and _violated(cg.G.graph):
        cut_set = _search_cut_set(cg_p1.G.graph)
        if cut_set is not None:
            cg_greedy, cg = cg, cg_p1
            # Keep what either graph satisfies (Meek after the greedy cuts can
            # satisfy more than the snapshot).
            needed = _satisfied_required_ancestors() | _satisfied_required_ancestors(
                cg_greedy.G.graph
            )
            for u, v in cut_set:
                _remove_one(u, v)
            cg = meek(
                cg,
                background_knowledge=background_knowledge,
                num_lags=num_lags,
                forbidden_ancestor_pairs=forb_pairs if forb_pairs else None,
            )
            if _violated(cg.G.graph) or not needed <= _satisfied_required_ancestors():
                cg = cg_greedy
            else:
                cut_log = [
                    (u, v, "cut-set search, forbidden_ancestor") for u, v in cut_set
                ]

    _print_cut_log()

    # Post-hoc violation check against the final graph: a later constraint,
    # a cut or Meek can undo a required ancestor that held when it was handled.
    satisfied = _satisfied_required_ancestors()
    violations["required"] = list(
        dict.fromkeys(
            (a, d)
            for a, d in knowledge._required_ancestors
            if a in var_names and d in var_names and (a, d) not in satisfied
        )
    )
    for a_idx, d_idx in forb_pairs:
        if a_idx >= n or d_idx >= n:
            continue
        if reaches(cg.G.graph, a_idx, d_idx):
            violations["forbidden"].append((_var_label(a_idx), _var_label(d_idx)))
            if verbose:
                print(
                    f"[CausalKnowledge] VIOLATION forbidden_ancestor "
                    f"{_var_label(a_idx)} → {_var_label(d_idx)}: "
                    "path still exists after last-edge removal"
                )

    return cg, violations
