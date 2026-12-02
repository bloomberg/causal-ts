# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Post-hoc audit of a discovered graph against a :class:`CausalKnowledge`.

:func:`check_knowledge` (also :meth:`CausalResult.check_knowledge`) reads a
finished result's edge marks and reports, for each constraint, whether the
graph satisfies it, violates it, leaves it unresolved, or cannot evaluate it.
It never enforces anything, so it works for every algorithm and every
constraint kind.

How a mark at ``marks[cause, effect, lag]`` counts for ``cause -> effect``
(:func:`edge_status`):

- ``"-->"``: the edge is present.
- ``""``, or an arrowhead at the cause (``"<--"``, ``"<->"``, ``"<-o"``,
  ``"<-x"``, ``"<?-"``): absent. A lag-0 cell left empty is read from its
  mirror ``marks[effect, cause, 0]``.
- anything else (``"o-o"``, ``"x-x"``, ``"o->"``, ``"x->"``, ``"-?>"``):
  possibly present. The graph neither has nor rules out ``cause -> effect``.

The reading is the same at every lag. At a lag ``>= 1`` it differs from
:func:`~causalts.tigramite_discovery.tigramite_graph_to_binary` on purpose:
that lossy converter renders a lagged ``"<--"`` / ``"<-o"`` (an arrowhead
pointing back in time, which tigramite does not emit) and a lagged
``"o-o"`` / ``"x-x"`` as the forward edge, while the audit reads the first
two as absent and the last two as unresolved.

**Search domain.** An empty cell is "searched and absent" only if the
algorithm could have put an edge there. ``result.searched_mask`` (a boolean
array like ``cg_tig``) records that per cell: Cedar narrows it by
``target_var``, ``include_lag0`` and C-node rows (lag 0 only), tigramite by
``tau_min`` and the user's own ``link_assumptions``. Without it, every cell
of the mark window counts as searched only on a result class that sets
``searches_full_window`` (CDNOTS); otherwise an empty cell is not searched.
An empty cell outside the domain, or a lag beyond the window, is "not
searched". Names in ``result.internal_var_names`` (Cedar's generated C
nodes) are outside the knowledge, as in the run: it is compiled over the
other names, and naming one raises. A present or unoriented mark is read wherever it is (a forced
edge still counts), except on an untestable cell (below). Constraints are expanded over the whole window,
as written, so ``lags=None`` keeps its lag 0 even where lag 0 was not
searched.

Outcomes:

- ``satisfied`` / ``violated``: the graph decides the constraint on searched
  cells.
- ``unresolved``: it turns on a possibly present link, or partly on cells
  that were not searched. An ``o-o`` on a forbidden edge is unresolved, not
  violated: the engine found the adjacency but no direction.
- ``not_evaluated``: none of the constraint's cells was searched.

**Untestable cells.** ``result.untestable_mask`` marks cells whose deciding
CI query could not run (too few complete rows, a numerical failure). Such a
cell is ``unresolved`` ("untestable") whatever its mark, never satisfied or
violated: an empty cell there is not evidence of absence, and an edge there
stands only because the test abstained (CDNOTS and Cedar's MCI stage keep
the adjacency when a query abstains; Cedar's Cond1 / Cond2 skip the
candidate, so the cell is left empty). So a forbidden edge kept on an untestable cell is
unresolved: gate on :attr:`KnowledgeCheck.ok`, not ``no_violations``, to
catch it.

Ancestor constraints read the summary graph, where an unsearched empty cell
could hide an edge. On a run that did not search lag 0 (``tau_min >= 1``,
Cedar without ``include_lag0``) or searched one target only, every pair has
such a cell, so only a definite path decides there (``require_ancestor``
satisfied, ``forbid_ancestor`` violated); otherwise they stay unresolved.
A model assumption such as "no contemporaneous effects" is not treated as a
search of lag 0.

A ``require_edge(..., quantifier="any")`` range is also a restriction: the
algorithms forbid the pair at every lag outside the range, so an edge there
violates it. On a PCMCI result (``method == "pcmci"``), which does not orient
lag-0 links, lag 0 neither satisfies nor bounds such a range, as PCMCI's own
knowledge translation reads it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

_PRESENT, _POSSIBLE, _ABSENT = "present", "possible", "absent"
_UNSEEN = "unseen"  # empty and outside the search domain (or the window)
_UNTESTED = "untestable"  # searched, but the CI query could not be run
_SAT, _VIOL, _UNRES, _NOTEVAL = "satisfied", "violated", "unresolved", "not_evaluated"
_OUTCOMES = (_VIOL, _UNRES, _NOTEVAL, _SAT)


@dataclass(frozen=True)
class ConstraintCheck:
    """One constraint's outcome.

    Attributes
    ----------
    constraint : str
        The call as written (:meth:`ConstraintSource.label`), e.g.
        ``"forbid_edge('X0', 'X1', lags=[2])"``.
    lags : tuple of int
        The lags behind the outcome: where a forbidden edge is present, a
        required edge is missing, a link is unresolved, or the constraint
        was not searched. Empty for ancestor constraints and for a forbid
        satisfied everywhere.
    detail : str
        A short reason; "searched and absent" and "not searched" tell a
        decided absence from a cell the algorithm never considered.
    """

    constraint: str
    lags: tuple = ()
    detail: str = ""

    def __str__(self):
        out = self.constraint
        if self.lags:
            out += f" at lags {list(self.lags)}"
        return f"{out}: {self.detail}" if self.detail else out


@dataclass
class KnowledgeCheck:
    """Result of :meth:`~causalts.result.CausalResult.check_knowledge`.

    ``satisfied``, ``violated``, ``unresolved`` and ``not_evaluated`` are
    lists of :class:`ConstraintCheck`. :attr:`ok` means every constraint was
    verified (all satisfied); :attr:`no_violations` only that none is
    violated.
    """

    satisfied: list = field(default_factory=list)
    violated: list = field(default_factory=list)
    unresolved: list = field(default_factory=list)
    not_evaluated: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """True when every constraint is satisfied: nothing is violated,
        unresolved or not evaluated."""
        return not (self.violated or self.unresolved or self.not_evaluated)

    @property
    def no_violations(self) -> bool:
        """True when no constraint is violated (some may be unverified)."""
        return not self.violated

    def summary(self) -> str:
        """One line per constraint, grouped by outcome."""
        lines = [repr(self)]
        for name in _OUTCOMES:
            for entry in getattr(self, name):
                lines.append(f"  {name}: {entry}")
        return "\n".join(lines)

    def __repr__(self):
        return (
            f"KnowledgeCheck(ok={self.ok}, satisfied={len(self.satisfied)}, "
            f"violated={len(self.violated)}, unresolved={len(self.unresolved)}, "
            f"not_evaluated={len(self.not_evaluated)})"
        )


def edge_status(mark) -> str:
    """How one tigramite mark holds ``cause -> effect``.

    ``mark`` is the cell ``marks[cause, effect, lag]``. Returns
    ``"present"`` for ``"-->"``, ``"absent"`` for an empty mark or one with an
    arrowhead at the cause, and ``"possible"`` otherwise. See the module
    docstring for the full table.
    """
    m = str(mark).strip()
    if not m or m.startswith("<"):
        return _ABSENT
    return _PRESENT if m == "-->" else _POSSIBLE


def _mirror(mark: str) -> str:
    """The same lag-0 link read from its other end (``"o->"`` -> ``"<-o"``)."""
    swap = {"<": ">", ">": "<"}
    return "".join(swap.get(ch, ch) for ch in reversed(mark))


def _status(marks, c, e, lag, s=None) -> str:
    """How ``marks`` holds ``c(t-lag) -> e(t)``: present, possible or absent.

    ``s`` is the lag's slot on the marks' third axis (default ``lag``); slot 0
    is always lag 0.
    """
    if c == e and lag == 0:
        return _ABSENT
    m = str(marks[c, e, lag if s is None else s]).strip()
    if not m and lag == 0:
        m = _mirror(str(marks[e, c, 0]).strip())
    return edge_status(m)


def _reaches(adj, a, b) -> bool:
    """Directed path ``a -> ... -> b`` in a boolean summary adjacency."""
    seen, stack = {a}, [a]
    while stack:
        u = stack.pop()
        for v in np.flatnonzero(adj[u]):
            v = int(v)
            if v == b:
                return True
            if v not in seen:
                seen.add(v)
                stack.append(v)
    return False


def _join(*parts):
    return "; ".join(p for p in parts if p)


def _domain(knowledge, window, legacy_window):
    """The lags to compile over: the result's window plus every finite lag a
    call names, so a call outside the window is still validated (names,
    contradictions) and its cells exist to be reported as not searched.
    ``add_*_edge`` lags on a gapped CDNOTS window are window slots and add
    nothing. Lag 1 is added to a lag-0-only window so ``lags=None`` with
    ``quantifier="all"`` (every lag >= 1) compiles; it is the one lag outside
    the window that ``lags=None`` calls reach (``default_lags``)."""
    extra = set()
    for src in knowledge._sources():
        if src.lags is None:
            continue
        if legacy_window is not None and src.method.startswith("add_"):
            continue
        extra |= {abs(int(lg)) for lg in src.lags}
    if not any(lg > 0 for lg in window):
        extra.add(1)
    return sorted(set(window) | extra)


def _named(source):
    """Every variable a source names. Its cause and effect are labels, taken
    whole (a tuple-valued column label is one name); only a shorthand's
    variables in ``raw`` are unpacked (``tiers``: the tiers' variables). The
    ``add_*_edge`` ``raw`` holds lags, not names."""
    out = [v for v in (source.cause, source.effect) if v is not None]
    if source.method == "tiers":
        out += [v for tier in source.raw for v in tier]
    elif source.method in ("exogenous", "sink"):
        out += list(source.raw)
    return out


def check_knowledge(result, knowledge) -> KnowledgeCheck:
    """Audit ``result``'s graph against ``knowledge``; see the module docstring.

    Parameters
    ----------
    result : CausalResult
        Any discovery result. Its :meth:`to_marks` is read, so unoriented and
        conflicting links count as unresolved rather than as edges. A
        ``lag_list`` attribute (CDNOTS) maps mark slots to real lags, and a
        ``searched_mask`` attribute gives the per-cell search domain.
        Names in ``internal_var_names`` (Cedar's generated C nodes) are left
        out of the knowledge's namespace, as the run left them out: no
        constraint expands onto them. Their edges still form paths for
        ancestor constraints.
    knowledge : CausalKnowledge
        The constraints to check. Every kind is checked, whether or not the
        algorithm that produced ``result`` supports it. The whole object is
        compiled fresh, once, with
        :meth:`~causalts.cdnots.ancestral.CausalKnowledge.compile`, as the
        algorithms compile it, against the result's observed names and its
        reconstructed search window, and each call is reported under its own
        label (:meth:`~causalts.cdnots.ancestral.ConstraintSource.label`).
        ``result.knowledge_plan`` is not read: it stays the exact record of
        what the run received.

    Returns
    -------
    KnowledgeCheck

    Raises
    ------
    ValueError
        If a constraint names a variable not in the result's names or one
        of its ``internal_var_names``, the names are not unique, or the knowledge is malformed the way the
        algorithms reject it (a required edge backwards in time or at a
        lag-0 self-loop, a lag both required and forbidden, two
        ``quantifier="any"`` ranges for one pair, a required lag-0 cycle).
        A ``quantifier="any"`` range naming lag 0 also raises on a result
        whose lag 0 cannot satisfy it (PCMCI, a run with ``tau_min >= 1``,
        Cedar without ``include_lag0``), as those algorithms reject it. On a
        CDNOTS result with a ``lag_list``, an ``add_required_edge`` whose
        window slot (``cause_lag - effect_lag``) lies beyond the window raises,
        as CDNOTS does: the slot has no real lag to report as not searched
        (elsewhere a lag beyond the window is ``not_evaluated``). Also
        if ``result.lag_list`` or ``result.searched_mask`` does not match
        the marks, or ``result.lag_list`` repeats a lag or holds one < 1.
    """
    from .cdnots.ancestral import CausalKnowledge, strict_lag_window

    if not isinstance(knowledge, CausalKnowledge):
        raise TypeError(
            f"knowledge must be a CausalKnowledge, got {type(knowledge).__name__}"
        )
    names = list(result.var_names)
    dupes = sorted({repr(v) for v in names if names.count(v) > 1})
    if dupes:
        raise ValueError(
            f"result.var_names has duplicate name(s) {', '.join(dupes)}; "
            "constraints are matched to variables by name"
        )
    # Generated nodes (Cedar's C_lin, ...) are not in the run's knowledge
    # namespace: compile over the observed names, as the run did.
    hidden = tuple(getattr(result, "internal_var_names", None) or ())
    internal = [v for v in names if v in hidden]
    named = sorted(
        {repr(v) for src in knowledge._sources() for v in _named(src) if v in internal}
    )
    if named:
        raise ValueError(
            f"knowledge names internal variable(s) [{', '.join(named)}] that the "
            "algorithm generated (result.internal_var_names); constraints apply "
            "to the observed variables only, as in the run"
        )
    observed = [v for v in names if v not in internal]
    pos = [names.index(v) for v in observed]  # plan index -> result index
    d = len(names)
    marks = np.asarray(result.to_marks()).astype(str)[:d, :d]
    # The third axis holds window slots: lags 0..L, or [0] + lag_list for a
    # CDNOTS run with a gapped lag_list. Constraints are in real lags.
    lag_list = getattr(result, "lag_list", None)
    window = (
        # a repeated or zero label would alias two slots
        [0] + strict_lag_window(lag_list, "result.lag_list")
        if lag_list is not None
        else list(range(marks.shape[2]))
    )
    if len(window) != marks.shape[2]:
        raise ValueError(
            f"result.lag_list gives {len(window)} lag slots but the marks have "
            f"{marks.shape[2]}"
        )
    slot = {lag: s for s, lag in enumerate(window)}
    mask = getattr(result, "searched_mask", None)
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)[:d, :d]
        if mask.shape != marks.shape:
            raise ValueError(
                f"result.searched_mask has shape {mask.shape} on the variables, "
                f"the marks {marks.shape}"
            )
    # PCMCI does not orient lag-0 links, and a run that searched no lag-0 link
    # between variables (Cedar without include_lag0, tau_min >= 1) does not
    # search them: lag 0 then neither satisfies nor bounds a quantifier="any"
    # range, as those algorithms compile it. A pair searched at lag 0 only
    # (Cedar's C rows) does not count.
    recorded = getattr(result, "searches_lag0", None)
    if recorded is not None:
        lag0_searched = bool(recorded)
    elif mask is None:
        lag0_searched = True
    else:
        lag0 = mask[:, :, 0] & ~np.eye(d, dtype=bool)
        if mask.shape[2] > 1:  # a lag-0-only window has no C-row ambiguity
            lag0 &= mask[:, :, 1:].any(axis=2)
        lag0_searched = bool(lag0.any())
    any_lag0 = getattr(result, "method", None) != "pcmci" and lag0_searched
    # CDNOTS reads add_*_edge lags as window slots, as it compiles them.
    legacy_window = window if lag_list is not None else None
    # The whole object is compiled once, before anything is projected onto the
    # result's window, so unknown names and contradictions raise wherever they
    # sit. lags=None calls still mean every lag of the result's own window
    # (default_lags), as the algorithm compiled them.
    plan = knowledge.compile(
        observed,
        _domain(knowledge, window, legacy_window),
        legacy_edges=True,
        any_lag0=any_lag0,
        legacy_window=legacy_window,
        default_lags=window if any(lg > 0 for lg in window) else [*window, 1],
    )
    # Cells whose CI query could not be run (too few complete rows, a
    # numerical failure): neither decided absent nor decided present.
    untest = getattr(result, "untestable_mask", None)
    if untest is not None:
        untest = np.asarray(untest, dtype=bool)[:d, :d]
        if untest.shape != marks.shape:
            raise ValueError(
                f"result.untestable_mask has shape {untest.shape} on the "
                f"variables, the marks {marks.shape}"
            )
    # Without a searched_mask an empty cell is "searched and absent" only for
    # a result class that declares it searched its whole window.
    full_window = bool(getattr(result, "searches_full_window", False))

    bad = sorted(
        {
            repr(v)
            for pair in plan.required_ancestors + plan.forbidden_ancestors
            for v in pair
            if v not in names
        }
    )
    if bad:
        raise ValueError(
            f"ancestor constraints name unknown variable(s) [{', '.join(bad)}]; "
            f"the result has {names}"
        )

    def at(c, e, *rest):  # a plan cell or pair, in result indices
        return (pos[c], pos[e], *rest)

    # Which cells each call produced (provenance inverted).
    forb_of, req_of, any_of = {}, {}, {}
    for (kind, key), idxs in plan.provenance:
        for i in idxs:
            if kind == "forbidden":
                forb_of.setdefault(i, set()).add(at(*key))
            elif kind == "required":
                req_of.setdefault(i, set()).add(at(*key))
            elif kind == "any":
                any_of.setdefault(i, set()).update(
                    at(*key, lag) for lag in plan.any_lags[key]
                )
    idx = names.index
    out = KnowledgeCheck()

    def record(label, outcome):
        status, lags, detail = outcome
        getattr(out, status).append(ConstraintCheck(label, tuple(lags), detail))

    def cell(c, e, lag):
        """present / possible / absent (searched) / unseen (not searched) /
        untestable (searched, but its CI query could not be run)."""
        if lag not in slot:
            return _UNSEEN
        s = slot[lag]
        if untest is not None and untest[c, e, s]:
            return _UNTESTED
        st = _status(marks, c, e, lag, s)
        if st != _ABSENT:
            return st
        searched = full_window if mask is None else mask[c, e, s]
        return _ABSENT if searched else _UNSEEN

    def by_status(cells):
        groups = {k: [] for k in (_PRESENT, _POSSIBLE, _UNTESTED, _ABSENT, _UNSEEN)}
        for c, e, lag in sorted(cells, key=lambda x: (x[2], x[0], x[1])):
            groups[cell(c, e, lag)].append((c, e, lag))
        return groups

    def lags_of(cells):
        return tuple(sorted({lag for _, _, lag in cells}))

    def pairs_of(cells):
        return ", ".join(f"{names[c]}->{names[e]} at lag {lag}" for c, e, lag in cells)

    def unseen_note(lags):
        return f"not searched at lags {list(lags)}" if lags else ""

    def untested_note(cells):
        return f"untestable at lags {list(lags_of(cells))}"

    def eval_forbid(cells, name_pairs=False):
        """Outcome of forbidding every cell in ``cells``."""
        g = by_status(cells)
        if g[_PRESENT]:
            why = f"edge present ({pairs_of(g[_PRESENT])})" if name_pairs else ""
            return _VIOL, lags_of(g[_PRESENT]), why or "edge present"
        if g[_POSSIBLE]:
            why = "link present but not oriented"
            if name_pairs:
                why += f" ({pairs_of(g[_POSSIBLE])})"
            return _UNRES, lags_of(g[_POSSIBLE]), why
        if g[_UNTESTED]:
            return _UNRES, lags_of(g[_UNTESTED]), untested_note(g[_UNTESTED])
        unseen = lags_of(g[_UNSEEN])
        if unseen:
            if g[_ABSENT]:
                why = _join(unseen_note(unseen), "searched and absent elsewhere")
                return _UNRES, unseen, why
            return _NOTEVAL, unseen, unseen_note(unseen)
        return _SAT, (), "searched and absent"

    def eval_require(cells, quantifier):
        g = by_status(cells)
        present, possible = lags_of(g[_PRESENT]), lags_of(g[_POSSIBLE])
        absent, unseen = lags_of(g[_ABSENT]), lags_of(g[_UNSEEN])
        untested = lags_of(g[_UNTESTED])
        if quantifier == "any":
            if present:
                return _SAT, present, "edge present"
            if possible:
                why = _join("link present but not oriented", unseen_note(unseen))
                return _UNRES, possible, why
            if untested:
                return _UNRES, untested, untested_note(g[_UNTESTED])
            if unseen:
                return (_UNRES if absent else _NOTEVAL), unseen, unseen_note(unseen)
            return _VIOL, absent, "searched and absent"
        if absent:
            return _VIOL, absent, "searched and absent"
        if possible:
            why = _join("link present but not oriented", unseen_note(unseen))
            return _UNRES, tuple(sorted(set(possible) | set(unseen))), why
        if untested:
            return _UNRES, untested, untested_note(g[_UNTESTED])
        if unseen:
            return (_UNRES if present else _NOTEVAL), unseen, unseen_note(unseen)
        return _SAT, present, "edge present"

    # Ancestors: directed paths in the summary graph (any lags, self-loops
    # ignored), read from every mark slot: an edge at an unsearched lag is still
    # a path. Unsearched empty cells could hide a path.
    if plan.required_ancestors or plan.forbidden_ancestors:
        status = np.array(
            [[[cell(c, e, lag) for lag in window] for e in range(d)] for c in range(d)]
        )
        definite = (status == _PRESENT).any(axis=2)
        possible = definite | np.isin(status, (_POSSIBLE, _UNTESTED)).any(axis=2)
        open_ = possible | (status == _UNSEEN).any(axis=2)
        # Generated nodes (Cedar's C) are time indices: nothing causes them and
        # their lag-0 row stands for every lag, so their other unsearched cells
        # hide no path. Edges through them still count.
        row_lags = [s for s, lag in enumerate(window) if lag == 0] or list(
            range(len(window))
        )
        for v in internal:
            k = names.index(v)
            open_[:, k] = possible[:, k]
            open_[k, :] = possible[k, :] | (status[k][:, row_lags] == _UNSEEN).any(
                axis=1
            )
        # Self-lags (lag >= 1) for cycles through one variable; lag 0 has none.
        lagged = status[:, :, [s for s, lag in enumerate(window) if lag > 0]]
        diag = np.arange(d)
        self_def = (lagged[diag, diag] == _PRESENT).any(axis=1)
        self_pos = self_def | np.isin(lagged[diag, diag], (_POSSIBLE, _UNTESTED)).any(
            axis=1
        )
        self_open = self_pos | (lagged[diag, diag] == _UNSEEN).any(axis=1)
        for adj in (definite, possible, open_):
            np.fill_diagonal(adj, False)

    def cycle_through(a, adj, self_loop):
        return bool(self_loop[a]) or any(
            _reaches(adj, int(v), a) for v in np.flatnonzero(adj[a])
        )

    def path_outcome(a, b, forbid):
        a, b = idx(a), idx(b)
        if a == b:
            if not forbid:  # every variable is its own ancestor (as in CDNOTS)
                return _SAT, (), "a variable is its own ancestor"
            if cycle_through(a, definite, self_def):
                return _VIOL, (), "directed cycle through the variable"
            if cycle_through(a, possible, self_pos):
                return _UNRES, (), "cycle only through unoriented links"
            if cycle_through(a, open_, self_open):
                return _UNRES, (), "a cycle through unsearched cells is possible"
            return _SAT, (), "no directed cycle through the variable"
        if _reaches(definite, a, b):
            return (_VIOL if forbid else _SAT), (), "directed path"
        if _reaches(possible, a, b):
            return _UNRES, (), "path only through unoriented links"
        if _reaches(open_, a, b):
            return _UNRES, (), "a path through unsearched cells is possible"
        return (_SAT if forbid else _VIOL), (), "no directed path"

    outcomes = {}
    for i, src in enumerate(plan.sources):
        method = src.method
        if method in ("require_ancestor", "forbid_ancestor"):
            forbid = method == "forbid_ancestor"
            outcomes[src] = path_outcome(src.cause, src.effect, forbid)
            continue
        forb = forb_of.get(i, set())
        req = req_of.get(i, set()) | any_of.get(i, set())
        if src.lags is None:
            # every lag means every lag of the result's window here (the plan
            # was compiled over a wider domain)
            forb = {c for c in forb if c[2] in slot}
            req = {c for c in req if c[2] in slot}
        if method in ("require_edge", "add_required_edge"):
            quant = src.quantifier or "all"
            ranged = quant == "any" and (src.lags is None or len(src.lags) > 1)
            if ranged:
                # compile folds a range into another call's required lag (or
                # drops lag 0 for a required reverse lag-0 edge): judge the
                # range itself, as written, minus cells other calls forbid
                ci, ei = idx(src.cause), idx(src.effect)
                rng = window if src.lags is None else src.lags
                others = {at(*c) for c in plan.forbidden} - forb
                req = {
                    (ci, ei, lag)
                    for lag in rng
                    if not (lag == 0 and (ci == ei or not any_lag0))
                    and (ci, ei, lag) not in others
                }
            if not req:
                outcomes[src] = (_NOTEVAL, (), "no lag >= 1 in the window")
                continue
            outcome = eval_require(req, quant)
            if ranged:
                # The range is also a restriction: the plan forbids the pair
                # at every lag outside it; read it on the window.
                inside = set(window) if src.lags is None else set(src.lags)
                restrict = {c for c in forb if c[2] not in inside and c[2] in slot}
                f_status, f_lags, f_why = eval_forbid(restrict)
                if f_status == _VIOL:
                    outcome = (_VIOL, f_lags, "edge present outside the range")
                elif f_status != _SAT and outcome[0] in (_SAT, _NOTEVAL):
                    if f_status == _UNRES or outcome[0] == _SAT:
                        outcome = (_UNRES, f_lags, f"{f_why} outside the range")
            outcomes[src] = outcome
            continue
        # forbid_edge, add_forbidden_edge and shorthands (exogenous, sink, tiers)
        if not forb:
            if method not in ("forbid_edge", "add_forbidden_edge"):
                why = "nothing to forbid (the call expands to no cell)"
                outcomes[src] = (_SAT, (), why)
            elif src.cause == src.effect:
                outcomes[src] = (_SAT, (), "nothing to forbid (a lag-0 self-loop)")
            else:
                # an add_forbidden_edge slot beyond a CDNOTS lag_list window
                lags = tuple(abs(int(lg)) for lg in src.lags or ())
                why = f"not searched at slot {list(lags)} (beyond the window)"
                outcomes[src] = (_NOTEVAL, lags, why)
            continue
        shorthand = method not in ("forbid_edge", "add_forbidden_edge")
        outcomes[src] = eval_forbid(forb, name_pairs=shorthand)
    order = list(knowledge._sources())
    order += [s for s in outcomes if s not in set(order)]
    for src in order:
        if src in outcomes:
            record(src.label(), outcomes[src])
    return out
