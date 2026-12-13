# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Abstention on untestable CI queries for PC-style discovery engines.

A CI test in strict mode raises :class:`~causalts.ci_tests.cit_test.CIUntestableError`
for a query it cannot test (too few complete rows, a numerical failure). The
query has no p-value, so a PC-style search must not remove the adjacency on it.
:class:`AbstainingCIT` is the one place where CDNOTS turns that status into an
action: it answers an untestable query with ``p = 0`` -- "no evidence of
independence", so the skeleton keeps the adjacency and no separating set is
recorded -- and logs the query in :attr:`AbstainingCIT.untested`.

The public answer stays ``(p, stat)``. An engine that needs to know *what* was
answered reads :attr:`AbstainingCIT.last_outcome` right after the call: a
:class:`CIOutcome` saying whether the requested query was answered in full,
answered on a smaller conditioning set (:class:`ReducingCIT`), or not at all.
"""

from collections import namedtuple
from itertools import combinations

import numpy as np

from .cit_test import CIUntestableError, fresh_untestable

__all__ = [
    "AbstainingCIT",
    "ReducingCIT",
    "CIOutcome",
    "CIQueryRecord",
    "enable_strict",
    "last_outcome",
    "outcome_kind",
    "sequential_drops",
    "UNTESTED_P",
]

#: The p-value an abstaining engine reads for an untestable query: never
#: above alpha, so the adjacency is kept and the query never yields a
#: separating set.
UNTESTED_P = 0.0

#: The answer to one CI call. ``status`` is ``"full"`` (the requested query),
#: ``"reduced"`` (answered on ``tested``, a strict subset of ``requested``) or
#: ``"untestable"`` (no answer; ``reason`` is the
#: :class:`~causalts.ci_tests.cit_test.CIUntestableError` reason). ``p`` and
#: ``stat`` are None when untestable. This status is three-way; a search
#: reads it, with its level, as one of five kinds (:func:`outcome_kind`).
CIOutcome = namedtuple("CIOutcome", "status p stat requested tested reason")

#: One audit record of a CI call that was not answered in full: the engine
#: ``phase`` and data ``embedding`` (generation counter of ``.data``), the
#: endpoints, the requested and tested sets, the dropped nodes, the answer,
#: its ``kind`` (see :func:`outcome_kind`), the untestable ``reason``, the
#: rows the failing full set had (``n_rows``, when the test reported it) and
#: ``sides`` (dropped nodes by side, from the reduction plan, or None).
CIQueryRecord = namedtuple(
    "CIQueryRecord",
    "phase embedding x y requested tested dropped p stat kind reason n_rows sides",
)


def enable_strict(test, strict=True):
    """Put ``test`` (and any wrapped inner test) in strict mode, if it has one."""
    setter = getattr(test, "set_strict_untestable", None)
    if setter is not None:
        setter(strict)
    elif hasattr(test, "strict_untestable"):
        test.strict_untestable = bool(strict)


def last_outcome(test):
    """The :class:`CIOutcome` of ``test``'s latest call, or None.

    None means the test is not an :class:`AbstainingCIT` (or a proxy of one):
    every answer is a full one.
    """
    try:
        oc = getattr(test, "last_outcome", None)
    except Exception:  # a proxy whose base raises something else
        return None
    return oc if isinstance(oc, CIOutcome) else None


def outcome_kind(outcome, p=None, alpha=None):
    """Classify an answer for a search at level ``alpha``.

    ``"full"``, ``"reduced_indep"`` (p > alpha on a reduced set),
    ``"reduced_dep"``, ``"untestable"`` (too few rows even on the smallest
    set) or ``"numerical_failure"``. ``outcome`` None is a full answer. A
    reduced answer with ``alpha`` None is ``"reduced"``.
    """
    if outcome is None or outcome.status == "full":
        return "full"
    if outcome.status == "untestable":
        if outcome.reason == "numerical_failure":
            return "numerical_failure"
        return "untestable"
    if alpha is None:
        return "reduced"
    p = outcome.p if p is None else p
    return "reduced_indep" if p > alpha else "reduced_dep"


def _norm(v):
    if v is None:
        return ()
    if isinstance(v, (int, np.integer)):
        return int(v)
    return tuple(sorted(int(i) for i in v))


def _pair(x, y):
    """``(X, Y)`` as an unordered key (a query and its reverse are one)."""
    return (x, y) if repr(x) <= repr(y) else (y, x)


class AbstainingCIT:
    """Wrap a CI test so an untestable query keeps its adjacency.

    Parameters
    ----------
    test : CI test
        Put in strict mode (:func:`enable_strict`). Attribute access, and
        assignment of ``data``, go through to it. A :class:`ReducingCIT` (or
        any test with ``call_tested``) reports the set behind each answer.

    Notes
    -----
    An untestable query is answered ``(UNTESTED_P, 0.0)``. Every call sets
    :attr:`last_outcome` (a :class:`CIOutcome`), including a full success, so
    an engine can act on what the latest call actually answered. The wrapper
    keeps

    - :attr:`events`: an append-only audit log (:class:`CIQueryRecord`) of
      the calls not answered in full;
    - the status of the latest call of each query, keyed by the engine phase
      (:meth:`set_context`), the ``.data`` generation (each assignment starts
      a new one) and the unordered pair with its conditioning set.
      :meth:`is_untested` reads it, so an earlier failure never shadows a
      later answer;
    - :attr:`untested` / :attr:`untested_counts`: distinct queries it
      abstained on, and :attr:`reduced`: distinct reduced answers;
    - :meth:`outcome_counts`: events and distinct queries per phase and kind.

    The wrapped test is left in strict mode; the engine restores its previous
    mode when the run ends.
    """

    _OWN = (
        "_inner",
        "_untested",
        "_reduced",
        "_latest",
        "_events",
        "_counts",
        "_phase",
        "_alpha",
        "_gen",
        "last_outcome",
        "last_outcomes",
    )

    def __init__(self, test):
        object.__setattr__(self, "_inner", test)
        object.__setattr__(self, "_untested", {})
        object.__setattr__(self, "_reduced", {})
        object.__setattr__(self, "_latest", {})
        object.__setattr__(self, "_events", [])
        object.__setattr__(self, "_counts", {})
        object.__setattr__(self, "_phase", None)
        object.__setattr__(self, "_alpha", None)
        object.__setattr__(self, "_gen", 0)
        object.__setattr__(self, "last_outcome", None)
        object.__setattr__(self, "last_outcomes", [])
        enable_strict(test)

    # ---- delegation -------------------------------------------------------
    def __getattr__(self, name):
        if name == "batch_test":
            # Offered only when the inner test has one, so an engine picks the
            # same (batched or sequential) path as without the wrapper.
            getattr(self._inner, "batch_test")
            return self._batch_test
        return getattr(self._inner, name)

    def __setattr__(self, name, value):
        if name in self._OWN:
            object.__setattr__(self, name, value)
            return
        if name == "data":
            # A new array: earlier statuses describe other rows / columns.
            object.__setattr__(self, "_gen", self._gen + 1)
        setattr(self._inner, name, value)

    @property
    def inner(self):
        """The wrapped test."""
        return self._inner

    @property
    def context_phase(self):
        """The engine phase set by :meth:`set_context` (None if never set)."""
        return self._phase

    def set_context(self, phase, alpha=None):
        """Tag later calls with the engine ``phase`` and its level ``alpha``.

        ``alpha`` only classifies reduced answers in the counts and the audit
        log (independent if ``p > alpha``); the engine applies its own rules.
        A :class:`ReducingCIT` inside forgets its memoised reductions.
        """
        object.__setattr__(self, "_phase", phase)
        object.__setattr__(self, "_alpha", alpha)
        reset = getattr(self._inner, "reset_memo", None)
        if reset is not None:
            reset()

    # ---- bookkeeping ------------------------------------------------------
    def _note(self, X, Y, Z, res, tested, info, err=None):
        """Record one call and set :attr:`last_outcome`."""
        x, y, z = _norm(X), _norm(Y), _norm(Z)
        # not ``Z or ()``: a NumPy array has no truth value, and [0] is not empty
        requested = () if Z is None else tuple(int(v) for v in np.atleast_1d(Z))
        if err is not None:
            oc = CIOutcome("untestable", None, None, requested, None, err.reason)
        elif tested is None or _norm(tested) == z:
            oc = CIOutcome("full", res[0], res[1], requested, requested, None)
        else:
            oc = CIOutcome("reduced", res[0], res[1], requested, tuple(tested), None)
        object.__setattr__(self, "last_outcome", oc)
        key = (self._phase, self._gen) + _pair(x, y) + (z,)
        kind = outcome_kind(oc, alpha=self._alpha)
        per = self._counts.setdefault(self._phase, {})
        ev, seen = per.setdefault(kind, [0, set()])
        per[kind][0] = ev + 1
        if kind != "full" or self._phase is not None:
            # distinct full queries only for engines that set a context
            # (CDNOTS+); plain CDNOTS would keep every key for nothing
            seen.add(key[2:])
        if oc.status == "full":
            self._latest.pop(key, None)
            return oc
        self._latest[key] = oc
        if oc.status == "untestable":
            self._untested.setdefault((x, y, z), err.reason)
        else:
            self._reduced.setdefault((x, y, z, _norm(tested)), info)
        dropped = (
            ()
            if oc.tested is None
            else tuple(v for v in requested if v not in set(oc.tested))
        )
        self._events.append(
            CIQueryRecord(
                self._phase,
                self._gen,
                x,
                y,
                requested,
                oc.tested,
                dropped,
                oc.p,
                oc.stat,
                kind,
                oc.reason,
                None if err is None else getattr(err, "n_rows", None),
                None if info is None else info.get("sides"),
            )
        )
        return oc

    def status(self, X, Y, Z=None):
        """:class:`CIOutcome` of the latest call of ``(X, Y, Z)`` (either
        orientation) in the current phase and ``.data`` generation, or None
        if that call was answered in full (or never made)."""
        key = (self._phase, self._gen) + _pair(_norm(X), _norm(Y)) + (_norm(Z),)
        return self._latest.get(key)

    def is_untested(self, X, Y, Z=None):
        """Whether the latest call of ``(X, Y, Z)`` (either orientation), in
        the current phase and ``.data`` generation, was untestable."""
        oc = self.status(X, Y, Z)
        return oc is not None and oc.status == "untestable"

    @property
    def untested(self):
        """Distinct queries abstained on, as ``(X, Y, Z, reason)``, in
        first-seen order (an audit list: a later answer does not remove one)."""
        return [(x, y, z, r) for (x, y, z), r in self._untested.items()]

    @property
    def untested_counts(self):
        """``{reason: number of distinct untestable queries}``."""
        out = {}
        for r in self._untested.values():
            out[r] = out.get(r, 0) + 1
        return out

    @property
    def reduced(self):
        """Distinct reduced answers as ``(X, Y, Z, Z_used)``, first-seen order."""
        return [(x, y, z, zu) for (x, y, z, zu) in self._reduced]

    @property
    def reduced_info(self):
        """``{(X, Y, Z, Z_used): plan info or None}`` (see :attr:`reduced`)."""
        return dict(self._reduced)

    @property
    def events(self):
        """Audit log: one :class:`CIQueryRecord` per call not answered in full."""
        return list(self._events)

    def outcome_counts(self):
        """``{phase: {kind: {"events": n, "queries": n}}}`` over every call.

        ``kind`` as :func:`outcome_kind` with the phase's ``alpha``; queries
        are distinct unordered ``(X, Y, Z)`` within the phase (for full
        answers only once :meth:`set_context` has been called).
        """
        return {
            ph: {k: {"events": v[0], "queries": len(v[1])} for k, v in d.items()}
            for ph, d in self._counts.items()
        }

    # ---- testing ----------------------------------------------------------
    def __call__(self, X, Y, condition_set=None):
        call = getattr(self._inner, "call_tested", None)
        try:
            if call is not None:
                res, tested, info = call(X, Y, condition_set)
            else:
                res, tested, info = self._inner(X, Y, condition_set), None, None
        except CIUntestableError as err:
            self._note(X, Y, condition_set, None, None, None, err)
            return UNTESTED_P, 0.0
        self._note(X, Y, condition_set, res, tested, info)
        return res

    def _batch_test(self, tests, *args, **kwargs):
        inner = self._inner
        tested_status = getattr(inner, "batch_status_tested", None)
        status = getattr(inner, "batch_test_status", None)
        out, outcomes = [], []
        if tested_status is not None:
            for (X, Y, Z), (r, tested, info) in zip(
                tests, tested_status(tests, *args, **kwargs)
            ):
                if isinstance(r, CIUntestableError):
                    outcomes.append(self._note(X, Y, Z, None, None, None, r))
                    out.append((UNTESTED_P, 0.0))
                else:
                    outcomes.append(self._note(X, Y, Z, r, tested, info))
                    out.append(r)
        elif status is not None:
            for (X, Y, Z), r in zip(tests, status(tests, *args, **kwargs)):
                if isinstance(r, CIUntestableError):
                    outcomes.append(self._note(X, Y, Z, None, None, None, r))
                    out.append((UNTESTED_P, 0.0))
                else:
                    outcomes.append(self._note(X, Y, Z, r, None, None))
                    out.append(r)
        else:
            try:
                res = inner.batch_test(tests, *args, **kwargs)
            except CIUntestableError:
                # One untestable query fails the whole batch: answer one by one.
                out = []
                for X, Y, Z in tests:
                    out.append(self(X, Y, Z))
                    outcomes.append(self.last_outcome)
            else:
                for (X, Y, Z), r in zip(tests, res):
                    outcomes.append(self._note(X, Y, Z, r, None, None))
                    out.append(r)
        object.__setattr__(self, "last_outcomes", outcomes)
        return out


def sequential_drops(drop_order):
    """A :class:`ReducingCIT` plan from a drop order: ``drop_order(X, Y, Z)``
    lists droppable nodes, first to drop first; the plan removes them one at
    a time (each prefix of the order is one candidate set)."""

    def plan(X, Y, Z, data=None, protect=frozenset()):
        cur = [int(z) for z in Z]
        for z in drop_order(X, Y, list(Z)):
            z = int(z)
            if z not in cur or z in protect:
                continue
            cur.remove(z)
            yield tuple(cur), None

    return plan


class ReducingCIT:
    """Retest a query with too few rows on a smaller conditioning set.

    Wraps a strict CI test (inside :class:`AbstainingCIT`). When the test
    raises :class:`~causalts.ci_tests.cit_test.CIUntestableError` with reason
    ``"insufficient_samples"``, the candidate sets of
    ``plan(X, Y, Z, data, protect=...)`` (an iterable of ``(subset of Z,
    info)``, best first; ``data`` is the wrapped test's current array and
    ``protect`` the nodes :meth:`set_protected` asks to keep) are tested in turn,
    at most ``max_tries`` of them (default: all), until the test answers. That answer is
    returned with the set it was computed on. If no candidate is testable, or
    a numerical failure occurs (on the full or a reduced set), that error is
    raised and the engine abstains.

    What a reduced answer means is for the engine to decide. Under the causal
    Markov and adjacency-faithfulness assumptions an independence on a subset
    still rules out a direct edge -- with test-wise deletion only for data
    missing completely at random; under MAR the deletion selects rows and can
    hide separating sets -- while a dependence on it answers a different
    query (a dropped node can leave a path open), so CDNOTS+ treats it as no
    answer.

    Attribute access, and assignment of ``data``, go through to the wrapped
    test. Reductions are memoised (result and set) until ``data`` changes or
    :meth:`reset_memo`.
    """

    def __init__(self, test, plan, max_tries=None):
        object.__setattr__(self, "_inner", test)
        object.__setattr__(self, "plan", plan)
        object.__setattr__(
            self, "max_tries", None if max_tries is None else int(max_tries)
        )
        object.__setattr__(self, "_memo", {})
        object.__setattr__(self, "protect", frozenset())

    def __getattr__(self, name):
        if name == "batch_test":
            getattr(self._inner, "batch_test")
            return self._batch_test
        if name in ("batch_test_status", "batch_status_tested"):
            getattr(self._inner, "batch_test")
            return (
                self._batch_test_status
                if name == "batch_test_status"
                else self._batch_status_tested
            )
        return getattr(self._inner, name)

    def __setattr__(self, name, value):
        if name in ("_inner", "plan", "max_tries", "_memo", "protect"):
            object.__setattr__(self, name, value)
        else:
            if name == "data":
                # A new array (e.g. CDNOTS+'s deeper MCI array) changes which
                # rows a query reads: forget memoised reductions.
                self.reset_memo()
            setattr(self._inner, name, value)

    @property
    def inner(self):
        """The wrapped test."""
        return self._inner

    def set_protected(self, nodes=()):
        """Nodes the plan must keep in the next queries (e.g. the other
        lags in lag verification); ``()`` clears them."""
        object.__setattr__(self, "protect", frozenset(int(v) for v in nodes))

    def reset_memo(self):
        """Forget memoised reductions (the plan may rank nodes differently)."""
        object.__setattr__(self, "_memo", {})

    def _reduce(self, X, Y, Z, err):
        """``(result, tested set, info)`` of the first testable candidate.

        Raises ``err`` if none has enough rows. A numerical failure on a
        reduced set stops the search and is raised instead (dropping more
        nodes only to dodge a collinearity would discard confounders
        arbitrarily), so the abstention carries that reason.
        """
        if err.reason != "insufficient_samples" or not Z:
            raise fresh_untestable(err)
        key = (_norm(X), _norm(Y), _norm(Z), self.protect)
        if key in self._memo:
            res = self._memo[key]
            if isinstance(res, BaseException):
                raise fresh_untestable(res)
            return res
        data = getattr(self._inner, "data", None)
        tries = 0
        for cand, info in self.plan(X, Y, list(Z), data, protect=self.protect):
            if self.max_tries is not None and tries >= self.max_tries:
                break
            tries += 1
            try:
                res = self._inner(X, Y, list(cand))
            except CIUntestableError as e:
                if e.reason != "insufficient_samples":
                    err = e
                    break
                continue
            out = (res, tuple(int(v) for v in cand), info)
            self._memo[key] = out
            return out
        self._memo[key] = fresh_untestable(err)  # no traceback kept in the memo
        raise fresh_untestable(err)

    def call_tested(self, X, Y, condition_set=None):
        """``(result, tested set, info)``: ``tested`` is ``condition_set``
        itself unless the query was answered on a reduced set."""
        Z = [] if condition_set is None else list(condition_set)
        try:
            return self._inner(X, Y, condition_set), tuple(Z), None
        except CIUntestableError as err:
            return self._reduce(X, Y, Z, err)

    def __call__(self, X, Y, condition_set=None):
        return self.call_tested(X, Y, condition_set)[0]

    def _batch_status_tested(self, tests, *args, **kwargs):
        """Per query ``(result or CIUntestableError, tested set, info)``."""
        inner = self._inner
        status = getattr(inner, "batch_test_status", None)
        if status is not None:
            res = status(tests, *args, **kwargs)
        else:
            try:
                res = inner.batch_test(tests, *args, **kwargs)
            except CIUntestableError:
                res = []
                for X, Y, Z in tests:
                    try:
                        res.append(inner(X, Y, Z))
                    except CIUntestableError as e:
                        res.append(e)
        out = []
        for (X, Y, Z), r in zip(tests, res):
            Z = [] if Z is None else [int(v) for v in np.atleast_1d(Z)]
            if isinstance(r, CIUntestableError):
                try:
                    out.append(self._reduce(X, Y, Z, r))
                except CIUntestableError as e:
                    out.append((e, None, None))
            else:
                out.append((r, tuple(Z), None))
        return out

    def _batch_test_status(self, tests, *args, **kwargs):
        return [r for r, _t, _i in self._batch_status_tested(tests, *args, **kwargs)]

    def _batch_test(self, tests, *args, **kwargs):
        out = self._batch_test_status(tests, *args, **kwargs)
        for r in out:
            if isinstance(r, CIUntestableError):
                raise fresh_untestable(r)
        return out


# --------------------------------------------------------------- reduction plans


def _subset_rows(patterns, counts, dropped_mask):
    """Rows complete once the droppable columns in ``dropped_mask`` go."""
    return int(counts[(patterns & ~dropped_mask) == 0].sum())


def min_removal_plan(droppable, strength, y_side, patterns, counts, need, budget=1024):
    """Candidate dropped sets, best first, for the minimum-removal rule.

    Parameters
    ----------
    droppable : list of int
        Conditioning nodes that may be dropped (bit ``i`` of a pattern is
        ``droppable[i]``).
    strength : list of float
        Strength of each droppable node.
    y_side : list of bool
        Whether each node is a parent of the effect.
    patterns, counts : arrays
        Distinct missing-value bit patterns (over ``droppable``) of the rows
        whose other columns are complete, and how many rows have each.
    need : callable
        ``need(n_kept)``: rows the sample rule asks for when ``n_kept``
        droppable nodes stay.
    budget : int
        Sets examined per search stage.

    Returns a list of ``(dropped index tuple, rows)``: among the sets with
    the fewest removals that pass the sample rule, sorted by summed strength
    discarded, then fewer parents of the effect dropped, then more rows.
    The search is exact while it stays within ``budget``: dropped sets of
    growing size from the top (few removals), then kept sets of growing size
    from the bottom (many removals; sets that pass are closed under subsets,
    since rows only grow and the rule only relaxes). Past both budgets a
    greedy pass drops, one at a time, the node that frees the most rows
    (then the weakest), and puts back what it can, strongest first.
    """
    m = len(droppable)
    if m == 0 or m > 62:
        return []
    patterns = np.asarray(patterns, dtype=np.uint64)
    counts = np.asarray(counts, dtype=np.int64)
    bit = [np.uint64(1) << np.uint64(i) for i in range(m)]
    full = np.uint64((1 << m) - 1)

    def mask_of(idx):
        out = np.uint64(0)
        for i in idx:
            out |= bit[i]
        return out

    def rows_dropped(dropped):
        return _subset_rows(patterns, counts, mask_of(dropped))

    def key(dropped, rows):
        return (
            sum(strength[i] for i in dropped),
            sum(bool(y_side[i]) for i in dropped),
            -rows,
            dropped,
        )

    def ranked(found):
        found = [(key(d, r), d, r) for d, r in found]
        found.sort()
        return [(d, r) for _k, d, r in found]

    if rows_dropped(tuple(range(m))) < need(0):
        return []  # not even the smallest set passes
    # Stage 1, few removals: every dropped set of size k, k = 1, 2, ...
    spent = 0
    for k in range(1, m + 1):
        n_sets = 1
        for i in range(k):
            n_sets = n_sets * (m - i) // (i + 1)
        if spent + n_sets > budget:
            break
        spent += n_sets
        found = []
        for dropped in combinations(range(m), k):
            rows = rows_dropped(dropped)
            if rows >= need(m - k):
                found.append((dropped, rows))
        if found:
            return ranked(found)
    # Stage 2, many removals: kept sets of size r = 0, 1, ... that pass.
    level = [()]
    spent = 0
    exact = True
    while exact:
        nxt = []
        for kept in level:
            for i in range(kept[-1] + 1 if kept else 0, m):
                spent += 1
                if spent > budget:
                    exact = False
                    break
                cand = kept + (i,)
                rows = _subset_rows(patterns, counts, full & ~mask_of(cand))
                if rows >= need(len(cand)):
                    nxt.append(cand)
            if not exact:
                break
        if not exact:
            break
        if not nxt:
            found = []
            for kept in level:
                dropped = tuple(i for i in range(m) if i not in kept)
                found.append((dropped, rows_dropped(dropped)))
            return ranked(found)
        level = nxt
    # Stage 3, greedy.
    dropped = []
    while True:
        rows = rows_dropped(dropped)
        if rows >= need(m - len(dropped)):
            break
        best = None
        for i in range(m):
            if i in dropped:
                continue
            gain = rows_dropped(dropped + [i])
            cand = (-gain, strength[i], bool(y_side[i]), i)
            if best is None or cand < best:
                best = cand
        dropped.append(best[3])
    for i in sorted(dropped, key=lambda i: (-strength[i], i)):
        trial = [j for j in dropped if j != i]
        if rows_dropped(trial) >= need(m - len(trial)):
            dropped = trial
    d = tuple(sorted(dropped))
    return [(d, rows_dropped(d))]
