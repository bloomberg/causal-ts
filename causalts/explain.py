# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Why an edge is in or out of a discovered graph, and how it was oriented.

Backs :meth:`CausalResult.explain_edge`. Only the records an algorithm keeps
are read; nothing is re-tested. CDNOTS and CDNOTS+ keep what every stage
decided (see :mod:`causalts.cdnots.trace`); Cedar keeps its lag selection, the
Cond1 / Cond2 p-values of every tested cell (``lag_tests``) and its MCI removals
(``mci_removed``).
"""

from __future__ import annotations

import numbers
from dataclasses import dataclass, field

import numpy as np

SUPPORTED = "CdnotsResult (run_cdnots, run_cdnots_plus) and CedarResult (run_cedar)"


@dataclass
class EdgeExplanation:
    """Why one cell ``source(t-lag) -> target(t)`` is in or out of the graph.

    Attributes
    ----------
    source, target : str
        Variable names. At lag 0 the cell is the unordered pair, and
        :attr:`mark` is read from ``source``'s end (``"<--"``: target ->
        source).
    lag : int
    algorithm : str
    present : bool
        Whether the reported graph (:meth:`~CausalResult.to_marks`) has an
        adjacency here.
    mark : str
        Its tigramite mark, ``""`` when absent.
    removal : dict or None
        For an absent edge: ``stage``, ``reason`` and, when the removing CI
        test was recorded, ``test`` (``cond_set``, ``p``, ``alpha``,
        ``ci_test``, ``phase``).
    evidence : dict or None
        For a present edge: what kept it, e.g. ``n_tests``, ``max_p`` with
        ``max_p_cond_set`` (the weakest dependence among the tested sets),
        ``min_p``, ``alpha``, ``ci_test``; or ``reason`` when it was kept
        without a test.
    orientation : dict or None
        For a present edge: ``oriented`` (bool), ``step`` and ``reason``,
        plus step-specific fields.
    notes : list of str
        Caveats (records not kept, later edits of the graph).
    """

    source: str
    target: str
    lag: int
    algorithm: str
    present: bool
    mark: str = ""
    removal: dict | None = None
    evidence: dict | None = None
    orientation: dict | None = None
    notes: list = field(default_factory=list)

    @property
    def edge(self) -> str:
        return f"{self.source} -> {self.target} @ lag {self.lag}"

    def __str__(self) -> str:
        head = f"{self.source}(t-{self.lag})" if self.lag else self.source
        lines = [f"{head} {self.mark or '-/-'} {self.target}  [{self.algorithm}]"]
        if not self.present:
            lines.append("  absent: " + (self.removal or {}).get("reason", "?"))
            test = (self.removal or {}).get("test")
            if test:
                lines.append("    test: " + _fmt_test(test))
        else:
            ev = self.evidence or {}
            lines.append("  present: " + ev.get("reason", ""))
            if ev.get("max_p") is not None:
                lines.append(
                    f"    weakest dependence: p={ev['max_p']:.3g} given "
                    f"{_fmt_set(ev.get('max_p_cond_set'))}; strongest: "
                    f"p={ev['min_p']:.3g} given {_fmt_set(ev.get('min_p_cond_set'))}"
                    f" ({ev.get('n_tests')} test(s), alpha={ev.get('alpha')}, "
                    f"{ev.get('ci_test')})"
                )
            ori = self.orientation or {}
            if ori:
                word = "oriented" if ori.get("oriented") else "unoriented"
                lines.append(f"  {word} [{ori.get('step')}]: {ori.get('reason')}")
                for extra in ori.get("details", ()):
                    lines.append("    - " + extra)
        for n in self.notes:
            lines.append("  note: " + n)
        return "\n".join(lines)


class EdgeExplanations(list):
    """The :class:`EdgeExplanation` of every lag of a pair (``lag=None``)."""

    def __str__(self) -> str:
        return "\n\n".join(str(e) for e in self)


def _fmt_set(s):
    if s is None:
        return "?"
    return "{" + ", ".join(str(x) for x in s) + "}"


def _fmt_test(t):
    if t.get("phase") == "Cond2":
        # Cond2 rejects on dependence: the cause's earlier value still
        # depends on the target.
        out = "earlier value of the cause still dependent"
        if t.get("p") is not None:
            out += f", p={t['p']:.3g} < alpha={t.get('alpha')}"
    else:
        out = "independent"
        if t.get("cond_set") is not None:
            out += f" given {_fmt_set(t['cond_set'])}"
        if t.get("p") is not None:
            out += f", p={t['p']:.3g} {t.get('op', '>')} alpha={t.get('alpha')}"
    if t.get("ci_test"):
        out += f" ({t['ci_test']}"
        out += f", {t['phase']})" if t.get("phase") else ")"
    return out


def _same_mark(m1, m2):
    """Whether two marks agree, counting every unresolved lag-0 mark (o-o,
    x-x, a binary graph's symmetric pair) as one."""
    unresolved = {"o-o", "x-x", "<->", "o->", "<-o"}
    return m1 == m2 or (m1 in unresolved and m2 in unresolved)


def _resolve(names, v, what):
    if isinstance(v, (bool, np.bool_)):
        raise TypeError(f"{what} must be a variable name or index, got {v!r}")
    if isinstance(v, (int, np.integer)):
        if not 0 <= int(v) < len(names):
            raise IndexError(
                f"{what} index {int(v)} out of range for {len(names)} variables"
            )
        return int(v)
    if v in names:
        return names.index(v)
    raise ValueError(f"unknown {what} {v!r}; variables are {list(names)}")


def parse_edge_spec(spec):
    """``"X->Y@1"`` (or ``"X->Y"``) as ``(source, target, lag or None)``.

    Only a trailing ``@<integer>`` is read as the lag, so names may contain
    ``@`` (``"X->price@close"``). A target whose name itself ends in
    ``@<integer>`` needs an explicit lag (``"X->px@1@0"``). A negative lag
    raises.
    """
    text = str(spec).strip()
    lag = None
    if "@" in text:
        head, lag_text = text.rsplit("@", 1)
        try:
            lag = int(lag_text.strip())
            text = head
        except ValueError:
            pass  # not a lag: the '@' belongs to a variable name
    if lag is not None and lag < 0:
        raise ValueError(f"bad edge {spec!r}: lag must be >= 0, got {lag}")
    if "->" not in text:
        raise ValueError(f"bad edge {spec!r}; use 'X->Y@1' or 'X->Y'")
    src, tgt = (p.strip() for p in text.split("->", 1))
    if not src or not tgt:
        raise ValueError(f"bad edge {spec!r}; use 'X->Y@1' or 'X->Y'")
    return src, tgt, lag


def _plan_cells(result, which):
    plan = getattr(result, "knowledge_plan", None)
    if plan is None:
        return frozenset()
    return getattr(plan, which, frozenset()) or frozenset()


_C_CROPPED = (
    "the reported graph omits the C nodes (it was cropped to the observed "
    "variables), so this edge is not in the result"
)


def _run(result, lag, lags, one):
    if lag is None:
        return EdgeExplanations(one(lg) for lg in lags)
    if isinstance(lag, (bool, np.bool_)) or not isinstance(lag, numbers.Integral):
        raise TypeError(f"lag must be an int or None, got {type(lag).__name__}")
    if lag < 0:
        raise ValueError(f"lag must be >= 0, got {int(lag)}")
    return one(int(lag))


# ----------------------------------------------------------------------
# CDNOTS / CDNOTS+
# ----------------------------------------------------------------------


class _Cdnots:
    """Reads one CdnotsResult."""

    def __init__(self, result):
        r = self.r = result
        self.d = len(r.var_names)
        from .cdnots.ancestral import count_c_cols

        self.n_c = count_c_cols(r.include_C, getattr(r, "num_c_cols", 1))
        self.n_per = self.d + self.n_c
        if r.include_C and self.n_c:
            if r.c_node_names is not None:
                c_names = list(r.c_node_names)
            elif self.n_c == 1:
                c_names = ["C"]
            else:
                c_names = [f"C{k + 1}" for k in range(self.n_c)]
        else:
            c_names = []
        self.names = list(r.var_names) + c_names
        # The window is always the contiguous 0..num_lags: slot k is lag k.
        self.lags = list(range(r.num_lags + 1))
        self.g = r.graph.G.graph
        self.trace = getattr(r.graph, "edge_trace", None)
        self.meta = getattr(r.graph, "explain_meta", None) or {}
        self.plus = getattr(r, "undirected_policy", "bidirected") == "drop"
        self.algorithm = "CDNOTS+" if self.plus else "CDNOTS"
        self.marks = np.asarray(r.to_marks()).astype(str)
        self.pvals = list(getattr(r, "pvals", None) or [])
        # MCI and the collider step index the deep embedding (lags up to
        # 2 * num_lags): use its own layout.
        from .cdnots.phase3_utils import _deep_lags

        self.deep_lags = list(_deep_lags(self.lags))

    # -- naming ---------------------------------------------------------
    def node(self, u):
        s, v = divmod(int(u), self.n_per)
        name = self.names[v] if v < len(self.names) else f"node{v}"
        lag = self.deep_lags[s] if s < len(self.deep_lags) else None
        if lag is None:
            return f"{name}(slot {s})"
        return f"{name}(t-{lag})" if lag else name

    def nodes(self, us):
        return [self.node(u) for u in us]

    # -- records --------------------------------------------------------
    def tests(self, a, b, lag0):
        """CI test records of the window pair (a, b), with phase and alpha."""
        n1 = self.meta.get("n_pvals_phase1")
        out = []
        for idx, (e, c, S, p) in enumerate(self.pvals):
            if (e == b and c == a) or (lag0 and e == a and c == b):
                if n1 is None:
                    phase, alpha = "skeleton", self.r.alpha
                elif idx < n1:
                    phase, alpha = "PC1 skeleton", self.r.alpha
                else:
                    phase, alpha = "MCI", self.meta.get("alpha_mci", self.r.alpha)
                out.append(
                    {
                        "cond_set": self.nodes(S),
                        "p": float(p),
                        "alpha": alpha,
                        "phase": phase,
                        "ci_test": self.meta.get("ci_test"),
                    }
                )
        return out

    def sepset(self, a, b):
        sep = getattr(self.r.graph, "sepset", None)
        if sep is None:
            return None
        cell = sep[a, b]
        if not cell:
            return None
        found = set()
        for s in cell:
            try:
                found.update(int(x) for x in s)
            except TypeError:
                return None
        return sorted(found)

    # -- main -----------------------------------------------------------
    def explain(self, i, j, lag):
        r = self.r
        src, tgt = self.names[i], self.names[j]
        if i == j and lag == 0:
            raise ValueError("lag-0 self-loops are not edges; give a lag >= 1")
        if lag not in self.lags:
            window = f"max lag {r.num_lags}"
            return EdgeExplanation(
                src,
                tgt,
                lag,
                self.algorithm,
                False,
                removal={
                    "stage": "window",
                    "reason": f"never tested: lag {lag} is outside the searched "
                    f"window ({window})",
                },
            )
        if i >= self.marks.shape[0] or j >= self.marks.shape[1]:
            return EdgeExplanation(
                src,
                tgt,
                lag,
                self.algorithm,
                False,
                removal={"stage": "post-discovery", "reason": _C_CROPPED},
            )
        k = self.lags.index(lag)
        a, b = i + k * self.n_per, j
        key = (min(a, b), max(a, b)) if k == 0 else (a, b)
        mark = self.marks[i, j, k]
        ex = EdgeExplanation(src, tgt, lag, self.algorithm, bool(mark), str(mark))
        stage = self.trace.get(key) if self.trace is not None else None
        if self.trace is None:
            ex.notes.append(
                "this result carries no stage record (built before explain_edge "
                "existed); only the stored tests and marks are read"
            )
        if getattr(r, "cpdag_superseded", False):
            ex.notes.append(
                "a later stage edited cg_tig without updating the CPDAG "
                "(cpdag_superseded); the explanation describes discovery"
            )
        removed = getattr(r, "cpdag_removed", None)
        in_cpdag = self.g[a, b] != 0 or self.g[b, a] != 0
        if removed is not None and in_cpdag and not mark:
            ex.notes.append(
                "discovery kept it; a filter (tetrad_filter / pds_filter) removed it"
            )
        tests = self.tests(a, b, k == 0)
        if not self.pvals and self.meta.get("pvals_kept") is False:
            ex.notes.append("CI test p-values were not kept; pass return_pvals=True")
        elif self.meta.get("early_stop"):
            ex.notes.append("skeleton_early_stop=True: test records are incomplete")
        if not in_cpdag and mark:
            # Not in the discovery CPDAG, but in the reported graph: a later
            # stage (e.g. contexts discovery) added it.
            ex.evidence = {
                "reason": "added after discovery by a later stage "
                "(cpdag_superseded); its provenance is not recorded here"
            }
            ex.orientation = {
                "oriented": mark in ("-->", "<--"),
                "step": "post-discovery",
                "reason": "set by the later stage that added the edge",
            }
            ex.notes.append(
                "discovery itself removed it: "
                + self.removal(i, j, k, a, b, stage, tests)["reason"]
            )
            return ex
        if not in_cpdag:
            ex.present = False
            ex.removal = self.removal(i, j, k, a, b, stage, tests)
            return ex
        ex.evidence = self.evidence(i, j, lag, tests)
        ex.orientation = self.orientation(i, j, k, a, b, stage)
        cpdag_mark = self.cpdag_mark(a, b, k)
        if (
            mark
            and getattr(r, "cpdag_superseded", False)
            and not _same_mark(mark, cpdag_mark)
        ):
            # A later stage (e.g. contexts discovery) re-oriented the pair:
            # the CPDAG's account describes a mark the result no longer has.
            ex.notes.append(
                f"discovery left it {cpdag_mark}: " + ex.orientation["reason"]
            )
            ex.orientation = {
                "oriented": mark in ("-->", "<--"),
                "step": "post-discovery",
                "reason": f"a later stage changed it from {cpdag_mark} to {mark}; "
                "its provenance is not recorded here",
            }
        if self.plus and k == 0 and ex.orientation and not ex.orientation["oriented"]:
            ex.notes.append(
                "CDNOTS+ drops unoriented lag-0 edges from cg_tig "
                "(undirected_policy='drop'); to_marks() and plot(undirected='keep') "
                "show it"
            )
        if not mark:
            # In the CPDAG but not in the reported graph: a later edit.
            ex.present = False
            ex.removal = {
                "stage": "post-discovery",
                "reason": "discovery kept it, but a later edit of the result "
                "(a filter or a superseding stage) removed it",
            }
        unt = getattr(r, "untestable_mask", None)
        if unt is not None and unt[i, j, k]:
            ex.notes.append("kept because a CI query on it could not be run")
        return ex

    def cpdag_mark(self, a, b, k):
        """The discovery CPDAG's mark for the window pair, read from ``a``."""
        g = self.g
        if g[a, b] == 0 and g[b, a] == 0:
            return ""
        if k > 0:
            return "-->"
        if g[a, b] == -1 and g[b, a] == 1:
            return "-->"
        if g[b, a] == -1 and g[a, b] == 1:
            return "<--"
        return "x-x" if g[a, b] == 1 and g[b, a] == 1 else "o-o"

    # -- absent ---------------------------------------------------------
    def removal(self, i, j, k, a, b, stage, tests):
        r, lag = self.r, self.lags[k]
        out = {"stage": stage}
        c_i, c_j = i >= self.d, j >= self.d
        if stage == "structural":
            out["reason"] = (
                "never tested: C nodes are only causes of same-time variables "
                "(C(t) -> X(t)); cross-lag and C-C pairs are excluded by construction"
            )
            return out
        if stage in ("skeleton", "mci", None):
            by_knowledge = self.knowledge_removed(i, j, k, a, b)
            if by_knowledge:
                out["reason"] = "removed as forbidden by knowledge" + (
                    " in both directions" if k == 0 else ""
                )
                if by_knowledge == "untested":
                    # The majority collider rule may still test the pair when
                    # voting on a triple; that is orientation, not adjacency.
                    out["reason"] += "; not CI-tested for adjacency"
                elif by_knowledge == "legacy_tested":
                    # Saved by a version whose stable skeleton still tested
                    # forbidden pairs: tested, but not removed by the tests.
                    out["reason"] += (
                        "; the version that produced this result still CI-tested "
                        "it, but the tests did not decide its removal"
                    )
                return out
            removing = [t for t in tests if t["p"] > t["alpha"]]
            phase = {"mci": "MCI", "skeleton": "PC1 skeleton"}.get(stage)
            removing = [t for t in removing if t["phase"] == phase] or removing
            if removing:
                t = removing[0]
                out["test"] = t
                out["reason"] = (
                    f"removed by a CI test in the {t['phase']} phase: "
                    f"{self.node(a)} and {self.node(b)} independent given "
                    f"{_fmt_set(t['cond_set'])}"
                )
                if len(removing) > 1:
                    out["reason"] += f" ({len(removing)} separating tests in all)"
                out["n_separating_tests"] = len(removing)
                return out
            sep = self.sepset(a, b)
            where = "the MCI phase" if stage == "mci" else "the skeleton search"
            alpha = self.meta.get("alpha_mci", r.alpha) if stage == "mci" else r.alpha
            # With c_condition active the test also conditioned on the C
            # columns implicitly; the stored sets leave them out.
            implicit_c = bool(getattr(r, "c_condition_active", False))
            c_note = (
                ", plus the C columns c_condition adds to every test"
                if implicit_c
                else ""
            )
            if sep is not None:
                out["test"] = {
                    "cond_set": self.nodes(sep),
                    "p": None,
                    "alpha": alpha,
                    "ci_test": self.meta.get("ci_test"),
                    "phase": "MCI" if stage == "mci" else None,
                    "partial": implicit_c,
                }
                out["reason"] = (
                    f"removed in {where}: separated given {_fmt_set(self.nodes(sep))} "
                    f"(union of the recorded separating sets{c_note})"
                )
            else:
                out["reason"] = (
                    f"removed in {where} by a CI test (separated given the empty "
                    f"set{c_note}) or by background knowledge"
                )
            return out
        if stage == "lag_verify":
            out["reason"] = (
                "removed by the lag-verification pass: a redundant lag of the same "
                f"pair (alpha_lv={self.meta.get('alpha_lv')})"
            )
        elif stage == "constraints":
            out["reason"] = (
                "removed by background knowledge: C can only be a cause and "
                "C -> X is forbidden"
                if (c_i or c_j)
                else "removed by background knowledge"
            )
        elif stage == "ancestral":
            out["reason"] = (
                "removed while enforcing path constraints (required / forbidden "
                "ancestors)"
            )
        elif stage == "lag_refine":
            ch = self.refinement(i, j, lag, "removed")
            out["reason"] = "removed by the lagged-link refinement (veto_alpha)"
            if ch is not None:
                out["reason"] += f", p={ch['p']:.3g}"
        else:
            out["reason"] = f"removed at stage {stage!r}"
        return out

    def knowledge_removed(self, i, j, k, a, b):
        """How knowledge removed the window pair, from the run's own record:
        ``"untested"`` (removed without a CI test), ``"legacy_tested"``
        (a result saved by an older version, whose ``forbidden_tested``
        record says the pair was still CI-tested), ``"plan"`` (no record:
        read from ``knowledge_plan``) or None."""
        key = (min(a, b), max(a, b)) if k == 0 else (a, b)
        if "forbidden" in self.meta:
            if key not in self.meta["forbidden"]:
                return None
            if key in (self.meta.get("forbidden_tested") or ()):
                return "legacy_tested"
            return "untested"
        forb = _plan_cells(self.r, "forbidden")
        lag = self.lags[k]
        if (
            i < self.d
            and j < self.d
            and (i, j, lag) in forb
            and (k > 0 or (j, i, 0) in forb)
        ):
            return "plan"
        return None

    def refinement(self, i, j, lag, action):
        for ch in getattr(self.r, "lag_refinements", None) or []:
            if (ch["cause"], ch["effect"], ch["lag"]) == (i, j, lag) and ch[
                "action"
            ] == action:
                return ch
        return None

    # -- present --------------------------------------------------------
    def evidence(self, i, j, lag, tests):
        r = self.r
        ev = {}
        if tests:
            hi = max(tests, key=lambda t: t["p"])
            lo = min(tests, key=lambda t: t["p"])
            ev.update(
                reason=f"dependent in all {len(tests)} recorded CI test(s)",
                n_tests=len(tests),
                max_p=hi["p"],
                max_p_cond_set=hi["cond_set"],
                min_p=lo["p"],
                min_p_cond_set=lo["cond_set"],
                alpha=hi["alpha"],
                ci_test=hi["ci_test"],
            )
            if any(t["p"] > t["alpha"] for t in tests):
                ev["reason"] = (
                    "kept although a recorded test found independence (required "
                    "or 'require any' knowledge, or re-added later)"
                )
        k = self.lags.index(lag)
        a = i + k * self.n_per
        key = (min(a, j), max(a, j)) if k == 0 else (a, j)
        # The run's own record; the plan only for a result without one.
        if (
            key in self.meta["required"]
            if "required" in self.meta
            else (
                i < self.d and j < self.d and (i, j, lag) in _plan_cells(r, "required")
            )
        ):
            ev["reason"] = "required by knowledge (kept without a test)"
            ev["prior"] = True
        ch = self.refinement(i, j, lag, "added")
        if ch is not None:
            ev["reason"] = f"added back by the lagged-link refinement, p={ch['p']:.3g}"
        for u in getattr(r, "knowledge_unsupported", None) or []:
            if (u.get("cause"), u.get("effect")) in (
                (self.names[i], self.names[j]),
                (i, j),
            ) and lag in (u.get("kept_lags") or ()):
                ev["reason"] = (
                    "kept by a 'require any' constraint although every lag failed a "
                    "test"
                )
        if self.force_added(a, j):
            ev["reason"] = (
                "force-added by a required-ancestor constraint (require_ancestor) "
                "after the skeleton removed it; no CI test supports it"
            )
            ev["prior"] = True
        if not ev:
            ev["reason"] = "survived every skeleton test" + (
                "" if self.pvals else " (no test records kept)"
            )
        return ev

    def force_added(self, a, b):
        """Whether path-constraint enforcement added the adjacency a - b."""
        added = getattr(self.r.graph, "ancestral_added", None) or ()
        return (a, b) in added or (b, a) in added

    def orientation(self, i, j, k, a, b, stage):
        g = self.g
        if k > 0:
            return {
                "oriented": True,
                "step": "time order",
                "reason": "a lagged cause precedes its effect"
                + (
                    "; the edge itself was force-added by a required-ancestor "
                    "constraint"
                    if self.force_added(a, b)
                    else ""
                ),
            }
        if i >= self.d or j >= self.d:
            return {
                "oriented": True,
                "step": "context node",
                "reason": "C nodes are exogenous: C -> X by construction",
            }
        if g[a, b] == -1 and g[b, a] == 1:
            return self.directed(a, b, stage)
        if g[b, a] == -1 and g[a, b] == 1:
            return self.directed(b, a, stage)
        if g[a, b] == 1 and g[b, a] == 1:
            return self.conflict(a, b)
        return self.unoriented(a, b)

    def directed(self, x, y, stage):
        G = self.r.graph
        X, Y = self.node(x), self.node(y)
        out = {"oriented": True, "step": stage or "unknown"}
        if stage == "constraints":
            out.update(
                step="knowledge", reason=f"background knowledge orients {X} -> {Y}"
            )
            return out
        if stage == "collider":
            cands = [
                t
                for t in (getattr(G, "collider_triples", None) or set())
                | set(getattr(G, "definite_UC", None) or [])
                if t[0] == x and t[1] == y
            ]
            # Prefer a collider that oriented its arms and that the cycle
            # redo kept; older graphs lack collider_applied.
            amb = getattr(G, "ambiguous_triples", None) or set()
            applied = getattr(G, "collider_applied", None)
            kept = [t for t in cands if t not in amb]
            trip = (
                sorted(t for t in kept if applied is None or t in applied)
                or sorted(kept)
                or sorted(cands)
            )
            if not trip:
                out["reason"] = f"collider step oriented {X} -> {Y}"
                return out
            t = trip[0]
            z = t[2]
            sep = self.sepset(x, z)
            votes = (getattr(G, "majority_votes", None) or {}).get(t) or (
                getattr(G, "majority_votes", None) or {}
            ).get((z, y, x))
            Z = self.node(z)
            union = None if sep is None else self.nodes(sep)
            out.update(step="collider", third=Z, skeleton_sepset=union)
            if votes:
                n_y, n_sep = votes
                out["votes"] = votes
                out["reason"] = (
                    f"collider {X} -> {Y} <- {Z}: {X} and {Z} are non-adjacent and "
                    f"the majority rule found {Y} in only {n_y} of the {n_sep} "
                    f"separating sets it tested for them"
                )
                if union is not None:
                    out["details"] = [
                        f"skeleton search separated {X} and {Z} given "
                        f"{_fmt_set(union)} (union of its separating sets)"
                    ]
            else:
                out["sepset"] = union
                out["reason"] = (
                    f"collider {X} -> {Y} <- {Z}: {X} and {Z} are non-adjacent and "
                    f"{Y} is in none of their separating sets (skeleton union "
                    f"{_fmt_set(union)})"
                )
            if len(trip) > 1:
                out.setdefault("details", []).extend(
                    f"also collider {X} -> {Y} <- {self.node(t2[2])}" for t2 in trip[1:]
                )
            return out
        # Path-constraint passes re-run Meek: a rule recorded for the edge
        # is the actual reason (read below).
        if stage == "ancestral" and (x, y) not in (
            getattr(G, "meek_rules", None) or {}
        ):
            out.update(reason=f"path constraints oriented {X} -> {Y}")
            return out
        c_rec = (getattr(G, "c_node_orient", None) or {}).get((x, y))
        if stage == "c_node" and c_rec is not None:
            ru = c_rec.get("runner_up")
            out.update(
                step="C-node rule",
                score=c_rec["score"],
                runner_up=ru,
                reason=(
                    f"nonstationarity (C-node) rule: {Y} had the lowest score, so "
                    f"it is the sink of its undirected edges (the score measures "
                    f"how dependent the changes over time of P({Y} | neighbours) "
                    f"and P(neighbours) are; the most independent changes mark "
                    f"the sink; score {c_rec['score']:.3g}"
                    + (f" vs runner-up {ru:.3g})" if ru is not None else ")")
                ),
            )
            return out
        if stage == "lag0_orient":
            for rec in getattr(self.r, "lag0_orientations", None) or []:
                if rec.get("oriented") and (rec["cause"], rec["effect"]) == (x, y):
                    out.update(
                        step="lag0_orient (LiNGAM)",
                        reason=(
                            f"non-Gaussian (LiNGAM) orientation: agreement "
                            f"{rec.get('agreement')}, normality p "
                            f"{rec.get('normality_p')}"
                        ),
                    )
                    return out
        rule = (getattr(G, "meek_rules", None) or {}).get((x, y))
        if rule is not None:
            name, w = rule
            w = self.nodes(w)
            if name == "R1":
                why = (
                    f"Meek R1: {w[0]} -> {w[1]} - {w[2]} with {w[0]}, {w[2]} "
                    f"non-adjacent, so {w[1]} -> {w[2]} (else a new collider)"
                )
            elif name == "R2":
                why = (
                    f"Meek R2: {w[0]} -> {w[1]} -> {w[2]}, so {w[0]} -> {w[2]} "
                    "(else a directed cycle)"
                )
            else:
                why = (
                    f"Meek R3: {w[0]} - {w[1]} -> {w[3]} and {w[0]} - {w[2]} -> "
                    f"{w[3]} with {w[1]}, {w[2]} non-adjacent, so {w[0]} -> {w[3]}"
                )
            if stage in ("c_node", "lag0_orient", "ancestral"):
                why += f" (propagated after the {stage} step)"
            out.update(step=f"Meek {name}", rule=name, witness=w, reason=why)
            return out
        out["reason"] = f"oriented {X} -> {Y} at stage {stage!r}"
        return out

    def conflict(self, x, y):
        G = self.r.graph
        trips = sorted(
            t
            for t in getattr(G, "collider_triples", None) or set()
            if (t[0], t[1]) in ((x, y), (y, x))
        )
        out = {
            "oriented": False,
            "step": "collider conflict",
            "reason": (
                "conflicting colliders put arrowheads at both ends "
                f"(priority={self.r.priority} marks it x-x)"
            ),
        }
        if trips:
            out["details"] = [
                f"collider {self.node(t[0])} -> {self.node(t[1])} <- {self.node(t[2])}"
                for t in trips
            ]
        return out

    def unoriented(self, x, y):
        G = self.r.graph
        details = []
        step = "no rule applies"
        conflicts = getattr(G, "conflict_edges", None) or set()
        if (x, y) in conflicts or (y, x) in conflicts:
            step = "Meek conflict"
            details.append("Meek R1 implied both directions; left unoriented")
        votes = getattr(G, "majority_votes", None) or {}
        origin = getattr(G, "ambiguous_origin", None)
        declared = getattr(G, "collider_triples", None) or set()
        amb = sorted(
            t
            for t in getattr(G, "ambiguous_triples", None) or set()
            if t[0] < t[2] and t[1] in (x, y) and ({x, y} - {t[1]}) <= {t[0], t[2]}
        )
        for t in amb[:3]:
            v = votes.get(t) or votes.get((t[2], t[1], t[0]))
            why = None if origin is None else origin.get(t)
            if why is None and origin is None and t in declared:
                why = "cycle"  # older graph: a dropped collider stays declared
            details.append(
                f"triple {self.node(t[0])} - {self.node(t[1])} - {self.node(t[2])} "
                + _AMBIGUOUS.get(why, "is ambiguous")
                + (
                    f" (middle in {v[0]} of {v[1]} separating sets)"
                    if v and why in (None, "majority", "cycle", "unknown votes")
                    else ""
                )
            )
        if amb and step == "no rule applies":
            step = "ambiguous triple"
        info = getattr(G, "c_node_info", None)
        if info is not None:
            if not info.get("ran"):
                details.append(
                    "no C node (include_C=False): the C-node step did not run"
                )
            elif x not in info.get("candidates", ()) and y not in info.get(
                "candidates", ()
            ):
                details.append(
                    "neither end has a C parent, so the C-node rule does not apply"
                )
            elif info.get("stopped") == "margin":
                details.append(
                    f"the C-node step abstained: best score {info['best']:.3g} vs "
                    f"runner-up {info['runner_up']:.3g} within "
                    f"orient_margin={info['orient_margin']}"
                )
                step = "C-node abstained"
            elif info.get("stopped") == "nonfinite":
                details.append("the C-node step stopped on a non-finite score")
            else:
                cands = info.get("candidates", ())
                last = [
                    v
                    for v, other in ((x, y), (y, x))
                    if v in info.get("left", ()) and other not in cands
                ]
                if last:
                    # The sink loop runs while two or more candidates remain,
                    # so the last one is never chosen and nothing is oriented
                    # into it.
                    details.append(
                        f"the C-node step ran, but {self.node(last[0])} was the "
                        "last candidate left, and the step stops before choosing "
                        "the last one as a sink, so it never decided this edge"
                    )
                    step = "C-node last candidate"
        for rec in getattr(self.r, "lag0_orientations", None) or []:
            if {rec["cause"], rec["effect"]} == {x, y} and not rec.get("oriented"):
                details.append(
                    f"lag0_orient abstained: agreement {rec.get('agreement')}, "
                    f"normality p {rec.get('normality_p')}"
                )
        reason = (
            "no collider, Meek, C-node or knowledge step determines the direction: "
            "both are in the Markov equivalence class"
            if step == "no rule applies"
            else "left unoriented"
        )
        return {"oriented": False, "step": step, "reason": reason, "details": details}


#: Why an unshielded triple was left ambiguous (``graph.ambiguous_origin``).
_AMBIGUOUS = {
    "majority": "is ambiguous under the majority rule",
    "unknown votes": (
        "is undecided by the majority rule: votes without a usable test answer "
        "could tip it either way"
    ),
    "no separating set": (
        "is ambiguous: the majority rule found no separating set for its ends"
    ),
    "knowledge": (
        "is ambiguous: its ends were separated by knowledge, not by a CI test, "
        "so their separating set is no evidence"
    ),
    "cycle": (
        "was voted a collider but dropped by the cycle resolution (its arrows "
        "closed a directed cycle)"
    ),
    "unshielded": (
        "was unshielded by the ancestral-constraint cleanup after the collider "
        "step, so it was never classified"
    ),
}


def explain_cdnots(result, source, target, lag=None):
    """See :meth:`CdnotsResult.explain_edge`."""
    ex = _Cdnots(result)
    i = _resolve(ex.names, source, "source")
    j = _resolve(ex.names, target, "target")
    lags = [lg for lg in ex.lags if not (i == j and lg == 0)]
    return _run(result, lag, lags, lambda lg: ex.explain(i, j, lg))


# ----------------------------------------------------------------------
# Cedar
# ----------------------------------------------------------------------

_CEDAR_GAP = (
    "this result does not record per-lag tests (built before explain_edge), so "
    "whether this lag was tested and rejected or never tested is unknown"
)


def _cedar_selected(r, i, j):
    """The pair's selected lag, when it decides the tested lag (single-lag
    mode); None otherwise (multi-lag and sweep modes test other lags)."""
    if getattr(r, "multi_lag", None) is not False or getattr(
        r, "sweep_all_lags", False
    ):
        return None
    sel = r.selected_lags[i, j]
    return int(sel) if np.isfinite(sel) else None


def _cedar_accepted_lag(r, i, j):
    """The lag of the pair that passed Cond1 / Cond2 (``lag_tests``), or None."""
    for (c, e, lg), rec in (getattr(r, "lag_tests", None) or {}).items():
        if (c, e) == (i, j) and rec is not None:
            if rec[0] <= r.alpha_cond1 and rec[1] >= r.alpha_cond2:
                return lg
    return None


def _cedar_not_candidate(r, sel, lp_text, cell=None):
    """Why a lag of a kept pair never reached the CI tests (``cell``:
    ``(i, j, lag)``, to read the pair's ``lag_tests``)."""
    # With multi_lag_keep="all" every candidate lag is tested; only "first"
    # stops at the first accepted one. Unknown (older result): may have.
    first = getattr(r, "multi_lag_keep", None) != "all"
    earlier = ", or an earlier lag of the pair was accepted first" if first else ""
    if getattr(r, "sweep_all_lags", False):
        return (
            "an earlier-tested lag of the pair was accepted first"
            if first
            else "not among the lags tested for this pair"
        )
    if r.multi_lag:
        why = f"not significant in lag selection ({lp_text} at this lag)"
        if not first:
            return why  # every candidate lag was tested
        if cell is None or getattr(r, "lag_tests", None) is None:
            return why + earlier
        i, j, lag = cell
        acc = _cedar_accepted_lag(r, i, j)
        if acc is None:
            # Nothing accepted, so every candidate lag was tested.
            return why
        # Candidates are tested in decreasing lag importance until one is
        # accepted: a lag ranked above the accepted one would have been
        # tested, one ranked below it is never reached.
        imp = getattr(r, "lag_importance", None)
        if imp is None or imp[i, j, lag] == imp[i, j, acc]:
            return why + earlier
        if imp[i, j, lag] > imp[i, j, acc]:
            return why
        return (
            f"lag {acc} of the pair was accepted first (multi_lag_keep='first') "
            "and this lag ranks below it in lag importance, so it was not "
            f"reached ({lp_text} at this lag)"
        )
    if r.multi_lag is False and sel is not None:
        return f"single-lag mode tests only the selected lag {sel}"
    return f"not a lag-selection candidate ({lp_text} at this lag)" + earlier


def _cedar_required(r, i, j, lag):
    """Whether knowledge (``knowledge=`` or ``required=``) requires the cell."""
    req = {tuple(c) for c in getattr(r, "required", None) or ()}
    return (
        (i, j, lag) in _plan_cells(r, "required")
        or (i, j, lag) in req
        or (i, j, None) in req
    )


def _cedar_unsupported(r, i, j, lag):
    """The ``knowledge_unsupported`` record keeping this cell, or None."""
    names = list(r.var_names)
    for u in getattr(r, "knowledge_unsupported", None) or []:
        if (u.get("cause"), u.get("effect")) == (names[i], names[j]) and lag in (
            u.get("kept_lags") or ()
        ):
            return u
    return None


def _cedar_lag0_external(r, i, j, g):
    """Orientation of a one-way lag-0 Cedar edge set outside the per-target
    search (knowledge or a post-discovery filter), or None when the search
    itself directed it."""
    names = list(r.var_names)
    c, e = (i, j) if g[i, j, 0] else (j, i)
    req = {tuple(x) for x in getattr(r, "required", None) or ()}
    if (c, e, 0) in req or (c, e, 0) in _plan_cells(r, "required"):
        return {
            "oriented": True,
            "step": "knowledge",
            "reason": f"knowledge requires {names[c]} -> {names[e]} at lag 0",
        }
    filtered = getattr(r, "filter_removed", None)
    if filtered is not None and filtered.shape == g.shape and filtered[e, c, 0]:
        return {
            "oriented": True,
            "step": "post-discovery",
            "reason": f"Cedar kept both directions; a filter (tetrad_filter / "
            f"pds_filter) removed {names[e]} -> {names[c]}",
        }
    return None


def _cedar_arrays(r):
    """``(cg_tig, marks)`` of a Cedar result, built once per
    explain_edge call (to_marks() builds a full string array)."""
    g = np.asarray(r.cg_tig)
    return g, np.asarray(r.to_marks()).astype(str)


def _cedar_one(r, i, j, lag, arrays=None):
    arrays = _cedar_arrays(r) if arrays is None else arrays
    ex = _cedar_one_cell(r, i, j, lag, arrays)
    if lag != 0 or i == j or ex.present or "test" in ex.removal:
        return ex
    # Lag 0 is one adjacency: absent means neither direction. When this
    # direction was never tested (e.g. a C node as effect) but the reverse
    # was, the reverse's test is what removed the adjacency.
    rev = _cedar_one_cell(r, j, i, 0, arrays)
    if "test" not in rev.removal:
        return ex
    rm = dict(rev.removal)
    rm["direction"] = f"{ex.target} -> {ex.source}"
    rm["reason"] = (
        f"{ex.target} -> {ex.source} (the same lag-0 adjacency) was tested and "
        + rm["reason"]
        + f"; {ex.source} -> {ex.target}: {ex.removal.get('reason')}"
    )
    ex.removal = rm
    return ex


def _cedar_one_cell(r, i, j, lag, arrays=None):
    names = list(r.var_names)
    src, tgt = names[i], names[j]
    c_names = set(getattr(r, "c_node_names", None) or [])
    if i == j and lag == 0:
        raise ValueError("lag-0 self-loops are not edges; give a lag >= 1")
    ex = EdgeExplanation(src, tgt, lag, "Cedar", False)
    if not 0 <= lag <= r.max_lag:
        ex.removal = {
            "stage": "window",
            "reason": f"never tested: lag {lag} is outside max_lag={r.max_lag}",
        }
        return ex
    g, marks = _cedar_arrays(r) if arrays is None else arrays
    if max(i, j) >= min(marks.shape[0], marks.shape[1], g.shape[0], g.shape[1]):
        ex.removal = {"stage": "post-discovery", "reason": _C_CROPPED}
        return ex
    ex.mark = str(marks[i, j, lag])
    ex.present = bool(ex.mark)
    if ex.present:
        p = r.pvalue_matrix[i, j, lag]
        ev = {}
        prior = _cedar_unsupported(r, i, j, lag) if g[i, j, lag] else None
        # The edge's actual direction: lag 0 is one adjacency, so the query
        # may name it from either end. None for an unresolved (both, or
        # marks-only) lag-0 pair.
        if g[i, j, lag] and not (lag == 0 and g[j, i, 0]):
            ce = (i, j)
        elif lag == 0 and g[j, i, 0] and not g[i, j, 0]:
            ce = (j, i)
        else:
            ce = None
        if prior is not None:
            mp = (prior.get("max_pvalue") or {}).get(lag)
            ev.update(
                reason=(
                    "kept by knowledge (require_edge(..., quantifier='any')) "
                    "although no lag of the pair passed Cond1, Cond2 and MCI"
                    + (f" (max p-value {mp:.3g} at this lag)" if mp is not None else "")
                ),
                prior=True,
            )
            if np.isfinite(p):
                ev["cond1_p"] = float(p)
        elif g[i, j, lag]:
            if np.isfinite(p):
                ev.update(
                    reason=f"accepted by Cond1 (p={p:.3g} <= alpha_cond1="
                    f"{r.alpha_cond1}) and kept by Cond2 / MCI",
                    cond1_p=float(p),
                    strength=float(r.val_matrix[i, j, lag]),
                    alpha=r.alpha_cond1,
                )
            elif i == j and not _cedar_required(r, i, j, lag):
                ev["reason"] = (
                    "autoregressive self-loop added without a test (AR order "
                    f"{(r.ar_order or {}).get(i, '?')})"
                )
            else:
                ev["reason"] = "required by knowledge (added without a test)"
            sel = _cedar_selected(r, i, j)
            if sel is not None:
                ev["selected_lag"] = sel
        elif ce is None:
            # An unresolved lag-0 pair kept only in the marks: cg_tig holds
            # only the directed edges.
            ev["reason"] = (
                f"an unresolved lag-0 adjacency ({ex.mark}): kept in the marks "
                "with neither direction confirmed"
            )
            if np.isfinite(p):
                ev["cond1_p"] = float(p)
        else:
            ev["reason"] = (
                f"only {tgt} -> {src} is in the graph; read the mark from {src}'s end"
            )
        ex.evidence = ev
        if lag > 0:
            ex.orientation = {
                "oriented": True,
                "step": "time order",
                "reason": "a lagged cause precedes its effect",
            }
        elif src in c_names or tgt in c_names:
            ex.orientation = {
                "oriented": True,
                "step": "context node",
                "reason": "C nodes are exogenous: C -> X by construction",
            }
        elif ce is None:
            if g[i, j, 0] and g[j, i, 0]:
                why = "Cedar accepted both directions as causes of each other"
            elif ex.mark == "x-x":
                why = "the evidence for the two directions conflicts"
            else:
                why = "Cedar accepted both directions and nothing settled it"
            ex.orientation = {"oriented": False, "step": "conflict", "reason": why}
        elif (ext := _cedar_lag0_external(r, i, j, g)) is not None:
            ex.orientation = ext
        else:
            ex.orientation = {
                "oriented": True,
                "step": "per-target search",
                "reason": (
                    "Cedar tests each candidate cause of a target separately, so "
                    "a lag-0 edge is directed by which target accepted it; no "
                    "orientation rule is involved"
                ),
            }
        return ex
    # absent
    out = {"stage": None}
    ex.removal = out
    # Lag 0 is an unordered adjacency (absent means neither direction), so a
    # removal recorded on the reverse cell explains it too.
    cells = [(i, j, lag)] + ([(j, i, 0)] if lag == 0 else [])
    filtered = getattr(r, "filter_removed", None)
    if (
        filtered is not None
        and filtered.shape == g.shape
        and any(filtered[c] for c in cells)
    ):
        out.update(
            stage="post-discovery",
            reason="Cedar kept it; a filter (tetrad_filter / pds_filter) "
            "removed it afterwards",
        )
        return ex
    if tgt in c_names:
        out["reason"] = "never tested: C nodes are never effects"
        return ex
    # The plan, plus the merged (deprecated) forbidden= list, whose whole-pair
    # entries (lag None) never reach the plan.
    forb = {tuple(c) for c in getattr(r, "forbidden", None) or ()}
    if (
        (i, j, lag) in _plan_cells(r, "forbidden")
        or (i, j, lag) in forb
        or (i, j, None) in forb
    ):
        out.update(stage="knowledge", reason="never tested: forbidden by knowledge")
        return ex
    if i == j:
        # Cedar never tests a variable as its own cause: self-loops come from
        # the AR-order estimate (include_autoreg) or knowledge, and MCI.
        mci = (getattr(r, "mci_removed", None) or {}).get((i, i, lag))
        if mci is not None:
            out.update(
                stage="MCI pruning",
                test={"p": mci, "alpha": r.alpha_mci, "phase": "MCI", "op": ">="},
                reason=f"autoregressive self-loop pruned by MCI "
                f"(p={mci:.3g} >= alpha={r.alpha_mci})",
            )
        else:
            p_ar = (getattr(r, "ar_order", None) or {}).get(i)
            out.update(
                stage="autoregression",
                reason="never tested: self-loops are not CI-tested candidates; "
                "they are added for lags up to the estimated AR order "
                f"({p_ar if p_ar is not None else '?'}) when include_autoreg=True",
            )
        return ex
    searched = getattr(r, "searched_mask", None)
    if searched is not None and not searched[i, j, lag]:
        # searches_lag0 is None on older results: include_lag0 unknown.
        why = (
            "lag 0 is not searched (include_lag0=False)"
            if lag == 0 and getattr(r, "searches_lag0", None) is not True
            else "outside the search (e.g. target_var)"
        )
        out.update(stage="window", reason=f"never tested: {why}")
        return ex
    sel = r.selected_lags[i, j]
    lp = r.lag_pvalues[i, j, lag]
    lp_text = f"lag p-value {lp:.3g}" if np.isfinite(lp) else "lag p-value n/a"
    out["lag_pvalue"] = None if not np.isfinite(lp) else float(lp)
    tests = getattr(r, "lag_tests", None)
    mci_rec = getattr(r, "mci_removed", None) or {}
    # A pair with no selected lag can still be tested (a "require any" pair
    # under filter_children): only blame lag selection with no test record.
    tested = (i, j, lag) in mci_rec or (tests is not None and (i, j, lag) in tests)
    if not np.isfinite(sel) and not tested:
        out.update(
            stage="lag selection",
            reason=f"pruned by lag selection: no significant lag for the pair "
            f"({lp_text} at this lag)",
        )
        return ex
    sel = _cedar_selected(r, i, j)
    if sel is not None:
        out["selected_lag"] = sel
    mci = mci_rec.get((i, j, lag))
    if mci is not None:
        # MCI also tests cells added without passing Cond1 / Cond2 (required
        # edges, a "require any" fallback lag): read the cell's own record.
        rec = None if tests is None else tests.get((i, j, lag))
        if tests is None:
            before = "kept by the CI tests or by knowledge, then"
        elif rec is not None and rec[0] <= r.alpha_cond1 and rec[1] >= r.alpha_cond2:
            before = "accepted by Cond1 / Cond2, then"
        else:
            before = "added without passing Cond1 / Cond2 (by knowledge), then"
        out.update(
            stage="MCI pruning",
            test={"p": mci, "alpha": r.alpha_mci, "phase": "MCI", "op": ">="},
            reason=f"{before} pruned by MCI (p={mci:.3g} >= alpha={r.alpha_mci})",
        )
        return ex
    if tests is None:
        out.update(
            stage="unknown",
            reason=f"lag selection kept the pair ({lp_text} at this lag); "
            + _CEDAR_GAP,
        )
        return ex
    excluded = (getattr(r, "excluded_pairs", None) or {}).get((i, j))
    if excluded == "children" and (i, j, lag) not in tests:
        out.update(
            stage="children filter",
            reason=f"never tested: the children filter (filter_children=True) "
            f"judged {src} a child of {tgt} from lag importance and dropped it "
            "as a candidate cause",
        )
        return ex
    if excluded == "samples" and (i, j, lag) not in tests:
        out.update(
            stage="CI tests",
            reason=f"never tested: too few samples for {tgt} after lagging, so "
            "none of its candidate causes was tested",
        )
        return ex
    if (i, j, lag) not in tests:
        if sel is not None and lag == sel:
            why = (
                "the selected lag never reached the CI tests (skipped by "
                "knowledge or by a constraint on the target)"
            )
        else:
            why = _cedar_not_candidate(r, sel, lp_text, (i, j, lag))
        any_lags = {
            (ci, ei): tuple(lags)
            for ci, ei, lags in getattr(r, "required_any", None) or []
        }.get((i, j))
        if any_lags is not None and lag not in any_lags:
            why = (
                f"knowledge (require_edge(..., quantifier='any')) restricts the "
                f"pair to lags {list(any_lags)}"
            )
        out.update(stage="lag selection", reason="never tested at this lag: " + why)
        return ex
    rec = tests[(i, j, lag)]
    if rec is None:
        out.update(stage="CI tests", reason="the CI test could not be run here")
        return ex
    p1, p2 = rec
    out["test"] = {"p": p1, "alpha": r.alpha_cond1, "phase": "Cond1", "p_cond2": p2}
    if p1 > r.alpha_cond1:
        out["test"]["p_cond2"] = None  # Cond2 is not run after a Cond1 failure
        out.update(
            stage="Cond1",
            reason=f"rejected by Cond1: no dependence (p={p1:.3g} > "
            f"alpha_cond1={r.alpha_cond1})",
        )
    elif not np.isfinite(p2):
        # Cedar accepts only when p2 >= alpha_cond2, which is False for NaN.
        out["test"].update(p=p2, alpha=r.alpha_cond2, phase="Cond2")
        out.update(
            stage="Cond2",
            reason=f"rejected by Cond2: the CI test returned a non-finite p-value "
            f"(p={p2}; Cond1 p={p1:.3g}), which Cedar treats as a rejection",
        )
    elif p2 < r.alpha_cond2:
        out["test"].update(p=p2, alpha=r.alpha_cond2, phase="Cond2")
        out.update(
            stage="Cond2",
            reason=f"rejected by Cond2: dependent at this lag (Cond1 p={p1:.3g}), "
            f"but an earlier value of {src} still depends on {tgt} given "
            f"{src}(t-{lag}) (p={p2:.3g} < alpha_cond2={r.alpha_cond2}), so this "
            "lag is not the direct one",
        )
    else:
        out.update(
            stage="unknown",
            reason="passed Cond1 and Cond2 but is not in the graph (dropped "
            "after the tests, e.g. by knowledge settlement or a filter)",
        )
    return ex


def explain_cedar(result, source, target, lag=None):
    """See :meth:`CedarResult.explain_edge`."""
    names = list(result.var_names)
    i = _resolve(names, source, "source")
    j = _resolve(names, target, "target")
    lags = [lg for lg in range(result.max_lag + 1) if not (i == j and lg == 0)]
    arrays = _cedar_arrays(result)
    return _run(result, lag, lags, lambda lg: _cedar_one(result, i, j, lg, arrays))
