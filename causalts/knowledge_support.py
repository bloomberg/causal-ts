# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Which ``CausalKnowledge`` constraint kinds each algorithm enforces.

Cedar, CDNOTS / CDNOTS+, PCMCI / PCMCI+, LGES / TGES / GES, LPCMCI,
J-PCMCI+, GRACE, REAP, LASSO-VAR, Granger and VARLiNGAM call
:func:`check_supported` before running, so a constraint they cannot enforce
raises instead of being dropped.
RPCMCI rejects ``knowledge=`` outright; its row documents that. Unrecognised
kinds are unsupported too. A new constraint kind is unsupported everywhere
until an algorithm adds it to :data:`SUPPORTS`. The support table in ``docs/api/discovery.md`` is
generated from :data:`SUPPORTS` by :func:`support_table_markdown` (a test keeps
the two in step).
"""

from __future__ import annotations

from .cdnots.ancestral import (
    KIND_ANCESTOR,
    KIND_ANY_LAG,
    KIND_EDGE,
    KIND_LABELS,
    KIND_LAG_EDGE,
)

_EDGES = frozenset({KIND_EDGE, KIND_LAG_EDGE, KIND_ANY_LAG})

#: Constraint kinds each algorithm enforces.
SUPPORTS: dict[str, frozenset] = {
    "CDNOTS": _EDGES | {KIND_ANCESTOR},
    "CDNOTS+": _EDGES | {KIND_ANCESTOR},
    "Cedar": _EDGES,
    "PCMCI": _EDGES,
    "PCMCI+": _EDGES,
    "LGES / TGES / GES": _EDGES,
    "GRACE": frozenset({KIND_EDGE, KIND_LAG_EDGE}),
    "REAP": frozenset({KIND_EDGE, KIND_LAG_EDGE}),
    "LPCMCI": frozenset(),
    "J-PCMCI+": frozenset(),
    "RPCMCI": frozenset(),
    "LASSO-VAR": frozenset(),
    "Granger": frozenset(),
    "VARLiNGAM": frozenset(),
}

#: Docs table columns: header -> the algorithms it covers. A cell is "yes" or
#: "no" when they agree, else it names the ones that enforce the kind.
_DOC_COLUMNS = {
    "Cedar": ("Cedar",),
    "CDNOTS / CDNOTS+": ("CDNOTS", "CDNOTS+"),
    "PCMCI / PCMCI+": ("PCMCI", "PCMCI+"),
    "LGES / TGES / GES": ("LGES / TGES / GES",),
    "GRACE / REAP": ("GRACE", "REAP"),
    "LPCMCI / J-PCMCI+ / RPCMCI": ("LPCMCI", "J-PCMCI+", "RPCMCI"),
    "LASSO-VAR / Granger / VARLiNGAM": ("LASSO-VAR", "Granger", "VARLiNGAM"),
}

_KIND_ORDER = (KIND_LAG_EDGE, KIND_ANY_LAG, KIND_EDGE, KIND_ANCESTOR)
_DOC_ROWS = {
    KIND_LAG_EDGE: "`forbid_edge`, `require_edge` at fixed lags",
    KIND_ANY_LAG: '`require_edge(..., quantifier="any")` over a range',
    KIND_EDGE: "`add_forbidden_edge`, `add_required_edge` (deprecated)",
    KIND_ANCESTOR: "`require_ancestor`, `forbid_ancestor`",
}


def check_supported(knowledge, algorithm: str) -> None:
    """Raise ``NotImplementedError`` if ``knowledge`` holds a constraint kind
    ``algorithm`` does not enforce.

    ``knowledge`` is a ``CausalKnowledge`` or None (nothing to check); any
    other object raises ``TypeError``, a compiled ``ConstraintPlan`` with a
    pointer to the knowledge it came from. The message names the unsupported
    constraints and the algorithms that do enforce them.
    """
    if knowledge is None:
        return
    from .cdnots.ancestral import CausalKnowledge, ConstraintPlan

    if isinstance(knowledge, ConstraintPlan):
        raise TypeError(
            "knowledge= takes the CausalKnowledge, not a compiled ConstraintPlan "
            "(result.knowledge_plan): pass the knowledge object it was compiled "
            "from"
        )
    if not isinstance(knowledge, CausalKnowledge):
        raise TypeError(
            f"knowledge= must be a CausalKnowledge, got {type(knowledge).__name__}; "
            "raw backend formats go in background_knowledge= / link_assumptions="
        )
    unsupported = knowledge.kinds() - SUPPORTS[algorithm]
    if not unsupported:
        return
    # A kind missing from _KIND_ORDER / KIND_LABELS still raises (sorted last).
    order = {k: i for i, k in enumerate(_KIND_ORDER)}
    missing = sorted(unsupported, key=lambda k: (order.get(k, len(order)), k))
    alternatives = [
        name
        for name, kinds in SUPPORTS.items()
        if name != algorithm and set(missing) <= kinds
    ]
    labels = "; ".join(KIND_LABELS.get(k, k) for k in missing)
    hint = f"; use {', '.join(alternatives)}" if alternatives else ""
    raise NotImplementedError(
        f"{labels} {'is' if len(missing) == 1 else 'are'} not supported by "
        f"{algorithm}{hint}."
    )


def support_table_markdown() -> str:
    """The knowledge support table of ``docs/api/discovery.md``."""
    head = "| Constraint | " + " | ".join(_DOC_COLUMNS) + " |"
    sep = "|---" * (len(_DOC_COLUMNS) + 1) + "|"

    def cell(kind, algos):
        yes = [a for a in algos if kind in SUPPORTS[a]]
        if len(yes) == len(algos):
            return "yes"
        return ", ".join(yes) if yes else "no"

    rows = [
        f"| {_DOC_ROWS[k]} | "
        + " | ".join(cell(k, algos) for algos in _DOC_COLUMNS.values())
        + " |"
        for k in _KIND_ORDER
    ]
    return "\n".join([head, sep, *rows])
