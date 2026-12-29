# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Accept causal-learn's own ``BackgroundKnowledge`` where CDNOTS takes one.

CDNOTS runs on the graph classes copied into :mod:`causalts._graph`. A
``BackgroundKnowledge`` a user built with causal-learn (or a subclass of it)
holds causal-learn ``GraphNode`` objects and checks ``isinstance`` against
causal-learn's ``Node``, so CDNOTS's nodes cannot be passed to it directly. It
is wrapped instead: each query is answered by the user's object, with the nodes
translated by name, so causal-learn's own rule logic still decides. A subclass
override is honoured when it decides from node names and the inherited
``BackgroundKnowledge`` state; the wrapper passes fresh causal-learn
``GraphNode`` objects carrying only the name, so an override that relies on node
identity, node type or other node attributes is not supported.
"""

from __future__ import annotations

import re
from importlib import metadata

from .BackgroundKnowledge import BackgroundKnowledge


def _is_causallearn_bk(obj) -> bool:
    return any(
        cls.__name__ == "BackgroundKnowledge"
        and cls.__module__.startswith("causallearn.")
        for cls in type(obj).__mro__
    )


class _CausalLearnKnowledge(BackgroundKnowledge):
    """A causal-learn ``BackgroundKnowledge`` behind this copy's interface.

    Rules added to the wrapper itself (CDNOTS adds required patterns to a copy
    of the knowledge) are combined with the wrapped object's: an edge is
    required or forbidden when either says so.
    """

    def __init__(self, inner):
        super().__init__()
        self._inner = inner
        self._nodes = {}

    def _cl(self, node):
        name = node.get_name()
        cl = self._nodes.get(name)
        if cl is None:
            from causallearn.graph.GraphNode import GraphNode

            cl = self._nodes[name] = GraphNode(name)
        return cl

    def is_forbidden(self, node1, node2) -> bool:
        return super().is_forbidden(node1, node2) or self._inner.is_forbidden(
            self._cl(node1), self._cl(node2)
        )

    def is_required(self, node1, node2) -> bool:
        return super().is_required(node1, node2) or self._inner.is_required(
            self._cl(node1), self._cl(node2)
        )


def _own_node(node, cache):
    """``node`` itself if it is ours (or not a node), else our ``GraphNode`` of
    the same name and node type (one object per name, from ``cache``)."""
    if not type(node).__module__.startswith("causallearn."):
        return node
    name = node.get_name()
    own = cache.get(name)
    if own is None:
        from .GraphNode import GraphNode
        from .NodeType import NodeType

        own = cache[name] = GraphNode(name)
        kind = getattr(node, "get_node_type", None)
        if kind is not None:
            own.set_node_type(NodeType[kind().name])
    return own


def own_nodes(bk):
    """Replace causal-learn ``GraphNode`` objects in ``bk``'s node rules and
    tiers by ours, in place; returns ``bk``.

    Our nodes never equal causal-learn's in the set and dict lookups those rules
    use (the stored element's ``__eq__`` decides), so a rule holding a
    causal-learn node would be ignored. Knowledge pickled by causalts 0.29.0 or
    earlier, whose ``ExactPairKnowledge`` extended causal-learn's class, holds
    such nodes: :meth:`BackgroundKnowledge.__setstate__` calls this on load.
    """
    d = getattr(bk, "__dict__", {})
    cache = {}
    for attr in ("forbidden_rules_specs", "required_rules_specs"):
        specs = d.get(attr)
        if specs and any(
            _own_node(a, cache) is not a or _own_node(b, cache) is not b
            for a, b in specs
        ):
            setattr(
                bk,
                attr,
                type(specs)(
                    (_own_node(a, cache), _own_node(b, cache)) for a, b in specs
                ),
            )
    tiers = d.get("tier_map")
    if tiers:
        for t, nodes in list(tiers.items()):
            if any(_own_node(x, cache) is not x for x in nodes):
                tiers[t] = type(nodes)(_own_node(x, cache) for x in nodes)
    values = d.get("tier_value_map")
    if values and any(_own_node(x, cache) is not x for x in values):
        bk.tier_value_map = type(values)(
            (_own_node(x, cache), t) for x, t in values.items()
        )
    return bk


def _named_nodes(bk) -> set:
    """Names of the nodes a causal-learn ``BackgroundKnowledge`` refers to
    directly (node rules and tiers; pattern rules are regexes and are skipped)."""
    names = set()
    for attr in ("forbidden_rules_specs", "required_rules_specs"):
        for pair in getattr(bk, attr, ()) or ():
            names.update(n.get_name() for n in pair)
    for nodes in (getattr(bk, "tier_map", {}) or {}).values():
        names.update(n.get_name() for n in nodes)
    return names


def as_background_knowledge(bk, node_names=None):
    """``bk`` as a :class:`causalts._graph.BackgroundKnowledge.BackgroundKnowledge`.

    None and our own objects pass through (the same object; causal-learn nodes
    in our object's node rules or tiers are replaced by ours, see
    :func:`own_nodes`). A
    causal-learn ``BackgroundKnowledge``, or an object of a subclass of it, is
    wrapped (see :class:`_CausalLearnKnowledge`). Anything else passes through
    for the caller's own checks.

    With ``node_names`` (the algorithm's node names), a wrapped object that
    names a node outside them raises ``ValueError``: CDNOTS numbers its window
    nodes ``X0, X1, ...`` while causal-learn's own graphs start at ``X1``, and
    knowledge built on the latter would otherwise constrain the wrong nodes.
    This is a range check only: names are applied exactly as written, so
    one-based knowledge that stays inside the window (``X1 -> X2`` with three
    nodes) is accepted and not renumbered, and regex pattern rules are not
    checked.
    """
    if isinstance(bk, BackgroundKnowledge):
        return own_nodes(bk)
    if bk is None or not _is_causallearn_bk(bk):
        return bk
    if node_names is not None:
        unknown = sorted(_named_nodes(bk) - set(node_names))
        if unknown:
            raise ValueError(
                f"background_knowledge names nodes this graph does not have: "
                f"{unknown} (its nodes are X0 .. X{len(node_names) - 1}). CDNOTS "
                "numbers the window nodes from X0, not X1 as causal-learn's own "
                "graphs do; build the knowledge with make_background_knowledge() "
                "or the knowledge= argument, or rename the nodes."
            )
    return _CausalLearnKnowledge(bk)


#: Oldest causal-learn the integrations support (the ``causal-learn`` extra's pin).
MIN_CAUSALLEARN = "0.1.4.8"


def _release(version: str) -> tuple:
    """The leading numeric release parts of ``version``: "0.1.4.9rc1" ->
    (0, 1, 4, 9)."""
    parts = []
    for part in version.split("."):
        digits = re.match(r"\d+", part)
        if digits is None:
            break
        parts.append(int(digits.group()))
        if digits.end() < len(part):
            break
    return tuple(parts)


def require_causallearn(feature: str) -> None:
    """Raise a clear ImportError when causal-learn, which ``feature`` wraps, is
    not installed, cannot be imported, or is older than ``MIN_CAUSALLEARN`` (it
    is optional: ``pip install "causalts[causal-learn]"``)."""
    install = (
        'pip install "causalts[causal-learn]" (or "causalts[recommended]" '
        "for the common integrations)"
    )
    try:
        import causallearn  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            f"{feature} needs causal-learn, which is not installed or cannot be "
            f"imported ({exc}). Install it with: {install}"
        ) from exc
    try:
        installed = metadata.version("causal-learn")
    except metadata.PackageNotFoundError:
        return  # importable without distribution metadata (a source checkout)
    if _release(installed) < _release(MIN_CAUSALLEARN):
        raise ImportError(
            f"{feature} needs causal-learn {MIN_CAUSALLEARN} or newer; "
            f"{installed} is installed. Upgrade it with: "
            'pip install -U "causalts[causal-learn]"'
        )


def to_causallearn_graph(G):
    """A causal-learn graph with the same nodes, node types and edges (needs
    causal-learn). Only nodes (name and type), edges and endpoints are
    converted: node attributes, graph attributes, edge properties, the
    pattern / PAG flags and triple annotations are not (causal-ts sets none of
    them on the graphs it returns).

    The copied enums compare equal to causal-learn's only one way (see
    ``Endpoint.__eq__``), and the copied nodes only to their own class (the
    listed public query and mutation methods of ``GeneralGraph`` resolve
    causal-learn nodes by name); causal-learn code that
    compares the other way, checks ``isinstance`` against its own classes or
    uses ``is`` needs its objects.
    """
    require_causallearn("to_causallearn_graph")
    from causallearn.graph.Edge import Edge as CLEdge
    from causallearn.graph.Endpoint import Endpoint as CLEndpoint
    from causallearn.graph.GeneralGraph import GeneralGraph as CLGeneralGraph
    from causallearn.graph.GraphNode import GraphNode as CLGraphNode
    from causallearn.graph.NodeType import NodeType as CLNodeType

    nodes = {}
    for node in G.get_nodes():
        new = CLGraphNode(node.get_name())
        new.set_node_type(CLNodeType[node.get_node_type().name])
        nodes[node.get_name()] = new
    out = CLGeneralGraph(list(nodes.values()))
    for e in G.get_graph_edges():
        a, b = nodes[e.get_node1().get_name()], nodes[e.get_node2().get_name()]
        e1, e2 = CLEndpoint[e.get_endpoint1().name], CLEndpoint[e.get_endpoint2().name]
        # add_edge refuses some endpoint orders (e.g. CIRCLE-TAIL) by returning
        # False; the same edge read from its other end is accepted
        if out.add_edge(CLEdge(a, b, e1, e2)) is False and (
            out.add_edge(CLEdge(b, a, e2, e1)) is False
        ):
            raise ValueError(f"causal-learn refused the edge {e}")
    return out
