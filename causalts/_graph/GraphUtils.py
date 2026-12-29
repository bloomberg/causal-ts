"""
Copied from causal-learn 0.1.4.9 (``causallearn/utils/GraphUtils.py``) so CDNOTS does
not need causal-learn installed; trimmed to what causalts uses.
Original License: MIT License (see NOTICE).
"""

# SPDX-License-Identifier: MIT

#!/usr/bin/env python3
from __future__ import annotations

from collections import deque
from typing import Deque, List, Tuple

from causalts._graph.Edge import Edge
from causalts._graph.Edges import Edges
from causalts._graph.Endpoint import Endpoint
from causalts._graph.Graph import Graph
from causalts._graph.Node import Node
from causalts._graph.NodeType import NodeType


class GraphUtils:

    def __init__(self):
        pass

    # Returns true if node1 is d-connected to node2 on the set of nodes z.
    ### CURRENTLY THIS DOES NOT IMPLEMENT UNDERLINE TRIPLE EXCEPTIONS ###
    def is_dconnected_to(self, node1: Node, node2: Node, z: List[Node], graph: Graph):
        if node1 == node2:
            return True

        edgenode_deque = deque([])

        for edge in graph.get_node_edges(node1):
            if edge.get_distal_node(node1) == node2:
                return True
            edgenode_deque.append((edge, node1))

        while len(edgenode_deque) > 0:
            edge, node_a = edgenode_deque.pop()
            node_b = edge.get_distal_node(node_a)

            for edge2 in graph.get_node_edges(node_b):
                node_c = edge2.get_distal_node(node_b)

                if node_c == node_a:
                    continue

                if self.reachable(edge, edge2, node_a, z, graph):
                    if node_c == node2:
                        return True
                    else:
                        edgenode_deque.append((edge2, node_b))

        return False

    def edge_string(self, edge: Edge) -> str:
        node1 = edge.get_node1()
        node2 = edge.get_node2()

        endpoint1 = edge.get_endpoint1()
        endpoint2 = edge.get_endpoint2()

        edge_string = node1.get_name() + " "

        if endpoint1 == Endpoint.TAIL:
            edge_string = edge_string + "-"
        else:
            if endpoint1 == Endpoint.ARROW:
                edge_string = edge_string + "<"
            else:
                edge_string = edge_string + "o"

        edge_string = edge_string + "-"

        if endpoint2 == Endpoint.TAIL:
            edge_string = edge_string + "-"
        else:
            if endpoint2 == Endpoint.ARROW:
                edge_string = edge_string + ">"
            else:
                edge_string = edge_string + "o"

        edge_string = edge_string + " " + node2.get_name()
        return edge_string

    def graph_string(self, graph: Graph) -> str:
        nodes = graph.get_nodes()
        edges = graph.get_graph_edges()

        # nodes.sort()
        # edges.sort()

        graph_string = "Graph Nodes:\n"

        for i in range(len(nodes) - 1):
            node = nodes[i]
            graph_string = graph_string + node.get_name() + ";"

        if len(nodes) > 0:
            graph_string = graph_string + nodes[-1].get_name()

        graph_string = graph_string + "\n\nGraph Edges:\n"

        count = 0
        for edge in edges:
            count = count + 1
            graph_string = graph_string + str(count) + ". " + str(edge) + "\n"

        return graph_string

    # Helper method. Determines if two edges do or do not form a block for d-separation, conditional on a set of nodes z
    # starting from a node a
    def reachable(
        self, edge1: Edge, edge2: Edge, node_a: Node, z: List[Node], graph: Graph
    ) -> bool:
        node_b = edge1.get_distal_node(node_a)

        collider = (
            str(edge1.get_proximal_endpoint(node_b)) == "ARROW"
            and str(edge2.get_proximal_endpoint(node_b)) == "ARROW"
        )

        if (not collider) and not (node_b in z):
            return True

        ancestor = self.is_ancestor(node_b, z, graph)

        return collider and ancestor

    # Helper method. Determines if a given node is an ancestor of any node in a set of nodes z.
    def is_ancestor(self, node: Node, z: List[Node], graph: Graph) -> bool:
        if node in z:
            return True

        nodedeque = deque([])

        for node_z in z:
            nodedeque.append(node_z)

        while len(nodedeque) > 0:
            node_t = nodedeque.pop()
            if node_t == node:
                return True

            for node_c in graph.get_parents(node_t):
                if node_c not in nodedeque:
                    nodedeque.append(node_c)
        return False

    def get_sepset(self, x: Node, y: Node, graph: Graph) -> List[Node] | None:
        sepset = self.get_sepset_visit(x, y, graph)
        if sepset is None:
            sepset = self.get_sepset_visit(y, x, graph)

        return sepset

    def get_sepset_visit(self, x: Node, y: Node, graph: Graph) -> List[Node] | None:
        if x == y:
            return None

        z: List[Node] = []

        while True:
            _z = z.copy()
            path: List[Node] = [x]
            colliders = []

            for b in graph.get_adjacent_nodes(x):
                if self.sepset_path_found(x, b, y, path, z, graph, colliders):
                    return None

            z.sort()
            _z.sort()
            if z == _z:
                break

        return z

    def sepset_path_found(
        self,
        a: Node,
        b: Node,
        y: Node,
        path: List[Node],
        z: List[Node],
        graph: Graph,
        colliders: List[Tuple[Node, Node, Node]],
    ) -> bool:
        if b == y:
            return True

        if b in path:
            return False

        path.append(b)

        if b.get_node_type == NodeType.LATENT or b in z:
            pass_nodes = self.get_pass_nodes(a, b, z, graph, None)

            for c in pass_nodes:
                if self.sepset_path_found(b, c, y, path, z, graph, colliders):
                    path.remove(b)
                    return True

            path.remove(b)
            return False
        else:
            found1 = False
            colliders1 = []
            pass_nodes1 = self.get_pass_nodes(a, b, z, graph, colliders1)

            for c in pass_nodes1:
                if self.sepset_path_found(b, c, y, path, z, graph, colliders1):
                    found1 = True
                    break

            if not found1:
                path.remove(b)
                colliders.extend(colliders1)
                return False

            z.append(b)
            found2 = False
            colliders2: List[Tuple[Node, Node, Node]] = []
            pass_nodes2 = self.get_pass_nodes(a, b, z, graph, None)

            for c in pass_nodes2:
                if self.sepset_path_found(b, c, y, path, z, graph, colliders2):
                    found2 = True
                    break

            if not found2:
                path.remove(b)
                colliders.extend(colliders2)
                return False

            z.remove(b)
            path.remove(b)
            return True

    def get_pass_nodes(
        self,
        a: Node,
        b: Node,
        z: List[Node],
        graph: Graph,
        colliders: List[Tuple[Node, Node, Node]] | None,
    ) -> List[Node]:
        pass_nodes: List[Node] = []

        for c in graph.get_adjacent_nodes(b):
            if c == a:
                continue

            if self.node_reachable(a, b, c, z, graph, colliders):
                pass_nodes.append(c)

        return pass_nodes

    def node_reachable(
        self,
        a: Node,
        b: Node,
        c: Node,
        z: List[Node],
        graph: Graph,
        colliders: List[Tuple[Node, Node, Node]] | None,
    ) -> bool:
        collider = graph.is_def_collider(a, b, c)

        if not collider and not (b in z):
            return True

        ancestor = self.is_ancestor(b, z, graph)

        collider_reachable = collider and ancestor

        if colliders is not None and collider and not ancestor:
            colliders.append((a, b, c))

        return collider_reachable

    # Returns a tiered ordering of variables in an acyclic graph. THIS ALGORITHM IS NOT ALWAYS CORRECT.
    def get_causal_order(self, graph: Graph) -> List[Node]:
        if graph.exists_directed_cycle():
            raise ValueError("Graph must be acyclic.")

        found: List[Node] = []
        not_found: List[Node] = graph.get_nodes()
        sub_not_found: List[Node] = []

        for node in not_found:
            if node.get_node_type() == NodeType.ERROR:
                sub_not_found.append(node)

        not_found = [e for e in not_found if e not in sub_not_found]

        all_nodes = not_found.copy()

        while len(not_found) > 0:
            sub_not_found: List[Node] = []
            for node in not_found:
                # print(node)
                parents = graph.get_parents(node)
                sub_parents: List[Node] = []
                for node1 in parents:
                    if not (node1 in all_nodes):
                        sub_parents.append(node1)

                parents = [e for e in parents if e not in sub_parents]

                if all(node1 in found for node1 in parents):
                    found.append(node)
                    sub_not_found.append(node)

            not_found = [e for e in not_found if e not in sub_not_found]

        return found

    #    return [(pair[0].get_node1(), pair[0].get_node2(), pair[1].get_node2) for pair in permutations(graph.get_graph_edges(), 2)
    #            if pair[0].get_node2() == pair[1].get_node1() and pair[0].get_node1() != pair[1].get_node2() and graph.get_adjacency_matrix()[graph.get_node_map()[pair[0].get_node1()], graph.get_node_map()[pair[1].get_node2()]] == -1]

    #    return [(pair[0].get_node1(), pair[0].get_node2(), pair[1].get_node2) for pair in permutations(Adj, 3)
    #            if pair[0].get_node2 == pair[1].get_node1() and pair[0].get_node1() != pair[1].get_node2() and (pair[0][0], pair[1][1]) in Adj]

    # return [(pair[0][0], pair[0][1], pair[1][1], pair[0][2]) for pair in permutations(self.findTriangles(), 2)
    #        if pair[0][0] == pair[1][0] and pair[0][2] == pair[1][2]
    #        and pair[0][1] < pair[1][1] and self.adjmat[pair[0][1], pair[1][1]] == -1]

    def exists_directed_path_from_to_breadth_first(
        self, node_from: Node, node_to: Node, G: Graph
    ) -> bool:
        Q: Deque[Node] = deque()
        V: List[Node] = [node_from]
        Q.append(node_from)

        while len(Q) > 0:
            t = Q.pop()
            for u in G.get_adjacent_nodes(t):
                if G.is_parent_of(t, u) and G.is_parent_of(u, t):
                    return True

                edge = G.get_edge(t, u)
                edges = Edges()
                c = edges.traverse_directed(t, edge)

                if c is None:
                    continue
                if c == node_to:
                    return True
                if c in V:
                    continue

                V.append(c)
                Q.append(c)
