from __future__ import annotations

import dataclasses as dc
from collections.abc import Hashable, Iterator

from javhar_util.dtypes import bitmask
from javhar_util.graphs.digraph import DiGraph, DiGraphBuilder
from javhar_util.graphs.topology import GraphIsCyclicError, Topology


@dc.dataclass(frozen=True)
class TransitiveReduction[Node: Hashable]:
    """
    Transitive reduction of a digraph.

    If the digraph is acyclic, the transitive reduction is the unique smallest subgraph
    with the following equivalent properties:
    * The reduced graph has the same nodes and the same transitive closure as the
      original graph: there is a path between two nodes in the original graph iff there
      is one in the reduced graph.
    * The reduced graph is obtained by removing "superfluous edges", where an edge
      is superfluous if there is also an indirect path between the two nodes.

    If the digraph is cyclic, no transitive reduction exists and `of` raises a
    GraphIsCyclicError.

    In the course of computing the reduction, a topological sort of the digraph is
    created. The topological ordering is recorded in this object for convenience.
    """

    reduced_digraph: DiGraph[Node]
    topology: Topology[Node]

    @classmethod
    def of(cls, digraph: DiGraph[Node]) -> TransitiveReduction[Node]:
        topology = Topology[Node].of(digraph)
        if not topology.is_dag:
            raise GraphIsCyclicError("graph is cyclic, no transitive reduction exists")

        node_index: dict[Node, int] = {
            node: idx for idx, node in enumerate(topology.order)
        }

        node_descendants = _node_descendants(digraph, topology, node_index)

        builder = DiGraphBuilder[Node]()

        for node in topology.order:
            builder.add_node(node)
            for neighbour in _reduced_neighbours(
                digraph, node_index, node_descendants, node
            ):
                builder.add_edge(node, neighbour)

        return TransitiveReduction(reduced_digraph=builder.build(), topology=topology)

    def __str__(self) -> str:
        return (
            f"TransitiveReduction(reduced_digraph={self.reduced_digraph}, "
            f"{self.topology!s})"
        )


def _node_descendants[Node: Hashable](
    digraph: DiGraph[Node], topology: Topology[Node], node_index: dict[Node, int]
) -> dict[Node, int]:
    # Each node's descendants are a bitset held in a Python int: bit i is set iff the
    # node at position i of the topological order is reachable from it. That is n bits
    # per node, so memory is quadratic in the number of nodes.
    #
    # Raw ints through the bitmask module's functions, not BitMask objects (2.4x
    # slower: every `|` would build a new validated frozen object), and not numpy
    # packed bit-rows (2.5-3x slower, since int bit operations are already C-level and
    # numpy adds a call per node). The function calls cost under 10% over inlining.
    descendants: dict[Node, int] = {}
    for node in reversed(topology.order):
        reachable = 0
        for neighbour in digraph.neighbours(node):
            reachable |= bitmask.of_item(node_index[neighbour]) | descendants[neighbour]
        descendants[node] = reachable
    return descendants


def _reduced_neighbours[Node: Hashable](
    digraph: DiGraph[Node],
    node_index: dict[Node, int],
    node_descendants: dict[Node, int],
    node: Node,
) -> Iterator[Node]:
    # An edge node -> v is superfluous iff v is a descendant of another neighbour of
    # node. In a DAG v is not a descendant of itself, so v need not be excluded from
    # the union below.
    reachable_indirectly = 0
    for neighbour in digraph.neighbours(node):
        reachable_indirectly |= node_descendants[neighbour]

    for neighbour in digraph.neighbours(node):
        if not bitmask.contains(reachable_indirectly, node_index[neighbour]):
            yield neighbour
