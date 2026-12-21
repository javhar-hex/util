from __future__ import annotations

import dataclasses as dc
from collections.abc import Hashable, Iterable
from functools import cached_property
from typing import Self

from javhar_util.immutables import ZMap, ZSet


@dc.dataclass(frozen=True)
class DiGraph[Node: Hashable]:
    """
    Immutable directed graph.

    To ensure construction in a consistent state, use `DiGraphBuilder`.
    """

    edges: ZMap[Node, ZSet[Node]]

    def __post_init__(self) -> None:
        for node, neighbours in self.edges.items():
            for neighbour in neighbours:
                if neighbour not in self.edges:
                    raise ValueError(
                        f"{neighbour!r}, a neighbour of {node!r}, is not a node"
                    )

    def __str__(self) -> str:
        entries = sorted(self.edges.items(), key=lambda entry: str(entry[0]))
        tokens = [f"{node} -> {_nodes_str(neighbours)}" for node, neighbours in entries]
        return f"DiGraph({', '.join(tokens)})"

    def has_node(self, node: Node) -> bool:
        """
        True iff the node is in the digraph, either as the source or as the sink of an
        edge.
        """
        return node in self.edges

    @cached_property
    def nodes(self) -> ZSet[Node]:
        """
        All nodes in the digraph. The set has no particular order.
        """
        return ZSet(self.edges)

    def neighbours(self, node: Node) -> ZSet[Node]:
        """
        The nodes directly connected to `node`, in no particular order. Raise
        `NodeNotFoundError` if `node` does not exist in the digraph.
        """
        try:
            return self.edges[node]
        except KeyError as _:
            raise NodeNotFoundError(f"Node {node!r} not in DiGraph.") from None

    def subgraph(self, nodes: Iterable[Node]) -> DiGraph[Node]:
        """
        The subgraph induced by `nodes`: those nodes, and the edges between them.
        Raise `NodeNotFoundError` if any of them does not exist in the digraph.
        """
        kept = ZSet(nodes)
        return DiGraph(ZMap({node: self.neighbours(node) & kept for node in kept}))


class DiGraphBuilder[Node: Hashable]:
    """
    Builder for `DiGraph` objects.
    """

    def __init__(self) -> None:
        self._edges: dict[Node, set[Node]] = {}

    def add_edge(self, source: Node, sink: Node) -> Self:
        for node in source, sink:
            self.add_node(node)
        self._edges[source].add(sink)
        return self

    def add_node(self, node: Node) -> Self:
        """
        Add `node` if it is not already present. Do not add any edges.
        """
        if node not in self._edges:
            self._edges[node] = set()
        return self

    def build(self) -> DiGraph[Node]:
        edges_map = ZMap(
            {node: ZSet(neighbours) for node, neighbours in self._edges.items()}
        )
        return DiGraph(edges_map)


class NodeNotFoundError(KeyError):
    """Raised when a node is not present in the graph."""

    def __str__(self) -> str:
        # KeyError.__str__ would wrap the message in quotes.
        return Exception.__str__(self)


def _nodes_str[Node: Hashable](nodes: Iterable[Node]) -> str:
    ordered = sorted(nodes, key=str)
    return "{" + ", ".join(repr(node) for node in ordered) + "}" if ordered else "∅"
