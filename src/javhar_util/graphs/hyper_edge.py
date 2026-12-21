from __future__ import annotations

import dataclasses as dc
from collections.abc import Hashable, Iterable, Iterator

from javhar_util.immutables import ZSet


@dc.dataclass(frozen=True)
class HyperEdge[Node: Hashable]:
    """
    A simple immutable hyper-edge: a set of nodes.
    """

    nodes: ZSet[Node]

    @classmethod
    def of(cls, nodes: Iterable[Node]) -> HyperEdge[Node]:
        return cls(ZSet(nodes))

    def __str__(self) -> str:
        # Sorted by str(), not by the nodes themselves: they need not be orderable.
        ordered_nodes: list[Node] = sorted(self.nodes, key=str)
        return "{" + ", ".join(str(node) for node in ordered_nodes) + "}"

    def __len__(self) -> int:
        return len(self.nodes)

    def __iter__(self) -> Iterator[Node]:
        return iter(self.nodes)
