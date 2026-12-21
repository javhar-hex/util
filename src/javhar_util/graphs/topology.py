from __future__ import annotations

import dataclasses as dc
from collections import deque
from collections.abc import Hashable

from javhar_util.graphs.digraph import DiGraph
from javhar_util.immutables import ZVec


@dc.dataclass(frozen=True)
class Topology[Node: Hashable]:
    """
    What the structure of a DiGraph allows: whether it is acyclic and, if so, one
    topological sort of its nodes, an ordering in which every node comes before all the
    nodes it has an edge to.

    Both answers come from one computation, so ask for whichever you need, or both. A
    digraph has a topological sort iff it is acyclic, and then usually has many. This
    holds one of them, and `of` makes no promise about which: calls on the same digraph
    may return different sorts. Once created, a Topology never changes.

    If the digraph is cyclic there is no sort: `is_dag` is False and `order` raises a
    GraphIsCyclicError.
    """

    _topo_sort: ZVec[Node] | None

    @classmethod
    def of(cls, digraph: DiGraph[Node]) -> Topology[Node]:
        """An arbitrary topological sort of the digraph, if it is acyclic."""
        # Not graphlib.TopologicalSorter: it measured about 2x slower here (3000 nodes,
        # 15000 edges), and it would need the edges reversed first.
        indegrees = _indegrees(digraph)
        q = deque([node for node, degree in indegrees.items() if degree == 0])
        order: list[Node] = []
        while q:
            u = q.popleft()
            order.append(u)
            for v in digraph.neighbours(u):
                indegrees[v] -= 1
                if indegrees[v] == 0:
                    q.append(v)

        if len(order) != len(indegrees):
            return Topology(_topo_sort=None)
        else:
            return Topology(_topo_sort=ZVec(order))

    def __str__(self) -> str:
        msg = f"order={self._topo_sort}" if self.is_dag else "none; cyclic graph"
        return f"Topology({msg})"

    @property
    def is_dag(self) -> bool:
        """
        Return True iff the digraph is acyclic, which is iff a topological ordering
        exists.
        """
        return self._topo_sort is not None

    @property
    def order(self) -> ZVec[Node]:
        """
        Return a topological ordering. Raise a GraphIsCyclicError if none exists.
        """
        if self._topo_sort is None:
            raise GraphIsCyclicError("digraph is cyclic, no topological order exists")
        return self._topo_sort


def _indegrees[Node: Hashable](digraph: DiGraph[Node]) -> dict[Node, int]:
    indegrees: dict[Node, int] = {node: 0 for node in digraph.nodes}
    for node in digraph.nodes:
        for neighbour in digraph.neighbours(node):
            indegrees[neighbour] += 1
    return indegrees


class GraphIsCyclicError(ValueError):
    """Raised when an operation needs an acyclic graph but the graph has a cycle."""
