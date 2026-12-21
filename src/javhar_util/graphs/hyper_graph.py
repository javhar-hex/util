from __future__ import annotations

import dataclasses as dc
from collections import Counter
from collections.abc import Hashable, Iterable, Iterator
from functools import cached_property

from javhar_util.graphs.hyper_edge import HyperEdge
from javhar_util.immutables import ZVec
from javhar_util.stats.arg_min_max import ArgMinMaxBuilder


@dc.dataclass(frozen=True)
class HyperGraph[Node: Hashable]:
    """
    Hypergraph, or equivalently, a family of subsets.

    The hyperedges (subsets) keep the order they were given in, and may repeat: a family
    can contain the same subset more than once.
    """

    hyperedges: ZVec[HyperEdge[Node]]

    @classmethod
    def of(cls, hyperedges: Iterable[Iterable[Node]]) -> HyperGraph[Node]:
        """Construct the hypergraph from a family of sets of nodes."""
        return HyperGraph[Node](ZVec(HyperEdge[Node].of(edge) for edge in hyperedges))

    def __str__(self) -> str:
        return "(" + ", ".join(str(edge) for edge in self.hyperedges) + ")"

    def __len__(self) -> int:
        return len(self.hyperedges)

    def __iter__(self) -> Iterator[HyperEdge[Node]]:
        return iter(self.hyperedges)

    @cached_property
    def medoid(self) -> HyperGraph[Node]:
        """
        A medoid, or median hyperedge (subset), is one that minimizes the total Hamming
        distance to all other hyperedges. There can be multiple such hyperedges.
        Together they form another hypergraph, in the order of this one and with any
        repeats kept. Return this hypergraph.
        """
        # Let F be the family of subsets, and U the universe of elements.
        # Let m = |F| be the number of subsets.
        # For i in U let w[i] be the number of subsets in F that contain i.
        # The number of subsets that do not contain i is m - w[i].
        # For S in F let w[S] be sum_{i in S} w[i].
        # The total Hamming distance of S to the other subsets is:
        # * items in S contribute sum_{i in S} (m - w[i]) = m |S| - w[S];
        # * items not in S contribute sum_{i notin S} w[i] = w[U] - w[S].
        # Total distance is m |S| + w[U] - 2 w[S].
        # The term w[U] is constant, so we minimize m |S| - 2 w[S].

        w = Counter(node for hyperedge in self.hyperedges for node in hyperedge)

        m = len(self)

        builder = ArgMinMaxBuilder[HyperEdge[Node], int]()
        for edge in self.hyperedges:
            score = m * len(edge) - 2 * sum(w[node] for node in edge)
            builder.add(edge, score)
        return HyperGraph(builder.build().argmin)
