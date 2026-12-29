"""
The connected components of a digraph, as sets of nodes.
"""

from collections.abc import Hashable
from typing import Literal

from javhar_util.graphs.digraph import DiGraph
from javhar_util.immutables import ZSet

try:
    import numpy as np
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
except ModuleNotFoundError as exc:
    if exc.name not in ("numpy", "scipy"):
        raise
    raise ImportError("Install javhar-util[graphs] to use this module.") from exc


def strong_components[Node: Hashable](digraph: DiGraph[Node]) -> ZSet[ZSet[Node]]:
    """
    The strongly connected components: maximal sets of nodes that can each reach every
    other node of the set by following edges.
    """
    return _components(digraph, "strong")


def weak_components[Node: Hashable](digraph: DiGraph[Node]) -> ZSet[ZSet[Node]]:
    """
    The weakly connected components: maximal sets of nodes that are connected when
    edge directions are ignored. A node without edges is a component on its own.
    """
    return _components(digraph, "weak")


def _components[Node: Hashable](
    digraph: DiGraph[Node], connection: Literal["strong", "weak"]
) -> ZSet[ZSet[Node]]:
    nodes = list(digraph.nodes)
    index = {node: idx for idx, node in enumerate(nodes)}
    edges = [(index[n], index[m]) for n in nodes for m in digraph.neighbours(n)]
    sources = [source for source, _ in edges]
    sinks = [sink for _, sink in edges]
    adjacency = csr_matrix(
        (np.ones(len(edges), dtype=np.int8), (sources, sinks)),
        shape=(len(nodes), len(nodes)),
    )
    _, labels = connected_components(adjacency, directed=True, connection=connection)
    by_label: dict[int, list[Node]] = {}
    for node, label in zip(nodes, labels, strict=True):
        by_label.setdefault(int(label), []).append(node)
    return ZSet(ZSet(members) for members in by_label.values())
