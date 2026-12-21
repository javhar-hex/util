from collections.abc import Iterable

from javhar_util.graphs.components import strong_components, weak_components
from javhar_util.graphs.digraph import DiGraph, DiGraphBuilder
from javhar_util.immutables import ZSet


def _graph() -> DiGraph[str]:
    builder = DiGraphBuilder[str]()
    builder.add_edge("a", "b").add_edge("b", "a").add_edge("b", "c")
    builder.add_edge("x", "y")
    return builder.add_node("lonely").build()


def _sets(*groups: Iterable[str]) -> ZSet[ZSet[str]]:
    return ZSet(ZSet(group) for group in groups)


def test_strong_components() -> None:
    assert strong_components(_graph()) == _sets("ab", "c", "x", "y", ["lonely"])


def test_weak_components() -> None:
    assert weak_components(_graph()) == _sets("abc", "xy", ["lonely"])


def test_empty_graph_has_no_components() -> None:
    empty = DiGraphBuilder[str]().build()
    assert strong_components(empty) == ZSet[ZSet[str]]([])
    assert weak_components(empty) == ZSet[ZSet[str]]([])
