import dataclasses as dc
from collections.abc import Iterator

import pytest

from javhar_util.graphs.hyper_edge import HyperEdge


def test_of_removes_duplicates() -> None:
    assert len(HyperEdge[int].of([1, 2, 2, 3])) == 3


def test_iteration_yields_every_node_once() -> None:
    edge = HyperEdge[int].of([1, 2, 2, 3])
    assert sorted(edge) == [1, 2, 3]


def test_of_accepts_any_iterable() -> None:
    generator: Iterator[int] = (i for i in range(3))
    assert set(HyperEdge[int].of(generator)) == {0, 1, 2}
    assert set(HyperEdge[int].of((0, 0, 1))) == {0, 1}


def test_empty_edge() -> None:
    edge = HyperEdge[int].of([])
    assert len(edge) == 0
    assert list(edge) == []
    assert str(edge) == "{}"


def test_equality_ignores_input_order() -> None:
    assert HyperEdge[int].of([1, 2, 3]) == HyperEdge[int].of([3, 2, 1])


def test_different_nodes_are_not_equal() -> None:
    assert HyperEdge[int].of([1, 2]) != HyperEdge[int].of([1, 3])


def test_equal_edges_hash_equal() -> None:
    edges = {HyperEdge[int].of([1, 2, 3]), HyperEdge[int].of([3, 2, 1])}
    assert len(edges) == 1


def test_edge_is_immutable() -> None:
    edge = HyperEdge[int].of([1, 2])
    with pytest.raises(dc.FrozenInstanceError):
        edge.nodes = edge.nodes  # type: ignore[misc]  # deliberate: proves the field is frozen


def test_str_sorts_the_nodes() -> None:
    assert str(HyperEdge[str].of(["b", "a", "c"])) == "{a, b, c}"


def test_str_sorts_by_string_form_not_by_value() -> None:
    assert str(HyperEdge[int].of([10, 2, 1])) == "{1, 10, 2}"


def test_str_does_not_need_orderable_nodes() -> None:
    @dc.dataclass(frozen=True)
    class Unorderable:
        name: str

        def __str__(self) -> str:
            return self.name

    edge = HyperEdge[Unorderable].of(
        [Unorderable("gamma"), Unorderable("alpha"), Unorderable("beta")]
    )
    assert str(edge) == "{alpha, beta, gamma}"
