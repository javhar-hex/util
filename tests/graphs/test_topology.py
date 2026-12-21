from collections.abc import Sequence

import pytest

from javhar_util.graphs.digraph import DiGraph, DiGraphBuilder
from javhar_util.graphs.topology import GraphIsCyclicError, Topology
from javhar_util.immutables import ZVec


def test_toposort_on_acyclic_graph() -> None:
    # a -> b -> c
    digraph = make_digraph([("a", "b"), ("b", "c")])
    toposort = Topology[str](digraph)
    assert toposort.is_dag
    assert_valid_sort(toposort, digraph)


def test_toposort_on_cyclic_graph() -> None:
    # a -> b -> c -> a (cycle)
    digraph = make_digraph([("a", "b"), ("b", "c"), ("c", "a")])
    toposort = Topology[str](digraph)
    assert not toposort.is_dag
    with pytest.raises(GraphIsCyclicError):
        _ = toposort.order


def test_toposort_on_graph_with_a_cycle_and_a_tail() -> None:
    # a -> b -> c -> b (cycle), c -> d (tail hanging off the cycle)
    digraph = make_digraph([("a", "b"), ("b", "c"), ("c", "b"), ("c", "d")])
    toposort = Topology[str](digraph)
    assert not toposort.is_dag


def test_toposort_on_disconnected_graph() -> None:
    # a -> b, c (disconnected)
    builder = DiGraphBuilder[str]()
    digraph = builder.add_edge("a", "b").add_node("c").build()
    toposort = Topology[str](digraph)
    assert toposort.is_dag
    assert_valid_sort(toposort, digraph)


def test_toposort_on_isolated_nodes() -> None:
    builder = DiGraphBuilder[int]()
    for node in range(10):
        builder.add_node(node)
    digraph = builder.build()
    assert_valid_sort(Topology[int](digraph), digraph)


def test_toposort_on_empty_graph() -> None:
    digraph = DiGraphBuilder[str]().build()
    toposort = Topology[str](digraph)
    assert toposort.is_dag
    assert len(toposort.order) == 0


def test_toposort_on_multiple_edges() -> None:
    # a -> b, a -> c, b -> c
    digraph = make_digraph([("a", "b"), ("a", "c"), ("b", "c")])
    toposort = Topology[str](digraph)
    assert toposort.is_dag
    assert_valid_sort(toposort, digraph)


def test_toposort_on_self_loop() -> None:
    # a -> a (self-loop)
    digraph = make_digraph([("a", "a")])
    toposort = Topology[str](digraph)
    assert not toposort.is_dag
    with pytest.raises(GraphIsCyclicError):
        _ = toposort.order


def test_nontrivial_sparse_dag() -> None:
    # a -> b, b -> c, b -> d, c -> e, d -> e
    edges = [("a", "b"), ("b", "c"), ("b", "d"), ("c", "e"), ("d", "e")]
    digraph = make_digraph(edges)
    toposort = Topology[str](digraph)
    assert toposort.is_dag
    assert_valid_sort(toposort, digraph)


def test_nontrivial_dense_dag() -> None:
    # every node points to every later node of a, b, c, d, e except c -> d
    edges = [
        ("a", "b"),
        ("a", "c"),
        ("a", "d"),
        ("a", "e"),
        ("b", "c"),
        ("b", "d"),
        ("b", "e"),
        ("c", "e"),
        ("d", "e"),
    ]
    digraph = make_digraph(edges)
    toposort = Topology[str](digraph)
    assert toposort.is_dag
    assert_valid_sort(toposort, digraph)


def test_order_is_a_zvec_and_is_the_same_object_on_every_call() -> None:
    toposort = Topology[str](make_digraph([("a", "b")]))
    assert isinstance(toposort.order, ZVec)
    assert toposort.order is toposort.order


def test_topologies_of_equal_digraphs_are_equal() -> None:
    edges = [("a", "b"), ("a", "c")]
    assert Topology(make_digraph(edges)) == Topology(make_digraph(edges))


def test_str_of_a_sort_shows_its_order() -> None:
    toposort = Topology[str](make_digraph([("a", "b")]))
    assert str(toposort) == f"Topology(order={ZVec(['a', 'b'])})"


def test_str_of_a_cyclic_graph() -> None:
    toposort = Topology[str](make_digraph([("a", "a")]))
    assert str(toposort) == "Topology(none; cyclic graph)"


def make_digraph[Node](edges: Sequence[tuple[Node, Node]]) -> DiGraph[Node]:
    builder = DiGraphBuilder[Node]()
    for head, tail in edges:
        builder.add_edge(head, tail)
    return builder.build()


def assert_valid_sort[Node](topology: Topology[Node], digraph: DiGraph[Node]) -> None:
    order = list(topology.order)
    assert len(order) == len(digraph.nodes)
    assert set(order) == set(digraph.nodes)
    node_idx = {node: idx for idx, node in enumerate(order)}
    for head in digraph.nodes:
        for tail in digraph.neighbours(head):
            assert node_idx[head] < node_idx[tail]
