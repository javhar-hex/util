import pytest

from javhar_util.graphs.digraph import DiGraph, DiGraphBuilder, NodeNotFoundError
from javhar_util.immutables import ZMap, ZSet


def test_empty_graph() -> None:
    digraph = DiGraphBuilder[str]().build()
    assert list(digraph.nodes) == []


def test_multiple_nodes_and_edges() -> None:
    edges: dict[str, list[str]] = {
        "a": ["b", "c"],
        "b": ["a", "d"],
        "c": ["z"],
        "d": [],
    }

    builder = DiGraphBuilder[str]()
    for node, neighbours in edges.items():
        for neighbour in neighbours:
            builder.add_edge(node, neighbour)
    digraph = builder.build()

    assert set(digraph.nodes) == {"a", "b", "c", "d", "z"}
    assert set(digraph.neighbours("a")) == {"b", "c"}
    assert set(digraph.neighbours("b")) == {"a", "d"}
    assert set(digraph.neighbours("c")) == {"z"}
    assert list(digraph.neighbours("d")) == []
    assert list(digraph.neighbours("z")) == []


def test_isolated_nodes() -> None:
    builder = DiGraphBuilder[str]()
    builder.add_edge("a", "b")
    builder.add_node("c")
    builder.add_node("a")
    builder.add_node("b")
    digraph = builder.build()

    assert set(digraph.nodes) == {"a", "b", "c"}
    assert set(digraph.neighbours("a")) == {"b"}
    assert list(digraph.neighbours("b")) == []
    assert list(digraph.neighbours("c")) == []


def test_neighbours_nonexistent_node() -> None:
    digraph = DiGraphBuilder[int]().add_edge(0, 1).build()
    with pytest.raises(NodeNotFoundError):
        digraph.neighbours(9)


def test_has_node() -> None:
    digraph = DiGraphBuilder[int]().add_edge(0, 1).build()
    assert digraph.has_node(0)
    assert digraph.has_node(1)
    assert not digraph.has_node(9)


def test_immutability() -> None:
    builder = DiGraphBuilder[int]().add_edge(0, 1)
    digraph = builder.build()
    builder.add_edge(2, 3)
    assert digraph.has_node(0)
    assert digraph.has_node(1)
    assert not digraph.has_node(2)
    assert not digraph.has_node(3)


def test_nodes_and_neighbours_are_sets() -> None:
    digraph = DiGraphBuilder[str]().add_edge("a", "b").add_edge("a", "c").build()
    assert digraph.nodes == ZSet(["a", "b", "c"])
    assert digraph.neighbours("a") == ZSet(["b", "c"])
    assert digraph.neighbours("b") == ZSet([])


def test_nodes_and_neighbours_are_the_same_object_on_every_call() -> None:
    digraph = DiGraphBuilder[str]().add_edge("a", "b").build()
    assert digraph.nodes is digraph.nodes
    assert digraph.neighbours("a") is digraph.neighbours("a")


def test_equality_and_hash_ignore_the_order_edges_were_added() -> None:
    first = DiGraphBuilder[str]().add_edge("a", "b").add_edge("a", "c").build()
    second = DiGraphBuilder[str]().add_edge("a", "c").add_edge("a", "b").build()
    assert first == second
    assert hash(first) == hash(second)


def test_graphs_with_different_edges_are_unequal() -> None:
    first = DiGraphBuilder[str]().add_edge("a", "b").build()
    second = DiGraphBuilder[str]().add_edge("b", "a").build()
    assert first != second


def test_empty_edges_are_valid() -> None:
    assert list(DiGraph[str](ZMap({})).nodes) == []


def test_self_loop_is_valid() -> None:
    digraph = DiGraphBuilder[str]().add_edge("a", "a").build()
    assert digraph.neighbours("a") == ZSet(["a"])


def test_neighbour_that_is_not_a_node_is_rejected() -> None:
    with pytest.raises(ValueError, match="not a node"):
        DiGraph[str](ZMap({"a": ZSet(["b"])}))


def test_node_not_found_message_is_not_quoted() -> None:
    digraph = DiGraphBuilder[int]().add_edge(0, 1).build()
    with pytest.raises(NodeNotFoundError) as excinfo:
        digraph.neighbours(9)
    assert str(excinfo.value) == "Node 9 not in DiGraph."


def test_node_not_found_is_still_a_key_error() -> None:
    digraph = DiGraphBuilder[int]().add_edge(0, 1).build()
    with pytest.raises(KeyError):
        digraph.neighbours(9)


def test_str_lists_nodes_and_neighbours_in_sorted_order() -> None:
    digraph = (
        DiGraphBuilder[str]()
        .add_edge("b", "z")
        .add_edge("b", "a")
        .add_edge("a", "b")
        .add_node("c")
        .build()
    )
    expected = "DiGraph(a -> {'b'}, b -> {'a', 'z'}, c -> ∅, z -> ∅)"
    assert str(digraph) == expected


def test_str_of_empty_graph() -> None:
    assert str(DiGraphBuilder[str]().build()) == "DiGraph()"


def test_adding_the_same_edge_twice_changes_nothing() -> None:
    once = DiGraphBuilder[str]().add_edge("a", "b").build()
    twice = DiGraphBuilder[str]().add_edge("a", "b").add_edge("a", "b").build()
    assert once == twice
    assert len(twice.neighbours("a")) == 1


def _abc_cycle_plus_d() -> DiGraph[str]:
    builder = DiGraphBuilder[str]()
    builder.add_edge("a", "b").add_edge("b", "c").add_edge("c", "a")
    return builder.add_edge("c", "d").build()


def test_subgraph_keeps_only_edges_between_kept_nodes() -> None:
    subgraph = _abc_cycle_plus_d().subgraph(["a", "c", "d"])
    assert set(subgraph.nodes) == {"a", "c", "d"}
    assert set(subgraph.neighbours("a")) == set()
    assert set(subgraph.neighbours("c")) == {"a", "d"}


def test_subgraph_rejects_unknown_node() -> None:
    with pytest.raises(NodeNotFoundError):
        _abc_cycle_plus_d().subgraph(["a", "x"])
