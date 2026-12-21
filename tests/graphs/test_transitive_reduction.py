import random

import pytest

from javhar_util.graphs.digraph import DiGraph, DiGraphBuilder
from javhar_util.graphs.topology import GraphIsCyclicError
from javhar_util.graphs.transitive_reduction import TransitiveReduction


def test_dag() -> None:
    builder = DiGraphBuilder[str]()
    digraph = builder.add_edge("a", "b").add_edge("a", "c").add_edge("b", "c").build()
    tred = TransitiveReduction[str].of(digraph)
    assert set(tred.reduced_digraph.neighbours("a")) == {"b"}  # edge a->c is gone
    assert set(tred.reduced_digraph.neighbours("b")) == {"c"}
    assert set(tred.reduced_digraph.neighbours("c")) == set()


def test_big_dag() -> None:
    builder = DiGraphBuilder[str]()
    nodes = ("c", "a", "e", "d", "b")
    for idx, neighbour in enumerate(nodes):
        for node in nodes[:idx]:
            builder.add_edge(node, neighbour)
    digraph = builder.build()
    tred = TransitiveReduction[str].of(digraph)
    assert set(tred.reduced_digraph.neighbours("c")) == {"a"}
    assert set(tred.reduced_digraph.neighbours("a")) == {"e"}
    assert set(tred.reduced_digraph.neighbours("e")) == {"d"}
    assert set(tred.reduced_digraph.neighbours("d")) == {"b"}
    assert set(tred.reduced_digraph.neighbours("b")) == set()
    assert tuple(tred.topology.order) == nodes


def test_nontrivial_dag() -> None:
    builder = DiGraphBuilder[str]()
    builder.add_edge("a", "b").add_edge("a", "c").add_edge("a", "d").add_edge("a", "e")
    builder.add_edge("b", "c").add_edge("b", "d").add_edge("b", "e")
    builder.add_edge("c", "e").add_edge("d", "e")
    digraph = builder.build()
    tred = TransitiveReduction[str].of(digraph)
    assert set(tred.reduced_digraph.neighbours("a")) == {"b"}
    assert set(tred.reduced_digraph.neighbours("b")) == {"c", "d"}
    assert set(tred.reduced_digraph.neighbours("c")) == {"e"}
    assert set(tred.reduced_digraph.neighbours("d")) == {"e"}
    assert set(tred.reduced_digraph.neighbours("e")) == set()
    assert tuple(tred.topology.order) in [
        ("a", "b", "c", "d", "e"),
        ("a", "b", "d", "c", "e"),
    ]


def test_cyclic_graph() -> None:
    builder = DiGraphBuilder[str]()
    digraph = builder.add_edge("a", "b").add_edge("b", "c").add_edge("c", "a").build()
    with pytest.raises(GraphIsCyclicError):
        TransitiveReduction[str].of(digraph)


def test_empty_graph() -> None:
    digraph = DiGraphBuilder[int]().build()
    tred = TransitiveReduction[int].of(digraph)
    assert tuple(tred.reduced_digraph.nodes) == ()
    assert len(tred.topology.order) == 0


def test_single_node_graph() -> None:
    digraph = DiGraphBuilder[str]().add_node("x").build()
    tred = TransitiveReduction[str].of(digraph)
    assert tuple(tred.reduced_digraph.nodes) == ("x",)
    assert tuple(tred.reduced_digraph.neighbours("x")) == ()
    assert list(tred.topology.order) == ["x"]


@pytest.mark.parametrize("seed", range(40))
def test_random_dag_matches_reachability_oracle(seed: int) -> None:
    rng = random.Random(seed)
    num_nodes = rng.randint(1, 30)
    digraph = random_dag(rng, num_nodes, num_edges=rng.randint(0, 4 * num_nodes))
    reduced = TransitiveReduction[int].of(digraph).reduced_digraph
    assert reduced == reduction_by_reachability(digraph)


def random_dag(rng: random.Random, num_nodes: int, num_edges: int) -> DiGraph[int]:
    builder = DiGraphBuilder[int]()
    for node in range(num_nodes):
        builder.add_node(node)
    for _ in range(num_edges):
        lower, upper = (
            sorted(rng.sample(range(num_nodes), 2)) if num_nodes > 1 else (0, 0)
        )
        if lower != upper:
            builder.add_edge(lower, upper)
    return builder.build()


def reduction_by_reachability[Node](digraph: DiGraph[Node]) -> DiGraph[Node]:
    """An edge is kept iff no other neighbour of its tail can reach its head."""
    builder = DiGraphBuilder[Node]()
    for node in digraph.nodes:
        builder.add_node(node)
        for neighbour in digraph.neighbours(node):
            others = [other for other in digraph.neighbours(node) if other != neighbour]
            if not any(neighbour in reachable_from(digraph, other) for other in others):
                builder.add_edge(node, neighbour)
    return builder.build()


def reachable_from[Node](digraph: DiGraph[Node], source: Node) -> set[Node]:
    seen = {source}
    stack = [source]
    while stack:
        for neighbour in digraph.neighbours(stack.pop()):
            if neighbour not in seen:
                seen.add(neighbour)
                stack.append(neighbour)
    return seen
