import random

import pytest

from javhar_util.graphs.condensation import condense
from javhar_util.graphs.digraph import DiGraph, DiGraphBuilder


def test_condense() -> None:
    #        A              +>>> A1       +<< Cc >>+
    #       /  \            ^     v       v    ^   v
    #      B    C    with   ^     v      Ca    ^  Cd     Da <--> Db
    #       \  /           A3 << A2       v    ^   v
    #         D                           +>> Cb <<+

    builder = DiGraphBuilder[str]()
    builder.add_edge("Aa", "Ab").add_edge("Ab", "Ac").add_edge("Ac", "Aa")
    builder.add_edge("Ca", "Cb").add_edge("Cb", "Cc").add_edge("Cc", "Ca")
    builder.add_edge("Cc", "Cd").add_edge("Cd", "Cb")
    builder.add_edge("Da", "Db").add_edge("Db", "Da")
    builder.add_edge("Aa", "B").add_edge("Ab", "Cb").add_edge("Ac", "Da")
    builder.add_edge("Ca", "Da").add_edge("Cb", "Db")
    builder.add_edge("B", "Da").add_edge("B", "Db")
    digraph = builder.build()
    condensation = condense(digraph)

    assert len(condensation.topology.order) == 4

    subgraph_A = condensation.topology.order[0]
    assert set(subgraph_A.nodes) == {"Aa", "Ab", "Ac"}
    assert set(subgraph_A.neighbours("Aa")) == {"Ab"}
    assert set(subgraph_A.neighbours("Ab")) == {"Ac"}
    assert set(subgraph_A.neighbours("Ac")) == {"Aa"}

    if "B" in condensation.topology.order[1].nodes:
        subgraph_B = condensation.topology.order[1]
        subgraph_C = condensation.topology.order[2]
    elif "B" in condensation.topology.order[2].nodes:
        subgraph_B = condensation.topology.order[2]
        subgraph_C = condensation.topology.order[1]
    else:
        assert False

    assert set(subgraph_B.nodes) == {"B"}
    assert set(subgraph_B.neighbours("B")) == set()

    assert set(subgraph_C.nodes) == {"Ca", "Cb", "Cc", "Cd"}
    assert set(subgraph_C.neighbours("Ca")) == {"Cb"}
    assert set(subgraph_C.neighbours("Cb")) == {"Cc"}
    assert set(subgraph_C.neighbours("Cc")) == {"Ca", "Cd"}
    assert set(subgraph_C.neighbours("Cd")) == {"Cb"}

    subgraph_D = condensation.topology.order[3]
    assert set(subgraph_D.nodes) == {"Da", "Db"}
    assert set(subgraph_D.neighbours("Da")) == {"Db"}
    assert set(subgraph_D.neighbours("Db")) == {"Da"}

    assert set(condensation.reduced_digraph.nodes) == {
        subgraph_A,
        subgraph_B,
        subgraph_C,
        subgraph_D,
    }

    assert set(condensation.reduced_digraph.neighbours(subgraph_A)) == {
        subgraph_B,
        subgraph_C,
    }
    assert set(condensation.reduced_digraph.neighbours(subgraph_B)) == {subgraph_D}
    assert set(condensation.reduced_digraph.neighbours(subgraph_C)) == {subgraph_D}
    assert set(condensation.reduced_digraph.neighbours(subgraph_D)) == set()


def test_condense_empty_graph() -> None:
    condensation = condense(DiGraphBuilder[str]().build())
    assert len(condensation.topology.order) == 0


def test_condense_single_node() -> None:
    digraph = DiGraphBuilder[str]().add_node("a").build()
    assert component_node_sets(digraph) == {frozenset({"a"})}


def test_condense_self_loop_is_a_single_component() -> None:
    digraph = DiGraphBuilder[str]().add_edge("a", "a").build()
    assert component_node_sets(digraph) == {frozenset({"a"})}


def test_condense_one_big_cycle_is_a_single_component() -> None:
    builder = DiGraphBuilder[int]()
    for node in range(6):
        builder.add_edge(node, (node + 1) % 6)
    assert component_node_sets(builder.build()) == {frozenset(range(6))}


def test_condense_acyclic_graph_has_one_component_per_node() -> None:
    builder = DiGraphBuilder[int]().add_edge(0, 1).add_edge(1, 2).add_edge(0, 2)
    assert component_node_sets(builder.build()) == {
        frozenset({0}),
        frozenset({1}),
        frozenset({2}),
    }


def test_condense_long_path_does_not_hit_the_recursion_limit() -> None:
    length = 3000
    builder = DiGraphBuilder[int]()
    for node in range(length - 1):
        builder.add_edge(node, node + 1)
    condensation = condense(builder.build())
    assert len(condensation.topology.order) == length


@pytest.mark.parametrize("seed", range(40))
def test_condense_components_are_the_mutually_reachable_node_sets(seed: int) -> None:
    digraph = random_digraph(random.Random(seed))
    assert component_node_sets(digraph) == mutually_reachable_node_sets(digraph)


@pytest.mark.parametrize("seed", range(40))
def test_condense_subgraphs_keep_exactly_the_edges_inside_their_component(
    seed: int,
) -> None:
    digraph = random_digraph(random.Random(seed))
    for subgraph in condense(digraph).topology.order:
        for node in subgraph.nodes:
            inside = {n for n in digraph.neighbours(node) if subgraph.has_node(n)}
            assert set(subgraph.neighbours(node)) == inside


@pytest.mark.parametrize("seed", range(40))
def test_condense_edges_between_components_are_the_reduced_reachability(
    seed: int,
) -> None:
    digraph = random_digraph(random.Random(seed))
    reduced = condense(digraph).reduced_digraph
    actual = {
        (frozenset(tail.nodes), frozenset(head.nodes))
        for tail in reduced.nodes
        for head in reduced.neighbours(tail)
    }
    assert actual == reduced_component_edges(digraph)


def random_digraph(rng: random.Random) -> DiGraph[int]:
    num_nodes = rng.randint(1, 30)
    builder = DiGraphBuilder[int]()
    for node in range(num_nodes):
        builder.add_node(node)
    for _ in range(rng.randint(0, 3 * num_nodes)):
        builder.add_edge(rng.randrange(num_nodes), rng.randrange(num_nodes))
    return builder.build()


def reduced_component_edges[Node](
    digraph: DiGraph[Node],
) -> set[tuple[frozenset[Node], frozenset[Node]]]:
    components = mutually_reachable_node_sets(digraph)
    reachable = {node: reachable_from(digraph, node) for node in digraph.nodes}

    def reaches(tail: frozenset[Node], head: frozenset[Node]) -> bool:
        return tail != head and any(reachable[n] & head for n in tail)

    return {
        (tail, head)
        for tail in components
        for head in components
        if reaches(tail, head)
        and not any(
            reaches(tail, middle) and reaches(middle, head) for middle in components
        )
    }


def component_node_sets[Node](digraph: DiGraph[Node]) -> set[frozenset[Node]]:
    condensation = condense(digraph)
    return {frozenset(subgraph.nodes) for subgraph in condensation.topology.order}


def mutually_reachable_node_sets[Node](digraph: DiGraph[Node]) -> set[frozenset[Node]]:
    reachable = {node: reachable_from(digraph, node) for node in digraph.nodes}
    return {
        frozenset(
            other
            for other in digraph.nodes
            if other in reachable[node] and node in reachable[other]
        )
        for node in digraph.nodes
    }


def reachable_from[Node](digraph: DiGraph[Node], source: Node) -> set[Node]:
    seen = {source}
    stack = [source]
    while stack:
        for neighbour in digraph.neighbours(stack.pop()):
            if neighbour not in seen:
                seen.add(neighbour)
                stack.append(neighbour)
    return seen
