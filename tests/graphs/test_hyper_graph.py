import random

import pytest

from javhar_util.graphs.hyper_edge import HyperEdge
from javhar_util.graphs.hyper_graph import HyperGraph


def edge(*nodes: str) -> HyperEdge[str]:
    return HyperEdge[str].of(nodes)


def test_of_keeps_the_order_of_the_family() -> None:
    hypergraph = HyperGraph[str].of([["b", "c"], ["a"], ["c", "b", "d"]])
    assert list(hypergraph.hyperedges) == [
        edge("b", "c"),
        edge("a"),
        edge("b", "c", "d"),
    ]


def test_of_keeps_repeated_hyperedges() -> None:
    hypergraph = HyperGraph[str].of([["a"], ["a"], ["b"]])
    assert list(hypergraph.hyperedges) == [edge("a"), edge("a"), edge("b")]


def test_len() -> None:
    assert len(HyperGraph[str].of([])) == 0
    assert len(HyperGraph[str].of([["a"], ["a"], ["b", "c"]])) == 3


def test_iteration_yields_the_hyperedges_in_order() -> None:
    hypergraph = HyperGraph[str].of([["b"], ["a", "c"]])
    assert list(hypergraph) == [edge("b"), edge("a", "c")]


def test_str() -> None:
    assert str(HyperGraph[str].of([["b", "a"], ["c"]])) == "({a, b}, {c})"
    assert str(HyperGraph[str].of([])) == "()"


def test_medoid_unique_solution() -> None:
    medoid = HyperGraph[str].of([["a", "b"], ["a"], ["b"]]).medoid
    assert list(medoid.hyperedges) == [edge("a", "b")]


def test_medoid_multiple_medoids_simple_pair() -> None:
    """
    Family: [{a}, {b}] with m=2, w[a]=1, w[b]=1.
    Scores: 2*1 - 2*1 = 0 for both => both medoids.
    """
    medoid = HyperGraph[str].of([["a"], ["b"]]).medoid
    assert set(medoid.hyperedges) == {edge("a"), edge("b")}


def test_medoid_multiple_solutions_m_factor() -> None:
    # Test that the factor m in m |S| - 2 w[S] is properly accounted for.
    # Correct medoid is all of them.
    # Incorrect medoid, when omitting the factor m, is only {a, b, c}.
    medoid = HyperGraph[str].of([["a", "b", "c"], ["a"], ["b"], ["c"]]).medoid
    assert set(medoid.hyperedges) == {
        edge("a", "b", "c"),
        edge("a"),
        edge("b"),
        edge("c"),
    }


def test_medoid_nontrivial() -> None:
    hypergraph = HyperGraph[str].of(["abcd", "bce", "bcef", "b", "de", "df"])
    assert set(hypergraph.medoid.hyperedges) == {edge("b", "c", "e"), edge("b")}


def test_medoid_of_empty_family_is_empty() -> None:
    assert len(HyperGraph[str].of([]).medoid) == 0


def test_medoid_of_a_single_hyperedge_is_that_hyperedge() -> None:
    medoid = HyperGraph[str].of([["a", "b"]]).medoid
    assert list(medoid.hyperedges) == [edge("a", "b")]


def test_medoid_keeps_repeated_hyperedges() -> None:
    medoid = HyperGraph[str].of([["a"], ["a"], ["b"]]).medoid
    assert list(medoid.hyperedges) == [edge("a"), edge("a")]


def test_medoid_keeps_the_order_of_the_family() -> None:
    medoid = HyperGraph[str].of([["b"], ["a"]]).medoid
    assert list(medoid.hyperedges) == [edge("b"), edge("a")]


def test_medoid_with_empty_hyperedges() -> None:
    medoid = HyperGraph[str].of([[], [], ["a"]]).medoid
    assert list(medoid.hyperedges) == [edge(), edge()]


@pytest.mark.parametrize("seed", range(40))
def test_medoid_matches_the_brute_force_definition(seed: int) -> None:
    rng = random.Random(seed)
    family = [rng.sample(range(8), rng.randint(0, 8)) for _ in range(rng.randint(1, 9))]
    medoid = HyperGraph[int].of(family).medoid
    assert list(medoid.hyperedges) == minimal_total_hamming_distance(family)


def minimal_total_hamming_distance(
    family: list[list[int]],
) -> list[HyperEdge[int]]:
    subsets = [frozenset(nodes) for nodes in family]
    totals = [sum(len(subset ^ other) for other in subsets) for subset in subsets]
    return [
        HyperEdge[int].of(subset)
        for subset, total in zip(subsets, totals)
        if total == min(totals)
    ]
