from collections.abc import Hashable

from javhar_util.graphs.components import strong_components
from javhar_util.graphs.digraph import DiGraph, DiGraphBuilder
from javhar_util.graphs.transitive_reduction import TransitiveReduction
from javhar_util.immutables import ZSet


def condense[Node: Hashable](
    digraph: DiGraph[Node],
) -> TransitiveReduction[DiGraph[Node]]:
    """
    Create a condensation of the digraph.

    The condensation decomposes the digraph into its strongly connected components. Each
    of those components is a subgraph of the original digraph. The components are
    themselves connected according to the digraph edges from a node in one component to
    a node in another component.

    The condensation is then subjected to transitive reduction, which removes
    superfluous edges between components. The result is a TransitiveReduction object
    that contains a topological sort of the subgraphs, and the minimal digraph that
    maintains the connectivity of the original graph.

    Note that this TransitiveReduction digraph is a graph of graphs: its nodes are
    subgraphs of the original graph.
    """
    components = strong_components(digraph)
    condensed_dag = _condensed_dag(digraph, components)
    return TransitiveReduction[DiGraph[Node]].of(condensed_dag)


def _condensed_dag[Node: Hashable](
    digraph: DiGraph[Node], components: ZSet[ZSet[Node]]
) -> DiGraph[DiGraph[Node]]:
    # Create the DAG of the subgraphs.
    subgraphs = [digraph.subgraph(component) for component in components]
    node_subgraph = {node: subgraph for subgraph in subgraphs for node in subgraph.nodes}
    builder = DiGraphBuilder[DiGraph[Node]]()
    for subgraph in subgraphs:
        builder.add_node(subgraph)
        for node in subgraph.nodes:
            for neighbour in digraph.neighbours(node):
                if node_subgraph[neighbour] is not subgraph:
                    builder.add_edge(subgraph, node_subgraph[neighbour])
    return builder.build()
