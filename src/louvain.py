"""Louvain community detection with sparse matrices: local moves followed by aggregation.

Reference: Blondel et al. (2008), https://doi.org/10.1088/1742-5468/2008/10/P10008.
"""
from dataclasses import dataclass

import numpy as np
from scipy import sparse

from src.config import SEED
from src.graph_utils import _modularity_csr, prepare_graph


@dataclass
class LouvainResult:
    """Output container for :func:`louvain_clustering`.

    Attributes:
        labels (np.ndarray): Int64 array of shape (n_nodes,), community ID per original node.
        modularity (float): Final generalized modularity Q at the requested resolution.
        modularity_history (tuple[float, ...]): Initial singleton Q followed by Q after each level.
        n_levels (int): Number of aggregation levels completed.
        converged (bool): True if the algorithm stopped before hitting ``max_levels`` / ``max_passes``.
    """

    labels: np.ndarray
    modularity: float
    modularity_history: tuple
    n_levels: int
    converged: bool


def _local_moves(graph, resolution, rng, max_passes):
    """Phase 1 of Louvain: greedily move nodes to neighbouring communities to increase Q_gamma.

    Args:
        graph (scipy.sparse.csr_matrix): Symmetric weighted matrix of shape (n, n).
        resolution (float): Positive resolution parameter gamma.
        rng (np.random.Generator): Random generator for node traversal order.
        max_passes (int): Maximum full sweeps over all nodes.

    Returns:
        tuple[np.ndarray, bool]:
            - labels: Int64 array of shape (n,), contiguous community IDs 0..n_groups-1.
            - converged: True if a full pass completed with no node moves.
    """
    n = graph.shape[0]
    labels = np.arange(n)
    degrees = np.asarray(graph.sum(axis=1)).ravel()
    totals = degrees.copy()
    total_weight = float(degrees.sum())  # 2m, preserved across aggregation levels

    for _ in range(max_passes):
        moved = False
        for node in rng.permutation(n):
            degree = degrees[node]
            if degree == 0:
                continue
            old = labels[node]
            weights = {}
            start, end = graph.indptr[node:node + 2]
            for neighbor, weight in zip(graph.indices[start:end], graph.data[start:end]):
                if neighbor != node:
                    group = labels[neighbor]
                    weights[group] = weights.get(group, 0.0) + weight

            # Score reinsertion into old or neighbouring communities (omitting constant factor 2 / 2m)
            totals[old] -= degree
            best = old
            best_score = weights.get(old, 0.0) - resolution * degree * totals[old] / total_weight
            for group, weight in weights.items():
                score = weight - resolution * degree * totals[group] / total_weight
                if score > best_score + 1e-12 * total_weight:
                    best, best_score = group, score
            totals[best] += degree
            labels[node] = best
            moved |= best != old
        if not moved:
            return np.unique(labels, return_inverse=True)[1], True
    return np.unique(labels, return_inverse=True)[1], False


def _aggregate(graph, labels):
    """Phase 2 of Louvain: collapse each community into a supernode, summing edge weights.

    Args:
        graph (scipy.sparse.csr_matrix): Symmetric matrix of shape (n, n).
        labels (np.ndarray): Int array of shape (n,), contiguous community IDs 0..n_groups-1.

    Returns:
        scipy.sparse.csr_matrix: Coarsened symmetric matrix of shape (n_groups, n_groups),
            keeping internal community weights on the diagonal.
    """
    edges = graph.tocoo()
    n_groups = int(labels.max()) + 1
    return sparse.coo_matrix(
        (edges.data, (labels[edges.row], labels[edges.col])),
        shape=(n_groups, n_groups),
    ).tocsr()


def louvain_clustering(adjacency, resolution=1.0, seed=SEED,
                       max_levels=100, max_passes=100, threshold=1e-7):
    """Partition an undirected nonnegative weighted graph with multilevel Louvain modularity optimisation.

    Lower ``resolution`` favours fewer, larger communities; higher ``resolution`` favours smaller ones.
    Isolated nodes stay in singleton communities.

    Args:
        adjacency (scipy.sparse.spmatrix | np.ndarray): Adjacency matrix of shape (n_nodes, n_nodes).
        resolution (float): Positive modularity resolution gamma (default 1.0).
        seed (int): Random seed for node visit order.
        max_levels (int): Maximum aggregation levels.
        max_passes (int): Maximum local-move passes per level.
        threshold (float): Minimum modularity gain per level required to continue aggregating.

    Returns:
        LouvainResult: Dataclass with ``labels`` of shape (n_nodes,), final ``modularity``,
            ``modularity_history``, ``n_levels``, and ``converged``.
    """
    graph = prepare_graph(adjacency)
    labels = np.arange(graph.shape[0])
    history = [_modularity_csr(graph, labels, resolution)]
    if graph.nnz == 0:
        return LouvainResult(labels, 0.0, tuple(history), 0, True)

    rng = np.random.default_rng(seed)
    converged = False

    for _ in range(max_levels):
        groups, passes_converged = _local_moves(graph, resolution, rng, max_passes)
        score = _modularity_csr(graph, groups, resolution)
        labels = groups[labels]
        history.append(score)
        n_groups = int(groups.max()) + 1
        if not passes_converged:
            break
        if score - history[-2] <= threshold or n_groups == graph.shape[0]:
            converged = True
            break
        graph = _aggregate(graph, groups)

    labels = np.unique(labels, return_inverse=True)[1]
    return LouvainResult(labels, history[-1], tuple(history), len(history) - 1, converged)
