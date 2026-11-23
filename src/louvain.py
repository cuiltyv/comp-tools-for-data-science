"""Louvain implemented with sparse matrices: local moves, then aggregation.

Reference: Blondel et al. (2008), https://doi.org/10.1088/1742-5468/2008/10/P10008
Generalized modularity uses a positive resolution gamma (default 1).
"""
from dataclasses import dataclass
import warnings

import numpy as np
from scipy import sparse

from src.config import SEED
from src.graph_utils import _modularity_csr, prepare_graph


@dataclass
class LouvainResult:
    labels: np.ndarray  # One community ID per original graph row.
    modularity: float  # Q at the requested resolution, not necessarily gamma=1.
    modularity_history: tuple  # Initial singleton score followed by each level.
    n_levels: int
    converged: bool


def _local_moves(graph, resolution, rng, max_passes):
    """Greedily increase Q by moving nodes to neighboring communities."""
    n = graph.shape[0]
    labels = np.arange(n)
    degrees = np.asarray(graph.sum(axis=1)).ravel()
    totals = degrees.copy()
    total_weight = float(degrees.sum())  # 2m, unchanged by aggregation.

    for _ in range(max_passes):
        moved = False
        for node in rng.permutation(n):
            degree = degrees[node]
            if degree == 0:
                continue
            old = labels[node]
            # Supernode self-loops stay internal regardless of the destination.
            weights = {}
            start, end = graph.indptr[node:node + 2]
            for neighbor, weight in zip(graph.indices[start:end], graph.data[start:end]):
                if neighbor != node:
                    group = labels[neighbor]
                    weights[group] = weights.get(group, 0.0) + weight

            # Temporarily remove node before scoring reinsertion. The factor
            # 2/(2m) is common to every score, so omit it for comparisons.
            totals[old] -= degree
            old_score = weights.get(old, 0.0) - resolution * degree * totals[old] / total_weight
            best, best_score = old, old_score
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
    """Sum edges between groups; keep diagonal mass for internal edges."""
    edges = graph.tocoo()
    n_groups = int(labels.max()) + 1
    return sparse.coo_matrix(
        (edges.data, (labels[edges.row], labels[edges.col])),
        shape=(n_groups, n_groups),
    ).tocsr()


def louvain_clustering(adjacency, resolution=1.0, seed=SEED,
                       max_levels=100, max_passes=100, threshold=1e-7):
    """Cluster an undirected nonnegative graph without using heartbeat labels.

    Lower resolution favors larger communities; higher resolution favors smaller
    ones. Unlike spectral clustering, this does not request a fixed cluster count.
    Each level optimizes local moves and compresses its communities into a new
    sparse graph. Stop when the level gain <= threshold or no merge is possible.
    Isolated nodes remain separate singleton communities. Original self-loops
    are discarded; aggregation self-loops are preserved internally.

    This is a heuristic: seeds may give different partitions, and communities
    are not guaranteed to be connected. Pure Python moves may be slow on 87k
    nodes; benchmark a small graph first and compare with NetworkX.
    """
    if not np.isfinite(resolution) or resolution <= 0:
        raise ValueError("resolution must be finite and positive.")
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError("threshold must be finite and nonnegative.")
    for name, value in [("max_levels", max_levels), ("max_passes", max_passes)]:
        if not isinstance(value, (int, np.integer)) or isinstance(value, bool) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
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
        labels = groups[labels]  # Compose back to ORIGINAL node IDs.
        history.append(score)
        n_groups = int(groups.max()) + 1
        if not passes_converged:
            warnings.warn("Louvain reached max_passes; inspect convergence or increase it.", RuntimeWarning, stacklevel=2)
            break
        if score - history[-2] <= threshold or n_groups == graph.shape[0]:
            converged = True
            break
        graph = _aggregate(graph, groups)
    else:
        warnings.warn("Louvain reached max_levels; inspect convergence or increase it.", RuntimeWarning, stacklevel=2)

    labels = np.unique(labels, return_inverse=True)[1]
    return LouvainResult(labels, history[-1], tuple(history), len(history) - 1, converged)
