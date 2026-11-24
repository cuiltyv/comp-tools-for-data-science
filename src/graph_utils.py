"""Shared graph helpers and clustering evaluation metrics for undirected weighted ECG graphs."""
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, normalized_mutual_info_score


def prepare_graph(adjacency):
    """Return a clean symmetric float64 CSR copy of an adjacency matrix with self-loops removed.

    Args:
        adjacency (scipy.sparse.spmatrix | np.ndarray): Square matrix of shape (n_nodes, n_nodes)
            with nonnegative edge weights.

    Returns:
        scipy.sparse.csr_matrix: Symmetric float64 CSR matrix of shape (n_nodes, n_nodes)
            with zero diagonal and sorted indices.
    """
    graph = sparse.csr_matrix(adjacency, dtype=np.float64, copy=True)
    graph = ((graph + graph.T) * 0.5).tocsr()
    graph.setdiag(0)
    graph.eliminate_zeros()
    graph.sort_indices()
    return graph


def _modularity_csr(graph, labels, resolution):
    """Compute generalized modularity Q_gamma on a CSR graph (preserving diagonal supernode mass).

    Args:
        graph (scipy.sparse.csr_matrix): Symmetric float64 matrix of shape (n_nodes, n_nodes).
        labels (np.ndarray): Int array of shape (n_nodes,), community assignments.
        resolution (float): Positive resolution parameter gamma.

    Returns:
        float: Generalized modularity Q_gamma (0.0 if the graph has no edges).
    """
    total = float(graph.sum())
    if total == 0:
        return 0.0
    _, groups = np.unique(labels, return_inverse=True)
    degrees = np.asarray(graph.sum(axis=1)).ravel()
    group_degree = np.bincount(groups, weights=degrees)
    edges = graph.tocoo()
    internal = edges.data[groups[edges.row] == groups[edges.col]].sum()
    return float(internal / total - resolution * np.sum((group_degree / total) ** 2))


def modularity(adjacency, labels, resolution=1.0):
    """Compute generalized modularity Q_gamma for a partition of an undirected weighted graph.

    Args:
        adjacency (scipy.sparse.spmatrix | np.ndarray): Adjacency matrix of shape (n_nodes, n_nodes).
        labels (np.ndarray): Int array of shape (n_nodes,), community IDs.
        resolution (float): Resolution parameter gamma (default 1.0).

    Returns:
        float: Modularity score Q_gamma.
    """
    return _modularity_csr(prepare_graph(adjacency), np.asarray(labels), resolution)


def graph_summary(adjacency):
    """Compute basic connectivity statistics for an undirected graph.

    Args:
        adjacency (scipy.sparse.spmatrix | np.ndarray): Adjacency matrix of shape (n_nodes, n_nodes).

    Returns:
        dict[str, int | float]: Keys 'n_nodes', 'n_edges', 'n_components', 'n_isolated', 'mean_degree'.
    """
    graph = prepare_graph(adjacency)
    degrees = np.asarray(graph.sum(axis=1)).ravel()
    n_components, _ = connected_components(graph, directed=False)
    return {
        "n_nodes": graph.shape[0],
        "n_edges": graph.nnz // 2,
        "n_components": int(n_components),
        "n_isolated": int((degrees == 0).sum()),
        "mean_degree": float(np.diff(graph.indptr).mean()),
    }


def evaluate_partition(adjacency, labels, y_true=None, features=None):
    """Score a graph clustering partition with modularity (gamma=1), coverage, and optional external metrics.

    Negative cluster IDs (e.g., spectral isolates marked -1) are excluded from metric calculations
    and reflected in ``coverage``.

    Args:
        adjacency (scipy.sparse.spmatrix | np.ndarray): Adjacency matrix of shape (n_nodes, n_nodes).
        labels (np.ndarray): Int array of shape (n_nodes,), cluster assignments (< 0 means unassigned).
        y_true (np.ndarray | None): Optional int array of shape (n_nodes,), ground-truth class labels
            used retrospectively to compute ARI and NMI.
        features (np.ndarray | None): Optional float array of shape (n_nodes, d), embedding vectors
            used to compute Euclidean Davies-Bouldin score.

    Returns:
        dict[str, int | float]: Always includes 'n_clusters', 'coverage', and 'modularity'; adds
            'ari' and 'nmi' if ``y_true`` is provided, and 'davies_bouldin' if ``features`` is provided.
    """
    graph = prepare_graph(adjacency)
    labels = np.asarray(labels)
    assigned = labels >= 0
    selected = labels[assigned]
    result = {
        "n_clusters": int(np.unique(selected).size),
        "coverage": float(assigned.mean()),
        "modularity": (
            _modularity_csr(graph[assigned][:, assigned], selected, 1.0)
            if assigned.any() else float("nan")
        ),
    }
    if y_true is not None:
        y_true = np.asarray(y_true)
        result["ari"] = float(adjusted_rand_score(y_true[assigned], selected)) if assigned.any() else float("nan")
        result["nmi"] = float(normalized_mutual_info_score(y_true[assigned], selected)) if assigned.any() else float("nan")
    if features is not None:
        features = np.asarray(features)
        result["davies_bouldin"] = (
            float(davies_bouldin_score(features[assigned], selected))
            if 1 < result["n_clusters"] < assigned.sum() else float("nan")
        )
    return result


def community_summary(labels, beats, y_true=None):
    """Summarise each community by its size, mean ECG waveform, and optional class label counts.

    Args:
        labels (np.ndarray): Int array of shape (n_nodes,), community IDs (< 0 excluded).
        beats (np.ndarray): Float array of shape (n_nodes, n_samples), preprocessed beat waveforms.
        y_true (np.ndarray | None): Optional int array of shape (n_nodes,), ground-truth class labels.

    Returns:
        dict[str, np.ndarray]: Dictionary with:
            - 'community_ids': Int array of shape (n_communities,).
            - 'sizes': Int64 array of shape (n_communities,).
            - 'mean_beats': Float64 array of shape (n_communities, n_samples).
            - 'classes': Int array of shape (n_classes,) (only if ``y_true`` is provided).
            - 'label_counts': Int64 array of shape (n_communities, n_classes) (only if ``y_true`` is provided).
    """
    beats = np.asarray(beats)
    labels = np.asarray(labels)
    assigned = labels >= 0
    communities, inverse = np.unique(labels[assigned], return_inverse=True)
    sizes = np.bincount(inverse, minlength=len(communities))
    sums = np.zeros((len(communities), beats.shape[1]), dtype=float)
    np.add.at(sums, inverse, beats[assigned])
    result = {
        "community_ids": communities,
        "sizes": sizes,
        "mean_beats": sums / np.maximum(sizes[:, None], 1),
    }
    if y_true is not None:
        y_true = np.asarray(y_true)
        classes, class_ids = np.unique(y_true[assigned], return_inverse=True)
        counts = np.zeros((len(communities), len(classes)), dtype=np.int64)
        np.add.at(counts, (inverse, class_ids), 1)
        result.update(classes=classes, label_counts=counts)
    return result
