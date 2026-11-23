"""Shared validation and partition scores for undirected weighted ECG graphs."""
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, normalized_mutual_info_score


def prepare_graph(adjacency):
    """Return a symmetric float64 CSR copy with self-loops removed.

    Input must be square, finite, real, nonnegative and already undirected.
    This accepts the CSR matrix returned by src.lsh.build_knn_graph. Asymmetric input
    is rejected: choose union or mutual kNN explicitly in the graph builder.
    The caller's matrix is never modified.
    """
    if np.iscomplexobj(adjacency):
        raise ValueError("Graph weights must be real.")
    graph = sparse.csr_matrix(adjacency, dtype=np.float64, copy=True)
    if graph.shape[0] != graph.shape[1] or graph.shape[0] == 0:
        raise ValueError("Expected a nonempty square adjacency matrix.")
    graph.sum_duplicates()
    if not np.isfinite(graph.data).all() or (graph.data < 0).any():
        raise ValueError("Graph weights must be finite and nonnegative.")
    delta = graph - graph.T
    scale = max(1.0, float(graph.data.max(initial=0)))
    if np.abs(delta.data).max(initial=0) > 1e-10 * scale:
        raise ValueError("Expected an undirected graph: adjacency must be symmetric.")
    graph = ((graph + graph.T) * 0.5).tocsr()
    graph.setdiag(0)
    graph.eliminate_zeros()
    graph.sort_indices()
    return graph


def partition_labels(labels, n_nodes):
    """Validate an integer assignment per graph row (negative IDs allowed)."""
    labels = np.asarray(labels)
    if labels.shape != (n_nodes,) or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("labels must be a one-dimensional integer array of length n_nodes.")
    return labels


def _modularity_csr(graph, labels, resolution):
    """Modularity with adjacency-diagonal mass preserved for Louvain supernodes.

    M=sum(A)=2m; a coarse diagonal stores twice its internal edge weight.
    """
    total = float(graph.sum())
    if total == 0:
        return 0.0  # Explicit convention for an edgeless graph.
    _, groups = np.unique(labels, return_inverse=True)
    degrees = np.asarray(graph.sum(axis=1)).ravel()
    group_degree = np.bincount(groups, weights=degrees)
    edges = graph.tocoo()
    internal = edges.data[groups[edges.row] == groups[edges.col]].sum()
    return float(internal / total - resolution * np.sum((group_degree / total) ** 2))


def modularity(adjacency, labels, resolution=1.0):
    """Q_gamma = sum_C [internal_adjacency_C / (2m) - gamma*(degree_C/(2m))^2].

    Input self-loops are removed. Scores with different resolutions optimize
    different objectives and should not be ranked directly against each other.
    """
    if not np.isfinite(resolution) or resolution <= 0:
        raise ValueError("resolution must be finite and positive.")
    graph = prepare_graph(adjacency)
    labels = partition_labels(labels, graph.shape[0])
    return _modularity_csr(graph, labels, resolution)


def graph_summary(adjacency):
    """Connectivity checks to run before interpreting clustering results."""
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
    """Standard Q (gamma=1), coverage, optional ARI/NMI and Davies-Bouldin.

    Negative cluster IDs mean unassigned (spectral isolates). They are excluded
    from external scores and modularity, which uses the assigned induced graph.
    Always compare coverage too. Ground-truth labels are used only here, after
    clustering; they must have the same row order as the adjacency matrix.
    Davies-Bouldin uses Euclidean distances on the supplied feature vectors,
    not graph distances. Supply the train-normalized representation and report
    which representation was used. Undefined cases receive NaN.
    """
    graph = prepare_graph(adjacency)
    labels = partition_labels(labels, graph.shape[0])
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
        if y_true.shape != labels.shape:
            raise ValueError("y_true must have the same shape and row order as labels.")
        result["ari"] = float(adjusted_rand_score(y_true[assigned], selected)) if assigned.any() else float("nan")
        result["nmi"] = float(normalized_mutual_info_score(y_true[assigned], selected)) if assigned.any() else float("nan")
    if features is not None:
        features = np.asarray(features)
        if features.ndim != 2 or features.shape[0] != len(labels) or not np.isfinite(features).all():
            raise ValueError("features must be finite, with one row per graph node")
        result["davies_bouldin"] = (
            float(davies_bouldin_score(features[assigned], selected))
            if 1 < result["n_clusters"] < assigned.sum() else float("nan")
        )
    return result


def community_summary(labels, beats, y_true=None):
    """Community IDs, sizes, mean waveforms and optional label-mixture counts.

    Use original preprocessed beats in graph row order, rather than eigenvectors
    or PCA codes, for interpretable mean waveforms. Negative IDs are excluded.
    Labels are used only to inspect communities after unsupervised clustering.
    """
    beats = np.asarray(beats)
    if beats.ndim != 2 or not np.isfinite(beats).all():
        raise ValueError("beats must be a finite (n_nodes, n_samples) array")
    labels = partition_labels(labels, len(beats))
    assigned = labels >= 0
    communities, inverse = np.unique(labels[assigned], return_inverse=True)
    sizes = np.bincount(inverse, minlength=len(communities))
    sums = np.zeros((len(communities), beats.shape[1]), dtype=float)
    np.add.at(sums, inverse, beats[assigned])
    result = {"community_ids": communities, "sizes": sizes,
              "mean_beats": sums / np.maximum(sizes[:, None], 1)}
    if y_true is not None:
        y_true = np.asarray(y_true)
        if y_true.shape != labels.shape:
            raise ValueError("y_true must have the same shape and row order as labels")
        classes, class_ids = np.unique(y_true[assigned], return_inverse=True)
        counts = np.zeros((len(communities), len(classes)), dtype=np.int64)
        np.add.at(counts, (inverse, class_ids), 1)
        result.update(classes=classes, label_counts=counts)
    return result
