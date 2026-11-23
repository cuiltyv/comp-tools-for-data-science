"""Normalized spectral clustering using SciPy eigenvectors and sklearn k-means.

Implements the Ng-Jordan-Weiss recipe: L_sym, smallest k eigenvectors (including
the trivial mode), row normalization, then k-means. No heartbeat labels are used.
"""
from dataclasses import dataclass
import warnings

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components, laplacian
from scipy.sparse.linalg import ArpackNoConvergence, eigsh
from sklearn.cluster import KMeans

from src.config import SEED
from src.graph_utils import prepare_graph


@dataclass
class SpectralResult:
    labels: np.ndarray  # Original row order; -1 for isolated nodes.
    embedding: np.ndarray  # Row-normalized vectors; (n, 0) for the k=n shortcut.
    eigenvalues: np.ndarray
    n_components: int  # Connected components among NONISOLATED nodes.


def spectral_clustering(adjacency, n_clusters=5, seed=SEED,
                        n_init=20, eigen_tol=1e-5, max_iter=5000):
    """Cluster a sparse symmetric affinity matrix into n_clusters groups.

    Isolates cannot be assigned by graph structure: return -1 for them. If there
    are more nonisolated components than clusters, fail explicitly rather than
    merge unrelated components arbitrarily. If component count equals k, the
    components themselves are the exact zero-cut partition. Otherwise retain
    all k smallest Laplacian eigenvectors and row-normalize before k-means.

    Dense eigendecomposition is limited to graphs with <=256 nonisolated nodes;
    larger inputs use eigsh without dense n-by-n matrices or shift-invert LU.
    ARPACK failure raises an error rather than returning a partial partition.
    """
    for name, value in [("n_clusters", n_clusters), ("n_init", n_init), ("max_iter", max_iter)]:
        if not isinstance(value, (int, np.integer)) or isinstance(value, bool) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    if not np.isfinite(eigen_tol) or eigen_tol < 0:
        raise ValueError("eigen_tol must be finite and nonnegative.")
    graph = prepare_graph(adjacency)
    active = np.asarray(graph.sum(axis=1)).ravel() > 0
    n_active = int(active.sum())
    if n_clusters > n_active:
        raise ValueError(f"n_clusters={n_clusters} exceeds the {n_active} nonisolated nodes.")
    affinity = graph[active][:, active]
    n_components, components = connected_components(affinity, directed=False)
    if n_components > n_clusters:
        raise ValueError(
            f"Graph has {n_components} nonisolated components but only {n_clusters} clusters. "
            "Inspect graph connectivity, increase n_clusters, or explicitly cluster a component."
        )

    labels = np.full(graph.shape[0], -1, dtype=np.int64)
    # No eigensolve is needed when graph components already give the partition.
    if n_components == n_clusters:
        embedding = np.zeros((graph.shape[0], n_clusters))
        embedding[np.flatnonzero(active), components] = 1.0
        labels[active] = components
        return SpectralResult(labels, embedding, np.zeros(n_clusters), n_components)
    if n_clusters == n_active:
        # Every active node must be its own cluster; avoid k=n in eigsh.
        # Large k implies a large n*k embedding, so avoid allocating identity.
        labels[active] = np.arange(n_active)
        return SpectralResult(labels, np.empty((graph.shape[0], 0)), np.empty(0), n_components)

    if n_components > 1 and n_active > 256:
        # A single-vector Krylov solver need not span a repeated zero eigenspace.
        # Do not silently lose small components when using ARPACK on large graphs.
        raise ValueError(
            "Large disconnected graph: cluster each nonisolated component explicitly "
            "with a declared cluster budget, or explicitly use its largest component. "
            "Report the selected nodes and coverage."
        )
    if n_components > 1:
        warnings.warn(
            f"Graph has {n_components} nonisolated components; inspect component sizes when interpreting clusters.",
            RuntimeWarning, stacklevel=2,
        )

    normalized_laplacian = sparse.csr_matrix(laplacian(affinity, normed=True))
    if n_active <= 256:
        values, vectors = np.linalg.eigh(normalized_laplacian.toarray())
        values, vectors = values[:n_clusters], vectors[:, :n_clusters]
    else:
        try:
            values, vectors = eigsh(
                normalized_laplacian, k=n_clusters, which="SM",
                v0=np.random.default_rng(seed).normal(size=n_active),
                tol=eigen_tol, maxiter=max_iter,
            )
        except ArpackNoConvergence as error:
            raise RuntimeError(
                "Spectral eigensolver did not converge. Increase max_iter, relax eigen_tol, "
                "inspect connectivity, or use an explicitly reported smaller graph."
            ) from error
        order = np.argsort(values)
        values, vectors = values[order], vectors[:, order]

    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors = vectors / np.maximum(norms, np.finfo(float).eps)
    labels[active] = KMeans(n_clusters=n_clusters, n_init=n_init, random_state=seed).fit_predict(vectors)
    embedding = np.zeros((graph.shape[0], n_clusters))
    embedding[active] = vectors
    return SpectralResult(labels, embedding, values, n_components)
