"""Normalized spectral clustering using SciPy sparse eigenvectors and scikit-learn k-means.

Implements the Ng-Jordan-Weiss recipe: build the symmetric normalized Laplacian L_sym,
take its smallest k eigenvectors, row-normalise them, and cluster with k-means.
"""
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components, laplacian
from scipy.sparse.linalg import eigsh
from sklearn.cluster import KMeans

from src.config import SEED
from src.graph_utils import prepare_graph


@dataclass
class SpectralResult:
    """Output container for :func:`spectral_clustering`.

    Attributes:
        labels (np.ndarray): Int64 array of shape (n_nodes,), cluster IDs in 0..k-1 (-1 for isolates).
        embedding (np.ndarray): Float64 array of shape (n_nodes, n_clusters), row-normalised
            Laplacian eigenvectors (zero rows for isolated nodes).
        eigenvalues (np.ndarray): Float64 array of shape (n_clusters,), smallest Laplacian eigenvalues.
        n_components (int): Number of connected components among non-isolated nodes.
    """

    labels: np.ndarray
    embedding: np.ndarray
    eigenvalues: np.ndarray
    n_components: int


def spectral_clustering(adjacency, n_clusters=5, seed=SEED,
                        n_init=20, eigen_tol=1e-5, max_iter=5000):
    """Cluster an undirected weighted graph into ``n_clusters`` groups via the normalised Laplacian.

    Isolated nodes (degree 0) receive label ``-1``. Uses dense ``eigh`` for small graphs
    (<= 256 active nodes) and sparse ``eigsh`` for larger graphs.

    Args:
        adjacency (scipy.sparse.spmatrix | np.ndarray): Adjacency matrix of shape (n_nodes, n_nodes).
        n_clusters (int): Target number of clusters k.
        seed (int): Random seed for eigensolver initialisation and k-means.
        n_init (int): Number of k-means restarts.
        eigen_tol (float): Convergence tolerance for sparse ``eigsh``.
        max_iter (int): Maximum ARPACK iterations for sparse ``eigsh``.

    Returns:
        SpectralResult: Dataclass with ``labels`` (n_nodes,), ``embedding`` (n_nodes, n_clusters),
            ``eigenvalues`` (n_clusters,), and ``n_components``.
    """
    graph = prepare_graph(adjacency)
    active = np.asarray(graph.sum(axis=1)).ravel() > 0
    n_active = int(active.sum())
    affinity = graph[active][:, active]
    n_components, components = connected_components(affinity, directed=False)

    labels = np.full(graph.shape[0], -1, dtype=np.int64)
    embedding = np.zeros((graph.shape[0], n_clusters), dtype=np.float64)

    # Shortcut when connected components already match the requested cluster count
    if n_components == n_clusters:
        labels[active] = components
        embedding[np.flatnonzero(active), components] = 1.0
        return SpectralResult(labels, embedding, np.zeros(n_clusters), n_components)

    L_sym = sparse.csr_matrix(laplacian(affinity, normed=True))
    if n_active <= 256:
        values, vectors = np.linalg.eigh(L_sym.toarray())
        values, vectors = values[:n_clusters], vectors[:, :n_clusters]
    else:
        v0 = np.random.default_rng(seed).normal(size=n_active)
        values, vectors = eigsh(L_sym, k=n_clusters, which="SM", v0=v0, tol=eigen_tol, maxiter=max_iter)
        order = np.argsort(values)
        values, vectors = values[order], vectors[:, order]

    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors = vectors / np.maximum(norms, 1e-12)
    labels[active] = KMeans(n_clusters=n_clusters, n_init=n_init, random_state=seed).fit_predict(vectors)
    embedding[active] = vectors
    return SpectralResult(labels, embedding, values, n_components)
