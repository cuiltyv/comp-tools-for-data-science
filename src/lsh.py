"""Random-hyperplane LSH (SimHash) with banding, exact kNN ground truth, and kNN graph building.

Course topic 1. Uses the shared cosine convention from ``src/distance.py`` (train-centred,
L2-normalised vectors), so cosine similarity is a plain dot product and SimHash approximates its angle.
"""
import time

import numpy as np
from scipy import sparse

from src import config
from src.distance import Normaliser


class SimHashLSH:
    """Random-hyperplane SimHash index with L bands of r bits each.

    Two beats become candidate neighbours if they match on all r bits in at least one band.
    More bands -> higher recall and more candidates; more bits per band -> fewer, tighter candidates.
    """

    def __init__(self, num_bands, bits_per_band, seed=config.SEED):
        """Initialise a SimHash LSH index.

        Args:
            num_bands (int): Number of hash tables / bands (L).
            bits_per_band (int): Number of hyperplane bits per band (r, must be <= 62 to fit in int64).
            seed (int): Random seed for sampling hyperplanes.

        Returns:
            None
        """
        assert 1 <= bits_per_band <= 62, "bits_per_band must be between 1 and 62 to fit in int64"
        self.num_bands = num_bands
        self.bits_per_band = bits_per_band
        self.seed = seed
        self.normaliser = Normaliser()

    def _band_keys(self, V):
        """Hash L2-normalised vectors into integer bucket keys, one per band.

        Args:
            V (np.ndarray): Float32 array of shape (n, d), normalised vectors.

        Returns:
            np.ndarray: Int64 array of shape (n, num_bands), packed bit keys per band.
        """
        bits = (V @ self.hyperplanes) >= 0                              # (n, num_bands * bits_per_band)
        bits = bits.reshape(len(V), self.num_bands, self.bits_per_band)
        powers = np.int64(1) << np.arange(self.bits_per_band, dtype=np.int64)
        return (bits * powers).sum(axis=2)                              # (n, num_bands)

    def fit(self, X_train):
        """Fit the normaliser, draw random hyperplanes, and index training beats into sorted band tables.

        Args:
            X_train (np.ndarray): Float array of shape (n_train, d), unnormalised training vectors.

        Returns:
            SimHashLSH: Self, ready for querying via :meth:`kneighbors`.
        """
        t0 = time.perf_counter()
        self.data = self.normaliser.fit_transform(X_train)              # (n_train, d)
        rng = np.random.default_rng(self.seed)
        n_bits = self.num_bands * self.bits_per_band
        self.hyperplanes = rng.standard_normal((self.data.shape[1], n_bits)).astype(np.float32)

        keys = self._band_keys(self.data)
        self.sorted_ids, self.sorted_keys = [], []
        for band in range(self.num_bands):
            order = np.argsort(keys[:, band], kind="stable")
            self.sorted_ids.append(order)
            self.sorted_keys.append(keys[order, band])
        self.fit_seconds = time.perf_counter() - t0
        return self

    def kneighbors(self, X_query=None, k=10):
        """Find up to k approximate nearest training neighbours by reranking LSH candidates.

        When ``X_query`` is None, queries the training set itself and excludes each beat from
        its own candidate list (used to build the training graph without self-loops).
        Query diagnostics are saved in ``self.stats``.

        Args:
            X_query (np.ndarray | None): Float array of shape (n_query, d), or None for training self-query.
            k (int): Number of nearest neighbours to return per query.

        Returns:
            tuple[np.ndarray, np.ndarray]:
                - ids: Int64 array of shape (n_query, k), neighbour row indices (-1 where fewer than k found).
                - sims: Float32 array of shape (n_query, k), cosine similarities sorted descending (-inf if missing).
        """
        t0 = time.perf_counter()
        self_query = X_query is None
        Q = self.data if self_query else self.normaliser.transform(X_query)
        keys = self._band_keys(Q)

        bounds = [
            (np.searchsorted(sk, keys[:, b], "left"), np.searchsorted(sk, keys[:, b], "right"))
            for b, sk in enumerate(self.sorted_keys)
        ]

        ids = np.full((len(Q), k), -1, dtype=np.int64)
        sims = np.full((len(Q), k), -np.inf, dtype=np.float32)
        n_candidates = np.zeros(len(Q), dtype=np.int64)

        for i in range(len(Q)):
            parts = [self.sorted_ids[b][lo[i]:hi[i]] for b, (lo, hi) in enumerate(bounds)]
            cand = np.unique(np.concatenate(parts))
            if self_query:
                cand = cand[cand != i]
            n_candidates[i] = len(cand)
            if len(cand) == 0:
                continue
            s = self.data[cand] @ Q[i]
            top = np.argpartition(-s, k - 1)[:k] if len(cand) > k else np.arange(len(cand))
            top = top[np.argsort(-s[top])]
            ids[i, :len(top)] = cand[top]
            sims[i, :len(top)] = s[top]

        self.stats = {
            "query_seconds": time.perf_counter() - t0,
            "avg_candidates": float(n_candidates.mean()) if len(Q) else 0.0,
            "share_compared": float(n_candidates.mean()) / len(self.data) if len(Q) else 0.0,
            "queries_without_candidates": int((n_candidates == 0).sum()),
        }
        return ids, sims


def exact_knn(X_train, X_query=None, k=10, batch_size=1000):
    """Compute exact top-k training neighbours by cosine similarity in batches (brute-force ground truth).

    Args:
        X_train (np.ndarray): Float array of shape (n_train, d), training vectors.
        X_query (np.ndarray | None): Float array of shape (n_query, d), or None for training self-query.
        k (int): Number of nearest neighbours to return.
        batch_size (int): Number of query rows processed per matrix-multiply batch.

    Returns:
        tuple[np.ndarray, np.ndarray]:
            - ids: Int64 array of shape (n_query, k), exact neighbour row indices.
            - sims: Float32 array of shape (n_query, k), exact cosine similarities sorted descending.
    """
    norm = Normaliser()
    A = norm.fit_transform(X_train)
    self_query = X_query is None
    B = A if self_query else norm.transform(X_query)

    ids = np.empty((len(B), k), dtype=np.int64)
    sims = np.empty((len(B), k), dtype=np.float32)
    for s in range(0, len(B), batch_size):
        block = B[s:s + batch_size] @ A.T                               # (batch, n_train)
        if self_query:
            rows = np.arange(len(block))
            block[rows, s + rows] = -np.inf
        top = np.argpartition(-block, k - 1, axis=1)[:, :k]
        top_sims = np.take_along_axis(block, top, axis=1)
        order = np.argsort(-top_sims, axis=1)
        ids[s:s + batch_size] = np.take_along_axis(top, order, axis=1)
        sims[s:s + batch_size] = np.take_along_axis(top_sims, order, axis=1)
    return ids, sims


def neighbour_recall(lsh_ids, exact_ids):
    """Compute the fraction of true top-k neighbours recovered by LSH.

    Args:
        lsh_ids (np.ndarray): Int array of shape (n_query, k), neighbour IDs from LSH (-1 for missing).
        exact_ids (np.ndarray): Int array of shape (n_query, k), ground-truth neighbour IDs from exact kNN.

    Returns:
        float: Recall in [0.0, 1.0].
    """
    lsh_ids, exact_ids = np.asarray(lsh_ids), np.asarray(exact_ids)
    hits = (lsh_ids[:, :, None] == exact_ids[:, None, :]).any(axis=2)
    return float(hits.sum() / exact_ids.size)


def collision_probability(similarity, num_bands, bits_per_band):
    """Compute the theoretical SimHash S-curve probability of becoming a candidate pair.

    Args:
        similarity (float | np.ndarray): Cosine similarity value(s) in [-1, 1], arbitrary shape.
        num_bands (int): Number of bands (L).
        bits_per_band (int): Bits per band (r).

    Returns:
        float | np.ndarray: Collision probability in [0, 1] with the same shape as ``similarity``.
    """
    p_bit = 1 - np.arccos(np.clip(similarity, -1, 1)) / np.pi
    return 1 - (1 - p_bit ** bits_per_band) ** num_bands


def build_knn_graph(ids, sims, mutual=False, min_similarity=0.0):
    """Build an undirected weighted sparse kNN adjacency matrix from training self-query results.

    Drops missing entries (``-1``), self-loops, and similarities ``<= min_similarity``.

    Args:
        ids (np.ndarray): Int array of shape (n_nodes, k), neighbour node indices.
        sims (np.ndarray): Float array of shape (n_nodes, k), corresponding cosine similarities.
        mutual (bool): If False use union kNN (either node lists the other); if True use mutual kNN.
        min_similarity (float): Minimum similarity required to keep an edge (default 0.0).

    Returns:
        scipy.sparse.csr_matrix: Symmetric float CSR adjacency matrix of shape (n_nodes, n_nodes)
            with zero diagonal and positive edge weights.
    """
    ids, sims = np.asarray(ids), np.asarray(sims)
    n, k = ids.shape
    rows = np.repeat(np.arange(n), k)
    cols = ids.ravel()
    weights = sims.ravel()
    keep = (cols >= 0) & (cols != rows) & (weights > min_similarity)
    A = sparse.csr_matrix((weights[keep], (rows[keep], cols[keep])), shape=(n, n))
    A = A.minimum(A.T) if mutual else A.maximum(A.T)
    A.setdiag(0)
    A.eliminate_zeros()
    return A.tocsr()


def save_graph(name, A):
    """Save a sparse adjacency matrix to ``data/graphs/<name>.npz``.

    Args:
        name (str): Graph filename stem (e.g., 'pca_8_k10_union').
        A (scipy.sparse.spmatrix): Sparse adjacency matrix of shape (n_nodes, n_nodes).

    Returns:
        None
    """
    out = config.ROOT / "data" / "graphs"
    out.mkdir(parents=True, exist_ok=True)
    sparse.save_npz(out / f"{name}.npz", A)


def load_graph(name):
    """Load a saved sparse adjacency matrix from ``data/graphs/<name>.npz``.

    Args:
        name (str): Graph filename stem (without '.npz').

    Returns:
        scipy.sparse.csr_matrix: Loaded sparse adjacency matrix of shape (n_nodes, n_nodes).
    """
    return sparse.load_npz(config.ROOT / "data" / "graphs" / f"{name}.npz")
