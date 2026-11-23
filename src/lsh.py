"""Random-hyperplane LSH (SimHash) with banding, the exact kNN ground truth, and the kNN graph.

Course topic 1. Used by the E2 experiment (notebooks/lsh.ipynb) and by every later step
that needs the beat graph (clustering, semi-supervised).

Distance convention (src/distance.py): cosine on train-centred, L2-normalised vectors.
After Normaliser, cosine similarity is a dot product, and SimHash approximates its angle.
"""
import time

import numpy as np
from scipy import sparse

from src import config
from src.distance import Normaliser


class SimHashLSH:
    """SimHash signature of num_bands * bits_per_band bits, split into bands.

    Two beats become candidate neighbours if their bits agree on every bit of at least one band.
    More bands -> higher recall and more candidates; more bits per band -> fewer, better candidates.
    """

    def __init__(self, num_bands, bits_per_band, seed=config.SEED):
        for name, value in [("num_bands", num_bands), ("bits_per_band", bits_per_band)]:
            if not isinstance(value, (int, np.integer)) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if bits_per_band > 62:
            raise ValueError("bits_per_band must be <= 62 so a band fits in one int64 key")
        self.num_bands = num_bands
        self.bits_per_band = bits_per_band
        self.seed = seed
        self.normaliser = Normaliser()

    # ---------- hashing ----------
    def _band_keys(self, V):
        """(n, d) normalised vectors -> (n, num_bands) integer keys, one per band.
        Each band's bits are packed into one integer instead of a Python tuple (much faster)."""
        bits = (V @ self.hyperplanes) >= 0                              # (n, L*r): side of each hyperplane
        bits = bits.reshape(len(V), self.num_bands, self.bits_per_band)
        powers = np.int64(1) << np.arange(self.bits_per_band, dtype=np.int64)
        return (bits * powers).sum(axis=2)                              # (n, L)

    def fit(self, X_train):
        """Normalise the training beats and put them into buckets, one table per band."""
        t0 = time.perf_counter()
        self.data = self.normaliser.fit_transform(X_train)
        rng = np.random.default_rng(self.seed)                          # local RNG, no global seed
        n_bits = self.num_bands * self.bits_per_band
        self.hyperplanes = rng.standard_normal((self.data.shape[1], n_bits)).astype(np.float32)

        keys = self._band_keys(self.data)
        # Bucket table per band: beat ids sorted by key. All beats with the same key form one
        # contiguous slice, found with binary search (np.searchsorted) at query time.
        self.sorted_ids, self.sorted_keys = [], []
        for band in range(self.num_bands):
            order = np.argsort(keys[:, band], kind="stable")
            self.sorted_ids.append(order)
            self.sorted_keys.append(keys[order, band])
        self.fit_seconds = time.perf_counter() - t0
        return self

    # ---------- querying ----------
    def kneighbors(self, X_query=None, k=10):
        """k most similar training beats per query, compared only against LSH candidates.

        X_query=None queries the training beats themselves and excludes each beat from its own
        list (use this to build the training graph: no self-loops).
        Returns ids (n, k) and similarities (n, k), sorted most similar first; -1 / -inf where
        fewer than k candidates were found. Stats are stored in self.stats.
        """
        t0 = time.perf_counter()
        if not hasattr(self, "data"):
            raise RuntimeError("call fit(X_train) first")
        self_query = X_query is None
        _validate_k(k, len(self.data) - int(self_query))
        Q = self.data if self_query else self.normaliser.transform(X_query)
        keys = self._band_keys(Q)

        # For every band, the slice [lo, hi) of the bucket table that holds each query's bucket
        bounds = [(np.searchsorted(sk, keys[:, b], "left"), np.searchsorted(sk, keys[:, b], "right"))
                  for b, sk in enumerate(self.sorted_keys)]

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
            s = self.data[cand] @ Q[i]                                  # exact cosine on candidates only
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


# ---------- ground truth ----------
def _validate_k(k, available):
    if not isinstance(k, (int, np.integer)) or isinstance(k, bool) or not 1 <= k <= available:
        raise ValueError(f"k must be an integer between 1 and {available}")


def exact_knn(X_train, X_query=None, k=10, batch_size=1000):
    """Exact k nearest training beats by cosine (brute force), same convention as SimHashLSH.

    X_query=None queries the training beats themselves, excluding each beat from its own list.
    Returns ids (n, k) and similarities (n, k), most similar first.
    """
    norm = Normaliser()
    A = norm.fit_transform(X_train)
    self_query = X_query is None
    _validate_k(k, len(A) - int(self_query))
    if not isinstance(batch_size, (int, np.integer)) or isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    B = A if self_query else norm.transform(X_query)

    ids = np.empty((len(B), k), dtype=np.int64)
    sims = np.empty((len(B), k), dtype=np.float32)
    for s in range(0, len(B), batch_size):
        block = B[s:s + batch_size] @ A.T
        if self_query:
            rows = np.arange(len(block))
            block[rows, s + rows] = -np.inf                             # a beat is not its own neighbour
        top = np.argpartition(-block, k - 1, axis=1)[:, :k]             # kth is zero-indexed
        top_sims = np.take_along_axis(block, top, axis=1)
        order = np.argsort(-top_sims, axis=1)
        ids[s:s + batch_size] = np.take_along_axis(top, order, axis=1)
        sims[s:s + batch_size] = np.take_along_axis(top_sims, order, axis=1)
    return ids, sims


def neighbour_recall(lsh_ids, exact_ids):
    """Share of the true k nearest neighbours that LSH found (1.0 = all of them)."""
    lsh_ids, exact_ids = np.asarray(lsh_ids), np.asarray(exact_ids)
    if lsh_ids.ndim != 2 or lsh_ids.shape != exact_ids.shape or exact_ids.size == 0:
        raise ValueError("neighbor arrays must have the same nonempty (n_queries, k) shape")
    if (exact_ids < 0).any():
        raise ValueError("exact_ids must contain valid reference IDs")
    hits = sum(len(set(found[found >= 0]) & set(true)) for found, true in zip(lsh_ids, exact_ids))
    return hits / exact_ids.size


def collision_probability(similarity, num_bands, bits_per_band):
    """Theoretical chance that two beats with this cosine similarity become candidates (S-curve)."""
    p_bit = 1 - np.arccos(np.clip(similarity, -1, 1)) / np.pi
    return 1 - (1 - p_bit ** bits_per_band) ** num_bands


# ---------- graph ----------
def build_knn_graph(ids, sims, mutual=False, min_similarity=0.0):
    """Undirected weighted kNN graph as a sparse (n, n) matrix, weights = cosine similarity.

    mutual=False keeps an edge if either beat lists the other (union, denser);
    mutual=True keeps it only if both do (stricter). Self-loops are removed.
    Discard similarities <= min_similarity (default 0), rather than turning
    dissimilar beats into weak positive edges. Use TRAIN self-query results here;
    a held-out query-to-training neighbor matrix is not a square training graph.
    """
    ids, sims = np.asarray(ids), np.asarray(sims)
    if ids.ndim != 2 or ids.shape != sims.shape or not np.issubdtype(ids.dtype, np.integer):
        raise ValueError("ids and sims must have matching (n_nodes, k) shapes; ids must be integers")
    n, k = ids.shape
    if n == 0 or (ids < -1).any() or (ids >= n).any():
        raise ValueError("graph neighbor IDs must be -1 or a row ID in this square training graph")
    if not np.isfinite(min_similarity) or min_similarity < 0:
        raise ValueError("min_similarity must be finite and nonnegative")
    if not np.isfinite(sims[ids >= 0]).all():
        raise ValueError("valid neighbor similarities must be finite")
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
    """Save a graph to data/graphs/<name>.npz, e.g. name='pca_8_k10_union'."""
    out = config.ROOT / "data" / "graphs"
    out.mkdir(parents=True, exist_ok=True)
    sparse.save_npz(out / f"{name}.npz", A)


def load_graph(name):
    return sparse.load_npz(config.ROOT / "data" / "graphs" / f"{name}.npz")
