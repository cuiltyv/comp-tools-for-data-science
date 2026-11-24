"""Shared distance convention for the project.

Every representation (raw, PCA, autoencoder) passes through ``Normaliser`` before
LSH, exact kNN, neighbour purity, or graph construction so Run A, B, and C use the
exact same cosine similarity: train-mean-centred, L2-normalised dot products.
"""
import numpy as np

from src import config


def l2_normalise(X):
    """Scale each row vector to unit L2 norm (all-zero rows remain zero).

    Args:
        X (np.ndarray): Float array of shape (n_samples, d).

    Returns:
        np.ndarray: Float32 array of shape (n_samples, d) with unit-norm rows.
    """
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (X / norms).astype(np.float32)


class Normaliser:
    """Train-fitted mean centring followed by per-row L2 normalisation.

    Subtracting the training mean avoids beats clustering in a narrow cone,
    giving SimHash random hyperplanes through the origin much better splits.
    """

    def __init__(self, center=config.CENTER):
        """Initialise the normaliser.

        Args:
            center (bool): If True, subtract the per-feature training mean before L2 normalisation.

        Returns:
            None
        """
        self.center = center
        self.mean = None

    def fit(self, X_train):
        """Compute and store the training feature mean.

        Args:
            X_train (np.ndarray): Float array of shape (n_train, d).

        Returns:
            Normaliser: Self, fitted on ``X_train``.
        """
        X_train = np.asarray(X_train)
        self.mean = X_train.mean(axis=0) if self.center else np.zeros(X_train.shape[1])
        return self

    def transform(self, X):
        """Centre by the stored training mean and L2-normalise each row.

        Args:
            X (np.ndarray): Float array of shape (n_samples, d).

        Returns:
            np.ndarray: Float32 array of shape (n_samples, d) with unit-norm rows.
        """
        if self.mean is None:
            raise RuntimeError("call fit(X_train) first")
        return l2_normalise(np.asarray(X) - self.mean)

    def fit_transform(self, X_train):
        """Fit on ``X_train`` and return its centred, L2-normalised vectors.

        Args:
            X_train (np.ndarray): Float array of shape (n_train, d).

        Returns:
            np.ndarray: Float32 array of shape (n_train, d) with unit-norm rows.
        """
        return self.fit(X_train).transform(X_train)


def add_length_feature(X, length, train_length, weight=1.0):
    """Append the train-standardised true beat length as one extra feature column.

    Args:
        X (np.ndarray): Float array of shape (n_samples, d), beat representations.
        length (np.ndarray): Numeric array of shape (n_samples,), beat lengths for ``X``.
        train_length (np.ndarray): Numeric array of shape (n_train,), training beat lengths
            used to compute mean and std.
        weight (float): Scaling multiplier applied to the standardised length column.

    Returns:
        np.ndarray: Float32 array of shape (n_samples, d + 1).
    """
    mu, sd = train_length.mean(), train_length.std()
    z = weight * (length - mu) / max(float(sd), 1e-8)
    return np.hstack([X, z[:, None]]).astype(np.float32)


def cosine_similarity(A, B):
    """Compute pairwise cosine similarities between two L2-normalised matrices.

    Args:
        A (np.ndarray): Float array of shape (n_ref, d), L2-normalised reference vectors.
        B (np.ndarray): Float array of shape (n_query, d), L2-normalised query vectors.

    Returns:
        np.ndarray: Float array of shape (n_query, n_ref), dot-product similarities ``B @ A.T``.
    """
    return B @ A.T
