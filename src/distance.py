"""One distance convention for the whole project

Every representation (raw window, PCA, autoencoder, contrastive) goes through
`Normaliser` before LSH, the exact kNN, neighbour purity or the graph. That way
Run A, B and C differ only in the representation, never in how distance is measured.

Convention: cosine similarity on train-mean-centred, L2-normalised vectors.
After this transform, cosine similarity is a plain dot product and
SimHash (random hyperplanes through the origin) approximates exactly this angle.
"""
import numpy as np

from src import config


def l2_normalise(X):
    """Scale each row to length 1 (all-zero rows stay zero)."""
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (X / norms).astype(np.float32)


class Normaliser:
    """Fit on train only, then apply the same transform to train, val and test.

    center=True subtracts the train mean per feature. Without it, the beats all sit
    in a narrow cone, so random hyperplanes through the origin split them poorly.
    """

    def __init__(self, center=config.CENTER):
        self.center = center
        self.mean = None

    def fit(self, X_train):
        X_train = self._validate(X_train)
        if len(X_train) == 0:
            raise ValueError("training vectors must not be empty")
        self.mean = X_train.mean(axis=0) if self.center else np.zeros(X_train.shape[1])
        return self

    def transform(self, X):
        if self.mean is None:
            raise RuntimeError("call fit(X_train) first")
        X = self._validate(X)
        if X.shape[1] != len(self.mean):
            raise ValueError("query and training feature dimensions must match")
        return l2_normalise(X - self.mean)

    def fit_transform(self, X_train):
        return self.fit(X_train).transform(X_train)

    @staticmethod
    def _validate(X):
        if np.iscomplexobj(X):
            raise ValueError("vectors must be real")
        X = np.asarray(X)
        if X.ndim != 2 or X.shape[1] == 0 or not np.isfinite(X).all():
            raise ValueError("vectors must be a finite (n_samples, n_features) array")
        return X


def add_length_feature(X, length, train_length, weight=1.0):
    """Append the standardised true beat length as one extra column.

    The Kaggle beats span R peak -> 1.2 x local median RR, so length carries heart-rate
    information that the 50-sample window drops. Standardise with TRAIN statistics.
    """
    mu, sd = train_length.mean(), train_length.std()
    z = weight * (length - mu) / max(float(sd), 1e-8)
    return np.hstack([X, z[:, None]]).astype(np.float32)


def cosine_similarity(A, B):
    """Cosine similarity between rows of A and rows of B, both already normalised."""
    return B @ A.T
