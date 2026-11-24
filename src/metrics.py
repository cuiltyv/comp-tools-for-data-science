"""Shared evaluation metrics for scoring representations consistently (experiment E1)."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score
from sklearn.preprocessing import StandardScaler

from src import config
from src.lsh import exact_knn


def neighbour_purity(Z_train, y_train, Z_query, y_query, k=10):
    """Compute the share of each query's k nearest training neighbours sharing its label.

    Args:
        Z_train (np.ndarray): Float array of shape (n_train, d), training representations.
        y_train (np.ndarray): Int array of shape (n_train,), training class labels.
        Z_query (np.ndarray): Float array of shape (n_query, d), query representations.
        y_query (np.ndarray): Int array of shape (n_query,), query class labels.
        k (int): Number of nearest training neighbours to inspect.

    Returns:
        pd.Series: Mean purity for each class in ``config.CLASS_NAMES`` plus their
            unweighted mean under the key 'macro'.
    """
    idx, _ = exact_knn(Z_train, Z_query, k)
    same = (y_train[idx] == y_query[:, None]).mean(axis=1)
    per_class = {name: same[y_query == c].mean() for c, name in enumerate(config.CLASS_NAMES)}
    per_class["macro"] = np.mean(list(per_class.values()))
    return pd.Series(per_class)


def linear_probe(Z_train, y_train, Z_query, y_query, seed=config.SEED):
    """Fit a logistic regression diagnostic on all training labels and score on queries.

    Args:
        Z_train (np.ndarray): Float array of shape (n_train, d), training representations.
        y_train (np.ndarray): Int array of shape (n_train,), training class labels.
        Z_query (np.ndarray): Float array of shape (n_query, d), query representations.
        y_query (np.ndarray): Int array of shape (n_query,), query class labels.
        seed (int): Random seed for ``LogisticRegression``.

    Returns:
        pd.Series: Per-class recalls ('recall_N', ..., 'recall_Q') and 'macro_f1'.
    """
    scaler = StandardScaler().fit(Z_train)
    clf = LogisticRegression(max_iter=2000, random_state=seed)
    clf.fit(scaler.transform(Z_train), y_train)
    pred = clf.predict(scaler.transform(Z_query))
    recalls = recall_score(y_query, pred, labels=range(len(config.CLASS_NAMES)), average=None, zero_division=0)
    result = {f"recall_{name}": r for name, r in zip(config.CLASS_NAMES, recalls)}
    result["macro_f1"] = f1_score(y_query, pred, average="macro")
    return pd.Series(result)
