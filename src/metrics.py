"""Shared evaluation metrics, so every representation is scored the same way (experiment E1)."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score
from sklearn.preprocessing import StandardScaler

from src import config
from src.lsh import exact_knn


def neighbour_purity(Z_train, y_train, Z_query, y_query, k=10):
    """Share of each query's k nearest training beats with the same label.
    Returns a Series: one value per class (N, S, V, F, Q) and their unweighted mean ("macro")."""
    idx, _ = exact_knn(Z_train, Z_query, k)
    same = (y_train[idx] == y_query[:, None]).mean(axis=1)
    per_class = {name: same[y_query == c].mean() for c, name in enumerate(config.CLASS_NAMES)}
    per_class["macro"] = np.mean(list(per_class.values()))
    return pd.Series(per_class)


def linear_probe(Z_train, y_train, Z_query, y_query, seed=config.SEED):
    """Logistic regression on ALL training labels -> macro-F1 and per-class recall.
    A diagnostic of how linearly separable the classes are, not the main result."""
    scaler = StandardScaler().fit(Z_train)
    clf = LogisticRegression(max_iter=2000, random_state=seed)
    clf.fit(scaler.transform(Z_train), y_train)
    pred = clf.predict(scaler.transform(Z_query))
    recalls = recall_score(y_query, pred, labels=range(5), average=None, zero_division=0)
    result = {f"recall_{name}": r for name, r in zip(config.CLASS_NAMES, recalls)}
    result["macro_f1"] = f1_score(y_query, pred, average="macro")
    return pd.Series(result)
