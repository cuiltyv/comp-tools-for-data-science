"""Step 7 / Experiment E4: semi-supervised ECG heartbeat classification on the kNN graph.

Compares labels-only baselines (kNN and logistic regression) against graph label propagation
and Louvain community voting under 1%, 5%, and 10% training label budgets across multiple seeds.

Run from the repository root (after E2 graphs and optionally E3 Louvain partitions are saved):
    python -m src.semi_supervised
"""
import argparse

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src import config
from src.distance import Normaliser
from src.embeddings import load_embedding
from src.graph_utils import prepare_graph
from src.louvain import louvain_clustering
from src.lsh import SimHashLSH, load_graph


def sample_label_mask(y: np.ndarray, fraction: float, seed: int = config.SEED) -> np.ndarray:
    """Draw a stratified boolean mask revealing ``fraction`` of training labels.

    Args:
        y (np.ndarray): Int array of shape (n_train,), training class labels.
        fraction (float): Fraction of training beats to reveal (e.g., 0.01, 0.05, 0.10).
        seed (int): Random seed for reproducible mask sampling.

    Returns:
        np.ndarray: Boolean array of shape (n_train,), True on revealed training beats.
    """
    idx = np.arange(len(y))
    revealed, _ = train_test_split(idx, train_size=fraction, stratify=y, random_state=seed)
    mask = np.zeros(len(y), dtype=bool)
    mask[revealed] = True
    return mask


def labels_only_knn(
    Z_train: np.ndarray,
    y_train: np.ndarray,
    labeled_mask: np.ndarray,
    Z_query: np.ndarray,
    k: int = 5,
    n_classes: int = len(config.CLASS_NAMES),
) -> np.ndarray:
    """Predict query classes using cosine kNN over revealed training beats only (no graph).

    Args:
        Z_train (np.ndarray): Float array of shape (n_train, d), training representations.
        y_train (np.ndarray): Int array of shape (n_train,), training labels.
        labeled_mask (np.ndarray): Bool array of shape (n_train,), revealed training beats.
        Z_query (np.ndarray): Float array of shape (n_query, d), query representations.
        k (int): Number of revealed training neighbours to vote.
        n_classes (int): Total number of classes.

    Returns:
        np.ndarray: Int64 array of shape (n_query,), predicted class labels.
    """
    norm = Normaliser().fit(Z_train[labeled_mask])
    ref = norm.transform(Z_train[labeled_mask])        # (n_labeled, d)
    ref_y = y_train[labeled_mask]                      # (n_labeled,)
    qry = norm.transform(Z_query)                      # (n_query, d)
    k = min(k, len(ref))

    sims = qry @ ref.T                                 # (n_query, n_labeled)
    top = np.argpartition(-sims, k - 1, axis=1)[:, :k]
    top_sims = np.maximum(np.take_along_axis(sims, top, axis=1), 0.0)
    top_labels = ref_y[top]

    scores = np.zeros((len(qry), n_classes), dtype=np.float64)
    for c in range(n_classes):
        scores[:, c] = (top_sims * (top_labels == c)).sum(axis=1)
    # Break all-zero ties with the nearest single revealed beat
    no_pos = scores.sum(axis=1) == 0
    if no_pos.any():
        nearest = np.argmax(sims[no_pos], axis=1)
        scores[no_pos, ref_y[nearest]] = 1.0
    return np.argmax(scores, axis=1).astype(np.int64)


def labels_only_logreg(
    Z_train: np.ndarray,
    y_train: np.ndarray,
    labeled_mask: np.ndarray,
    Z_query: np.ndarray,
    seed: int = config.SEED,
) -> np.ndarray:
    """Predict query classes with logistic regression fitted only on revealed training beats.

    Args:
        Z_train (np.ndarray): Float array of shape (n_train, d), training representations.
        y_train (np.ndarray): Int array of shape (n_train,), training labels.
        labeled_mask (np.ndarray): Bool array of shape (n_train,), revealed training beats.
        Z_query (np.ndarray): Float array of shape (n_query, d), query representations.
        seed (int): Random seed for ``LogisticRegression``.

    Returns:
        np.ndarray: Int64 array of shape (n_query,), predicted class labels.
    """
    scaler = StandardScaler().fit(Z_train[labeled_mask])
    clf = LogisticRegression(max_iter=2000, random_state=seed)
    clf.fit(scaler.transform(Z_train[labeled_mask]), y_train[labeled_mask])
    return clf.predict(scaler.transform(Z_query)).astype(np.int64)


def label_propagation(
    adjacency,
    y_train: np.ndarray,
    labeled_mask: np.ndarray,
    n_classes: int = len(config.CLASS_NAMES),
    max_iter: int = 100,
    tol: float = 1e-4,
) -> np.ndarray:
    """Spread revealed training labels along weighted graph edges until convergence.

    Clamps revealed nodes to their one-hot labels after every step; hidden training labels
    never enter the computation.

    Args:
        adjacency (scipy.sparse.spmatrix): Weighted training graph of shape (n_train, n_train).
        y_train (np.ndarray): Int array of shape (n_train,), training labels (only ``labeled_mask`` read).
        labeled_mask (np.ndarray): Bool array of shape (n_train,), revealed training nodes.
        n_classes (int): Number of classes (default 5).
        max_iter (int): Maximum propagation iterations.
        tol (float): Early-stopping infinity-norm tolerance on score updates.

    Returns:
        np.ndarray: Float64 array of shape (n_train, n_classes), propagated class scores per node.
    """
    graph = prepare_graph(adjacency)
    degrees = np.asarray(graph.sum(axis=1)).ravel()
    inv_deg = np.where(degrees > 0, 1.0 / np.where(degrees > 0, degrees, 1.0), 0.0)
    P = sparse.diags(inv_deg) @ graph                  # Row-normalised transition matrix (n_train, n_train)

    Y0 = np.zeros((graph.shape[0], n_classes), dtype=np.float64)
    revealed = np.flatnonzero(labeled_mask)
    Y0[revealed, y_train[revealed]] = 1.0

    F = Y0.copy()
    for _ in range(max_iter):
        F_next = P @ F
        F_next[revealed] = Y0[revealed]
        if np.max(np.abs(F_next - F)) < tol:
            F = F_next
            break
        F = F_next
    return F


def community_vote(
    community_labels: np.ndarray,
    y_train: np.ndarray,
    labeled_mask: np.ndarray,
    n_classes: int = len(config.CLASS_NAMES),
) -> np.ndarray:
    """Assign each training node a one-hot score for the majority revealed class in its community.

    Communities with no revealed members receive all-zero rows so downstream prediction can
    apply a consistent fallback.

    Args:
        community_labels (np.ndarray): Int array of shape (n_train,), unsupervised community IDs.
        y_train (np.ndarray): Int array of shape (n_train,), training labels (only ``labeled_mask`` read).
        labeled_mask (np.ndarray): Bool array of shape (n_train,), revealed training nodes.
        n_classes (int): Number of classes (default 5).

    Returns:
        np.ndarray: Float64 array of shape (n_train, n_classes), community vote scores per node.
    """
    community_labels = np.asarray(community_labels)
    scores = np.zeros((len(community_labels), n_classes), dtype=np.float64)
    revealed_idx = np.flatnonzero(labeled_mask)
    revealed_comms = community_labels[revealed_idx]
    revealed_y = y_train[revealed_idx]

    for cid in np.unique(revealed_comms):
        if cid < 0:
            continue
        counts = np.bincount(revealed_y[revealed_comms == cid], minlength=n_classes)
        winner = int(np.argmax(counts))
        scores[community_labels == cid, winner] = 1.0
    return scores


def predict_from_lsh_neighbors(
    nbr_ids: np.ndarray,
    nbr_sims: np.ndarray,
    train_scores: np.ndarray,
    fallback_preds: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Classify held-out beats by aggregating positive-weight training-neighbour class scores.

    Args:
        nbr_ids (np.ndarray): Int array of shape (n_query, k), training neighbour IDs (-1 if missing).
        nbr_sims (np.ndarray): Float array of shape (n_query, k), cosine similarities.
        train_scores (np.ndarray): Float array of shape (n_train, n_classes), training node scores.
        fallback_preds (np.ndarray): Int array of shape (n_query,), fallback predictions used when
            a query has no positive-weight scored neighbours.

    Returns:
        tuple[np.ndarray, float]:
            - preds: Int64 array of shape (n_query,), predicted class labels.
            - fallback_rate: Fraction of queries that used ``fallback_preds``.
    """
    n_query, n_classes = len(nbr_ids), train_scores.shape[1]
    query_scores = np.zeros((n_query, n_classes), dtype=np.float64)

    for i in range(n_query):
        valid = (nbr_ids[i] >= 0) & (nbr_sims[i] > 0)
        if valid.any():
            weights = nbr_sims[i, valid]
            query_scores[i] = weights @ train_scores[nbr_ids[i, valid]]

    no_signal = query_scores.sum(axis=1) <= 0
    preds = np.argmax(query_scores, axis=1).astype(np.int64)
    preds[no_signal] = fallback_preds[no_signal]
    return preds, float(no_signal.mean())


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute macro-F1 and per-class recalls (never relying on plain accuracy).

    Args:
        y_true (np.ndarray): Int array of shape (n_samples,), ground-truth class labels.
        y_pred (np.ndarray): Int array of shape (n_samples,), predicted class labels.

    Returns:
        dict[str, float]: Keys 'macro_f1' and 'recall_N' .. 'recall_Q'.
    """
    recalls = recall_score(y_true, y_pred, labels=range(len(config.CLASS_NAMES)), average=None, zero_division=0)
    result = {"macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0))}
    for name, r in zip(config.CLASS_NAMES, recalls):
        result[f"recall_{name}"] = float(r)
    return result


def run_e4(
    names: list[str],
    eval_split: str = "val",
    graph_suffix: str = "k10_union",
    budgets: tuple[float, ...] = (0.01, 0.05, 0.10),
    seeds: tuple[int, ...] = (42, 43, 44),
    num_bands: int = 16,
    bits_per_band: int = 16,
    k: int = 10,
) -> tuple[pd.DataFrame, dict]:
    """Run the full E4 semi-supervised benchmark across representations, budgets, and seeds.

    Uses identical stratified label masks across all methods and representations for each
    ``(budget, seed)`` pair, and attaches ``eval_split`` beats via the frozen training LSH index.

    Args:
        names (list[str]): Representation names (e.g., ['raw', 'pca_32', 'ae_32']).
        eval_split (str): Evaluation split ('val' for model development, 'test' once at the end).
        graph_suffix (str): Saved training graph suffix in ``data/graphs/``.
        budgets (tuple[float, ...]): Label budget fractions (default 1%, 5%, 10%).
        seeds (tuple[int, ...]): Random seeds for repeated mask sampling (at least 3).
        num_bands (int): SimHash bands for held-out query attachment.
        bits_per_band (int): SimHash bits per band for held-out query attachment.
        k (int): Neighbours queried when attaching held-out beats.

    Returns:
        tuple[pd.DataFrame, dict]:
            - results: Per-run metrics table.
            - best_5pct: Metadata and predictions for the highest macro-F1 run at 5% budget
              (used to plot the confusion matrix).
    """
    _, y_train_ref = load_embedding(names[0], "train")
    masks = {(b, s): sample_label_mask(y_train_ref, b, seed=s) for b in budgets for s in seeds}

    rows = []
    best_5pct = {"macro_f1": -1.0}

    for name in names:
        Z_train, y_train = load_embedding(name, "train")
        Z_eval, y_eval = load_embedding(name, eval_split)
        A = load_graph(f"{name}_{graph_suffix}")

        # Load saved Louvain partition from E3 if present, otherwise compute once
        louvain_path = config.ROOT / "results" / "clustering" / f"{name}_louvain_gamma1.0.npz"
        if louvain_path.is_file():
            comm_labels = np.load(louvain_path)["labels"]
        else:
            comm_labels = louvain_clustering(A, resolution=1.0, seed=config.SEED).labels

        # Fit frozen training LSH index once and attach held-out queries
        lsh_index = SimHashLSH(num_bands=num_bands, bits_per_band=bits_per_band, seed=config.SEED).fit(Z_train)
        nbr_ids, nbr_sims = lsh_index.kneighbors(Z_eval, k=k)
        print(f"\n[E4] {name} ({eval_split}): attached {len(Z_eval)} beats via LSH")

        for budget in budgets:
            for seed in seeds:
                mask = masks[(budget, seed)]

                knn_preds = labels_only_knn(Z_train, y_train, mask, Z_eval, k=5)
                lr_preds = labels_only_logreg(Z_train, y_train, mask, Z_eval, seed=seed)

                lp_scores = label_propagation(A, y_train, mask)
                lp_preds, lp_fb = predict_from_lsh_neighbors(nbr_ids, nbr_sims, lp_scores, fallback_preds=knn_preds)

                cv_scores = community_vote(comm_labels, y_train, mask)
                cv_preds, cv_fb = predict_from_lsh_neighbors(nbr_ids, nbr_sims, cv_scores, fallback_preds=knn_preds)

                method_outputs = [
                    ("knn_labels_only", knn_preds, 0.0),
                    ("logreg_labels_only", lr_preds, 0.0),
                    ("label_propagation", lp_preds, lp_fb),
                    ("community_vote", cv_preds, cv_fb),
                ]
                for method, preds, fb_rate in method_outputs:
                    metrics = classification_metrics(y_eval, preds)
                    rows.append({
                        "representation": name,
                        "split": eval_split,
                        "method": method,
                        "budget": budget,
                        "seed": seed,
                        "n_labeled": int(mask.sum()),
                        "fallback_rate": fb_rate,
                        **metrics,
                    })
                    if np.isclose(budget, 0.05) and metrics["macro_f1"] > best_5pct["macro_f1"]:
                        best_5pct = {
                            "representation": name,
                            "method": method,
                            "seed": seed,
                            "macro_f1": metrics["macro_f1"],
                            "y_true": y_eval,
                            "y_pred": preds,
                        }

    return pd.DataFrame(rows), best_5pct


def plot_f1_vs_budget(results: pd.DataFrame, split: str = "val") -> None:
    """Plot macro-F1 (mean ± std across seeds) versus label budget, one panel per representation.

    Args:
        results (pd.DataFrame): Output metrics DataFrame from :func:`run_e4`.
        split (str): Split name included in title and output filename.

    Returns:
        None
    """
    import matplotlib.pyplot as plt

    reps = list(results["representation"].unique())
    fig, axes = plt.subplots(1, len(reps), figsize=(5 * len(reps), 4), sharey=True, layout="constrained")
    if len(reps) == 1:
        axes = [axes]

    summary = results.groupby(["representation", "method", "budget"])["macro_f1"].agg(["mean", "std"]).reset_index()
    for ax, rep in zip(axes, reps):
        sub = summary[summary["representation"] == rep]
        for method, grp in sub.groupby("method"):
            grp = grp.sort_values("budget")
            pct = grp["budget"] * 100
            ax.errorbar(pct, grp["mean"], yerr=grp["std"].fillna(0.0), marker="o", capsize=3, label=method)
        ax.set(title=rep, xlabel="Revealed training labels (%)", ylim=(0, 1.02))
        ax.set_xticks(sorted(sub["budget"].unique() * 100))
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)

    axes[0].set_ylabel("Macro-F1")
    fig.suptitle(f"E4: Semi-supervised macro-F1 vs label budget ({split})")
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIG_DIR / f"e4_macro_f1_vs_budget_{split}.png", dpi=150)
    plt.close(fig)


def plot_confusion_matrix(best_run: dict, split: str = "val") -> None:
    """Save a row-normalised confusion matrix plot for the best method at 5% labels.

    Args:
        best_run (dict): Dictionary with keys 'y_true', 'y_pred', 'representation', 'method', 'macro_f1'.
        split (str): Split name included in title and output filename.

    Returns:
        None
    """
    import matplotlib.pyplot as plt

    cm = confusion_matrix(best_run["y_true"], best_run["y_pred"], labels=range(len(config.CLASS_NAMES)))
    row_sums = cm.sum(axis=1, keepdims=True).clip(min=1)
    cm_norm = cm / row_sums

    fig, ax = plt.subplots(figsize=(5.5, 4.5), layout="constrained")
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    fig.colorbar(im, ax=ax, label="Row-normalised recall")
    ticks = np.arange(len(config.CLASS_NAMES))
    ax.set(
        xticks=ticks, yticks=ticks,
        xticklabels=config.CLASS_NAMES, yticklabels=config.CLASS_NAMES,
        xlabel="Predicted class", ylabel="True class",
        title=f"5% labels ({split}): {best_run['representation']} + {best_run['method']}\n"
              f"macro-F1={best_run['macro_f1']:.3f}",
    )
    for i in range(len(config.CLASS_NAMES)):
        for j in range(len(config.CLASS_NAMES)):
            color = "white" if cm_norm[i, j] > 0.5 else "black"
            ax.text(j, i, f"{cm[i, j]}\n({cm_norm[i, j]:.0%})", ha="center", va="center", color=color, fontsize=8)

    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIG_DIR / f"e4_confusion_matrix_5pct_{split}.png", dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    """CLI entry point to run Experiment E4 and save CSV summaries and report figures.

    Args:
        argv (list[str] | None): Optional CLI argument list (uses sys.argv if None).

    Returns:
        None
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--names", nargs="+", default=["raw", "pca_32", "ae_32"])
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--graph-suffix", default="k10_union")
    parser.add_argument("--budgets", nargs="+", type=float, default=[0.01, 0.05, 0.10])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--bands", type=int, default=16)
    parser.add_argument("--bits", type=int, default=16)
    parser.add_argument("--k", type=int, default=10)
    args = parser.parse_args(argv)

    results, best_5pct = run_e4(
        args.names,
        eval_split=args.split,
        graph_suffix=args.graph_suffix,
        budgets=tuple(args.budgets),
        seeds=tuple(args.seeds),
        num_bands=args.bands,
        bits_per_band=args.bits,
        k=args.k,
    )

    out_dir = config.ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(out_dir / f"e4_semi_supervised_{args.split}.csv", index=False)

    summary = (
        results.groupby(["representation", "method", "budget"])[
            ["macro_f1", "recall_S", "recall_F", "fallback_rate"]
        ]
        .agg(["mean", "std"])
        .round(4)
    )
    summary.to_csv(out_dir / f"e4_summary_{args.split}.csv")
    print(f"\nE4 summary ({args.split}):")
    print(summary.to_string())

    plot_f1_vs_budget(results, split=args.split)
    if "y_true" in best_5pct:
        plot_confusion_matrix(best_5pct, split=args.split)


if __name__ == "__main__":
    main()
