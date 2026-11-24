"""Experiment E3: run Louvain and spectral clustering on saved training kNN graphs.

Run from the repository root after E2 has saved graphs in ``data/graphs/``:
    python -m src.run_e3_clustering
"""
import argparse
import time

import networkx as nx
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import train_test_split

from src import config
from src.data import load_split
from src.distance import Normaliser
from src.embeddings import load_embedding
from src.graph_utils import community_summary, evaluate_partition, graph_summary, prepare_graph
from src.louvain import louvain_clustering
from src.lsh import load_graph
from src.spectral import spectral_clustering


def select_spectral_subgraph(adjacency, y: np.ndarray, max_nodes: int = 20_000, seed: int = config.SEED):
    """Select a connected subgraph for spectral clustering (stratified subsample if larger than ``max_nodes``).

    Matches the PDF p. 13 fallback for large or disconnected kNN graphs: take the largest
    connected component, stratify-subsample to ``max_nodes`` if needed, and keep the resulting
    largest connected component so sparse ``eigsh`` stays well-conditioned and fast.

    Args:
        adjacency (scipy.sparse.spmatrix): Sparse adjacency matrix of shape (n_nodes, n_nodes).
        y (np.ndarray): Int array of shape (n_nodes,), class labels used only for stratified subsampling.
        max_nodes (int): Maximum number of nodes passed to spectral clustering.
        seed (int): Random seed for stratified subsampling.

    Returns:
        tuple[scipy.sparse.csr_matrix, np.ndarray]:
            - sub_graph: Connected CSR adjacency matrix of shape (n_sub, n_sub).
            - node_ids: Int64 array of shape (n_sub,), original row indices in ``adjacency``.
    """
    graph = prepare_graph(adjacency)
    _, comp = connected_components(graph, directed=False)
    largest = int(np.argmax(np.bincount(comp)))
    node_ids = np.flatnonzero(comp == largest)

    if len(node_ids) > max_nodes:
        node_ids, _ = train_test_split(
            node_ids, train_size=max_nodes, stratify=y[node_ids], random_state=seed,
        )
        node_ids = np.sort(node_ids)
        sub = graph[node_ids][:, node_ids]
        _, sub_comp = connected_components(sub, directed=False)
        largest_sub = int(np.argmax(np.bincount(sub_comp)))
        node_ids = node_ids[sub_comp == largest_sub]

    return graph[node_ids][:, node_ids].tocsr(), node_ids


def networkx_louvain(adjacency, resolution: float = 1.0, seed: int = config.SEED) -> tuple[np.ndarray, float]:
    """Run NetworkX's reference Louvain implementation on the same weighted graph.

    Args:
        adjacency (scipy.sparse.spmatrix): Sparse adjacency matrix of shape (n_nodes, n_nodes).
        resolution (float): Modularity resolution gamma.
        seed (int): Random seed.

    Returns:
        tuple[np.ndarray, float]:
            - labels: Int64 array of shape (n_nodes,), community IDs.
            - elapsed: Runtime in seconds.
    """
    G = nx.from_scipy_sparse_array(prepare_graph(adjacency))
    t0 = time.perf_counter()
    communities = nx.community.louvain_communities(G, resolution=resolution, seed=seed)
    elapsed = time.perf_counter() - t0
    labels = np.empty(adjacency.shape[0], dtype=np.int64)
    for cid, nodes in enumerate(communities):
        labels[list(nodes)] = cid
    return labels, elapsed


def run_clustering_experiments(
    names: list[str],
    graph_suffix: str = "k10_union",
    resolutions: tuple[float, ...] = (0.5, 1.0, 1.5, 2.0),
    spectral_ks: tuple[int, ...] = (5, 10, 15),
    seeds: tuple[int, ...] = (42, 43, 44),
    max_spectral_nodes: int = 20_000,
) -> pd.DataFrame:
    """Run Louvain, NetworkX Louvain, and spectral clustering sweeps across representations.

    Saves the default ``gamma=1.0, seed=seeds[0]`` Louvain partition for each representation to
    ``results/clustering/<name>_louvain_gamma1.0.npz`` for reuse in E4 community voting.

    Args:
        names (list[str]): Representation names (e.g., ['raw', 'pca_32', 'ae_32']).
        graph_suffix (str): Suffix after ``<name>_`` in ``data/graphs/`` (e.g., 'k10_union').
        resolutions (tuple[float, ...]): Louvain resolution values gamma to test.
        spectral_ks (tuple[int, ...]): Cluster counts k for spectral clustering.
        seeds (tuple[int, ...]): Random seeds for stability checks.
        max_spectral_nodes (int): Node cap for spectral clustering subgraph.

    Returns:
        pd.DataFrame: Metrics table covering all runs.
    """
    out_dir = config.ROOT / "results" / "clustering"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    for name in names:
        Z_train, y_train = load_embedding(name, "train")
        Z_norm = Normaliser().fit_transform(Z_train)
        A = load_graph(f"{name}_{graph_suffix}")
        print(f"\n[E3] {name}_{graph_suffix}: {graph_summary(A)}")

        # 1. Custom Louvain sweep
        for seed in seeds:
            for gamma in resolutions:
                t0 = time.perf_counter()
                res = louvain_clustering(A, resolution=gamma, seed=seed)
                elapsed = time.perf_counter() - t0
                scores = evaluate_partition(A, res.labels, y_true=y_train, features=Z_norm)
                rows.append({
                    "representation": name, "method": "louvain", "param": gamma, "seed": seed,
                    "runtime_seconds": elapsed, "q_gamma": res.modularity, "converged": res.converged,
                    **scores,
                })
                print(f"  louvain  gamma={gamma:<3} seed={seed} | clusters={scores['n_clusters']:<4} "
                      f"Q={scores['modularity']:.3f} ARI={scores['ari']:.3f} NMI={scores['nmi']:.3f} ({elapsed:.1f}s)")
                if gamma == 1.0 and seed == seeds[0]:
                    np.savez_compressed(out_dir / f"{name}_louvain_gamma1.0.npz", labels=res.labels)

        # 2. NetworkX reference Louvain at gamma=1.0
        nx_labels, nx_elapsed = networkx_louvain(A, resolution=1.0, seed=seeds[0])
        nx_scores = evaluate_partition(A, nx_labels, y_true=y_train, features=Z_norm)
        rows.append({
            "representation": name, "method": "louvain_networkx", "param": 1.0, "seed": seeds[0],
            "runtime_seconds": nx_elapsed, "q_gamma": nx_scores["modularity"], "converged": True,
            **nx_scores,
        })
        print(f"  nx_louv  gamma=1.0 seed={seeds[0]} | clusters={nx_scores['n_clusters']:<4} "
              f"Q={nx_scores['modularity']:.3f} ARI={nx_scores['ari']:.3f} NMI={nx_scores['nmi']:.3f} ({nx_elapsed:.1f}s)")

        # 3. Spectral clustering on connected subgraph (with stratified cap if large)
        sub_A, node_ids = select_spectral_subgraph(A, y_train, max_nodes=max_spectral_nodes, seed=seeds[0])
        sub_coverage = len(node_ids) / A.shape[0]
        for seed in seeds:
            for k in spectral_ks:
                t0 = time.perf_counter()
                res = spectral_clustering(sub_A, n_clusters=k, seed=seed)
                elapsed = time.perf_counter() - t0
                scores = evaluate_partition(sub_A, res.labels, y_true=y_train[node_ids], features=Z_norm[node_ids])
                scores["coverage"] = float(sub_coverage * scores["coverage"])
                rows.append({
                    "representation": name, "method": "spectral", "param": k, "seed": seed,
                    "runtime_seconds": elapsed, "q_gamma": scores["modularity"], "converged": True,
                    **scores,
                })
                print(f"  spectral k={k:<5} seed={seed} | cov={scores['coverage']:.2f} "
                      f"Q={scores['modularity']:.3f} ARI={scores['ari']:.3f} NMI={scores['nmi']:.3f} ({elapsed:.1f}s)")

    return pd.DataFrame(rows)


def plot_communities(name: str, top_n: int = 8) -> None:
    """Plot mean ECG waveforms of the largest Louvain communities coloured by majority class.

    Args:
        name (str): Representation name whose saved ``gamma=1.0`` Louvain partition will be plotted.
        top_n (int): Number of largest communities to display.

    Returns:
        None
    """
    import matplotlib.pyplot as plt

    path = config.ROOT / "results" / "clustering" / f"{name}_louvain_gamma1.0.npz"
    labels = np.load(path)["labels"]
    beats, y_train = load_split("train", variant=config.INPUT_VARIANT)
    summary = community_summary(labels, beats, y_true=y_train)

    order = np.argsort(-summary["sizes"])[:top_n]
    n_show = len(order)
    ncols = min(4, n_show)
    nrows = int(np.ceil(n_show / ncols))
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    time_axis = np.arange(beats.shape[1]) / config.FS

    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3 * nrows), sharey=True, squeeze=False, layout="constrained")
    for ax, idx in zip(axes.ravel(), order):
        counts = summary["label_counts"][idx]
        total = summary["sizes"][idx]
        maj_pos = int(np.argmax(counts))
        maj_class = int(summary["classes"][maj_pos])
        purity = counts[maj_pos] / total
        cid = summary["community_ids"][idx]

        ax.plot(time_axis, summary["mean_beats"][idx], color=colors[maj_class % len(colors)], linewidth=2)
        ax.set(
            title=f"C{cid} (n={total}) | {config.CLASS_NAMES[maj_class]} {purity:.0%}",
            xlabel="Seconds",
        )
        ax.grid(alpha=0.25)

    for ax in axes.ravel()[n_show:]:
        ax.axis("off")

    axes[0, 0].set_ylabel("Z-scored amplitude")
    fig.suptitle(f"E3: Top {n_show} Louvain communities on {name} (coloured by majority class)")
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIG_DIR / f"e3_louvain_communities_{name}.png", dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    """CLI entry point to run Experiment E3 clustering sweeps and save community plots.

    Args:
        argv (list[str] | None): Optional CLI argument list (uses sys.argv if None).

    Returns:
        None
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--names", nargs="+", default=["raw", "pca_32", "ae_32"])
    parser.add_argument("--graph-suffix", default="k10_union", help="Graph filename suffix after '<name>_'.")
    parser.add_argument("--resolutions", nargs="+", type=float, default=[0.5, 1.0, 1.5, 2.0])
    parser.add_argument("--spectral-ks", nargs="+", type=int, default=[5, 10, 15])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--max-spectral-nodes", type=int, default=20_000)
    args = parser.parse_args(argv)

    df = run_clustering_experiments(
        args.names,
        graph_suffix=args.graph_suffix,
        resolutions=tuple(args.resolutions),
        spectral_ks=tuple(args.spectral_ks),
        seeds=tuple(args.seeds),
        max_spectral_nodes=args.max_spectral_nodes,
    )
    out_csv = config.ROOT / "results" / "e3_clustering_metrics.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"\nSaved E3 metrics to {out_csv}")

    if 1.0 in args.resolutions:
        for name in args.names:
            plot_communities(name)


if __name__ == "__main__":
    main()
