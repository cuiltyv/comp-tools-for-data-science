"""Experiment E2: benchmark SimHash LSH against exact kNN and build saved training graphs.

Run from the repository root:
    python -m src.run_e2_lsh
"""
import argparse
import time

import numpy as np
import pandas as pd

from src import config
from src.embeddings import load_embedding
from src.graph_utils import graph_summary
from src.lsh import SimHashLSH, build_knn_graph, exact_knn, neighbour_recall, save_graph

# Default (num_bands, bits_per_band) sweep around the 16 x 16 starting point
DEFAULT_LSH_GRID = [
    (8, 6), (16, 8), (32, 10),
    (8, 12), (16, 12), (32, 12),
    (8, 16), (16, 16), (32, 16),
    (16, 20), (32, 20),
]


def benchmark_lsh(
    names: list[str],
    grid: list[tuple[int, int]] = DEFAULT_LSH_GRID,
    ks: tuple[int, ...] = (10, 15, 20),
    n_queries: int = 2000,
    seed: int = config.SEED,
) -> pd.DataFrame:
    """Compare SimHash LSH settings against exact kNN on a fixed validation query sample.

    Exact kNN is computed once per representation at ``max(ks)`` and sliced for smaller k.

    Args:
        names (list[str]): Representation names (e.g., ['raw', 'pca_32', 'ae_32']).
        grid (list[tuple[int, int]]): List of (num_bands, bits_per_band) pairs to sweep.
        ks (tuple[int, ...]): Neighbour counts to score (e.g., (10, 15, 20)).
        n_queries (int): Number of validation queries sampled (uses all val beats if smaller).
        seed (int): Random seed for query sampling and LSH hyperplanes.

    Returns:
        pd.DataFrame: Benchmark table with columns for LSH settings, recall, timings,
            candidate counts, and missing-neighbour rates.
    """
    max_k = max(ks)
    rng = np.random.default_rng(seed)
    query_idx = None
    rows = []

    for name in names:
        Z_train, _ = load_embedding(name, "train")
        Z_val, _ = load_embedding(name, "val")
        if query_idx is None:
            size = min(n_queries, len(Z_val))
            query_idx = np.sort(rng.choice(len(Z_val), size=size, replace=False))
        Z_query = Z_val[query_idx]

        t0 = time.perf_counter()
        exact_ids, _ = exact_knn(Z_train, Z_query, k=max_k)
        exact_seconds = time.perf_counter() - t0
        print(f"[E2] {name}: exact kNN on {len(Z_query)} val queries took {exact_seconds:.2f}s")

        for num_bands, bits_per_band in grid:
            index = SimHashLSH(num_bands=num_bands, bits_per_band=bits_per_band, seed=seed).fit(Z_train)
            lsh_ids, _ = index.kneighbors(Z_query, k=max_k)
            query_seconds = index.stats["query_seconds"]

            for k in ks:
                rec = neighbour_recall(lsh_ids[:, :k], exact_ids[:, :k])
                short_rate = float((lsh_ids[:, :k] < 0).any(axis=1).mean())
                rows.append({
                    "representation": name,
                    "dims": Z_train.shape[1],
                    "num_bands": num_bands,
                    "bits_per_band": bits_per_band,
                    "total_bits": num_bands * bits_per_band,
                    "k": k,
                    "n_train": len(Z_train),
                    "n_queries": len(Z_query),
                    "recall": rec,
                    "fit_seconds": index.fit_seconds,
                    "query_seconds": query_seconds,
                    "exact_seconds": exact_seconds,
                    "speedup": exact_seconds / max(query_seconds, 1e-9),
                    "avg_candidates": index.stats["avg_candidates"],
                    "share_compared": index.stats["share_compared"],
                    "zero_candidate_rate": index.stats["queries_without_candidates"] / len(Z_query),
                    "short_neighbor_rate": short_rate,
                })

    return pd.DataFrame(rows)


def extrapolate_holter(results: pd.DataFrame, k: int = 10, archive_sizes: tuple[int, ...] = (100_000, 1_000_000, 5_000_000)) -> pd.DataFrame:
    """Extrapolate full-graph build times from measured query speeds to larger Holter archives.

    Assumes brute-force search scales as O(n^2) and LSH candidate scoring scales linearly
    with the measured ``share_compared * n^2`` (upper bound at fixed bucket density).

    Args:
        results (pd.DataFrame): Output table from :func:`benchmark_lsh`.
        k (int): Neighbour count slice to summarise.
        archive_sizes (tuple[int, ...]): Target archive sizes (number of beats).

    Returns:
        pd.DataFrame: Estimated brute-force vs best-LSH build times in minutes.
    """
    sub = results[results["k"] == k]
    rows = []
    for rep, group in sub.groupby("representation"):
        # Pick the fastest setting achieving at least 0.85 recall (or highest recall available)
        good = group[group["recall"] >= 0.85]
        best = (good if not good.empty else group).sort_values(["query_seconds", "recall"], ascending=[True, False]).iloc[0]
        n_ref = best["n_train"]
        n_q = best["n_queries"]
        exact_per_pair = best["exact_seconds"] / (n_q * n_ref)
        lsh_per_pair = best["query_seconds"] / (n_q * n_ref)

        for n in archive_sizes:
            exact_min = exact_per_pair * (n ** 2) / 60.0
            lsh_min = lsh_per_pair * (n ** 2) / 60.0
            rows.append({
                "representation": rep,
                "setting": f"{int(best['num_bands'])}x{int(best['bits_per_band'])}",
                "recall": best["recall"],
                "archive_beats": n,
                "exact_minutes": exact_min,
                "lsh_minutes": lsh_min,
                "speedup": exact_min / max(lsh_min, 1e-9),
            })
    return pd.DataFrame(rows)


def plot_lsh_tradeoff(results: pd.DataFrame, k: int = 10) -> None:
    """Plot neighbour recall versus query time for LSH settings with brute-force exact kNN marked.

    Args:
        results (pd.DataFrame): Output table from :func:`benchmark_lsh`.
        k (int): Neighbour count to plot (default 10).

    Returns:
        None
    """
    import matplotlib.pyplot as plt

    sub = results[results["k"] == k]
    reps = list(sub["representation"].unique())
    fig, axes = plt.subplots(1, len(reps), figsize=(5 * len(reps), 4), sharey=True, layout="constrained")
    if len(reps) == 1:
        axes = [axes]

    for ax, rep in zip(axes, reps):
        df = sub[sub["representation"] == rep]
        for bits, grp in df.groupby("bits_per_band"):
            grp = grp.sort_values("num_bands")
            ax.plot(grp["query_seconds"], grp["recall"], "o-", label=f"r={bits} bits/band")
            for _, row in grp.iterrows():
                ax.annotate(f"L={int(row['num_bands'])}", (row["query_seconds"], row["recall"]),
                            xytext=(4, -10), textcoords="offset points", fontsize=7)
        exact_t = df["exact_seconds"].iloc[0]
        ax.axvline(exact_t, color="black", linestyle="--", linewidth=1.2, label=f"Exact ({exact_t:.2f}s)")
        ax.set(title=f"{rep} (k={k})", xlabel="Query time (seconds)", ylim=(0, 1.05))
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)

    axes[0].set_ylabel(f"Neighbour recall@{k}")
    fig.suptitle("E2: SimHash LSH recall vs query time")
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIG_DIR / "e2_lsh_recall_vs_time.png", dpi=150)
    plt.close(fig)


def build_and_save_graphs(
    names: list[str],
    num_bands: int = 16,
    bits_per_band: int = 16,
    k: int = 10,
    mutual: bool = False,
    seed: int = config.SEED,
) -> pd.DataFrame:
    """Build and save training self-query kNN graphs for each representation.

    Graphs are saved to ``data/graphs/<name>_k<k>_<union|mutual>.npz``.

    Args:
        names (list[str]): Representation names (e.g., ['raw', 'pca_32', 'ae_32']).
        num_bands (int): Number of SimHash bands (L).
        bits_per_band (int): Bits per band (r).
        k (int): Number of nearest neighbours per training beat.
        mutual (bool): If False use union kNN; if True use mutual kNN.
        seed (int): Random seed for LSH hyperplanes.

    Returns:
        pd.DataFrame: Graph connectivity summary table (one row per representation).
    """
    rule = "mutual" if mutual else "union"
    summaries = []
    for name in names:
        Z_train, _ = load_embedding(name, "train")
        index = SimHashLSH(num_bands=num_bands, bits_per_band=bits_per_band, seed=seed).fit(Z_train)
        ids, sims = index.kneighbors(k=k)
        A = build_knn_graph(ids, sims, mutual=mutual)
        graph_name = f"{name}_k{k}_{rule}"
        save_graph(graph_name, A)
        info = graph_summary(A)
        info.update(
            representation=name,
            graph_name=graph_name,
            num_bands=num_bands,
            bits_per_band=bits_per_band,
            k=k,
            rule=rule,
            fit_seconds=index.fit_seconds,
            query_seconds=index.stats["query_seconds"],
            avg_candidates=index.stats["avg_candidates"],
        )
        summaries.append(info)
        print(f"[E2] Saved {graph_name}: nodes={info['n_nodes']}, edges={info['n_edges']}, "
              f"components={info['n_components']}, isolated={info['n_isolated']}, "
              f"query={info['query_seconds']:.1f}s")
    return pd.DataFrame(summaries)


def main(argv: list[str] | None = None) -> None:
    """CLI entry point to run the E2 LSH benchmark, plot recall vs time, and save training graphs.

    Args:
        argv (list[str] | None): Optional CLI argument list (uses sys.argv if None).

    Returns:
        None
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--names", nargs="+", default=["raw", "pca_32", "ae_32"])
    parser.add_argument("--n-queries", type=int, default=2000, help="Validation queries used for LSH sweeps.")
    parser.add_argument("--ks", nargs="+", type=int, default=[10, 15, 20])
    parser.add_argument("--bands", type=int, default=16, help="Bands (L) used when building saved training graphs.")
    parser.add_argument("--bits", type=int, default=16, help="Bits per band (r) used when building saved training graphs.")
    parser.add_argument("--graph-k", type=int, default=10, help="k used when building saved training graphs.")
    parser.add_argument("--mutual", action="store_true", help="Build mutual kNN graphs instead of union kNN.")
    parser.add_argument("--skip-benchmark", action="store_true", help="Only build and save training graphs.")
    parser.add_argument("--skip-graphs", action="store_true", help="Only run the validation LSH benchmark.")
    args = parser.parse_args(argv)

    results_dir = config.ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_benchmark:
        bench = benchmark_lsh(args.names, ks=tuple(args.ks), n_queries=args.n_queries)
        bench.to_csv(results_dir / "e2_lsh_benchmark.csv", index=False)
        plot_k = 10 if 10 in args.ks else args.ks[0]
        plot_lsh_tradeoff(bench, k=plot_k)
        holter = extrapolate_holter(bench, k=plot_k)
        holter.to_csv(results_dir / "e2_holter_extrapolation.csv", index=False)
        print("\nHolter archive extrapolation (estimated minutes):")
        print(holter.round(2).to_string(index=False))

    if not args.skip_graphs:
        graph_stats = build_and_save_graphs(
            args.names, num_bands=args.bands, bits_per_band=args.bits, k=args.graph_k, mutual=args.mutual,
        )
        graph_stats.to_csv(results_dir / "e2_graph_summary.csv", index=False)


if __name__ == "__main__":
    main()
