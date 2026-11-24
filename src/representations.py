"""Evaluate saved representations on validation beats (experiment E1)."""
import argparse

import pandas as pd

from src import config
from src.embeddings import available_embeddings, load_embedding
from src.metrics import linear_probe, neighbour_purity


def evaluate_representations(names: list[str], k: int = 10) -> pd.DataFrame:
    """Score each representation with validation neighbour purity and a logistic linear probe.

    Args:
        names (list[str]): Representation names to evaluate (e.g., ['raw', 'pca_8', 'ae_8']).
        k (int): Number of nearest neighbours for purity.

    Returns:
        pd.DataFrame: Table indexed by representation name containing 'dims', per-class/macro
            purity columns ('purity_*'), per-class recalls ('recall_*'), and 'macro_f1'.
    """
    rows = []
    for name in names:
        train_codes, train_labels = load_embedding(name, "train")
        val_codes, val_labels = load_embedding(name, "val")
        purity = neighbour_purity(train_codes, train_labels, val_codes, val_labels, k=k)
        probe = linear_probe(train_codes, train_labels, val_codes, val_labels, seed=config.SEED)
        rows.append({
            "name": name,
            "dims": train_codes.shape[1],
            **purity.add_prefix("purity_").to_dict(),
            **probe.to_dict(),
        })
    return pd.DataFrame(rows).set_index("name")


def plot_purity(results: pd.DataFrame, k: int) -> None:
    """Plot macro and F-class neighbour purity versus embedding dimension against raw beats.

    Args:
        results (pd.DataFrame): Output table from :func:`evaluate_representations`.
        k (int): Neighbour count shown on the y-axis label.

    Returns:
        None
    """
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
    panels = (("purity_macro", "Macro neighbor purity"), ("purity_F", "F-class neighbor purity"))
    for ax, (metric, title) in zip(axes, panels):
        if "raw" in results.index:
            ax.axhline(results.loc["raw", metric], color="gray", linestyle="--", label="Raw")
        for prefix, label in (("pca_", "PCA"), ("ae_", "Autoencoder")):
            family = results[results.index.str.startswith(prefix)].sort_values("dims")
            if not family.empty:
                ax.plot(family["dims"], family[metric], "o-", label=label)
        ax.set(title=title, xlabel="Embedding dimensions", ylim=(0, 1.04))
        ax.set_xscale("log", base=2)
        ax.grid(alpha=0.25)
        if ax.get_legend_handles_labels()[0]:
            ax.legend()
    axes[0].set_ylabel(f"Share of {k} neighbors with the same label")
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIG_DIR / "e1_purity_vs_dims.png", dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    """CLI entry point to run E1 evaluation, save CSV metrics, and plot purity vs dimensions.

    Args:
        argv (list[str] | None): Optional CLI argument list (uses sys.argv if None).

    Returns:
        None
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--names", nargs="+", help="Representations to evaluate; defaults to all saved train/val pairs.")
    parser.add_argument("--k", type=int, default=10, help="Number of neighbors for purity.")
    args = parser.parse_args(argv)
    names = args.names or available_embeddings()
    results = evaluate_representations(names, args.k)
    output = config.ROOT / "results" / "e1_representation_metrics.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output)
    plot_purity(results, args.k)
    print(results[["dims", "purity_macro", "purity_F", "macro_f1"]].round(3).to_string())
    print(f"Metrics saved to {output}")


if __name__ == "__main__":
    main()
