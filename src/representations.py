"""Evaluate saved representations on validation beats (experiment E1)."""

import argparse
import json

import numpy as np
import pandas as pd

from src import config
from src.embeddings import available_embeddings, load_embedding
from src.metrics import linear_probe, neighbour_purity


def check_input_variant(name: str, split: str) -> None:
    """Catch comparisons between full and window inputs when provenance is available."""
    if name == "raw":
        return
    path = config.EMBED_DIR / name / f"{split}.npz"
    with np.load(path) as saved:
        if "metadata" not in saved:
            return
        variant = json.loads(saved["metadata"].item()).get("input_variant")
    if variant is not None and variant != config.INPUT_VARIANT:
        raise ValueError(
            f"{name}/{split} uses {variant!r} input; the comparison uses {config.INPUT_VARIANT!r}. "
            "Regenerate the embeddings with the same input variant as raw."
        )


def evaluate_representations(names: list[str], k: int = 10) -> pd.DataFrame:
    """Compare neighbor purity and a linear probe using train and validation only."""
    rows = []
    for name in names:
        check_input_variant(name, "train")
        check_input_variant(name, "val")
        train_codes, train_labels = load_embedding(name, "train")
        val_codes, val_labels = load_embedding(name, "val")
        purity = neighbour_purity(train_codes, train_labels, val_codes, val_labels, k=k)
        probe = linear_probe(train_codes, train_labels, val_codes, val_labels, seed=config.SEED)
        rows.append({"name": name, "dims": train_codes.shape[1],
                     **purity.add_prefix("purity_").to_dict(), **probe.to_dict()})
    return pd.DataFrame(rows).set_index("name")


def plot_purity(results: pd.DataFrame, k: int) -> None:
    """Plot macro and F-class purity against embedding size, with a raw baseline."""
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
    metrics = (("purity_macro", "Macro neighbor purity"), ("purity_F", "F-class neighbor purity"))
    for axis, (metric, title) in zip(axes, metrics):
        if "raw" in results.index:
            axis.axhline(results.loc["raw", metric], color="gray", linestyle="--", label="Raw")
        for prefix, label in (("pca_", "PCA"), ("ae_", "Autoencoder")):
            family = results[results.index.str.startswith(prefix)].sort_values("dims")
            if not family.empty:
                axis.plot(family["dims"], family[metric], "o-", label=label)
        axis.set(title=title, xlabel="Embedding dimensions", ylim=(0, 1.04))
        axis.set_xscale("log", base=2)
        axis.grid(alpha=0.25)
        if axis.get_legend_handles_labels()[0]:
            axis.legend()
    axes[0].set_ylabel(f"Share of {k} neighbors with the same label")
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(config.FIG_DIR / "e1_purity_vs_dims.png", dpi=150)
    plt.close(figure)


def main(argv: list[str] | None = None) -> None:
    """Save E1 validation metrics and a comparison plot."""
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
