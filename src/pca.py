"""Fit PCA on training beats and export representations at several dimensions."""

import argparse

import numpy as np
from sklearn.decomposition import PCA

from src import config
from src.data import load_beat_split
from src.embeddings import save_embedding


def export_pca(
    dimensions: list[int] | tuple[int, ...], *, variant: str, include_test: bool = False,
) -> dict[int, float]:
    """Fit one PCA basis on train, export its prefixes, and return retained variance.

    Each saved model can project new inputs with ``(signals - mean) @ components.T``.
    Validation and optional test beats are only transformed by the frozen basis.
    """
    split_names = ("train", "val", "test") if include_test else ("train", "val")
    splits = {name: load_beat_split(name, variant) for name in split_names}
    train_signals = splits["train"].signals
    dimensions = sorted(set(dimensions))
    max_dimension = min(train_signals.shape)
    if not dimensions or dimensions[0] < 1 or dimensions[-1] > max_dimension:
        raise ValueError(f"PCA dimensions must be between 1 and {max_dimension}")

    pca = PCA(svd_solver="full").fit(train_signals)
    cumulative_variance = np.cumsum(pca.explained_variance_ratio_)
    projected = {name: pca.transform(split.signals)[:, :dimensions[-1]].copy()
                 for name, split in splits.items()}
    retained = {}
    for dimension in dimensions:
        name = f"pca_{dimension}"
        retained[dimension] = float(cumulative_variance[dimension - 1])
        metadata = {"method": "pca", "input_variant": variant, "input_samples": train_signals.shape[1],
                    "variance_kept": retained[dimension]}
        for split_name, split in splits.items():
            save_embedding(name, split_name, projected[split_name][:, :dimension],
                           split.labels, idx=split.row_ids, metadata=metadata)
        np.savez_compressed(
            config.EMBED_DIR / name / "pca_model.npz", mean=pca.mean_,
            components=pca.components_[:dimension],
            explained_variance_ratio=pca.explained_variance_ratio_[:dimension],
        )

    plot_explained_variance(cumulative_variance, dimensions, variant)
    return retained


def plot_explained_variance(cumulative: np.ndarray, dimensions: list[int], variant: str) -> None:
    """Save the cumulative variance curve and mark the requested dimensions."""
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(7, 4), layout="constrained")
    axis.plot(np.arange(1, len(cumulative) + 1), cumulative)
    for dimension in dimensions:
        fraction = cumulative[dimension - 1]
        axis.scatter(dimension, fraction)
        axis.annotate(f"{dimension}: {fraction:.1%}", (dimension, fraction),
                      xytext=(5, -12), textcoords="offset points")
    axis.set(xlabel="PCA components", ylabel="Cumulative explained variance",
             title=f"PCA on training beats ({variant})", ylim=(0, 1.05))
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(config.FIG_DIR / "pca_explained_variance.png", dpi=150)
    plt.close(figure)


def main(argv: list[str] | None = None) -> None:
    """Run the PCA experiment without a notebook."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dims", nargs="+", type=int, default=config.EMBED_DIMS)
    parser.add_argument("--variant", choices=("window", "full"), default=config.INPUT_VARIANT)
    parser.add_argument("--include-test", action="store_true", help="Also export test codes for final evaluation.")
    args = parser.parse_args(argv)
    retained = export_pca(args.dims, variant=args.variant, include_test=args.include_test)
    for dimension, fraction in retained.items():
        print(f"pca_{dimension}: retained {fraction:.1%} of training variance")


if __name__ == "__main__":
    main()
