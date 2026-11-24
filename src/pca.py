"""Fit PCA on training beats and export representations at several dimensions."""
import argparse

import numpy as np
from sklearn.decomposition import PCA

from src import config
from src.data import load_arrays
from src.embeddings import save_embedding


def export_pca(
    dimensions: list[int] | tuple[int, ...], *, variant: str, include_test: bool = False,
) -> dict[int, float]:
    """Fit one PCA basis on train, export embeddings for each dimension, and plot variance.

    Validation (and optional test) beats are projected with the frozen training basis.
    Each folder also saves ``pca_model.npz`` (mean, components, explained_variance_ratio).

    Args:
        dimensions (list[int] | tuple[int, ...]): Target PCA dimensions (e.g., [4, 8, 16, 32]).
        variant (str): Input signal variant, 'window' (50 samples) or 'full' (187 samples).
        include_test (bool): If True, also project and save the test split.

    Returns:
        dict[int, float]: Mapping from each dimension ``d`` to cumulative training variance kept.
    """
    key = {"full": "X", "window": "X_win"}[variant]
    split_names = ("train", "val", "test") if include_test else ("train", "val")
    splits = {name: load_arrays(name) for name in split_names}
    dimensions = sorted(set(dimensions))

    X_train = splits["train"][key]
    pca = PCA(svd_solver="full").fit(X_train)
    cumulative_variance = np.cumsum(pca.explained_variance_ratio_)
    projected = {name: pca.transform(data[key])[:, :dimensions[-1]] for name, data in splits.items()}

    retained = {}
    for d in dimensions:
        name = f"pca_{d}"
        retained[d] = float(cumulative_variance[d - 1])
        metadata = {"method": "pca", "input_variant": variant, "variance_kept": retained[d]}
        for split_name, data in splits.items():
            save_embedding(name, split_name, projected[split_name][:, :d],
                           data["y"], idx=data["idx"], metadata=metadata)
        np.savez_compressed(
            config.EMBED_DIR / name / "pca_model.npz",
            mean=pca.mean_,
            components=pca.components_[:d],
            explained_variance_ratio=pca.explained_variance_ratio_[:d],
        )

    plot_explained_variance(cumulative_variance, dimensions, variant)
    return retained


def plot_explained_variance(cumulative: np.ndarray, dimensions: list[int], variant: str) -> None:
    """Save the cumulative explained-variance curve with requested dimensions marked.

    Args:
        cumulative (np.ndarray): Float array of shape (n_components,), cumulative variance ratio.
        dimensions (list[int]): Highlighted component counts to annotate on the plot.
        variant (str): Input variant name ('window' or 'full') shown in the plot title.

    Returns:
        None
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    ax.plot(np.arange(1, len(cumulative) + 1), cumulative)
    for d in dimensions:
        frac = cumulative[d - 1]
        ax.scatter(d, frac)
        ax.annotate(f"{d}: {frac:.1%}", (d, frac), xytext=(5, -12), textcoords="offset points")
    ax.set(xlabel="PCA components", ylabel="Cumulative explained variance",
           title=f"PCA on training beats ({variant})", ylim=(0, 1.05))
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIG_DIR / "pca_explained_variance.png", dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    """CLI entry point to fit PCA on training beats and export representations.

    Args:
        argv (list[str] | None): Optional CLI argument list (uses sys.argv if None).

    Returns:
        None
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dims", nargs="+", type=int, default=config.EMBED_DIMS)
    parser.add_argument("--variant", choices=("window", "full"), default=config.INPUT_VARIANT)
    parser.add_argument("--include-test", action="store_true", help="Also export test codes for final evaluation.")
    args = parser.parse_args(argv)
    retained = export_pca(args.dims, variant=args.variant, include_test=args.include_test)
    for d, frac in retained.items():
        print(f"pca_{d}: retained {frac:.1%} of training variance")


if __name__ == "__main__":
    main()
