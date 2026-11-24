"""Save and load representations so every later step (LSH, graph, semi-supervised)
reads Run A / B / C the same way.

Layout: data/embeddings/<name>/<split>.npz with arrays Z (n, d) and y (n,).
Names: "raw" (the preprocessed input itself, not saved), "pca_8", "ae_8", ...
"""
import json

import numpy as np

from src import config
from src.data import load_split


def save_embedding(name, split, Z, y, idx=None, metadata=None):
    """Save unnormalised embedding codes and labels to ``data/embeddings/<name>/<split>.npz``.

    Codes are stored unnormalised so ``Normaliser`` is fitted once on train inside
    downstream neighbour search.

    Args:
        name (str): Representation name (e.g., 'pca_8', 'ae_32').
        split (str): Split name ('train', 'val', or 'test').
        Z (np.ndarray): Float array of shape (n_beats, d), embedding vectors.
        y (np.ndarray): Int array of shape (n_beats,), class labels.
        idx (np.ndarray | None): Optional int array of shape (n_beats,), source CSV row IDs.
        metadata (dict | None): Optional extra provenance fields stored as JSON.

    Returns:
        None
    """
    Z = np.asarray(Z, dtype=np.float32)
    arrays = {"Z": Z, "y": np.asarray(y)}
    if idx is not None:
        arrays["idx"] = np.asarray(idx)
    provenance = {
        "input_variant": config.INPUT_VARIANT,
        "seed": config.SEED,
        "dims": Z.shape[1],
        "normalized": False,
        **(metadata or {}),
    }
    arrays["metadata"] = np.array(json.dumps(provenance, sort_keys=True))
    out = config.EMBED_DIR / name
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{split}.npz", **arrays)


def load_embedding(name, split):
    """Load embedding vectors and labels for a given representation and split.

    Args:
        name (str): Representation name ('raw', 'pca_8', 'ae_8', ...).
        split (str): Split name ('train', 'val', or 'test').

    Returns:
        tuple[np.ndarray, np.ndarray]:
            - Z: Float32 array of shape (n_beats, d), representation vectors.
            - y: Int64 array of shape (n_beats,), class labels.
    """
    if name == "raw":
        return load_split(split, variant=config.INPUT_VARIANT)
    with np.load(config.EMBED_DIR / name / f"{split}.npz") as saved:
        return saved["Z"], saved["y"]


def available_embeddings():
    """List representation names that have both train and validation files, plus 'raw'.

    Returns:
        list[str]: Representation names starting with 'raw', followed by sorted folder names.
    """
    if not config.EMBED_DIR.exists():
        return ["raw"]
    names = sorted(
        folder.name for folder in config.EMBED_DIR.iterdir()
        if (folder / "train.npz").is_file() and (folder / "val.npz").is_file()
    )
    return ["raw"] + names
