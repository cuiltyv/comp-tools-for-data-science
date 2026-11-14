"""Save and load representations so every later step (LSH, graph, semi-supervised)
reads Run A / B / C the same way.

Layout: data/embeddings/<name>/<split>.npz with arrays Z (n, d) and y (n,).
Names: "raw" (the preprocessed input itself, not saved), "pca_8", "ae_8", ...
"""
import numpy as np

from src import config
from src.data import load_split


def save_embedding(name, split, Z, y):
    out = config.EMBED_DIR / name
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{split}.npz", Z=Z.astype(np.float32), y=y)


def load_embedding(name, split):
    """Returns (Z, y). "raw" gives the preprocessed beats of config.INPUT_VARIANT."""
    if name == "raw":
        return load_split(split, variant=config.INPUT_VARIANT)
    with np.load(config.EMBED_DIR / name / f"{split}.npz") as saved:
        return saved["Z"], saved["y"]


def available_embeddings():
    """Names of the representations saved so far, plus "raw"."""
    if not config.EMBED_DIR.exists():
        return ["raw"]
    names = sorted(p.name for p in config.EMBED_DIR.iterdir() if (p / "train.npz").exists())
    return ["raw"] + names
