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
    """Save raw codes, optional source-row IDs and JSON provenance.

    Codes deliberately remain unnormalized: fit Normaliser once inside the
    downstream neighbor search, on training codes only.
    """
    Z, y = np.asarray(Z), np.asarray(y)
    if Z.ndim != 2 or y.shape != (len(Z),) or not np.isfinite(Z).all():
        raise ValueError("Z must be finite (n, d) codes with one label per row")
    arrays = {"Z": Z.astype(np.float32), "y": y}
    if idx is not None:
        idx = np.asarray(idx)
        if idx.shape != y.shape or not np.issubdtype(idx.dtype, np.integer):
            raise ValueError("idx must contain one integer source-row ID per code")
        arrays["idx"] = idx
    provenance = {"input_variant": config.INPUT_VARIANT, "seed": config.SEED,
                  "dims": Z.shape[1], "normalized": False, **(metadata or {})}
    arrays["metadata"] = np.array(json.dumps(provenance, sort_keys=True))
    out = config.EMBED_DIR / name
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{split}.npz", **arrays)


def load_embedding(name, split):
    """Returns (Z, y). "raw" gives the preprocessed beats of config.INPUT_VARIANT."""
    if name == "raw":
        return load_split(split, variant=config.INPUT_VARIANT)
    with np.load(config.EMBED_DIR / name / f"{split}.npz") as saved:
        return saved["Z"], saved["y"]


def available_embeddings():
    """Names of complete train/validation representation pairs, plus ``raw``."""
    if not config.EMBED_DIR.exists():
        return ["raw"]
    names = sorted(folder.name for folder in config.EMBED_DIR.iterdir()
                   if (folder / "train.npz").is_file() and (folder / "val.npz").is_file())
    return ["raw"] + names
