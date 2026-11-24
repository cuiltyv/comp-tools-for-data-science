"""Shared configuration. Every script and notebook imports paths and seeds from here."""
from pathlib import Path
import random

import numpy as np

# ---------- paths ----------
ROOT = Path(__file__).resolve().parents[1]   # project root, wherever the repo is cloned
RAW_DIR = ROOT / "data" / "raw"              # mitbih_train.csv, mitbih_test.csv from Kaggle
PROCESSED_DIR = ROOT / "data" / "processed"  # train/val/test .npz files
FIG_DIR = ROOT / "results" / "figures"

# ---------- reproducibility ----------
SEED = 42

# ---------- data facts ----------
N_SAMPLES = 187                              # samples per beat in the Kaggle CSVs
FS = 125                                     # sampling rate in Hz -> 8 ms per sample
CLASS_NAMES = ["N", "S", "V", "F", "Q"]      # labels 0..4

# ---------- preprocessing choices ----------
VAL_FRAC = 0.10                              # stratified validation split taken from the training set
WINDOW_LEN = 50                              # 400 ms; >=97.7% of beats in every class have no padding inside it

# ---------- distance convention (src/distance.py) ----------
INPUT_VARIANT = "window"                     # main runs use X_win (50); "full" (187) is reported once as an ablation
CENTER = True                                # subtract the train mean before L2-normalising -> cosine on centred vectors
ADD_LENGTH = False                           # main grid without beat length; one extra "+length" row for best rep

# ---------- embeddings (PCA, autoencoder, ...) ----------
EMBED_DIR = ROOT / "data" / "embeddings"     # data/embeddings/<name>/<split>.npz, e.g. pca_8/train.npz
EMBED_DIM = 8                                # main candidate size (PCA-32 kept 99.7% of the 50-sample window)
EMBED_DIMS = [4, 8, 16, 32]                  # sweep for the "purity vs dimensions" figure (PCA and autoencoder)


def set_seeds(seed: int = SEED) -> None:
    """Fix random seeds for Python, NumPy, and PyTorch (if installed).

    Args:
        seed (int): Random seed value.

    Returns:
        None
    """
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass