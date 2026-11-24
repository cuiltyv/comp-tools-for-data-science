"""Loading, cleaning and normalising the Kaggle MIT-BIH heartbeat CSVs."""
import hashlib

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src import config


def load_raw(path):
    """Read one Kaggle MIT-BIH CSV file (187 signal columns + 1 label column, no header).

    Args:
        path (str | Path): Path to the CSV file.

    Returns:
        tuple[np.ndarray, np.ndarray]:
            - X: Float32 array of shape (n_beats, 187), raw ECG beat waveforms.
            - y: Int64 array of shape (n_beats,), integer class labels in {0, 1, 2, 3, 4}.
    """
    df = pd.read_csv(path, header=None)
    X = df.iloc[:, :-1].to_numpy(dtype=np.float32)
    y = df.iloc[:, -1].to_numpy().astype(np.int64)
    assert X.shape[1] == config.N_SAMPLES, f"expected {config.N_SAMPLES} samples, got {X.shape[1]}"
    return X, y


def true_lengths(X):
    """Find the unpadded length of each beat (index after its last non-zero sample).

    Args:
        X (np.ndarray): Shape (n_beats, n_samples), raw beats with trailing zero padding.

    Returns:
        np.ndarray: Int64 array of shape (n_beats,), number of real samples per beat (0 if all zeros).
    """
    n_samples = X.shape[1]
    is_nonzero = X != 0
    steps_from_end = np.argmax(is_nonzero[:, ::-1], axis=1)
    beat_length = n_samples - steps_from_end
    beat_length[~is_nonzero.any(axis=1)] = 0
    return beat_length.astype(np.int64)


def mask_from_lengths(beat_length, n_samples=config.N_SAMPLES):
    """Build a boolean mask marking real signal samples vs trailing zero padding.

    Args:
        beat_length (np.ndarray): Int array of shape (n_beats,), real length of each beat.
        n_samples (int): Total width of each beat row (default 187).

    Returns:
        np.ndarray: Boolean array of shape (n_beats, n_samples), True for real signal and False for padding.
    """
    return np.arange(n_samples)[None, :] < beat_length[:, None]


def zscore_masked(X, is_real_signal, eps=1e-8):
    """Z-score each beat over its real (unpadded) samples only, then reset padding to 0.

    Args:
        X (np.ndarray): Float array of shape (n_beats, n_samples), raw beat waveforms.
        is_real_signal (np.ndarray): Boolean array of shape (n_beats, n_samples), True on real samples.
        eps (float): Small constant added to variance for numerical stability on flat beats.

    Returns:
        np.ndarray: Float32 array of shape (n_beats, n_samples), per-beat z-scored waveforms.
    """
    n_real = is_real_signal.sum(axis=1, keepdims=True).clip(min=1)
    beat_mean = np.where(is_real_signal, X, 0.0).sum(axis=1, keepdims=True) / n_real
    deviation = X - beat_mean
    beat_var = (np.where(is_real_signal, deviation, 0.0) ** 2).sum(axis=1, keepdims=True) / n_real
    z_scored = deviation / np.sqrt(beat_var + eps)
    z_scored[~is_real_signal] = 0.0
    return z_scored.astype(np.float32)


def row_fingerprints(X):
    """Compute an MD5 hex digest for each beat row so identical beats share a hash.

    Args:
        X (np.ndarray): Array of shape (n_beats, n_samples).

    Returns:
        np.ndarray: String array of shape (n_beats,), one MD5 hex digest per row.
    """
    return np.array([hashlib.md5(beat.tobytes()).hexdigest() for beat in X])


def duplicate_report(X_train, X_test):
    """Count exact duplicate beat rows within each split and overlapping between train and test.

    Args:
        X_train (np.ndarray): Shape (n_train, n_samples), training beats.
        X_test (np.ndarray): Shape (n_test, n_samples), test beats.

    Returns:
        dict[str, int]: Counts for 'duplicates_within_train', 'duplicates_within_test',
            and 'test_beats_also_in_train'.
    """
    train_fp = row_fingerprints(X_train)
    test_fp = row_fingerprints(X_test)
    return {
        "duplicates_within_train": len(train_fp) - len(np.unique(train_fp)),
        "duplicates_within_test": len(test_fp) - len(np.unique(test_fp)),
        "test_beats_also_in_train": int(np.isin(test_fp, train_fp).sum()),
    }


def stratified_val_split(y, val_fraction=config.VAL_FRAC, seed=config.SEED):
    """Split training row indices into stratified train and validation subsets.

    Args:
        y (np.ndarray): Int array of shape (n_beats,), class labels.
        val_fraction (float): Fraction of rows to place in validation.
        seed (int): Random seed for reproducibility.

    Returns:
        tuple[np.ndarray, np.ndarray]:
            - train_rows: Int array of shape (n_train,), selected training row indices.
            - val_rows: Int array of shape (n_val,), selected validation row indices.
    """
    all_rows = np.arange(len(y))
    return train_test_split(all_rows, test_size=val_fraction, stratify=y, random_state=seed)


def process(X_raw, window_len=config.WINDOW_LEN):
    """Compute beat lengths, padding masks, and normalised full and windowed waveforms.

    Args:
        X_raw (np.ndarray): Float array of shape (n_beats, 187), raw ECG beats.
        window_len (int): Number of leading samples kept for the cropped window variant.

    Returns:
        dict[str, np.ndarray]: Dictionary containing:
            - 'X': Float32 array of shape (n_beats, 187), z-scored full beats.
            - 'X_win': Float32 array of shape (n_beats, window_len), z-scored cropped beats.
            - 'length': Int64 array of shape (n_beats,), true unpadded lengths.
            - 'mask': Bool array of shape (n_beats, 187), True on real samples.
    """
    beat_length = true_lengths(X_raw)
    is_real_signal = mask_from_lengths(beat_length, X_raw.shape[1])
    return {
        "X": zscore_masked(X_raw, is_real_signal),
        "X_win": zscore_masked(X_raw[:, :window_len], is_real_signal[:, :window_len]),
        "length": beat_length,
        "mask": is_real_signal,
    }


def save_split(name, arrays, y, rows):
    """Save one processed split to ``data/processed/<name>.npz``.

    Args:
        name (str): Split name ('train', 'val', or 'test').
        arrays (dict[str, np.ndarray]): Output dict from :func:`process`.
        y (np.ndarray): Int64 array of shape (n_beats,), class labels.
        rows (np.ndarray): Int array of shape (n_beats,), original CSV row indices.

    Returns:
        None
    """
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(config.PROCESSED_DIR / f"{name}.npz", y=y, idx=rows, **arrays)


def load_arrays(name):
    """Load all saved arrays for a processed split.

    Args:
        name (str): Split name ('train', 'val', or 'test').

    Returns:
        dict[str, np.ndarray]: Keys 'X' (n, 187), 'X_win' (n, WINDOW_LEN), 'y' (n,),
            'length' (n,), 'mask' (n, 187), and 'idx' (n,).
    """
    with np.load(config.PROCESSED_DIR / f"{name}.npz") as saved:
        return {key: saved[key] for key in saved.files}


def load_split(name, variant="full"):
    """Load the selected signal variant and labels for one processed split.

    Args:
        name (str): Split name ('train', 'val', or 'test').
        variant (str): Signal variant, either 'full' (187 samples) or 'window' (WINDOW_LEN samples).

    Returns:
        tuple[np.ndarray, np.ndarray]:
            - X: Float32 array of shape (n_beats, 187) or (n_beats, WINDOW_LEN).
            - y: Int64 array of shape (n_beats,), class labels.
    """
    key = {"full": "X", "window": "X_win"}[variant]
    with np.load(config.PROCESSED_DIR / f"{name}.npz") as saved:
        return saved[key], saved["y"]
