"""Loading, cleaning and normalising the Kaggle MIT-BIH heartbeat CSVs."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
import hashlib
from sklearn.model_selection import train_test_split

from src import config

def load_raw(path):
    """Read one Kaggle CSV: 187 signal columns + 1 label column, no header row."""
    df = pd.read_csv(path, header=None)                       # no column names in the file
    X = df.iloc[:, :-1].to_numpy(dtype=np.float32)            # all columns except the last -> (n_beats, 187)
    y = df.iloc[:, -1].to_numpy().astype(np.int64)            # last column -> labels 0..4
    assert X.shape[1] == config.N_SAMPLES, f"expected {config.N_SAMPLES} samples, got {X.shape[1]}"
    return X, y

def true_lengths(X):
    """Length of each beat = index after its last non-zero sample (padding is trailing zeros)."""
    n_beats, n_samples = X.shape

    is_nonzero = X != 0                                        # True where the value is not 0
    is_nonzero_reversed = is_nonzero[:, ::-1]                  # each row read from the end

    # first True in the reversed row = last non-zero value in the original row
    steps_from_end = np.argmax(is_nonzero_reversed, axis=1)

    # last_index = (n_samples - 1) - steps_from_end
    last_nonzero_index = (n_samples - 1) - steps_from_end

    # length = last_index + 1   (indices start at 0)
    beat_length = last_nonzero_index + 1

    # rows that are all zeros have no signal -> length 0
    row_has_signal = is_nonzero.any(axis=1)
    beat_length[~row_has_signal] = 0

    return beat_length.astype(np.int64)


def mask_from_lengths(beat_length, n_samples=config.N_SAMPLES):
    """Boolean mask (n_beats, n_samples): True = real signal, False = padding."""
    column_index = np.arange(n_samples)[None, :]               # shape (1, n_samples): 0, 1, ..., n_samples-1
    length_per_beat = beat_length[:, None]                     # shape (n_beats, 1)

    # a column is real signal if its index is smaller than the beat's length
    is_real_signal = column_index < length_per_beat            # broadcast -> (n_beats, n_samples)
    return is_real_signal


def zscore_masked(X, is_real_signal, eps=1e-8):
    """Per-beat z-score using only the real (unpadded) samples; padding is set back to 0.

    For each beat, over its real samples only:
        mean     = sum(x) / n
        variance = sum((x - mean)^2) / n
        std      = sqrt(variance)
        z        = (x - mean) / std
    """
    # n = number of real samples per beat (at least 1, to avoid dividing by 0)
    n_real_samples = is_real_signal.sum(axis=1, keepdims=True).clip(min=1)

    # mean = sum(x) / n        (padding replaced by 0 so it adds nothing)
    signal_only = np.where(is_real_signal, X, 0)
    beat_mean = signal_only.sum(axis=1, keepdims=True) / n_real_samples

    # variance = sum((x - mean)^2) / n     (padding deviations replaced by 0)
    deviation = X - beat_mean
    deviation_signal_only = np.where(is_real_signal, deviation, 0)
    beat_variance = (deviation_signal_only ** 2).sum(axis=1, keepdims=True) / n_real_samples

    # std = sqrt(variance)     (eps avoids dividing by 0 for a flat beat)
    beat_std = np.sqrt(beat_variance + eps)

    # z = (x - mean) / std
    z_scored = deviation / beat_std

    # padding back to exactly 0 (= average level after z-scoring)
    z_scored[~is_real_signal] = 0.0

    return z_scored.astype(np.float32)

def row_fingerprints(X):
    """One short fingerprint (hash) per beat; identical beats get identical fingerprints."""
    return np.array([hashlib.md5(beat.tobytes()).hexdigest() for beat in X])

def duplicate_report(X_train, X_test):
    """Count exact duplicate beats within each split and between train and test."""
    train_fp = row_fingerprints(X_train)
    test_fp = row_fingerprints(X_test)
    return {
        "duplicates_within_train": len(train_fp) - len(np.unique(train_fp)),
        "duplicates_within_test": len(test_fp) - len(np.unique(test_fp)),
        "test_beats_also_in_train": int(np.isin(test_fp, train_fp).sum()),
    }

def stratified_val_split(y, val_fraction=config.VAL_FRAC, seed=config.SEED):
    """Split training rows into train/val, keeping each class's proportion. Returns row indices."""
    all_rows = np.arange(len(y))
    train_rows, val_rows = train_test_split(
        all_rows, test_size=val_fraction, stratify=y, random_state=seed)
    return train_rows, val_rows


def process(X_raw, window_len=config.WINDOW_LEN):
    """Raw beats -> lengths, mask, and both normalised variants."""
    beat_length = true_lengths(X_raw)
    is_real_signal = mask_from_lengths(beat_length, X_raw.shape[1])
    return {
        "X": zscore_masked(X_raw, is_real_signal),                    # full beat, (n, 187)
        "X_win": zscore_masked(X_raw[:, :window_len],
                               is_real_signal[:, :window_len]),       # first 400 ms, (n, 50)
        "length": beat_length,
        "mask": is_real_signal,
    }


def save_split(name, arrays, y, rows):
    """Save one split to data/processed/<name>.npz."""
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(config.PROCESSED_DIR / f"{name}.npz", y=y, idx=rows, **arrays)


def load_arrays(name):
    """All saved arrays of a split: X, X_win, y, length, mask, idx (row number in the original CSV)."""
    with np.load(config.PROCESSED_DIR / f"{name}.npz") as saved:
        return {key: saved[key] for key in saved.files}


def _signal_key(variant: str) -> str:
    if variant == "full":
        return "X"
    if variant == "window":
        return "X_win"
    raise ValueError("variant must be 'full' or 'window'")


def load_split(name, variant="full"):
    """Return the selected signal array and labels for one processed split."""
    key = _signal_key(variant)
    with np.load(config.PROCESSED_DIR / f"{name}.npz") as saved:
        return saved[key], saved["y"]


@dataclass(frozen=True)
class BeatSplit:
    """Signals, labels, real-sample masks and original CSV row IDs in matching order."""

    signals: np.ndarray
    labels: np.ndarray
    mask: np.ndarray
    row_ids: np.ndarray


def load_beat_split(name: str, variant: str) -> BeatSplit:
    """Load the signal variant and slice its real-sample mask to the same width."""
    key = _signal_key(variant)
    with np.load(config.PROCESSED_DIR / f"{name}.npz") as saved:
        signals = saved[key]
        mask = saved["mask"][:, :signals.shape[1]].copy()
        return BeatSplit(signals, saved["y"], mask, saved["idx"])
