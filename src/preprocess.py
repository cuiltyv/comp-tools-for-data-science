"""Create processed ECG splits from the two Kaggle CSVs and optional Step 2 EDA plots.

Run ``python -m src.preprocess --diagnostics`` to preprocess and generate EDA diagnostics/plots,
or ``python -m src.preprocess --plots-only`` to generate EDA plots from an existing ``train.npz``.
"""
import argparse

import numpy as np

from src import config
from src.data import duplicate_report, load_arrays, load_raw, process, save_split, stratified_val_split


def prepare_splits(diagnostics: bool = False) -> None:
    """Load raw CSVs, split train/val stratified by class, normalise, and save .npz splits.

    Args:
        diagnostics (bool): If True, print classwise window coverage, duplicate counts,
            and save Step 2 EDA plots to ``results/figures/``.

    Returns:
        None
    """
    train_signals, train_labels = load_raw(config.RAW_DIR / "mitbih_train.csv")
    test_signals, test_labels = load_raw(config.RAW_DIR / "mitbih_test.csv")
    train_rows, val_rows = stratified_val_split(train_labels, config.VAL_FRAC, config.SEED)

    for name, signals, labels, row_ids in (
        ("train", train_signals, train_labels, train_rows),
        ("val", train_signals, train_labels, val_rows),
        ("test", test_signals, test_labels, np.arange(len(test_labels))),
    ):
        arrays = process(signals[row_ids], window_len=config.WINDOW_LEN)
        split_labels = labels[row_ids]
        save_split(name, arrays, split_labels, row_ids)
        counts = np.bincount(split_labels, minlength=len(config.CLASS_NAMES))
        print(f"{name:5} X={arrays['X'].shape} X_win={arrays['X_win'].shape} classes={counts}")
        if diagnostics and name == "train":
            describe_windows(arrays["length"], split_labels)
            plot_class_beats(arrays["X"], split_labels)
            plot_beat_lengths(arrays["length"], split_labels)

    if diagnostics:
        print("Exact duplicates:", duplicate_report(train_signals, test_signals))


def describe_windows(lengths: np.ndarray, labels: np.ndarray) -> None:
    """Print per-class median beat lengths and padding-free coverage for candidate window widths.

    Args:
        lengths (np.ndarray): Int64 array of shape (n_beats,), true beat lengths.
        labels (np.ndarray): Int64 array of shape (n_beats,), class labels in 0..4.

    Returns:
        None
    """
    print(f"Train beat length: min={lengths.min()}, median={np.median(lengths):g}, max={lengths.max()}")
    windows = sorted({config.WINDOW_LEN, 50, 60, 70, 80, 90, 100})
    for class_id, class_name in enumerate(config.CLASS_NAMES):
        class_lengths = lengths[labels == class_id]
        if len(class_lengths) == 0:
            continue
        coverage = ", ".join(f"{w}: {np.mean(class_lengths >= w):.1%}" for w in windows)
        print(f"  {class_name}: median={np.median(class_lengths):g}; coverage by samples [{coverage}]")


def plot_class_beats(X: np.ndarray, labels: np.ndarray, n_samples: int = 20, seed: int = config.SEED) -> None:
    """Plot the class mean waveform overlaid on up to ``n_samples`` random beats per class.

    Args:
        X (np.ndarray): Float32 array of shape (n_beats, 187), normalised full ECG beats.
        labels (np.ndarray): Int64 array of shape (n_beats,), class labels in 0..4.
        n_samples (int): Maximum number of individual random beats drawn per class.
        seed (int): Random seed for sampling beats.

    Returns:
        None
    """
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(seed)
    time = np.arange(X.shape[1]) / config.FS
    window_sec = config.WINDOW_LEN / config.FS
    fig, axes = plt.subplots(1, len(config.CLASS_NAMES), figsize=(15, 3), sharey=True, layout="constrained")

    for ax, (class_id, class_name) in zip(axes, enumerate(config.CLASS_NAMES)):
        rows = np.flatnonzero(labels == class_id)
        chosen = rng.choice(rows, size=min(n_samples, len(rows)), replace=False)
        for row in chosen:
            ax.plot(time, X[row], color="gray", alpha=0.25, linewidth=0.8)
        ax.plot(time, X[rows].mean(axis=0), color="tab:blue", linewidth=2, label="Mean")
        ax.axvline(window_sec, color="tab:red", linestyle="--", linewidth=1, label=f"{config.WINDOW_LEN}-sample crop")
        ax.set(title=f"{class_name} (n={len(rows)})", xlabel="Seconds")

    axes[0].set_ylabel("Z-scored amplitude")
    axes[0].legend(fontsize=8)
    fig.suptitle("Training ECG beats by class (mean + 20 random beats)")
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIG_DIR / "eda_class_beats.png", dpi=150)
    plt.close(fig)


def plot_beat_lengths(lengths: np.ndarray, labels: np.ndarray) -> None:
    """Plot the distribution of true (unpadded) beat lengths per class with the window cutoff marked.

    Args:
        lengths (np.ndarray): Int64 array of shape (n_beats,), true beat lengths in samples.
        labels (np.ndarray): Int64 array of shape (n_beats,), class labels in 0..4.

    Returns:
        None
    """
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(config.CLASS_NAMES), figsize=(15, 3), sharex=True, layout="constrained")
    bins = np.arange(0, config.N_SAMPLES + 10, 5)

    for ax, (class_id, class_name) in zip(axes, enumerate(config.CLASS_NAMES)):
        class_lengths = lengths[labels == class_id]
        ax.hist(class_lengths, bins=bins, color="tab:blue", alpha=0.75)
        ax.axvline(config.WINDOW_LEN, color="tab:red", linestyle="--", linewidth=1.2, label=f"window={config.WINDOW_LEN}")
        ax.set(title=f"{class_name} (med={np.median(class_lengths):.0f})", xlabel="True length (samples)")

    axes[0].set_ylabel("Beat count")
    axes[0].legend(fontsize=8)
    fig.suptitle("Training beat unpadded length distributions by class")
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIG_DIR / "eda_beat_lengths.png", dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for preprocessing Kaggle MIT-BIH CSVs or generating EDA plots.

    Args:
        argv (list[str] | None): Optional CLI argument list (uses sys.argv if None).

    Returns:
        None
    """
    parser = argparse.ArgumentParser(description="Create train, validation, and test ECG files.")
    parser.add_argument("--diagnostics", action="store_true", help="Report padding coverage, duplicates, and save EDA plots.")
    parser.add_argument("--plots-only", action="store_true", help="Save Step 2 EDA plots from existing processed train.npz.")
    args = parser.parse_args(argv)
    if args.plots_only:
        train = load_arrays("train")
        describe_windows(train["length"], train["y"])
        plot_class_beats(train["X"], train["y"])
        plot_beat_lengths(train["length"], train["y"])
        print(f"Saved EDA plots to {config.FIG_DIR}")
    else:
        prepare_splits(args.diagnostics)


if __name__ == "__main__":
    main()
