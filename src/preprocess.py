"""Create processed ECG splits from the two Kaggle CSVs.

Run ``python -m src.preprocess --diagnostics`` to also inspect beat lengths,
window coverage by class, and exact duplicate counts.
"""

import argparse

import numpy as np

from src import config
from src.data import duplicate_report, load_raw, process, save_split, stratified_val_split


def prepare_splits(diagnostics: bool = False) -> None:
    """Keep the supplied test set separate and split training beats by class."""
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

    if diagnostics:
        print("Exact duplicates:", duplicate_report(train_signals, test_signals))


def describe_windows(lengths: np.ndarray, labels: np.ndarray) -> None:
    """Report how frequently candidate windows fit without padding, using train only."""
    print(f"Train beat length: min={lengths.min()}, median={np.median(lengths):g}, max={lengths.max()}")
    windows = sorted({config.WINDOW_LEN, 50, 60, 70, 80, 90, 100})
    for class_id, class_name in enumerate(config.CLASS_NAMES):
        class_lengths = lengths[labels == class_id]
        if not len(class_lengths):
            continue
        coverage = ", ".join(
            f"{width}: {np.mean(class_lengths >= width):.1%}" for width in windows
        )
        print(f"  {class_name}: median={np.median(class_lengths):g}; coverage by samples [{coverage}]")


def main(argv: list[str] | None = None) -> None:
    """Run preprocessing from the command line."""
    parser = argparse.ArgumentParser(description="Create train, validation, and test ECG files.")
    parser.add_argument("--diagnostics", action="store_true", help="Report padding coverage and exact duplicates.")
    args = parser.parse_args(argv)
    prepare_splits(args.diagnostics)


if __name__ == "__main__":
    main()
