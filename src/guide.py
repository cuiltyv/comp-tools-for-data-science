"""Explore the processed dataset: ``python -m src.guide --split train``."""

import argparse

import numpy as np

from src import config
from src.data import load_split


def main(argv: list[str] | None = None) -> None:
    """Show the full and windowed signal shapes and the shared class counts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "val", "test"), default="train")
    args = parser.parse_args(argv)
    full_signals, labels = load_split(args.split, variant="full")
    window_signals, _ = load_split(args.split, variant="window")
    counts = np.bincount(labels, minlength=len(config.CLASS_NAMES))
    print(f"{args.split}: full={full_signals.shape}, window={window_signals.shape}")
    print("Class counts:", dict(zip(config.CLASS_NAMES, counts.tolist())))


if __name__ == "__main__":
    main()
