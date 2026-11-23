"""Train the ECG convolutional autoencoder and export its bottleneck codes."""

import argparse
from dataclasses import dataclass
import json
import math

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src import config
from src.data import BeatSplit, load_beat_split
from src.embeddings import save_embedding


def conv_block(input_channels: int, output_channels: int, width: int) -> nn.Sequential:
    """Detect short waveform patterns, then halve the temporal resolution."""
    return nn.Sequential(
        nn.Conv1d(input_channels, output_channels, width, padding=width // 2),
        nn.BatchNorm1d(output_channels),
        nn.ReLU(),
        nn.MaxPool1d(2),
    )


class CNNEncoder(nn.Module):
    """Map a batch of beats (rows × samples) to fixed-width codes."""

    def __init__(self, code_size: int) -> None:
        super().__init__()
        self.blocks = nn.Sequential(conv_block(1, 32, 7), conv_block(32, 64, 5), conv_block(64, 128, 5))
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Linear(128, code_size)

    def forward(self, signals: torch.Tensor) -> torch.Tensor:
        features = self.blocks(signals.unsqueeze(1))
        return self.head(self.pool(features).squeeze(-1))


class CNNAutoencoder(nn.Module):
    """Use a CNN encoder and a small dense decoder to reconstruct each beat."""

    def __init__(self, input_samples: int, code_size: int) -> None:
        super().__init__()
        if input_samples < 8 or code_size < 1:
            raise ValueError("The autoencoder needs at least 8 input samples and a positive code size")
        self.encoder = CNNEncoder(code_size)
        self.decoder = nn.Sequential(nn.Linear(code_size, 64), nn.ReLU(), nn.Linear(64, input_samples))

    def forward(self, signals: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(signals))


@dataclass
class TrainingResult:
    """The best validation model, its epoch, and the loss history for the run."""

    model: CNNAutoencoder
    history: pd.DataFrame
    best_epoch: int

    @property
    def best_val_loss(self) -> float:
        return float(self.history.loc[self.best_epoch - 1, "validation"])


def masked_mse(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Average squared error over real samples only, excluding trailing padding."""
    return ((prediction - target).square() * mask).sum() / mask.sum().clamp_min(1)


def beat_dataset(split: BeatSplit) -> TensorDataset:
    """Keep signals and masks on CPU; labels are not training inputs."""
    if not len(split.signals) or split.signals.shape != split.mask.shape or not split.mask.any():
        raise ValueError("Each split needs nonempty, aligned signals and masks with real samples")
    return TensorDataset(torch.as_tensor(split.signals, dtype=torch.float32), torch.as_tensor(split.mask))


@torch.no_grad()
def validation_loss(model: CNNAutoencoder, loader: DataLoader, device: torch.device) -> float:
    """Weight each validation batch by its number of real samples."""
    model.eval()
    squared_error, real_samples = 0.0, 0
    for signals, mask in loader:
        real_samples += mask.sum().item()
        signals, mask = signals.to(device), mask.to(device)
        squared_error += ((model(signals) - signals).square() * mask).sum().item()
    return squared_error / real_samples


def train_autoencoder(
    train: BeatSplit, val: BeatSplit, code_size: int, *, epochs: int = 50, batch_size: int = 256,
    seed: int = config.SEED, device: str | torch.device | None = None,
) -> TrainingResult:
    """Train without labels and restore the epoch with lowest masked validation error."""
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch_size must be positive")
    if train.signals.shape[1] != val.signals.shape[1]:
        raise ValueError("Training and validation beats must have the same sample width")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(seed)
    model = CNNAutoencoder(train.signals.shape[1], code_size).to(device)
    train_loader = DataLoader(beat_dataset(train), batch_size=batch_size, shuffle=True,
                              generator=torch.Generator().manual_seed(seed))
    val_loader = DataLoader(beat_dataset(val), batch_size=batch_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    best_loss, best_state, best_epoch = math.inf, None, 0
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        squared_error, real_samples = 0.0, 0
        for signals, mask in train_loader:
            count = mask.sum().item()
            if not count:
                continue
            signals, mask = signals.to(device), mask.to(device)
            optimizer.zero_grad()
            loss = masked_mse(model(signals), signals, mask)
            loss.backward()
            optimizer.step()
            squared_error += loss.item() * count
            real_samples += count

        val_loss = validation_loss(model, val_loader, device)
        history.append({"epoch": epoch, "train": squared_error / real_samples, "validation": val_loss})
        if math.isfinite(val_loss) and val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    if best_state is None:
        raise RuntimeError("Training did not produce a finite validation loss")
    model.load_state_dict(best_state)
    return TrainingResult(model.eval(), pd.DataFrame(history), best_epoch)


@torch.no_grad()
def predict(model: nn.Module, signals: np.ndarray, batch_size: int = 1024) -> np.ndarray:
    """Apply the encoder or full autoencoder in batches, returning CPU arrays."""
    model.eval()
    device = next(model.parameters()).device
    inputs = torch.as_tensor(signals, dtype=torch.float32)
    return np.concatenate([model(batch.to(device)).cpu().numpy() for batch in inputs.split(batch_size)])


def export_autoencoders(
    dimensions: list[int], *, variant: str, epochs: int = 50, batch_size: int = 256,
    device: str | None = None, include_test: bool = False,
) -> None:
    """Train one model per dimension and save codes, weights and diagnostic plots."""
    split_names = ("train", "val", "test") if include_test else ("train", "val")
    splits = {name: load_beat_split(name, variant) for name in split_names}
    dimensions = sorted(set(dimensions))
    if not dimensions or dimensions[0] < 1:
        raise ValueError("Provide at least one positive code dimension")
    plot_dimension = config.EMBED_DIM if config.EMBED_DIM in dimensions else dimensions[0]
    histories = {}
    for dimension in dimensions:
        result = train_autoencoder(splits["train"], splits["val"], dimension, epochs=epochs,
                                   batch_size=batch_size, seed=config.SEED, device=device)
        name = f"ae_{dimension}"
        folder = config.EMBED_DIR / name
        metadata = {
            "method": "cnn_autoencoder", "input_variant": variant, "dims": dimension,
            "input_samples": splits["train"].signals.shape[1], "seed": config.SEED,
            "masked_loss": True, "normalized": False, "best_epoch": result.best_epoch,
            "best_val_loss": result.best_val_loss, "epochs": epochs, "batch_size": batch_size,
        }
        for split_name, split in splits.items():
            codes = predict(result.model.encoder, split.signals, batch_size=batch_size)
            save_embedding(name, split_name, codes, split.labels, idx=split.row_ids, metadata=metadata)
        torch.save({key: value.cpu() for key, value in result.model.state_dict().items()}, folder / "weights.pt")
        result.history.to_csv(folder / "training_history.csv", index=False)
        (folder / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        histories[dimension] = result.history
        if dimension == plot_dimension:
            plot_reconstructions(result.model, splits["val"], dimension)
        print(f"{name}: best epoch {result.best_epoch}, validation masked MSE {result.best_val_loss:.5f}")
    plot_training_curves(histories)


def plot_reconstructions(model: CNNAutoencoder, split: BeatSplit, dimension: int) -> None:
    """Plot one validation beat per present class over its real samples."""
    import matplotlib.pyplot as plt

    classes, rows = np.unique(split.labels, return_index=True)
    rebuilt = predict(model, split.signals[rows])
    figure, axes = plt.subplots(1, len(rows), figsize=(4 * len(rows), 3.5), squeeze=False,
                                sharey=True, layout="constrained")
    time = np.arange(split.signals.shape[1]) / config.FS
    for axis, class_id, row, reconstruction in zip(axes[0], classes, rows, rebuilt):
        mask = split.mask[row].astype(bool)
        axis.plot(time[mask], split.signals[row, mask], label="Original")
        axis.plot(time[mask], reconstruction[mask], "--", label="Reconstruction")
        axis.set(title=config.CLASS_NAMES[class_id], xlabel="Seconds")
    axes[0, 0].legend()
    figure.suptitle(f"Validation reconstructions ({dimension} dimensions)")
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(config.FIG_DIR / "ae_reconstructions.png", dpi=150)
    plt.close(figure)


def plot_training_curves(histories: dict[int, pd.DataFrame]) -> None:
    """Save the validation loss curve for each trained code size."""
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(7, 4), layout="constrained")
    for dimension, history in histories.items():
        axis.plot(history["epoch"], history["validation"], label=f"{dimension} dims")
    axis.set(xlabel="Epoch", ylabel="Validation masked MSE", yscale="log")
    axis.legend()
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(config.FIG_DIR / "ae_validation_loss.png", dpi=150)
    plt.close(figure)


def main(argv: list[str] | None = None) -> None:
    """Run autoencoder training without a notebook or Colab-specific setup."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dims", nargs="+", type=int, default=config.EMBED_DIMS)
    parser.add_argument("--variant", choices=("window", "full"), default=config.INPUT_VARIANT)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", help="PyTorch device; defaults to CUDA if available, otherwise CPU.")
    parser.add_argument("--include-test", action="store_true", help="Also export test codes for final evaluation.")
    args = parser.parse_args(argv)
    export_autoencoders(args.dims, variant=args.variant, epochs=args.epochs, batch_size=args.batch_size,
                        device=args.device, include_test=args.include_test)


if __name__ == "__main__":
    main()
