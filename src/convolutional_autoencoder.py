"""Train the 1D ECG convolutional autoencoder and export its bottleneck codes."""
import argparse
import json
import math
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from src import config
from src.data import load_arrays
from src.embeddings import save_embedding


def conv_block(in_channels: int, out_channels: int, kernel_size: int) -> nn.Sequential:
    """Create one 1D convolutional block: Conv1d -> BatchNorm1d -> ReLU -> MaxPool1d(2).

    Args:
        in_channels (int): Number of input channels.
        out_channels (int): Number of output feature channels.
        kernel_size (int): Temporal convolution kernel width (uses same-padding).

    Returns:
        nn.Sequential: Module mapping tensor shape (batch, in_channels, length)
            to (batch, out_channels, length // 2).
    """
    return nn.Sequential(
        nn.Conv1d(in_channels, out_channels, kernel_size, padding=kernel_size // 2),
        nn.BatchNorm1d(out_channels),
        nn.ReLU(),
        nn.MaxPool1d(2),
    )


class CNNEncoder(nn.Module):
    """Shared 1D CNN encoder backbone mapping raw/windowed beats to fixed-size embeddings."""

    def __init__(self, code_size: int) -> None:
        """Initialise the 3-block 1D CNN encoder and linear projection head.

        Args:
            code_size (int): Output embedding dimension (e.g., 8 or 32).

        Returns:
            None
        """
        super().__init__()
        self.blocks = nn.Sequential(
            conv_block(1, 32, 7),
            conv_block(32, 64, 5),
            conv_block(64, 128, 5),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Linear(128, code_size)

    def forward(self, signals: torch.Tensor) -> torch.Tensor:
        """Encode a batch of 1D ECG beats into fixed-width latent vectors.

        Args:
            signals (torch.Tensor): Float32 tensor of shape (batch, n_samples).

        Returns:
            torch.Tensor: Float32 tensor of shape (batch, code_size).
        """
        features = self.blocks(signals.unsqueeze(1))      # (batch, 128, n_samples // 8)
        pooled = self.pool(features).squeeze(-1)          # (batch, 128)
        return self.head(pooled)                          # (batch, code_size)


class CNNAutoencoder(nn.Module):
    """1D CNN encoder paired with a 2-layer MLP decoder for masked beat reconstruction."""

    def __init__(self, input_samples: int, code_size: int) -> None:
        """Initialise the encoder and dense reconstruction decoder.

        Args:
            input_samples (int): Number of samples per beat (e.g., 50 or 187).
            code_size (int): Bottleneck embedding dimension.

        Returns:
            None
        """
        super().__init__()
        self.encoder = CNNEncoder(code_size)
        self.decoder = nn.Sequential(
            nn.Linear(code_size, 64),
            nn.ReLU(),
            nn.Linear(64, input_samples),
        )

    def forward(self, signals: torch.Tensor) -> torch.Tensor:
        """Encode and reconstruct a batch of ECG beats.

        Args:
            signals (torch.Tensor): Float32 tensor of shape (batch, input_samples).

        Returns:
            torch.Tensor: Float32 tensor of shape (batch, input_samples), reconstructed beats.
        """
        return self.decoder(self.encoder(signals))


def masked_mse(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Compute mean squared error over real (unpadded) samples only.

    Args:
        prediction (torch.Tensor): Float32 tensor of shape (batch, n_samples).
        target (torch.Tensor): Float32 tensor of shape (batch, n_samples).
        mask (torch.Tensor): Bool or float tensor of shape (batch, n_samples), True/1 on real samples.

    Returns:
        torch.Tensor: Scalar float32 tensor containing the masked MSE.
    """
    return ((prediction - target).square() * mask).sum() / mask.sum().clamp_min(1)


@torch.no_grad()
def validation_loss(model: CNNAutoencoder, loader: DataLoader, device: torch.device) -> float:
    """Evaluate exact sample-weighted masked MSE across a validation DataLoader.

    Args:
        model (CNNAutoencoder): Autoencoder to evaluate.
        loader (DataLoader): Yields (signals, mask) batches of shape (batch, n_samples).
        device (torch.device): Target compute device.

    Returns:
        float: Masked MSE averaged over all real validation samples.
    """
    model.eval()
    squared_error, real_samples = 0.0, 0
    for signals, mask in loader:
        real_samples += mask.sum().item()
        signals, mask = signals.to(device), mask.to(device)
        squared_error += ((model(signals) - signals).square() * mask).sum().item()
    return squared_error / real_samples


def train_autoencoder(
    X_train: np.ndarray,
    mask_train: np.ndarray,
    X_val: np.ndarray,
    mask_val: np.ndarray,
    code_size: int,
    *,
    epochs: int = 50,
    batch_size: int = 256,
    seed: int = config.SEED,
    device: str | torch.device | None = None,
) -> tuple[CNNAutoencoder, pd.DataFrame, int]:
    """Train the autoencoder without labels and restore the best validation checkpoint.

    Args:
        X_train (np.ndarray): Float32 array of shape (n_train, n_samples), training beats.
        mask_train (np.ndarray): Bool array of shape (n_train, n_samples), real-sample mask.
        X_val (np.ndarray): Float32 array of shape (n_val, n_samples), validation beats.
        mask_val (np.ndarray): Bool array of shape (n_val, n_samples), real-sample mask.
        code_size (int): Bottleneck embedding dimension.
        epochs (int): Number of training epochs.
        batch_size (int): Mini-batch size.
        seed (int): Random seed for model initialisation and shuffling.
        device (str | torch.device | None): Compute device; defaults to CUDA, then MPS, then CPU.

    Returns:
        tuple[CNNAutoencoder, pd.DataFrame, int]:
            - model: Best-validation ``CNNAutoencoder`` in eval mode.
            - history: DataFrame with columns ['epoch', 'train', 'validation'].
            - best_epoch: 1-indexed epoch with lowest validation masked MSE.
    """
    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    device = torch.device(device)
    print(f"device: {device}")
    torch.manual_seed(seed)
    model = CNNAutoencoder(X_train.shape[1], code_size).to(device)

    train_ds = TensorDataset(torch.as_tensor(X_train, dtype=torch.float32), torch.as_tensor(mask_train))
    val_ds = TensorDataset(torch.as_tensor(X_val, dtype=torch.float32), torch.as_tensor(mask_val))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              generator=torch.Generator().manual_seed(seed))
    val_loader = DataLoader(val_ds, batch_size=batch_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    best_loss, best_state, best_epoch = math.inf, None, 0
    history = []
    print(f"Training ae_{code_size} on {device} ({epochs} epochs, {len(train_loader)} batches/epoch)")

    for epoch in range(1, epochs + 1):
        model.train()
        squared_error, real_samples = 0.0, 0
        progress = tqdm(train_loader, desc=f"Epoch {epoch:02d}/{epochs}", leave=False)
        for signals, mask in progress:
            signals, mask = signals.to(device), mask.to(device)
            optimizer.zero_grad()
            loss = masked_mse(model(signals), signals, mask)
            loss.backward()
            optimizer.step()
            count = mask.sum().item()
            squared_error += loss.item() * count
            real_samples += count
            progress.set_postfix(train_mse=f"{squared_error / real_samples:.5f}")

        train_loss = squared_error / real_samples
        val_loss = validation_loss(model, val_loader, device)
        history.append({"epoch": epoch, "train": train_loss, "validation": val_loss})
        is_best = val_loss < best_loss
        if is_best:
            best_loss, best_epoch = val_loss, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"Epoch {epoch:02d}/{epochs} | train_mse={train_loss:.5f} | val_mse={val_loss:.5f}{' *' if is_best else ''}")

    model.load_state_dict(best_state)
    return model.eval(), pd.DataFrame(history), best_epoch


@torch.no_grad()
def predict(model: nn.Module, signals: np.ndarray, batch_size: int = 1024) -> np.ndarray:
    """Run an encoder or full autoencoder in batches and return a NumPy array on CPU.

    Args:
        model (nn.Module): PyTorch module (``CNNEncoder`` or ``CNNAutoencoder``).
        signals (np.ndarray): Float array of shape (n_beats, n_samples).
        batch_size (int): Number of beats per inference batch.

    Returns:
        np.ndarray: Float32 array of shape (n_beats, code_size) for the encoder,
            or (n_beats, n_samples) for the full autoencoder.
    """
    model.eval()
    device = next(model.parameters()).device
    inputs = torch.as_tensor(signals, dtype=torch.float32)
    return np.concatenate([model(batch.to(device)).cpu().numpy() for batch in inputs.split(batch_size)])


def pretrained_checkpoint_dir(code_size: int, variant: str = config.INPUT_VARIANT) -> Path:
    """Return the committed pretrained checkpoint directory for an autoencoder size.

    Args:
        code_size (int): Bottleneck embedding dimension (e.g., 4, 8, 16, 32).
        variant (str): Input signal variant, 'window' (50 samples) or 'full' (187 samples).

    Returns:
        Path: Directory under ``<repo>/models/`` holding ``weights.pt`` and ``training_history.json``.
    """
    folder = f"ae_{code_size}" if variant == "window" else f"ae_{code_size}_{variant}"
    return config.ROOT / "models" / folder


def save_pretrained_checkpoint(model: CNNAutoencoder, history: pd.DataFrame, checkpoint_dir: Path) -> None:
    """Save CPU model weights and JSON training history for cross-machine reproducibility.

    Args:
        model (CNNAutoencoder): Trained autoencoder (best validation state).
        history (pd.DataFrame): DataFrame with columns ['epoch', 'train', 'validation'].
        checkpoint_dir (Path): Target checkpoint directory under ``models/``.

    Returns:
        None
    """
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, checkpoint_dir / "weights.pt")
    records = history[["epoch", "train", "validation"]].to_dict(orient="records")
    (checkpoint_dir / "training_history.json").write_text(json.dumps(records, indent=2))


def load_pretrained_autoencoder(
    input_samples: int,
    code_size: int,
    checkpoint_dir: Path,
    device: str | torch.device = "cpu",
) -> tuple[CNNAutoencoder, pd.DataFrame | None, int | None]:
    """Load a committed autoencoder ``weights.pt`` checkpoint (and optional JSON history).

    Args:
        input_samples (int): Number of samples per beat (e.g., 50 or 187).
        code_size (int): Bottleneck embedding dimension.
        checkpoint_dir (Path): Directory containing ``weights.pt`` (and optionally ``training_history.json``).
        device (str | torch.device): Inference device (defaults to 'cpu' for cross-machine consistency).

    Returns:
        tuple[CNNAutoencoder, pd.DataFrame | None, int | None]:
            - model: Loaded ``CNNAutoencoder`` in eval mode on ``device``.
            - history: DataFrame with columns ['epoch', 'train', 'validation'], or None if absent.
            - best_epoch: 1-indexed epoch with lowest validation masked MSE, or None if no history.
    """
    weights_path = checkpoint_dir / "weights.pt"
    try:
        state = torch.load(weights_path, map_location="cpu", weights_only=True)
    except TypeError:
        state = torch.load(weights_path, map_location="cpu")

    model = CNNAutoencoder(input_samples, code_size)
    model.load_state_dict(state)
    model = model.to(torch.device(device)).eval()

    history_path = checkpoint_dir / "training_history.json"
    if history_path.is_file():
        history = pd.DataFrame(json.loads(history_path.read_text()))
        best_idx = int(history["validation"].idxmin())
        best_epoch = int(history.loc[best_idx, "epoch"])
        return model, history, best_epoch
    return model, None, None


def export_autoencoders(
    dimensions: list[int],
    *,
    variant: str,
    epochs: int = 50,
    batch_size: int = 256,
    device: str | None = None,
    include_test: bool = False,
    use_pretrained: bool = True,
    save_pretrained: bool = False,
) -> None:
    """Export autoencoder embeddings, weights, histories, and plots for each dimension.

    When ``use_pretrained=True`` and a committed ``models/ae_<d>/weights.pt`` exists, loads the
    frozen weights on CPU by default so all machines produce identical embeddings and downstream
    graphs. Pass ``use_pretrained=False`` (or CLI ``--retrain``) to train from scratch.

    Args:
        dimensions (list[int]): Bottleneck dimensions to export (e.g., [4, 8, 16, 32]).
        variant (str): Input signal variant, 'window' (50 samples) or 'full' (187 samples).
        epochs (int): Training epochs per model (used when training from scratch).
        batch_size (int): Mini-batch size.
        device (str | None): Optional PyTorch device name ('cpu', 'cuda', 'mps'). Defaults to 'cpu'
            for pretrained inference and CUDA -> MPS -> CPU when training from scratch.
        include_test (bool): If True, also encode and save the test split.
        use_pretrained (bool): If True, load committed ``models/ae_<d>/weights.pt`` when available.
        save_pretrained (bool): If True, save newly trained checkpoints into ``models/``.

    Returns:
        None
    """
    key = {"full": "X", "window": "X_win"}[variant]
    split_names = ("train", "val", "test") if include_test else ("train", "val")
    splits = {name: load_arrays(name) for name in split_names}
    width = splits["train"][key].shape[1]
    masks = {name: data["mask"][:, :width] for name, data in splits.items()}

    dimensions = sorted(set(dimensions))
    plot_dim = config.EMBED_DIM if config.EMBED_DIM in dimensions else dimensions[0]
    histories = {}

    for d in dimensions:
        name = f"ae_{d}"
        folder = config.EMBED_DIR / name
        ckpt_dir = pretrained_checkpoint_dir(d, variant)
        ckpt_weights = ckpt_dir / "weights.pt"

        if use_pretrained and ckpt_weights.is_file():
            infer_device = device if device is not None else "cpu"
            model, history, best_epoch = load_pretrained_autoencoder(width, d, ckpt_dir, device=infer_device)
            if history is not None and best_epoch is not None:
                best_val = float(history.loc[history["epoch"] == best_epoch, "validation"].iloc[0])
                trained_epochs = int(history["epoch"].max())
            else:
                val_ds = TensorDataset(
                    torch.as_tensor(splits["val"][key], dtype=torch.float32),
                    torch.as_tensor(masks["val"]),
                )
                val_loader = DataLoader(val_ds, batch_size=batch_size)
                best_val = validation_loss(model, val_loader, next(model.parameters()).device)
                best_epoch, trained_epochs = 0, epochs
            source = "pretrained"
            print(f"{name}: loaded pretrained weights from {ckpt_weights.relative_to(config.ROOT)} "
                  f"(device={infer_device}, best epoch {best_epoch}, validation masked MSE {best_val:.5f})")
        else:
            model, history, best_epoch = train_autoencoder(
                splits["train"][key], masks["train"],
                splits["val"][key], masks["val"],
                code_size=d, epochs=epochs, batch_size=batch_size, seed=config.SEED, device=device,
            )
            best_val = float(history.loc[best_epoch - 1, "validation"])
            trained_epochs = epochs
            source = "trained"
            if save_pretrained:
                save_pretrained_checkpoint(model, history, ckpt_dir)
                print(f"{name}: saved canonical checkpoint to {ckpt_dir.relative_to(config.ROOT)}")
            print(f"{name}: best epoch {best_epoch}, validation masked MSE {best_val:.5f}")

        metadata = {
            "method": "cnn_autoencoder",
            "input_variant": variant,
            "source": source,
            "best_epoch": best_epoch,
            "best_val_loss": best_val,
            "epochs": trained_epochs,
        }
        for split_name, data in splits.items():
            codes = predict(model.encoder, data[key], batch_size=batch_size)
            save_embedding(name, split_name, codes, data["y"], idx=data["idx"], metadata=metadata)
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, folder / "weights.pt")
        if history is not None:
            history.to_csv(folder / "training_history.csv", index=False)
            histories[d] = history
        if d == plot_dim:
            plot_reconstructions(model, splits["val"][key], masks["val"], splits["val"]["y"], d)

    if histories:
        plot_training_curves(histories)


def plot_reconstructions(
    model: CNNAutoencoder,
    signals: np.ndarray,
    mask: np.ndarray,
    labels: np.ndarray,
    dimension: int,
) -> None:
    """Plot one validation beat and its reconstruction per class over real samples.

    Args:
        model (CNNAutoencoder): Trained autoencoder.
        signals (np.ndarray): Float32 array of shape (n_val, n_samples), validation beats.
        mask (np.ndarray): Bool array of shape (n_val, n_samples), real-sample mask.
        labels (np.ndarray): Int array of shape (n_val,), class labels.
        dimension (int): Bottleneck dimension shown in the figure title.

    Returns:
        None
    """

    classes, rows = np.unique(labels, return_index=True)
    rebuilt = predict(model, signals[rows])
    fig, axes = plt.subplots(1, len(rows), figsize=(4 * len(rows), 3.5), squeeze=False,
                             sharey=True, layout="constrained")
    time = np.arange(signals.shape[1]) / config.FS
    for ax, class_id, row, rec in zip(axes[0], classes, rows, rebuilt):
        m = mask[row].astype(bool)
        ax.plot(time[m], signals[row, m], label="Original")
        ax.plot(time[m], rec[m], "--", label="Reconstruction")
        ax.set(title=config.CLASS_NAMES[class_id], xlabel="Seconds")
    axes[0, 0].legend()
    fig.suptitle(f"Validation reconstructions ({dimension} dimensions)")
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIG_DIR / "ae_reconstructions.png", dpi=150)
    plt.close(fig)


def plot_training_curves(histories: dict[int, pd.DataFrame]) -> None:
    """Save a log-scale validation masked-MSE plot across trained bottleneck dimensions.

    Args:
        histories (dict[int, pd.DataFrame]): Mapping from dimension to training history DataFrame.

    Returns:
        None
    """

    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    for d, history in histories.items():
        ax.plot(history["epoch"], history["validation"], label=f"{d} dims")
    ax.set(xlabel="Epoch", ylabel="Validation masked MSE", yscale="log")
    ax.legend()
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIG_DIR / "ae_validation_loss.png", dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for training and exporting CNN autoencoders.

    Args:
        argv (list[str] | None): Optional CLI argument list (uses sys.argv if None).

    Returns:
        None
    """
    parser = argparse.ArgumentParser(description=__doc__)
    #the nargs + makes things a list and executes things with given parameters sequentially
    parser.add_argument("--dims", nargs="+", type=int, default=config.EMBED_DIMS)
    parser.add_argument("--variant", choices=("window", "full"), default=config.INPUT_VARIANT)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", help="PyTorch device; defaults to CUDA, then MPS, then CPU.")
    parser.add_argument("--include-test", action="store_true", help="Also export test codes for final evaluation.")
    parser.add_argument("--retrain", action="store_true", help="Train from scratch instead of loading committed models/ae_*/weights.pt.")
    parser.add_argument("--save-pretrained", action="store_true", help="Save trained weights and history under models/ for cross-machine reuse.")
    args = parser.parse_args(argv)
    export_autoencoders(
        args.dims,
        variant=args.variant,
        epochs=args.epochs,
        batch_size=args.batch_size,
        device=args.device,
        include_test=args.include_test,
        use_pretrained=not args.retrain,
        save_pretrained=args.save_pretrained,
    )


if __name__ == "__main__":
    main()
