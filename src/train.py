"""
train.py
--------
Full training loop for the Deep Learning Career Profile Matching project.

Steps:
  1. Load and split dataset.
  2. Fit encoder on training data.
  3. Build TripletDataset + DataLoaders.
  4. Instantiate ProfileEncoder + TripletLoss.
  5. Train for ``NUM_EPOCHS`` epochs with Adam optimiser.
  6. Track train / val loss each epoch; save the best model checkpoint.
  7. Persist loss history as JSON and plot the loss curve as PNG.

Usage:
    python src/train.py
"""

import json
import os
import sys
import time
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

# Local imports - ensure src/ is on the path when running directly
sys.path.insert(0, os.path.dirname(__file__))

from model import ProfileEncoder, TripletLoss, TripletNet
from preprocessing import StudentProfileEncoder, split_dataset
from triplet_dataset import TripletDataset, build_triplets

# ── Configuration ─────────────────────────────────────────────────────────────
DATA_DIR = r"C:\Users\lokes\Desktop\4-2PROJECT\data"
MODELS_DIR = r"C:\Users\lokes\Desktop\4-2PROJECT\models"
RESULTS_DIR = r"C:\Users\lokes\Desktop\4-2PROJECT\results"

BEST_MODEL_PATH = os.path.join(MODELS_DIR, "best_model.pth")
LOSS_HISTORY_PATH = os.path.join(RESULTS_DIR, "loss_history.json")
LOSS_CURVE_PATH = os.path.join(RESULTS_DIR, "loss_curve.png")

# Hyperparameters
NUM_EPOCHS: int = 100
BATCH_SIZE: int = 32
LEARNING_RATE: float = 1e-3
EMBEDDING_DIM: int = 32
TRIPLET_MARGIN: float = 1.0
NUM_WORKERS: int = 0           # set >0 on Linux/Mac for faster loading

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ── Data helpers ──────────────────────────────────────────────────────────────

def load_or_split(
    data_dir: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load pre-computed train/val/test CSVs, or generate them from the full
    profiles CSV if they do not exist.

    Parameters
    ----------
    data_dir : str
        Directory containing ``student_profiles.csv`` (and the split CSVs).

    Returns
    -------
    (train_df, val_df, test_df) : tuple of pd.DataFrame
    """
    train_path = os.path.join(data_dir, "train.csv")
    val_path = os.path.join(data_dir, "val.csv")
    test_path = os.path.join(data_dir, "test.csv")

    if all(os.path.exists(p) for p in [train_path, val_path, test_path]):
        train_df = pd.read_csv(train_path)
        val_df = pd.read_csv(val_path)
        test_df = pd.read_csv(test_path)
        print(f"Loaded splits - train: {len(train_df)}, val: {len(val_df)}, test: {len(test_df)}")
    else:
        profiles_path = os.path.join(data_dir, "student_profiles.csv")
        if not os.path.exists(profiles_path):
            raise FileNotFoundError(
                f"Dataset not found at {profiles_path}. "
                "Run generate_dataset.py first."
            )
        df = pd.read_csv(profiles_path)
        train_df, val_df, test_df = split_dataset(df)

    return train_df, val_df, test_df


# ── Epoch helpers ─────────────────────────────────────────────────────────────

def run_epoch(
    loader: DataLoader,
    net: TripletNet,
    criterion: TripletLoss,
    optimiser: torch.optim.Optimizer | None,
    device: torch.device,
    train: bool = True,
) -> float:
    """
    Run one epoch (train or validation) and return the mean loss.

    Parameters
    ----------
    loader : DataLoader
    net : TripletNet
    criterion : TripletLoss
    optimiser : torch.optim.Optimizer or None
        Required when ``train=True``; ignored otherwise.
    device : torch.device
    train : bool
        If True, perform gradient updates; otherwise evaluate in no-grad mode.

    Returns
    -------
    float
        Mean batch loss for this epoch.
    """
    net.train(train)
    total_loss: float = 0.0
    n_batches: int = 0

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for anchor, positive, negative in loader:
            anchor = anchor.to(device)
            positive = positive.to(device)
            negative = negative.to(device)

            emb_a, emb_p, emb_n = net(anchor, positive, negative)
            loss = criterion(emb_a, emb_p, emb_n)

            if train and optimiser is not None:
                optimiser.zero_grad()
                loss.backward()
                optimiser.step()

            total_loss += loss.item()
            n_batches += 1

    return total_loss / max(n_batches, 1)


# ── Plotting ──────────────────────────────────────────────────────────────────

def plot_loss_curve(
    train_losses: List[float],
    val_losses: List[float],
    save_path: str,
) -> None:
    """
    Plot and save the train / val loss curve.

    Parameters
    ----------
    train_losses : list of float
    val_losses : list of float
    save_path : str
        Absolute path where the PNG will be saved.
    """
    epochs = range(1, len(train_losses) + 1)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(epochs, train_losses, label="Train Loss", linewidth=2, color="#1f77b4")
    ax.plot(epochs, val_losses, label="Val Loss", linewidth=2, color="#ff7f0e", linestyle="--")
    ax.set_xlabel("Epoch", fontsize=13)
    ax.set_ylabel("Triplet Loss", fontsize=13)
    ax.set_title("Training & Validation Loss - Profile Embedding Network", fontsize=14)
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.4)
    ax.set_xlim(1, len(train_losses))

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Loss curve saved -> {save_path}")


# ── Main training loop ────────────────────────────────────────────────────────

def train(
    num_epochs: int = NUM_EPOCHS,
    batch_size: int = BATCH_SIZE,
    learning_rate: float = LEARNING_RATE,
    embedding_dim: int = EMBEDDING_DIM,
) -> Dict[str, object]:
    """
    Run the full training pipeline.

    Parameters
    ----------
    num_epochs : int
    batch_size : int
    learning_rate : float
    embedding_dim : int

    Returns
    -------
    dict
        Summary dictionary with keys: final_train_loss, final_val_loss, best_epoch.
    """
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print(f"\n{'=' * 60}")
    print("  Deep Learning Career Profile Matching - Training")
    print(f"  Device: {DEVICE}")
    print(f"{'=' * 60}\n")

    # ── 1. Data ───────────────────────────────────────────────────────────────
    train_df, val_df, _ = load_or_split(DATA_DIR)

    encoder = StudentProfileEncoder()
    encoder.fit(train_df)
    input_dim = encoder.feature_dim
    print(f"Feature dimension : {input_dim}")

    # Pre-build triplets for validation (deterministic)
    val_triplets = build_triplets(val_df, encoder, max_triplets_per_anchor=3)

    train_dataset = TripletDataset(df=train_df, encoder=encoder)
    val_dataset = TripletDataset(df=val_df, encoder=encoder, prebuilt_triplets=val_triplets)

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=NUM_WORKERS, drop_last=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, num_workers=NUM_WORKERS
    )

    print(f"Train triplets    : {len(train_dataset)}")
    print(f"Val triplets      : {len(val_dataset)}\n")

    # ── 2. Model ──────────────────────────────────────────────────────────────
    profile_encoder = ProfileEncoder(input_dim=input_dim, embedding_dim=embedding_dim).to(DEVICE)
    net = TripletNet(encoder=profile_encoder).to(DEVICE)
    criterion = TripletLoss(margin=TRIPLET_MARGIN).to(DEVICE)
    optimiser = torch.optim.Adam(net.parameters(), lr=learning_rate)

    total_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print(f"Model parameters  : {total_params:,}")

    # ── 3. Training loop ──────────────────────────────────────────────────────
    train_losses: List[float] = []
    val_losses: List[float] = []

    best_val_loss = float("inf")
    best_epoch = 1
    start_time = time.time()

    for epoch in range(1, num_epochs + 1):
        train_loss = run_epoch(train_loader, net, criterion, optimiser, DEVICE, train=True)
        val_loss = run_epoch(val_loader, net, criterion, optimiser=None, device=DEVICE, train=False)

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        # Save best checkpoint
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": net.state_dict(),
                    "optimiser_state_dict": optimiser.state_dict(),
                    "val_loss": val_loss,
                    "input_dim": input_dim,
                    "embedding_dim": embedding_dim,
                },
                BEST_MODEL_PATH,
            )

        # Progress print every 10 epochs
        if epoch % 10 == 0 or epoch == 1:
            elapsed = time.time() - start_time
            print(
                f"  Epoch [{epoch:>3}/{num_epochs}] "
                f"| Train Loss: {train_loss:.4f} "
                f"| Val Loss: {val_loss:.4f} "
                f"| Elapsed: {elapsed:.1f}s"
            )

    # ── 4. Persist results ────────────────────────────────────────────────────
    loss_history = {
        "train_losses": train_losses,
        "val_losses": val_losses,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "num_epochs": num_epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "embedding_dim": embedding_dim,
    }

    with open(LOSS_HISTORY_PATH, "w") as f:
        json.dump(loss_history, f, indent=2)
    print(f"\nLoss history saved -> {LOSS_HISTORY_PATH}")

    plot_loss_curve(train_losses, val_losses, LOSS_CURVE_PATH)

    # ── 5. Final report ───────────────────────────────────────────────────────
    final_train = train_losses[-1]
    final_val = val_losses[-1]
    total_time = time.time() - start_time

    print(f"\n{'=' * 60}")
    print(f"  Final train loss : {final_train:.4f}")
    print(f"  Final val loss   : {final_val:.4f}")
    print(f"  Best epoch       : {best_epoch}  (val loss: {best_val_loss:.4f})")
    print(f"  Total time       : {total_time:.1f}s")
    print(f"  Best model saved -> {BEST_MODEL_PATH}")
    print(f"{'=' * 60}\n")

    return {
        "final_train_loss": final_train,
        "final_val_loss": final_val,
        "best_epoch": best_epoch,
    }


if __name__ == "__main__":
    train()
