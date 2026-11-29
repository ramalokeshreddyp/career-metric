"""
train_dim64.py
--------------
Training script for DeepCareerMatch with embedding_dim=64 (Review 3 config).

Configuration:
- Dataset: train.csv (560), val.csv (120)
- Model: ProfileEncoder(input_dim=22, embedding_dim=64)
- Loss: TripletLoss(margin=1.0)
- Optimizer: Adam(lr=1e-3)
- Epochs: 150, Batch: 32
- Saves best checkpoint to models/best_model_dim64.pth
"""

import json
import os
import sys
import time
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(__file__))

from model import ProfileEncoder, TripletLoss, TripletNet
from preprocessing import StudentProfileEncoder
from triplet_dataset import TripletDataset, build_triplets

# ---- Paths ----
DATA_DIR    = r"C:\Users\lokes\Desktop\4-2PROJECT\data"
MODELS_DIR  = r"C:\Users\lokes\Desktop\4-2PROJECT\models"
RESULTS_DIR = r"C:\Users\lokes\Desktop\4-2PROJECT\results"

BEST_MODEL_PATH   = os.path.join(MODELS_DIR,  "best_model_dim64.pth")
LOSS_HISTORY_PATH = os.path.join(RESULTS_DIR, "loss_history_dim64.json")

# ---- Hyperparameters ----
NUM_EPOCHS    = 150
BATCH_SIZE    = 32
LEARNING_RATE = 1e-3
EMBEDDING_DIM = 64
TRIPLET_MARGIN = 1.0
NUM_WORKERS   = 0

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def run_epoch(loader, net, criterion, optimiser, device, train=True):
    net.train(train)
    total_loss = 0.0
    n_batches  = 0

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for anchor, positive, negative in loader:
            anchor   = anchor.to(device)
            positive = positive.to(device)
            negative = negative.to(device)

            emb_a, emb_p, emb_n = net(anchor, positive, negative)
            loss = criterion(emb_a, emb_p, emb_n)

            if train and optimiser is not None:
                optimiser.zero_grad()
                loss.backward()
                optimiser.step()

            total_loss += loss.item()
            n_batches  += 1

    return total_loss / max(n_batches, 1)


def main():
    os.makedirs(MODELS_DIR,  exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("=" * 60)
    print("  DeepCareerMatch Training - dim=64 (Review 3)")
    print(f"  Device: {DEVICE}")
    print("=" * 60)

    # ---- Load data ----
    train_df = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
    val_df   = pd.read_csv(os.path.join(DATA_DIR, "val.csv"))
    print(f"Train: {len(train_df)} | Val: {len(val_df)}")

    encoder = StudentProfileEncoder()
    encoder.fit(train_df)
    input_dim = encoder.feature_dim
    print(f"Input dim: {input_dim} | Embedding dim: {EMBEDDING_DIM}")

    # ---- Build datasets ----
    val_triplets   = build_triplets(val_df, encoder, max_triplets_per_anchor=3)
    train_dataset  = TripletDataset(df=train_df, encoder=encoder)
    val_dataset    = TripletDataset(df=val_df,   encoder=encoder, prebuilt_triplets=val_triplets)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS, drop_last=True)
    val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=NUM_WORKERS)

    print(f"Train triplets: {len(train_dataset)} | Val triplets: {len(val_dataset)}")

    # ---- Model ----
    profile_encoder = ProfileEncoder(input_dim=input_dim, embedding_dim=EMBEDDING_DIM).to(DEVICE)
    net             = TripletNet(encoder=profile_encoder).to(DEVICE)
    criterion       = TripletLoss(margin=TRIPLET_MARGIN).to(DEVICE)
    optimiser       = torch.optim.Adam(net.parameters(), lr=LEARNING_RATE)

    total_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print(f"Model parameters: {total_params:,}")
    print()

    # ---- Training loop ----
    train_losses: List[float] = []
    val_losses:   List[float] = []
    best_val_loss = float("inf")
    best_epoch    = 1
    start_time    = time.time()

    for epoch in range(1, NUM_EPOCHS + 1):
        train_loss = run_epoch(train_loader, net, criterion, optimiser, DEVICE, train=True)
        val_loss   = run_epoch(val_loader,   net, criterion, None,       DEVICE, train=False)

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch    = epoch
            torch.save(
                {
                    "epoch":               epoch,
                    "model_state_dict":    net.state_dict(),
                    "optimiser_state_dict": optimiser.state_dict(),
                    "val_loss":            val_loss,
                    "input_dim":           input_dim,
                    "embedding_dim":       EMBEDDING_DIM,
                },
                BEST_MODEL_PATH,
            )

        if epoch % 10 == 0 or epoch == 1:
            elapsed = time.time() - start_time
            print(
                f"  Epoch [{epoch:>3}/{NUM_EPOCHS}]"
                f" | Train Loss: {train_loss:.4f}"
                f" | Val Loss: {val_loss:.4f}"
                f" | Elapsed: {elapsed:.1f}s"
            )

    # ---- Save loss history ----
    loss_history = {
        "train_losses": train_losses,
        "val_losses":   val_losses,
        "best_epoch":   best_epoch,
        "best_val_loss": best_val_loss,
        "num_epochs":   NUM_EPOCHS,
        "batch_size":   BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "embedding_dim": EMBEDDING_DIM,
    }
    with open(LOSS_HISTORY_PATH, "w") as f:
        json.dump(loss_history, f, indent=2)
    print(f"\nLoss history saved -> {LOSS_HISTORY_PATH}")

    # ---- Final report ----
    total_time = time.time() - start_time
    print()
    print("=" * 60)
    print(f"  Final train loss : {train_losses[-1]:.4f}")
    print(f"  Final val loss   : {val_losses[-1]:.4f}")
    print(f"  Best epoch       : {best_epoch}  (val loss: {best_val_loss:.4f})")
    print(f"  Total time       : {total_time:.1f}s")
    print(f"  Best model saved -> {BEST_MODEL_PATH}")
    print("=" * 60)


if __name__ == "__main__":
    main()
