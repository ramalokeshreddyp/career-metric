"""
siamese_model.py
----------------
Siamese Network for pairwise similarity learning.

Exports:
- SiameseNet       - Siamese network using shared ProfileEncoder architecture.
- ContrastiveLoss  - Contrastive loss for pairwise training.
- PairDataset      - PyTorch Dataset that builds positive/negative pairs.
- train_siamese    - Full training loop; saves best model to models/best_siamese_model.pth

Usage:
    python src/siamese_model.py
"""

import os
import sys
import time
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

# Ensure src/ is importable when running directly
sys.path.insert(0, os.path.dirname(__file__))

from preprocessing import StudentProfileEncoder

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_DIR   = r"C:\Users\lokes\Desktop\4-2PROJECT\data"
MODELS_DIR = r"C:\Users\lokes\Desktop\4-2PROJECT\models"
BEST_SIAMESE_PATH = os.path.join(MODELS_DIR, "best_siamese_model.pth")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)


# ── Model ─────────────────────────────────────────────────────────────────────

class SiameseNet(nn.Module):
    """
    Siamese network with a shared encoder.

    The encoder mirrors the ProfileEncoder architecture:
        Linear(input_dim -> 128) -> ReLU -> BN -> Dropout(0.3)
        Linear(128 -> 64)        -> ReLU -> BN -> Dropout(0.3)
        Linear(64 -> embedding_dim)
        L2 normalisation

    Parameters
    ----------
    input_dim     : int
    embedding_dim : int (default 32)
    """

    def __init__(self, input_dim: int, embedding_dim: int = 32) -> None:
        super().__init__()
        self.input_dim     = input_dim
        self.embedding_dim = embedding_dim

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(128),
            nn.Dropout(p=0.3),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(64),
            nn.Dropout(p=0.3),
            nn.Linear(64, embedding_dim),
        )

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode and L2-normalise a batch of profiles."""
        return F.normalize(self.encoder(x), p=2, dim=1)

    def forward(
        self, x1: torch.Tensor, x2: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        x1, x2 : (batch, input_dim)

        Returns
        -------
        (emb1, emb2, cosine_similarity_score)
            emb1, emb2 : (batch, embedding_dim)
            cosine_similarity_score : (batch,) in [-1, 1]
        """
        emb1 = self._encode(x1)
        emb2 = self._encode(x2)
        sim  = F.cosine_similarity(emb1, emb2, dim=1)
        return emb1, emb2, sim


# ── Loss ──────────────────────────────────────────────────────────────────────

class ContrastiveLoss(nn.Module):
    """
    Contrastive loss for pairwise training.

    Loss = label * d^2 + (1 - label) * max(margin - d, 0)^2

    where d = ||emb1 - emb2||_2  (Euclidean distance)
    and   label = 1 for similar pairs, 0 for dissimilar pairs.

    Parameters
    ----------
    margin : float (default 1.0)
        Minimum desired distance between dissimilar pairs.
    """

    def __init__(self, margin: float = 1.0) -> None:
        super().__init__()
        self.margin = margin

    def forward(
        self,
        emb1:  torch.Tensor,
        emb2:  torch.Tensor,
        label: torch.Tensor,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        emb1, emb2 : (batch, embedding_dim)
        label      : (batch,) float tensor  -- 1 = similar, 0 = dissimilar

        Returns
        -------
        Scalar mean loss.
        """
        d = torch.norm(emb1 - emb2, p=2, dim=1)       # (batch,)
        pos_loss = label       * d ** 2
        neg_loss = (1 - label) * F.relu(self.margin - d) ** 2
        return (pos_loss + neg_loss).mean()


# ── Dataset ───────────────────────────────────────────────────────────────────

class PairDataset(Dataset):
    """
    Builds positive/negative profile pairs from a DataFrame.

    Positive pair  : same target_role AND both Placed
    Negative pair  : different target_role OR at least one Not Placed

    Parameters
    ----------
    df      : pd.DataFrame
    encoder : StudentProfileEncoder (fitted)
    max_pairs_per_anchor : int  (default 5)
    random_state         : int  (default 42)
    """

    def __init__(
        self,
        df: pd.DataFrame,
        encoder: StudentProfileEncoder,
        max_pairs_per_anchor: int = 5,
        random_state: int = SEED,
    ) -> None:
        self.df      = df.reset_index(drop=True)
        self.encoder = encoder

        # Pre-encode all profiles
        self._features: np.ndarray = encoder.transform(self.df)

        # Build pairs
        self._pairs: List[Tuple[int, int, float]] = []
        self._build_pairs(max_pairs_per_anchor, random_state)

    def _build_pairs(self, max_pairs: int, seed: int) -> None:
        """Build (anchor_idx, other_idx, label) pairs."""
        rng = np.random.RandomState(seed)
        df  = self.df

        for i, row in df.iterrows():
            role    = row["target_role"]
            outcome = row["outcome"]

            # Positive: same role + both Placed
            pos_mask = (
                (df["target_role"] == role) &
                (df["outcome"] == "Placed") &
                (df.index != i)
            )
            if outcome == "Placed":
                pos_ids = df.index[pos_mask].tolist()
            else:
                pos_ids = []

            # Negative: different role OR other not placed (or anchor not placed)
            neg_mask = (
                (df["target_role"] != role) |
                (df["outcome"] == "Not Placed")
            )
            neg_ids = [j for j in df.index[neg_mask].tolist() if j != i]

            # Sample positives
            if pos_ids:
                n_pos = min(max_pairs, len(pos_ids))
                chosen_pos = rng.choice(pos_ids, size=n_pos, replace=False).tolist()
                for j in chosen_pos:
                    self._pairs.append((i, j, 1.0))

            # Sample negatives (same count as positives or max_pairs)
            if neg_ids:
                n_neg = min(max_pairs, len(neg_ids))
                chosen_neg = rng.choice(neg_ids, size=n_neg, replace=False).tolist()
                for j in chosen_neg:
                    self._pairs.append((i, j, 0.0))

        print(f"[PairDataset] Built {len(self._pairs)} pairs from {len(self.df)} profiles.")

    def __len__(self) -> int:
        return len(self._pairs)

    def __getitem__(
        self, idx: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns
        -------
        (profile1_tensor, profile2_tensor, label_tensor)
        each profile tensor : (input_dim,)  float32
        label_tensor        : scalar float32  (1.0 = similar, 0.0 = dissimilar)
        """
        i, j, label = self._pairs[idx]
        x1 = torch.tensor(self._features[i], dtype=torch.float32)
        x2 = torch.tensor(self._features[j], dtype=torch.float32)
        lbl = torch.tensor(label, dtype=torch.float32)
        return x1, x2, lbl


# ── Training loop ─────────────────────────────────────────────────────────────

def train_siamese(
    train_df: pd.DataFrame,
    val_df:   pd.DataFrame,
    encoder:  StudentProfileEncoder,
    epochs:       int   = 100,
    embedding_dim: int  = 32,
    batch_size:    int  = 32,
    lr:            float = 1e-3,
    margin:        float = 1.0,
    save_path:     str  = BEST_SIAMESE_PATH,
    verbose:       bool = True,
) -> Tuple[List[float], List[float]]:
    """
    Train the SiameseNet and save the best checkpoint.

    Parameters
    ----------
    train_df, val_df : pd.DataFrame
    encoder          : StudentProfileEncoder (fitted)
    epochs, embedding_dim, batch_size, lr, margin : hyperparameters
    save_path        : where to save best_siamese_model.pth
    verbose          : print progress every 10 epochs

    Returns
    -------
    (train_losses, val_losses) : lists of per-epoch mean losses
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    # Datasets
    train_ds = PairDataset(train_df, encoder)
    val_ds   = PairDataset(val_df,   encoder, max_pairs_per_anchor=3)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False)

    # Model
    input_dim = encoder.feature_dim
    model     = SiameseNet(input_dim=input_dim, embedding_dim=embedding_dim).to(DEVICE)
    criterion = ContrastiveLoss(margin=margin).to(DEVICE)
    optimiser = torch.optim.Adam(model.parameters(), lr=lr)

    if verbose:
        total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"[SiameseNet] input_dim={input_dim}, emb_dim={embedding_dim}, "
              f"params={total_params:,}, device={DEVICE}")

    train_losses: List[float] = []
    val_losses:   List[float] = []
    best_val_loss = float("inf")
    best_epoch    = 1
    start_time    = time.time()

    for epoch in range(1, epochs + 1):
        # ---- Train ----
        model.train()
        epoch_train_loss = 0.0
        n_train = 0
        for x1, x2, lbl in train_loader:
            x1, x2, lbl = x1.to(DEVICE), x2.to(DEVICE), lbl.to(DEVICE)
            emb1, emb2, _ = model(x1, x2)
            loss = criterion(emb1, emb2, lbl)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            epoch_train_loss += loss.item()
            n_train += 1
        mean_train = epoch_train_loss / max(n_train, 1)

        # ---- Validate ----
        model.eval()
        epoch_val_loss = 0.0
        n_val = 0
        with torch.no_grad():
            for x1, x2, lbl in val_loader:
                x1, x2, lbl = x1.to(DEVICE), x2.to(DEVICE), lbl.to(DEVICE)
                emb1, emb2, _ = model(x1, x2)
                loss = criterion(emb1, emb2, lbl)
                epoch_val_loss += loss.item()
                n_val += 1
        mean_val = epoch_val_loss / max(n_val, 1)

        train_losses.append(mean_train)
        val_losses.append(mean_val)

        # Save best
        if mean_val < best_val_loss:
            best_val_loss = mean_val
            best_epoch    = epoch
            torch.save(
                {
                    "epoch":            epoch,
                    "model_state_dict": model.state_dict(),
                    "val_loss":         mean_val,
                    "input_dim":        input_dim,
                    "embedding_dim":    embedding_dim,
                    "margin":           margin,
                },
                save_path,
            )

        if verbose and (epoch % 10 == 0 or epoch == 1):
            elapsed = time.time() - start_time
            print(
                f"  Epoch [{epoch:>3}/{epochs}] "
                f"| Train Loss: {mean_train:.4f} "
                f"| Val Loss: {mean_val:.4f} "
                f"| Elapsed: {elapsed:.1f}s"
            )

    if verbose:
        print(f"\n[SiameseNet] Training done.")
        print(f"  Best epoch      : {best_epoch}")
        print(f"  Best val loss   : {best_val_loss:.4f}")
        print(f"  Model saved to  : {save_path}")

    return train_losses, val_losses


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 55)
    print("  Siamese Network Training")
    print("=" * 55)

    train_df = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
    val_df   = pd.read_csv(os.path.join(DATA_DIR, "val.csv"))

    encoder = StudentProfileEncoder()
    encoder.fit(train_df)

    train_losses, val_losses = train_siamese(
        train_df, val_df, encoder,
        epochs=100, embedding_dim=32, margin=1.0, verbose=True,
    )

    print(f"\nFinal Train Loss : {train_losses[-1]:.4f}")
    print(f"Final Val Loss   : {val_losses[-1]:.4f}")
    print(f"Best Val Loss    : {min(val_losses):.4f}  (epoch {val_losses.index(min(val_losses)) + 1})")
