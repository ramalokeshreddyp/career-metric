"""
hard_negative_mining.py
-----------------------
Hard and semi-hard negative mining for improved triplet training.

Exports:
- get_hard_negatives         - Find hardest negatives (closest to anchor).
- get_semi_hard_negatives    - Find semi-hard negatives (farther than positive but within margin).
- HardNegativeTripletDataset - TripletDataset that periodically re-mines hard negatives.
- train_with_hard_negatives  - Training loop using hard negative mining.

Usage:
    python src/hard_negative_mining.py
"""

import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(__file__))

from model import ProfileEncoder, TripletLoss, TripletNet
from preprocessing import StudentProfileEncoder

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_DIR   = r"C:\Users\lokes\Desktop\4-2PROJECT\data"
MODELS_DIR = r"C:\Users\lokes\Desktop\4-2PROJECT\models"
BEST_HARD_NEG_PATH = os.path.join(MODELS_DIR, "best_hard_neg_model.pth")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)


# ── Mining utilities ──────────────────────────────────────────────────────────

def _euclidean_distances(anchor_emb: np.ndarray, all_embs: np.ndarray) -> np.ndarray:
    """
    Compute Euclidean distances from anchor to every embedding in all_embs.

    Parameters
    ----------
    anchor_emb : (emb_dim,)
    all_embs   : (N, emb_dim)

    Returns
    -------
    distances : (N,)
    """
    diff = all_embs - anchor_emb[np.newaxis, :]
    return np.sqrt(np.sum(diff ** 2, axis=1))


def get_hard_negatives(
    anchor_emb:  np.ndarray,
    all_embs:    np.ndarray,
    all_labels:  np.ndarray,
    anchor_label: int,
    n_hard:      int = 1,
) -> List[int]:
    """
    Find the HARDEST negatives for an anchor: negatives that are
    closest (smallest Euclidean distance) to the anchor embedding.

    Parameters
    ----------
    anchor_emb   : (emb_dim,) float array - anchor embedding
    all_embs     : (N, emb_dim) float array - all candidate embeddings
    all_labels   : (N,) int array - label for each candidate
    anchor_label : int - the anchor's label (to exclude positives)
    n_hard       : int - how many hard negatives to return

    Returns
    -------
    List[int] - indices (into all_embs) of the n_hard hardest negatives
    """
    # Negative mask: different label from anchor
    neg_mask = (all_labels != anchor_label)
    neg_indices = np.where(neg_mask)[0]

    if len(neg_indices) == 0:
        return []

    # Distances to all negatives
    neg_embs = all_embs[neg_indices]           # (n_neg, emb_dim)
    dists    = _euclidean_distances(anchor_emb, neg_embs)

    # Hardest = smallest distance
    sorted_order = np.argsort(dists)
    top_n = sorted_order[:n_hard]
    return neg_indices[top_n].tolist()


def get_semi_hard_negatives(
    anchor_emb:   np.ndarray,
    positive_emb: np.ndarray,
    all_embs:     np.ndarray,
    all_labels:   np.ndarray,
    anchor_label: int,
    margin:       float = 1.0,
) -> List[int]:
    """
    Find SEMI-HARD negatives: negatives that are farther from the anchor
    than the positive is, but still within anchor_positive_distance + margin.

    d(a, p) < d(a, n) < d(a, p) + margin

    Parameters
    ----------
    anchor_emb   : (emb_dim,)
    positive_emb : (emb_dim,)
    all_embs     : (N, emb_dim)
    all_labels   : (N,)
    anchor_label : int
    margin       : float

    Returns
    -------
    List[int] - indices of semi-hard negatives (may be empty)
    """
    d_ap = float(np.sqrt(np.sum((anchor_emb - positive_emb) ** 2)))

    neg_mask    = (all_labels != anchor_label)
    neg_indices = np.where(neg_mask)[0]

    if len(neg_indices) == 0:
        return []

    neg_embs = all_embs[neg_indices]
    dists    = _euclidean_distances(anchor_emb, neg_embs)

    # Semi-hard condition
    semi_hard_mask = (dists > d_ap) & (dists < d_ap + margin)
    semi_hard_local = np.where(semi_hard_mask)[0]

    if len(semi_hard_local) == 0:
        return []

    return neg_indices[semi_hard_local].tolist()


# ── Dataset ───────────────────────────────────────────────────────────────────

class HardNegativeTripletDataset(Dataset):
    """
    TripletDataset with hard negative mining.

    Takes a trained model, computes embeddings for all profiles,
    and mines hard negatives every ``refresh_every`` epochs.

    Parameters
    ----------
    df            : pd.DataFrame
    encoder       : StudentProfileEncoder (fitted)
    model         : ProfileEncoder - used for embedding-space mining
    refresh_every : int - re-mine triplets every N epochs (default 10)
    n_hard        : int - hard negatives to consider per anchor (default 1)
    random_state  : int
    """

    def __init__(
        self,
        df:            pd.DataFrame,
        encoder:       StudentProfileEncoder,
        model:         ProfileEncoder,
        refresh_every: int = 10,
        n_hard:        int = 1,
        random_state:  int = SEED,
    ) -> None:
        self.df            = df.reset_index(drop=True)
        self.encoder       = encoder
        self.model         = model
        self.refresh_every = refresh_every
        self.n_hard        = n_hard
        self.random_state  = random_state

        self._features: np.ndarray = encoder.transform(self.df)
        self._epoch: int = 0

        # Role-based label encoding for mining
        roles = self.df["target_role"].tolist()
        unique_roles = sorted(set(roles))
        role_to_id   = {r: i for i, r in enumerate(unique_roles)}
        self._role_labels = np.array([role_to_id[r] for r in roles], dtype=np.int64)

        # Build initial pools (for fallback random negatives)
        self._anchors:  List[int] = []
        self._pos_pool: Dict[int, List[int]] = {}
        self._neg_pool: Dict[int, List[int]] = {}
        self._build_pools()

        # Mine initial triplets
        self._triplets: List[Tuple[int, int, int]] = []
        self.refresh_triplets()

    def _build_pools(self) -> None:
        """Build positive / negative pools per anchor (by role/outcome)."""
        df = self.df
        for idx, row in df.iterrows():
            role = row["target_role"]
            pos = df.index[
                (df["target_role"] == role) &
                (df["outcome"] == "Placed") &
                (df.index != idx)
            ].tolist()
            neg = df.index[
                (df["target_role"] != role) |
                (df["outcome"] == "Not Placed")
            ].tolist()
            neg = [i for i in neg if i != idx]
            if pos and neg:
                self._anchors.append(idx)
                self._pos_pool[idx] = pos
                self._neg_pool[idx] = neg

    def _get_embeddings(self) -> np.ndarray:
        """Compute current embeddings for all profiles using self.model."""
        self.model.eval()
        self.model.to(DEVICE)
        feats  = torch.tensor(self._features, dtype=torch.float32).to(DEVICE)
        with torch.no_grad():
            embs = self.model(feats).cpu().numpy()
        return embs

    def refresh_triplets(self) -> None:
        """Re-mine hard negatives using current model embeddings."""
        import random
        rng  = random.Random(self.random_state + self._epoch)
        embs = self._get_embeddings()

        triplets: List[Tuple[int, int, int]] = []

        for anchor_idx in self._anchors:
            anchor_emb  = embs[anchor_idx]
            anchor_label = self._role_labels[anchor_idx]
            pos_pool    = self._pos_pool[anchor_idx]
            neg_pool    = self._neg_pool[anchor_idx]

            if not pos_pool or not neg_pool:
                continue

            # Sample a positive
            p_idx = rng.choice(pos_pool)
            pos_emb = embs[p_idx]

            # Try hard negatives first
            hard_negs = get_hard_negatives(
                anchor_emb, embs, self._role_labels, anchor_label,
                n_hard=self.n_hard,
            )

            if hard_negs:
                n_idx = hard_negs[0]
            else:
                # Fallback: random negative from pool
                n_idx = rng.choice(neg_pool)

            triplets.append((anchor_idx, p_idx, n_idx))

        self._triplets = triplets
        print(f"[HardNeg] Epoch {self._epoch}: mined {len(triplets)} hard-negative triplets.")

    def notify_epoch(self, epoch: int) -> None:
        """Call this at the start of each epoch so the dataset can refresh."""
        self._epoch = epoch
        if epoch > 0 and epoch % self.refresh_every == 0:
            self.refresh_triplets()

    def __len__(self) -> int:
        return len(self._triplets)

    def __getitem__(
        self, idx: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns
        -------
        (anchor, positive, hard_negative) tensors of shape (input_dim,)
        """
        a_idx, p_idx, n_idx = self._triplets[idx]
        anchor   = torch.tensor(self._features[a_idx], dtype=torch.float32)
        positive = torch.tensor(self._features[p_idx], dtype=torch.float32)
        negative = torch.tensor(self._features[n_idx], dtype=torch.float32)
        return anchor, positive, negative


# ── Training loop ─────────────────────────────────────────────────────────────

def train_with_hard_negatives(
    train_df: pd.DataFrame,
    val_df:   pd.DataFrame,
    encoder:  StudentProfileEncoder,
    model:    Optional[ProfileEncoder] = None,
    epochs:        int   = 100,
    embedding_dim: int   = 32,
    margin:        float = 1.0,
    batch_size:    int   = 32,
    lr:            float = 1e-3,
    refresh_every: int   = 10,
    save_path:     str   = BEST_HARD_NEG_PATH,
    verbose:       bool  = True,
) -> Dict[str, List[float]]:
    """
    Full training loop with hard negative mining.

    Parameters
    ----------
    train_df, val_df : pd.DataFrame
    encoder          : StudentProfileEncoder (fitted)
    model            : optional pre-trained ProfileEncoder (else random init)
    epochs, embedding_dim, margin, batch_size, lr, refresh_every : hyperparams
    save_path        : checkpoint output path
    verbose          : print progress

    Returns
    -------
    dict with keys "train_losses" and "val_losses"
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    input_dim = encoder.feature_dim

    if model is None:
        model = ProfileEncoder(input_dim=input_dim, embedding_dim=embedding_dim)
    model = model.to(DEVICE)

    criterion = TripletLoss(margin=margin)
    optimiser = torch.optim.Adam(model.parameters(), lr=lr)

    # Build val dataset (fixed random triplets)
    from triplet_dataset import TripletDataset, build_triplets
    val_triplets = build_triplets(val_df, encoder, max_triplets_per_anchor=3)
    val_ds       = TripletDataset(df=val_df, encoder=encoder, prebuilt_triplets=val_triplets)
    val_loader   = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    # Build hard-negative train dataset
    train_ds   = HardNegativeTripletDataset(
        df=train_df, encoder=encoder, model=model,
        refresh_every=refresh_every,
    )

    train_losses: List[float] = []
    val_losses:   List[float] = []
    best_val_loss = float("inf")
    best_epoch    = 1
    start_time    = time.time()

    if verbose:
        total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"[HardNegTrainer] input_dim={input_dim}, emb_dim={embedding_dim}, "
              f"params={total_params:,}, refresh_every={refresh_every}")

    for epoch in range(1, epochs + 1):
        # Notify dataset of epoch (may trigger re-mining)
        train_ds.notify_epoch(epoch)

        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)

        # ---- Train ----
        model.train()
        epoch_train_loss = 0.0
        n_batches = 0
        for anchor, positive, negative in train_loader:
            anchor   = anchor.to(DEVICE)
            positive = positive.to(DEVICE)
            negative = negative.to(DEVICE)

            emb_a = model(anchor)
            emb_p = model(positive)
            emb_n = model(negative)
            loss  = criterion(emb_a, emb_p, emb_n)

            optimiser.zero_grad()
            loss.backward()
            optimiser.step()

            epoch_train_loss += loss.item()
            n_batches += 1
        mean_train = epoch_train_loss / max(n_batches, 1)

        # ---- Validate ----
        model.eval()
        epoch_val_loss = 0.0
        n_val = 0
        with torch.no_grad():
            for anchor, positive, negative in val_loader:
                anchor   = anchor.to(DEVICE)
                positive = positive.to(DEVICE)
                negative = negative.to(DEVICE)
                emb_a = model(anchor)
                emb_p = model(positive)
                emb_n = model(negative)
                loss  = criterion(emb_a, emb_p, emb_n)
                epoch_val_loss += loss.item()
                n_val += 1
        mean_val = epoch_val_loss / max(n_val, 1)

        train_losses.append(mean_train)
        val_losses.append(mean_val)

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
        print(f"\n[HardNegTrainer] Training complete.")
        print(f"  Best epoch    : {best_epoch}")
        print(f"  Best val loss : {best_val_loss:.4f}")
        print(f"  Saved to      : {save_path}")

    return {"train_losses": train_losses, "val_losses": val_losses}


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 55)
    print("  Hard Negative Mining - Triplet Training")
    print("=" * 55)

    train_df = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
    val_df   = pd.read_csv(os.path.join(DATA_DIR, "val.csv"))

    encoder = StudentProfileEncoder()
    encoder.fit(train_df)

    history = train_with_hard_negatives(
        train_df, val_df, encoder,
        epochs=100, embedding_dim=32, margin=1.0, refresh_every=10, verbose=True,
    )

    print(f"\nFinal Train Loss : {history['train_losses'][-1]:.4f}")
    print(f"Final Val Loss   : {history['val_losses'][-1]:.4f}")
    print(f"Best Val Loss    : {min(history['val_losses']):.4f}")
