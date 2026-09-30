"""
triplet_dataset.py
------------------
PyTorch Dataset for triplet-based metric-learning training.

A triplet is (anchor, positive, negative):
  - positive : same target_role AND outcome == "Placed"
  - negative : different target_role  OR  outcome != "Placed"

Exports:
- TripletDataset  – torch Dataset that samples triplets on-the-fly.
- build_triplets  – pre-builds a list of (anchor_idx, pos_idx, neg_idx) tuples.

Usage:
    from triplet_dataset import TripletDataset, build_triplets
"""

import random
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from preprocessing import StudentProfileEncoder

# ── Reproducibility ──────────────────────────────────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)


# ── Pre-builder ───────────────────────────────────────────────────────────────

def build_triplets(
    df: pd.DataFrame,
    encoder: StudentProfileEncoder,
    max_triplets_per_anchor: int = 5,
    random_state: int = SEED,
) -> List[Tuple[int, int, int]]:
    """
    Pre-build all (anchor_idx, positive_idx, negative_idx) triplets.

    Strategy
    --------
    For each anchor profile:
      - **Positive** : same ``target_role`` AND ``outcome == "Placed"``
      - **Negative** : different ``target_role`` OR ``outcome == "Not Placed"``

    Up to ``max_triplets_per_anchor`` random (positive, negative) pairs are
    sampled for each anchor; anchors with no valid positive or negative are
    skipped silently.

    Parameters
    ----------
    df : pd.DataFrame
        The dataset split to build triplets from (typically the training set).
    encoder : StudentProfileEncoder
        A fitted encoder (used to validate the feature dimension).
    max_triplets_per_anchor : int
        Maximum number of triplets to generate per anchor (default 5).
    random_state : int
        Random seed for reproducibility.

    Returns
    -------
    List[Tuple[int, int, int]]
        List of (anchor_row_idx, positive_row_idx, negative_row_idx) tuples
        (row indices into ``df`` after resetting the index).
    """
    rng = random.Random(random_state)
    df = df.reset_index(drop=True)

    triplets: List[Tuple[int, int, int]] = []

    for anchor_idx, anchor_row in df.iterrows():
        anchor_role = anchor_row["target_role"]

        # Positive pool: same role, placed
        pos_indices = df.index[
            (df["target_role"] == anchor_role) &
            (df["outcome"] == "Placed") &
            (df.index != anchor_idx)
        ].tolist()

        # Negative pool: different role OR not placed
        neg_indices = df.index[
            (df["target_role"] != anchor_role) |
            (df["outcome"] == "Not Placed")
        ].tolist()
        # Exclude the anchor itself from negatives
        neg_indices = [i for i in neg_indices if i != anchor_idx]

        if not pos_indices or not neg_indices:
            continue

        num_triplets = min(max_triplets_per_anchor, len(pos_indices), len(neg_indices))
        sampled_pos = rng.sample(pos_indices, num_triplets)
        sampled_neg = rng.sample(neg_indices, num_triplets)

        for p_idx, n_idx in zip(sampled_pos, sampled_neg):
            triplets.append((anchor_idx, p_idx, n_idx))

    print(f"[build_triplets] Generated {len(triplets)} triplets from {len(df)} profiles.")
    return triplets


# ── Dataset ───────────────────────────────────────────────────────────────────

class TripletDataset(Dataset):
    """
    PyTorch Dataset that serves (anchor, positive, negative) tensor triplets.

    Triplet construction strategy:
      - **Positive** : same ``target_role`` AND ``outcome == "Placed"``
      - **Negative** : different ``target_role`` OR ``outcome != "Placed"``

    By default the dataset operates in *lazy sampling* mode: each ``__getitem__``
    call samples a fresh (positive, negative) pair for the given anchor index.
    If ``prebuilt_triplets`` is supplied (via ``build_triplets``), those fixed
    triplets are served instead (deterministic, useful for validation).

    Parameters
    ----------
    df : pd.DataFrame
        Student profiles (typically the training split).
    encoder : StudentProfileEncoder
        A fitted encoder used to encode raw profiles into tensors.
    prebuilt_triplets : list of (int, int, int), optional
        If provided, the dataset serves these fixed triplets; ``__len__``
        returns ``len(prebuilt_triplets)``.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        encoder: StudentProfileEncoder,
        prebuilt_triplets: Optional[List[Tuple[int, int, int]]] = None,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.encoder = encoder
        self.prebuilt_triplets = prebuilt_triplets

        # Pre-encode all profiles for fast __getitem__ access
        self._features: np.ndarray = encoder.transform(self.df)  # (n, d)

        # Build index structures for lazy sampling
        self._anchors: List[int] = []
        self._pos_pool: dict[int, List[int]] = {}
        self._neg_pool: dict[int, List[int]] = {}

        self._build_pools()

    # ── Index construction ───────────────────────────────────────────────────

    def _build_pools(self) -> None:
        """Pre-compute valid positive / negative pools for every anchor."""
        for idx, row in self.df.iterrows():
            role = row["target_role"]

            pos = self.df.index[
                (self.df["target_role"] == role) &
                (self.df["outcome"] == "Placed") &
                (self.df.index != idx)
            ].tolist()

            neg = self.df.index[
                (self.df["target_role"] != role) |
                (self.df["outcome"] == "Not Placed")
            ].tolist()
            neg = [i for i in neg if i != idx]

            if pos and neg:
                self._anchors.append(idx)
                self._pos_pool[idx] = pos
                self._neg_pool[idx] = neg

    # ── Dataset interface ────────────────────────────────────────────────────

    def __len__(self) -> int:
        if self.prebuilt_triplets is not None:
            return len(self.prebuilt_triplets)
        return len(self._anchors)

    def __getitem__(
        self, idx: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Return a (anchor, positive, negative) tensor triplet.

        Parameters
        ----------
        idx : int
            Index into the dataset (either the anchor list or prebuilt triplets).

        Returns
        -------
        tuple of three torch.FloatTensor, each of shape (feature_dim,)
        """
        if self.prebuilt_triplets is not None:
            a_idx, p_idx, n_idx = self.prebuilt_triplets[idx]
        else:
            a_idx = self._anchors[idx]
            p_idx = random.choice(self._pos_pool[a_idx])
            n_idx = random.choice(self._neg_pool[a_idx])

        anchor_tensor = torch.tensor(self._features[a_idx], dtype=torch.float32)
        positive_tensor = torch.tensor(self._features[p_idx], dtype=torch.float32)
        negative_tensor = torch.tensor(self._features[n_idx], dtype=torch.float32)

        return anchor_tensor, positive_tensor, negative_tensor


# ── CLI sanity check ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    import os
    from torch.utils.data import DataLoader

    DATA_DIR = r"C:\Users\lokes\Desktop\4-2PROJECT\data"
    train_path = os.path.join(DATA_DIR, "train.csv")

    if not os.path.exists(train_path):
        raise FileNotFoundError(
            f"Training CSV not found at {train_path}. "
            "Run preprocessing.py first."
        )

    train_df = pd.read_csv(train_path)

    encoder = StudentProfileEncoder()
    encoder.fit(train_df)

    dataset = TripletDataset(df=train_df, encoder=encoder)
    loader = DataLoader(dataset, batch_size=16, shuffle=True)

    a, p, n = next(iter(loader))
    print(f"Anchor batch shape   : {a.shape}")     # (16, feature_dim)
    print(f"Positive batch shape : {p.shape}")
    print(f"Negative batch shape : {n.shape}")
    print(f"Dataset length       : {len(dataset)}")

    # Pre-built mode
    triplets = build_triplets(train_df, encoder, max_triplets_per_anchor=3)
    fixed_dataset = TripletDataset(df=train_df, encoder=encoder, prebuilt_triplets=triplets)
    print(f"Prebuilt dataset length: {len(fixed_dataset)}")
