"""
model.py
--------
PyTorch model definitions for the Deep Learning Career Profile Matching project.

Exports:
- ProfileEncoder  – deep MLP that maps profile vectors -> L2-normalised embeddings.
- TripletLoss     – margin-based triplet loss (Euclidean distance).
- TripletNet      – wrapper that applies a shared ProfileEncoder to (a, p, n) tuples.

Usage:
    from model import ProfileEncoder, TripletLoss, TripletNet
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ProfileEncoder(nn.Module):
    """
    Deep MLP encoder that maps a student profile feature vector to a compact,
    L2-normalised embedding in ℝ^{embedding_dim}.

    Architecture
    ------------
    Linear(input_dim -> 128) -> ReLU -> BatchNorm1d(128) -> Dropout(0.3)
    Linear(128 -> 64)        -> ReLU -> BatchNorm1d(64)  -> Dropout(0.3)
    Linear(64 -> embedding_dim)
    L2 normalisation (unit sphere projection)

    Parameters
    ----------
    input_dim : int
        Dimensionality of the raw feature vector (e.g. 22 from StudentProfileEncoder).
    embedding_dim : int
        Size of the output embedding (default 32).
    """

    def __init__(self, input_dim: int, embedding_dim: int = 32) -> None:
        super().__init__()

        self.input_dim = input_dim
        self.embedding_dim = embedding_dim

        self.network = nn.Sequential(
            # Block 1
            nn.Linear(input_dim, 128),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(128),
            nn.Dropout(p=0.3),
            # Block 2
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(64),
            nn.Dropout(p=0.3),
            # Projection
            nn.Linear(64, embedding_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Parameters
        ----------
        x : torch.Tensor of shape (batch, input_dim)

        Returns
        -------
        torch.Tensor of shape (batch, embedding_dim)
            L2-normalised embedding vectors (unit-norm on the feature axis).
        """
        embedding = self.network(x)
        # Project onto the unit hypersphere to stabilise triplet distances
        return F.normalize(embedding, p=2, dim=1)


class TripletLoss(nn.Module):
    """
    Margin-based triplet loss using squared Euclidean distance.

    Loss = mean( max( d(a, p)² − d(a, n)² + margin,  0 ) )

    where d(u, v) = ‖u − v‖₂.

    Parameters
    ----------
    margin : float
        Minimum desired gap between d(a, n) and d(a, p) (default 1.0).
    """

    def __init__(self, margin: float = 1.0) -> None:
        super().__init__()
        self.margin = margin

    def forward(
        self,
        anchor: torch.Tensor,
        positive: torch.Tensor,
        negative: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute batch-averaged triplet loss.

        Parameters
        ----------
        anchor, positive, negative : torch.Tensor of shape (batch, embedding_dim)
            L2-normalised embedding vectors.

        Returns
        -------
        torch.Tensor
            Scalar loss value.
        """
        # Euclidean distances (squared)
        dist_ap = torch.sum((anchor - positive) ** 2, dim=1)   # (batch,)
        dist_an = torch.sum((anchor - negative) ** 2, dim=1)   # (batch,)

        losses = F.relu(dist_ap - dist_an + self.margin)       # (batch,)
        return losses.mean()


class TripletNet(nn.Module):
    """
    Siamese/triplet network that applies a *shared* ProfileEncoder to an
    (anchor, positive, negative) input triple.

    Parameters
    ----------
    encoder : ProfileEncoder
        The shared profile encoder module.
    """

    def __init__(self, encoder: ProfileEncoder) -> None:
        super().__init__()
        self.encoder = encoder

    def forward(
        self,
        anchor: torch.Tensor,
        positive: torch.Tensor,
        negative: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Encode all three inputs with the shared encoder.

        Parameters
        ----------
        anchor, positive, negative : torch.Tensor of shape (batch, input_dim)

        Returns
        -------
        tuple of (emb_a, emb_p, emb_n), each of shape (batch, embedding_dim)
        """
        emb_a = self.encoder(anchor)
        emb_p = self.encoder(positive)
        emb_n = self.encoder(negative)
        return emb_a, emb_p, emb_n


# ── Convenience factory ───────────────────────────────────────────────────────

def build_triplet_net(
    input_dim: int,
    embedding_dim: int = 32,
) -> tuple[TripletNet, TripletLoss]:
    """
    Convenience function: build a TripletNet + TripletLoss ready for training.

    Parameters
    ----------
    input_dim : int
        Feature vector length (matches StudentProfileEncoder.feature_dim).
    embedding_dim : int
        Embedding output size (default 32).

    Returns
    -------
    (TripletNet, TripletLoss)
    """
    encoder = ProfileEncoder(input_dim=input_dim, embedding_dim=embedding_dim)
    net = TripletNet(encoder=encoder)
    criterion = TripletLoss(margin=1.0)
    return net, criterion


if __name__ == "__main__":
    # Sanity check
    BATCH, IN_DIM, EMB_DIM = 8, 22, 32
    encoder = ProfileEncoder(input_dim=IN_DIM, embedding_dim=EMB_DIM)
    net = TripletNet(encoder)
    criterion = TripletLoss(margin=1.0)

    a = torch.randn(BATCH, IN_DIM)
    p = torch.randn(BATCH, IN_DIM)
    n = torch.randn(BATCH, IN_DIM)

    emb_a, emb_p, emb_n = net(a, p, n)
    loss = criterion(emb_a, emb_p, emb_n)

    print(f"Anchor embedding shape : {emb_a.shape}")   # (8, 32)
    print(f"Triplet loss           : {loss.item():.4f}")
    print(f"Embedding L2 norms     : {torch.norm(emb_a, dim=1).tolist()}")  # all ≈ 1.0
