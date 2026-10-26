"""
ablation_study.py
-----------------
Full ablation study comparing all model configurations for the
Deep Learning Career Profile Matching project.

Configurations tested:
  A. Embedding Dimension : 16, 32 (baseline), 64, 128
  B. Margin              : 0.3, 0.5, 1.0 (baseline), 2.0
  C. Architecture        : Triplet (random neg), Siamese, Triplet (hard neg)

Each configuration is trained for 50 epochs, evaluated on test set with
Precision@5, NDCG@5, Recall@5. Results saved to:
  - results/ablation_results.json
  - results/ablation_chart.png

Usage:
    python src/ablation_study.py
"""

import json
import os
import sys
import time
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(__file__))

from model import ProfileEncoder, TripletLoss, TripletNet
from preprocessing import StudentProfileEncoder
from triplet_dataset import TripletDataset, build_triplets
from evaluate import evaluate_model
from siamese_model import SiameseNet, ContrastiveLoss, PairDataset, train_siamese
from hard_negative_mining import train_with_hard_negatives

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_DIR    = r"C:\Users\lokes\Desktop\4-2PROJECT\data"
MODELS_DIR  = r"C:\Users\lokes\Desktop\4-2PROJECT\models"
RESULTS_DIR = r"C:\Users\lokes\Desktop\4-2PROJECT\results"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Baseline Review-1 numbers (fixed reference)
REVIEW1_BASELINE = {
    "config_name":  "Baseline (Review 1)",
    "embedding_dim": 32,
    "margin":        1.0,
    "arch":          "Triplet",
    "precision5":    0.4763,
    "ndcg5":         0.4743,
    "recall5":       0.1394,
    "train_time":    0.0,
}


# ── Training helper (Triplet, random negatives) ────────────────────────────────

def train_triplet(
    train_df:      pd.DataFrame,
    val_df:        pd.DataFrame,
    encoder:       StudentProfileEncoder,
    embedding_dim: int   = 32,
    margin:        float = 1.0,
    epochs:        int   = 50,
    batch_size:    int   = 32,
    lr:            float = 1e-3,
) -> ProfileEncoder:
    """
    Train a TripletNet and return the best ProfileEncoder.

    Parameters
    ----------
    train_df, val_df : pd.DataFrame
    encoder          : StudentProfileEncoder (fitted)
    embedding_dim, margin, epochs, batch_size, lr : hyperparams

    Returns
    -------
    ProfileEncoder loaded with best-epoch weights.
    """
    input_dim = encoder.feature_dim

    # Pre-build val triplets (deterministic)
    val_triplets  = build_triplets(val_df, encoder, max_triplets_per_anchor=3)
    train_dataset = TripletDataset(df=train_df, encoder=encoder)
    val_dataset   = TripletDataset(df=val_df, encoder=encoder, prebuilt_triplets=val_triplets)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              drop_last=True, num_workers=0)
    val_loader   = DataLoader(val_dataset,   batch_size=batch_size, shuffle=False, num_workers=0)

    profile_enc = ProfileEncoder(input_dim=input_dim, embedding_dim=embedding_dim).to(DEVICE)
    net         = TripletNet(encoder=profile_enc).to(DEVICE)
    criterion   = TripletLoss(margin=margin).to(DEVICE)
    optimiser   = torch.optim.Adam(net.parameters(), lr=lr)

    best_val_loss   = float("inf")
    best_state_dict = None

    for epoch in range(1, epochs + 1):
        # Train
        net.train()
        for anc, pos, neg in train_loader:
            anc, pos, neg = anc.to(DEVICE), pos.to(DEVICE), neg.to(DEVICE)
            ea, ep, en = net(anc, pos, neg)
            loss = criterion(ea, ep, en)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()

        # Validate
        net.eval()
        val_total, n_val = 0.0, 0
        with torch.no_grad():
            for anc, pos, neg in val_loader:
                anc, pos, neg = anc.to(DEVICE), pos.to(DEVICE), neg.to(DEVICE)
                ea, ep, en = net(anc, pos, neg)
                val_total += criterion(ea, ep, en).item()
                n_val += 1
        mean_val = val_total / max(n_val, 1)

        if mean_val < best_val_loss:
            best_val_loss   = mean_val
            best_state_dict = {k: v.cpu().clone() for k, v in net.state_dict().items()}

    # Reconstruct best encoder
    best_enc = ProfileEncoder(input_dim=input_dim, embedding_dim=embedding_dim)
    net_tmp  = TripletNet(encoder=best_enc)
    net_tmp.load_state_dict(best_state_dict)
    return net_tmp.encoder


def load_pretrained_triplet(encoder: StudentProfileEncoder) -> Optional[ProfileEncoder]:
    """
    Load the pre-trained triplet model from models/best_model.pth.
    Returns None if file not found.
    """
    path = os.path.join(MODELS_DIR, "best_model.pth")
    if not os.path.exists(path):
        return None
    input_dim = encoder.feature_dim
    checkpoint = torch.load(path, map_location=DEVICE)
    state = checkpoint.get("model_state_dict", checkpoint)
    emb_dim = checkpoint.get("embedding_dim", 32)
    model = ProfileEncoder(input_dim=input_dim, embedding_dim=emb_dim)
    # Strip TripletNet "encoder." prefix if present
    new_state = {}
    for k, v in state.items():
        new_key = k.replace("encoder.", "", 1) if k.startswith("encoder.") else k
        new_state[new_key] = v
    model.load_state_dict(new_state)
    return model


def train_siamese_and_get_encoder(
    train_df:      pd.DataFrame,
    val_df:        pd.DataFrame,
    encoder:       StudentProfileEncoder,
    embedding_dim: int   = 32,
    margin:        float = 1.0,
    epochs:        int   = 50,
) -> ProfileEncoder:
    """
    Train SiameseNet and wrap its encoder into a ProfileEncoder-compatible object.

    Returns a ProfileEncoder whose weights are copied from the trained SiameseNet encoder.
    """
    import tempfile
    tmp_path = os.path.join(MODELS_DIR, "_tmp_siamese.pth")

    train_siamese(
        train_df, val_df, encoder,
        epochs=epochs, embedding_dim=embedding_dim, margin=margin,
        save_path=tmp_path, verbose=False,
    )

    input_dim = encoder.feature_dim
    siamese_net = SiameseNet(input_dim=input_dim, embedding_dim=embedding_dim)
    checkpoint  = torch.load(tmp_path, map_location="cpu")
    siamese_net.load_state_dict(checkpoint["model_state_dict"])

    # Copy encoder weights into a ProfileEncoder
    profile_enc = ProfileEncoder(input_dim=input_dim, embedding_dim=embedding_dim)
    profile_enc.network.load_state_dict(siamese_net.encoder.state_dict())

    # Cleanup temp file
    try:
        os.remove(tmp_path)
    except OSError:
        pass

    return profile_enc


def train_hard_neg_and_get_encoder(
    train_df:      pd.DataFrame,
    val_df:        pd.DataFrame,
    encoder:       StudentProfileEncoder,
    embedding_dim: int   = 32,
    margin:        float = 1.0,
    epochs:        int   = 50,
) -> ProfileEncoder:
    """
    Train with hard negatives and return the best ProfileEncoder.
    """
    tmp_path = os.path.join(MODELS_DIR, "_tmp_hard_neg.pth")

    train_with_hard_negatives(
        train_df, val_df, encoder,
        epochs=epochs, embedding_dim=embedding_dim, margin=margin,
        refresh_every=10, save_path=tmp_path, verbose=False,
    )

    input_dim   = encoder.feature_dim
    profile_enc = ProfileEncoder(input_dim=input_dim, embedding_dim=embedding_dim)
    checkpoint  = torch.load(tmp_path, map_location="cpu")
    profile_enc.load_state_dict(checkpoint["model_state_dict"])

    try:
        os.remove(tmp_path)
    except OSError:
        pass

    return profile_enc


# ── Evaluation wrapper ────────────────────────────────────────────────────────

def evaluate_encoder(
    profile_enc: ProfileEncoder,
    test_df:     pd.DataFrame,
    train_df:    pd.DataFrame,
    encoder:     StudentProfileEncoder,
) -> Dict[str, float]:
    """Run evaluate_model and return P@5, NDCG@5, Recall@5."""
    metrics = evaluate_model(profile_enc, test_df, train_df, encoder, k_values=[5])
    return {
        "precision5": metrics.get("Precision@5", 0.0),
        "ndcg5":      metrics.get("NDCG@5",      0.0),
        "recall5":    metrics.get("Recall@5",    0.0),
    }


# ── Print table ───────────────────────────────────────────────────────────────

def print_results_table(results: List[Dict]) -> None:
    """Print the ablation results as a formatted ASCII table."""
    header = (
        f"{'Configuration':<22}| {'Emb Dim':>7} | {'Margin':>6} | "
        f"{'Arch':<9}| {'P@5':>6} | {'NDCG@5':>6} | {'Recall@5':>8}"
    )
    divider = "-" * len(header)

    print("\n" + "=" * len(header))
    print("  ABLATION STUDY RESULTS")
    print("=" * len(header))
    print(header)
    print(divider)

    for r in results:
        print(
            f"{r['config_name']:<22}| {r['embedding_dim']:>7} | {r['margin']:>6.1f} | "
            f"{r['arch']:<9}| {r['precision5']:>6.4f} | {r['ndcg5']:>6.4f} | "
            f"{r['recall5']:>8.4f}"
        )

    print("=" * len(header))


# ── Chart ─────────────────────────────────────────────────────────────────────

def save_ablation_chart(results: List[Dict], save_path: str) -> None:
    """
    Generate and save a grouped bar chart for P@5, NDCG@5, Recall@5.
    """
    configs  = [r["config_name"] for r in results]
    p5       = [r["precision5"]  for r in results]
    ndcg5    = [r["ndcg5"]       for r in results]
    recall5  = [r["recall5"]     for r in results]

    x      = np.arange(len(configs))
    width  = 0.25

    fig, ax = plt.subplots(figsize=(max(12, len(configs) * 1.4), 6))

    bars1 = ax.bar(x - width,     p5,      width, label="Precision@5", color="#1f77b4", alpha=0.85)
    bars2 = ax.bar(x,             ndcg5,   width, label="NDCG@5",      color="#ff7f0e", alpha=0.85)
    bars3 = ax.bar(x + width,     recall5, width, label="Recall@5",    color="#2ca02c", alpha=0.85)

    ax.set_xlabel("Configuration", fontsize=12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Ablation Study - P@5 / NDCG@5 / Recall@5 by Configuration", fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels(configs, rotation=35, ha="right", fontsize=9)
    ax.legend(fontsize=11)
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y", alpha=0.35)
    ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.2f"))

    # Value labels on bars
    for bar in list(bars1) + list(bars2) + list(bars3):
        h = bar.get_height()
        if h > 0.01:
            ax.text(
                bar.get_x() + bar.get_width() / 2.0, h + 0.005,
                f"{h:.3f}", ha="center", va="bottom", fontsize=7, rotation=90,
            )

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"\nAblation chart saved -> {save_path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def run_ablation() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR,  exist_ok=True)

    print("=" * 65)
    print("  ABLATION STUDY - Deep Learning Career Profile Matching")
    print(f"  Device : {DEVICE}")
    print("=" * 65)

    # Load data
    train_df = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
    val_df   = pd.read_csv(os.path.join(DATA_DIR, "val.csv"))
    test_df  = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))
    print(f"Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}\n")

    encoder = StudentProfileEncoder()
    encoder.fit(train_df)

    EPOCHS = 50

    all_results: List[Dict] = [REVIEW1_BASELINE.copy()]

    # ================================================================
    # A. Embedding Dimension Ablation (margin=1.0, random negatives)
    # ================================================================
    print("\n--- A. Embedding Dimension Ablation ---")
    for emb_dim in [16, 64, 128]:
        config_name = f"dim={emb_dim}"
        print(f"\n  Training: {config_name}  (emb_dim={emb_dim}, margin=1.0, epochs={EPOCHS})")
        t0 = time.time()
        profile_enc = train_triplet(
            train_df, val_df, encoder,
            embedding_dim=emb_dim, margin=1.0, epochs=EPOCHS,
        )
        train_time = time.time() - t0
        metrics = evaluate_encoder(profile_enc, test_df, train_df, encoder)
        row = {
            "config_name":  config_name,
            "embedding_dim": emb_dim,
            "margin":        1.0,
            "arch":          "Triplet",
            "train_time":    round(train_time, 1),
            **metrics,
        }
        all_results.append(row)
        print(f"  {config_name}: P@5={metrics['precision5']:.4f}, "
              f"NDCG@5={metrics['ndcg5']:.4f}, Recall@5={metrics['recall5']:.4f} "
              f"({train_time:.1f}s)")

    # ================================================================
    # B. Margin Ablation (dim=32, random negatives)
    # ================================================================
    print("\n--- B. Margin Ablation ---")
    for margin in [0.3, 0.5, 2.0]:
        config_name = f"margin={margin}"
        print(f"\n  Training: {config_name}  (emb_dim=32, margin={margin}, epochs={EPOCHS})")
        t0 = time.time()
        profile_enc = train_triplet(
            train_df, val_df, encoder,
            embedding_dim=32, margin=margin, epochs=EPOCHS,
        )
        train_time = time.time() - t0
        metrics = evaluate_encoder(profile_enc, test_df, train_df, encoder)
        row = {
            "config_name":  config_name,
            "embedding_dim": 32,
            "margin":        margin,
            "arch":          "Triplet",
            "train_time":    round(train_time, 1),
            **metrics,
        }
        all_results.append(row)
        print(f"  {config_name}: P@5={metrics['precision5']:.4f}, "
              f"NDCG@5={metrics['ndcg5']:.4f}, Recall@5={metrics['recall5']:.4f} "
              f"({train_time:.1f}s)")

    # ================================================================
    # C. Architecture Comparison (dim=32, margin=1.0)
    # ================================================================
    print("\n--- C. Architecture Comparison ---")

    # C1: Triplet (random neg) - train fresh for fair 50-epoch comparison
    config_name = "Triplet-RandNeg"
    print(f"\n  Training: {config_name}  (dim=32, margin=1.0, epochs={EPOCHS})")
    t0 = time.time()
    profile_enc = train_triplet(
        train_df, val_df, encoder, embedding_dim=32, margin=1.0, epochs=EPOCHS,
    )
    train_time = time.time() - t0
    metrics = evaluate_encoder(profile_enc, test_df, train_df, encoder)
    all_results.append({
        "config_name":   config_name,
        "embedding_dim": 32,
        "margin":        1.0,
        "arch":          "Triplet",
        "train_time":    round(train_time, 1),
        **metrics,
    })
    print(f"  {config_name}: P@5={metrics['precision5']:.4f}, "
          f"NDCG@5={metrics['ndcg5']:.4f}, Recall@5={metrics['recall5']:.4f} "
          f"({train_time:.1f}s)")

    # C2: Siamese
    config_name = "Siamese"
    print(f"\n  Training: {config_name}  (dim=32, margin=1.0, epochs={EPOCHS})")
    t0 = time.time()
    profile_enc = train_siamese_and_get_encoder(
        train_df, val_df, encoder, embedding_dim=32, margin=1.0, epochs=EPOCHS,
    )
    train_time = time.time() - t0
    metrics = evaluate_encoder(profile_enc, test_df, train_df, encoder)
    all_results.append({
        "config_name":   config_name,
        "embedding_dim": 32,
        "margin":        1.0,
        "arch":          "Siamese",
        "train_time":    round(train_time, 1),
        **metrics,
    })
    print(f"  {config_name}: P@5={metrics['precision5']:.4f}, "
          f"NDCG@5={metrics['ndcg5']:.4f}, Recall@5={metrics['recall5']:.4f} "
          f"({train_time:.1f}s)")

    # C3: Triplet (hard negatives)
    config_name = "Triplet-HardNeg"
    print(f"\n  Training: {config_name}  (dim=32, margin=1.0, epochs={EPOCHS})")
    t0 = time.time()
    profile_enc = train_hard_neg_and_get_encoder(
        train_df, val_df, encoder, embedding_dim=32, margin=1.0, epochs=EPOCHS,
    )
    train_time = time.time() - t0
    metrics = evaluate_encoder(profile_enc, test_df, train_df, encoder)
    all_results.append({
        "config_name":   config_name,
        "embedding_dim": 32,
        "margin":        1.0,
        "arch":          "HardNeg",
        "train_time":    round(train_time, 1),
        **metrics,
    })
    print(f"  {config_name}: P@5={metrics['precision5']:.4f}, "
          f"NDCG@5={metrics['ndcg5']:.4f}, Recall@5={metrics['recall5']:.4f} "
          f"({train_time:.1f}s)")

    # ================================================================
    # Output
    # ================================================================
    print_results_table(all_results)

    # Save JSON
    json_path = os.path.join(RESULTS_DIR, "ablation_results.json")
    with open(json_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nAblation results saved -> {json_path}")

    # Save chart
    chart_path = os.path.join(RESULTS_DIR, "ablation_chart.png")
    save_ablation_chart(all_results, chart_path)

    # Best configuration
    trainable = [r for r in all_results if r["config_name"] != "Baseline (Review 1)"]
    best = max(trainable, key=lambda r: r["precision5"])

    print("\n" + "=" * 65)
    print("  BEST CONFIGURATION (by Precision@5)")
    print("=" * 65)
    print(f"  Config      : {best['config_name']}")
    print(f"  Arch        : {best['arch']}")
    print(f"  Emb Dim     : {best['embedding_dim']}")
    print(f"  Margin      : {best['margin']}")
    print(f"  Precision@5 : {best['precision5']:.4f}")
    print(f"  NDCG@5      : {best['ndcg5']:.4f}")
    print(f"  Recall@5    : {best['recall5']:.4f}")
    print(f"  Train Time  : {best['train_time']}s")
    print("\n  Why: This config achieved the highest Precision@5 across all")
    print("  ablation experiments, meaning its top-5 recommendations are")
    print("  most consistently relevant to the query student's target role.")
    print("=" * 65)


if __name__ == "__main__":
    run_ablation()
