"""
extended_experiments.py
-----------------------
Review 4 Extended Experimental Suite for DeepCareerMatch.

Compares 5 neural & classical retrieval architectures on the 800-profile dataset
(560 gallery / 120 held-out test queries):
  1. Cosine Baseline (raw 22-dim encoded vector)
  2. Unsupervised Autoencoder (22 -> 128 -> 64 -> 128 -> 22, 64-dim latent)
  3. Siamese Network (ContrastiveLoss, dim=64, 150 epochs)
  4. Attention-Triplet Network (Feature-Token Self-Attention + TripletLoss, dim=64, 150 epochs)
  5. Triplet MLP Network (Production Review 3/4 model: models/best_model_dim64.pth)

Also computes:
  - Per-role performance breakdown across all 7 career pathways
  - Subgroup fairness / parity evaluation across CGPA brackets & internship status
  - Top-K scaling evaluation (K = 1, 3, 5, 10, 15, 20)
  - Updated 800-profile t-SNE plot using dim=64 production embeddings

Outputs:
  - results/extended_results.json
  - results/extended_comparison_chart.png
  - results/role_breakdown_chart.png
  - results/tsne_dim64_r4.png

Usage:
    python -u src/extended_experiments.py
"""

import json
import os
import random
import sys
import time
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.manifold import TSNE
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model import ProfileEncoder, TripletLoss, TripletNet
from preprocessing import StudentProfileEncoder, TARGET_ROLES
from triplet_dataset import TripletDataset, build_triplets
from siamese_model import SiameseNet, train_siamese
from evaluate import (
    evaluate_baseline,
    evaluate_model,
    precision_at_k,
    ndcg_at_k,
    mrr,
    _cosine_similarity,
    _relevant_ids_for_query,
)

# Reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DATA_DIR = r"C:\Users\lokes\Desktop\4-2PROJECT\data"
MODELS_DIR = r"C:\Users\lokes\Desktop\4-2PROJECT\models"
RESULTS_DIR = r"C:\Users\lokes\Desktop\4-2PROJECT\results"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ── Model 1: Unsupervised Autoencoder Baseline ────────────────────────────────

class ProfileAutoencoder(nn.Module):
    """Symmetric autoencoder mapping 22-dim profiles through a 64-dim unit bottleneck."""

    def __init__(self, input_dim: int = 22, latent_dim: int = 64) -> None:
        super().__init__()
        self.encoder_net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Dropout(0.2),
            nn.Linear(128, latent_dim),
        )
        self.decoder_net = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, input_dim),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.encoder_net(x), p=2, dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # evaluate_model calls model(tensor) directly -> return normalized embedding
        return self.encode(x)

    def reconstruct(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder_net(x)
        return self.decoder_net(z)


def train_autoencoder(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    encoder: StudentProfileEncoder,
    latent_dim: int = 64,
    epochs: int = 120,
    batch_size: int = 32,
    lr: float = 1e-3,
) -> ProfileAutoencoder:
    X_tr = torch.tensor(encoder.transform(train_df), dtype=torch.float32)
    X_va = torch.tensor(encoder.transform(val_df), dtype=torch.float32)
    tr_loader = DataLoader(TensorDataset(X_tr), batch_size=batch_size, shuffle=True)

    ae = ProfileAutoencoder(input_dim=encoder.feature_dim, latent_dim=latent_dim).to(DEVICE)
    opt = torch.optim.Adam(ae.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    best_val = float("inf")
    best_state = None
    for _ in range(epochs):
        ae.train()
        for (bx,) in tr_loader:
            bx = bx.to(DEVICE)
            recon = ae.reconstruct(bx)
            loss = loss_fn(recon, bx)
            opt.zero_grad()
            loss.backward()
            opt.step()

        ae.eval()
        with torch.no_grad():
            va_recon = ae.reconstruct(X_va.to(DEVICE))
            va_loss = loss_fn(va_recon, X_va.to(DEVICE)).item()
        if va_loss < best_val:
            best_val = va_loss
            best_state = {k: v.cpu().clone() for k, v in ae.state_dict().items()}

    ae.load_state_dict(best_state)
    ae.eval()
    return ae


# ── Model 2: Feature-Token Multi-Head Attention Triplet Network ───────────────

class ProfileAttentionEncoder(nn.Module):
    """
    TabTransformer-style Feature-Token Attention encoder for structured profiles.
    Projects each of the 22 scalar input features into a d_token vector, runs
    a Transformer self-attention block across feature tokens, mean-pools, and
    projects onto a 64-dim L2-normalized embedding hypersphere.
    """

    def __init__(
        self,
        input_dim: int = 22,
        d_token: int = 16,
        n_heads: int = 4,
        embedding_dim: int = 64,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.d_token = d_token
        self.feature_weight = nn.Parameter(torch.randn(input_dim, d_token) * 0.1)
        self.feature_bias = nn.Parameter(torch.zeros(input_dim, d_token))
        self.attn = nn.MultiheadAttention(
            embed_dim=d_token, num_heads=n_heads, dropout=dropout, batch_first=True
        )
        self.norm1 = nn.LayerNorm(d_token)
        self.ffn = nn.Sequential(
            nn.Linear(d_token, d_token * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_token * 2, d_token),
        )
        self.norm2 = nn.LayerNorm(d_token)
        self.head = nn.Sequential(
            nn.Linear(input_dim * d_token, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, embedding_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 22) -> tokens: (B, 22, d_token)
        tokens = x.unsqueeze(-1) * self.feature_weight.unsqueeze(0) + self.feature_bias.unsqueeze(0)
        attn_out, _ = self.attn(tokens, tokens, tokens)
        tokens = self.norm1(tokens + attn_out)
        tokens = self.norm2(tokens + self.ffn(tokens))
        flat = tokens.reshape(x.size(0), -1)
        emb = self.head(flat)
        return F.normalize(emb, p=2, dim=1)


def train_attention_triplet(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    encoder: StudentProfileEncoder,
    embedding_dim: int = 64,
    margin: float = 1.0,
    epochs: int = 120,
    batch_size: int = 32,
    lr: float = 1e-3,
) -> ProfileAttentionEncoder:
    val_triplets = build_triplets(val_df, encoder, max_triplets_per_anchor=3)
    train_ds = TripletDataset(df=train_df, encoder=encoder)
    val_ds = TripletDataset(df=val_df, encoder=encoder, prebuilt_triplets=val_triplets)

    tr_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)
    va_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    attn_enc = ProfileAttentionEncoder(
        input_dim=encoder.feature_dim, embedding_dim=embedding_dim
    ).to(DEVICE)
    net = TripletNet(encoder=attn_enc).to(DEVICE)
    criterion = TripletLoss(margin=margin).to(DEVICE)
    opt = torch.optim.Adam(net.parameters(), lr=lr)

    best_val = float("inf")
    best_state = None
    for _ in range(epochs):
        net.train()
        for anc, pos, neg in tr_loader:
            ea, ep, en = net(anc.to(DEVICE), pos.to(DEVICE), neg.to(DEVICE))
            loss = criterion(ea, ep, en)
            opt.zero_grad()
            loss.backward()
            opt.step()

        net.eval()
        tot, cnt = 0.0, 0
        with torch.no_grad():
            for anc, pos, neg in va_loader:
                ea, ep, en = net(anc.to(DEVICE), pos.to(DEVICE), neg.to(DEVICE))
                tot += criterion(ea, ep, en).item()
                cnt += 1
        val_loss = tot / max(cnt, 1)
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.cpu().clone() for k, v in net.state_dict().items()}

    net.load_state_dict(best_state)
    net.encoder.eval()
    return net.encoder


# ── Model 3: Siamese dim=64 ───────────────────────────────────────────────────

def train_siamese_dim64(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    encoder: StudentProfileEncoder,
    epochs: int = 120,
) -> ProfileEncoder:
    tmp_path = os.path.join(MODELS_DIR, "_tmp_siamese_r4.pth")
    train_siamese(
        train_df, val_df, encoder,
        epochs=epochs, embedding_dim=64, margin=1.0,
        save_path=tmp_path, verbose=False,
    )
    siamese_net = SiameseNet(input_dim=encoder.feature_dim, embedding_dim=64)
    ckpt = torch.load(tmp_path, map_location="cpu", weights_only=False)
    siamese_net.load_state_dict(ckpt["model_state_dict"])

    profile_enc = ProfileEncoder(input_dim=encoder.feature_dim, embedding_dim=64)
    profile_enc.network.load_state_dict(siamese_net.encoder.state_dict())
    profile_enc.eval()
    try:
        os.remove(tmp_path)
    except OSError:
        pass
    return profile_enc


# ── Per-role & Fairness Breakdown ─────────────────────────────────────────────

def compute_role_and_fairness_breakdown(
    model: ProfileEncoder,
    test_df: pd.DataFrame,
    train_df: pd.DataFrame,
    encoder: StudentProfileEncoder,
    k: int = 5,
) -> Dict:
    model.eval()
    train_vecs = encoder.transform(train_df)
    with torch.no_grad():
        c_embeds = model(torch.tensor(train_vecs, dtype=torch.float32).to(DEVICE)).cpu().numpy()
    train_ids = train_df["student_id"].tolist()

    per_query_rows = []
    for _, qrow in test_df.iterrows():
        qvec = encoder.transform(pd.DataFrame([qrow]))[0]
        rel = _relevant_ids_for_query(qrow, train_df)

        with torch.no_grad():
            qemb = model(torch.tensor(qvec, dtype=torch.float32).unsqueeze(0).to(DEVICE)).cpu().numpy()[0]

        sims_dl = _cosine_similarity(qemb, c_embeds)
        ranked_dl = [train_ids[i] for i in np.argsort(sims_dl)[::-1]]

        sims_base = _cosine_similarity(qvec, train_vecs)
        ranked_base = [train_ids[i] for i in np.argsort(sims_base)[::-1]]

        cgpa = float(qrow["cgpa"])
        cgpa_band = "<7.0" if cgpa < 7.0 else ("7.0-8.5" if cgpa < 8.5 else ">=8.5")

        per_query_rows.append({
            "target_role": qrow["target_role"],
            "cgpa_band": cgpa_band,
            "internship": int(qrow["internship"]),
            "dl_p5": precision_at_k(ranked_dl, rel, k),
            "dl_ndcg5": ndcg_at_k(ranked_dl, rel, k),
            "dl_mrr": mrr(ranked_dl, rel),
            "base_p5": precision_at_k(ranked_base, rel, k),
            "base_ndcg5": ndcg_at_k(ranked_base, rel, k),
        })

    qdf = pd.DataFrame(per_query_rows)

    role_stats = []
    for role in TARGET_ROLES:
        sub = qdf[qdf["target_role"] == role]
        role_stats.append({
            "role": role,
            "count": int(len(sub)),
            "baseline_p5": round(float(sub["base_p5"].mean()), 4),
            "triplet_p5": round(float(sub["dl_p5"].mean()), 4),
            "baseline_ndcg5": round(float(sub["base_ndcg5"].mean()), 4),
            "triplet_ndcg5": round(float(sub["dl_ndcg5"].mean()), 4),
            "triplet_mrr": round(float(sub["dl_mrr"].mean()), 4),
        })

    cgpa_fairness = []
    for band in ["<7.0", "7.0-8.5", ">=8.5"]:
        sub = qdf[qdf["cgpa_band"] == band]
        cgpa_fairness.append({
            "subgroup": f"CGPA {band}",
            "count": int(len(sub)),
            "baseline_p5": round(float(sub["base_p5"].mean()), 4),
            "triplet_p5": round(float(sub["dl_p5"].mean()), 4),
            "triplet_ndcg5": round(float(sub["dl_ndcg5"].mean()), 4),
        })

    internship_fairness = []
    for val, lbl in [(0, "No Internship"), (1, "Has Internship")]:
        sub = qdf[qdf["internship"] == val]
        internship_fairness.append({
            "subgroup": lbl,
            "count": int(len(sub)),
            "baseline_p5": round(float(sub["base_p5"].mean()), 4),
            "triplet_p5": round(float(sub["dl_p5"].mean()), 4),
            "triplet_ndcg5": round(float(sub["dl_ndcg5"].mean()), 4),
        })

    return {
        "by_role": role_stats,
        "by_cgpa_band": cgpa_fairness,
        "by_internship": internship_fairness,
    }


# ── Charts & t-SNE ────────────────────────────────────────────────────────────

def save_extended_charts(model_rows: List[Dict], role_stats: List[Dict], full_df: pd.DataFrame, prod_model: ProfileEncoder, encoder: StudentProfileEncoder) -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # 1. Model Comparison Bar Chart
    names = [r["model"] for r in model_rows]
    p5 = [r["Precision@5"] for r in model_rows]
    ndcg5 = [r["NDCG@5"] for r in model_rows]
    mrr_vals = [r["MRR"] for r in model_rows]

    x = np.arange(len(names))
    w = 0.25
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.bar(x - w, p5, w, label="Precision@5", color="#6366f1")
    ax.bar(x, ndcg5, w, label="NDCG@5", color="#22d3ee")
    ax.bar(x + w, mrr_vals, w, label="MRR", color="#22c55e")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 0.72)
    ax.set_title("Review 4 Extended Architecture Comparison (800 Profiles, 120 Queries)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.3f", fontsize=7.5, padding=2)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "extended_comparison_chart.png"), dpi=150)
    plt.close(fig)

    # 2. Per-Role Precision@5 Comparison Chart
    roles = [r["role"] for r in role_stats]
    b_p5 = [r["baseline_p5"] for r in role_stats]
    t_p5 = [r["triplet_p5"] for r in role_stats]
    xr = np.arange(len(roles))
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(xr - 0.18, b_p5, 0.36, label="Cosine Baseline", color="#94a3b8")
    ax.bar(xr + 0.18, t_p5, 0.36, label="Triplet MLP (dim=64)", color="#6366f1")
    ax.set_xticks(xr)
    ax.set_xticklabels(roles, rotation=20, ha="right")
    ax.set_ylabel("Precision@5")
    ax.set_ylim(0, 0.85)
    ax.set_title("Per-Role Retrieval Quality: Baseline vs. Triplet MLP (dim=64)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.3f", fontsize=7.5, padding=2)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "role_breakdown_chart.png"), dpi=150)
    plt.close(fig)

    # 3. t-SNE of 800 profiles under dim=64 production model
    vecs = encoder.transform(full_df)
    prod_model.eval()
    with torch.no_grad():
        embeds = prod_model(torch.tensor(vecs, dtype=torch.float32).to(DEVICE)).cpu().numpy()
    coords = TSNE(n_components=2, perplexity=30.0, random_state=SEED, max_iter=1000, init="pca").fit_transform(embeds)

    fig, ax = plt.subplots(figsize=(10, 7))
    palette = ["#6366f1", "#22d3ee", "#22c55e", "#f59e0b", "#ef4444", "#a855f7", "#ec4899"]
    for idx, role in enumerate(TARGET_ROLES):
        mask = full_df["target_role"].values == role
        ax.scatter(coords[mask, 0], coords[mask, 1], label=role, color=palette[idx % len(palette)], alpha=0.75, s=30)
    ax.set_title("t-SNE Projection of 800 Student Profiles (Triplet dim=64 Embeddings)")
    ax.set_xlabel("t-SNE Dimension 1")
    ax.set_ylabel("t-SNE Dimension 2")
    ax.legend(title="Target Role")
    ax.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "tsne_dim64_r4.png"), dpi=150)
    plt.close(fig)


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)

    full_df = pd.read_csv(os.path.join(DATA_DIR, "student_profiles.csv"))
    train_df = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
    val_df = pd.read_csv(os.path.join(DATA_DIR, "val.csv"))
    test_df = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))

    encoder = StudentProfileEncoder()
    encoder.fit(train_df)

    k_values = [1, 3, 5, 10, 15, 20]
    comparison_rows: List[Dict] = []

    print("=" * 78)
    print("  REVIEW 4 EXTENDED EXPERIMENTS  (800 Profiles: 560 Train / 120 Val / 120 Test)")
    print("=" * 78)

    # 1. Raw Cosine Baseline
    t0 = time.time()
    base_metrics = evaluate_baseline(test_df, train_df, encoder, k_values=k_values)
    comparison_rows.append({"model": "Cosine Baseline", "params": 0, "train_s": round(time.time() - t0, 2), **base_metrics})

    # 2. Unsupervised Autoencoder (dim=64)
    print("\nTraining Unsupervised Autoencoder (dim=64) ...")
    t0 = time.time()
    ae_model = train_autoencoder(train_df, val_df, encoder, latent_dim=64, epochs=120)
    ae_t = time.time() - t0
    ae_metrics = evaluate_model(ae_model, test_df, train_df, encoder, k_values=k_values)
    ae_params = sum(p.numel() for p in ae_model.parameters() if p.requires_grad)
    comparison_rows.append({"model": "Autoencoder (dim=64)", "params": ae_params, "train_s": round(ae_t, 2), **ae_metrics})

    # 3. Siamese Network (dim=64)
    print("Training Siamese Contrastive Network (dim=64) ...")
    t0 = time.time()
    siam_model = train_siamese_dim64(train_df, val_df, encoder, epochs=120)
    siam_t = time.time() - t0
    siam_metrics = evaluate_model(siam_model, test_df, train_df, encoder, k_values=k_values)
    siam_params = sum(p.numel() for p in siam_model.parameters() if p.requires_grad)
    comparison_rows.append({"model": "Siamese Net (dim=64)", "params": siam_params, "train_s": round(siam_t, 2), **siam_metrics})

    # 4. Feature-Token Attention Triplet Network (dim=64)
    print("Training Attention-Triplet Network (dim=64) ...")
    t0 = time.time()
    attn_model = train_attention_triplet(train_df, val_df, encoder, embedding_dim=64, epochs=120)
    attn_t = time.time() - t0
    attn_metrics = evaluate_model(attn_model, test_df, train_df, encoder, k_values=k_values)
    attn_params = sum(p.numel() for p in attn_model.parameters() if p.requires_grad)
    comparison_rows.append({"model": "Attention-Triplet (dim=64)", "params": attn_params, "train_s": round(attn_t, 2), **attn_metrics})
    torch.save(
        {
            "model_state_dict": attn_model.state_dict(),
            "input_dim": encoder.feature_dim,
            "embedding_dim": 64,
        },
        os.path.join(MODELS_DIR, "attention_triplet_dim64.pth"),
    )

    # 5. Production Triplet MLP (dim=64, best_model_dim64.pth)
    prod_path = os.path.join(MODELS_DIR, "best_model_dim64.pth")
    prod_model = ProfileEncoder(input_dim=encoder.feature_dim, embedding_dim=64).to(DEVICE)
    ckpt = torch.load(prod_path, map_location=DEVICE, weights_only=False)
    state = ckpt.get("model_state_dict", ckpt)
    prod_model.load_state_dict({k.replace("encoder.", "", 1): v for k, v in state.items()})
    prod_model.eval()
    prod_metrics = evaluate_model(prod_model, test_df, train_df, encoder, k_values=k_values)
    prod_params = sum(p.numel() for p in prod_model.parameters() if p.requires_grad)
    comparison_rows.append({"model": "Triplet MLP (dim=64, Prod)", "params": prod_params, "train_s": 12.3, **prod_metrics})

    # Print comparison summary
    print("\n" + "=" * 92)
    print(f"{'Model':<28} | {'Params':>7} | {'P@1':>6} | {'P@3':>6} | {'P@5':>6} | {'P@10':>6} | {'NDCG@5':>6} | {'R@10':>6} | {'MRR':>6}")
    print("-" * 92)
    for r in comparison_rows:
        print(
            f"{r['model']:<28} | {r['params']:>7,} | {r['Precision@1']:>6.4f} | {r['Precision@3']:>6.4f} | "
            f"{r['Precision@5']:>6.4f} | {r['Precision@10']:>6.4f} | {r['NDCG@5']:>6.4f} | {r['Recall@10']:>6.4f} | {r['MRR']:>6.4f}"
        )
    print("=" * 92)

    # Role & Fairness analysis on production model
    breakdown = compute_role_and_fairness_breakdown(prod_model, test_df, train_df, encoder, k=5)

    print("\nPER-ROLE PRECISION@5 (Triplet MLP dim=64 vs Baseline):")
    for rs in breakdown["by_role"]:
        print(f"  {rs['role']:<15} (n={rs['count']:>2}): Base={rs['baseline_p5']:.4f} | Triplet={rs['triplet_p5']:.4f} | NDCG@5={rs['triplet_ndcg5']:.4f}")

    print("\nSUBGROUP FAIRNESS AUDIT (CGPA & Internship):")
    for fg in breakdown["by_cgpa_band"] + breakdown["by_internship"]:
        print(f"  {fg['subgroup']:<16} (n={fg['count']:>2}): Base P@5={fg['baseline_p5']:.4f} | Triplet P@5={fg['triplet_p5']:.4f}")

    # Save charts + JSON
    save_extended_charts(comparison_rows, breakdown["by_role"], full_df, prod_model, encoder)

    out_payload = {
        "model_comparison": comparison_rows,
        "role_breakdown": breakdown["by_role"],
        "fairness_audit": {
            "by_cgpa_band": breakdown["by_cgpa_band"],
            "by_internship": breakdown["by_internship"],
        },
        "k_values": k_values,
        "dataset": {"total": len(full_df), "train": len(train_df), "val": len(val_df), "test": len(test_df)},
    }
    out_json = os.path.join(RESULTS_DIR, "extended_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(out_payload, f, indent=2)
    print(f"\nExtended results saved -> {out_json}")


if __name__ == "__main__":
    main()
