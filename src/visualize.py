"""
visualize.py
------------
Embedding visualisation for the Deep Learning Career Profile Matching project.

Generates three publication-quality plots:
  1. results/tsne_by_role.png    - t-SNE embeddings coloured by target role
  2. results/tsne_by_outcome.png - t-SNE embeddings coloured by placement outcome
  3. results/similarity_heatmap.png - pairwise cosine-similarity heatmap (30 profiles)

Uses TSNE from sklearn. Falls back gracefully if umap-learn is unavailable.

Usage:
    python src/visualize.py
"""

import os
import sys
from typing import List, Optional

import matplotlib
matplotlib.use("Agg")          # headless-safe backend
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.manifold import TSNE

# Ensure src/ is on the path
sys.path.insert(0, os.path.dirname(__file__))

from model import ProfileEncoder
from preprocessing import StudentProfileEncoder, TARGET_ROLES

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_DIR    = r"C:\Users\lokes\Desktop\4-2PROJECT\data"
MODELS_DIR  = r"C:\Users\lokes\Desktop\4-2PROJECT\models"
RESULTS_DIR = r"C:\Users\lokes\Desktop\4-2PROJECT\results"

BEST_MODEL_PATH = os.path.join(MODELS_DIR,  "best_model.pth")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Styling ───────────────────────────────────────────────────────────────────
ROLE_COLORS = {
    "Backend":       "#1f77b4",
    "Frontend":      "#ff7f0e",
    "Full Stack":    "#2ca02c",
    "Data Science":  "#d62728",
    "DevOps":        "#9467bd",
    "Mobile":        "#8c564b",
    "Higher Studies":"#7f7f7f",
}

OUTCOME_COLORS = {
    "Placed":         "green",
    "Not Placed":     "red",
    "Higher Studies": "blue",
}

DPI = 150
RANDOM_STATE = 42


# ── Model loading ─────────────────────────────────────────────────────────────

def load_or_build_model(encoder: StudentProfileEncoder, embedding_dim: int = 32) -> ProfileEncoder:
    """Load best checkpoint if available, else return model with random weights."""
    model = ProfileEncoder(input_dim=encoder.feature_dim, embedding_dim=embedding_dim)
    if os.path.exists(BEST_MODEL_PATH):
        checkpoint = torch.load(BEST_MODEL_PATH, map_location=DEVICE)
        state = checkpoint.get("model_state_dict", checkpoint)
        new_state = {}
        for k, v in state.items():
            new_key = k.replace("encoder.", "", 1) if k.startswith("encoder.") else k
            new_state[new_key] = v
        model.load_state_dict(new_state)
        print(f"[visualize] Loaded best model from {BEST_MODEL_PATH}")
    else:
        print("[visualize] WARNING: best_model.pth not found - using random encoder weights.")
    model.eval()
    model.to(DEVICE)
    return model


def get_embeddings(model: ProfileEncoder, vecs: np.ndarray) -> np.ndarray:
    """Run encoder in eval mode and return numpy embeddings."""
    model.eval()
    with torch.no_grad():
        tensor = torch.tensor(vecs, dtype=torch.float32).to(DEVICE)
        embeds = model(tensor).cpu().numpy()
    return embeds


# ── t-SNE ─────────────────────────────────────────────────────────────────────

def run_tsne(embeddings: np.ndarray, perplexity: float = 30.0) -> np.ndarray:
    """
    Reduce embeddings to 2-D with t-SNE.

    Perplexity is clamped so it is strictly less than the number of samples.
    """
    n_samples = embeddings.shape[0]
    effective_perplexity = min(perplexity, n_samples - 1)
    tsne = TSNE(
        n_components=2,
        perplexity=effective_perplexity,
        random_state=RANDOM_STATE,
        max_iter=1000,
        init="pca",
    )
    return tsne.fit_transform(embeddings)


# ── Plot 1 - t-SNE by target role ─────────────────────────────────────────────

def plot_tsne_by_role(
    coords_2d: np.ndarray,
    df: pd.DataFrame,
    save_path: str,
) -> None:
    """Scatter plot coloured by target_role."""
    fig, ax = plt.subplots(figsize=(12, 8))

    for role in TARGET_ROLES:
        mask = df["target_role"] == role
        if mask.sum() == 0:
            continue
        ax.scatter(
            coords_2d[mask, 0],
            coords_2d[mask, 1],
            c=ROLE_COLORS.get(role, "#333333"),
            label=role,
            alpha=0.7,
            s=40,
            edgecolors="none",
        )

    ax.set_title("Profile Embedding Space by Target Role", fontsize=16, fontweight="bold")
    ax.set_xlabel("t-SNE Dimension 1", fontsize=12)
    ax.set_ylabel("t-SNE Dimension 2", fontsize=12)
    ax.legend(title="Target Role", fontsize=10, title_fontsize=11, loc="best")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"[visualize] Saved -> {save_path}")


# ── Plot 2 - t-SNE by placement outcome ──────────────────────────────────────

def plot_tsne_by_outcome(
    coords_2d: np.ndarray,
    df: pd.DataFrame,
    save_path: str,
) -> None:
    """Scatter plot coloured by outcome."""
    fig, ax = plt.subplots(figsize=(12, 8))

    for outcome, color in OUTCOME_COLORS.items():
        mask = df["outcome"] == outcome
        if mask.sum() == 0:
            continue
        ax.scatter(
            coords_2d[mask, 0],
            coords_2d[mask, 1],
            c=color,
            label=outcome,
            alpha=0.7,
            s=40,
            edgecolors="none",
        )

    ax.set_title("Profile Embedding Space by Placement Outcome", fontsize=16, fontweight="bold")
    ax.set_xlabel("t-SNE Dimension 1", fontsize=12)
    ax.set_ylabel("t-SNE Dimension 2", fontsize=12)
    ax.legend(title="Outcome", fontsize=11, title_fontsize=12, loc="best")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"[visualize] Saved -> {save_path}")


# ── Plot 3 - Pairwise similarity heatmap ─────────────────────────────────────

def plot_similarity_heatmap(
    embeddings: np.ndarray,
    df: pd.DataFrame,
    save_path: str,
    n_per_role: int = 10,
) -> None:
    """
    Sample up to ``n_per_role`` profiles per role (total ≤ 30), compute pairwise
    cosine similarity, and display as a seaborn heatmap.
    """
    rng = np.random.RandomState(RANDOM_STATE)

    selected_indices: List[int] = []
    for role in TARGET_ROLES:
        role_mask = np.where(df["target_role"].values == role)[0]
        n_pick = min(n_per_role, len(role_mask))
        chosen = rng.choice(role_mask, size=n_pick, replace=False)
        selected_indices.extend(chosen.tolist())

    selected_indices = selected_indices[:30]   # hard cap at 30
    sel_embeds = embeddings[selected_indices]   # (30, emb_dim)
    sel_df     = df.iloc[selected_indices].reset_index(drop=True)

    # Normalise and compute pairwise cosine similarity
    norms      = np.linalg.norm(sel_embeds, axis=1, keepdims=True) + 1e-10
    normed     = sel_embeds / norms
    sim_matrix = normed @ normed.T

    # Labels: role abbreviation + student_id
    role_abbr = {
        "Backend": "BE", "Frontend": "FE", "Full Stack": "FS",
        "Data Science": "DS", "DevOps": "DO", "Mobile": "MB",
        "Higher Studies": "HS",
    }
    labels = [
        f"{role_abbr.get(r, r[:2])}-{sid}"
        for r, sid in zip(sel_df["target_role"], sel_df["student_id"])
    ]

    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(
        sim_matrix,
        xticklabels=labels,
        yticklabels=labels,
        cmap="RdYlGn",
        vmin=0.0,
        vmax=1.0,
        ax=ax,
        linewidths=0.3,
        linecolor="white",
        annot=False,
        cbar_kws={"label": "Cosine Similarity"},
    )
    ax.set_title("Pairwise Profile Similarity Heatmap", fontsize=16, fontweight="bold")
    ax.tick_params(axis="x", labelsize=7, rotation=90)
    ax.tick_params(axis="y", labelsize=7, rotation=0)
    plt.tight_layout()
    plt.savefig(save_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"[visualize] Saved -> {save_path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # Load full dataset
    profiles_path = os.path.join(DATA_DIR, "student_profiles.csv")
    df = pd.read_csv(profiles_path)
    print(f"[visualize] Loaded {len(df)} profiles from {profiles_path}")

    # Fit encoder (on the full dataset for visualisation purposes)
    train_path = os.path.join(DATA_DIR, "train.csv")
    if os.path.exists(train_path):
        train_df = pd.read_csv(train_path)
    else:
        train_df = df  # fallback
    encoder = StudentProfileEncoder()
    encoder.fit(train_df)

    # Encode all profiles
    vecs = encoder.transform(df)
    print(f"[visualize] Encoded all profiles: shape {vecs.shape}")

    # Load model
    model = load_or_build_model(encoder)

    # Get embeddings
    embeddings = get_embeddings(model, vecs)
    print(f"[visualize] Embeddings shape: {embeddings.shape}")

    # Run t-SNE (single pass, reused for both role and outcome plots)
    print("[visualize] Running t-SNE (this may take ~30 s for 500 samples) …")
    coords_2d = run_tsne(embeddings)

    # Plot 1 - by role
    plot_tsne_by_role(
        coords_2d, df,
        save_path=os.path.join(RESULTS_DIR, "tsne_by_role.png"),
    )

    # Plot 2 - by outcome
    plot_tsne_by_outcome(
        coords_2d, df,
        save_path=os.path.join(RESULTS_DIR, "tsne_by_outcome.png"),
    )

    # Plot 3 - similarity heatmap
    plot_similarity_heatmap(
        embeddings, df,
        save_path=os.path.join(RESULTS_DIR, "similarity_heatmap.png"),
    )

    print("\n[visualize] All plots saved to", RESULTS_DIR)


if __name__ == "__main__":
    main()
