"""
evaluate.py
-----------
Full evaluation pipeline for the Deep Learning Career Profile Matching project.

Compares the cosine-similarity baseline against the trained ProfileEncoder model
across Precision@K, Recall@K, NDCG@K, and MRR metrics.

Usage:
    python src/evaluate.py
"""

import json
import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

# Ensure src/ is on the path
sys.path.insert(0, os.path.dirname(__file__))

from model import ProfileEncoder
from preprocessing import StudentProfileEncoder

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_DIR    = r"C:\Users\lokes\Desktop\4-2PROJECT\data"
MODELS_DIR  = r"C:\Users\lokes\Desktop\4-2PROJECT\models"
RESULTS_DIR = r"C:\Users\lokes\Desktop\4-2PROJECT\results"

BEST_MODEL_PATH   = os.path.join(MODELS_DIR,  "best_model.pth")
EVAL_RESULTS_PATH = os.path.join(RESULTS_DIR, "evaluation_results.json")
QUALITATIVE_PATH  = os.path.join(RESULTS_DIR, "qualitative_example.txt")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Skill-like binary columns for qualitative comparison
SKILL_COLS = [
    "internship", "python_skill", "java_skill", "javascript_skill",
    "react_skill", "nodejs_skill", "sql_skill", "mongodb_skill",
    "cloud_skill", "ml_skill",
]


# ── IR metric helpers ─────────────────────────────────────────────────────────

def precision_at_k(retrieved_ids: List, relevant_ids: set, k: int) -> float:
    """
    Precision@K: fraction of the top-K retrieved items that are relevant.

    Parameters
    ----------
    retrieved_ids : list
        Ordered list of retrieved profile IDs (most similar first).
    relevant_ids : set
        Set of IDs considered relevant for the query.
    k : int

    Returns
    -------
    float in [0, 1]
    """
    top_k = retrieved_ids[:k]
    hits = sum(1 for rid in top_k if rid in relevant_ids)
    return hits / k if k > 0 else 0.0


def recall_at_k(retrieved_ids: List, relevant_ids: set, k: int) -> float:
    """
    Recall@K: fraction of all relevant items that appear in the top-K.

    Parameters
    ----------
    retrieved_ids : list
    relevant_ids : set
    k : int

    Returns
    -------
    float in [0, 1]
    """
    if not relevant_ids:
        return 0.0
    top_k = retrieved_ids[:k]
    hits = sum(1 for rid in top_k if rid in relevant_ids)
    return hits / len(relevant_ids)


def ndcg_at_k(retrieved_ids: List, relevant_ids: set, k: int) -> float:
    """
    NDCG@K: normalised discounted cumulative gain at K.

    Binary relevance: gain = 1 for relevant, 0 otherwise.

    Parameters
    ----------
    retrieved_ids : list
    relevant_ids : set
    k : int

    Returns
    -------
    float in [0, 1]
    """
    top_k = retrieved_ids[:k]
    dcg = sum(
        (1.0 if rid in relevant_ids else 0.0) / np.log2(rank + 2)
        for rank, rid in enumerate(top_k)
    )
    # Ideal DCG: all relevant docs at the top
    ideal_hits = min(len(relevant_ids), k)
    idcg = sum(1.0 / np.log2(rank + 2) for rank in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


def mrr(retrieved_ids: List, relevant_ids: set) -> float:
    """
    Mean Reciprocal Rank (for a single query).

    Returns 1/(rank of first relevant hit), or 0.0 if no hit found.

    Parameters
    ----------
    retrieved_ids : list
    relevant_ids : set

    Returns
    -------
    float in [0, 1]
    """
    for rank, rid in enumerate(retrieved_ids, start=1):
        if rid in relevant_ids:
            return 1.0 / rank
    return 0.0


# ── Cosine similarity helpers ─────────────────────────────────────────────────

def _cosine_similarity(query: np.ndarray, corpus: np.ndarray) -> np.ndarray:
    """Cosine similarity of a single query against all corpus rows."""
    q_norm = query / (np.linalg.norm(query) + 1e-10)
    c_norms = corpus / (np.linalg.norm(corpus, axis=1, keepdims=True) + 1e-10)
    return c_norms @ q_norm


def _relevant_ids_for_query(query_row: pd.Series, train_df: pd.DataFrame) -> set:
    """
    Build the set of relevant training IDs for a query:
    same target_role AND outcome == 'Placed'.
    """
    query_role = query_row["target_role"]
    mask = (train_df["target_role"] == query_role) & (train_df["outcome"] == "Placed")
    return set(train_df.loc[mask, "student_id"].tolist())


# ── Main evaluation functions ─────────────────────────────────────────────────

def evaluate_baseline(
    test_df: pd.DataFrame,
    train_df: pd.DataFrame,
    encoder: StudentProfileEncoder,
    k_values: List[int] = [1, 3, 5, 10],
) -> Dict[str, float]:
    """
    Evaluate the raw-feature cosine-similarity baseline over the test set.

    Parameters
    ----------
    test_df : pd.DataFrame
    train_df : pd.DataFrame
    encoder : StudentProfileEncoder (fitted)
    k_values : list of int

    Returns
    -------
    dict mapping metric names -> mean values over all test queries.
    """
    corpus_vecs = encoder.transform(train_df)
    train_ids   = train_df["student_id"].tolist()

    metrics: Dict[str, List[float]] = {
        **{f"Precision@{k}": [] for k in k_values},
        **{f"Recall@{k}":    [] for k in k_values},
        **{f"NDCG@{k}":      [] for k in k_values},
        "MRR": [],
    }

    max_k = max(k_values)

    for _, query_row in test_df.iterrows():
        query_vec   = encoder.transform(pd.DataFrame([query_row]))[0]
        sims        = _cosine_similarity(query_vec, corpus_vecs)
        ranked_idx  = np.argsort(sims)[::-1][:max_k]
        retrieved   = [train_ids[i] for i in ranked_idx]
        relevant    = _relevant_ids_for_query(query_row, train_df)

        for k in k_values:
            metrics[f"Precision@{k}"].append(precision_at_k(retrieved, relevant, k))
            metrics[f"Recall@{k}"].append(recall_at_k(retrieved, relevant, k))
            metrics[f"NDCG@{k}"].append(ndcg_at_k(retrieved, relevant, k))
        metrics["MRR"].append(mrr(retrieved, relevant))

    return {name: float(np.mean(vals)) for name, vals in metrics.items()}


def evaluate_model(
    model: ProfileEncoder,
    test_df: pd.DataFrame,
    train_df: pd.DataFrame,
    encoder: StudentProfileEncoder,
    k_values: List[int] = [1, 3, 5, 10],
) -> Dict[str, float]:
    """
    Evaluate the trained ProfileEncoder model over the test set.

    Parameters
    ----------
    model : ProfileEncoder (set to eval mode inside this function)
    test_df : pd.DataFrame
    train_df : pd.DataFrame
    encoder : StudentProfileEncoder (fitted)
    k_values : list of int

    Returns
    -------
    dict mapping metric names -> mean values over all test queries.
    """
    model.eval()
    model.to(DEVICE)

    # Build corpus embeddings from training set
    train_vecs = encoder.transform(train_df)
    with torch.no_grad():
        train_tensor  = torch.tensor(train_vecs, dtype=torch.float32).to(DEVICE)
        corpus_embeds = model(train_tensor).cpu().numpy()   # (n_train, emb_dim)

    train_ids = train_df["student_id"].tolist()

    metrics: Dict[str, List[float]] = {
        **{f"Precision@{k}": [] for k in k_values},
        **{f"Recall@{k}":    [] for k in k_values},
        **{f"NDCG@{k}":      [] for k in k_values},
        "MRR": [],
    }

    max_k = max(k_values)

    for _, query_row in test_df.iterrows():
        query_vec = encoder.transform(pd.DataFrame([query_row]))[0]
        with torch.no_grad():
            q_tensor  = torch.tensor(query_vec, dtype=torch.float32).unsqueeze(0).to(DEVICE)
            q_embed   = model(q_tensor).cpu().numpy()[0]          # (emb_dim,)

        # Cosine similarity in embedding space
        sims       = _cosine_similarity(q_embed, corpus_embeds)
        ranked_idx = np.argsort(sims)[::-1][:max_k]
        retrieved  = [train_ids[i] for i in ranked_idx]
        relevant   = _relevant_ids_for_query(query_row, train_df)

        for k in k_values:
            metrics[f"Precision@{k}"].append(precision_at_k(retrieved, relevant, k))
            metrics[f"Recall@{k}"].append(recall_at_k(retrieved, relevant, k))
            metrics[f"NDCG@{k}"].append(ndcg_at_k(retrieved, relevant, k))
        metrics["MRR"].append(mrr(retrieved, relevant))

    return {name: float(np.mean(vals)) for name, vals in metrics.items()}


# ── Qualitative example ───────────────────────────────────────────────────────

def show_qualitative_example(
    model: ProfileEncoder,
    test_df: pd.DataFrame,
    train_df: pd.DataFrame,
    encoder: StudentProfileEncoder,
    n: int = 1,
) -> None:
    """
    Pick ``n`` test juniors, show their profile, top-5 retrieved seniors,
    similarity scores, and skills the junior is MISSING vs top seniors.

    Saves output to results/qualitative_example.txt.
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)
    model.eval()
    model.to(DEVICE)

    # Build corpus embeddings
    train_vecs = encoder.transform(train_df)
    with torch.no_grad():
        train_tensor  = torch.tensor(train_vecs, dtype=torch.float32).to(DEVICE)
        corpus_embeds = model(train_tensor).cpu().numpy()

    lines: List[str] = []
    separator = "=" * 70

    for idx in range(min(n, len(test_df))):
        query_row = test_df.iloc[idx]
        query_vec = encoder.transform(pd.DataFrame([query_row]))[0]

        with torch.no_grad():
            q_tensor  = torch.tensor(query_vec, dtype=torch.float32).unsqueeze(0).to(DEVICE)
            q_embed   = model(q_tensor).cpu().numpy()[0]

        sims       = _cosine_similarity(q_embed, corpus_embeds)
        top5_idx   = np.argsort(sims)[::-1][:5]
        top5_df    = train_df.iloc[top5_idx].copy()
        top5_sims  = sims[top5_idx]

        lines.append(separator)
        lines.append(f"QUALITATIVE EXAMPLE - Test Profile #{idx + 1}")
        lines.append(separator)

        # Junior profile summary
        lines.append("\n[JUNIOR PROFILE]")
        lines.append(f"  Student ID        : {query_row['student_id']}")
        lines.append(f"  Target Role       : {query_row['target_role']}")
        lines.append(f"  CGPA              : {query_row['cgpa']:.2f}")
        lines.append(f"  Internship        : {'Yes' if query_row['internship'] else 'No'}")
        lines.append(f"  DSA Rating        : {query_row['dsa_rating']} / 3")
        lines.append(f"  Projects          : {query_row['num_projects']}")
        lines.append(f"  Certifications    : {query_row['num_certifications']}")
        lines.append(f"  Prep Duration     : {query_row['prep_duration_months']} months")
        lines.append(f"  Outcome (actual)  : {query_row['outcome']}")

        # Skills the junior has
        junior_skills = [col for col in SKILL_COLS if query_row.get(col, 0) == 1]
        lines.append(f"  Skills            : {', '.join(junior_skills) if junior_skills else 'None'}")

        # Top-5 retrieved seniors
        lines.append("\n[TOP-5 RETRIEVED SENIOR PROFILES]")
        lines.append(f"  {'#':<3} {'Student ID':<12} {'Role':<14} {'Outcome':<14} {'CGPA':<6} {'Sim':>6}")
        lines.append("  " + "-" * 60)

        for rank, (senior_idx, sim_score) in enumerate(zip(top5_df.itertuples(), top5_sims), 1):
            lines.append(
                f"  {rank:<3} {senior_idx.student_id:<12} "
                f"{senior_idx.target_role:<14} {senior_idx.outcome:<14} "
                f"{senior_idx.cgpa:<6.2f} {sim_score:>6.4f}"
            )

        # Missing skills (any skill present in all top-3 seniors but not in junior)
        lines.append("\n[MISSING SKILLS vs TOP-3 SENIORS]")
        top3_df = top5_df.head(3)
        missing_skills = []
        for col in SKILL_COLS:
            junior_has = int(query_row.get(col, 0))
            seniors_have = int(top3_df[col].mean() >= 0.67)  # ≥2/3 seniors have it
            if seniors_have and not junior_has:
                missing_skills.append(col.replace("_skill", "").replace("_", " ").title())
        if missing_skills:
            for skill in missing_skills:
                lines.append(f"  FAIL {skill}")
        else:
            lines.append("  OK No critical skill gaps detected vs top-3 seniors.")

        # Recommended path based on top seniors
        placed_top5 = top5_df[top5_df["outcome"] == "Placed"]
        if not placed_top5.empty:
            avg_cgpa  = placed_top5["cgpa"].mean()
            avg_proj  = placed_top5["num_projects"].mean()
            avg_cert  = placed_top5["num_certifications"].mean()
            avg_prep  = placed_top5["prep_duration_months"].mean()
            lines.append("\n[RECOMMENDED PATH]")
            lines.append(
                f"  Successful {query_row['target_role']} seniors averaged: "
                f"CGPA {avg_cgpa:.2f}, {avg_proj:.1f} projects, "
                f"{avg_cert:.1f} certifications, {avg_prep:.1f} months prep."
            )
            if missing_skills:
                lines.append(
                    f"  Focus on acquiring: {', '.join(missing_skills)} to close gaps."
                )
        lines.append("")

    output_text = "\n".join(lines)
    print(output_text)

    with open(QUALITATIVE_PATH, "w", encoding="utf-8") as f:
        f.write(output_text)
    print(f"\nQualitative example saved -> {QUALITATIVE_PATH}")


# ── Formatted comparison table ────────────────────────────────────────────────

def _print_comparison_table(
    baseline_metrics: Dict[str, float],
    model_metrics: Dict[str, float],
) -> None:
    """Print a neatly formatted side-by-side comparison table."""
    rows = [
        ("Precision@1",  "Precision@1"),
        ("Precision@3",  "Precision@3"),
        ("Precision@5",  "Precision@5"),
        ("Precision@10", "Precision@10"),
        ("Recall@5",     "Recall@5"),
        ("NDCG@5",       "NDCG@5"),
        ("MRR",          "MRR"),
    ]

    header  = f"{'Metric':<14} | {'Baseline':^10} | {'Proposed DL':^12}"
    divider = "-" * len(header)
    print("\n" + "=" * len(header))
    print("  EVALUATION RESULTS")
    print("=" * len(header))
    print(header)
    print(divider)
    for label, key in rows:
        b_val = baseline_metrics.get(key, float("nan"))
        m_val = model_metrics.get(key, float("nan"))
        print(f"{label:<14} |   {b_val:.4f}   |    {m_val:.4f}")
    print("=" * len(header) + "\n")


# ── Load / build model ────────────────────────────────────────────────────────

def load_or_build_model(
    encoder: StudentProfileEncoder,
    embedding_dim: int = 32,
) -> Tuple[ProfileEncoder, bool]:
    """
    Load the best checkpoint if available, otherwise return an untrained model.

    Returns
    -------
    (model, is_trained)
    """
    model = ProfileEncoder(input_dim=encoder.feature_dim, embedding_dim=embedding_dim)
    if os.path.exists(BEST_MODEL_PATH):
        checkpoint = torch.load(BEST_MODEL_PATH, map_location=DEVICE)
        # Strip TripletNet prefix if needed
        state = checkpoint.get("model_state_dict", checkpoint)
        new_state = {}
        for k, v in state.items():
            new_key = k.replace("encoder.", "", 1) if k.startswith("encoder.") else k
            new_state[new_key] = v
        model.load_state_dict(new_state)
        print(f"[evaluate] Loaded best model from {BEST_MODEL_PATH} "
              f"(epoch {checkpoint.get('epoch', '?')}, "
              f"val_loss {checkpoint.get('val_loss', float('nan')):.4f})")
        return model, True
    else:
        print("[evaluate] WARNING: best_model.pth not found - using untrained encoder weights.")
        return model, False


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # Load splits
    train_df = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
    val_df   = pd.read_csv(os.path.join(DATA_DIR, "val.csv"))
    test_df  = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))
    print(f"[evaluate] Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

    # Fit encoder on training data
    encoder = StudentProfileEncoder()
    encoder.fit(train_df)

    # Load / build model
    model, is_trained = load_or_build_model(encoder)

    k_values = [1, 3, 5, 10]

    print("\n[evaluate] Running baseline evaluation …")
    baseline_metrics = evaluate_baseline(test_df, train_df, encoder, k_values)

    print("[evaluate] Running DL model evaluation …")
    model_metrics = evaluate_model(model, test_df, train_df, encoder, k_values)

    # Print comparison table
    _print_comparison_table(baseline_metrics, model_metrics)

    # Save JSON results
    results = {
        "baseline":    baseline_metrics,
        "proposed_dl": model_metrics,
        "model_trained": is_trained,
    }
    with open(EVAL_RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[evaluate] Results saved -> {EVAL_RESULTS_PATH}")

    # Qualitative example
    print("\n[evaluate] Generating qualitative example …")
    show_qualitative_example(model, test_df, train_df, encoder, n=1)


if __name__ == "__main__":
    main()
