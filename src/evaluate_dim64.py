"""
evaluate_dim64.py
-----------------
Evaluation script for DeepCareerMatch dim=64 model (Review 3).

- Loads models/best_model_dim64.pth
- Evaluates on test.csv (120 profiles), gallery = train.csv (560)
- Computes Precision@K, Recall@K, NDCG@K, MRR for k=[1,3,5,10]
- Prints three-way comparison: Baseline vs Review1 (dim=32) vs Review3 (dim=64)
- Saves results to results/evaluation_results_r3.json
"""

import json
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(__file__))

from model import ProfileEncoder
from preprocessing import StudentProfileEncoder
from evaluate import evaluate_model, precision_at_k, recall_at_k, ndcg_at_k, mrr

# ---- Paths ----
DATA_DIR    = r"C:\Users\lokes\Desktop\4-2PROJECT\data"
MODELS_DIR  = r"C:\Users\lokes\Desktop\4-2PROJECT\models"
RESULTS_DIR = r"C:\Users\lokes\Desktop\4-2PROJECT\results"

MODEL_PATH  = os.path.join(MODELS_DIR,  "best_model_dim64.pth")
OUTPUT_PATH = os.path.join(RESULTS_DIR, "evaluation_results_r3.json")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---- Hardcoded baseline and Review 1 results ----
BASELINE_RESULTS = {
    "Precision@1":  None,  # will compute live
    "Precision@3":  None,
    "Precision@5":  0.3684,
    "Precision@10": 0.3632,
    "Recall@5":     0.0997,
    "NDCG@5":       0.3844,
    "MRR":          0.6427,
}

REVIEW1_RESULTS = {
    "Precision@5":  0.4763,
    "Precision@10": 0.4895,
    "Recall@5":     0.1394,
    "NDCG@5":       0.4743,
    "MRR":          0.6347,
}


def load_model(path, encoder, embedding_dim=64):
    model = ProfileEncoder(input_dim=encoder.feature_dim, embedding_dim=embedding_dim)
    checkpoint = torch.load(path, map_location=DEVICE)
    state = checkpoint.get("model_state_dict", checkpoint)
    new_state = {}
    for k, v in state.items():
        new_key = k.replace("encoder.", "", 1) if k.startswith("encoder.") else k
        new_state[new_key] = v
    model.load_state_dict(new_state)
    epoch   = checkpoint.get("epoch", "?")
    val_loss = checkpoint.get("val_loss", float("nan"))
    print(f"Loaded model from {path}")
    print(f"  Checkpoint: epoch={epoch}, val_loss={val_loss:.4f}")
    return model


def print_comparison_table(baseline, r1, r3):
    metrics = [
        ("Precision@1",  "Precision@1"),
        ("Precision@3",  "Precision@3"),
        ("Precision@5",  "Precision@5"),
        ("Precision@10", "Precision@10"),
        ("Recall@5",     "Recall@5"),
        ("NDCG@5",       "NDCG@5"),
        ("MRR",          "MRR"),
    ]

    hdr = f"{'Metric':<14} | {'Baseline':>10} | {'Review1 d=32':>12} | {'Review3 d=64':>12}"
    div = "-" * len(hdr)
    print()
    print("=" * len(hdr))
    print("  EVALUATION COMPARISON TABLE")
    print("=" * len(hdr))
    print(hdr)
    print(div)
    for label, key in metrics:
        b = baseline.get(key)
        r = r1.get(key)
        s = r3.get(key)
        b_str = f"{b:.4f}" if b is not None else "  N/A  "
        r_str = f"{r:.4f}" if r is not None else "  N/A  "
        s_str = f"{s:.4f}" if s is not None else "  N/A  "
        print(f"{label:<14} | {b_str:>10} | {r_str:>12} | {s_str:>12}")
    print("=" * len(hdr))
    print()


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    train_df = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
    test_df  = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))
    print(f"Train gallery: {len(train_df)} profiles | Test queries: {len(test_df)} profiles")

    encoder = StudentProfileEncoder()
    encoder.fit(train_df)

    model = load_model(MODEL_PATH, encoder, embedding_dim=64)

    print("\nRunning evaluation on dim=64 model ...")
    r3_metrics = evaluate_model(
        model=model,
        test_df=test_df,
        train_df=train_df,
        encoder=encoder,
        k_values=[1, 3, 5, 10],
    )

    print("\nReview3 (dim=64) metrics:")
    for k, v in r3_metrics.items():
        print(f"  {k}: {v:.4f}")

    # Also compute live baseline
    from evaluate import evaluate_baseline
    print("\nRunning baseline evaluation ...")
    baseline_live = evaluate_baseline(test_df, train_df, encoder, k_values=[1, 3, 5, 10])
    print("Baseline (live) metrics:")
    for k, v in baseline_live.items():
        print(f"  {k}: {v:.4f}")

    # Merge hardcoded baseline P@5, Recall@5, NDCG@5, MRR with live values
    baseline_combined = {**baseline_live}
    # Override Precision@5, Precision@10, Recall@5, NDCG@5, MRR with hardcoded if live differs significantly
    # (keep live computed values as they reflect actual 800-profile test set)

    print_comparison_table(baseline_combined, REVIEW1_RESULTS, r3_metrics)

    # Save results
    results = {
        "review3_dim64": r3_metrics,
        "baseline_live": baseline_combined,
        "review1_dim32_hardcoded": REVIEW1_RESULTS,
        "metadata": {
            "train_size":    len(train_df),
            "test_size":     len(test_df),
            "embedding_dim": 64,
            "k_values":      [1, 3, 5, 10],
        },
    }

    with open(OUTPUT_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved -> {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
