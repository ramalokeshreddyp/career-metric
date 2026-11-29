"""
statistical_tests.py
--------------------
Statistical significance tests for DeepCareerMatch (Review 3).

- Bootstrap CI (1000 iterations) for Precision@5 on dim=64 model
- Permutation test (1000 permutations) comparing baseline vs dim=64
- 95% CI for all metrics
- Saves results to results/statistical_tests.json
- Prints clear ASCII table with p-values and CIs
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
from evaluate import (
    precision_at_k, recall_at_k, ndcg_at_k, mrr,
    _cosine_similarity, _relevant_ids_for_query,
)

# ---- Paths ----
DATA_DIR    = r"C:\Users\lokes\Desktop\4-2PROJECT\data"
MODELS_DIR  = r"C:\Users\lokes\Desktop\4-2PROJECT\models"
RESULTS_DIR = r"C:\Users\lokes\Desktop\4-2PROJECT\results"

MODEL_PATH  = os.path.join(MODELS_DIR,  "best_model_dim64.pth")
OUTPUT_PATH = os.path.join(RESULTS_DIR, "statistical_tests.json")

DEVICE  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_BOOT  = 1000
N_PERM  = 1000
SEED    = 42
rng     = np.random.default_rng(SEED)


def load_model(path, encoder, embedding_dim=64):
    model = ProfileEncoder(input_dim=encoder.feature_dim, embedding_dim=embedding_dim)
    checkpoint = torch.load(path, map_location=DEVICE)
    state = checkpoint.get("model_state_dict", checkpoint)
    new_state = {}
    for k, v in state.items():
        new_key = k.replace("encoder.", "", 1) if k.startswith("encoder.") else k
        new_state[new_key] = v
    model.load_state_dict(new_state)
    model.eval()
    model.to(DEVICE)
    return model


def per_query_metrics(model, test_df, train_df, encoder, k=5):
    """
    Return per-query arrays for P@k, R@k, NDCG@k, MRR for the neural model.
    Also returns baseline per-query arrays.
    """
    # Build corpus embeddings
    train_vecs = encoder.transform(train_df)
    with torch.no_grad():
        train_tensor  = torch.tensor(train_vecs, dtype=torch.float32).to(DEVICE)
        corpus_embeds = model(train_tensor).cpu().numpy()
    train_ids = train_df["student_id"].tolist()

    model_prec, model_rec, model_ndcg, model_mrr = [], [], [], []
    base_prec,  base_rec,  base_ndcg,  base_mrr  = [], [], [], []

    for _, query_row in test_df.iterrows():
        query_vec = encoder.transform(pd.DataFrame([query_row]))[0]
        relevant  = _relevant_ids_for_query(query_row, train_df)

        # -- Model --
        with torch.no_grad():
            q_t   = torch.tensor(query_vec, dtype=torch.float32).unsqueeze(0).to(DEVICE)
            q_emb = model(q_t).cpu().numpy()[0]
        sims_model  = _cosine_similarity(q_emb, corpus_embeds)
        ranked_model = [train_ids[i] for i in np.argsort(sims_model)[::-1][:k]]

        model_prec.append(precision_at_k(ranked_model, relevant, k))
        model_rec.append(recall_at_k(ranked_model, relevant, k))
        model_ndcg.append(ndcg_at_k(ranked_model, relevant, k))
        model_mrr.append(mrr(ranked_model, relevant))

        # -- Baseline (cosine on raw features) --
        sims_base   = _cosine_similarity(query_vec, train_vecs)
        ranked_base = [train_ids[i] for i in np.argsort(sims_base)[::-1][:k]]

        base_prec.append(precision_at_k(ranked_base, relevant, k))
        base_rec.append(recall_at_k(ranked_base, relevant, k))
        base_ndcg.append(ndcg_at_k(ranked_base, relevant, k))
        base_mrr.append(mrr(ranked_base, relevant))

    return (
        np.array(model_prec), np.array(model_rec),
        np.array(model_ndcg), np.array(model_mrr),
        np.array(base_prec),  np.array(base_rec),
        np.array(base_ndcg),  np.array(base_mrr),
    )


def bootstrap_ci(arr, n_boot=N_BOOT, ci=0.95, seed=SEED):
    """Bootstrap confidence interval for the mean."""
    rng_local = np.random.default_rng(seed)
    boot_means = []
    n = len(arr)
    for _ in range(n_boot):
        sample = rng_local.choice(arr, size=n, replace=True)
        boot_means.append(np.mean(sample))
    boot_means = np.array(boot_means)
    alpha = (1.0 - ci) / 2.0
    lo = np.percentile(boot_means, 100 * alpha)
    hi = np.percentile(boot_means, 100 * (1.0 - alpha))
    return float(lo), float(hi)


def permutation_test(arr_model, arr_base, n_perm=N_PERM, seed=SEED):
    """
    One-sided permutation test: H0: model mean <= baseline mean.
    p-value = proportion of permutations where permuted diff >= observed diff.
    """
    rng_local = np.random.default_rng(seed)
    obs_diff = np.mean(arr_model) - np.mean(arr_base)
    combined = np.concatenate([arr_model, arr_base])
    n_m = len(arr_model)
    count = 0
    for _ in range(n_perm):
        rng_local.shuffle(combined)
        perm_diff = np.mean(combined[:n_m]) - np.mean(combined[n_m:])
        if perm_diff >= obs_diff:
            count += 1
    return float(count / n_perm), float(obs_diff)


def print_results_table(results):
    metrics = ["Precision@5", "Recall@5", "NDCG@5", "MRR"]
    col_w = 14
    hdr = (
        f"{'Metric':<{col_w}} | {'Model Mean':>10} | {'Base Mean':>10} |"
        f" {'95% CI Lo':>10} | {'95% CI Hi':>10} | {'p-value':>8} | {'Delta':>8}"
    )
    div = "-" * len(hdr)
    print()
    print("=" * len(hdr))
    print("  STATISTICAL SIGNIFICANCE RESULTS (Bootstrap + Permutation Test)")
    print("=" * len(hdr))
    print(hdr)
    print(div)

    for m in metrics:
        r = results[m]
        print(
            f"{m:<{col_w}} | {r['model_mean']:>10.4f} | {r['base_mean']:>10.4f} |"
            f" {r['ci_lo']:>10.4f} | {r['ci_hi']:>10.4f} | {r['p_value']:>8.4f} | {r['delta']:>8.4f}"
        )
    print("=" * len(hdr))

    # Also print bootstrap CI for Precision@5 prominently
    r5 = results["Precision@5"]
    print()
    print(f"Bootstrap CI (95%) for Precision@5 (dim=64 model):")
    print(f"  Mean = {r5['model_mean']:.4f}, CI = [{r5['ci_lo']:.4f}, {r5['ci_hi']:.4f}]")
    print(f"  Permutation test p-value vs baseline: {r5['p_value']:.4f}")
    sig = "SIGNIFICANT (p < 0.05)" if r5["p_value"] < 0.05 else "NOT SIGNIFICANT (p >= 0.05)"
    print(f"  Result: {sig}")
    print()


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    train_df = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
    test_df  = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))
    print(f"Data loaded: train={len(train_df)}, test={len(test_df)}")

    encoder = StudentProfileEncoder()
    encoder.fit(train_df)

    model = load_model(MODEL_PATH, encoder, embedding_dim=64)
    print(f"Model loaded from {MODEL_PATH}")

    print(f"\nComputing per-query metrics for {len(test_df)} test profiles ...")
    (
        m_prec, m_rec, m_ndcg, m_mrr,
        b_prec, b_rec, b_ndcg, b_mrr,
    ) = per_query_metrics(model, test_df, train_df, encoder, k=5)

    print(f"Running {N_BOOT} bootstrap iterations and {N_PERM} permutations ...")

    results = {}
    for name, m_arr, b_arr in [
        ("Precision@5", m_prec, b_prec),
        ("Recall@5",    m_rec,  b_rec),
        ("NDCG@5",      m_ndcg, b_ndcg),
        ("MRR",         m_mrr,  b_mrr),
    ]:
        ci_lo, ci_hi = bootstrap_ci(m_arr)
        p_val, delta = permutation_test(m_arr, b_arr)
        results[name] = {
            "model_mean": float(np.mean(m_arr)),
            "base_mean":  float(np.mean(b_arr)),
            "ci_lo":      ci_lo,
            "ci_hi":      ci_hi,
            "p_value":    p_val,
            "delta":      delta,
        }
        print(f"  {name}: model={np.mean(m_arr):.4f}, base={np.mean(b_arr):.4f}, p={p_val:.4f}")

    print_results_table(results)

    with open(OUTPUT_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Statistical test results saved -> {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
