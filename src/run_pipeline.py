"""
run_pipeline.py
---------------
Master pipeline runner for the Deep Learning Career Profile Matching project.

Executes the full pipeline in order:
  1. Generate dataset (if CSV not present)
  2. Preprocessing - fit encoder, save train/val/test splits
  3. Baseline evaluation (Precision@5)
  4. Training (if best_model.pth not present)
  5. Full evaluation (baseline vs. proposed DL model)
  6. Visualization (t-SNE plots + heatmap)
  7. Final summary

Usage:
    python src/run_pipeline.py
"""

import json
import os
import sys
import time

# Ensure src/ is on the path when invoked from the project root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_DIR    = r"C:\Users\lokes\Desktop\4-2PROJECT\data"
MODELS_DIR  = r"C:\Users\lokes\Desktop\4-2PROJECT\models"
RESULTS_DIR = r"C:\Users\lokes\Desktop\4-2PROJECT\results"

PROFILES_CSV    = os.path.join(DATA_DIR,    "student_profiles.csv")
TRAIN_CSV       = os.path.join(DATA_DIR,    "train.csv")
VAL_CSV         = os.path.join(DATA_DIR,    "val.csv")
TEST_CSV        = os.path.join(DATA_DIR,    "test.csv")
BEST_MODEL_PATH = os.path.join(MODELS_DIR,  "best_model.pth")
EVAL_JSON_PATH  = os.path.join(RESULTS_DIR, "evaluation_results.json")


def _banner(title: str) -> None:
    width = 62
    print("\n" + "=" * width)
    print(f"  {title}")
    print("=" * width)


def _step_timer(label: str, fn, *args, **kwargs):
    """Run fn(*args, **kwargs), print elapsed time, return result."""
    t0 = time.time()
    result = fn(*args, **kwargs)
    elapsed = time.time() - t0
    print(f"  OK {label} completed in {elapsed:.1f}s")
    return result


# ── Step 1: Generate dataset ──────────────────────────────────────────────────

def step_generate_dataset() -> None:
    """Generate student_profiles.csv if it does not already exist."""
    if os.path.exists(PROFILES_CSV):
        import pandas as pd
        n = len(pd.read_csv(PROFILES_CSV))
        print(f"  Dataset already exists: {PROFILES_CSV}  ({n} profiles)")
        return

    from generate_dataset import generate_profiles, print_statistics
    os.makedirs(DATA_DIR, exist_ok=True)
    import pandas as pd

    df = generate_profiles()
    df.to_csv(PROFILES_CSV, index=False)
    print(f"  Dataset saved -> {PROFILES_CSV}  ({len(df)} profiles)")
    print_statistics(df)


# ── Step 2: Preprocessing ─────────────────────────────────────────────────────

def step_preprocessing():
    """Fit encoder and ensure train/val/test splits exist."""
    import pandas as pd
    from preprocessing import StudentProfileEncoder, split_dataset

    df = pd.read_csv(PROFILES_CSV)

    if all(os.path.exists(p) for p in [TRAIN_CSV, VAL_CSV, TEST_CSV]):
        train_df = pd.read_csv(TRAIN_CSV)
        val_df   = pd.read_csv(VAL_CSV)
        test_df  = pd.read_csv(TEST_CSV)
        print(f"  Splits already present - train:{len(train_df)} val:{len(val_df)} test:{len(test_df)}")
    else:
        train_df, val_df, test_df = split_dataset(df)

    encoder = StudentProfileEncoder()
    encoder.fit(train_df)
    print(f"  Encoder fitted - feature_dim: {encoder.feature_dim}")
    return encoder, train_df, val_df, test_df


# ── Step 3: Baseline evaluation ───────────────────────────────────────────────

def step_baseline(encoder, train_df, test_df) -> float:
    """Run cosine-similarity baseline, return mean Precision@5."""
    from baseline import evaluate_baseline as _eval
    p5 = _eval(test_df, train_df, encoder, k=5)
    print(f"  Baseline Precision@5 = {p5:.4f}")
    return p5


# ── Step 4: Training ──────────────────────────────────────────────────────────

def step_train() -> None:
    """Train the ProfileEncoder if no checkpoint exists."""
    if os.path.exists(BEST_MODEL_PATH):
        print(f"  Checkpoint found at {BEST_MODEL_PATH} - skipping training.")
        return
    print("  No checkpoint found. Starting training …")
    from train import train
    train()


# ── Step 5: Full evaluation ───────────────────────────────────────────────────

def step_evaluate() -> dict:
    """Run full baseline vs DL evaluation; return results dict."""
    import pandas as pd
    from preprocessing import StudentProfileEncoder
    from evaluate import (
        evaluate_baseline,
        evaluate_model,
        load_or_build_model,
        _print_comparison_table,
    )

    train_df = pd.read_csv(TRAIN_CSV)
    test_df  = pd.read_csv(TEST_CSV)

    encoder = StudentProfileEncoder()
    encoder.fit(train_df)

    model, is_trained = load_or_build_model(encoder)

    k_values = [1, 3, 5, 10]
    baseline_metrics = evaluate_baseline(test_df, train_df, encoder, k_values)
    model_metrics    = evaluate_model(model, test_df, train_df, encoder, k_values)

    _print_comparison_table(baseline_metrics, model_metrics)

    results = {
        "baseline":      baseline_metrics,
        "proposed_dl":   model_metrics,
        "model_trained": is_trained,
    }
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(EVAL_JSON_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  Results saved -> {EVAL_JSON_PATH}")
    return results


# ── Step 6: Visualisation ─────────────────────────────────────────────────────

def step_visualize() -> None:
    """Generate t-SNE plots and similarity heatmap."""
    from visualize import main as viz_main
    viz_main()


# ── Step 7: Final summary ─────────────────────────────────────────────────────

def step_summary(results: dict) -> None:
    """Print a concise summary of the final evaluation."""
    _banner("FINAL PIPELINE SUMMARY")

    b  = results.get("baseline",    {})
    dl = results.get("proposed_dl", {})

    metrics = ["Precision@1", "Precision@3", "Precision@5", "Precision@10",
               "Recall@5", "NDCG@5", "MRR"]

    w = 14
    print(f"\n  {'Metric':<{w}} {'Baseline':>10}  {'DL Model':>10}  {'Delta (DL-Base)':>12}")
    print("  " + "-" * 52)
    for m in metrics:
        bv  = b.get(m, float("nan"))
        dlv = dl.get(m, float("nan"))
        delta = dlv - bv
        sign  = "+" if delta >= 0 else ""
        print(f"  {m:<{w}} {bv:>10.4f}  {dlv:>10.4f}  {sign}{delta:>11.4f}")

    print("\n  Artefacts generated:")
    for path in [
        EVAL_JSON_PATH,
        os.path.join(RESULTS_DIR, "qualitative_example.txt"),
        os.path.join(RESULTS_DIR, "tsne_by_role.png"),
        os.path.join(RESULTS_DIR, "tsne_by_outcome.png"),
        os.path.join(RESULTS_DIR, "similarity_heatmap.png"),
    ]:
        status = "OK" if os.path.exists(path) else "FAIL"
        print(f"    {status}  {path}")
    print()


# ── Orchestrator ──────────────────────────────────────────────────────────────

def main() -> None:
    total_start = time.time()

    _banner("Deep Learning Career Profile Matching - Full Pipeline")

    # 1. Dataset
    _banner("Step 1: Dataset Generation")
    _step_timer("Dataset generation", step_generate_dataset)

    # 2. Preprocessing
    _banner("Step 2: Preprocessing")
    encoder, train_df, val_df, test_df = _step_timer("Preprocessing", step_preprocessing)

    # 3. Baseline
    _banner("Step 3: Baseline Evaluation")
    _step_timer("Baseline evaluation", step_baseline, encoder, train_df, test_df)

    # 4. Training
    _banner("Step 4: Model Training")
    _step_timer("Model training", step_train)

    # 5. Full evaluation
    _banner("Step 5: Full Evaluation (Baseline vs. DL)")
    results = _step_timer("Full evaluation", step_evaluate)

    # 6. Visualisation
    _banner("Step 6: Visualisation")
    _step_timer("Visualisation", step_visualize)

    # 7. Summary
    step_summary(results)

    total_elapsed = time.time() - total_start
    print(f"Pipeline completed in {total_elapsed:.1f}s\n")


if __name__ == "__main__":
    main()
