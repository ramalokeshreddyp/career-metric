"""
generate_dataset.py
-------------------
Generates a synthetic dataset of 500 student career profiles with realistic,
feature-correlated outcomes for the Deep Learning Career Profile Matching project.

Usage:
    python src/generate_dataset.py
"""

import os
import random
import numpy as np
import pandas as pd

# ── Reproducibility ─────────────────────────────────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# ── Constants ────────────────────────────────────────────────────────────────
NUM_PROFILES: int = 500
OUTPUT_DIR: str = r"C:\Users\lokes\Desktop\4-2PROJECT\data"
OUTPUT_FILE: str = os.path.join(OUTPUT_DIR, "student_profiles.csv")

TARGET_ROLES = [
    "Backend", "Frontend", "Full Stack",
    "Data Science", "DevOps", "Mobile", "Higher Studies"
]

OUTCOMES = ["Placed", "Not Placed", "Higher Studies"]


def _cgpa_distribution(n: int) -> np.ndarray:
    """Return CGPA values with a realistic distribution peaking around 7–8.5."""
    # Mixture of two normals to get a realistic skewed bell
    low_performers = np.random.normal(loc=6.5, scale=0.6, size=int(n * 0.25))
    high_performers = np.random.normal(loc=8.0, scale=0.7, size=n - int(n * 0.25))
    combined = np.concatenate([low_performers, high_performers])
    np.random.shuffle(combined)
    return np.clip(combined, 5.0, 10.0).round(2)


def _generate_backlogs(cgpa: float) -> int:
    """Lower CGPA -> higher probability of backlogs."""
    if cgpa >= 8.5:
        weights = [0.92, 0.05, 0.02, 0.005, 0.004, 0.001]
    elif cgpa >= 7.0:
        weights = [0.75, 0.12, 0.07, 0.04, 0.01, 0.01]
    else:
        weights = [0.50, 0.20, 0.15, 0.10, 0.03, 0.02]
    return random.choices(range(6), weights=weights)[0]


def _generate_dsa_rating(cgpa: float) -> int:
    """DSA rating (0=poor … 3=excellent) correlated with CGPA."""
    if cgpa >= 8.5:
        weights = [0.05, 0.15, 0.40, 0.40]
    elif cgpa >= 7.0:
        weights = [0.15, 0.30, 0.35, 0.20]
    else:
        weights = [0.40, 0.35, 0.15, 0.10]
    return random.choices([0, 1, 2, 3], weights=weights)[0]


def _determine_outcome(
    cgpa: float,
    backlogs: int,
    internship: int,
    dsa_rating: int,
    num_projects: int,
    target_role: str,
) -> str:
    """
    Assign placement outcome with realistic feature correlations:
    - target_role == 'Higher Studies' -> 80 % chance of 'Higher Studies' outcome
    - Strong profile                   -> mostly 'Placed'
    - Weak profile                     -> mostly 'Not Placed'
    """
    # Higher Studies intent
    if target_role == "Higher Studies":
        if random.random() < 0.80:
            return "Higher Studies"

    # Compute a simple placement score [0, 10]
    score: float = 0.0
    score += min((cgpa - 5.0) / 5.0, 1.0) * 3.5          # CGPA contribution (max 3.5)
    score += internship * 2.0                               # Internship boost
    score += (dsa_rating / 3.0) * 2.0                      # DSA rating (max 2.0)
    score += min(num_projects / 5.0, 1.0) * 1.5            # Projects (max 1.5)
    score -= min(backlogs / 5.0, 1.0) * 1.5                # Backlog penalty

    # Map score -> outcome probabilities
    if score >= 7.0:
        weights = [0.85, 0.10, 0.05]
    elif score >= 5.0:
        weights = [0.55, 0.35, 0.10]
    elif score >= 3.0:
        weights = [0.25, 0.65, 0.10]
    else:
        weights = [0.10, 0.82, 0.08]

    return random.choices(OUTCOMES, weights=weights)[0]


def generate_profiles(n: int = NUM_PROFILES) -> pd.DataFrame:
    """
    Generate ``n`` synthetic student career profiles.

    Parameters
    ----------
    n : int
        Number of profiles to generate (default 500).

    Returns
    -------
    pd.DataFrame
        DataFrame with one row per student and all required feature columns.
    """
    cgpa_values = _cgpa_distribution(n)
    records = []

    for i in range(n):
        student_id = f"S{i + 1:03d}"
        cgpa = float(cgpa_values[i])
        backlogs = _generate_backlogs(cgpa)
        internship = int(random.random() < 0.60)
        num_projects = random.choices(range(6), weights=[0.05, 0.15, 0.30, 0.25, 0.15, 0.10])[0]
        dsa_rating = _generate_dsa_rating(cgpa)

        # Language / framework skills (correlated with target role)
        target_role = random.choice(TARGET_ROLES)

        python_skill = int(random.random() < (0.85 if target_role in ("Data Science", "Backend", "DevOps") else 0.50))
        java_skill = int(random.random() < (0.70 if target_role == "Backend" else 0.35))
        javascript_skill = int(random.random() < (0.85 if target_role in ("Frontend", "Full Stack") else 0.40))
        react_skill = int(random.random() < (0.80 if target_role in ("Frontend", "Full Stack") else 0.25))
        nodejs_skill = int(random.random() < (0.75 if target_role in ("Backend", "Full Stack") else 0.25))
        sql_skill = int(random.random() < (0.80 if target_role in ("Backend", "Full Stack", "Data Science") else 0.45))
        mongodb_skill = int(random.random() < (0.65 if target_role in ("Backend", "Full Stack") else 0.30))
        cloud_skill = int(random.random() < (0.75 if target_role == "DevOps" else 0.30))
        ml_skill = int(random.random() < (0.85 if target_role == "Data Science" else 0.20))

        num_certifications = random.choices(range(6), weights=[0.20, 0.30, 0.25, 0.15, 0.07, 0.03])[0]
        prep_duration_months = random.choices(range(13), weights=[0.05, 0.07, 0.10, 0.12, 0.14, 0.14, 0.12, 0.10, 0.07, 0.04, 0.02, 0.02, 0.01])[0]

        outcome = _determine_outcome(cgpa, backlogs, internship, dsa_rating, num_projects, target_role)

        records.append({
            "student_id": student_id,
            "cgpa": cgpa,
            "backlogs": backlogs,
            "internship": internship,
            "num_projects": num_projects,
            "dsa_rating": dsa_rating,
            "python_skill": python_skill,
            "java_skill": java_skill,
            "javascript_skill": javascript_skill,
            "react_skill": react_skill,
            "nodejs_skill": nodejs_skill,
            "sql_skill": sql_skill,
            "mongodb_skill": mongodb_skill,
            "cloud_skill": cloud_skill,
            "ml_skill": ml_skill,
            "num_certifications": num_certifications,
            "target_role": target_role,
            "prep_duration_months": prep_duration_months,
            "outcome": outcome,
        })

    return pd.DataFrame(records)


def print_statistics(df: pd.DataFrame) -> None:
    """Print summary statistics for the generated dataset."""
    print("\n" + "=" * 60)
    print("  DATASET STATISTICS")
    print("=" * 60)
    print(f"  Total profiles      : {len(df)}")
    print(f"\n  CGPA  - mean: {df['cgpa'].mean():.2f} | std: {df['cgpa'].std():.2f} "
          f"| min: {df['cgpa'].min():.2f} | max: {df['cgpa'].max():.2f}")
    print(f"  Backlogs (0)        : {(df['backlogs'] == 0).sum()} "
          f"({(df['backlogs'] == 0).mean() * 100:.1f} %)")
    print(f"  With internship     : {df['internship'].sum()} "
          f"({df['internship'].mean() * 100:.1f} %)")

    print("\n  Outcome Distribution:")
    outcome_counts = df["outcome"].value_counts()
    for outcome, cnt in outcome_counts.items():
        print(f"    {outcome:<15}: {cnt:>4}  ({cnt / len(df) * 100:.1f} %)")

    print("\n  Target Role Distribution:")
    role_counts = df["target_role"].value_counts()
    for role, cnt in role_counts.items():
        print(f"    {role:<15}: {cnt:>4}  ({cnt / len(df) * 100:.1f} %)")

    print("\n  DSA Rating Distribution:")
    labels = {0: "Poor", 1: "Average", 2: "Good", 3: "Excellent"}
    dsa_counts = df["dsa_rating"].value_counts().sort_index()
    for rating, cnt in dsa_counts.items():
        print(f"    {labels[rating]:<10}: {cnt:>4}  ({cnt / len(df) * 100:.1f} %)")

    print("=" * 60 + "\n")


def main() -> None:
    """Entry point: generate dataset and save to CSV."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Generating synthetic student career profiles …")
    df = generate_profiles(NUM_PROFILES)

    df.to_csv(OUTPUT_FILE, index=False)
    print(f"Dataset saved  ->  {OUTPUT_FILE}")

    print_statistics(df)


if __name__ == "__main__":
    main()
