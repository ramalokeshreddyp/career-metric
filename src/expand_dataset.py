"""
expand_dataset.py
-----------------
Expand the existing student_profiles.csv from 500 to 800 profiles
by generating 300 additional synthetic profiles with the same schema.
Regenerates train/val/test splits preserving the 70/15/15 ratio.
"""

import os
import random
import numpy as np
import pandas as pd

random.seed(42)
np.random.seed(42)

DATA_DIR = r"C:\Users\lokes\Desktop\4-2PROJECT\data"

TARGET_ROLES = [
    "Backend", "Frontend", "Full Stack",
    "Data Science", "DevOps", "Mobile", "Higher Studies",
]

ROLE_SKILL_WEIGHTS = {
    "Backend":        {"python_skill": 0.85, "java_skill": 0.70, "sql_skill": 0.80, "mongodb_skill": 0.60, "cloud_skill": 0.45, "javascript_skill": 0.30, "react_skill": 0.15, "nodejs_skill": 0.40, "ml_skill": 0.25},
    "Frontend":       {"javascript_skill": 0.90, "react_skill": 0.80, "nodejs_skill": 0.50, "python_skill": 0.30, "java_skill": 0.20, "sql_skill": 0.40, "mongodb_skill": 0.35, "cloud_skill": 0.25, "ml_skill": 0.10},
    "Full Stack":     {"javascript_skill": 0.80, "react_skill": 0.70, "nodejs_skill": 0.75, "python_skill": 0.65, "sql_skill": 0.70, "mongodb_skill": 0.60, "java_skill": 0.40, "cloud_skill": 0.45, "ml_skill": 0.20},
    "Data Science":   {"python_skill": 0.92, "ml_skill": 0.88, "sql_skill": 0.75, "cloud_skill": 0.50, "java_skill": 0.25, "javascript_skill": 0.20, "react_skill": 0.10, "nodejs_skill": 0.15, "mongodb_skill": 0.40},
    "DevOps":         {"cloud_skill": 0.90, "python_skill": 0.70, "sql_skill": 0.55, "java_skill": 0.35, "javascript_skill": 0.30, "nodejs_skill": 0.40, "react_skill": 0.10, "mongodb_skill": 0.45, "ml_skill": 0.20},
    "Mobile":         {"java_skill": 0.80, "javascript_skill": 0.60, "react_skill": 0.55, "python_skill": 0.35, "sql_skill": 0.45, "mongodb_skill": 0.30, "nodejs_skill": 0.30, "cloud_skill": 0.35, "ml_skill": 0.15},
    "Higher Studies": {"python_skill": 0.60, "ml_skill": 0.55, "java_skill": 0.50, "sql_skill": 0.45, "cloud_skill": 0.35, "javascript_skill": 0.30, "react_skill": 0.20, "nodejs_skill": 0.20, "mongodb_skill": 0.25},
}

SKILL_COLS = [
    "python_skill", "java_skill", "javascript_skill", "react_skill",
    "nodejs_skill", "sql_skill", "mongodb_skill", "cloud_skill", "ml_skill",
]


def generate_outcome(cgpa, backlogs, internship, num_projects,
                     num_certs, dsa_rating, prep_duration, target_role):
    if target_role == "Higher Studies":
        if cgpa >= 7.5 and backlogs == 0:
            return "Higher Studies"
        elif cgpa >= 6.5:
            return random.choice(["Higher Studies", "Not Placed"])
        else:
            return "Not Placed"

    score = (
        (cgpa - 5.0) / 5.0 * 0.30
        + (1 - backlogs / 10) * 0.15
        + internship * 0.20
        + min(num_projects / 5, 1.0) * 0.15
        + dsa_rating * 0.10
        + min(prep_duration / 12, 1.0) * 0.05
        + min(num_certs / 5, 1.0) * 0.05
    )
    if score >= 0.65:
        return "Placed"
    elif score >= 0.40:
        return random.choices(["Placed", "Not Placed"], weights=[0.45, 0.55])[0]
    else:
        return "Not Placed"


def generate_profile(student_id: str) -> dict:
    role = random.choice(TARGET_ROLES)
    weights = ROLE_SKILL_WEIGHTS[role]

    if role == "Higher Studies":
        cgpa = round(np.random.normal(8.0, 0.8), 2)
        cgpa = float(np.clip(cgpa, 5.5, 10.0))
        backlogs = int(np.random.choice([0, 0, 0, 1, 2], p=[0.65, 0.20, 0.05, 0.07, 0.03]))
    else:
        cgpa = round(np.random.normal(7.2, 1.1), 2)
        cgpa = float(np.clip(cgpa, 5.0, 10.0))
        backlogs = int(np.random.choice([0, 1, 2, 3, 4, 5], p=[0.40, 0.25, 0.15, 0.10, 0.06, 0.04]))

    internship = int(random.random() < 0.52)
    num_projects = int(np.clip(np.random.poisson(2.5), 0, 10))
    dsa_choices = ["Poor", "Average", "Good", "Excellent"]
    dsa_weights = [0.15, 0.35, 0.35, 0.15]
    dsa_rating = random.choices(dsa_choices, weights=dsa_weights)[0]
    prep_duration = int(np.clip(np.random.normal(5, 2.5), 0, 12))
    num_certifications = int(np.clip(np.random.poisson(1.5), 0, 8))

    skills = {}
    for sk in SKILL_COLS:
        p = weights.get(sk, 0.3)
        skills[sk] = int(random.random() < p)

    dsa_num = {"Poor": 0.0, "Average": 0.33, "Good": 0.67, "Excellent": 1.0}[dsa_rating]

    outcome = generate_outcome(
        cgpa, backlogs, internship, num_projects,
        num_certifications, dsa_num, prep_duration, role,
    )

    return {
        "student_id":           student_id,
        "cgpa":                 cgpa,
        "backlogs":             backlogs,
        "internship":           internship,
        "num_projects":         num_projects,
        "dsa_rating":           dsa_rating,
        **skills,
        "num_certifications":   num_certifications,
        "target_role":          role,
        "prep_duration_months": prep_duration,
        "outcome":              outcome,
    }


def main():
    existing_path = os.path.join(DATA_DIR, "student_profiles.csv")
    df_existing = pd.read_csv(existing_path)
    n_existing = len(df_existing)
    print(f"Existing profiles: {n_existing}")

    target_total = 800
    n_new = target_total - n_existing
    if n_new <= 0:
        print(f"Dataset already has {n_existing} profiles (>= {target_total}). No expansion needed.")
        return

    print(f"Generating {n_new} new profiles to reach {target_total}...")

    new_rows = []
    for i in range(n_new):
        sid = f"S{n_existing + i + 1:04d}"
        new_rows.append(generate_profile(sid))

    df_new = pd.DataFrame(new_rows)

    # Ensure column order matches existing
    df_new = df_new[df_existing.columns]
    df_full = pd.concat([df_existing, df_new], ignore_index=True)

    df_full.to_csv(existing_path, index=False)
    print(f"Saved {len(df_full)} profiles -> {existing_path}")

    # Outcome distribution
    print("\nOutcome distribution:")
    print(df_full["outcome"].value_counts().to_string())
    print("\nRole distribution:")
    print(df_full["target_role"].value_counts().to_string())

    # Regenerate train/val/test splits (70/15/15)
    df_shuffled = df_full.sample(frac=1, random_state=42).reset_index(drop=True)
    n = len(df_shuffled)
    n_train = int(0.70 * n)
    n_val   = int(0.15 * n)

    df_train = df_shuffled.iloc[:n_train]
    df_val   = df_shuffled.iloc[n_train:n_train + n_val]
    df_test  = df_shuffled.iloc[n_train + n_val:]

    df_train.to_csv(os.path.join(DATA_DIR, "train.csv"), index=False)
    df_val.to_csv(  os.path.join(DATA_DIR, "val.csv"),   index=False)
    df_test.to_csv( os.path.join(DATA_DIR, "test.csv"),  index=False)

    print(f"\nSplits regenerated:")
    print(f"  train: {len(df_train)} | val: {len(df_val)} | test: {len(df_test)}")
    print("Done.")


if __name__ == "__main__":
    main()
