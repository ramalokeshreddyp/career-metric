"""
recommend.py
------------
Recommendation engine for the Deep Learning Career Profile Matching project.

Given a junior student's profile dictionary, retrieves the most similar senior
profiles from the training corpus (via the trained ProfileEncoder embeddings)
and produces actionable career guidance.

Exports:
    get_recommendations(junior_profile_dict, model, train_df, encoder, top_k=5) -> dict
    format_recommendation_output(rec_dict) -> str

Usage:
    python src/recommend.py                  # demo with a sample junior profile
"""

import os
import sys
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

# Ensure src/ is on the path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model import ProfileEncoder
from preprocessing import StudentProfileEncoder, TARGET_ROLES, BINARY_COLS

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_DIR   = r"C:\Users\lokes\Desktop\4-2PROJECT\data"
MODELS_DIR = r"C:\Users\lokes\Desktop\4-2PROJECT\models"

BEST_MODEL_PATH = os.path.join(MODELS_DIR, "best_model.pth")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Human-readable skill names
SKILL_DISPLAY = {
    "internship":        "Internship Experience",
    "python_skill":      "Python",
    "java_skill":        "Java",
    "javascript_skill":  "JavaScript",
    "react_skill":       "React",
    "nodejs_skill":      "Node.js",
    "sql_skill":         "SQL",
    "mongodb_skill":     "MongoDB",
    "cloud_skill":       "Cloud / DevOps",
    "ml_skill":          "Machine Learning",
}


# ── Default profile template ──────────────────────────────────────────────────

_DEFAULTS: Dict[str, Any] = {
    "student_id":          "JUNIOR_001",
    "cgpa":                7.0,
    "backlogs":            0,
    "internship":          0,
    "num_projects":        2,
    "dsa_rating":          1,
    "python_skill":        0,
    "java_skill":          0,
    "javascript_skill":    0,
    "react_skill":         0,
    "nodejs_skill":        0,
    "sql_skill":           0,
    "mongodb_skill":       0,
    "cloud_skill":         0,
    "ml_skill":            0,
    "num_certifications":  1,
    "target_role":         "Data Science",
    "prep_duration_months": 3,
    "outcome":             "Unknown",   # irrelevant for a junior query
}


def _build_junior_row(junior_dict: Dict[str, Any]) -> pd.DataFrame:
    """
    Merge user-supplied fields with defaults to create a complete profile row.

    Parameters
    ----------
    junior_dict : dict
        Partial or complete profile dictionary.

    Returns
    -------
    pd.DataFrame
        Single-row DataFrame compatible with StudentProfileEncoder.transform().
    """
    row = {**_DEFAULTS, **junior_dict}
    return pd.DataFrame([row])


def _cosine_similarity(query: np.ndarray, corpus: np.ndarray) -> np.ndarray:
    """Cosine similarity of a single query against all corpus rows."""
    q_norm = query / (np.linalg.norm(query) + 1e-10)
    c_norms = corpus / (np.linalg.norm(corpus, axis=1, keepdims=True) + 1e-10)
    return c_norms @ q_norm


def _detect_missing_skills(
    junior_row: pd.Series,
    top_seniors_df: pd.DataFrame,
    threshold: float = 0.60,
) -> List[str]:
    """
    Return a list of skill names that the junior lacks but ≥ ``threshold``
    fraction of the top seniors possess.

    Parameters
    ----------
    junior_row : pd.Series
    top_seniors_df : pd.DataFrame
    threshold : float
        Fraction of seniors that must have the skill for it to count as missing.

    Returns
    -------
    list of human-readable skill names
    """
    missing = []
    skill_cols = list(SKILL_DISPLAY.keys())
    for col in skill_cols:
        junior_has = int(junior_row.get(col, 0))
        seniors_have = float(top_seniors_df[col].mean()) if col in top_seniors_df.columns else 0.0
        if seniors_have >= threshold and not junior_has:
            missing.append(SKILL_DISPLAY[col])
    return missing


def _build_recommended_path(
    junior_row: pd.Series,
    top_matches_df: pd.DataFrame,
    missing_skills: List[str],
) -> str:
    """
    Synthesise a short paragraph of career advice based on matched seniors.

    Parameters
    ----------
    junior_row : pd.Series
    top_matches_df : pd.DataFrame
        The top-K matched seniors (with a 'similarity' column).
    missing_skills : list of str

    Returns
    -------
    str
        Actionable career recommendation string.
    """
    role = junior_row.get("target_role", "your target role")
    placed_df = top_matches_df[top_matches_df["outcome"] == "Placed"]

    lines = []

    if placed_df.empty:
        lines.append(
            f"None of the top matched seniors for '{role}' are placed yet. "
            "Consider strengthening your profile before applying."
        )
    else:
        avg_cgpa = placed_df["cgpa"].mean()
        avg_proj = placed_df["num_projects"].mean()
        avg_cert = placed_df["num_certifications"].mean()
        avg_prep = placed_df["prep_duration_months"].mean()
        internship_rate = placed_df["internship"].mean() * 100

        lines.append(
            f"Placed '{role}' seniors in your peer group averaged "
            f"CGPA {avg_cgpa:.2f}, {avg_proj:.1f} projects, "
            f"{avg_cert:.1f} certifications, and {avg_prep:.1f} months of preparation. "
            f"{internship_rate:.0f}% had internship experience."
        )

    if missing_skills:
        lines.append(
            f"To improve your match quality, consider acquiring: "
            f"{', '.join(missing_skills)}."
        )

    # Extra tips based on profile
    cgpa = float(junior_row.get("cgpa", 0.0))
    if cgpa < 7.0:
        lines.append(
            "Your CGPA is below the typical cutoff (7.0) for many recruiters - "
            "focus on projects and certifications to compensate."
        )
    if not int(junior_row.get("internship", 0)):
        lines.append(
            "Securing an internship - even a short one - significantly boosts "
            "placement chances based on historical peer data."
        )

    return " ".join(lines)


# ── Core API ──────────────────────────────────────────────────────────────────

def get_recommendations(
    junior_profile_dict: Dict[str, Any],
    model: ProfileEncoder,
    train_df: pd.DataFrame,
    encoder: StudentProfileEncoder,
    top_k: int = 5,
) -> Dict[str, Any]:
    """
    Retrieve top-K senior profiles most similar to the given junior profile.

    Parameters
    ----------
    junior_profile_dict : dict
        Profile fields for the junior student.  Any missing field is filled
        with sensible defaults.  Required key: 'target_role'.
    model : ProfileEncoder
        Trained (or randomly initialised) encoder.
    train_df : pd.DataFrame
        Senior (training) profiles used as the retrieval corpus.
    encoder : StudentProfileEncoder
        Fitted feature encoder.
    top_k : int
        Number of senior profiles to retrieve (default 5).

    Returns
    -------
    dict with keys:
        'top_matches'       : list of dicts (top-K senior profiles + similarity)
        'missing_skills'    : list of skill name strings
        'recommended_path'  : str  - actionable career advice
        'similarity_scores' : list of float
    """
    junior_df  = _build_junior_row(junior_profile_dict)
    junior_row = junior_df.iloc[0]

    # Encode junior
    junior_vec = encoder.transform(junior_df)[0]           # (feature_dim,)

    # Get junior embedding
    model.eval()
    model.to(DEVICE)
    with torch.no_grad():
        q_tensor = torch.tensor(junior_vec, dtype=torch.float32).unsqueeze(0).to(DEVICE)
        q_embed  = model(q_tensor).cpu().numpy()[0]         # (emb_dim,)

    # Build corpus embeddings
    corpus_vecs = encoder.transform(train_df)
    with torch.no_grad():
        c_tensor      = torch.tensor(corpus_vecs, dtype=torch.float32).to(DEVICE)
        corpus_embeds = model(c_tensor).cpu().numpy()       # (n, emb_dim)

    # Rank by cosine similarity in embedding space
    sims      = _cosine_similarity(q_embed, corpus_embeds)
    top_idx   = np.argsort(sims)[::-1][:top_k]
    top_sims  = sims[top_idx].tolist()
    top_df    = train_df.iloc[top_idx].copy().reset_index(drop=True)

    # Build output list
    top_matches = []
    for i, (_, row) in enumerate(top_df.iterrows()):
        top_matches.append({
            "student_id":      row["student_id"],
            "target_role":     row["target_role"],
            "outcome":         row["outcome"],
            "cgpa":            float(row["cgpa"]),
            "internship":      int(row["internship"]),
            "dsa_rating":      int(row["dsa_rating"]),
            "num_projects":    int(row["num_projects"]),
            "num_certifications": int(row["num_certifications"]),
            "prep_duration_months": int(row["prep_duration_months"]),
            "skills": [
                SKILL_DISPLAY[col]
                for col in SKILL_DISPLAY
                if col in row and int(row[col]) == 1
            ],
            "similarity":      top_sims[i],
        })

    missing_skills = _detect_missing_skills(junior_row, top_df)
    recommended_path = _build_recommended_path(junior_row, top_df, missing_skills)

    return {
        "top_matches":       top_matches,
        "missing_skills":    missing_skills,
        "recommended_path":  recommended_path,
        "similarity_scores": top_sims,
    }


# ── Pretty-print formatter ────────────────────────────────────────────────────

def format_recommendation_output(rec_dict: Dict[str, Any]) -> str:
    """
    Format a recommendation result dictionary into a readable string.

    Parameters
    ----------
    rec_dict : dict
        Output of get_recommendations().

    Returns
    -------
    str
    """
    sep  = "=" * 65
    dash = "-" * 65
    lines = [sep, "  CAREER PROFILE MATCH RECOMMENDATIONS", sep]

    top_matches = rec_dict.get("top_matches", [])
    for rank, match in enumerate(top_matches, start=1):
        lines.append(f"\n  #{rank}  {match['student_id']}  "
                     f"| {match['target_role']}  | {match['outcome']}"
                     f"  | Sim: {match['similarity']:.4f}")
        lines.append(dash)
        lines.append(f"       CGPA: {match['cgpa']:.2f}  "
                     f"| DSA: {match['dsa_rating']}/3  "
                     f"| Projects: {match['num_projects']}  "
                     f"| Certs: {match['num_certifications']}  "
                     f"| Prep: {match['prep_duration_months']} mo")
        skills_str = ", ".join(match["skills"]) if match["skills"] else "None"
        lines.append(f"       Skills: {skills_str}")

    lines.append(f"\n{sep}")
    missing = rec_dict.get("missing_skills", [])
    if missing:
        lines.append("  SKILL GAPS vs. TOP SENIORS")
        for skill in missing:
            lines.append(f"    FAIL {skill}")
    else:
        lines.append("  SKILL GAPS: None - your skills align well with top seniors.")

    lines.append(f"\n  RECOMMENDED PATH")
    lines.append(f"  {rec_dict.get('recommended_path', '')}")
    lines.append(sep)

    return "\n".join(lines)


# ── Model & encoder loading helpers ───────────────────────────────────────────

def load_model_and_encoder() -> tuple:
    """
    Load the trained ProfileEncoder and a fitted StudentProfileEncoder.

    Falls back to untrained model weights if best_model.pth is absent.

    Returns
    -------
    (model, encoder, train_df)
    """
    train_csv = os.path.join(DATA_DIR, "train.csv")
    if not os.path.exists(train_csv):
        raise FileNotFoundError(
            f"Training data not found at {train_csv}. "
            "Please run generate_dataset.py and preprocessing first."
        )

    train_df = pd.read_csv(train_csv)
    encoder  = StudentProfileEncoder()
    encoder.fit(train_df)

    model = ProfileEncoder(input_dim=encoder.feature_dim, embedding_dim=32)
    if os.path.exists(BEST_MODEL_PATH):
        checkpoint = torch.load(BEST_MODEL_PATH, map_location=DEVICE)
        state = checkpoint.get("model_state_dict", checkpoint)
        new_state = {}
        for k, v in state.items():
            new_key = k.replace("encoder.", "", 1) if k.startswith("encoder.") else k
            new_state[new_key] = v
        model.load_state_dict(new_state)
        print(f"[recommend] Loaded model from {BEST_MODEL_PATH}")
    else:
        print("[recommend] WARNING: best_model.pth not found - using untrained encoder.")

    return model, encoder, train_df


# ── Demo ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # ── Sample junior profile ────────────────────────────────────────────────
    sample_junior = {
        "student_id":          "JUNIOR_DEMO",
        "cgpa":                7.8,
        "backlogs":            0,
        "internship":          0,       # has NOT done internship yet
        "num_projects":        2,
        "dsa_rating":          1,       # average DSA
        "python_skill":        1,
        "java_skill":          0,
        "javascript_skill":    0,
        "react_skill":         0,
        "nodejs_skill":        0,
        "sql_skill":           1,
        "mongodb_skill":       0,
        "cloud_skill":         0,
        "ml_skill":            1,       # has some ML exposure
        "num_certifications":  1,
        "target_role":         "Data Science",
        "prep_duration_months": 4,
    }

    print("\n[recommend] Loading model and encoder …")
    try:
        model, encoder, train_df = load_model_and_encoder()
    except FileNotFoundError as e:
        print(f"ERROR: {e}")
        sys.exit(1)

    print("[recommend] Computing recommendations …\n")
    rec = get_recommendations(
        junior_profile_dict=sample_junior,
        model=model,
        train_df=train_df,
        encoder=encoder,
        top_k=5,
    )

    print(format_recommendation_output(rec))

    # Also show raw similarity scores
    print("\n[recommend] Raw similarity scores:")
    for i, (match, score) in enumerate(
        zip(rec["top_matches"], rec["similarity_scores"]), 1
    ):
        print(f"  #{i} {match['student_id']:>8}  ->  {score:.6f}")
