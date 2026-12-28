"""
ml_engine.py
------------
MLEngine: Singleton wrapper around the trained ProfileEncoder model.

Responsibilities:
- Load model weights from models/best_model.pth
- Load and fit encoder on data/student_profiles.csv
- Provide get_recommendations() and get_embedding() methods for the API layer
"""

import os
import sys
import time
import logging
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch

# ── Logger ────────────────────────────────────────────────────────────────────
logger = logging.getLogger("ml_engine")

# ── Path resolution: find project root relative to this file ──────────────────
# This file lives at: <project_root>/backend/ml_engine.py
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_THIS_DIR)
_SRC_DIR = os.path.join(_PROJECT_ROOT, "src")
_MODELS_DIR = os.path.join(_PROJECT_ROOT, "models")
_DATA_DIR = os.path.join(_PROJECT_ROOT, "data")

# Add src/ to sys.path so we can import model, preprocessing, and faiss_index
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from model import ProfileEncoder                          # noqa: E402
from preprocessing import StudentProfileEncoder, TARGET_ROLES  # noqa: E402
from faiss_index import FaissProfileIndex, FAISS_AVAILABLE  # noqa: E402

# ── Constants ─────────────────────────────────────────────────────────────────
MODEL_DIM64_PATH = os.path.join(_MODELS_DIR, "best_model_dim64.pth")
MODEL_R1_PATH = os.path.join(_MODELS_DIR, "best_model.pth")
MODEL_PATH = MODEL_DIM64_PATH if os.path.exists(MODEL_DIM64_PATH) else MODEL_R1_PATH
CSV_PATH = os.path.join(_DATA_DIR, "student_profiles.csv")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SKILL_DISPLAY = {
    "internship":       "Internship Experience",
    "python_skill":     "Python",
    "java_skill":       "Java",
    "javascript_skill": "JavaScript",
    "react_skill":      "React",
    "nodejs_skill":     "Node.js",
    "sql_skill":        "SQL",
    "mongodb_skill":    "MongoDB",
    "cloud_skill":      "Cloud / DevOps",
    "ml_skill":         "Machine Learning",
}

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
    "outcome":             "Unknown",
}


# ── Helper utilities ──────────────────────────────────────────────────────────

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
    """Skill names that the junior lacks but >= threshold of top seniors possess."""
    missing = []
    for col, display_name in SKILL_DISPLAY.items():
        junior_has = int(junior_row.get(col, 0))
        if col in top_seniors_df.columns:
            seniors_have = float(top_seniors_df[col].mean())
        else:
            seniors_have = 0.0
        if seniors_have >= threshold and not junior_has:
            missing.append(display_name)
    return missing


def _build_recommended_path(
    junior_row: pd.Series,
    top_df: pd.DataFrame,
    missing_skills: List[str],
) -> str:
    """Synthesise a short actionable career advice paragraph."""
    role = junior_row.get("target_role", "your target role")
    placed_df = top_df[top_df["outcome"] == "Placed"]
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
            "To improve your match quality, consider acquiring: "
            + ", ".join(missing_skills) + "."
        )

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


# ── MLEngine class ────────────────────────────────────────────────────────────

class MLEngine:
    """
    Singleton ML inference engine.

    Loads the trained ProfileEncoder model and the student profiles dataset,
    then exposes get_recommendations() and get_embedding() for API use.
    """

    def __init__(self) -> None:
        self._model: Optional[ProfileEncoder] = None
        self._encoder: Optional[StudentProfileEncoder] = None
        self._train_df: Optional[pd.DataFrame] = None
        self._corpus_embeds: Optional[np.ndarray] = None
        self._faiss_index: Optional[FaissProfileIndex] = None
        self.faiss_enabled: bool = FAISS_AVAILABLE
        self.embedding_dim: int = 64
        self.model_path: str = MODEL_PATH
        self._loaded = False

    # ── Lazy loading ──────────────────────────────────────────────────────────

    def _load(self) -> None:
        """Load model and data (called once on first use)."""
        if self._loaded:
            return

        logger.info("MLEngine: loading dataset from %s", CSV_PATH)
        if not os.path.exists(CSV_PATH):
            raise FileNotFoundError(
                f"student_profiles.csv not found at {CSV_PATH}. "
                "Please generate the dataset first."
            )

        df = pd.read_csv(CSV_PATH)

        # Fit encoder on senior profiles only (or full dataset as corpus)
        self._encoder = StudentProfileEncoder()
        self._encoder.fit(df)
        self._train_df = df.copy()

        # Build model and load weights (auto-detect embedding_dim from checkpoint)
        model_path = MODEL_DIM64_PATH if os.path.exists(MODEL_DIM64_PATH) else MODEL_R1_PATH
        self.model_path = model_path
        emb_dim = 64 if model_path == MODEL_DIM64_PATH else 32
        checkpoint = None

        if os.path.exists(model_path):
            checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=False)
            if isinstance(checkpoint, dict) and "embedding_dim" in checkpoint:
                emb_dim = int(checkpoint["embedding_dim"])
            self.embedding_dim = emb_dim
            self._model = ProfileEncoder(
                input_dim=self._encoder.feature_dim, embedding_dim=emb_dim
            )
            state = checkpoint.get("model_state_dict", checkpoint)
            new_state = {}
            for k, v in state.items():
                new_key = k.replace("encoder.", "", 1) if k.startswith("encoder.") else k
                new_state[new_key] = v
            self._model.load_state_dict(new_state)
            logger.info("MLEngine: loaded weights from %s (dim=%d)", model_path, emb_dim)
        else:
            self.embedding_dim = emb_dim
            self._model = ProfileEncoder(
                input_dim=self._encoder.feature_dim, embedding_dim=emb_dim
            )
            logger.warning(
                "MLEngine: checkpoint not found at %s - using untrained encoder", model_path
            )

        self._model.eval()
        self._model.to(DEVICE)

        # Pre-compute corpus embeddings & build FAISS index
        logger.info("MLEngine: pre-computing corpus embeddings ...")
        corpus_vecs = self._encoder.transform(self._train_df)
        with torch.no_grad():
            c_tensor = torch.tensor(corpus_vecs, dtype=torch.float32).to(DEVICE)
            self._corpus_embeds = self._model(c_tensor).cpu().numpy()

        self._faiss_index = FaissProfileIndex(embedding_dim=self.embedding_dim)
        self._faiss_index.build(self._corpus_embeds)
        self.faiss_enabled = self._faiss_index.use_faiss

        self._loaded = True
        logger.info(
            "MLEngine: ready. Corpus size = %d | FAISS = %s",
            len(self._train_df),
            self.faiss_enabled,
        )

    def add_to_corpus(self, profile_dict: Dict[str, Any]) -> None:
        """Encode a newly registered senior profile and append it to the live FAISS index."""
        self._ensure_loaded()
        row = {**_DEFAULTS, **profile_dict}
        row_df = pd.DataFrame([row])
        # Keep matching columns
        row_df = row_df[self._train_df.columns]
        emb = self.get_embedding(profile_dict)
        self._train_df = pd.concat([self._train_df, row_df], ignore_index=True)
        self._corpus_embeds = np.vstack([self._corpus_embeds, emb.reshape(1, -1)])
        if self._faiss_index is not None:
            self._faiss_index.add(emb)

    def _ensure_loaded(self) -> None:
        if not self._loaded:
            self._load()

    # ── Public API ────────────────────────────────────────────────────────────

    def get_embedding(self, profile_dict: Dict[str, Any]) -> np.ndarray:
        """
        Encode a single profile dictionary into a 32-dim embedding vector.

        Parameters
        ----------
        profile_dict : dict
            Profile fields (missing keys filled with defaults).

        Returns
        -------
        np.ndarray of shape (32,)
        """
        self._ensure_loaded()
        row = {**_DEFAULTS, **profile_dict}
        row_df = pd.DataFrame([row])
        vec = self._encoder.transform(row_df)[0]
        with torch.no_grad():
            t = torch.tensor(vec, dtype=torch.float32).unsqueeze(0).to(DEVICE)
            emb = self._model(t).cpu().numpy()[0]
        return emb

    def get_recommendations(
        self, profile_dict: Dict[str, Any], top_k: int = 5
    ) -> Dict[str, Any]:
        """
        Find the top-K most similar senior profiles to the given profile.

        Parameters
        ----------
        profile_dict : dict
            Input profile fields.
        top_k : int
            Number of matches to return (default 5).

        Returns
        -------
        dict with keys:
            'top_matches'      - list of match dicts
            'missing_skills'   - list of skill name strings
            'recommended_path' - actionable advice string
            'similarity_scores'- list of floats
        """
        t_start = time.perf_counter()
        self._ensure_loaded()

        row = {**_DEFAULTS, **profile_dict}
        row_df = pd.DataFrame([row])
        junior_row = row_df.iloc[0]

        # Query embedding
        q_emb = self.get_embedding(profile_dict)

        # Similarity search via FAISS IndexFlatIP (with automatic NumPy fallback)
        if self._faiss_index is not None and self._faiss_index.size > 0:
            top_sims_arr, top_idx = self._faiss_index.search(q_emb, top_k=top_k)
            top_sims = top_sims_arr.tolist()
        else:
            sims = _cosine_similarity(q_emb, self._corpus_embeds)
            top_idx = np.argsort(sims)[::-1][:top_k]
            top_sims = sims[top_idx].tolist()

        top_df = self._train_df.iloc[top_idx].copy().reset_index(drop=True)

        # Build matches list
        top_matches = []
        for i, (_, sr) in enumerate(top_df.iterrows()):
            role_val = str(sr.get("target_role", "Unknown"))
            sim_val = max(0.0, min(1.0, float(top_sims[i])))
            top_matches.append({
                "student_id":  str(sr.get("student_id", f"S{i}")),
                "similarity":  round(sim_val, 4),
                "role":        role_val,
                "target_role": role_val,
                "outcome":     str(sr.get("outcome", "Unknown")),
                "cgpa":        float(sr.get("cgpa", 0.0)),
            })

        missing_skills = _detect_missing_skills(junior_row, top_df)
        recommended_path = _build_recommended_path(junior_row, top_df, missing_skills)
        latency_ms = round((time.perf_counter() - t_start) * 1000.0, 2)

        return {
            "top_matches":       top_matches,
            "missing_skills":    missing_skills,
            "recommended_path":  recommended_path,
            "similarity_scores": top_sims,
            "inference_time_ms": latency_ms,
            "search_backend":    "FAISS IndexFlatIP" if self.faiss_enabled else "NumPy Cosine",
        }


# ── Singleton instance (created at import time) ───────────────────────────────
engine = MLEngine()
