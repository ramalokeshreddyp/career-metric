"""
baseline.py
-----------
Cosine-similarity baseline retrieval for the Deep Learning Career Profile
Matching project.

Computes Precision@K for a query profile against all profiles in a reference
corpus (typically the training split) and evaluates the baseline over the
entire test split.

Usage:
    python src/baseline.py
"""

import os
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from preprocessing import StudentProfileEncoder, split_dataset

# ── Constants ────────────────────────────────────────────────────────────────
DATA_DIR: str = r"C:\Users\lokes\Desktop\4-2PROJECT\data"
DEFAULT_K: int = 5


# ── Core retrieval ────────────────────────────────────────────────────────────

def cosine_similarity_matrix(query: np.ndarray, corpus: np.ndarray) -> np.ndarray:
    """
    Compute cosine similarity between a single query vector and every row in
    the corpus matrix.

    Parameters
    ----------
    query : np.ndarray of shape (d,)
        Single encoded query profile.
    corpus : np.ndarray of shape (n, d)
        Encoded reference profiles.

    Returns
    -------
    np.ndarray of shape (n,)
        Cosine similarity scores in [-1, 1].
    """
    query_norm = query / (np.linalg.norm(query) + 1e-10)
    corpus_norms = corpus / (np.linalg.norm(corpus, axis=1, keepdims=True) + 1e-10)
    return corpus_norms @ query_norm


def retrieve_top_k(
    query_vec: np.ndarray,
    corpus_vecs: np.ndarray,
    corpus_df: pd.DataFrame,
    k: int = DEFAULT_K,
    exclude_indices: Optional[List[int]] = None,
) -> pd.DataFrame:
    """
    Retrieve the top-K most similar profiles from the corpus for a given query.

    Parameters
    ----------
    query_vec : np.ndarray of shape (d,)
    corpus_vecs : np.ndarray of shape (n, d)
    corpus_df : pd.DataFrame
        Original (un-encoded) corpus DataFrame aligned with ``corpus_vecs``.
    k : int
        Number of top results to return.
    exclude_indices : list of int, optional
        Row indices to exclude (e.g. the query itself when corpus == full set).

    Returns
    -------
    pd.DataFrame
        Top-K rows from ``corpus_df`` with an added ``similarity`` column,
        sorted descending by similarity.
    """
    similarities = cosine_similarity_matrix(query_vec, corpus_vecs)

    if exclude_indices:
        for idx in exclude_indices:
            similarities[idx] = -np.inf

    top_k_indices = np.argsort(similarities)[::-1][:k]
    result = corpus_df.iloc[top_k_indices].copy()
    result["similarity"] = similarities[top_k_indices]
    return result.reset_index(drop=True)


# ── Precision@K ──────────────────────────────────────────────────────────────

def compute_precision_at_k(
    query_id: str,
    df: pd.DataFrame,
    encoder: StudentProfileEncoder,
    train_df: pd.DataFrame,
    k: int = DEFAULT_K,
) -> float:
    """
    Compute Precision@K for a single query profile.

    A retrieved profile is considered *relevant* if it shares the same
    ``target_role`` AND has ``outcome == "Placed"``.

    Parameters
    ----------
    query_id : str
        The ``student_id`` of the query profile (e.g. ``"S001"``).
    df : pd.DataFrame
        DataFrame containing the query profile row.
    encoder : StudentProfileEncoder
        Already-fitted encoder.
    train_df : pd.DataFrame
        Reference corpus to retrieve from.
    k : int
        Number of top results to evaluate.

    Returns
    -------
    float
        Precision@K value in [0, 1].
    """
    query_row = df[df["student_id"] == query_id]
    if query_row.empty:
        raise ValueError(f"student_id '{query_id}' not found in DataFrame.")

    query_vec = encoder.transform(query_row)[0]             # shape (d,)
    corpus_vecs = encoder.transform(train_df)               # shape (n, d)

    query_role = query_row["target_role"].values[0]

    top_k = retrieve_top_k(query_vec, corpus_vecs, train_df, k=k)

    relevant_mask = (top_k["target_role"] == query_role) & (top_k["outcome"] == "Placed")
    precision = float(relevant_mask.sum()) / k
    return precision


# ── Dataset-level evaluation ──────────────────────────────────────────────────

def evaluate_baseline(
    test_df: pd.DataFrame,
    train_df: pd.DataFrame,
    encoder: StudentProfileEncoder,
    k: int = DEFAULT_K,
) -> float:
    """
    Compute mean Precision@K across all profiles in the test split.

    Parameters
    ----------
    test_df : pd.DataFrame
        Test-split profiles used as queries.
    train_df : pd.DataFrame
        Train-split profiles used as the retrieval corpus.
    encoder : StudentProfileEncoder
        Fitted encoder instance.
    k : int
        Number of top results to evaluate.

    Returns
    -------
    float
        Mean Precision@K over the test set.
    """
    precisions: List[float] = []
    corpus_vecs = encoder.transform(train_df)

    for _, query_row in test_df.iterrows():
        query_vec = encoder.transform(pd.DataFrame([query_row]))[0]
        query_role = query_row["target_role"]

        top_k = retrieve_top_k(query_vec, corpus_vecs, train_df, k=k)
        relevant_mask = (top_k["target_role"] == query_role) & (top_k["outcome"] == "Placed")
        precisions.append(float(relevant_mask.sum()) / k)

    mean_p_at_k = float(np.mean(precisions))
    return mean_p_at_k



# ── CLI entry point ───────────────────────────────────────────────────────────

def main() -> None:
    """Load data, fit encoder, run baseline evaluation, and print results."""
    profiles_path = os.path.join(DATA_DIR, "student_profiles.csv")
    df = pd.read_csv(profiles_path)

    train_path = os.path.join(DATA_DIR, "train.csv")
    val_path = os.path.join(DATA_DIR, "val.csv")
    test_path = os.path.join(DATA_DIR, "test.csv")

    if not (os.path.exists(train_path) and os.path.exists(test_path)):
        print("Split files not found — running split_dataset …")
        train_df, val_df, test_df = split_dataset(df)
    else:
        train_df = pd.read_csv(train_path)
        val_df = pd.read_csv(val_path)
        test_df = pd.read_csv(test_path)

    # Fit encoder on training data only
    encoder = StudentProfileEncoder()
    encoder.fit(train_df)

    print(f"\nRunning cosine-similarity baseline (K={DEFAULT_K}) …")

    # Spot-check: Precision@K for first test profile
    sample_id = test_df.iloc[0]["student_id"]
    p_at_k = compute_precision_at_k(
        query_id=sample_id,
        df=test_df,
        encoder=encoder,
        train_df=train_df,
        k=DEFAULT_K,
    )
    print(f"  Sample Precision@{DEFAULT_K} for {sample_id}: {p_at_k:.4f}")

    # Full evaluation over test set
    mean_precision = evaluate_baseline(test_df, train_df, encoder, k=DEFAULT_K)

    print("\n" + "=" * 50)
    print(f"  Baseline Mean Precision@{DEFAULT_K} : {mean_precision:.4f}")
    print("=" * 50 + "\n")


if __name__ == "__main__":
    main()
