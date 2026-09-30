"""
preprocessing.py
----------------
Preprocessing module for the Deep Learning Career Profile Matching project.

Provides:
- StudentProfileEncoder: fits and transforms raw profile DataFrames into
  fixed-length numeric feature vectors suitable for neural network input.
- split_dataset: stratified train / val / test split with CSV export.

Usage:
    from preprocessing import StudentProfileEncoder, split_dataset
"""

import os
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# ── Constants ────────────────────────────────────────────────────────────────
DATA_DIR: str = r"C:\Users\lokes\Desktop\4-2PROJECT\data"

TARGET_ROLES = [
    "Backend", "Frontend", "Full Stack",
    "Data Science", "DevOps", "Mobile", "Higher Studies"
]

# Columns normalised to [0, 1] using min-max from fit data
MINMAX_COLS = ["cgpa", "num_projects", "prep_duration_months", "num_certifications"]

# Binary columns kept as-is (already 0 / 1)
BINARY_COLS = [
    "internship", "python_skill", "java_skill", "javascript_skill",
    "react_skill", "nodejs_skill", "sql_skill", "mongodb_skill",
    "cloud_skill", "ml_skill",
]

# DSA rating: ordinal encoded to equally-spaced values in [0, 1]
DSA_MAP = {0: 0.0, 1: 0.33, 2: 0.67, 3: 1.0}


class StudentProfileEncoder:
    """
    Encodes raw student-profile DataFrames into fixed-length numpy arrays.

    Feature layout (total length = len(MINMAX_COLS) + 1 + len(BINARY_COLS) + 7):
        - 4  min-max normalised continuous features
        - 1  DSA rating (ordinal -> [0, 0.33, 0.67, 1.0])
        - 10 binary skill / activity flags
        - 7  target-role one-hot vector

    Parameters
    ----------
    None - call ``fit`` or ``fit_transform`` to initialise.

    Attributes
    ----------
    col_mins_ : dict[str, float]
        Per-column minima learned during ``fit``.
    col_maxs_ : dict[str, float]
        Per-column maxima learned during ``fit``.
    is_fitted_ : bool
        True after ``fit`` has been called.
    feature_dim : int
        Total length of each encoded feature vector (4 + 1 + 10 + 7 = 22).
    """

    def __init__(self) -> None:
        self.col_mins_: dict[str, float] = {}
        self.col_maxs_: dict[str, float] = {}
        self.is_fitted_: bool = False
        self.feature_dim: int = len(MINMAX_COLS) + 1 + len(BINARY_COLS) + len(TARGET_ROLES)

    # ── Private helpers ──────────────────────────────────────────────────────

    def _check_fitted(self) -> None:
        if not self.is_fitted_:
            raise RuntimeError("Encoder is not fitted. Call fit() first.")

    def _minmax_normalise(self, df: pd.DataFrame) -> np.ndarray:
        """Return min-max normalised continuous columns as a 2-D array."""
        normalised = np.zeros((len(df), len(MINMAX_COLS)), dtype=np.float32)
        for j, col in enumerate(MINMAX_COLS):
            col_min = self.col_mins_[col]
            col_max = self.col_maxs_[col]
            denom = col_max - col_min if col_max != col_min else 1.0
            normalised[:, j] = (df[col].values.astype(np.float32) - col_min) / denom
        return np.clip(normalised, 0.0, 1.0)

    # ── Public API ───────────────────────────────────────────────────────────

    def fit(self, df: pd.DataFrame) -> "StudentProfileEncoder":
        """
        Learn normalisation parameters from the given DataFrame.

        Parameters
        ----------
        df : pd.DataFrame
            Training set containing all required columns.

        Returns
        -------
        self
        """
        for col in MINMAX_COLS:
            self.col_mins_[col] = float(df[col].min())
            self.col_maxs_[col] = float(df[col].max())
        self.is_fitted_ = True
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """
        Transform a DataFrame into a 2-D feature matrix.

        Parameters
        ----------
        df : pd.DataFrame
            DataFrame with the same columns used during ``fit``.

        Returns
        -------
        np.ndarray of shape (n_samples, feature_dim) and dtype float32.
        """
        self._check_fitted()

        n = len(df)

        # 1. Continuous features (4)
        continuous = self._minmax_normalise(df)                             # (n, 4)

        # 2. DSA rating (1)
        dsa = np.array(
            [DSA_MAP.get(int(v), 0.0) for v in df["dsa_rating"].values],
            dtype=np.float32,
        ).reshape(n, 1)                                                     # (n, 1)

        # 3. Binary skill flags (10)
        binary = df[BINARY_COLS].values.astype(np.float32)                  # (n, 10)

        # 4. Target-role one-hot (7)
        role_indices = df["target_role"].map(
            {role: idx for idx, role in enumerate(TARGET_ROLES)}
        ).fillna(0).astype(int).values
        one_hot = np.zeros((n, len(TARGET_ROLES)), dtype=np.float32)
        one_hot[np.arange(n), role_indices] = 1.0                           # (n, 7)

        # 5. Concatenate all parts
        features = np.concatenate([continuous, dsa, binary, one_hot], axis=1)
        assert features.shape[1] == self.feature_dim, (
            f"Feature dimension mismatch: expected {self.feature_dim}, "
            f"got {features.shape[1]}"
        )
        return features

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        """
        Fit to ``df`` and return its transformed feature matrix.

        Parameters
        ----------
        df : pd.DataFrame

        Returns
        -------
        np.ndarray of shape (n_samples, feature_dim)
        """
        return self.fit(df).transform(df)


# ── Dataset splitting ────────────────────────────────────────────────────────

def split_dataset(
    df: pd.DataFrame,
    train: float = 0.70,
    val: float = 0.15,
    test: float = 0.15,
    stratify_col: Optional[str] = "outcome",
    random_state: int = 42,
    save_dir: str = DATA_DIR,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split the dataset into train / validation / test sets and persist as CSVs.

    Parameters
    ----------
    df : pd.DataFrame
        Full dataset DataFrame (e.g. loaded from ``student_profiles.csv``).
    train : float
        Fraction for the training split (default 0.70).
    val : float
        Fraction for the validation split (default 0.15).
    test : float
        Fraction for the test split (default 0.15).
    stratify_col : str or None
        Column to use for stratified splitting (default ``"outcome"``).
    random_state : int
        Random seed for reproducibility.
    save_dir : str
        Directory in which to save the split CSV files.

    Returns
    -------
    train_df, val_df, test_df : tuple of pd.DataFrame
    """
    if abs(train + val + test - 1.0) > 1e-6:
        raise ValueError(f"train + val + test must equal 1.0, got {train + val + test:.3f}")

    strat = df[stratify_col] if stratify_col else None

    train_df, temp_df = train_test_split(
        df, test_size=(1.0 - train), stratify=strat, random_state=random_state
    )

    # Re-compute stratify column on the temp split
    strat_temp = temp_df[stratify_col] if stratify_col else None
    relative_val = val / (val + test)
    val_df, test_df = train_test_split(
        temp_df, test_size=(1.0 - relative_val), stratify=strat_temp, random_state=random_state
    )

    # Persist
    os.makedirs(save_dir, exist_ok=True)
    train_df.to_csv(os.path.join(save_dir, "train.csv"), index=False)
    val_df.to_csv(os.path.join(save_dir, "val.csv"), index=False)
    test_df.to_csv(os.path.join(save_dir, "test.csv"), index=False)

    print(f"[split_dataset] Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")
    print(f"  Saved splits -> {save_dir}")

    return train_df, val_df, test_df


# ── CLI convenience ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    profiles_path = os.path.join(DATA_DIR, "student_profiles.csv")
    df = pd.read_csv(profiles_path)

    encoder = StudentProfileEncoder()
    features = encoder.fit_transform(df)
    print(f"Encoded feature matrix shape: {features.shape}")
    print(f"Feature dimension            : {encoder.feature_dim}")

    train_df, val_df, test_df = split_dataset(df)
