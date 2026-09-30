# 🎓 Deep Learning Career Profile Matching

A metric-learning system that embeds student career profiles into a shared vector space
so that "similar" profiles (same target role + placed outcome) cluster together.
Built on PyTorch triplet networks and cosine-similarity retrieval.

---

## Project Structure

```
4-2PROJECT/
├── data/                       # Generated CSVs (auto-created)
│   ├── student_profiles.csv
│   ├── train.csv
│   ├── val.csv
│   └── test.csv
├── models/                     # Saved checkpoints
│   └── best_model.pth
├── results/                    # Training artefacts
│   ├── loss_history.json
│   └── loss_curve.png
├── src/
│   ├── generate_dataset.py     # Step 1 — synthetic data generation
│   ├── preprocessing.py        # Step 2 — encoding & splitting
│   ├── baseline.py             # Step 3 — cosine-similarity baseline
│   ├── model.py                # PyTorch model definitions
│   ├── triplet_dataset.py      # Triplet sampling Dataset
│   └── train.py                # Step 4 — model training
├── requirements.txt
└── README.md
```

---

## Setup

### 1. Create and activate a virtual environment

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

> **PyTorch note:** For GPU support install the appropriate CUDA-enabled wheel first:
> ```bash
> pip install torch --index-url https://download.pytorch.org/whl/cu121
> ```

---

## Running the Pipeline (in order)

### Step 1 — Generate the dataset

```bash
python src/generate_dataset.py
```

Produces `data/student_profiles.csv` with 500 synthetic student profiles whose
placement outcomes are correlated with CGPA, internship status, DSA rating, and project count.

---

### Step 2 — Preprocess & split

```bash
python src/preprocessing.py
```

Fits a `StudentProfileEncoder` on the full dataset, encodes feature vectors
(4 normalised + 1 DSA ordinal + 10 binary + 7 one-hot = **22 dimensions**),
and writes stratified `train.csv`, `val.csv`, `test.csv` splits to `data/`.

---

### Step 3 — Run the cosine-similarity baseline

```bash
python src/baseline.py
```

Computes Mean Precision@5 over the test set using cosine similarity in the raw
feature space. Use this number as the benchmark to beat with the trained model.

---

### Step 4 — Train the embedding network

```bash
python src/train.py
```

Trains a `ProfileEncoder` (MLP → L2-normalised embedding) via triplet loss for
100 epochs. Outputs:

| Artefact | Location |
|---|---|
| Best model checkpoint | `models/best_model.pth` |
| Per-epoch loss history | `results/loss_history.json` |
| Loss curve plot | `results/loss_curve.png` |

---

## Model Architecture

```
Input (22)
  │
  ├─ Linear(22 → 128) → ReLU → BatchNorm1d → Dropout(0.3)
  ├─ Linear(128 → 64) → ReLU → BatchNorm1d → Dropout(0.3)
  └─ Linear(64 → 32)  → L2-normalise
         │
  Embedding ℝ³²  (unit norm)
```

**Triplet loss**: `max(d(a,p)² − d(a,n)² + margin, 0)` with margin = 1.0
and Euclidean distance.

---

## Feature Vector Layout (22 dimensions)

| # | Feature | Encoding |
|---|---|---|
| 0 | CGPA | min-max → [0, 1] |
| 1 | num\_projects | min-max → [0, 1] |
| 2 | prep\_duration\_months | min-max → [0, 1] |
| 3 | num\_certifications | min-max → [0, 1] |
| 4 | dsa\_rating | ordinal {0, 0.33, 0.67, 1.0} |
| 5–14 | binary skills + internship | kept as {0, 1} |
| 15–21 | target\_role | one-hot (7 classes) |

---

## Triplet Sampling Strategy

| Role | Definition |
|---|---|
| Anchor | Any training profile |
| Positive | Same `target_role` **AND** `outcome == "Placed"` |
| Negative | Different `target_role` **OR** `outcome == "Not Placed"` |

---

## Upcoming Modules

- `evaluate.py` — Precision@K / Recall@K with trained embeddings vs baseline
- `visualise.py` — UMAP projection of the embedding space
- `api/` — FastAPI inference endpoint
- `db/` — SQLAlchemy + PostgreSQL profile store

---

## Requirements

See [`requirements.txt`](requirements.txt).

```
torch · numpy · pandas · scikit-learn · matplotlib
umap-learn · fastapi · uvicorn · sqlalchemy · psycopg2-binary
```
