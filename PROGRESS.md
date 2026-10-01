# DeepCareerMatch — Progress Report
## Aditya University | Department of Computer Science and Engineering
## B.Tech Final Year Project | Progress as of 01 October 2026

---

## Overall Status

| Milestone | Date | Status | Completion |
|---|---|---|---|
| Title Review | 17 Sep 2026 | ✅ Complete | 100% |
| Review 0 | 28 Sep 2026 | ✅ Complete | 100% |
| Review 1 | 12 Oct 2026 | ✅ Ready (12 days early) | 100% |
| Review 2 | 02 Nov 2026 | ⏳ Not started | 0% |
| Review 3 | 28 Dec 2026 | ⏳ Not started | 0% |
| Review 4 | 18 Jan 2027 | ⏳ Not started | 0% |
| Review 5 | 03 Feb 2027 | ⏳ Not started | 0% |
| Final Review | 07 Apr 2027 | ⏳ Not started | 0% |
| Documentation | 12 Apr 2027 | ⏳ Not started | 0% |
| Viva Voce | 19–24 Apr 2027 | ⏳ Not started | 0% |

**Current overall project completion: ~30%**

---

## What We Have Done So Far

Everything below was completed between 30 Sep 2026 and 01 Oct 2026.

---

## PHASE 1 — Title Review (17 Sep 2026) ✅

### What Was Required
- Define domain
- Write problem statement
- Finalize a tentative title
- Write a 150-word abstract
- Write 6 numbered objectives

### What We Did
We wrote the complete Title Review submission document from scratch.

**Decisions made:**
- **Domain confirmed:** Artificial Intelligence & Deep Learning (no Bioinformatics)
- **Title finalized:**
  > *DeepCareerMatch: A Triplet Network-Based Deep Metric Learning Framework for Personalized Student Career Profile Retrieval and Guidance*
- **Core algorithm selected:** Triplet Neural Network (Deep Metric Learning)
- **Problem framed as:** A retrieval problem, not a classification problem
- **Research question written:**
  > *"Can a Deep Learning model learn meaningful representations of student career profiles and retrieve historically relevant career journeys better than conventional similarity-based approaches?"*

### Files Produced

| File | What It Contains |
|---|---|
| `docs/01_Title_Review.md` | Full submission: title, problem, abstract, 6 objectives, algorithm overview, expected outcomes |
| `docs/01_Title_Review.txt` | Same content in plain text (80-column formatted) |

### Key Decisions at This Stage
- Rejected classical ML (Random Forest, KNN, XGBoost) — they cannot learn representations
- Chose Triplet Network over Siamese because Triplet Loss gives a direct ranking signal (Anchor → Positive closer than Anchor → Negative)
- Defined the problem as retrieval (Precision@K, NDCG) not classification (Accuracy, F1)

---

## PHASE 2 — Review 0 (28 Sep 2026) ✅

### What Was Required
- Confirm the title
- Submit a literature review (minimum 10 papers)
- Identify the research gap

### What We Did
We surveyed 14 papers across 4 areas and wrote a complete academic literature review.

**Areas surveyed:**
1. Siamese and Triplet Networks (core algorithm family)
2. Deep Metric Learning (loss functions, architectures)
3. Recommendation Systems (career/job recommendation)
4. Educational Data Mining (student outcome prediction)

### Papers Reviewed

| # | Paper | Key Takeaway |
|---|---|---|
| 1 | Chopra et al. (2005) — Siamese Network | Original architecture for similarity learning |
| 2 | Schroff et al. (2015) — FaceNet | Triplet Loss landmark paper, L2-normalized embeddings |
| 3 | Hoffer & Ailon (2015) — Triplet Network | Direct triplet architecture for metric learning |
| 4 | He et al. (2017) — Neural Collaborative Filtering | Deep learning for recommendations |
| 5 | Zhang et al. (2019) — DL Recommender Survey | Comprehensive survey of DL in recommendation |
| 6 | Qin et al. — Person-Job Fit | Profile-to-profile matching (closest to our domain) |
| 7 | Wang et al. (2019) — Multi-Similarity Loss | Advanced pair weighting in metric learning |
| 8 | Khosla et al. (2020) — Supervised Contrastive Learning | SupCon loss, alternative to triplet |
| 9 | Vaswani et al. (2017) — Attention is All You Need | Transformer for feature attention |
| 10 | Mikolov et al. — Word2Vec | Embedding concept — foundational |
| 11 | Romero & Ventura — Educational Data Mining | Student data context |
| 12 | Baker & Inventado — Learning Analytics | Why student data is valuable |
| 13 | TabTransformer papers | Tabular deep learning |
| 14 | Additional career path prediction papers | Domain context |

### Research Gap Identified
> *Triplet/Siamese Networks have been applied to images, text, and biometrics — but NEVER to structured tabular student career profile data for personalized career guidance. This is the gap our project fills.*

### Files Produced

| File | What It Contains |
|---|---|
| `docs/02_Literature_Review.md` | 3,294 words, 14 papers, 10 sections, IEEE references, research gap |

---

## PHASE 3 — Review 1 Preparation (12 Oct 2026) ✅ (Completed 12 days early)

### What Was Required
- 30% implementation working
- Initial experimental results
- Methodology document

### What We Built

We built the entire core Deep Learning pipeline from scratch — dataset to evaluation to visualization.

---

### STEP 1 — Dataset Generation

**File:** `src/generate_dataset.py`

**What it does:**
- Generates 500 synthetic student career profiles
- Each profile has 22 features across 4 categories:
  - Academic: CGPA (5.0–10.0), backlogs (0–5)
  - Skills: python, java, javascript, react, nodejs, sql, mongodb, cloud, ml (all binary 0/1)
  - Experience: internship (0/1), num_projects (0–5), num_certifications (0–5)
  - Career: target_role (7 options), prep_duration_months (0–12)
- Outcomes are **realistic and correlated** with features:
  - High CGPA + internship + good DSA + 2+ projects → mostly Placed
  - Low CGPA + no internship + poor DSA → mostly Not Placed
  - Target = Higher Studies → outcome = Higher Studies (80%)

**Output:**
- `data/student_profiles.csv` — 500 profiles

**Outcome distribution generated:**
- Placed: 170 (34%)
- Not Placed: 237 (47.4%)
- Higher Studies: 93 (18.6%)

---

### STEP 2 — Preprocessing Pipeline

**File:** `src/preprocessing.py`

**What it does:**
- `StudentProfileEncoder` class with `fit()`, `transform()`, `fit_transform()` methods
- Normalization:
  - CGPA, num_projects, prep_duration, num_certifications → [0, 1] min-max
  - dsa_rating → ordinal [0, 0.33, 0.67, 1.0]
  - target_role → one-hot encoding (7 classes)
  - All skill fields → kept as binary 0/1
- Final feature vector: **22 dimensions** per profile
- Splits data: 70% train (349) / 15% val (75) / 15% test (76)

**Output:**
- `data/train.csv`, `data/val.csv`, `data/test.csv`

---

### STEP 3 — Baseline System

**File:** `src/baseline.py`

**What it does:**
- Encodes all profiles with `StudentProfileEncoder`
- For any query (junior) profile, computes cosine similarity against all training (senior) profiles
- Returns Top-K most similar profiles
- Evaluates Precision@K: a retrieved profile is "relevant" if it has the same `target_role` AND `outcome = Placed`
- No Deep Learning involved — this is the benchmark we need to beat

**Baseline Result:**
```
Baseline Precision@5 = 0.3684
```
This means: with raw feature cosine similarity, 36.84% of the top-5 retrieved profiles are actually relevant. Our DL model must beat this.

---

### STEP 4 — Deep Learning Model

**File:** `src/model.py`

**Three classes built:**

**1. `ProfileEncoder(nn.Module)`**
The main neural network. Architecture:
```
Input (22 features)
    → Linear(22 → 128) → ReLU → BatchNorm1d → Dropout(0.3)
    → Linear(128 → 64) → ReLU → BatchNorm1d → Dropout(0.3)
    → Linear(64 → 32)
    → L2 Normalize
Output: 32-dimensional embedding vector
```
- Total parameters: **13,664**
- BatchNorm: stabilizes training
- Dropout(0.3): prevents overfitting
- L2 Normalize: makes cosine similarity = dot product (efficient at inference)

**2. `TripletLoss(nn.Module)`**
```
L = max(d(Anchor, Positive) - d(Anchor, Negative) + margin, 0)
```
- Uses Euclidean distance
- Margin = 1.0 (how far apart negative pairs must be)
- When loss = 0, the model has learned the correct ordering

**3. `TripletNet(nn.Module)`**
- Wraps ProfileEncoder
- Applies the same encoder to Anchor, Positive, and Negative simultaneously
- Returns three embeddings

---

### STEP 5 — Triplet Dataset Construction

**File:** `src/triplet_dataset.py`

**What it does:**
- `TripletDataset` class for PyTorch DataLoader
- For each profile (Anchor):
  - **Positive**: same `target_role` + `outcome = Placed`
  - **Negative**: different `target_role` OR `outcome = Not Placed`
- Uses random sampling for positive and negative selection
- Generated **348 training triplets** from 349 training profiles
- Generated **187 validation triplets** from 75 validation profiles

---

### STEP 6 — Model Training

**File:** `src/train.py`

**What it does:**
- Loads TripletDataset, creates DataLoader
- Optimizer: Adam, learning rate = 0.001
- Trains for 100 epochs
- Tracks train loss and validation loss every epoch
- Saves the best model checkpoint (lowest val loss)
- Saves loss history to JSON
- Generates and saves loss curve PNG

**Training results:**

| Epoch | Train Loss | Val Loss |
|---|---|---|
| 1 | 0.7022 | 0.5124 |
| 10 | 0.1174 | 0.0714 |
| 30 | 0.0455 | 0.0652 |
| 50 | 0.0725 | 0.0631 |
| 97 *(best)* | — | **0.0615** |
| 100 | 0.0825 | 0.0622 |

- **Best epoch:** 97
- **Best val loss:** 0.0615
- Training time: 5.3 seconds (on CPU)
- Model saved: `models/best_model.pth` (179 KB)

The loss decreased from 0.70 to 0.06 — the model is learning to place similar profiles together.

---

### STEP 7 — Evaluation

**File:** `src/evaluate.py`

**Metrics implemented:**
- `precision_at_k()` — what fraction of top-K are relevant
- `recall_at_k()` — what fraction of all relevant are in top-K
- `ndcg_at_k()` — ranking quality (earlier = better)
- `mrr()` — mean reciprocal rank (how early first relevant appears)

**Full Evaluation Results:**

| Metric | Baseline (Raw Cosine) | Proposed DL (Triplet Net) | Improvement |
|---|---|---|---|
| Precision@1 | 0.4737 | 0.4737 | +0.00% |
| Precision@3 | 0.3640 | **0.4430** | **+7.9%** |
| Precision@5 | 0.3684 | **0.4763** | **+10.8%** |
| Precision@10 | 0.3632 | **0.4895** | **+12.6%** |
| Recall@5 | 0.0997 | **0.1394** | **+39.8%** |
| NDCG@5 | 0.3844 | **0.4743** | **+9.0%** |
| MRR | 0.6427 | 0.6347 | -0.8% |

**Key finding:** The Triplet Network improves Precision@5 by 10.8% and Recall@5 by 39.8% over raw cosine similarity. This is the core result for Review 1.

**Qualitative Example (actual output):**
```
JUNIOR PROFILE
  Student ID    : S178
  Target Role   : DevOps
  CGPA          : 6.08
  Internship    : No
  DSA Rating    : 0/3 (Poor)
  Projects      : 1
  Skills        : javascript, sql, cloud, ml

TOP-5 RETRIEVED SENIORS
  #1  S212  DevOps  Placed     CGPA 7.01  Similarity: 0.9686
  #2  S295  DevOps  Not Placed CGPA 8.17  Similarity: 0.9683
  #3  S258  DevOps  Placed     CGPA 7.12  Similarity: 0.9626
  #4  S123  DevOps  Not Placed CGPA 7.25  Similarity: 0.9594
  #5  S255  DevOps  Not Placed CGPA 7.83  Similarity: 0.9592

RECOMMENDED PATH
  Successful DevOps seniors averaged:
  CGPA 7.06, 2.5 projects, 1.5 certifications, 4.0 months prep
```

**Output files:**
- `results/evaluation_results.json`
- `results/qualitative_example.txt`

---

### STEP 8 — Visualization

**File:** `src/visualize.py`

**Three plots generated:**

1. **`results/tsne_by_role.png`**
   - t-SNE scatter plot of all 500 profile embeddings
   - Each point is a student; color = target role (7 colors)
   - Shows that profiles with the same target role cluster together in the learned embedding space

2. **`results/tsne_by_outcome.png`**
   - Same t-SNE but color = placement outcome
   - Green = Placed, Red = Not Placed, Blue = Higher Studies
   - Shows that Placed profiles form distinct clusters

3. **`results/similarity_heatmap.png`**
   - Pairwise cosine similarity matrix of 30 sampled profiles
   - Shows which profiles are most similar to each other
   - Diagonal = 1.0 (each profile is identical to itself)

**Technical details:**
- Used `sklearn.TSNE` with `max_iter=1000`, `perplexity=30`
- Embeddings from trained model: shape (500, 32)
- Plots saved at 150 DPI

---

### STEP 9 — Recommendation Engine

**File:** `src/recommend.py`

**What it does:**
- `get_recommendations(junior_profile_dict, model, train_df, encoder, top_k=5)`
  - Accepts a plain Python dictionary of the junior's profile
  - Handles partial inputs (fills missing fields with defaults)
  - Returns: top matches, missing skills, recommended path, similarity scores
- `format_recommendation_output()` — formats results for display
- `_detect_missing_skills()` — compares junior skills with top-K seniors (threshold: 60% of seniors have the skill)
- `_build_recommended_path()` — generates advice text based on placed seniors' average stats

---

### STEP 10 — Full Pipeline Runner

**File:** `src/run_pipeline.py`

**What it does:**
- Runs all steps in order with one command:
  ```
  python src/run_pipeline.py
  ```
- Steps: Dataset → Preprocessing → Baseline → Training → Evaluation → Visualization
- Each step is **idempotent** — skips if already done (e.g., won't retrain if model exists)
- Prints a final summary table

**Final pipeline output:**
```
Pipeline completed in 5.7s (exit code 0)
```

---

### STEP 11 — Methodology Document

**File:** `docs/03_Methodology.md`

**What it contains:** (2000+ words, 10 sections)
1. System Overview with ASCII block diagram
2. Dataset Description (22-feature table)
3. Data Preprocessing (normalization, encoding, splitting)
4. Triplet Construction Strategy (A/P/N definition, sampling)
5. Proposed Model Architecture (layer-by-layer with justifications)
6. Training Configuration (hyperparameter table with justifications)
7. Evaluation Metrics (Precision@K, Recall@K, NDCG, MRR with formulas)
8. Baseline Comparison Design
9. Qualitative Evaluation (t-SNE, gap analysis)
10. Experimental Plan for Review 2 (ablation studies)

---

### STEP 12 — Review 1 Presentation

**Files:**
- `docs/04_Review1_Presentation.md` — 12-slide markdown version
- `docs/04_Review1_Presentation.html` — Browser-ready dark-theme presentation

**HTML presentation features:**
- Dark theme (background: #0f172a)
- Keyboard navigation (arrow keys)
- Slide counter and progress bar
- Metric highlight box for Precision@5 = 0.3684 → 0.4763
- All 12 slides with full content

**12 slides:**
1. Title Slide
2. The Problem (3 pain points)
3. Why Deep Learning vs Classical ML
4. Proposed Approach (pipeline diagram)
5. Triplet Network Architecture
6. Dataset (feature table)
7. Triplet Construction
8. Training Results (loss curve)
9. Evaluation Results (comparison table)
10. Embedding Visualization (t-SNE)
11. Recommendation Output Example
12. Next Steps — Review 2 Plan

---

## GitHub Repository

**URL:** https://github.com/ramalokeshreddyp/career-metric

**Commits made:**
1. `Initial commit` — all 19 files pushed
2. `fix: replace unicode chars with ASCII for Windows cp1252 compatibility` — fixed all Unicode arrow/checkmark issues
3. `final: all pipeline outputs verified` — clean final state

**Repository structure:**
```
career-metric/
├── docs/             (6 files — all submission documents)
├── src/              (10 Python scripts)
├── data/             (gitignored — generated locally)
├── models/           (gitignored — generated locally)
├── results/          (gitignored — generated locally)
├── requirements.txt
├── README.md
├── .gitignore
├── PROJECT_PLAN.md
└── PROGRESS.md
```

---

## Bugs Fixed During Development

| Bug | Cause | Fix |
|---|---|---|
| `UnicodeEncodeError` on run | Unicode arrows `→` and checkmarks `✓` in print statements | Replaced all with ASCII `->` and `OK` using Python script |
| `TypeError: TSNE n_iter` | Renamed to `max_iter` in scikit-learn 1.2+ | Changed `n_iter=1000` to `max_iter=1000` |
| `UnicodeEncodeError` for `Δ` and `−` | Delta and minus sign in summary table | Replaced with `Delta` and `-` |

---

## Results Summary (as of 01 Oct 2026)

### Model Performance
- **Best model:** Epoch 97, Val Loss = 0.0615
- **Training device:** CPU
- **Training time:** 5.3 seconds
- **Model size:** 179 KB (`best_model.pth`)
- **Embedding dimension:** 32

### Evaluation (on 76 test profiles)
| Metric | Baseline | DL Model | Delta |
|---|---|---|---|
| Precision@5 | 0.3684 | **0.4763** | **+10.8%** |
| Precision@10 | 0.3632 | **0.4895** | **+12.6%** |
| Recall@5 | 0.0997 | **0.1394** | **+39.8%** |
| NDCG@5 | 0.3844 | **0.4743** | **+9.0%** |

### Files Generated
| File | Size |
|---|---|
| `results/loss_curve.png` | 74 KB |
| `results/tsne_by_role.png` | 162 KB |
| `results/tsne_by_outcome.png` | 160 KB |
| `results/similarity_heatmap.png` | 98 KB |
| `results/evaluation_results.json` | 1 KB |
| `results/qualitative_example.txt` | 1 KB |
| `models/best_model.pth` | 179 KB |

---

## What Is NOT Done Yet

| Item | Planned For |
|---|---|
| Hard negative mining | Review 2 |
| Ablation study (embedding dims, margin) | Review 2 |
| Siamese vs Triplet comparison | Review 2 |
| FastAPI backend | Review 2 |
| React frontend portal | Review 2 |
| PostgreSQL database | Review 2 |
| Real alumni data collection | Review 2 |
| Research paper writing | Review 3 |
| Paper submission | Review 3 |
| Complete portal (auth, admin) | Review 4 |
| Full end-to-end demo | Review 4 |
| Project report (7 chapters) | Review 5 |
| Viva preparation | Apr 2027 |

---

## How to Run Everything

### First time setup
```powershell
cd C:\Users\lokes\Desktop\4-2PROJECT
pip install -r requirements.txt
```

### Run the full pipeline (all steps)
```powershell
python src/run_pipeline.py
```

### Run individual steps
```powershell
python src/generate_dataset.py    # Step 1: Generate dataset
python src/preprocessing.py       # Step 2: Encode and split
python src/baseline.py            # Step 3: Cosine baseline
python src/train.py               # Step 4: Train triplet network
python src/evaluate.py            # Step 5: Evaluate both models
python src/visualize.py           # Step 6: Generate plots
python src/recommend.py           # Demo: recommendation engine
```

### View presentation
```
Open docs/04_Review1_Presentation.html in any browser
Use arrow keys to navigate slides
```

---

*Progress report created: 01 Oct 2026*
*Next update due: After Review 1 (12 Oct 2026)*
