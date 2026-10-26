# DeepCareerMatch — Progress Log

**University:** Aditya University, Department of Computer Science and Engineering  
**Project Title:** DeepCareerMatch: Deep Learning-Based Career Profile Matching for Engineering Students  
**GitHub:** https://github.com/ramalokeshreddyp/career-metric  
**Algorithm:** Triplet Network with Siamese comparison and Hard Negative Mining  
**Domain:** Artificial Intelligence and Deep Learning (NOT Bioinformatics)

---

## Stage Completion Status

| Stage | Date | Status | Notes |
|---|---|---|---|
| Title Review | 17 Sep 2026 | DONE | docs/01_Title_Review.md |
| Review 0 | 28 Sep 2026 | DONE | docs/02_Literature_Review.md (14 papers) |
| Review 1 | 12 Oct 2026 | DONE | Full pipeline working, results obtained |
| Review 2 | 02 Nov 2026 | DONE | Ablation, Siamese, Backend, Frontend complete |
| Review 3 | 28 Dec 2026 | PENDING | Paper preparation |
| Review 4 | 18 Jan 2027 | PENDING | 100% implementation |
| Review 5 | 03 Feb 2027 | PENDING | Draft document |
| Final Review | 07 Apr 2027 | PENDING | Complete document |
| Documentation | 12 Apr 2027 | PENDING | Final submission |
| Viva Voce | 19–24 Apr 2027 | PENDING | Final presentation |

---

## PHASE 1 — Title Review (17 Sep 2026) — COMPLETE

### What We Did
- Defined project domain: Deep Learning-based career matching
- Finalized title: **DeepCareerMatch: Deep Learning-Based Career Profile Matching Using Triplet Networks**
- Wrote 200-word abstract
- Defined 6 measurable objectives
- Chose Triplet Network over Siamese because triplet provides ranking signal

### Files Created
- `docs/01_Title_Review.md` — Full academic submission document
- `docs/01_Title_Review.txt` — Plain text version

---

## PHASE 2 — Review 0: Literature Review (28 Sep 2026) — COMPLETE

### What We Did
- Surveyed 14 research papers on career guidance, recommendation systems, deep metric learning
- Identified clear research gap: **Triplet/Siamese Networks never applied to structured student career profile data for personalized career guidance**
- IEEE-format references

### Key Papers Covered
1. Kambhatla et al. (2020) — Skill-based job recommendation using NLP
2. Kenthapadi et al. (2017) — LinkedIn talent search with ML
3. Hoffer & Ailon (2015) — Deep metric learning with Triplet loss
4. Koch et al. (2015) — Siamese Networks for one-shot learning
5. Schroff et al. (2015) — FaceNet with hard negative mining
6. He et al. (2016) — ResNet (deep architecture inspiration)
7. Devlin et al. (2019) — BERT (transformer context)
8. ... and 7 more spanning GNNs, NDCG optimization, autoencoders

### Files Created
- `docs/02_Literature_Review.md` — 3,294 words, 10 sections

---

## PHASE 3 — Review 1: Implementation Start (12 Oct 2026) — COMPLETE

### What We Built

#### Dataset (`src/generate_dataset.py`)
- 500 synthetic student profiles
- 19 features: CGPA, backlogs, internship, projects, DSA rating, 9 skills, certifications, target role, prep duration, outcome
- 7 target roles: Backend, Frontend, Full Stack, Data Science, DevOps, Mobile, Higher Studies
- Outcome distribution: Placed=170 (34%), Not Placed=237 (47.4%), Higher Studies=93 (18.6%)

#### Feature Engineering (`src/preprocessing.py`)
- `StudentProfileEncoder` class encodes 19 raw features into 22-dimensional vectors
- Normalization: CGPA (5-10 range), projects, prep_duration, certifications
- DSA rating as 4-level ordinal: Poor=0, Average=0.33, Good=0.67, Excellent=1.0
- 9 binary skills kept as-is
- 7 one-hot target role columns
- Train/val/test split: 70/15/15 = 349/75/76

#### Model Architecture (`src/model.py`)
```
Input (22) -> Linear(128) -> ReLU -> BatchNorm1d -> Dropout(0.3)
          -> Linear(64)  -> ReLU -> BatchNorm1d -> Dropout(0.3)
          -> Linear(32)  -> L2 Normalize
```
- Embedding dimension: 32
- Total parameters: 13,664
- Similarity at inference: cosine similarity (= dot product after L2 norm)

#### Triplet Training (`src/train.py`, `src/triplet_dataset.py`)
- TripletLoss with margin=1.0
- Positive: same target_role + outcome=Placed
- Negative: different target_role OR outcome=Not Placed
- Train triplets: 348, Val triplets: 187
- 100 epochs, Adam lr=1e-3
- Best epoch: 97, val_loss=0.0615
- Model saved: `models/best_model.pth` (179KB)

#### Evaluation (`src/evaluate.py`, `src/baseline.py`)
- Baseline: cosine similarity on raw 22-dim vectors
- Relevance: retrieved profile is relevant if target_role matches AND outcome=Placed

#### Visualization (`src/visualize.py`)
- t-SNE plot colored by role (`tsne_by_role.png`)
- t-SNE plot colored by outcome (`tsne_by_outcome.png`)
- Similarity heatmap (`similarity_heatmap.png`)

### Review 1 Results

| Metric | Baseline (Cosine) | DL Triplet Net | Delta |
|---|---|---|---|
| Precision@1 | 0.4737 | **0.4737** | 0.0000 |
| Precision@3 | 0.3640 | **0.4430** | +0.0789 |
| **Precision@5** | 0.3684 | **0.4763** | **+10.8%** |
| Precision@10 | 0.3632 | **0.4895** | +12.6% |
| Recall@5 | 0.0997 | **0.1394** | +39.8% |
| NDCG@5 | 0.3844 | **0.4743** | +9.0% |
| MRR | 0.6427 | 0.6347 | -0.8% |

### Bugs Fixed During Review 1
1. `UnicodeEncodeError` — Windows console (cp1252) cannot print unicode. All symbols replaced with ASCII
2. `TSNE n_iter` — scikit-learn >=1.2 renamed to `max_iter`. Fixed
3. PowerShell `&&` — must use `;` separator

### Files Created (Review 1)
- `src/generate_dataset.py`
- `src/preprocessing.py`
- `src/baseline.py`
- `src/model.py`
- `src/triplet_dataset.py`
- `src/train.py`
- `src/evaluate.py`
- `src/visualize.py`
- `src/recommend.py`
- `src/run_pipeline.py`
- `docs/03_Methodology.md` — 2000+ words
- `docs/04_Review1_Presentation.md` — 12 slides
- `docs/04_Review1_Presentation.html` — Dark HTML slide deck

---

## PHASE 4 — Review 2: 50% Implementation (02 Nov 2026) — COMPLETE

### What We Built

#### 1. Hard Negative Mining (`src/hard_negative_mining.py`)
- Strategy: Semi-hard negative mining (Schroff et al., 2015)
- Mining: at each epoch interval, re-mine triplets by finding negatives that are "harder" (closer to anchor than positive in embedding space)
- Refresh every 10 epochs
- `train_with_hard_negatives()` function — full training loop with periodic mining

#### 2. Siamese Network (`src/siamese_model.py`)
- `SiameseNet` class — shared encoder, processes pairs
- `ContrastiveLoss` — pulls similar pairs together, pushes dissimilar pairs apart
- `PairDataset` — builds positive/negative pairs from dataframe
- `train_siamese()` — full training loop with val monitoring

#### 3. Ablation Study (`src/ablation_study.py`)
- Trains 9 configurations (50 epochs each) + loads Review 1 baseline
- Ablation A: Embedding Dimension (16, 32, 64, 128)
- Ablation B: Margin (0.3, 0.5, 1.0, 2.0)
- Ablation C: Architecture (Triplet-RandNeg, Siamese, Triplet-HardNeg)
- Saves `results/ablation_results.json` + `results/ablation_chart.png`

#### 4. Dataset Expansion (`src/expand_dataset.py`)
- Expanded from 500 to **800 profiles**
- New distribution: Placed=277, Not Placed=396, Higher Studies=127
- Role distribution: all 7 roles roughly balanced (~107-128 each)
- New splits: train=560, val=120, test=120

#### 5. FastAPI Backend (`backend/`)
- `backend/main.py` — FastAPI app with 7 REST endpoints
- `backend/database.py` — SQLAlchemy + SQLite (career_match.db)
- `backend/schemas.py` — Pydantic models for request/response
- `backend/ml_engine.py` — PyTorch model wrapper, loads best_model.pth

**API Endpoints:**
| Method | Path | Description |
|---|---|---|
| GET | /health | Health check |
| POST | /api/profiles/submit | Submit profile, get recommendations |
| GET | /api/profiles/{id} | Get profile by ID |
| GET | /api/profiles | List all profiles (paginated) |
| GET | /api/recommendations/{id} | Get saved recommendations |
| GET | /api/stats | Dataset statistics |
| GET | /api/roles | List available target roles |

#### 6. React Frontend (`frontend/index.html`)
- Standalone SPA — zero build step, opens directly in browser
- CDN: React 18 + ReactDOM + Babel Standalone (unpkg)
- Dark theme: #0f172a background, #3b82f6 accent

**4 Tabs:**
1. **Home** — hero, 3 feature cards, stats bar (800+ profiles, 7 roles, 32-dim embeddings, Triplet Loss)
2. **Submit Profile** — full form with CGPA slider, skills toggles, DSA radio, all fields
3. **Results** — top-5 match cards with similarity bars, missing skills, recommended path
4. **About** — project description, triplet network explanation, results comparison table

#### 7. Documentation (`docs/`)
- `docs/05_Methodology_Review2.md` — 4,055 words, 10 sections
- `docs/06_Review2_Presentation.html` — 14 slides, dark theme, keyboard navigation

### Review 2 Ablation Results (REAL EXPERIMENTAL NUMBERS)

| Configuration | Emb Dim | Margin | Arch | P@5 | NDCG@5 | Recall@5 |
|---|---|---|---|---|---|---|
| Baseline (Review 1) | 32 | 1.0 | Triplet | **0.4763** | **0.4743** | 0.1394 |
| dim=16 | 16 | 1.0 | Triplet | 0.4395 | 0.4355 | 0.1182 |
| **dim=64** | **64** | **1.0** | **Triplet** | **0.4500** | **0.4585** | **0.1574** |
| dim=128 | 128 | 1.0 | Triplet | 0.4289 | 0.4421 | 0.1259 |
| margin=0.3 | 32 | 0.3 | Triplet | 0.4079 | 0.4082 | 0.1234 |
| margin=0.5 | 32 | 0.5 | Triplet | 0.4263 | 0.4168 | 0.1131 |
| margin=2.0 | 32 | 2.0 | Triplet | 0.4079 | 0.4294 | 0.1502 |
| Triplet-RandNeg | 32 | 1.0 | Triplet | 0.4211 | 0.4240 | 0.1121 |
| Siamese | 32 | 1.0 | Siamese | 0.3921 | 0.3741 | 0.1047 |
| Triplet-HardNeg | 32 | 1.0 | HardNeg | 0.3816 | 0.3821 | 0.1278 |

**Key Findings:**
- Best by P@5: `dim=64` config (0.4500) — higher-dim embeddings capture more structure
- Best NDCG@5: `dim=64` (0.4585) — better ranking quality
- Best Recall@5: `dim=64` (0.1574) — finds more relevant profiles
- Triplet > Siamese (P@5: 0.4211 vs 0.3921) — triplet ranking signal superior for this task
- Review 1 best model (100 epochs, dim=32) remains the overall best at P@5=0.4763

### Files Created (Review 2)
- `src/siamese_model.py` (13KB)
- `src/hard_negative_mining.py` (16KB)
- `src/ablation_study.py` (19KB)
- `src/expand_dataset.py` (5KB)
- `backend/__init__.py`
- `backend/main.py` (10.7KB)
- `backend/database.py` (3.1KB)
- `backend/schemas.py` (4.5KB)
- `backend/ml_engine.py` (11.9KB)
- `frontend/index.html` (44.5KB)
- `frontend/README_frontend.md` (3.4KB)
- `docs/05_Methodology_Review2.md` (29KB)
- `docs/06_Review2_Presentation.html` (47KB)
- `results/ablation_results.json`
- `results/ablation_chart.png`

---

## Generated Artifacts (not in git)

```
data/
  student_profiles.csv   (800 profiles)
  train.csv              (560 profiles)
  val.csv                (120 profiles)
  test.csv               (120 profiles)

models/
  best_model.pth         (179KB, epoch 97, val_loss=0.0615)

results/
  loss_curve.png
  loss_history.json
  tsne_by_role.png
  tsne_by_outcome.png
  similarity_heatmap.png
  evaluation_results.json
  qualitative_example.txt
  ablation_results.json
  ablation_chart.png
```

---

## How to Run

### Full Pipeline (one command)
```bash
python src/run_pipeline.py
```

### Ablation Study
```bash
python src/ablation_study.py
```

### Expand Dataset
```bash
python src/expand_dataset.py
```

### Backend Server
```bash
cd backend
pip install fastapi uvicorn sqlalchemy
uvicorn main:app --reload --port 8000
```

### Frontend
Open `frontend/index.html` directly in any browser. No build step needed.

---

## Environment Notes
- Python 3.13, Windows, PowerShell
- Use `;` not `&&` in PowerShell
- All unicode replaced with ASCII (cp1252 encoding)
- TSNE: use `max_iter=1000` not `n_iter`
- PyTorch CPU only (no CUDA GPU)
