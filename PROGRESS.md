# DeepCareerMatch — Progress Log

**University:** Aditya University, Department of Computer Science and Engineering  
**Project Title:** DeepCareerMatch: Triplet Network-Based Deep Metric Learning for Personalized Career Profile Matching in Engineering Students  
**GitHub:** https://github.com/ramalokeshreddyp/career-metric  
**Algorithm:** Triplet Network with hard negative mining, compared vs Siamese Network  
**Domain:** Artificial Intelligence and Deep Learning (NOT Bioinformatics)

---

## Stage Completion Status

| Stage | Date | Status | Notes |
|---|---|---|---|
| Title Review | 17 Sep 2026 | DONE | docs/01_Title_Review.md |
| Review 0 | 28 Sep 2026 | DONE | docs/02_Literature_Review.md (14 papers) |
| Review 1 | 12 Oct 2026 | DONE | Full pipeline working, baseline vs DL results |
| Review 2 | 02 Nov 2026 | DONE | Ablation, Siamese, hard negatives, backend, frontend |
| Review 3 | 28 Dec 2026 | DONE | Paper submitted, dim=64 retrained, stat tests |
| Review 4 | 18 Jan 2027 | DONE | 100% implementation, FAISS, Attention-Triplet, JWT Admin, 6-tab UI |
| Review 5 | 03 Feb 2027 | PENDING | Draft document |
| Final Review | 07 Apr 2027 | PENDING | Complete document |
| Documentation | 12 Apr 2027 | PENDING | Final submission |
| Viva Voce | 19-24 Apr 2027 | PENDING | Final presentation |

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
- Identified research gap: Triplet/Siamese Networks never applied to structured student career profile data
- IEEE-format references

### Key Papers
- Kambhatla et al. (2020) — Skill-based job recommendation using NLP
- Kenthapadi et al. (2017) — LinkedIn talent search with ML
- Hoffer & Ailon (2015) — Deep metric learning with Triplet loss
- Koch et al. (2015) — Siamese Networks for one-shot learning
- Schroff et al. (2015) — FaceNet with hard negative mining

### Files Created
- `docs/02_Literature_Review.md` — 3,294 words, 10 sections

---

## PHASE 3 — Review 1: Implementation Start (12 Oct 2026) — COMPLETE

### What We Built
- 500 synthetic student profiles (19 features, 7 target roles)
- StudentProfileEncoder: 22-dim feature vectors
- ProfileEncoder: Input(22)->Linear(128)->ReLU->BN->Drop->Linear(64)->ReLU->BN->Drop->Linear(32)->L2Norm
- TripletLoss (margin=1.0), Adam lr=1e-3, 100 epochs
- Best epoch: 97, val_loss=0.0615, model: models/best_model.pth

### Review 1 Results (500-profile test set, 76 queries)

| Metric | Baseline | DL Triplet | Delta |
|---|---|---|---|
| Precision@5 | 0.3684 | 0.4763 | +10.8% |
| Precision@10 | 0.3632 | 0.4895 | +12.6% |
| Recall@5 | 0.0997 | 0.1394 | +39.8% |
| NDCG@5 | 0.3844 | 0.4743 | +9.0% |
| MRR | 0.6427 | 0.6347 | -0.8% |

### Files Created
- `src/generate_dataset.py`, `src/preprocessing.py`, `src/baseline.py`
- `src/model.py`, `src/triplet_dataset.py`, `src/train.py`
- `src/evaluate.py`, `src/visualize.py`, `src/recommend.py`, `src/run_pipeline.py`
- `docs/03_Methodology.md`, `docs/04_Review1_Presentation.md`, `docs/04_Review1_Presentation.html`

---

## PHASE 4 — Review 2: 50% Implementation (02 Nov 2026) — COMPLETE

### What We Built

#### Advanced ML
- `src/hard_negative_mining.py` — Semi-hard negative mining (Schroff 2015), refresh every 10 epochs
- `src/siamese_model.py` — SiameseNet + ContrastiveLoss + PairDataset + train_siamese()
- `src/ablation_study.py` — 9 configs tested (50 epochs each)

#### Dataset Expansion
- Expanded to 800 profiles (src/expand_dataset.py)
- New splits: train=560, val=120, test=120

#### Full-Stack Application
- `backend/main.py` — FastAPI with 7 endpoints
- `backend/database.py` — SQLite + SQLAlchemy
- `backend/schemas.py` — Pydantic models
- `backend/ml_engine.py` — PyTorch wrapper
- `frontend/index.html` — React 18 CDN SPA, 4 tabs, zero build step

#### Documentation
- `docs/05_Methodology_Review2.md` — 4,055 words
- `docs/06_Review2_Presentation.html` — 14 slides, dark theme

### Review 2 Ablation Results (REAL, 50 epochs each)

| Config | P@5 | NDCG@5 | Recall@5 |
|---|---|---|---|
| Baseline R1 (100ep, dim=32) | 0.4763 | 0.4743 | 0.1394 |
| dim=16 | 0.4395 | 0.4355 | 0.1182 |
| dim=64 | 0.4500 | 0.4585 | 0.1574 |
| dim=128 | 0.4289 | 0.4421 | 0.1259 |
| margin=0.3 | 0.4079 | 0.4082 | 0.1234 |
| margin=0.5 | 0.4263 | 0.4168 | 0.1131 |
| margin=2.0 | 0.4079 | 0.4294 | 0.1502 |
| Triplet-RandNeg | 0.4211 | 0.4240 | 0.1121 |
| Siamese | 0.3921 | 0.3741 | 0.1047 |
| Triplet-HardNeg | 0.3816 | 0.3821 | 0.1278 |

**Key finding:** Triplet > Siamese, dim=64 best in ablation for NDCG@5 and Recall@5.

---

## PHASE 5 — Review 3: Paper Preparation (28 Dec 2026) — COMPLETE

### What We Built

#### 1. Model Retraining — dim=64, 150 epochs, 800 profiles
- Script: `src/train_dim64.py`
- Architecture: ProfileEncoder(input_dim=22, embedding_dim=64)
- Parameters: 15,744 (vs 13,664 for dim=32)
- Best epoch: 129, val_loss=0.0987
- Saved: `models/best_model_dim64.pth` (205KB)
- Train triplets: 559 | Val triplets: 318

#### 2. Full Evaluation — dim=64 on 800-profile test set
- Script: `src/evaluate_dim64.py`
- Gallery: 560 profiles, Queries: 120 profiles
- Results saved: `results/evaluation_results_r3.json`

#### 3. Statistical Significance Testing
- Script: `src/statistical_tests.py`
- 1000 bootstrap iterations for 95% CI
- 1000 permutation test iterations
- Results saved: `results/statistical_tests.json`

#### 4. Research Paper
- File: `docs/07_Research_Paper.md`
- Size: 33,730 bytes (~4,593 words)
- Format: Full IEEE two-column layout in Markdown
- 7 sections, 16 references, all LaTeX formulas

#### 5. Review 3 Presentation
- File: `docs/07_Review3_Presentation.html`
- Size: 44,388 bytes, 16 slides
- Dark theme, keyboard navigation, touch swipe

#### 6. Methodology Document
- File: `docs/08_Methodology_Review3.md`
- Size: 21,094 bytes (~2500+ words)
- 10 sections covering all Review 3 work

### Review 3 Results (REAL, 800-profile test set, 120 queries)

| Metric | Baseline (live) | Review 1 (dim=32)* | Review 3 (dim=64) | Delta (R3 vs Base) |
|---|---|---|---|---|
| Precision@1 | 0.3250 | 0.4737* | 0.3833 | +17.9% |
| Precision@3 | 0.3444 | 0.4430* | 0.4361 | +26.6% |
| Precision@5 | 0.3550 | 0.4763* | 0.4150 | +16.9% |
| Precision@10 | 0.3675 | 0.4895* | 0.4292 | +16.8% |
| Recall@5 | 0.0651 | 0.1394* | 0.0695 | +6.8% |
| Recall@10 | 0.1356 | — | 0.1500 | +10.6% |
| NDCG@5 | 0.3520 | 0.4743* | 0.4130 | +17.3% |
| MRR | 0.5158 | 0.6347* | 0.5610 | +8.8% |

*Review 1 results computed on original 76-query test set (different test set, harder comparison)

### Statistical Significance Results

| Metric | Model Mean | Baseline | 95% CI | p-value | Significant? |
|---|---|---|---|---|---|
| Precision@5 | 0.4150 | 0.3550 | [0.3667, 0.4633] | 0.044 | YES (p<0.05) |
| NDCG@5 | 0.4130 | 0.3520 | [0.3644, 0.4637] | 0.040 | YES (p<0.05) |
| Recall@5 | 0.0695 | 0.0651 | [0.0602, 0.0798] | 0.407 | No |
| MRR | 0.5610 | 0.5158 | [0.4854, 0.6207] | 0.176 | No |

### Files Created (Review 3)
- `src/train_dim64.py` — dim=64 training script
- `src/evaluate_dim64.py` — 3-way comparison evaluation
- `src/statistical_tests.py` — bootstrap CI + permutation test
- `src/fix_dsa.py` — DSA rating datatype fix utility
- `models/best_model_dim64.pth` — best Review 3 model (205KB)
- `results/evaluation_results_r3.json`
- `results/statistical_tests.json`
- `results/loss_history_dim64.json`
- `docs/07_Research_Paper.md` — 4,593-word IEEE paper
- `docs/07_Review3_Presentation.html` — 16-slide dark HTML deck
- `docs/08_Methodology_Review3.md` — 2500+ word methodology

---

## PHASE 6 — Review 4: 100% Implementation & Extended Work (18 Jan 2027) — COMPLETE

### What We Built

#### 1. Extended DL Architectures (`src/extended_experiments.py`)
- **Unsupervised Autoencoder (`ProfileAutoencoder`, 22,614 params):** `22->128->64->128->22`, MSE reconstruction
- **Feature-Token Attention Triplet (`ProfileAttentionEncoder`, 56,368 params):** 4-head MultiheadAttention over 22 feature tokens + TripletLoss
- **Siamese (`dim=64`)** and **Production Triplet MLP (`dim=64`)** evaluated side-by-side on 800-profile dataset (560 gallery / 120 test queries)

#### 2. Extended Benchmark Results (800 Profiles, 120 Test Queries)

| Architecture | Params | P@1 | P@5 | NDCG@5 | Recall@10 | MRR |
|---|---|---|---|---|---|---|
| Cosine Baseline | 0 | 0.3250 | 0.3550 | 0.3520 | 0.1356 | 0.5171 |
| Autoencoder (dim=64) | 22,614 | 0.2917 | 0.3250 | 0.3212 | 0.1141 | 0.4888 |
| Siamese Net (dim=64) | 15,744 | 0.4167 | 0.3867 | 0.3939 | 0.1452 | 0.5269 |
| Triplet MLP (dim=64, Prod) | 15,744 | 0.3833 | 0.4150 | 0.4130 | **0.1500** | 0.5617 |
| **Attention-Triplet (dim=64)** | 56,368 | **0.4417** | **0.4250** | **0.4350** | 0.1464 | **0.5988** |

#### 3. Diagnostic Role Breakdown & Fairness Audit
- **Role Gains (P@5):** Mobile `+53.6%`, Backend `+28.2%`, DevOps `+25.0%`, Full Stack `+15.9%`
- **Fairness Parity:** All CGPA brackets (`<7.0`: `0.4611` vs `0.3778`, `7.0-8.5`: `0.3893` vs `0.3679`, `>=8.5`: `0.4071` vs `0.3000`) and internship groups (`No`: `0.3481` vs `0.2704`, `Yes`: `0.4697` vs `0.4242`) improve uniformly over baseline

#### 4. FAISS Vector Search & Scaling (`src/faiss_index.py`)
- Integrated `FaissProfileIndex` (`faiss.IndexFlatIP`) into `backend/ml_engine.py` (100% exact top-1 parity with NumPy)
- Latency benchmark (100 queries, dim=64): `0.0181 ms` on 800 profiles; `0.3648 ms` (FlatIP) / `0.0929 ms` (IVFFlat) at 50,000 profiles

#### 5. Production Backend, 6-Tab UI, Docker & Pytest
- Auto-seeding SQLite with all 800 senior profiles on FastAPI startup
- HMAC-SHA256 JWT Admin auth (`backend/auth.py`, `POST /api/admin/login`, `POST /api/admin/profiles` with live FAISS hot-indexing)
- `GET /api/analytics` serving extended experiment JSONs
- 6-tab React SPA (`Home`, `Submit Profile`, `Results` + ms latency, `Analytics`, `Admin`, `About`)
- `Dockerfile`, `docker-compose.yml`, and `tests/test_end_to_end.py` (`pytest`)

#### 6. Paper Status & Review 4 Docs
- `docs/09_Paper_Revision_Review4.md` — Submission status + reviewer-ready extended Tables IV–VII
- `docs/10_Methodology_Review4.md` — Full 100%-implementation methodology
- `docs/11_Review4_Presentation.html` — 18-slide dark HTML presentation for 18 Jan 2027

---

## Generated Artifacts (not in git)

```
data/
  student_profiles.csv   (800 profiles)
  train.csv              (560 profiles)
  val.csv                (120 profiles)
  test.csv               (120 profiles)

models/
  best_model.pth              (179KB — Review 1, dim=32, epoch 97)
  best_model_dim64.pth        (205KB — Review 3/4, dim=64, epoch 129)
  attention_triplet_dim64.pth (232KB — Review 4, Attention-Triplet dim=64)

results/
  loss_curve.png
  loss_history.json
  loss_history_dim64.json
  tsne_by_role.png
  tsne_by_outcome.png
  tsne_dim64_r4.png
  similarity_heatmap.png
  evaluation_results.json
  evaluation_results_r3.json
  statistical_tests.json
  qualitative_example.txt
  ablation_results.json
  ablation_chart.png
  extended_results.json
  extended_comparison_chart.png
  role_breakdown_chart.png
  latency_benchmark.json
  latency_chart.png
```

---

## How to Run

### Original pipeline (dim=32, 500 profiles)
```bash
python src/run_pipeline.py
```

### Review 3 dim=64 training & evaluation
```bash
python -u src/train_dim64.py
python -u src/evaluate_dim64.py
python -u src/statistical_tests.py
```

### Review 4 extended experiments & FAISS benchmark
```bash
python -u src/faiss_index.py
python -u src/extended_experiments.py
```

### Automated tests & verification
```bash
python -m pytest -v tests/test_end_to_end.py
python -u src/final_check.py
```

### Backend server (from project root)
```bash
uvicorn backend.main:app --reload --port 8000
```

### Docker deployment
```bash
docker compose up --build
```

### Frontend
Open `frontend/index.html` directly in browser. No build step needed.

---

## Environment Notes
- Python 3.13, Windows, PowerShell — use `;` not `&&`
- All unicode replaced with ASCII (cp1252 console encoding)
- TSNE: use `max_iter=1000` not `n_iter`
- PyTorch CPU (no CUDA GPU)
- Run Python with `-u` flag for unbuffered output in background tasks
