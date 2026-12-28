# DeepCareerMatch: Deep Learning Career Profile Matching

A metric-learning career recommendation system that embeds engineering student profiles onto a unit hypersphere so that similar career trajectories (same `target_role` and `Placed` outcome) cluster together. Built with **PyTorch Triplet Networks**, **FastAPI + SQLite**, and a **React SPA**.

**Institution:** Aditya University, Department of Computer Science and Engineering  
**Domain:** Artificial Intelligence & Deep Learning  
**Status:** Complete through **Review 4 (18 Jan 2027) — 100% Implementation**

---

## Project Structure

```
4-2PROJECT/
├── data/
│   ├── student_profiles.csv         # 800 synthetic student profiles
│   ├── train.csv / val.csv / test.csv  # 560 / 120 / 120 split
├── models/
│   ├── best_model.pth               # Review 1 model (dim=32, epoch 97)
│   └── best_model_dim64.pth         # Review 3 production model (dim=64, epoch 129)
├── results/
│   ├── evaluation_results.json      # Review 1 metrics
│   ├── evaluation_results_r3.json   # Review 3 3-way evaluation
│   ├── ablation_results.json        # 10-config ablation results
│   ├── statistical_tests.json       # Bootstrap 95% CI & permutation tests
│   └── *.png                        # Loss curve, ablation chart, t-SNE, heatmap
├── src/
│   ├── generate_dataset.py          # Initial 500-profile generator
│   ├── expand_dataset.py            # Expands corpus to 800 profiles
│   ├── preprocessing.py             # StudentProfileEncoder (22-dim) & splitting
│   ├── baseline.py                  # Raw-feature cosine similarity baseline
│   ├── model.py                     # ProfileEncoder, TripletLoss, TripletNet
│   ├── triplet_dataset.py           # Triplet sampling Dataset
│   ├── train.py / train_dim64.py    # Training scripts (dim=32 / dim=64)
│   ├── siamese_model.py             # SiameseNet + ContrastiveLoss
│   ├── hard_negative_mining.py      # Periodic semi-hard negative mining
│   ├── ablation_study.py            # Controlled ablation across dim, margin, arch
│   ├── evaluate.py / evaluate_dim64.py  # P@K, R@K, NDCG@K, MRR
│   ├── statistical_tests.py         # Bootstrap 95% CI & permutation tests
│   ├── faiss_index.py               # FAISS IndexFlatIP / IVFFlat & latency benchmark
│   ├── extended_experiments.py      # 5-arch benchmark, role breakdown, fairness audit
│   ├── visualize.py                 # t-SNE & pairwise similarity plots
│   ├── recommend.py                 # CLI recommendation & skill-gap engine
│   ├── run_pipeline.py              # End-to-end ML pipeline runner
│   └── final_check.py               # Verification check
├── backend/
│   ├── main.py                      # FastAPI server (SQLite seeding, analytics, admin)
│   ├── auth.py                      # HMAC-SHA256 JWT admin authentication
│   ├── database.py                  # SQLAlchemy + SQLite (`career_match.db`)
│   ├── schemas.py                   # Pydantic request/response models
│   └── ml_engine.py                 # PyTorch + FAISS inference wrapper
├── frontend/
│   └── index.html                   # 6-tab React 18 CDN SPA (zero build step)
├── tests/
│   └── test_end_to_end.py           # Automated pytest end-to-end suite
├── Dockerfile & docker-compose.yml  # Containerized one-command deployment
├── docs/
│   ├── 01_Title_Review.md
│   ├── 02_Literature_Review.md
│   ├── 03_Methodology.md / 05_Methodology_Review2.md / 08_Methodology_Review3.md / 10_Methodology_Review4.md
│   ├── 04_Review1_Presentation.html / 06_Review2_Presentation.html / 07_Review3_Presentation.html / 11_Review4_Presentation.html
│   └── 07_Research_Paper.md & 09_Paper_Revision_Review4.md
├── PROJECT_PLAN.md
├── PROGRESS.md
└── requirements.txt
```

---

## Setup & Running

### 1. Install Dependencies
```bash
pip install -r requirements.txt
pip install -r backend/requirements_backend.txt
```

### 2. Run the ML Pipeline & Review 3 Scripts
```bash
python src/run_pipeline.py
python -u src/ablation_study.py
python -u src/train_dim64.py
python -u src/evaluate_dim64.py
python -u src/statistical_tests.py
python -u src/final_check.py
```

### 3. Run the Live Web Application (Backend + Frontend)
Start the FastAPI backend from the project root (or from `backend/`):
```bash
uvicorn backend.main:app --reload --port 8000
```
API docs are available at `http://localhost:8000/docs`.  
Open `frontend/index.html` directly in your browser (or via any static server) to submit profiles and view live top-5 senior matches, missing skills, and recommended career roadmaps.

---

## Key Verified Results

### Review 1 Benchmark (500 profiles, `dim=32`, 100 epochs)
- **Precision@5:** `0.4763` vs `0.3684` baseline (**+29.3% relative**)
- **NDCG@5:** `0.4743` vs `0.3844` baseline (**+23.4% relative**)
- **Recall@5:** `0.1394` vs `0.0997` baseline (**+39.8% relative**)

### Review 3 Benchmark (800 profiles, `dim=64`, 150 epochs)
- **Precision@5:** `0.4150` vs `0.3550` baseline (**+16.9%**, 95% CI `[0.3667, 0.4633]`, permutation $p = 0.044$)
- **NDCG@5:** `0.4130` vs `0.3520` baseline (**+17.3%**, 95% CI `[0.3644, 0.4637]`, permutation $p = 0.040$)
- **Precision@3:** `0.4361` vs `0.3444` baseline (**+26.6%**)
- **Recall@10:** `0.1500` vs `0.1356` baseline (**+10.6%**)
- **MRR:** `0.5610` vs `0.5158` baseline (**+8.8%**)
