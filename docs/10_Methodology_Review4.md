# DeepCareerMatch — Complete Implementation Methodology (Review 4)

**Project:** DeepCareerMatch: Triplet Network-Based Deep Metric Learning for Personalized Career Profile Matching in Engineering Students  
**Institution:** Aditya University, Department of Computer Science and Engineering  
**Review:** Review 4 | 18 January 2027  
**Stage:** 100% Implementation + Extended Experimental Work + Full-Stack System

---

## 1. Overview of Review 4 (100% Implementation)

Review 4 completes the end-to-end engineering and experimental scope of **DeepCareerMatch**. While Reviews 1–3 established the core Triplet MLP model, ablation study, 800-profile dataset, statistical significance tests, and IEEE paper draft, Review 4 delivers:

1. **Extended Deep Learning Architectures (`src/extended_experiments.py`):**
   - **Feature-Token Multi-Head Attention Triplet Network (`ProfileAttentionEncoder`)**
   - **Unsupervised Reconstruction Autoencoder Baseline (`ProfileAutoencoder`)**
   - **Siamese Contrastive Network (`dim=64`)** alongside the **Production Triplet MLP (`dim=64`)** and **Raw Cosine Baseline**
2. **Per-Role Diagnostic & Subgroup Fairness Audit:**
   - Evaluated precision across all 7 career pathways and across CGPA (`<7.0`, `7.0-8.5`, `>=8.5`) and internship (`Yes`/`No`) subgroups.
3. **FAISS Vector Indexing & Scaling Benchmark (`src/faiss_index.py`):**
   - Replaced linear NumPy scan in live inference with `faiss.IndexFlatIP` over L2-normalized 64-dim embeddings (100% exact top-1 parity with NumPy).
   - Benchmarked single-query latency up to 50,000 profiles (`0.3648 ms` exact `FlatIP`, `0.0929 ms` approximate `IVFFlat`).
4. **Full-Stack Production Portal (`backend/` & `frontend/index.html`):**
   - Auto-seeded SQLite database containing all 800 historical senior profiles (`backend/career_match.db`).
   - HMAC-SHA256 JWT Admin Authentication (`backend/auth.py`) enabling protected senior profile ingestion with live FAISS corpus hot-indexing.
   - Upgraded 6-tab React SPA (`Home`, `Submit Profile`, `Results` with millisecond latency readout, `Analytics`, `Admin`, `About`).
5. **Containerization & Automated Verification (`Dockerfile`, `docker-compose.yml`, `tests/test_end_to_end.py`):**
   - One-command Docker deployment and an automated `pytest` suite covering encoders, neural layers, FAISS parity, auth, and REST API persistence.

---

## 2. Extended Architectures (`src/extended_experiments.py`)

### 2.1 Unsupervised Autoencoder (`ProfileAutoencoder`)
To verify whether supervised metric learning is necessary beyond simple non-linear dimensionality reduction, we implemented a symmetric autoencoder (`22 -> 128 -> 64 -> 128 -> 22`, `22,614` parameters) trained with MSE reconstruction loss for 120 epochs (`Adam lr=1e-3`). At retrieval time, the L2-normalized 64-dim bottleneck vector is used for cosine ranking.

### 2.2 Feature-Token Multi-Head Attention Triplet (`ProfileAttentionEncoder`)
Inspired by tabular Transformer architectures, `ProfileAttentionEncoder` (`56,368` parameters) embeds each of the 22 input scalar features $x_j$ into a 16-dimensional token vector:

$$\mathbf{t}_j = x_j \mathbf{w}_j + \mathbf{b}_j \in \mathbb{R}^{16}, \quad j = 1,\dots,22$$

A 4-head self-attention block with residual `LayerNorm` and feed-forward network models cross-feature interactions (such as `CGPA x DSA x Python x TargetRole`) before flattening and projecting onto the 64-dimensional L2-normalized hypersphere trained via `TripletLoss(margin=1.0)`.

### 2.3 Comparative Benchmark Results (800 Profiles, 120 Test Queries)

| Architecture | Params | P@1 | P@3 | P@5 | P@10 | NDCG@5 | Recall@10 | MRR |
|---|---|---|---|---|---|---|---|---|
| Cosine Baseline | 0 | 0.3250 | 0.3444 | 0.3550 | 0.3675 | 0.3520 | 0.1356 | 0.5171 |
| Autoencoder (`dim=64`) | 22,614 | 0.2917 | 0.3333 | 0.3250 | 0.3100 | 0.3212 | 0.1141 | 0.4888 |
| Siamese Net (`dim=64`) | 15,744 | 0.4167 | 0.3778 | 0.3867 | 0.4025 | 0.3939 | 0.1452 | 0.5269 |
| Triplet MLP (`dim=64`, Prod) | 15,744 | 0.3833 | 0.4361 | 0.4150 | **0.4292** | 0.4130 | **0.1500** | 0.5617 |
| **Attention-Triplet (`dim=64`)** | 56,368 | **0.4417** | **0.4472** | **0.4250** | 0.4100 | **0.4350** | 0.1464 | **0.5988** |

**Key Insights:**
1. **Autoencoder fails retrieval (`P@5 = 0.3250 < 0.3550`):** Unsupervised reconstruction emphasizes high-variance raw features rather than career-outcome separation.
2. **Attention-Triplet leads top-rank quality:** Achieves `+19.7%` P@5, `+23.6%` NDCG@5, and `+15.8%` MRR over baseline.
3. **Triplet MLP offers the best accuracy-to-parameter ratio:** With only `15,744` parameters (3.6x smaller than Attention-Triplet), it achieves the highest `Precision@10` (`0.4292`) and `Recall@10` (`0.1500`) and fast CPU startup/inference.

---

## 3. Per-Role Diagnostic & Subgroup Fairness Audit

### 3.1 Per-Role Precision@5 (`Triplet MLP dim=64` vs. Cosine Baseline)
- **Mobile:** `0.4526` vs `0.2947` (`+53.6%`)
- **Backend:** `0.5263` vs `0.4105` (`+28.2%`)
- **DevOps:** `0.5000` vs `0.4000` (`+25.0%`)
- **Full Stack:** `0.4636` vs `0.4000` (`+15.9%`)
- **Frontend:** `0.5857` vs `0.5857` (`NDCG@5 = 0.5837`)
- **Data Science:** `0.4833` vs `0.5333` (`NDCG@5 = 0.5072`)
- **Higher Studies:** `0.0000` vs `0.0100` — diagnostic inspection shows that standard IR relevance marks `outcome == "Placed"` as relevant, whereas `Higher Studies` profiles primarily terminate in `outcome == "Higher Studies"`.

### 3.2 Subgroup Fairness Audit
Across academic and experience slices on all 120 test profiles:
- `CGPA < 7.0` (`n=36`): Baseline `0.3778` -> Triplet **`0.4611`** (`+22.0%`)
- `CGPA 7.0-8.5` (`n=56`): Baseline `0.3679` -> Triplet **`0.3893`** (`+5.8%`)
- `CGPA >= 8.5` (`n=28`): Baseline `0.3000` -> Triplet **`0.4071`** (`+35.7%`)
- `No Internship` (`n=54`): Baseline `0.2704` -> Triplet **`0.3481`** (`+28.7%`)
- `Has Internship` (`n=66`): Baseline `0.4242` -> Triplet **`0.4697`** (`+10.7%`)

No subgroup experiences regression below baseline; historically disadvantaged subgroups (`No Internship`, `CGPA < 7.0`) gain substantial precision improvements.

---

## 4. FAISS Vector Search & Scaling (`src/faiss_index.py`)

In `backend/ml_engine.py`, corpus embeddings are L2-normalized and indexed inside `FaissProfileIndex` (`faiss.IndexFlatIP`), where inner product equals exact cosine similarity:

| Corpus Size | NumPy Scan (ms) | FAISS `IndexFlatIP` (ms) | FAISS `IndexIVFFlat` (ms) | Parity |
|---|---|---|---|---|
| 800 | 0.0496 | **0.0181** | 0.0146 | 100.0% |
| 5,000 | 0.1727 | **0.0351** | 0.0203 | 100.0% |
| 20,000 | 0.6346 | **0.1152** | 0.0509 | 100.0% |
| 50,000 | 1.3514 | **0.3648** | **0.0929** | 100.0% |

FAISS enables sub-millisecond retrieval even at **50,000 alumni profiles**, while `add_to_corpus()` supports hot-inserting newly registered senior profiles without restarting the server.

---

## 5. Production Backend, Security & Portal Architecture

### 5.1 Database Seeding (`backend/main.py`)
On startup, `_seed_seniors_if_empty()` automatically populates `backend/career_match.db` with all 800 historical profiles from `data/student_profiles.csv` (`is_senior=True`) whenever no senior rows exist yet, ensuring the Admin directory and `/api/stats` immediately reflect the complete dataset.

### 5.2 Admin JWT Authentication (`backend/auth.py`)
- Implements HS256-signed Bearer tokens with configurable secret (`DCM_JWT_SECRET`) and 8-hour TTL using Python's `hmac` + `hashlib` standard library.
- `POST /api/admin/login` verifies credentials and returns a Bearer token.
- `POST /api/admin/profiles` requires a valid Admin Bearer token, persists the senior profile to SQLite, and immediately appends its 64-dim embedding to the live FAISS index.

### 5.3 Full 6-Tab React Portal (`frontend/index.html`)
1. **Home:** Live backend status indicator (`/health`), 800-profile & 64-dim overview.
2. **Submit Profile:** Complete student intake form mapped to `ProfileSubmit` schema.
3. **Results:** Top-5 matched seniors, cosine similarity bars, inference time in milliseconds (`inference_time_ms`), missing skills, and personalized roadmap.
4. **Analytics:** Live dashboard reading `/api/analytics` (5-architecture table, role breakdown, fairness audit, FAISS scaling).
5. **Admin:** JWT login, live paginated SQLite profile directory, and senior profile onboarding into FAISS.
6. **About:** System overview, 22-dim encoding, Triplet formulation, and links.

---

## 6. Deployment & Automated Testing

### 6.1 Docker Packaging
`Dockerfile` and `docker-compose.yml` package Python 3.11, PyTorch, FAISS, FastAPI, SQLite persistence, and all Review 4 models/data into a single `docker compose up --build` deployment exposing port `8000`.

### 6.2 Automated `pytest` Suite (`tests/test_end_to_end.py`)
Verifies:
- 22-dim `StudentProfileEncoder` determinism
- Output shapes and unit-sphere L2 normalization across `ProfileEncoder`, `ProfileAutoencoder`, and `ProfileAttentionEncoder`
- 100% top-K rank and score parity between `FaissProfileIndex` and NumPy cosine similarity
- Full API workflow (`/health`, `/api/roles`, `/api/stats`, `/api/analytics`, `/api/profiles/submit`, `/api/admin/login`, `/api/admin/profiles`, `DELETE /api/profiles/{id}`)
