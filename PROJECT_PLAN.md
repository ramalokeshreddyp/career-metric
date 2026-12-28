# DeepCareerMatch — Complete Project Plan
## Aditya University | Department of Computer Science and Engineering
## B.Tech Final Year Project | 2026–2027

> **Current Status (Updated 18 Jan 2027):** Strictly complete through **Review 4 (100% Implementation + Extended Experiments + Paper Submission/Status)**. Next pending milestone: **Review 5 (03 Feb 2027 — Draft Document)**.

---

## What This Project Is

**DeepCareerMatch** is a Deep Learning-based system that helps junior students find the most relevant senior profiles based on similarity — so they can learn from real career journeys that match their own profile.

The core idea:
- A junior student enters their details (CGPA, skills, projects, internship, target role)
- The system uses a **Triplet Neural Network** to find the most similar successful seniors from a historical database
- It shows what the junior is missing and what path to take

> **This is NOT a simple website. The website is just the interface. The heart is the Deep Learning algorithm.**

---

## Project Identity

| Field | Details |
|---|---|
| **Full Title** | DeepCareerMatch: A Triplet Network-Based Deep Metric Learning Framework for Personalized Student Career Profile Retrieval and Guidance |
| **Short Name** | DeepCareerMatch |
| **Domain** | Artificial Intelligence & Deep Learning |
| **Core Algorithm** | Triplet Neural Network (Deep Metric Learning) |
| **Problem Type** | Profile Similarity Retrieval + Personalized Recommendation |
| **Language** | Python (Deep Learning) + JavaScript (Frontend) |
| **DL Framework** | PyTorch |
| **Backend** | FastAPI + HMAC-JWT + FAISS |
| **Frontend** | React 18 SPA (6 Tabs) |
| **Database** | SQLite (active, 800+ seeded) / PostgreSQL-ready |
| **Repository** | https://github.com/ramalokeshreddyp/career-metric |

---

## What Problem Are We Solving?

Today, students don't get structured career guidance. They rely on:
- Random advice from seniors
- Generic internet articles
- Rule-based placement portals that don't understand individual profiles

**Our solution:**
> Given 500+ historical senior profiles with known career outcomes, we train a Deep Learning model to understand what makes two student profiles "similar." When a junior enters their profile, the system finds the most relevant seniors and gives personalized guidance.

### The Core Research Question
> *"Can a Deep Learning model learn meaningful representations of student career profiles and retrieve historically relevant career journeys better than conventional similarity-based approaches?"*

---

## Why Deep Learning (Not Simple ML)?

| Approach | Why Rejected |
|---|---|
| KNN (K-Nearest Neighbors) | Uses raw distances, doesn't learn what 'similar' means |
| Random Forest | Classification only, can't do similarity retrieval |
| Cosine Similarity (raw) | No learning, just compares surface-level numbers |
| Logistic Regression | Binary classifier, wrong problem type |

**Why Triplet Network?**
- Our problem is: *"How similar are these two profiles?"* — not *"Which class does this belong to?"*
- A Triplet Network learns to place similar profiles **close together** and different profiles **far apart** in an embedding space
- This is called **Deep Metric Learning**

---

## How the Algorithm Works

### Step 1 — Feature Encoding
Every student profile is converted into a 22-number vector:
```
CGPA, backlogs, internship, num_projects, dsa_rating,
python, java, javascript, react, nodejs, sql, mongodb,
cloud, ml, num_certifications, target_role (7 one-hot),
prep_duration, outcome
```

### Step 2 — Triplet Training
We create training triplets:
```
Anchor  = a student profile
Positive = a similar profile (same target role + Placed)
Negative = a dissimilar profile (different role OR Not Placed)
```

The network learns:
```
Distance(Anchor, Positive) + margin < Distance(Anchor, Negative)
```

### Step 3 — Embedding Space
The trained encoder converts any profile into a 32-number embedding vector. Similar profiles cluster together in this space.

### Step 4 — Retrieval
When a junior enters their profile:
- Encode it → get a 32-dim embedding
- Compare with all senior embeddings using cosine similarity
- Return Top-K most similar seniors

### Step 5 — Recommendation
Show the junior:
- Which seniors they are most similar to
- What skills/attributes they are missing
- What path to follow based on placed seniors

---

## Full Project Schedule

| **Stage** | **Date** | **What Happens** | **What We Submit** | **Status** |
|---|---|---|---|---|
| **Title Review** | 17 Sep 2026 | Define domain, problem, title, abstract, objectives | 1-page submission document | DONE |
| **Review 0** | 28 Sep 2026 | Confirm title + Literature Review | Literature review document (12+ papers) | DONE |
| **Review 1** | 12 Oct 2026 | 30% Implementation + Methodology | Code + results + methodology document + slides | DONE |
| **Review 2** | 02 Nov 2026 | 50% Implementation + Methodology | Expanded code + portal backend + ablation study | DONE |
| **Review 3** | 28 Dec 2026 | Research Paper + Consolidated Work | Submitted research paper | DONE |
| **Review 4** | 18 Jan 2027 | 100% Implementation + Full Results | Complete system demo + extended results | DONE |
| **Review 5** | 03 Feb 2027 | Draft Document + Paper | Final project report draft | PENDING |
| **Final Review** | 07 Apr 2027 | Complete Document + Corrections | Corrected final document | PENDING |
| **Documentation** | 12 Apr 2027 | Submit Final Document | Document submitted | PENDING |
| **Viva Voce** | 19–24 Apr 2027 | Final Oral Examination | Project completion | PENDING |

---

## Milestone-by-Milestone Plan

---

### MILESTONE 1 — Title Review (17 Sep 2026)

**What we need to show the guide:**
- We know what domain we are working in
- We have a clear problem statement
- We have a title
- We have a 150-word abstract
- We have 6 measurable objectives

**Document to submit:** `docs/01_Title_Review.md`

**Key content:**
- Domain: AI & Deep Learning
- Title: DeepCareerMatch: A Triplet Network-Based Deep Metric Learning Framework...
- Problem: Career guidance is unstructured; existing systems use rules not learning
- Abstract: What the system does, how it works, how it is evaluated
- Objectives: Feature engineering, architecture study, training, retrieval, evaluation, portal

---

### MILESTONE 2 — Review 0 (28 Sep 2026)

**What we need to show the guide:**
- We have read existing research
- We know what others have done
- We know what gap we are filling
- Our title is confirmed

**Document to submit:** `docs/02_Literature_Review.md`

**Papers to cover:**
1. Chopra et al. (2005) — Siamese Networks (original paper)
2. Schroff et al. (2015) — FaceNet (landmark triplet loss paper)
3. Hoffer & Ailon (2015) — Triplet Networks
4. He et al. (2017) — Neural Collaborative Filtering
5. Zhang et al. (2019) — DL Recommender Survey
6. Qin et al. — Person-Job Fit
7. Wang et al. (2019) — Multi-Similarity Loss
8. Khosla et al. (2020) — Supervised Contrastive Learning
9. Vaswani et al. (2017) — Attention is All You Need
10. Mikolov et al. — Word2Vec (embedding concept)
11. Romero & Ventura — Educational Data Mining
12. TabTransformer papers — Tabular deep learning

**Research gap we identify:**
> Triplet/Siamese Networks have never been applied to structured tabular student career profile data for personalized career guidance. That is our contribution.

---

### MILESTONE 3 — Review 1 (12 Oct 2026)

**What we need to show the guide:**
- 30% of the project is implemented and working
- We have initial experimental results
- We have a methodology document

**What "30% complete" means:**
- Dataset generated ✅
- Preprocessing pipeline working ✅
- Baseline system working ✅
- Triplet Network model trained ✅
- Initial evaluation metrics computed ✅
- Visualizations generated ✅
- Methodology document written ✅
- Presentation slides ready ✅

**Documents to submit:**
- `docs/03_Methodology.md` — How the system is built
- `docs/04_Review1_Presentation.html` — Slides for the review

**Key results to show:**
- Baseline Precision@5: 0.3684
- DL Model Precision@5: 0.4763 (+10.8% improvement)
- Training loss decreasing from 0.70 to 0.08 over 100 epochs
- t-SNE plots showing embedding clusters

---

### MILESTONE 4 — Review 2 (02 Nov 2026)

**What we need to show the guide:**
- ~50% of implementation complete
- More experimental results (ablation study)
- Portal backend working

**What to build:**
1. **Hard Negative Mining** — improve triplet quality during training
2. **Ablation Study** — test different embedding dimensions (16, 32, 64) and margins (0.5, 1.0, 2.0)
3. **Architecture Comparison** — Siamese Network vs Triplet Network (which performs better?)
4. **FastAPI Backend** — REST API endpoints:
   - `POST /submit-profile` — accept junior profile
   - `GET /get-recommendations` — return top-K seniors
   - `GET /profiles` — list all profiles
5. **React Frontend (basic)** — Profile input form
6. **Database** — PostgreSQL for storing profiles
7. **Real data collection** — Begin collecting actual alumni data or expand synthetic dataset to 800+

**New evaluation to run:**
- Precision@K, NDCG@K for multiple K values
- Comparison across different architectures
- Embedding quality visualization (before vs after training)

---

### MILESTONE 5 — Review 3 (28 Dec 2026)

**What we need to show the guide:**
- Research paper drafted and submitted
- All research work consolidated

**Paper structure:**
```
1. Introduction
2. Related Work
3. Problem Formulation
4. Proposed Methodology
   4.1 Feature Representation
   4.2 Triplet Network Architecture
   4.3 Loss Function
   4.4 Retrieval System
5. Experiments
   5.1 Dataset
   5.2 Evaluation Metrics
   5.3 Baseline Comparison
   5.4 Ablation Study
6. Results and Discussion
7. Conclusion and Future Work
References
```

**Target journals/conferences:**
- IEEE Access (open access, strong AI papers)
- Expert Systems with Applications (Elsevier)
- ACM SIGKDD / ECML-PKDD (conferences)

---

### MILESTONE 6 — Review 4 (18 Jan 2027)

**What we need to show the guide:**
- 100% implementation complete
- Full system running end-to-end
- All results finalized

**What to build:**
1. **Complete React Portal**
   - Junior profile input form
   - Results page (top-K senior cards with similarity scores)
   - Gap analysis display
   - Admin dashboard
2. **Complete FastAPI Backend**
   - All endpoints
   - JWT authentication
   - Admin panel
3. **Full Database Integration**
   - PostgreSQL with all tables
   - Profile storage, embedding storage, recommendations table
4. **Model Serving**
   - Load trained encoder, serve embeddings in real-time
5. **Extended Evaluation**
   - Run on full dataset
   - All metrics finalized
   - GNN comparison (if time allows)

---

### MILESTONE 7 — Review 5 (03 Feb 2027)

**What we need to show the guide:**
- Draft of complete project document
- Paper submitted (or submission in progress)

**Project report structure (7 chapters):**
```
Chapter 1: Introduction
Chapter 2: Literature Review
Chapter 3: System Requirements and Design
Chapter 4: Methodology
Chapter 5: Implementation
Chapter 6: Results and Discussion
Chapter 7: Conclusion and Future Work
References + Appendices
```

---

### MILESTONE 8 — Final Review (07 Apr 2027)

**What we need to show the guide:**
- Complete document with corrections applied
- All chapters finalized
- Figures publication-quality

---

### MILESTONE 9 — Documentation (12 Apr 2027)

- Submit final bound document to department
- Submit digital copy
- Submit GitHub repository link

---

### MILESTONE 10 — Viva Voce (19–24 Apr 2027)

**What the examiner will ask:**
- Why this algorithm? Why not Random Forest/KNN?
- What is an embedding? What does it represent?
- How does triplet loss work?
- What is your dataset? How was it collected?
- What is Precision@K? Why not accuracy?
- What is your contribution over existing work?
- Show a live demo of the system

**What we must be ready with:**
- Live working demo (portal running locally)
- All result charts and tables
- Research paper (submitted or accepted)
- Complete 7-chapter document

---

## Complete System Architecture

```
┌────────────────────────────────────────────────────────┐
│                    WEB PORTAL (React.js)               │
│   ┌─────────────────┐    ┌───────────────────────┐    │
│   │  Junior Profile  │    │   Admin Dashboard      │   │
│   │  Input Form      │    │   (Manage Profiles)    │   │
│   └────────┬─────────┘    └───────────────────────┘   │
└────────────┼───────────────────────────────────────────┘
             ↓
┌────────────────────────────────────────────────────────┐
│                 FASTAPI BACKEND                        │
│   POST /submit-profile                                 │
│   GET  /get-recommendations                            │
│   GET  /profiles                                       │
└────────────┬───────────────────────────────────────────┘
             ↓
┌────────────────────────────────────────────────────────┐
│              DEEP LEARNING ENGINE (PyTorch)            │
│                                                        │
│  Raw Profile                                           │
│      → StudentProfileEncoder (22-dim vector)           │
│      → ProfileEncoder (Triplet Network)                │
│      → 32-dim Embedding                                │
│      → Cosine Similarity vs all senior embeddings      │
│      → Ranked Top-K seniors                            │
│      → Gap Analysis (missing skills/attributes)        │
│      → Personalized Recommendation Text               │
└────────────┬───────────────────────────────────────────┘
             ↓
┌────────────────────────────────────────────────────────┐
│              POSTGRESQL DATABASE                       │
│  students | profiles | embeddings | recommendations    │
└────────────────────────────────────────────────────────┘
```

---

## Evaluation Plan (All Milestones)

| Metric | What It Measures | Review 1 | Review 2 | Review 4 |
|---|---|---|---|---|
| Precision@K | Of top-K retrieved, how many are relevant? | Done | Refined | Final |
| Recall@K | Of all relevant, how many retrieved? | Done | Refined | Final |
| NDCG@K | Quality of ranking (position matters) | Done | Refined | Final |
| MRR | How early does first relevant appear? | Done | Refined | Final |
| Training Loss | Is the model learning? | Done | — | Final |
| t-SNE Plot | Do similar profiles cluster? | Done | Refined | Final |
| Ablation Study | Which settings work best? | — | Done | Final |
| End-to-end demo | Does the portal work? | — | Partial | Final |

---

## Tech Stack (Complete)

| Component | Technology | Purpose |
|---|---|---|
| Deep Learning | PyTorch | Model training and inference |
| Data Processing | Pandas, NumPy | Dataset handling |
| Preprocessing | Scikit-learn | Normalization, encoding |
| Visualization | Matplotlib, Scikit-learn TSNE | Embedding plots, heatmaps |
| Backend API | FastAPI + Uvicorn + HMAC-JWT | REST endpoints & auth |
| Vector Search | FAISS (`IndexFlatIP` / `IVFFlat`) | Sub-ms similarity retrieval |
| Frontend | React 18 SPA | 6-tab user & admin interface |
| Database | SQLite (`career_match.db`) / PostgreSQL-ready | Data persistence (800+ profiles) |
| Version Control | GitHub | Code management |

---

## What "Done" Looks Like at Viva

When the examiner arrives, the project is complete when:

- [x] A junior enters their profile in the portal → gets top-5 relevant seniors in under 2 seconds (measured ~3.4 ms via FAISS)
- [x] The system shows what skills the junior is missing vs matched seniors
- [x] Triplet Network Precision@5 is measurably higher than cosine baseline (`p < 0.05` via permutation test)
- [x] A research paper is drafted/submitted (`docs/07_Research_Paper.md` + `docs/09_Paper_Revision_Review4.md`)
- [ ] A complete 7-chapter project report is ready and bound *(Pending: Review 5 on 03 Feb 2027 -> Final Review on 07 Apr 2027)*
- [x] All code is on GitHub with a working README

---

*Plan created: 01 Oct 2026*  
*Last updated: 18 Jan 2027 (Review 4 Complete)*  
*Next update due: Review 5 (03 Feb 2027 — Draft B.Tech Document)*
