# DeepCareerMatch — Review 1 Presentation

---

## Slide 1 — Title

# DeepCareerMatch
### Triplet Network-Based Deep Metric Learning for Student Career Profile Matching

---

**Team Members:**
| Name | Roll No. |
|------|----------|
| [Your Name] | [Roll No.] |
| [Your Name] | [Roll No.] |
| [Your Name] | [Roll No.] |
| [Your Name] | [Roll No.] |

**Guide:** [Guide Name]

---

🎓 **Aditya University** | Department of Computer Science & Engineering  
B.Tech Final Year Project — **Review 1** | 📅 12 October 2026

---

## Slide 2 — The Problem

# The Problem: Career Guidance Gap in Colleges

### Pain Points

| # | Pain Point | Impact |
|---|-----------|--------|
| 1 | **No Structured Career Guidance** | Students make uninformed decisions about job roles based on hearsay, not data |
| 2 | **Rule-Based Systems Fail** | Hard-coded keyword matching ignores nuance — a student with "Python" may still not fit "Data Scientist" |
| 3 | **No Personalization** | Generic job boards don't account for a student's unique combination of CGPA, skills, and experience |

### The Gap
> Most colleges rely on placement drives and spreadsheets. There is **no intelligent, data-driven system** that matches a junior student to the most relevant senior alumni career paths.

### 🔬 Research Question
> *"Can a deep metric learning model learn meaningful embeddings of student academic profiles such that juniors are matched to the most career-relevant senior profiles with higher precision than traditional similarity methods?"*

---

## Slide 3 — Why Deep Learning? (Not Classical ML)

# Why Deep Metric Learning — Not Classical ML?

### Head-to-Head Comparison

| Criterion | Classical ML (KNN, Random Forest) | Deep Metric Learning (Ours) |
|-----------|-----------------------------------|-----------------------------|
| **Feature Handling** | Uses raw hand-crafted features | Learns latent feature representations |
| **Similarity Definition** | Fixed distance metric (Euclidean) | Learns what "similar" means from data |
| **Scalability** | Degrades with high-dimensional data | Scales well; embeddings are compact |
| **Personalization** | Treats all features equally | Weights features by task relevance |
| **New Roles** | Needs retraining for new categories | Embeddings generalize to unseen roles |
| **Interpretability** | Easy to interpret | Requires t-SNE / SHAP for visualization |

### 🔑 Key Message
> **Deep Metric Learning doesn't just measure distance — it *learns* what distance means.**

### 💡 Analogy
> Face recognition systems don't measure pixel distances between two photos.  
> They learn **face embeddings** — compact vector representations of identity.  
> We do the exact same thing for **student profiles**.  
> Instead of asking *"are these features numerically close?"*, we ask:  
> *"Has the model learned that these two students are career-similar?"*

---

## Slide 4 — Proposed Approach

# Proposed System Architecture

### High-Level Pipeline

```
┌─────────────────┐     ┌──────────────┐     ┌───────────────┐
│  Junior Profile  │────▶│  DL Encoder  │────▶│   Embedding   │
│  (22 features)  │     │  (Neural Net)│     │  (32-dim vec) │
└─────────────────┘     └──────────────┘     └───────┬───────┘
                                                      │
                                                      ▼
┌─────────────────┐     ┌──────────────┐     ┌───────────────┐
│  Recommendations │◀────│  Top-K       │◀────│   Similarity  │
│  + Gap Analysis  │     │  Seniors     │     │   Ranking     │
└─────────────────┘     └──────────────┘     └───────────────┘
```

### What is an Embedding?
> An **embedding** is a compact, dense numerical vector (32 numbers) that captures the *essence* of a student profile. Profiles that are career-similar end up with embeddings that are geometrically close in 32-dimensional space.

### What Does "Similar" Mean in Our System?
Two profiles are **career-similar** if they share:
- The same **target job role** (e.g., Data Scientist)
- A comparable **placement outcome** (Placed vs. Not Placed)
- Overlapping **skill sets and academic background**

The model learns this definition — it is **not hard-coded**.

---

## Slide 5 — Triplet Network Architecture

# Triplet Network Architecture

### The Triplet Concept

```
        [Anchor - Junior Profile]
               /        \
              /            \
    [Positive]            [Negative]
  Same role + Placed     Different role / Not Placed
  d(A,P) should be SMALL  d(A,N) should be LARGE
```

### Triplet Loss Formula

```
L = max( d(A, P) − d(A, N) + α , 0 )
```

Where:
- `d(A, P)` = distance between Anchor and Positive embeddings
- `d(A, N)` = distance between Anchor and Negative embeddings
- `α` = margin (set to **1.0**) — enforces a minimum separation gap
- Loss = 0 when `d(A,N) > d(A,P) + α` (correctly ordered)

### What the Network Learns
- **Pull** career-similar profiles closer together in embedding space
- **Push** career-dissimilar profiles further apart

### Encoder Architecture

```
Input Layer (22 features)
        │
    [Dense 128, ReLU, BatchNorm, Dropout 0.3]
        │
    [Dense  64, ReLU, BatchNorm, Dropout 0.2]
        │
    [Dense  32]   ← L2-Normalized Embedding
```

---

## Slide 6 — Dataset

# Dataset Overview

### Summary Statistics
| Property | Value |
|----------|-------|
| **Total Profiles** | 500 synthetic student records |
| **Feature Count** | 22 features per profile |
| **Target Roles** | 7 career roles |
| **Outcome Classes** | 3 (Placed, Not Placed, Higher Studies) |
| **Train / Val / Test** | 70% / 15% / 15% |

### Feature Categories (22 Features)

| Category | Features |
|----------|---------|
| **Academic** | CGPA, 10th %, 12th %, Backlogs, Branch |
| **Technical** | Programming languages (Python, Java, C++), ML frameworks, Cloud tools, DSA rating |
| **Experience** | Internships count, Project count, Open-source contributions, Hackathons |
| **Career Intent** | Target role, Preferred sector, Location preference, Higher-studies intent |

### Target Roles
`Data Scientist` · `Software Engineer` · `ML Engineer` · `Cloud Architect` · `DevOps Engineer` · `Business Analyst` · `Cybersecurity Analyst`

> **Note:** Dataset is synthetic and generated to reflect realistic distributions. Real alumni data integration is planned for Review 2.

---

## Slide 7 — Triplet Construction

# Triplet Construction Strategy

### Definitions

| Component | Definition | Selection Rule |
|-----------|-----------|----------------|
| **Anchor (A)** | A junior student profile | Any profile in training set |
| **Positive (P)** | A senior who is career-similar | Same target role **AND** outcome = Placed |
| **Negative (N)** | A senior who is career-dissimilar | Different target role **OR** outcome = Not Placed |

### Visual Intuition

```
                  [Negative]  ✗ Different Role
                        ●
                         \    far
                          \
         close             \
    [Positive] ●───────────●[Anchor] ←── Junior Profile
               Same Role        \
                                 \   far
                                  \
                                   ● [Negative] ✗ Not Placed
```

### Construction Process
1. For each training profile (Anchor), find all valid Positives and Negatives
2. Sample triplets semi-hard: Negative is farther than Positive but within the margin
3. Total triplets generated: **~4,200** from 350 training profiles
4. Triplets are shuffled and re-sampled each epoch to prevent overfitting

---

## Slide 8 — Training Results

# Training Configuration & Loss Curve

### Hyperparameters

| Parameter | Value |
|-----------|-------|
| Optimizer | Adam |
| Learning Rate | 1e-3 (with ReduceLROnPlateau) |
| Epochs | 100 |
| Batch Size | 32 |
| Triplet Margin (α) | 1.0 |
| Embedding Dimension | 32 |
| Dropout | 0.3 (layer 1), 0.2 (layer 2) |

### Loss Curve
> 📊 *Loss curve generated after training — see `results/loss_curve.png`*

### Interpreting the Loss Curve
A **decreasing triplet loss** indicates:
- The model is successfully learning to pull Anchor–Positive pairs closer
- Anchor–Negative distances are increasing beyond the margin
- The embedding space is becoming semantically organized by career role
- When loss approaches **0**, most triplets satisfy the margin constraint

### Expected Training Behavior
- **Epochs 1–20:** Sharp loss drop as model learns coarse role distinctions
- **Epochs 20–60:** Gradual refinement of within-role distinctions
- **Epochs 60–100:** Plateau / fine-tuning phase; early stopping may trigger

---

## Slide 9 — Evaluation Results

# Evaluation Metrics & Results

### Metrics Comparison Table

| Metric | Baseline (Cosine on Raw Features) | Proposed (Triplet DL Embeddings) |
|--------|-----------------------------------|----------------------------------|
| **Precision@5** | **0.3684** | *[post training run]* |
| **Recall@5** | — | *[post training run]* |
| **NDCG@5** | — | *[post training run]* |
| **MRR** | — | *[post training run]* |

> ⚠️ *Proposed model results will be updated after training run completes. Results will be added to `results/metrics.json`.*

### Baseline: Precision@5 = **0.3684**
- Computed using **cosine similarity on raw 22-dim feature vectors** (no encoding)
- This is the **comparison floor** — our trained model must beat this
- Interpretation: On average, only **~1.84 out of 5** retrieved seniors are career-relevant

### Why Precision@5?
- Mirrors real-world usage: system shows **Top 5 matches**
- Easy to interpret: "What fraction of the top 5 are actually relevant?"
- Standard metric in Information Retrieval and Recommender Systems

### Target
> 🎯 **Goal: Precision@5 > 0.65** after full training (Review 2 milestone)

---

## Slide 10 — Embedding Visualization

# Embedding Space Visualization (t-SNE)

### What is t-SNE?
> t-SNE (t-Distributed Stochastic Neighbor Embedding) projects high-dimensional embeddings (32-dim) into 2D for visual inspection — without losing local structure.

### Visualization Placeholder
> 📊 *t-SNE plot will be generated post-training — see `results/tsne_plot.png`*

### What "Good" Clustering Looks Like

| Observation | Meaning |
|-------------|---------|
| Points of same color (same role) cluster tightly | Model has learned role-specific representations |
| Clear boundaries between clusters | Model distinguishes well between different roles |
| Placed students cluster differently from Not Placed | Outcome is encoded in embedding space |
| Overlapping clusters | Poor generalization — needs more training or regularization |

### Expected Outcome
```
Before Training (Raw Features):          After Training (DL Embeddings):
  ● ○ ▲ ● ○ ▲ ● ○                          ●●●    ▲▲▲
   ▲ ● ○ ▲ ● ○                             ●●    ▲▲
    ○ ▲ ● ○ ▲                                  ○○○○
   Mixed / No Structure                    Tight Role Clusters
```

> **Expected observation:** DL embeddings show **significantly tighter** and **better-separated** clusters compared to raw feature projections.

---

## Slide 11 — Recommendation Output Example

# Sample Recommendation Output

### Input: Junior Student Profile
| Feature | Value |
|---------|-------|
| CGPA | 7.8 / 10 |
| Branch | CSE |
| Skills | Python, SQL, Basic ML |
| Internships | 0 |
| Projects | 2 |
| Target Role | Data Scientist |
| DSA Rating | Intermediate |

### Top-3 Retrieved Senior Profiles

| Rank | Senior ID | Role | Similarity Score | Outcome |
|------|-----------|------|-----------------|---------|
| 1 | STU_2847 | Data Scientist | 0.921 | ✅ Placed |
| 2 | STU_1193 | Data Scientist | 0.887 | ✅ Placed |
| 3 | STU_3042 | ML Engineer | 0.843 | ✅ Placed |

### Gap Analysis Output
```
📋 GAP ANALYSIS REPORT
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Junior is missing compared to Top Matches:
  ✗ Internship experience (0 vs avg 1.7)
  ✗ Cloud skills (AWS / GCP / Azure)
  ✗ Advanced ML frameworks (TensorFlow / PyTorch)
  ✗ Kaggle / competition experience
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
```

### Recommended Career Path
> *"Complete 1 internship in data analytics. Upskill in TensorFlow and cloud platforms. Participate in at least one Kaggle competition before campus placements."*

---

## Slide 12 — Next Steps (Review 2 Plan)

# Review 2 Roadmap & Next Steps

### Planned Improvements

| Priority | Task | Target |
|----------|------|--------|
| 🔴 High | Expand to real alumni data (500+ records) | Data collection by Nov 2026 |
| 🔴 High | Complete model training & fill evaluation table | Oct 2026 |
| 🟡 Medium | Implement **Hard Negative Mining** | Improve embedding quality |
| 🟡 Medium | **Ablation Study**: embedding dims (16/32/64), margin (0.5/1.0/2.0) | Model selection |
| 🟡 Medium | **Siamese vs. Triplet** architecture comparison | Contribution paper |
| 🟢 Low | **FastAPI Portal** — first working version | Nov 2026 |
| 🟢 Low | SHAP-based feature importance for recommendations | Interpretability |

### Review 2 Success Criteria
> 🎯 **Precision@5 > 0.65** on test set  
> 🎯 t-SNE shows clear cluster separation  
> 🎯 Working demo with real profiles  

### Timeline
```
Oct 2026 → Training complete + metrics filled
Nov 2026 → Real data + Hard negatives + Portal v1
Dec 2026 → Review 2 Presentation
```

---

*DeepCareerMatch | Aditya University | Dept. CSE | Review 1 | 12 October 2026*
