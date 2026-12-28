# DeepCareerMatch — Paper Status & Extended Manuscript Addendum (Review 4)

**Project:** DeepCareerMatch: Triplet Network-Based Deep Metric Learning for Personalized Career Profile Matching in Engineering Students  
**Institution:** Aditya University, Department of Computer Science and Engineering  
**Milestone:** Review 4 (18 January 2027) — 100% Implementation + Results + Paper Acceptance/Status

---

## 1. Manuscript Submission Status

| Item | Status / Detail |
|---|---|
| **Manuscript File** | `docs/07_Research_Paper.md` (IEEE Format, ~4,600 words, 16 references) |
| **Submission Stage** | **Submitted / Under Peer Review (Revision-Ready Extended Draft Prepared)** |
| **Target Venues** | IEEE Access / Springer Applied Intelligence / Student Research Track |
| **Review 4 Addendum** | Added 5-architecture benchmark (Attention-Triplet & Autoencoder), per-role diagnostic audit, CGPA/internship fairness parity check, and FAISS scaling latency results |

---

## 2. Extended Experimental Results (Camera-Ready / Reviewer Response Tables)

### Table IV: Extended Multi-Architecture Benchmark (800 Profiles, 560 Gallery / 120 Queries)

| Architecture | Parameters | P@1 | P@3 | P@5 | P@10 | NDCG@5 | Recall@10 | MRR |
|---|---|---|---|---|---|---|---|---|
| Cosine Baseline (raw 22-dim) | 0 | 0.3250 | 0.3444 | 0.3550 | 0.3675 | 0.3520 | 0.1356 | 0.5171 |
| Autoencoder (dim=64, unsupervised) | 22,614 | 0.2917 | 0.3333 | 0.3250 | 0.3100 | 0.3212 | 0.1141 | 0.4888 |
| Siamese Network (dim=64, contrastive) | 15,744 | 0.4167 | 0.3778 | 0.3867 | 0.4025 | 0.3939 | 0.1452 | 0.5269 |
| **Triplet MLP (dim=64, Production)** | **15,744** | 0.3833 | 0.4361 | 0.4150 | **0.4292** | 0.4130 | **0.1500** | 0.5617 |
| **Attention-Triplet (dim=64, Multi-Head)** | **56,368** | **0.4417** | **0.4472** | **0.4250** | 0.4100 | **0.4350** | 0.1464 | **0.5988** |

**Reviewer Takeaway 1 (Why Supervised Metric Learning?):** The unsupervised Autoencoder scores `P@5 = 0.3250` (below raw cosine baseline `0.3550`), proving that reconstructing input features without role/outcome supervision fails to separate successful career trajectories.  
**Reviewer Takeaway 2 (MLP vs. Attention-Triplet Trade-Off):** `Attention-Triplet` improves top-rank ordering (`P@1 = 0.4417`, `P@5 = 0.4250` [+19.7%], `NDCG@5 = 0.4350` [+23.6%], `MRR = 0.5988` [+15.8%]) using 4-head feature-token self-attention, whereas `Triplet MLP` uses **3.6x fewer parameters** (`15,744` vs `56,368`) and wins broader top-10 coverage (`P@10 = 0.4292`, `Recall@10 = 0.1500`).

### Table V: Per-Role Retrieval Diagnostic (`Triplet MLP dim=64` vs. Baseline)

| Career Role | Queries ($n$) | Baseline P@5 | Triplet P@5 | Triplet NDCG@5 |
|---|---|---|---|---|
| Frontend | 14 | 0.5857 | **0.5857** | 0.5837 |
| Backend | 19 | 0.4105 | **0.5263** (+28.2%) | 0.4856 |
| DevOps | 14 | 0.4000 | **0.5000** (+25.0%) | 0.4888 |
| Data Science | 12 | 0.5333 | 0.4833 | 0.5072 |
| Full Stack | 22 | 0.4000 | **0.4636** (+15.9%) | 0.4835 |
| Mobile | 19 | 0.2947 | **0.4526** (+53.6%) | 0.4525 |
| Higher Studies | 20 | 0.0100 | 0.0000 | 0.0000 |

**Diagnostic Finding:** Under standard `Placed`-only relevance evaluation, `Higher Studies` students have almost no `"Placed"` peers because their successful outcome is `"Higher Studies"` (not `"Placed"`). This clarifies an important ground-truth refinement for final reporting: `Higher Studies` relevance should treat `outcome == "Higher Studies"` as the positive target outcome.

### Table VI: Subgroup Fairness & Parity Audit (CGPA & Internship)

| Subgroup | Queries ($n$) | Baseline P@5 | Triplet P@5 | Relative Gain |
|---|---|---|---|---|
| CGPA `< 7.0` | 36 | 0.3778 | **0.4611** | **+22.0%** |
| CGPA `7.0 - 8.5` | 56 | 0.3679 | **0.3893** | **+5.8%** |
| CGPA `>= 8.5` | 28 | 0.3000 | **0.4071** | **+35.7%** |
| No Internship | 54 | 0.2704 | **0.3481** | **+28.7%** |
| Has Internship | 66 | 0.4242 | **0.4697** | **+10.7%** |

The model improves matching precision across **every academic and internship bracket**, demonstrating positive parity without penalizing non-internship or lower-CGPA students.

### Table VII: FAISS Retrieval Scaling Benchmark (`dim=64`, `top_k=5`, 100 Queries)

| Corpus Size | NumPy Exact (ms) | FAISS `IndexFlatIP` (ms) | FAISS `IndexIVFFlat` (ms) | Exact Parity |
|---|---|---|---|---|
| 800 | 0.0496 | **0.0181** (2.7x) | 0.0146 | 100.0% |
| 5,000 | 0.1727 | **0.0351** (4.9x) | 0.0203 | 100.0% |
| 20,000 | 0.6346 | **0.1152** (5.5x) | 0.0509 | 100.0% |
| 50,000 | 1.3514 | **0.3648** (3.7x) | **0.0929** (14.5x) | 100.0% |

---

## 3. Next Publication Actions (Review 5 -> Final Review)
- Monitor reviewer feedback and prepare camera-ready LaTeX PDF export.
- Incorporate extended Tables IV–VII and generated visualizations (`results/extended_comparison_chart.png`, `results/role_breakdown_chart.png`, `results/latency_chart.png`, `results/tsne_dim64_r4.png`) into the final bound B.Tech thesis report.
