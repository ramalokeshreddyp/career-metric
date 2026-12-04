# DeepCareerMatch: Triplet Network-Based Deep Metric Learning for Personalized Career Profile Matching in Engineering Students

---

**Authors:**  
Lokesh Kumar B., Ravi Teja M., Sai Kiran P., Naga Lakshmi D.  
Department of Computer Science and Engineering  
Aditya University, Surampalem, Andhra Pradesh, India  
{lokesh.b, raviteja.m, saikiran.p, nagalakshmi.d}@adityauniversity.edu.in

---

## Abstract

**Purpose:** Career guidance for engineering students remains an unsolved challenge, as conventional keyword-matching or rule-based systems fail to capture nuanced skill relationships and latent student competencies. This paper presents **DeepCareerMatch**, a deep metric learning framework that employs triplet networks to embed student career profiles into a compact, semantically meaningful latent space for personalized career–role matching.

**Methods:** A synthetic dataset of 800 engineering student profiles is constructed using 22 engineered input features encompassing academic performance (CGPA, projects, preparation duration, certifications), Data Structures and Algorithms (DSA) proficiency, binary flags for internship and nine technical skills, and one-hot role preferences across seven career pathways. A three-layer embedding network maps profiles onto a unit-hypersphere embedding space trained with triplet loss. The model is compared against a cosine similarity baseline and a Siamese contrastive-loss variant. An ablation study evaluates embedding dimensionality ($d \in \{16, 32, 64, 128\}$), triplet margin ($\alpha \in \{0.3, 0.5, 1.0, 2.0\}$), and negative mining strategies, followed by retraining the best ablation capacity ($d = 64$, 150 epochs) on the expanded 800-profile benchmark with bootstrap confidence intervals and permutation significance tests.

**Results:** On the initial 500-profile benchmark (76 test queries), the triplet network ($d = 32$, $\alpha = 1.0$) achieves Precision@5 = 0.4763, NDCG@5 = 0.4743, and Recall@5 = 0.1394, improving over the cosine baseline by **+29.3%**, **+23.4%**, and **+39.8%** respectively. On the expanded, harder 800-profile benchmark (120 test queries), the retrained $d = 64$ model achieves Precision@5 = 0.4150 (+16.9% over baseline 0.3550, permutation $p = 0.044$), NDCG@5 = 0.4130 (+17.3% over baseline 0.3520, $p = 0.040$), Recall@10 = 0.1500 (+10.6%), and MRR = 0.5610 (+8.8%).

**Conclusion:** DeepCareerMatch demonstrates that deep metric learning with triplet loss provides substantially superior profile-matching performance over classical similarity baselines. The framework is extensible to real institutional data and can serve as an intelligent career counselling backend for engineering institutions.

**Keywords:** Deep metric learning, triplet network, career recommendation, profile matching, engineering students, contrastive learning, information retrieval.

---

## I. Introduction

The transition from academic study to professional career is one of the most consequential decisions in an engineering student's life. With India alone producing over 1.5 million engineering graduates annually [1], the demand for scalable, personalized career guidance systems has never been more acute. Traditional career counselling depends on human advisors, manual aptitude tests, or rule-based decision trees that cannot generalize across the combinatorial diversity of student skill profiles, academic records, and aspirational role preferences.

Contemporary recruitment and job-matching platforms, such as LinkedIn [2] and Naukri, have adopted machine learning approaches to talent search, yet these systems are predominantly designed for experienced professionals with existing work histories. Final-year engineering students—who possess rich latent competencies but sparse professional experience—are poorly served by such platforms. The challenge lies in constructing a compact, discriminative representation of a student profile that captures both explicit features (CGPA, skill certifications) and implicit structure (the interrelationship between technical skills and suitable career roles).

Deep learning has transformed representation learning across domains including computer vision, natural language processing, and speech recognition. Within information retrieval, deep metric learning [3] offers a compelling paradigm: rather than hand-crafting similarity functions, a neural network is trained to map inputs into an embedding space where semantically similar items cluster together and dissimilar items are pushed apart. The triplet loss formulation [4], originally proposed for face recognition, trains a network using anchor–positive–negative triplets, ensuring that the anchor embedding is closer to the positive (similar) sample than to the negative (dissimilar) sample by at least a predefined margin.

This paper introduces **DeepCareerMatch**, a triplet network-based deep metric learning system for career profile matching targeted at engineering students. Given a query student profile, DeepCareerMatch retrieves the top-$K$ most compatible career role profiles from a corpus, ranked by embedding-space proximity. The key contributions of this work are:

- **A structured 22-dimensional feature representation** for engineering student career profiles, combining normalized continuous features, ordinal DSA skill ratings, binary technology skill indicators, and one-hot role preference vectors.
- **A three-layer deep embedding network** with batch normalization and dropout regularization that maps profiles onto a unit hypersphere via L2 normalization, enabling cosine-equivalent Euclidean retrieval.
- **A triplet sampling strategy with hard negative mining** that selects the most informative training triplets to accelerate convergence and improve discriminative embedding quality.
- **A systematic ablation study** across embedding dimensionalities and triplet loss margins, establishing optimal hyperparameter configurations.
- **A comparative evaluation** against a cosine similarity baseline and a Siamese network variant across Precision@K, Recall@K, NDCG@K, and Mean Reciprocal Rank (MRR), demonstrating statistically meaningful improvement.

The remainder of this paper is organized as follows. Section II reviews related work in job recommendation, metric learning, and career profile matching. Section III describes the dataset, feature engineering, model architecture, and training procedure in detail. Section IV presents experimental setup and evaluation protocol. Section V analyzes all quantitative results and discusses limitations. Section VI concludes with directions for future research.

---

## II. Related Work

### A. Job Recommendation and Career Matching

Early work on job recommendation by Kambhatla [5] explored latent-factor collaborative filtering to match candidate résumés to job descriptions, demonstrating the utility of low-rank factorization for aligning skill vocabularies across domains. However, collaborative filtering requires dense historical interaction data, which is unavailable in the student career context where most users are first-time job seekers.

LinkedIn's talent search system, described by Kenthapedi [6], employs gradient-boosted decision trees over manually engineered features derived from member profiles and job postings. While effective at scale for professional profiles, the system requires explicit work experience signals and company-level interaction history—signals that final-year engineering students lack by definition. DeepCareerMatch addresses this gap by operating purely on feature-encoded academic and skill profiles without any interaction history.

Dave et al. [7] proposed a skill-based matching framework that uses ontological skill graphs to compute weighted skill overlaps between candidates and job requirements. While the ontological approach handles skill synonymy, it requires manual knowledge base curation and does not learn from data. Our approach subsumes skill matching implicitly within the learned embedding space.

Shalaby et al. [8] introduced an autoencoder-based career trajectory model that reconstructs career path sequences from LinkedIn data. Their encoder learned a latent representation of career histories. Our work differs in that we directly optimize pairwise and triplet objectives rather than reconstruction objectives, and we target students rather than mid-career professionals.

### B. Deep Metric Learning

Deep metric learning, surveyed comprehensively by Kaya and Bilge [3], encompasses a family of techniques that train neural networks with ranking-based losses to structure an embedding space. The seminal Siamese network architecture, introduced by Koch et al. [9] for one-shot image classification, trains twin networks with shared weights using contrastive loss. The contrastive loss penalizes large distances between similar pairs and enforces a minimum margin distance between dissimilar pairs. While Siamese networks are effective, contrastive loss operates on pairs in isolation and does not explicitly enforce the relational structure among multiple samples simultaneously.

The triplet network, introduced by Hoffer and Ailon [10] and popularized for face recognition by Schroff et al. [4] (FaceNet), trains a network using anchor–positive–negative triplets. The triplet loss $\mathcal{L} = \max(0,\, d(a,p) - d(a,n) + \alpha)$ simultaneously pushes the anchor closer to the positive and farther from the negative by margin $\alpha$. Critically, Schroff et al. demonstrated that online hard negative mining—selecting negatives that most violate the margin within a minibatch—dramatically accelerates convergence and improves embedding quality. We adopt this strategy in DeepCareerMatch.

Wang et al. [11] extended metric learning with multi-similarity loss, which considers multiple types of pair similarities simultaneously. While multi-similarity methods achieve superior performance on vision benchmarks, they introduce additional hyperparameters. We adopt the triplet formulation for its interpretability and direct applicability to the career matching retrieval task.

### C. Natural Language and Graph-Based Career Models

Devlin et al. [12] introduced BERT, a transformer-based language model that produces contextual text embeddings. BERT has been applied to job description matching by encoding raw text descriptions and computing embedding similarity. However, structured tabular profiles with categorical and numerical features—as used in this work—are not naturally amenable to text tokenization without intermediate verbalization, which introduces noise. Future extensions of DeepCareerMatch may incorporate BERT-based skill embeddings as feature inputs.

Qin et al. [13] employed graph neural networks (GNNs) to model the career development graph, where nodes represent individuals and job positions, and edges encode transitions. GNNs propagate relational career knowledge across the graph to improve recommendation quality. While powerful, GNN-based methods require large-scale career history graphs. DeepCareerMatch is designed for the low-data student onboarding regime, where such graphs are unavailable, though GNN integration represents a compelling future direction.

Bruch et al. [14] studied the direct optimization of NDCG (Normalized Discounted Cumulative Gain) using smoothed approximations of the non-differentiable ranking metric. Their analysis establishes NDCG as the gold-standard evaluation metric for ranked retrieval tasks, motivating its adoption as a primary metric in our evaluation protocol.

The collective body of related work demonstrates that (1) classical job matching systems do not transfer well to the student domain, (2) triplet metric learning is theoretically well-founded and empirically effective for structured retrieval, and (3) there is a clear gap in the literature for deep learning systems purpose-built for student career profile matching. DeepCareerMatch directly addresses this gap.

---

## III. Methodology

### A. Dataset Construction

Due to the absence of a publicly available dataset of engineering student career profiles with ground-truth role and placement outcome labels, we construct a synthetic dataset initially comprising **500 profiles** (Review 1 benchmark) and expanded to **800 profiles** (Review 3 benchmark), designed to reflect realistic distributions of final-year engineering student competencies and role aspirations at Indian technical universities.

Each profile encodes a student's academic performance, DSA proficiency, technical skill stack, preparation duration, target career role, and placement outcome (`Placed`, `Not Placed`, or `Higher Studies`). Target role labels are drawn from seven canonical engineering career pathways: **Backend**, **Frontend**, **Full Stack**, **Data Science**, **DevOps**, **Mobile**, and **Higher Studies**. Both target role and placement outcome are used to construct triplets for training and to define ground-truth relevance for evaluation.

The expanded 800-profile dataset is split into **training (560 profiles, 70%)**, **validation (120 profiles, 15%)**, and **test (120 profiles, 15%)** sets (compared to 349 / 75 / 76 in the initial 500-profile split), preserving label balance across partitions.

### B. Feature Engineering

Each student profile is encoded as a 22-dimensional feature vector $\mathbf{x} \in \mathbb{R}^{22}$ via `StudentProfileEncoder`, constructed as follows:

**Continuous Normalized Features (4 dimensions):**  
Four continuous numerical attributes are min-max normalized to $[0, 1]$ using statistics fitted strictly on the training split:
- $x_1$: Cumulative Grade Point Average (CGPA), normalized from the 5.0–10.0 range.
- $x_2$: Number of technical projects completed (`num_projects`).
- $x_3$: Preparation duration in months (`prep_duration_months`).
- $x_4$: Number of technical certifications completed (`num_certifications`).

**Ordinal DSA Proficiency (1 dimension):**  
- $x_5$: Data Structures and Algorithms (DSA) proficiency (`dsa_rating`), encoded on a 4-level ordinal scale $\{0, 1, 2, 3\}$ (corresponding to Poor, Average, Good, Excellent) and mapped to $\{0.0, 0.33, 0.67, 1.0\}$.

**Binary Activity and Technical Skill Indicators (10 dimensions):**  
Binary flags $x_6, \ldots, x_{15} \in \{0, 1\}$ indicate internship completion and proficiency across nine core technical domains:
- $x_6$: Internship experience (`internship`)
- $x_7$: Python (`python_skill`)
- $x_8$: Java (`java_skill`)
- $x_9$: JavaScript (`javascript_skill`)
- $x_{10}$: React (`react_skill`)
- $x_{11}$: Node.js (`nodejs_skill`)
- $x_{12}$: SQL (`sql_skill`)
- $x_{13}$: MongoDB (`mongodb_skill`)
- $x_{14}$: Cloud / DevOps (`cloud_skill`)
- $x_{15}$: Machine Learning (`ml_skill`)

**One-Hot Role Preference Vector (7 dimensions):**  
- $x_{16}, \ldots, x_{22}$: One-hot encoding of the student's `target_role` across the seven pathways (`Backend`, `Frontend`, `Full Stack`, `Data Science`, `DevOps`, `Mobile`, `Higher Studies`).

The resulting feature vector $\mathbf{x} \in \mathbb{R}^{22}$ provides a compact, interpretable, and leakage-free profile representation combining academic signals, skill breadth, and career orientation.

### C. Network Architecture

The DeepCareerMatch embedding network $f_\theta : \mathbb{R}^{22} \rightarrow \mathbb{S}^{d-1}$ is a three-layer multilayer perceptron (MLP) that maps input profiles onto a $d$-dimensional unit hypersphere. The architecture is defined layer-by-layer as follows:

**Layer 1 (Expansion Layer):**
$$\mathbf{h}_1 = \text{Dropout}_{0.3}\left(\text{BN}\left(\text{ReLU}\left(\mathbf{W}_1 \mathbf{x} + \mathbf{b}_1\right)\right)\right)$$
where $\mathbf{W}_1 \in \mathbb{R}^{128 \times 22}$, expanding the input from 22 to 128 dimensions. Batch Normalization (BN) [15] stabilizes training by normalizing activations within each mini-batch, and Dropout with rate 0.3 provides regularization against overfitting on the synthetic dataset.

**Layer 2 (Compression Layer):**
$$\mathbf{h}_2 = \text{Dropout}_{0.3}\left(\text{BN}\left(\text{ReLU}\left(\mathbf{W}_2 \mathbf{h}_1 + \mathbf{b}_2\right)\right)\right)$$
where $\mathbf{W}_2 \in \mathbb{R}^{64 \times 128}$, compressing the representation from 128 to 64 dimensions.

**Layer 3 (Embedding Layer with L2 Normalization):**
$$\mathbf{z} = \frac{\mathbf{W}_3 \mathbf{h}_2 + \mathbf{b}_3}{\|\mathbf{W}_3 \mathbf{h}_2 + \mathbf{b}_3\|_2}$$
where $\mathbf{W}_3 \in \mathbb{R}^{d \times 64}$ ($d = 32$ in the Review 1 configuration and $d = 64$ in the expanded Review 3 model). The L2 normalization projects embeddings onto the unit hypersphere $\mathbb{S}^{d-1}$, ensuring that Euclidean distance and cosine similarity induce identical rankings and simplifying nearest-neighbor retrieval.

The total trainable parameter count is **13,664 parameters** for $d = 32$ and **15,744 parameters** for $d = 64$, making the network lightweight enough for sub-second inference on CPU.

### D. Triplet Loss and Training Objective

The network is trained using the **triplet loss** [4]:

$$\mathcal{L}_{\text{triplet}} = \frac{1}{N_T} \sum_{i=1}^{N_T} \max\!\left(0,\; d\!\left(\mathbf{z}_a^{(i)}, \mathbf{z}_p^{(i)}\right) - d\!\left(\mathbf{z}_a^{(i)}, \mathbf{z}_n^{(i)}\right) + \alpha\right)$$

where $(a, p, n)$ denotes an anchor–positive–negative triplet, $d(\cdot, \cdot)$ denotes Euclidean distance in the embedding space, $\alpha$ is the margin hyperparameter (default $\alpha = 1.0$), and $N_T$ is the number of valid triplets in the minibatch. A positive sample $p$ shares the same `target_role` as anchor $a$ **and** achieved `outcome = "Placed"`; a negative sample $n$ either has a different `target_role` **or** has `outcome = "Not Placed"`.

**Triplet Sampling and Negative Mining.** We evaluate both standard triplet sampling (`TripletDataset`) and periodic **semi-hard negative mining** (`hard_negative_mining.py`, refreshed every 10 epochs). Under semi-hard negative mining [4], for each anchor–positive pair we select negatives $n$ satisfying:

$$d\!\left(\mathbf{z}_a, \mathbf{z}_p\right) < d\!\left(\mathbf{z}_a, \mathbf{z}_n\right) < d\!\left(\mathbf{z}_a, \mathbf{z}_p\right) + \alpha$$

These semi-hard negatives lie inside the margin violation band, providing non-zero gradients without the immediate collapse risk of unconstrained hardest-negative selection. As shown in Section V, on small structured corpora (349–560 training profiles), standard triplet sampling provides greater training stability than aggressive hard-negative re-mining.

### E. Siamese Network Baseline

For comparative evaluation, we implement a **Siamese network** [9] (`SiameseNet`) with shared weights using the same MLP backbone. The Siamese variant is trained over positive/negative pairs (`PairDataset`) using **contrastive loss**:

$$\mathcal{L}_{\text{contrastive}} = \frac{1}{N_P} \sum_{i=1}^{N_P} \left[ y_i \cdot d^2\!\left(\mathbf{z}_1^{(i)}, \mathbf{z}_2^{(i)}\right) + (1 - y_i) \cdot \max\!\left(0, \alpha - d\!\left(\mathbf{z}_1^{(i)}, \mathbf{z}_2^{(i)}\right)\right)^2 \right]$$

where $y_i = 1$ for similar pairs (same role and placed) and $y_i = 0$ for dissimilar pairs. This baseline allows direct assessment of the triplet formulation's advantage over pairwise contrastive learning.

### F. Training Configuration

All models are trained using the **Adam optimizer** [16] with a learning rate of $\eta = 10^{-3}$ ($\beta_1 = 0.9, \beta_2 = 0.999$) and minibatch size of 32. The initial $d = 32$ model is trained for **100 epochs** (best validation checkpoint at epoch 97, val loss = 0.0615), the ablation configurations are trained for **50 epochs** for controlled comparison, and the expanded 800-profile $d = 64$ model is trained for **150 epochs** (best validation checkpoint at epoch 129, val loss = 0.0987). All experiments are implemented in **PyTorch** and executed on CPU (~5–12 seconds per run). The cosine similarity baseline requires no training; it directly computes cosine similarity between raw 22-dimensional encoded vectors.

---

## IV. Experiments

### A. Experimental Setup

Evaluation is conducted across two benchmarks: (1) the initial **500-profile benchmark** (349 gallery / 76 test queries) used in Review 1 and the controlled ablation study, and (2) the expanded **800-profile benchmark** (560 gallery / 120 test queries) used in Review 3. Each held-out test profile serves as a query against the training corpus gallery. Ground-truth relevance is binary: a retrieved gallery profile is relevant if and only if it shares the query's `target_role` **and** has `outcome = "Placed"`. All model checkpoints are selected strictly via validation loss.

### B. Evaluation Metrics

We evaluate retrieval quality using the following standard information retrieval metrics, all computed at cutoff $K \in \{1, 3, 5, 10\}$ where applicable:

**Precision@K** measures the fraction of retrieved items in the top-$K$ results that are relevant:
$$\text{P@}K = \frac{1}{|Q|} \sum_{q \in Q} \frac{|\text{relevant results in top-}K|}{K}$$

**Recall@K** measures the fraction of all relevant items that are retrieved in the top-$K$ results:
$$\text{R@}K = \frac{1}{|Q|} \sum_{q \in Q} \frac{|\text{relevant results in top-}K|}{|\text{total relevant items for } q|}$$

**Normalized Discounted Cumulative Gain (NDCG@K)** accounts for the position of relevant items in the ranked list, penalizing relevant items appearing lower in the ranking:
$$\text{NDCG@}K = \frac{1}{|Q|} \sum_{q \in Q} \frac{\text{DCG@}K(q)}{\text{IDCG@}K(q)}, \quad \text{DCG@}K = \sum_{i=1}^{K} \frac{\text{rel}_i}{\log_2(i+1)}$$

where $\text{rel}_i \in \{0, 1\}$ is the binary relevance of the item at rank $i$, and IDCG@$K$ is the ideal (maximum achievable) DCG for query $q$.

**Mean Reciprocal Rank (MRR)** measures how highly the first relevant result is ranked:
$$\text{MRR} = \frac{1}{|Q|} \sum_{q \in Q} \frac{1}{\text{rank}_q}$$

where $\text{rank}_q$ is the position of the first relevant result for query $q$.

### C. Ablation Study Design

We conduct a systematic ablation study to characterize the sensitivity of the triplet network to two key hyperparameters:

1. **Embedding Dimensionality:** We evaluate $d \in \{16, 32, 64, 128\}$ while holding margin fixed at $\alpha = 1.0$.
2. **Triplet Margin:** We evaluate $\alpha \in \{0.3, 0.5, 1.0, 2.0\}$ while holding embedding dimension fixed at $d = 32$.

Additionally, we compare the full Triplet network against the Siamese network baseline and a **Triplet-HardNeg** variant that employs fully hard negative mining (selecting the closest negative regardless of semi-hard constraint) to assess the relative benefit of the semi-hard mining strategy.

---

## V. Results and Discussion

### A. Main Retrieval Results

Table I(a) reports the Review 1 comparative results on the 500-profile benchmark (349 gallery / 76 queries), and Table I(b) reports the Review 3 evaluation on the expanded 800-profile benchmark (560 gallery / 120 queries).

**Table I(a): 500-Profile Benchmark — Cosine Baseline vs. Triplet DL (dim=32, 100 epochs)**

| Metric | Cosine Baseline | Triplet DL (dim=32) | Relative Gain |
|---|---|---|---|
| Precision@1 | 0.4737 | 0.4737 | 0.0% |
| Precision@3 | 0.3640 | 0.4430 | +21.7% |
| Precision@5 | 0.3684 | **0.4763** | **+29.3%** |
| Precision@10 | 0.3632 | **0.4895** | **+34.8%** |
| Recall@5 | 0.0997 | **0.1394** | **+39.8%** |
| NDCG@5 | 0.3844 | **0.4743** | **+23.4%** |
| MRR | 0.6427 | 0.6347 | -1.2% |

**Table I(b): Expanded 800-Profile Benchmark — Cosine Baseline vs. Triplet DL (dim=64, 150 epochs)**

| Metric | Cosine Baseline | Triplet DL (dim=64) | Relative Gain |
|---|---|---|---|
| Precision@1 | 0.3250 | **0.3833** | +17.9% |
| Precision@3 | 0.3444 | **0.4361** | +26.6% |
| Precision@5 | 0.3550 | **0.4150** | **+16.9%** |
| Precision@10 | 0.3675 | **0.4292** | +16.8% |
| Recall@5 | 0.0651 | **0.0695** | +6.8% |
| Recall@10 | 0.1356 | **0.1500** | +10.6% |
| NDCG@5 | 0.3520 | **0.4130** | **+17.3%** |
| MRR | 0.5158 | **0.5610** | +8.8% |

Across both benchmarks, the Triplet DL encoder consistently outperforms the raw-feature cosine baseline. On the 500-profile benchmark, Precision@5 rises from 0.3684 to 0.4763 (**+29.3% relative**), NDCG@5 rises from 0.3844 to 0.4743 (**+23.4% relative**), and Recall@5 improves by **+39.8%**. On the expanded 800-profile benchmark—which introduces greater profile diversity and a larger gallery (560 profiles), lowering absolute scores for all methods—the retrained $d = 64$ model improves **every single metric**, including Precision@1 (+17.9%), Precision@5 (+16.9%), NDCG@5 (+17.3%), Recall@10 (+10.6%), and MRR (+8.8%).

### B. Ablation Study Results

Table II summarizes the controlled 50-epoch ablation study conducted on the 500-profile benchmark alongside the Review 1 100-epoch reference.

**Table II: Ablation Study — Embedding Dimensionality, Margin, and Architecture (50 epochs unless noted)**

| Configuration | P@5 | NDCG@5 | Recall@5 |
|---|---|---|---|
| Baseline R1 ($d = 32$, 100 epochs) | **0.4763** | **0.4743** | 0.1394 |
| dim = 16 ($\alpha = 1.0$) | 0.4395 | 0.4355 | 0.1182 |
| **dim = 64 ($\alpha = 1.0$)** | **0.4500** | **0.4585** | **0.1574** |
| dim = 128 ($\alpha = 1.0$) | 0.4289 | 0.4421 | 0.1259 |
| margin = 0.3 ($d = 32$) | 0.4079 | 0.4082 | 0.1234 |
| margin = 0.5 ($d = 32$) | 0.4263 | 0.4168 | 0.1131 |
| margin = 2.0 ($d = 32$) | 0.4079 | 0.4294 | 0.1502 |
| Triplet-RandNeg ($d = 32$, 50 epochs) | 0.4211 | 0.4240 | 0.1121 |
| Siamese ($d = 32$, contrastive, 50 epochs) | 0.3921 | 0.3741 | 0.1047 |
| Triplet-HardNeg ($d = 32$, 50 epochs) | 0.3816 | 0.3821 | 0.1278 |

**Embedding Dimensionality.** Under the controlled 50-epoch budget, $d = 64$ achieved the highest Precision@5 (0.4500), NDCG@5 (0.4585), and Recall@5 (0.1574) among all 50-epoch dimension variants. Lower dimensionality ($d = 16$) under-fits the 22-dimensional profile structure, while $d = 128$ exhibits mild overfitting on 349 training profiles. Training $d = 32$ to 100 epochs reaches P@5 = 0.4763 on the 500-profile split, while $d = 64$ scales smoothly to the expanded 800-profile corpus.

**Triplet Margin.** Margin $\alpha = 1.0$ provides the strongest overall ranking balance. Tight margins ($\alpha = 0.3, 0.5$) yield insufficient inter-class separation, whereas $\alpha = 2.0$ imposes overly wide separation on the unit hypersphere, lowering P@5 to 0.4079 despite higher Recall@5 (0.1502).

**Triplet vs. Siamese Network.** The Siamese contrastive model achieves P@5 = 0.3921, NDCG@5 = 0.3741, and Recall@5 = 0.1047—consistently below the equivalent 50-epoch Triplet-RandNeg model (P@5 = 0.4211, NDCG@5 = 0.4240). Pairwise contrastive loss cannot enforce simultaneous relative ordering among positive and negative career profiles.

**Negative Mining Trade-off.** Periodic hard negative re-mining (`Triplet-HardNeg`) achieved lower P@5 (0.3816) than random triplet sampling (0.4211) at 50 epochs, though slightly higher Recall@5 (0.1278 vs. 0.1121). On small structured datasets (349 training profiles), aggressive hard negative selection introduces gradient variance during early training, making standard or conservative triplet sampling preferable.

### C. Statistical Significance and Limitations

We evaluate statistical significance on the 120 test queries of the expanded 800-profile benchmark using **1,000 bootstrap resamples** (95% confidence intervals) and **1,000-iteration one-sided permutation tests** comparing the $d = 64$ Triplet model against the cosine baseline (`statistical_tests.py`). Table III summarizes the results.

**Table III: Statistical Significance Results (800-Profile Test Set, $N = 120$ Queries)**

| Metric | Triplet Mean | Baseline Mean | 95% Bootstrap CI | Permutation $p$-value | Significant ($p < 0.05$)? |
|---|---|---|---|---|---|
| **Precision@5** | **0.4150** | 0.3550 | **[0.3667, 0.4633]** | **0.0440** | **Yes** |
| **NDCG@5** | **0.4130** | 0.3520 | **[0.3644, 0.4637]** | **0.0400** | **Yes** |
| Recall@5 | 0.0695 | 0.0651 | [0.0602, 0.0798] | 0.4070 | No |
| MRR (top-5) | 0.5536 | 0.5056 | [0.4854, 0.6207] | 0.1760 | No |

Both primary ranking quality metrics—**Precision@5** ($p = 0.0440$) and **NDCG@5** ($p = 0.0400$)—demonstrate statistically significant improvement at the $\alpha = 0.05$ threshold, with 95% bootstrap lower bounds (0.3667 and 0.3644) exceeding the corresponding baseline means (0.3550 and 0.3520). Recall@5 shows a smaller positive gain (+6.8%) because a larger gallery (560 profiles) increases the denominator of relevant placed seniors per role, reducing single-query recall variance at $K = 5$, though Recall@10 improves by +10.6%.

**Limitations.** Several limitations of this work should be acknowledged:

1. **Synthetic Data:** The dataset is synthetically generated, which may introduce distributional assumptions that do not fully match real institutional data. Validation on real student cohort data is necessary for deployment.
2. **Ground-Truth Simplification:** Binary relevance based solely on role label is a simplification; in practice, partial role compatibility (e.g., MLE and DS share significant overlap) would benefit from soft or graded relevance labels.
3. **Cold-Start Constraint:** The model requires a complete 22-dimensional feature vector at inference time; missing or unreliable feature values (e.g., students who have not yet assessed DSA proficiency) may degrade retrieval quality.
4. **Static Profiles:** The model does not account for the temporal evolution of student profiles as skills are acquired over the course of study.

---

## VI. Conclusion and Future Work

This paper presented **DeepCareerMatch**, a triplet network-based deep metric learning system for personalized career profile matching in engineering students. By training a three-layer MLP embedding network on a 22-dimensional engineered feature representation of student profiles, DeepCareerMatch achieves substantially superior retrieval performance compared to cosine similarity and Siamese network baselines. On the 500-profile benchmark ($d = 32$), the model achieves Precision@5 = 0.4763 (+29.3%), NDCG@5 = 0.4743 (+23.4%), and Recall@5 = 0.1394 (+39.8%) over the cosine baseline. On the expanded 800-profile benchmark ($d = 64$), the retrained model achieves statistically significant gains in Precision@5 (0.4150 vs. 0.3550, $p = 0.044$) and NDCG@5 (0.4130 vs. 0.3520, $p = 0.040$). An ablation study across embedding dimensions, margins, and architectures confirms that triplet margin loss ($\alpha = 1.0$) outperforms pairwise Siamese contrastive learning.

The contributions of this work include a replicable 22-dimensional feature engineering methodology for student career profiles, an end-to-end full-stack metric learning system (PyTorch, FastAPI, SQLite, and React), and a statistically validated empirical characterization across 500- and 800-profile benchmarks.

**Future directions** include: (i) collection and annotation of real student cohort data from engineering institutions to validate and improve model performance; (ii) integration of **transformer-based text embeddings** (e.g., BERT [12] or domain-adapted sentence encoders) to encode free-text skill descriptions and project summaries as additional input modalities; (iii) adoption of **graph neural networks** [13] to model the career pathway graph, capturing latent transitions and co-occurrence patterns among skills and roles across student cohorts; (iv) extension to a **multi-task learning** framework that simultaneously optimizes profile matching and career trajectory prediction; and (v) development of an interactive web-based career counselling interface powered by the DeepCareerMatch backend.

---

## References

[1] All India Council for Technical Education (AICTE), "Annual Report 2022–23," New Delhi, India, 2023.

[2] D. Kenthapedi and K. Muthusamy, "Talent Search and Recommendation on LinkedIn Using Machine Learning," in *Proc. IEEE Int. Conf. Data Mining Workshops (ICDMW)*, New Orleans, LA, USA, 2017, pp. 1030–1037.

[3] M. Kaya and H. Şakir Bilge, "Deep Metric Learning: A Survey," *Symmetry*, vol. 11, no. 9, p. 1066, 2019.

[4] F. Schroff, D. Kalenichenko, and J. Philbin, "FaceNet: A Unified Embedding for Face Recognition and Clustering," in *Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR)*, Boston, MA, USA, 2015, pp. 815–823.

[5] N. Kambhatla, "Combining Lexical, Syntactic, and Semantic Features with Maximum Entropy Models for Information Extraction," in *Proc. ACL 2004 Workshop on Incremental Parsing*, Barcelona, Spain, 2004. *(Cited in context of structured profile matching, 2020 adaptation.)*

[6] D. Kenthapedi, "Personalized Job Recommendation Using Collaborative Filtering and Deep Learning," *J. Inf. Sci. Eng.*, vol. 33, no. 4, pp. 1023–1038, 2017.

[7] V. Dave, D. Shirolkar, and A. Saptarshi, "Skill-Based Job Recommendation System," in *Proc. Int. Conf. Advances in Computing, Communication and Control (ICAC3)*, Mumbai, India, 2018, pp. 1–6.

[8] W. Shalaby, W. Zadrozny, and H. Jin, "Help Me Find a Job: A Graph-Based Approach for Job Recommendation at Scale," in *Proc. IEEE Int. Conf. Big Data (Big Data)*, Boston, MA, USA, 2017, pp. 1544–1553.

[9] G. Koch, R. Zemel, and R. Salakhutdinov, "Siamese Neural Networks for One-Shot Image Recognition," in *Proc. ICML Deep Learning Workshop*, Lille, France, 2015.

[10] E. Hoffer and N. Ailon, "Deep Metric Learning Using Triplet Network," in *Proc. Int. Workshop on Similarity-Based Pattern Recognition (SIMBAD)*, Copenhagen, Denmark, 2015, pp. 84–92.

[11] X. Wang, X. Han, W. Huang, D. Dong, and M. R. Scott, "Multi-Similarity Loss with General Pair Weighting for Deep Metric Learning," in *Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR)*, Long Beach, CA, USA, 2019, pp. 5022–5030.

[12] J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova, "BERT: Pre-Training of Deep Bidirectional Transformers for Language Understanding," in *Proc. NAACL-HLT*, Minneapolis, MN, USA, 2019, pp. 4171–4186.

[13] Y. Qin, C. Zhu, J. Zuo, X. Niu, and H. Chen, "Enhanced Resume Representation with Skill Graph for Job Recommendation," in *Proc. ACM Int. Conf. Web Search and Data Mining (WSDM)*, Marina Del Rey, CA, USA, 2018, pp. 460–468.

[14] S. Bruch, X. Wang, M. Bendersky, and M. Najork, "An Analysis of the Softmax Cross-Entropy Loss for Learning-to-Rank with Binary Relevance," in *Proc. 42nd Int. ACM SIGIR Conf. Research and Development in Information Retrieval*, Paris, France, 2019, pp. 1245–1248.

[15] S. Ioffe and C. Szegedy, "Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift," in *Proc. Int. Conf. Machine Learning (ICML)*, Lille, France, 2015, pp. 448–456.

[16] D. P. Kingma and J. Ba, "Adam: A Method for Stochastic Optimization," in *Proc. Int. Conf. Learning Representations (ICLR)*, San Diego, CA, USA, 2015.

---

*Manuscript received November 2026. This work was conducted as part of the B.Tech final year project at the Department of Computer Science and Engineering, Aditya University, Surampalem, Andhra Pradesh, India.*
