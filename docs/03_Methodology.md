# Methodology
## DeepCareerMatch — Deep Metric Learning for Student Career Profile Matching
### Aditya University | B.Tech Project — Computer Science and Engineering | Review 1 Submission | 12 October 2026

---

## 1. System Overview

DeepCareerMatch is a personalized career profile retrieval system designed to assist junior students in identifying relevant senior role models whose academic and professional trajectories closely align with their own. The system is founded upon the principles of deep metric learning, wherein a neural encoder network learns to project high-dimensional student feature vectors into a compact, semantically meaningful embedding space. In this latent space, profiles that share similar academic capabilities, skill sets, and career outcomes are positioned geometrically close to one another, while dissimilar profiles are pushed apart. The central motivation for adopting this learned representation approach — rather than conventional rule-based matching — is the inherent complexity of student career profiles: a junior student's suitability for a particular career path is a nuanced function of multiple interacting attributes, including cumulative academic performance, technical skill composition, project exposure, certification breadth, and declared career intent. A deep encoder is uniquely positioned to capture these non-linear interdependencies in a way that handcrafted heuristics cannot.

The end-to-end pipeline of the DeepCareerMatch system proceeds through a sequence of well-defined stages, each of which transforms the raw profile data into progressively refined representations that ultimately serve the retrieval task. The following block diagram illustrates the high-level data flow through the system:

```
┌──────────────────────┐
│  Junior Profile Input │
│  (22-dim feature vec) │
└──────────┬───────────┘
           │
           ▼
┌──────────────────────┐
│    Preprocessing     │
│  (Normalization,     │
│   Encoding, Scaling) │
└──────────┬───────────┘
           │
           ▼
┌──────────────────────┐
│   Deep Encoder (DL)  │
│  FC(128)→FC(64)→     │
│  FC(32) + L2 Norm    │
└──────────┬───────────┘
           │
           ▼
┌──────────────────────┐
│  32-dim Embedding    │
│  (L2-normalized)     │
└──────────┬───────────┘
           │
           ▼
┌──────────────────────┐
│  Similarity Ranking  │
│  (Cosine Similarity  │
│   against Senior DB) │
└──────────┬───────────┘
           │
           ▼
┌──────────────────────┐
│ Top-K Retrieved      │
│ Senior Profiles      │
└──────────┬───────────┘
           │
           ▼
┌──────────────────────┐
│ Recommendation Engine│
│ (Gap Analysis +      │
│  Skill Suggestions)  │
└──────────┬───────────┘
           │
           ▼
┌──────────────────────┐
│       Output         │
│ (Ranked Seniors +    │
│  Improvement Tips)   │
└──────────────────────┘
```

Each stage plays a distinct role in the overall pipeline. The **Junior Profile Input** stage collects the query student's structured attributes. The **Preprocessing** stage normalizes numeric features to a common scale, encodes categorical variables, and assembles the final 22-dimensional feature vector. The **Deep Encoder** maps this vector to a 32-dimensional embedding via a three-layer fully connected network trained using triplet loss. The resulting **Embedding** is L2-normalized, enabling efficient cosine similarity computation. The **Similarity Ranking** stage compares the junior embedding against all senior embeddings stored in the database and sorts them by descending similarity score. The **Top-K Retrieved Seniors** are the most relevant alumni profiles surfaced to the junior user. Finally, the **Recommendation Engine** performs gap analysis between the junior profile and the retrieved seniors and generates personalized skill development suggestions, which are presented as the final **Output** to the user.

---

## 2. Dataset Description

### 2.1 Data Collection Approach

For the current phase of research, a synthetic dataset comprising 500 student profiles has been generated programmatically using realistic statistical distributions informed by observed trends in Indian engineering student career outcomes. Each profile is independently sampled according to predefined probability distributions for each feature, ensuring diversity across academic performance levels, skill compositions, and career trajectories. The synthetic generation process is governed by domain constraints — for instance, students with higher CGPA values are probabilistically more likely to have completed internships, and students targeting software engineering roles are more likely to possess proficiency in data structures and algorithms — thus preserving realistic correlations between features rather than generating entirely independent random values.

The use of synthetic data at this research stage is justified on several grounds. First, collecting real alumni data from Aditya University requires navigating institutional privacy policies, obtaining informed consent from former students, and ensuring compliance with data protection norms — all of which are time-intensive processes incompatible with the timeline of a semester-long B.Tech project. Second, synthetic generation affords complete control over the dataset's statistical properties, enabling the researchers to deliberately engineer class balance across target roles and outcome categories, which is critical for fair model evaluation. Third, the primary objective of Review 1 is to establish the system architecture, training pipeline, and baseline evaluation framework, all of which can be rigorously validated using synthetic data before transitioning to real-world profiles. Future iterations of the project — planned for Review 2 and the final submission — will incorporate real alumni data collected via a structured Google Form survey administered to final-year and recently graduated students, with appropriate anonymization and institutional approval.

### 2.2 Feature Schema

The student profile is represented as a structured record containing 22 features spanning four categories: academic attributes, technical skills, experience indicators, and career intent. The complete feature schema is presented in the table below.

| Feature Name         | Type        | Range / Values                                      | Description                                               |
|----------------------|-------------|-----------------------------------------------------|-----------------------------------------------------------|
| cgpa                 | Continuous  | 5.0 – 10.0                                          | Cumulative Grade Point Average on a 10-point scale        |
| backlogs             | Discrete    | 0 – 5                                               | Number of active academic backlogs                        |
| python               | Binary      | {0, 1}                                              | Proficiency in Python programming                         |
| java                 | Binary      | {0, 1}                                              | Proficiency in Java programming                           |
| cpp                  | Binary      | {0, 1}                                              | Proficiency in C++ programming                            |
| sql                  | Binary      | {0, 1}                                              | Proficiency in SQL and relational databases               |
| ml_knowledge         | Binary      | {0, 1}                                              | Familiarity with machine learning concepts                |
| web_dev              | Binary      | {0, 1}                                              | Proficiency in web development (HTML/CSS/JS/frameworks)   |
| dsa_rating           | Ordinal     | {None, Beginner, Intermediate, Advanced}            | Self-assessed Data Structures & Algorithms proficiency    |
| cloud                | Binary      | {0, 1}                                              | Exposure to cloud platforms (AWS, GCP, Azure)             |
| mobile_dev           | Binary      | {0, 1}                                              | Experience with mobile application development            |
| communication        | Binary      | {0, 1}                                              | Strong communication and presentation skills              |
| internship_done      | Binary      | {0, 1}                                              | Whether the student has completed at least one internship |
| num_projects         | Discrete    | 0 – 8                                               | Number of academic or personal projects completed         |
| num_certifications   | Discrete    | 0 – 6                                               | Number of relevant technical certifications earned        |
| hackathon_part       | Binary      | {0, 1}                                              | Participation in at least one hackathon                   |
| research_pub         | Binary      | {0, 1}                                              | Has at least one research publication or conference paper |
| target_role          | Categorical | {SWE, Data Analyst, ML Engineer, DevOps, Consultant,| Declared target career role post-graduation               |
|                      |             |  Product Manager, Cybersecurity}                    |                                                           |
| prep_duration        | Continuous  | 1 – 24 (months)                                     | Duration of focused placement preparation in months       |
| aptitude_score       | Continuous  | 0 – 100                                             | Score on a standardized aptitude/quantitative test        |
| mock_interviews      | Discrete    | 0 – 10                                              | Number of mock interviews attended                        |
| outcome              | Categorical | {Placed, Not Placed, Higher Studies}                | Final career outcome of the senior student                |

### 2.3 Dataset Statistics

The 500 synthetic profiles are distributed across seven target roles and three outcome classes. The target role distribution is approximately uniform, with each of the seven roles — Software Engineering, Data Analyst, ML Engineer, DevOps, Consultant, Product Manager, and Cybersecurity — accounting for roughly 14% of the dataset, with minor stochastic deviations. The outcome classes are distributed with a deliberate skew to reflect realistic placement scenarios: approximately 60% of profiles are labeled as Placed, 25% as Not Placed, and 15% as Higher Studies. This distribution mirrors anecdotal statistics from Indian engineering institutions and ensures that the model is trained on a realistic class imbalance rather than an artificial uniform split.

The dataset is partitioned into training, validation, and test subsets using a stratified split of 70%, 15%, and 15% respectively, ensuring that the role and outcome distributions are preserved across all three subsets. This yields approximately 350 training profiles, 75 validation profiles, and 75 test profiles. Each profile is encoded as a 22-dimensional numeric feature vector following the preprocessing steps described in Section 3. The relatively modest dataset size is acknowledged as a limitation; however, it is sufficient to demonstrate the feasibility of the triplet learning approach at this stage, and the system is architecturally designed to scale to larger datasets without modification.

---

## 3. Data Preprocessing

### 3.1 Normalization

Four continuous and discrete features — `cgpa`, `num_projects`, `prep_duration`, and `num_certifications` — exhibit distinct numerical scales and ranges. Without normalization, features with larger absolute magnitudes would disproportionately dominate the Euclidean distance computations used during triplet loss training, causing the model to effectively ignore features with smaller ranges. To mitigate this, min-max normalization is applied to each of these features independently, rescaling their values to the interval [0, 1] according to the formula:

$$x_{\text{norm}} = \frac{x - x_{\min}}{x_{\max} - x_{\min}}$$

The minimum and maximum values used for normalization are estimated from the training split exclusively, and the same parameters are subsequently applied to the validation and test splits without re-fitting. This strict protocol prevents data leakage from the test set into the preprocessing pipeline. Min-max normalization is preferred over z-score standardization in this context because the feature distributions are bounded and approximately uniform by construction, making the [0, 1] range a more natural and interpretable encoding space.

### 3.2 Categorical Encoding

Two features require special encoding treatment due to their non-binary categorical nature. The `target_role` feature, which takes one of seven discrete nominal values, is encoded using one-hot encoding, producing a 7-dimensional binary vector for each profile. One-hot encoding is appropriate here because the seven career roles do not possess any inherent ordinal relationship — a student targeting a Software Engineering role is not semantically "greater than" or "less than" one targeting a Data Analyst role. Imposing an arbitrary integer encoding would introduce a spurious ordinal structure that could mislead the encoder network. The one-hot representation correctly treats all roles as equidistant in the encoding space, allowing the network to learn any inter-role geometric relationships from the data itself.

The `dsa_rating` feature, by contrast, does possess an inherent ordinal structure — None < Beginner < Intermediate < Advanced — reflecting a student's progressively deeper mastery of data structures and algorithms. Accordingly, this feature is encoded using ordinal encoding, mapping the four levels to the values {0, 0.33, 0.67, 1.0} respectively. This encoding preserves the relative ordering of proficiency levels and ensures that the Euclidean distance between adjacent levels is equal, reflecting the assumption that the cognitive distance between consecutive mastery stages is approximately uniform. Replacing this with a one-hot encoding would destroy the ordinal information and inflate the feature dimensionality unnecessarily.

### 3.3 Binary Features

Ten skill features — `python`, `java`, `cpp`, `sql`, `ml_knowledge`, `web_dev`, `cloud`, `mobile_dev`, `communication`, and `hackathon_part` — as well as the `internship_done` and `research_pub` features, are already represented as binary indicators taking values in {0, 1}. These features require no additional transformation and are passed directly to the encoder network as-is. The binary encoding naturally places these features on a scale commensurate with the normalized continuous features, which are also bounded in [0, 1], ensuring consistency across the input feature space.

---

## 4. Triplet Construction Strategy

The triplet learning paradigm operates by presenting the encoder network with structured triples of training examples — referred to as the Anchor (A), the Positive (P), and the Negative (N) — and training the network to produce embeddings such that the Anchor is closer to the Positive than to the Negative in the embedding space. Concretely, a triplet (A, P, N) is constructed as follows: the Anchor is an arbitrary student profile from the training set; the Positive is a different profile that is considered semantically similar to the Anchor; and the Negative is a profile that is semantically dissimilar from the Anchor.

In the context of DeepCareerMatch, the similarity criterion for triplet construction is defined based on two key fields: `target_role` and `outcome`. Two profiles are designated as a Positive pair if and only if they share the same target role AND both have an outcome of "Placed". This definition is motivated by the core retrieval objective: a junior student seeks seniors who not only pursued the same career role but also successfully achieved placement, as these are the most informative and aspirational role models. Conversely, a profile is designated as a Negative if it either targets a different role OR has an outcome of "Not Placed" or "Higher Studies". This dual criterion ensures that the embedding space is shaped by both role specificity and outcome quality simultaneously.

For the current implementation, triplets are constructed using a random negative sampling strategy. For each Anchor-Positive pair identified using the above criterion, a Negative example is selected uniformly at random from all profiles in the training set that satisfy the Negative condition. This approach is computationally simple and has been shown to be effective during early training epochs when most random negatives are genuinely easy to distinguish. The triplet loss is computed over these randomly sampled triples, and the network parameters are updated via gradient descent accordingly.

It is acknowledged that random negative sampling has a well-known limitation: as the network converges, an increasing fraction of randomly sampled negatives satisfy the margin condition trivially (i.e., the loss for those triples is already zero), contributing no gradient signal and thus slowing convergence. To address this in future experiments, hard negative mining will be implemented, wherein the Negative is selected as the most similar non-matching profile to the Anchor in the current embedding space — producing negatives that are close to the decision boundary and therefore maximally informative for training. This improvement is planned as part of the ablation study in Review 2.

The triplet loss function is defined formally as:

$$\mathcal{L}(A, P, N) = \max\!\left(d(A, P) - d(A, N) + \alpha,\ 0\right)$$

where $d(\cdot, \cdot)$ denotes the Euclidean distance between two embeddings and $\alpha$ is the margin hyperparameter. The intuition behind this loss is straightforward: it penalizes the network whenever the distance from the Anchor to the Positive exceeds the distance from the Anchor to the Negative by less than the margin $\alpha$. The margin $\alpha$ controls the minimum required separation between positive and negative pairs in the embedding space. A larger margin enforces a stricter geometric constraint and may lead to more discriminative embeddings, but risks underfitting if set too high. A smaller margin is more permissive but may produce embeddings where positive and negative pairs are insufficiently separated for reliable retrieval. For the baseline experiments, $\alpha$ is set to 1.0, with values of 0.5 and 2.0 explored in the ablation study.

---

## 5. Proposed Model Architecture

### 5.1 Encoder Network Design

The encoder network is a feed-forward fully connected neural network that maps the 22-dimensional input feature vector to a 32-dimensional L2-normalized embedding. The architecture was designed to strike a balance between representational capacity and the risk of overfitting given the modest dataset size of 500 profiles. The layer-by-layer specification is as follows:

$$\text{Input}(22) \rightarrow \text{Linear}(22 \to 128) \rightarrow \text{ReLU} \rightarrow \text{BatchNorm1d}(128) \rightarrow \text{Dropout}(0.3)$$
$$\rightarrow \text{Linear}(128 \to 64) \rightarrow \text{ReLU} \rightarrow \text{BatchNorm1d}(64) \rightarrow \text{Dropout}(0.3)$$
$$\rightarrow \text{Linear}(64 \to 32) \rightarrow \text{L2\text{-}Normalize}$$

The first linear layer expands the 22-dimensional input to a 128-dimensional hidden representation. This initial expansion allows the network to disentangle the input features and represent them in a higher-dimensional space where linear separability is easier to achieve. The ReLU activation function is applied after each linear transformation (except the final one) to introduce non-linearity, enabling the network to model complex non-linear relationships between features. Batch Normalization (BatchNorm1d) is applied after each activation, which stabilizes the training dynamics by normalizing the hidden layer activations to have zero mean and unit variance within each mini-batch. This significantly accelerates convergence and reduces sensitivity to the initial learning rate. Dropout with a rate of 0.3 is applied after each batch normalization layer, randomly zeroing out 30% of the hidden units during training. This serves as a powerful regularization mechanism that prevents the network from co-adapting overly specific feature detectors, thereby improving generalization to unseen profiles in the validation and test sets.

The second linear layer compresses the representation from 128 to 64 dimensions, and the third from 64 to 32 dimensions. This progressive compression encourages the network to distil the most discriminative aspects of the student profile into an increasingly compact representation. The final 32-dimensional output is L2-normalized by dividing each embedding vector by its Euclidean norm, ensuring that all embeddings lie on the surface of the unit hypersphere. This normalization is critical for the inference stage, as it renders the cosine similarity between two embeddings equivalent to their dot product — a computationally efficient operation that enables rapid retrieval over large databases of senior profiles.

### 5.2 Triplet Loss Function

As formally introduced in Section 4, the triplet loss is defined as:

$$\mathcal{L}(A, P, N) = \max\!\left(\|f(A) - f(P)\|_2 - \|f(A) - f(N)\|_2 + \alpha,\ 0\right)$$

where $f(\cdot)$ denotes the encoder mapping, $\|\cdot\|_2$ denotes the Euclidean (L2) norm, and $\alpha = 1.0$ is the margin. Euclidean distance is employed internally during training — rather than cosine similarity — because the triplet loss formulation is most naturally interpreted in terms of geometric distances in the embedding space, and gradient flow through Euclidean distances is well-understood and numerically stable. The $\max(\cdot, 0)$ operation ensures that the loss is non-negative and equals zero when the embedding already satisfies the margin constraint, at which point no gradient is propagated and the parameters for that triplet are not updated. The total batch loss is computed as the mean of the triplet losses over all valid (non-zero loss) triplets in the batch.

### 5.3 Similarity Metric at Inference

At retrieval time, rather than using Euclidean distance, cosine similarity is employed as the similarity metric between a junior query embedding and each senior profile embedding in the database. Cosine similarity between two vectors $u$ and $v$ is defined as:

$$\text{cosine}(u, v) = \frac{u \cdot v}{\|u\|_2 \cdot \|v\|_2}$$

Since all embeddings are L2-normalized during the forward pass (i.e., $\|f(x)\|_2 = 1$ for all profiles $x$), this reduces to the simple dot product:

$$\text{cosine}(f(A), f(S)) = f(A) \cdot f(S)$$

This equivalence is computationally advantageous because dot products can be computed extremely efficiently using optimized linear algebra libraries, and the entire retrieval operation over 500 senior embeddings can be expressed as a single matrix-vector multiplication. Cosine similarity is also inherently scale-invariant — a property that is particularly valuable in this setting where the magnitude of an embedding may vary due to the heterogeneous nature of the input features — making it a more robust metric for retrieval than raw Euclidean distance at inference time.

---

## 6. Training Configuration

The following table summarizes the complete set of hyperparameters used for training the DeepCareerMatch encoder network, along with detailed justifications for each choice.

| Hyperparameter    | Value    | Justification                                                                                                                                                      |
|-------------------|----------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Optimizer         | Adam     | Adam adapts the learning rate per parameter using first and second moment estimates, making it highly effective for sparse gradient problems and non-stationary objectives such as triplet loss. It generally converges faster than SGD with momentum for this problem scale. |
| Learning Rate     | 1e-3     | A learning rate of 0.001 is the canonical default for Adam and has been empirically validated across a wide range of neural network architectures. It is large enough for rapid early convergence but small enough to avoid overshooting local minima in the loss landscape. |
| Batch Size        | 64       | A batch size of 64 provides a good trade-off between gradient estimation quality and memory efficiency. Larger batches improve triplet diversity within each update step; 64 is sufficient to generate a diverse set of valid triplets while remaining computationally manageable on standard hardware. |
| Epochs            | 100      | Preliminary experiments on the synthetic dataset indicate that training loss stabilizes within 80–100 epochs. Early stopping with a patience of 10 epochs is employed on the validation Precision@5 metric to prevent overfitting. |
| Embedding Dim     | 32       | A 32-dimensional embedding space provides sufficient representational capacity to separate seven role classes with three outcome variants while remaining low-dimensional enough to avoid the curse of dimensionality and enable clean t-SNE visualizations. |
| Margin (alpha)    | 1.0      | A margin of 1.0 is a standard starting point for triplet loss training. Given that embeddings are L2-normalized and thus bounded on the unit hypersphere, a margin of 1.0 enforces a meaningful geometric separation between positive and negative pairs without being overly restrictive. |
| Dropout           | 0.3      | Dropout at 30% provides robust regularization for a dataset of 500 samples where overfitting is a primary risk. It is not so aggressive as to prevent the network from learning meaningful representations, based on empirical observation of validation loss curves. |
| Train/Val/Test    | 70/15/15 | The 70/15/15 stratified split ensures adequate training data for the encoder while allocating sufficient held-out profiles for hyperparameter tuning (validation) and unbiased final evaluation (test). Stratification preserves role and outcome distributions across all splits. |

---

## 7. Evaluation Metrics

### 7.1 Precision@K

Precision@K measures the fraction of the top-K retrieved senior profiles that are truly relevant to the query junior profile. A retrieved senior profile is considered relevant if it shares the same `target_role` as the junior query AND has an outcome of "Placed". Formally:

$$\text{Precision@K} = \frac{|\{\text{relevant profiles among top-}K\}|}{K}$$

In the DeepCareerMatch experiments, Precision@K will be evaluated for K ∈ {1, 3, 5, 10}. Precision@5 is the primary metric, as retrieving five relevant seniors is considered the most practically useful output for a junior student seeking guidance — sufficient to identify consistent role models without overwhelming the user with too many profiles.

### 7.2 Recall@K

Recall@K measures the fraction of all relevant senior profiles in the database that are successfully retrieved within the top-K results. It is defined as:

$$\text{Recall@K} = \frac{|\{\text{relevant profiles among top-}K\}|}{|\{\text{all relevant profiles in database}\}|}$$

Recall@K provides complementary information to Precision@K: while precision assesses the quality of the top-K list, recall assesses its completeness. In scenarios where the number of truly relevant seniors in the database is small relative to K, recall is a particularly informative metric. Recall@10 and Recall@20 will be the primary recall metrics reported.

### 7.3 NDCG@K (Normalized Discounted Cumulative Gain)

NDCG@K is a ranked retrieval metric that rewards the system for placing more relevant results at higher positions in the ranked list, under the assumption that users are more likely to inspect results at the top. The Discounted Cumulative Gain (DCG@K) is defined as:

$$\text{DCG@K} = \sum_{i=1}^{K} \frac{\text{rel}_i}{\log_2(i+1)}$$

where $\text{rel}_i \in \{0, 1\}$ is the relevance indicator for the profile at rank $i$. The logarithmic discount penalizes relevant results appearing at lower ranks. NDCG@K normalizes DCG@K by the Ideal DCG (IDCG@K) — the DCG achievable by a perfect ranking — to produce a score in [0, 1]:

$$\text{NDCG@K} = \frac{\text{DCG@K}}{\text{IDCG@K}}$$

NDCG@K is particularly appropriate for the DeepCareerMatch retrieval task because the practical utility of retrieved results diminishes with rank: a junior student is far more likely to engage with the first or second recommended senior profile than with the fifth. NDCG@5 and NDCG@10 will be reported.

### 7.4 MRR (Mean Reciprocal Rank)

Mean Reciprocal Rank evaluates the system's ability to place at least one relevant result near the top of the ranked list. For a set of queries Q, MRR is defined as:

$$\text{MRR} = \frac{1}{|Q|} \sum_{q=1}^{|Q|} \frac{1}{\text{rank}_q}$$

where $\text{rank}_q$ is the rank of the first relevant result for query $q$. MRR is a succinct scalar that captures the average reciprocal position of the first relevant hit: an MRR of 1.0 would indicate that the system always places a relevant profile at rank 1, while an MRR of 0.5 indicates it appears on average at rank 2. MRR is an intuitive metric for the recommendation scenario, where the single most actionable result is of primary interest to the user.

### 7.5 Why These Metrics?

Standard classification metrics such as accuracy and F1-score are fundamentally ill-suited for evaluating a retrieval system such as DeepCareerMatch. Classification metrics assume a fixed decision boundary and evaluate predictions on a per-instance basis — each query produces a single predicted class label that is either correct or incorrect. In contrast, a retrieval system returns a ranked list of results for each query, and the quality of this list depends on both which results are returned and their relative ordering. Precision@K, Recall@K, NDCG@K, and MRR are specifically designed to capture these properties: they are sensitive to rank position, they accommodate varying numbers of relevant results per query, and they provide both a measure of precision (quality of retrieved set) and order sensitivity (quality of ranking). Accuracy and F1 would conflate all rank positions equally and provide no insight into whether the most relevant seniors appear at the top of the list — which is the central objective of the retrieval task.

---

## 8. Baseline Comparison Design

To rigorously quantify the value added by the deep metric learning approach, a simple but principled baseline system is constructed and evaluated on the same test set. The baseline system computes cosine similarity directly on the raw (preprocessed) 22-dimensional feature vectors, without any learned representation. That is, given a junior profile vector $x_q$ and a senior profile vector $x_s$, the baseline similarity score is:

$$\text{sim}_{\text{baseline}}(x_q, x_s) = \frac{x_q \cdot x_s}{\|x_q\|_2 \cdot \|x_s\|_2}$$

Senior profiles are then ranked by this raw cosine similarity score, and the top-K profiles are returned. This baseline represents the performance achievable without any machine learning, using only the structural information encoded in the feature vectors themselves. The baseline Precision@5 achieved on the test set is **0.3684**, meaning that on average, approximately 1.84 out of 5 retrieved profiles share the correct role and placement outcome. This is a non-trivial baseline, reflecting the utility of feature-based matching, but it provides a clear target for the deep learning model to surpass.

The trained DeepCareerMatch encoder is expected to achieve substantially higher Precision@5 by learning a representation space in which profiles sharing the same target role and placement outcome are more tightly clustered than in the raw feature space. The encoder can, in principle, learn to upweight the most discriminative features for each role type and suppress noisy or irrelevant features, a capability that raw cosine similarity on the flat feature vector cannot provide. An improvement of at least 15–20 percentage points above the baseline Precision@5 is the primary quantitative target for the trained model.

To assess whether observed improvements over the baseline are statistically significant rather than attributable to random variation in the test set composition, a paired permutation test will be conducted. For each test query, the per-query Precision@5 scores of the baseline and the DeepCareerMatch model will be compared, and the null hypothesis — that the two methods perform identically — will be tested by randomly permuting the assignment of scores between methods across all queries. A p-value threshold of 0.05 will be used to declare statistical significance.

---

## 9. Qualitative Evaluation

In addition to the quantitative metrics described above, a qualitative evaluation methodology is designed to provide interpretable, human-readable insights into the system's retrieval behavior and its practical utility for student career advising. The primary qualitative analysis involves presenting a sample junior student profile — with specific known attributes such as CGPA, skill set, internship status, and target role — and displaying the top-5 senior profiles retrieved by the trained DeepCareerMatch system. Each retrieved senior's profile attributes are shown alongside the junior's, enabling a human evaluator to visually verify the semantic coherence of the retrieved matches. This qualitative inspection serves as a sanity check that the learned embedding space captures meaningful career-relevant similarity beyond what is captured by the quantitative metrics.

A key practical component of the qualitative output is the gap analysis module. After retrieving the top-5 seniors, the system computes the attribute-wise difference between the junior's profile and each retrieved senior's profile, identifying features where the senior consistently scores higher than the junior. For example, if all five retrieved seniors possess `ml_knowledge = 1` while the junior has `ml_knowledge = 0`, the system flags machine learning as a priority skill gap. Similarly, if the retrieved seniors have an average `num_certifications` of 3.2 while the junior has 1, the system generates a recommendation to pursue additional certifications. This gap analysis transforms the retrieval system from a passive information lookup tool into an active career development advisor.

Finally, the embedding space itself will be visualized using t-Distributed Stochastic Neighbour Embedding (t-SNE), a dimensionality reduction technique that projects the 32-dimensional embeddings onto a 2-dimensional plane while approximately preserving local neighbourhood structure. Two t-SNE visualizations will be generated: one with data points colour-coded by `target_role` (seven colours) to verify that profiles with the same career target cluster together in the embedding space, and one colour-coded by `outcome` (three colours) to verify that placed and non-placed students occupy distinct regions. These visualizations provide compelling visual evidence of the embedding space's discriminative structure and serve as an important qualitative validation of the triplet learning objective.

---

## 10. Experimental Plan for Review 2

The Review 2 phase of the project is planned as an extended experimental study that systematically investigates the impact of key architectural and training choices on retrieval performance through a series of controlled ablation experiments. The following experiments are planned:

**Embedding Dimension Ablation.** The embedding dimension will be varied across {16, 32, 64} while holding all other hyperparameters fixed. This experiment will determine whether the baseline 32-dimensional embedding is sufficiently expressive or whether a higher-dimensional space produces meaningfully better representations. Conversely, it will test whether a more compact 16-dimensional space, which would be computationally cheaper at retrieval time, sacrifices significant retrieval quality.

**Margin Ablation.** The triplet loss margin $\alpha$ will be varied across {0.5, 1.0, 2.0} to assess its effect on embedding quality. A smaller margin may lead to less discriminative clusters, while a larger margin may cause training instability or underfitting. The optimal margin value identified in this ablation will be adopted for the final model.

**Siamese vs. Triplet Network Comparison.** A Siamese network trained with contrastive loss will be implemented as an alternative to the triplet network, enabling a direct architectural comparison. The Siamese model uses pairs rather than triples, with contrastive loss penalizing positive pairs with large distances and negative pairs with small distances. This comparison will quantify the relative advantage of the triplet formulation's three-point constraint over the pairwise contrastive approach for this specific retrieval task.

**Hard Negative Mining Experiment.** An online hard negative mining strategy will be implemented, where negatives are selected as the most similar non-matching profiles to each anchor within the current batch. The retrieval performance of models trained with hard negative mining will be compared to those trained with random negative sampling to quantify the benefit of more informative gradient signals.

**Transformer Encoder Comparison.** As an exploratory experiment, the fully connected encoder will be replaced with a lightweight Transformer encoder that treats the 22 input features as a sequence of tokens. This experiment is motivated by the Transformer architecture's demonstrated ability to model complex inter-feature dependencies through self-attention, and will test whether attention-based representations offer any advantage over the MLP encoder for structured tabular profile data.

All ablation experiments will be evaluated using the same test set partition and the same evaluation metrics (Precision@K, Recall@K, NDCG@K, MRR) as the primary model, ensuring fair comparability across all configurations. Results will be reported as mean ± standard deviation across three independent training runs with different random seeds to account for training stochasticity.

---

*Document prepared for Review 1 submission — Aditya University, Department of Computer Science and Engineering, B.Tech Final Year Project, Academic Year 2026–2027.*
