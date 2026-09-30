# ADITYA UNIVERSITY
## Department of Computer Science and Engineering
### B.Tech Final Year Project — Title Review Submission
### Stage: Title Review | Date: 17 September 2026

---

## Project Title

**DeepCareerMatch: A Triplet Network-Based Deep Metric Learning Framework for Personalized Student Career Profile Retrieval and Guidance**

---

## Domain

**Artificial Intelligence & Deep Learning**

---

## Problem Statement

Career decision-making is one of the most consequential challenges faced by undergraduate students, yet it is often addressed through generic counselling sessions, rule-based aptitude tests, or static recommendation lists that fail to account for the rich and multidimensional nature of individual student profiles. Existing career guidance systems predominantly rely on keyword matching, predefined scoring rubrics, or shallow collaborative filtering techniques, all of which suffer from the inability to capture the semantic and contextual relationships between a student's skills, academic performance, extracurricular activities, and career aspirations. These limitations result in guidance that is imprecise, one-size-fits-all, and unable to leverage the wealth of real-world outcome data embedded in the career trajectories of senior students and alumni. This project proposes **DeepCareerMatch**, a deep metric learning framework that learns a semantically meaningful embedding space from student career profiles, enabling the system to retrieve the most contextually similar senior profiles and derive data-driven, personalized career guidance. By training a Triplet Network on structured student profile data, the system moves beyond surface-level similarity to model nuanced, high-dimensional relationships between academic and personal attributes, thus offering students a reliable and evidence-based perspective on career pathways suited to their individual profiles.

---

## Abstract

Career guidance at the undergraduate level remains a largely unsolved problem, with most institutional systems relying on rule-based heuristics or generic aptitude assessments that fail to account for the diversity of student backgrounds, aspirations, and competencies. This project presents **DeepCareerMatch**, a personalized career profile retrieval system grounded in Deep Metric Learning. The system is designed to learn a high-dimensional embedding space from structured student career profiles — encoding features such as academic CGPA, technical skill sets, domain certifications, internship experience, project portfolios, and stated career goals — in a manner that preserves semantic similarity in the latent space.

At the core of the system is a **Triplet Network** architecture trained using Triplet Loss, which encourages the model to map similar career profiles closer together and dissimilar profiles farther apart in the embedding manifold. Given a new student's profile as a query, the retrieval engine identifies the most semantically similar profiles of senior students or alumni, enabling the student to explore authentic career paths, preparation strategies, and outcomes achieved by peers with comparable profiles.

The system is evaluated using standard information retrieval metrics — **Precision@K**, **Normalized Discounted Cumulative Gain (NDCG)**, and **Mean Reciprocal Rank (MRR)** — benchmarked against classical machine learning baselines. A user-facing **web portal** is developed to make the system accessible to students, providing an intuitive interface for profile submission and career path retrieval.

---

## Objectives

1. **Design a Comprehensive Feature Representation Schema** — Identify, extract, and engineer the set of student profile features (academic, skill-based, experiential, and aspirational) that are most predictive of career trajectory alignment, and establish a standardized data pipeline for transforming raw profile data into structured numerical representations suitable for deep learning.

2. **Investigate Deep Learning Architectures for Metric Learning** — Conduct a comparative study of relevant deep neural network architectures — including Siamese Networks, Triplet Networks, and contrastive learning models — to identify the most effective architecture for learning a discriminative and generalizable career profile embedding space.

3. **Train a Triplet Network Using Triplet Loss** — Implement and train a Triplet Network model on a curated dataset of student career profiles, employing hard and semi-hard negative mining strategies to ensure robust and informative gradient signals during training, resulting in a high-quality, semantically coherent embedding space.

4. **Implement a Semantic Profile Retrieval Engine** — Develop an efficient nearest-neighbour retrieval engine that operates in the learned embedding space, enabling real-time retrieval of the top-K most similar senior student profiles for any given query profile, with support for approximate nearest-neighbour search at scale.

5. **Evaluate System Performance Against Baseline Methods** — Rigorously evaluate the retrieval quality of the proposed framework using **Precision@K**, **NDCG**, and **MRR** metrics, and benchmark its performance against classical machine learning baselines (e.g., cosine similarity on TF-IDF vectors, k-Nearest Neighbours with Euclidean distance, and Random Forest-based profile matching), to quantify the improvements afforded by deep metric learning.

6. **Develop a Student-Facing Web Portal** — Design and implement a full-stack web application that provides students with an accessible interface to submit their career profiles, view retrieved similar senior profiles, and receive synthesized career guidance insights, ensuring the system is practically deployable and usable within a university setting.

---

## Research Direction

The central research question driving this project is: *Can deep metric learning, specifically through Triplet Network-based training, produce a student career profile embedding space that yields significantly more accurate and semantically meaningful profile retrievals than conventional similarity-based and machine learning methods?* The motivation for adopting **Deep Metric Learning** as the foundational paradigm arises from its demonstrated success in domains such as face recognition, image retrieval, and medical record matching — all of which share the common challenge of identifying nuanced similarity in high-dimensional, heterogeneous data. Career profile matching exhibits precisely the same structure: two students may share similar career outcomes despite having superficially different feature vectors, and classical distance metrics (Euclidean, cosine) applied in the raw feature space are inadequate to capture this semantic relatedness. **Triplet Loss** is chosen over pairwise contrastive loss because it encodes a richer relational structure — it simultaneously maximises the separation between dissimilar profiles (Anchor–Negative pairs) while minimising the distance between similar ones (Anchor–Positive pairs), producing a more uniformly structured and discriminative manifold. The research will proceed experimentally: the Triplet Network will be trained on a dataset constructed from institutional and publicly available student career records, and its retrieval performance will be compared systematically against baseline methods across multiple evaluation metrics. Ablation studies will further investigate the contribution of individual feature groups and the effect of hard negative mining strategies on embedding quality.

---

## Algorithm Overview

### Siamese vs. Triplet Networks

A **Siamese Network** is a neural architecture that processes two inputs simultaneously through twin sub-networks sharing identical weights, producing a pair of embeddings whose distance is used to determine whether the inputs belong to the same class or category. While effective for binary similarity judgements, Siamese Networks are trained on pairs of samples, which limits their ability to model fine-grained relational geometry in the embedding space. A **Triplet Network** extends this idea by operating on three inputs simultaneously — an **Anchor**, a **Positive** (a sample known to be similar to the anchor), and a **Negative** (a sample known to be dissimilar) — allowing the model to directly learn a comparative distance relationship that is richer and more structurally informative.

### What is an Embedding?

An **embedding** is a learned, dense numerical vector representation of a data point (in this case, a student career profile) in a continuous, lower-dimensional space. Unlike raw feature vectors, embeddings produced by a trained neural network encode semantic meaning: profiles that correspond to similar career trajectories are mapped to points that are geometrically close in the embedding space, regardless of superficial differences in their raw input representations.

### How Triplet Loss Works

During training, each sample in a triplet is denoted as follows:
- **Anchor (A)**: The reference student profile.
- **Positive (P)**: A different student profile with a similar career outcome or trajectory to the Anchor.
- **Negative (N)**: A student profile with a dissimilar career outcome or trajectory from the Anchor.

The Triplet Network processes all three inputs through a shared encoder network to produce three embeddings: `f(A)`, `f(P)`, and `f(N)`. The **Triplet Loss** function is defined as:

```
L = max( d(f(A), f(P)) − d(f(A), f(N)) + α , 0 )
```

where `d(·, ·)` denotes a distance measure (typically Euclidean distance) and `α` is a margin hyperparameter enforcing a minimum gap between the Anchor–Positive and Anchor–Negative distances. The loss is minimized when similar profiles are clustered together and dissimilar profiles are pushed apart by at least the margin `α`.

### Why This Fits the Problem Better Than Classical ML

Classical machine learning approaches (e.g., k-NN with raw features, cosine similarity, decision tree classifiers) rely on fixed, hand-crafted distance metrics applied in the original input feature space. These metrics do not adapt to the underlying structure of career profile similarity and are sensitive to irrelevant feature noise. The Triplet Network, by contrast, **learns the distance metric from data**, discovering which combinations of features are most predictive of career similarity and encoding them into a compact embedding. This results in a retrieval system that is both more accurate and more generalizable to unseen student profiles than any fixed-metric classical approach.

---

## Expected Outcomes

- **A trained Triplet Network model** that produces semantically rich, 128-dimensional career profile embeddings, demonstrating measurable improvements in retrieval accuracy over classical baselines as evidenced by Precision@K, NDCG, and MRR metrics.

- **A curated and preprocessed student career profile dataset**, including a clearly documented feature engineering pipeline, suitable for reproducible experimentation and potential future use by the institution for career analytics research.

- **A quantitative benchmarking report** comparing the Triplet Network retrieval framework against k-NN (Euclidean), cosine similarity, and other classical machine learning baselines, with statistical analysis of performance differences across evaluation metrics.

- **A deployed web portal** (full-stack application) enabling students to submit their profiles and receive ranked lists of similar senior profiles along with derived career guidance, demonstrating the practical deployability of the framework in an academic environment.

- **A comprehensive project report and documentation set**, including system architecture diagrams, model training logs, experimental results, ablation study findings, and a user manual for the web portal.

- **A research foundation** that validates or challenges the applicability of deep metric learning to educational data mining and career informatics, contributing insights that may inform future work on AI-driven student support systems within university settings.

---

*Document prepared by the project team for formal Title Review submission to the Department of Computer Science and Engineering, Aditya University. All content is original and reflects the proposed scope of the B.Tech Final Year Project.*
