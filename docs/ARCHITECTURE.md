# Implemented Project Architecture

These diagrams reflect the current source implementation. The LinkedIn raw-data
ingestion and graph-construction pipeline is not present; its local prebuilt
graph tables are consumed as inputs.

## End-to-end architecture

```mermaid
flowchart LR
    ESCO[ESCO raw occupations, skills, relations] --> CLEAN[ESCO preprocessing]
    CLEAN --> ESCOGRAPH[ESCO occupation-skill tables]
    LINKEDIN[Prebuilt LinkedIn job and edge tables] --> MAP[Job title and skill-category mapping]
    ESCOGRAPH --> INTEGRATE[Integrated graph tables]
    MAP --> INTEGRATE
    INTEGRATE --> FEATURES[70-dimensional node features and unified PyG graph]
    FEATURES --> SAGE[GraphSAGE link predictor]
    FEATURES --> RGCN[R-GCN link predictor]
    SAGE --> SELECT[Validation NDCG@10 selection]
    RGCN --> SELECT
    SELECT --> EVAL[Test-only model reporting]
    SELECT --> ENGINE[Recommendation engine]
    PROFILE[User's existing skill labels] --> ENGINE
    OCC[Target occupation] --> ENGINE
    ENGINE --> RESULTS[Ranked missing skills and scores]
    EVAL --> UI[Streamlit Model Performance page]
    RESULTS --> UI
```

## Heterogeneous source graph and relation encoding

```mermaid
flowchart LR
    J[Job] -->|Job-Skill, relation 0| S[Skill]
    J -->|Job-Occupation, relation 1| O[Occupation]
    O -->|Occupation-Skill, relation 2| S
    S -->|reverse relation 3| J
    O -->|reverse relation 4| J
    S -->|reverse relation 5| O
```

The reverse IDs are message-passing directions for the R-GCN, not additional
source observations. Essential and optional ESCO occupation-skill links share
the same relation family. No Skill-Skill edges are integrated.

## Link-prediction models

```mermaid
flowchart LR
    X[Node type, hashed text, train-only degree features] --> ENCODE[Two message-passing layers]
    E[Unified edge index] --> ENCODE
    R[Six relation IDs] -->|R-GCN only| ENCODE
    ENCODE --> Z[Node embeddings]
    O[Occupation embedding] --> PAIR[Concatenate pair embeddings]
    S[Skill embedding] --> PAIR
    Z --> O
    Z --> S
    PAIR --> DECODER[MLP link decoder]
    DECODER --> SCORE[Occupation-skill compatibility logit]
```

GraphSAGE aggregates over the unified edge index and does not use relation IDs.
R-GCN uses relation-specific convolutions. Both models solve link prediction;
neither is a node-classification or user-embedding model.

## Evaluation protocol

```mermaid
flowchart TD
    POS[Unique ESCO occupation-skill positives] --> SPLIT[Seeded train / validation / test split]
    SPLIT --> TRAIN[Train on train positives and disjoint sampled negatives]
    TRAIN --> GRAPH[Message-passing graph: train O-S edges plus job relations]
    GRAPH --> MODEL[Train GraphSAGE and R-GCN]
    MODEL --> VAL[Validation NDCG@10]
    VAL --> CHOOSE[Select GNN before test reporting]
    CHOOSE --> TEST[Test positives plus 10 unique sampled negatives per positive]
    TEST --> METRICS[ROC-AUC, average precision, Precision@K, Recall@K, NDCG@K, MRR]
```

Ranking candidates exclude every known positive relation and binary train and
validation negatives. Reported ranking measures are sampled-candidate results,
not full-catalog ranking. Only one seed is configured.

## Recommendation workflow

```mermaid
flowchart TD
    INPUT[Existing skill labels and target occupation] --> NORMALIZE[Normalize and match to ESCO IDs]
    NORMALIZE --> VALIDATE{Occupation matched?}
    VALIDATE -->|No| REPORT[Return unmatched or ambiguous inputs]
    VALIDATE -->|Yes| CATALOG[All ESCO skills except matched existing skills]
    CATALOG --> SCORE[Selected GNN scores occupation-skill pairs]
    SCORE --> RANK[Deterministic descending score ranking]
    RANK --> TOPK[Return Top-K with uncalibrated compatibility scores]
    TOPK --> EXPORT[Results, skill-gap analysis and CSV export]
```

The engine personalizes through the matched profile, acquired-skill exclusion,
and ranking for the target occupation. It does not create user nodes or learn
individual preferences. A recommendation may not have a direct ESCO
occupation-skill relation; the UI labels this distinction.
