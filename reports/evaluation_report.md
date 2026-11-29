# Evaluation Status

## Result status

No corrected model-comparison metrics are reported yet. The available baseline and GNN checkpoints and saved metrics predate the corrected disjoint-negative protocol and must not be presented as final comparison results.

The evaluation implementation now:

- selects GraphSAGE versus R-GCN using validation NDCG@10 before test evaluation;
- uses exact, unique ranking candidate sets shared by classical and GNN workflows;
- excludes every known positive and binary train/validation negative from test ranking candidates;
- evaluates link prediction with ROC-AUC and average precision, and ranking with Precision@K, Recall@K, NDCG@K, and MRR.

The seed-42 test candidate frame was verified against the local integrated data: 25,211 positive links plus 252,110 sampled negatives, for 277,321 unique occupation-skill pairs. The classical and GNN pipelines generated identical test candidate URI pairs.

## Required before reporting model values

1. Retrain the classical baselines and both GNNs using the corrected shared negative sampler.
2. Execute Phase 7 to choose the GNN by validation NDCG@10 and evaluate the test split once.
3. Generate `reports/model_comparison.csv` from the resulting actual artifacts.

Only seed 42 is configured, so the results will remain single-seed evidence. Ranking metrics are sampled-candidate metrics, not full-catalog ranking results. No comparative performance conclusion is supported until the corrected experiments have run.
