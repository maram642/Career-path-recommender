# Phase 7 - Model Evaluation, Comparison and Experimental Analysis

## Methodology

Phase 7 evaluates saved artifacts without retraining the classical or GNN models.

- Seed: 42
- Positive split: 70% train, 10% validation, 20% test
- Known ESCO occupation-skill positives are excluded from every negative sample
- Ranking candidates use test-positive skills plus 10 sampled negative skills
- GraphSAGE and R-GCN were reranked using their saved checkpoints
- Classical metrics come from the saved Phase 5 artifacts
- No statistical multi-seed experiment was available

The candidate protocol is shared by the classical and GNN ranking artifacts. Binary test sets and ranking candidate sets are still conceptually different: binary results classify tabular pairs or GNN candidate pairs, while ranking metrics rank skills for each test occupation.

## Comparison

The full saved comparison is in:

- `reports/phase7/model_comparison.csv`

Best single-seed saved result for:

- Binary precision: Logistic Regression
- Binary recall: Training Skill Popularity
- Binary F1: XGBoost
- ROC-AUC: XGBoost
- PR-AUC: Random Forest
- Precision@5 and Recall@5: Random Forest
- Precision@10 and Recall@10: Random Forest
- NDCG@5 and NDCG@10: GraphSAGE
- MRR: XGBoost

No model is statistically superior according to repeated-seed evidence because that evidence does not exist.

## Experimental findings

GraphSAGE obtained higher NDCG and MRR than R-GCN in the reranked saved-checkpoint evaluation.

R-GCN has higher test recall and F1 than GraphSAGE, but lower precision and lower ranking PR-AUC.

Random Forest and XGBoost remain strong classical baselines. The popularity baseline is competitive in recall and can remain useful as a simple baseline, but it is not the strongest ranking method overall.

A direct causal ablation of relation types was not run. Therefore, the project can conclude that R-GCN consumes multiple relation types, but it cannot claim that relation types improved performance compared with GraphSAGE without an R-GCN no-relation ablation.

## Per-occupation analysis

Per-occupation metrics are in:

- `reports/phase7/per_occupation_metrics.csv`

The analysis shows substantial variation. Occupations with many test positives can score differently from occupations with only one or two positives. Some occupations receive lower NDCG because a relevant rare or specialized skill is ranked beyond the top 5 or 10 candidates.

## Error analysis

The reranking reports include frequently recommended skills and false-positive/false-negative counts.

Frequently recommended skills are concentrated among broad, highly connected ESCO concepts. This can indicate popularity bias.

Rare and specialized skills may receive lower ranks because:

- they have fewer training edges;
- their text descriptions are poorly matched by hashed features;
- broad skills dominate negative and positive candidate distributions;
- the GNN training objective is binary and does not directly optimize NDCG.

The false-positive/false-negative counts are candidate-ranking approximations and must not be interpreted as the single original training pair count.

## Final model selection

The selection script averages NDCG@5, NDCG@10, MRR, and PR-AUC. It selected GraphSAGE from the available single-seed results.

The selected artifact is:

- `models/phase7/selected_model.pt`
- `models/phase7/selected_model_config.json`

This is the best available ranking candidate for the next implementation phase, not proof of statistical dominance.

## Limitations

- Only seed 42 has saved results.
- Classical individual checkpoints are not all saved.
- GNN binary and classical binary test protocols are not identical artifacts.
- No R-GCN relation ablation was run.
- No paired statistical significance test was run.
- Per-occupation results are sensitive to the number of test positives.
- LinkedIn mappings remain incomplete for many jobs and skill categories.

## Visualizations

- `reports/figures/phase7/phase7_ranking_comparison.png`
- `reports/figures/phase7/phase7_binary_comparison.png`
