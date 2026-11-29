# Phase 7 - Model Evaluation, Comparison and Experimental Analysis

## Methodology

Phase 7 evaluates saved artifacts without retraining the classical or GNN models.

- Seed: 42
- Positive split: 70% train, 10% validation, 20% test
- Known ESCO occupation-skill positives are excluded from every negative sample
- Binary negative pairs are unique across train, validation and test.
- Ranking candidates use each held-out positive plus exactly 10 unique negative skills per occupation-positive pair. Ranking negatives also exclude all known ESCO links and binary train/validation negatives.
- GraphSAGE and R-GCN are evaluated using their saved checkpoints
- Classical metrics come from the saved Phase 5 artifacts
- No statistical multi-seed experiment was available

GNN selection is performed using validation NDCG@10 before test metrics are evaluated. The test set is for final reporting only. Binary and ranking metrics use separate candidate protocols; ranking is sampled-candidate evaluation, not a full-catalog ranking.

## Comparison

The corrected comparison outputs are written to:

- `reports/model_comparison.csv`
- `reports/evaluation_report.md`
- `reports/phase7/model_comparison.csv`

The historical result files were generated under the earlier candidate sampler and test-selected model protocol. They are exploratory only and must not be used as final results. The corrected experiment must be executed before reporting model values or metric winners.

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

The Phase 7 notebook selects GraphSAGE versus R-GCN by validation NDCG@10 only, before running test evaluation. The selected checkpoint and architecture parameters are saved after test metrics are produced.

The selected artifact is:

- `models/phase7/selected_model.pt`
- `models/phase7/selected_model_config.json`

This is the validation-selected model for deployment, not proof of statistical dominance.

## Limitations

- Only seed 42 is currently configured; multiple seeds are needed for robustness.
- Classical individual checkpoints are not all saved.
- GNN binary and classical binary test protocols are not identical artifacts.
- No R-GCN relation ablation was run.
- No paired statistical significance test was run.
- Candidate negatives are sampled; no full-catalog ranking result is available.
- Per-occupation results are sensitive to the number of test positives.
- LinkedIn mappings remain incomplete for many jobs and skill categories.

## Visualizations

- `reports/figures/phase7/phase7_ranking_comparison.png`
- `reports/figures/phase7/phase7_binary_comparison.png`
