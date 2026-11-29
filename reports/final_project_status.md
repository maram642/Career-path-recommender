# Final Project Status

## Executive summary

This repository is a functioning research prototype, not a fully reproducible final experiment. ESCO preprocessing and graph artifacts are locally available and were audited; the recommendation engine now scores the complete eligible skill catalogue and the Streamlit app starts. The evaluation and negative-sampling implementation was corrected, but the available classifiers and GNN checkpoints have **not** been retrained under the corrected protocol. Consequently, no corrected model-comparison values or performance winner are reported.

The fresh validation run completed with **33 tests passed, 0 failed, 3 subtests passed**, and 129 dependency deprecation warnings in 220.66 seconds. A local Streamlit request returned HTTP 200. Browser interactions were not tested.

## Architecture verified in source

1. Clean ESCO occupation, skill and occupation-skill tables preserve concept URIs and essential/optional relation labels.
2. Prebuilt LinkedIn job nodes and accepted job relationships are integrated with ESCO nodes. Raw LinkedIn source data and its graph-construction pipeline are not present.
3. The GNN training representation is a unified PyG `Data` graph with 70-dimensional node features and six directed relation IDs. GraphSAGE uses neighborhood aggregation; R-GCN uses relation-specific convolutions. Both predict occupation-skill links with an MLP decoder.
4. The split holds out occupation-skill positives; the message-passing graph includes train positives plus Job-Skill and Job-Occupation evidence.
5. Recommendation personalization comes from matching the user's skill labels, excluding matched skills, and ranking remaining catalog skills for the target occupation. There are no user nodes or learned user preferences.

## Phase-by-phase status

| Phase | Status | Verified evidence and remaining work |
|---|---|---|
| 1. ESCO exploration | COMPLETED AND VERIFIED | Local raw files: 3,043 occupations, 13,960 skills and 126,051 occupation-skill relations. See [project audit](./project_audit.md). |
| 2. ESCO preprocessing | COMPLETED AND VERIFIED | Clean tables: 3,039 occupations, 13,939 skills and 126,051 relations; references resolve and concept URIs remain preserved. |
| 3. Occupation mapping | PARTIALLY COMPLETED | 6,983 accepted job mappings, 109,784 review, 5,323 unmatched. No reviewed gold sample or mapping-accuracy estimate. |
| 4. Integrated graph | PARTIALLY COMPLETED | 139,068 nodes and 142,283 edges are locally present. Graph tables are typed, but GNN input is homogeneous; raw LinkedIn provenance is unavailable and skill-skill edges are not integrated. |
| 5. Classical baselines | PARTIALLY COMPLETED | Shared, exact negative sampling and corrected ranking candidate construction are implemented. Baselines have not been retrained and re-evaluated with this protocol. |
| 6. GraphSAGE and R-GCN | PARTIALLY COMPLETED | Both link predictors and forward passes are covered by tests. Existing checkpoints were not retrained after negative-split corrections; relation ablation and repeated seeds are absent. |
| 7. Evaluation/comparison | PARTIALLY COMPLETED | Validation-only NDCG@10 selection and shared candidate construction are implemented. The corrected experiment was not run; [evaluation report](./evaluation_report.md) records why no results are published. |
| 8. Recommendation engine | PARTIALLY COMPLETED | Full-catalog candidates, acquired-skill exclusion, deterministic ordering, GraphSAGE/R-GCN loading, and the Data Scientist end-to-end scenario are tested against the currently selected local checkpoint. That checkpoint is still from the earlier training protocol. |
| 9. Streamlit application | PARTIALLY COMPLETED | Career, results, skill-gap, Model Performance and About pages are present. HTTP startup returned 200; no browser interaction test was run. |
| 10. Testing | PARTIALLY COMPLETED | `python -m pytest -q`: 33 passed, 0 failed, 3 subtests passed, 129 warnings, 220.66 seconds. Coverage does not establish model retraining or visual browser correctness. |
| 11. Documentation/finalization | PARTIALLY COMPLETED | Audit, evaluation-status, final-status, implementation-aligned architecture diagrams and Phase 6–10 documentation were updated. The final model comparison and corrected experimental conclusions remain blocked on training/evaluation. |

## Actual validation and data evidence

- **Unit/integration suite:** 33 passed, 0 failed; 3 subtests passed. The suite includes an end-to-end Data Scientist request with Python, SQL, Pandas and Machine Learning, and verifies matched-skill exclusion, finite ordered scores and CSV serialization.
- **Candidate protocol check on local data:** the seed-42 test split contains 25,211 positives and exactly 252,110 unique negative candidates, totaling 277,321 unique pairs. The classical and GNN paths generated identical positive splits, binary negative splits, and test ranking candidate URI pairs.
- **Indirect graph evidence:** a Job-Occupation-Job-Skill path exists for 1 of 12,605 validation positives and 6 of 25,211 test positives. These are external LinkedIn graph paths, not direct held-out Occupation-Skill message-passing edges; the paths are retained and explicitly disclosed.
- **Application startup:** `python -m streamlit run app.py --server.headless true --server.port 8765 --server.fileWatcherType none` started, and `GET /` returned HTTP 200. The server was stopped after the check.
- **Model performance:** no corrected training/evaluation experiment was executed in this mission. Historical saved results selected with test metrics and/or old candidate sampling are not valid final evidence. No metric values or winning model are asserted here, and `reports/model_comparison.csv` has intentionally not been created.

## Remaining blockers and limitations

1. **LinkedIn source data/pipeline unavailable:** raw source provenance, extraction quality, and a clean rerun of mapping/integration cannot be verified from this checkout.
2. **Mapping accuracy unknown:** review/unmatched statuses are available, but no manually adjudicated sample estimates precision.
3. **Corrected experiments outstanding:** retrain Logistic Regression, Random Forest, supported XGBoost, GraphSAGE and R-GCN using disjoint negative splits, then execute Phase 7. Until then, the currently selected local checkpoint is still GraphSAGE under the old protocol.
4. **Single-seed evidence:** only seed 42 is configured. No confidence intervals, statistical tests, relation ablation, or full-catalog ranking metrics are available.
5. **Score interpretation:** recommendation scores are uncalibrated sigmoid compatibility scores, not probabilities of success or modeled personal preferences.
6. **Artifact availability:** datasets, checkpoints and most generated reports remain local and are excluded from Git. A fresh clone needs the corresponding files restored before training or app startup.

## Execution instructions

Run from the project root in PowerShell. These commands require the actual ESCO files and the existing LinkedIn graph/mapping inputs; the LinkedIn raw source dataset is not included.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest -q
```

To rebuild and run the experimental pipeline, execute the notebooks in order. The LinkedIn mapping/integration notebooks require their external/prebuilt LinkedIn inputs.

```powershell
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/01_esco_exploration.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/02_esco_preprocessing.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/03_build_esco_graph_tables.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/04_map_linkedin_to_esco.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/05_build_integrated_graph.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/06_classical_ml_baselines.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/07_graphsage.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/08_rgcn.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/09_phase7_evaluation.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/10_personalized_recommendation.ipynb
python -m streamlit run app.py
```

## Recommended commit structure

1. **`fix: make link-prediction sampling leakage-safe`** — shared negative sampler, ranking candidates, evaluation metrics, and focused tests.
2. **`feat: support full-catalog GNN recommendations`** — recommendation engine, selected GNN inference/cache, Streamlit Model Performance page, and E2E/UI tests.
3. **`docs: document audit and validation limits`** — README/phase docs, audit, test report, evaluation status and final status.

Do not include local datasets or model checkpoints in these commits.
