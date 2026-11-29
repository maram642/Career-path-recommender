# Project Audit

**Project:** Career-Path Recommendation Using Graph Neural Networks\
**Audit date:** 2026-11-29\
**Scope:** Current repository source, notebooks, local datasets and generated artifacts, model checkpoints, reports, tests, documentation, Git state, and Pylance import/diagnostic results.

## Executive Summary

The repository is a substantial working prototype with valid ESCO preprocessing, an integrated Job–Occupation–Skill graph, implemented classical baselines, GraphSAGE and R-GCN link predictors, a recommendation engine, and a Streamlit application. The local ESCO and graph reports show sound identifier preservation and referential integrity.

It is **not ready for final scientific evaluation**. Phase 7 chooses a final model using test-set metrics; the recommendation engine forms candidates from the complete occupation–skill truth table; job-title mappings have no measured accuracy; and the raw LinkedIn dataset and graph-building pipeline are absent. Existing ranking results are single-seed, sampled-candidate results and must not be presented as unbiased full-catalog recommendation performance.

The initial Git state was clean at `2d21eaf` (`main`, tracking `origin/main`). No implementation changes were made before this report. The repository has 45 tracked files; data, models, and reports are local and ignored by Git.

## Repository Inventory and Execution Flow

| Area | Contents and observed state |
|---|---|
| Application | `app.py`; Streamlit UI with Home, Recommendation, Results, Skill Gap, and About pages. Recommendation export is implemented. No separate Model Performance page. |
| Data source and transformations | `src/data/` contains ESCO loading, exploration, preprocessing, validation, LinkedIn-to-ESCO matching, graph integration, and classical baseline utilities. |
| GNN and evaluation | `src/gnn/` contains homogeneous PyG graph construction, GraphSAGE/R-GCN models, training helpers, recommendation helper, and Phase 7 evaluation. |
| Recommendation | `src/recommendation/` contains profile matching, candidate generation, scoring, and explanations. |
| Notebooks | Ten notebooks cover ESCO EDA/preprocessing/graph tables, mapping, integration, baselines, GraphSAGE, R-GCN, comparison, and recommendation. All code cells currently have null execution counts and empty outputs; notebooks alone therefore do not evidence execution. |
| Tests | Four test modules cover GNNs, recommendation, Streamlit source checks, and system functions. Tests use local data/checkpoints. |
| Documentation/configuration | Five phase documents, README, `requirements.txt`, `pytest.ini`, and Streamlit theme configuration. Dependencies are not version-pinned; no lockfile or project-level environment manifest is present. |
| Local datasets/artifacts | `data/` is about 1.8 GiB; `models/` about 58 MiB; `reports/` about 1.7 MiB. They are excluded from Git. `data/No need/` contains six ESCO CSVs byte-for-byte identical to the corresponding `data/raw/esco/` files. |
| Missing source | No raw LinkedIn CSV or LinkedIn graph-construction source pipeline is present. Current mapping consumes prebuilt LinkedIn graph tables. |

### Actual execution order

1. `notebooks/01_esco_exploration.ipynb` reads raw ESCO and writes EDA reports/figures.
2. `notebooks/02_esco_preprocessing.ipynb` creates cleaned ESCO tables and exclusion files.
3. `notebooks/03_build_esco_graph_tables.ipynb` builds ESCO graph tables.
4. `notebooks/04_map_linkedin_to_esco.ipynb` consumes the **prebuilt** LinkedIn graph, maps labels, and writes review tables.
5. `notebooks/05_build_integrated_graph.ipynb` builds and validates the integrated graph.
6. `notebooks/06_classical_ml_baselines.ipynb` trains classical baselines and writes metrics/checkpoints.
7. `notebooks/07_graphsage.ipynb` and `notebooks/08_rgcn.ipynb` train the GNN models.
8. `notebooks/09_phase7_evaluation.ipynb` aggregates/reranks saved models, writes comparison outputs, and selects a final model.
9. `notebooks/10_personalized_recommendation.ipynb` exercises the recommendation engine; `app.py` serves the UI.
10. Tests and `src/phase10_reporting.py` provide system checks/reporting.

The order is notebook-dependent rather than exposed through a reproducible CLI pipeline. Re-running notebooks may overwrite local datasets, checkpoints, and reports.

## Phase Status

| Phase | Expected functionality | Actual status | Problems | Required actions |
|---|---|---|---|---|
| 1 — ESCO exploration | Inspect raw schemas, quality, and graph statistics | COMPLETED AND VERIFIED | Optional ESCO fields are often empty; raw LinkedIn data is unavailable for equivalent exploration. | Preserve the verified raw ESCO report; document optional-field semantics. |
| 2 — ESCO preprocessing | Deterministic cleaning with URI and relation preservation | COMPLETED AND VERIFIED | Duplicate-URI rows are excluded by first-row order; raw rows differ only in `modifiedDate`. | Keep exclusions auditable and document the deterministic row-selection rule. |
| 3 — Occupation mapping | Reproducible, validated LinkedIn-to-ESCO mapping | PARTIALLY COMPLETED | Exact/fuzzy mapping runs, but there is no manually measured accuracy; most rows are review/unmatched. | Establish a reviewed gold sample and report precision/coverage by status. |
| 4 — Heterogeneous graph | Integrate typed Job, Occupation, Skill nodes/edges | PARTIALLY COMPLETED | Three edge types are integrated and validated, but job-skill integration is sparse; skill-skill data is not integrated; GNN uses homogeneous `Data`. | Document the relational encoding and intended relation scope; quantify alternate-path exposure. |
| 5 — Classical baselines | Comparable occupation–skill pair prediction | PARTIALLY COMPLETED | Logistic Regression, Random Forest, XGBoost, and popularity baseline artifacts exist. The negative sampler ignores its `count_per_positive` argument; test ranking candidate counts can be short. | Fix sampling contract and use the exact same candidate pairs for each model. |
| 6 — GraphSAGE/R-GCN | Train relation-aware link predictors with validation | IMPLEMENTED BUT NOT VERIFIED | Checkpoints/history exist and forward passes are tested; a clean training run was not repeated for this audit. One seed only. | Rerun after protocol corrections and preserve configs, histories, and checkpoints. |
| 7 — Evaluation | Fair model comparison and unbiased final test | PARTIALLY COMPLETED | Final selection averages test NDCG/MRR/PR-AUC; ranking uses sampled negatives; no multi-seed or relation ablation. | Select using validation only, then evaluate test once using a fixed candidate protocol. |
| 8 — Recommendation | Rank missing skills for an occupation/profile | PARTIALLY COMPLETED | Candidate generator filters the complete ESCO occupation–skill relation table, so it only re-ranks known positives. No learned user embedding. | Score the eligible skill catalogue without consulting the complete target relation table. |
| 9 — Streamlit | End-to-end UI, model performance, analysis, export | PARTIALLY COMPLETED | Five pages exist, not the requested Model Performance page; no browser test. The engine only supports GraphSAGE. | Add a real model-comparison page, exercise the app, and clarify score semantics/model support. |
| 10 — Testing | Data, graph, model, engine, UI, integration, E2E | PARTIALLY COMPLETED | Historical report records 27 passing tests, but no current-mission rerun yet; Streamlit checks inspect source rather than launching the app. Several tests assert scaffolding rather than the behavior named. | Add focused data/mapping/leakage/candidate tests and an actual startup/E2E check. |
| 11 — Documentation/finalization | Reproducible instructions, results, limitations, diagrams | PARTIALLY COMPLETED | README is brief; phase docs do not fully align with the requested deliverables; result artifacts are ignored/unpublished. | Create the audit, evaluation, and final status reports; document data setup, actual results, limitations, and contributions. |

## Data Quality and Graph Evidence

### ESCO

The local raw files and EDA/preprocessing reports agree:

| Dataset | Raw dimensions | Clean rows | Notes |
|---|---:|---:|---|
| Occupations | 3,043 × 15 | 3,039 | Four duplicate concept URIs; zero empty URIs or exact duplicate rows. |
| Skills | 13,960 × 13 | 13,939 | Twenty-one duplicate concept URIs; zero empty URIs or exact duplicate rows. |
| Occupation–skill relations | 126,051 × 6 | 126,051 | 67,600 essential; 58,451 optional; zero duplicate pairs or invalid references. |

All 126,051 relationships reference existing cleaned occupations and skills. The relationship table references 13,475 distinct skills, leaving 464 cleaned skills without an occupation relation. All occupations have relations. The raw report records 59 missing `skillType` values in the relation file; several other ESCO columns are optional and have substantial expected missingness. The duplicate-URI records differ only in `modifiedDate`; preprocessing preserves ESCO URIs and both essential and optional relationships.

### LinkedIn and mapping

The available local graph—not the raw source dataset—contains 122,090 jobs, 35 broad skill categories, and 205,767 job-skill edges. The job table has eight fields (`job_idx`, `job_id`, `title`, `description`, `experience_level`, `work_type`, `location`, `title_clean`); job IDs are unique. Raw data provenance, original source columns, licensing, extraction, and skill-extraction quality are **NOT VERIFIED**.

Mapping report:

- Job mappings: 6,983 accepted; 109,784 needs review; 5,323 unmatched.
- Skill-category mappings: 3 accepted; 31 needs review; 1 unmatched.
- The reported 95.64% job “coverage” and 97.14% skill-category “coverage” count non-empty candidate URIs, including review cases; they are not accepted mapping rates.
- Fuzzy matching is RapidFuzz WRatio with a 95 score threshold, unique-candidate/margin requirement, and review from 80. Semantic matching is not run.
- No manual accuracy assessment exists. Candidate similarity scores are not probabilities.

### Integrated graph

The integrated table reports **139,068 nodes** (122,090 Job, 3,039 Occupation, 13,939 Skill) and **142,283 edges** (9,249 Job–Skill, 6,983 Job–Occupation, 126,051 Occupation–Skill). The graph validator reports unique identifiers/indices, no duplicate edges, valid endpoints, and preserved essential/optional labels.

There are 106,624 jobs and 464 skills isolated across all integrated edges. The degree report’s 112,928 isolated jobs is specifically for the Job–Skill relation, not the whole graph. Prior graph connectivity analysis found 107,089 components: one component of 31,980 nodes and 107,088 singleton nodes. Graph construction is genuinely typed in its tables, but the GNN training representation is a single PyG `Data` object with node-type features and relation IDs. GraphSAGE ignores relation IDs; R-GCN uses six forward/reverse relation IDs. No Skill–Skill edges are integrated, although raw ESCO skill-skill data exists.

## ML, Evaluation, and Recommendation Findings

- Both GNNs are two-layer link predictors with an MLP decoder. Node features are 70-dimensional (64 hashed text, 3 node-type, 3 training-positive degree features). GraphSAGE uses SAGEConv; R-GCN uses RGCNConv with six relation IDs.
- The positive split is edge-level 70/10/20 with seed 42. Direct validation/test target edges and their reverse message-passing edges are excluded. Negative sampling excludes all known positive pairs.
- Job–Occupation and Job–Skill edges remain in the message-passing graph. Whether these create alternative paths that expose particular held-out labels was not quantified; this remains **NOT VERIFIED**. The split is transductive, not a cold-start occupation/skill evaluation.
- The GNN training helper uses BCE-with-logits, Adam, validation-loss checkpointing/early stopping, and gradient clipping. Existing notebooks train on CPU. No multi-seed evidence exists.
- Baselines use occupation/skill metadata and training-only degree features; the Phase 5 notebook selects model hyperparameters by validation PR-AUC. Classical and GNN ranking paths both use positive test pairs with up to 10 random negatives, but rejected-positive collisions and duplicate negatives can reduce the actual candidate count.
- Phase 7 aggregates saved binary metrics and reranked GNN checkpoints; it does not retrain models. Its final selection explicitly uses test metrics, invalidating the selected model as an unbiased winner. Existing result files are exploratory, not confirmatory.
- The engine normalizes/matches profile skills, excludes matched skills, ranks model scores, and provides ESCO relation-based explanations. Since candidates are generated from the complete target relation table, it does not test discovery of unseen links. There are no learned user nodes/embeddings.
- The app uses the shared recommendation engine, loads real graph/model artifacts, caches the engine, and provides CSV export. It currently has five pages; the requested Model Performance page is absent. Current local selected model is GraphSAGE; the engine rejects any selected model other than GraphSAGE.
- Scores are sigmoid outputs trained on balanced samples. The `occupation_skill_link_probability` label is not backed by calibration evidence.

Archived single-seed figures exist in `reports/classical_ml/`, `reports/gnn/`, and `reports/phase7/`. Because Phase 7 chooses among models using test results and the ranking pool is sampled, those figures must not be reported as unbiased full-catalog performance. No corrected comparison was executed during this audit.

## Tests, Dependencies, and Reproducibility

- Four test files are present. The stored Phase 10 report records **27 passed, 0 failed**, but this audit has not rerun them yet. That report records 209.04 seconds; a previous audit run observed 27 passing tests in 266.31 seconds. The discrepancy means runtime should be freshly recorded.
- Existing UI tests verify source strings/navigation labels, not a running browser application. `test_model_loading_missing_checkpoint_is_safe` checks only that a path is absent, not the engine’s missing-checkpoint behavior. The CSV test builds a DataFrame independently rather than calling an export helper. The memory assertion only checks that RSS did not decrease.
- Pylance import analysis found no unresolved project imports in the selected workspace interpreter. Diagnostics reported unused imports/parameters, including `count_per_positive` and several unused imports; there were no reported type/import errors.
- `requirements.txt` is unpinned. README setup depends on externally restoring local data and models. No raw LinkedIn acquisition pipeline, checksummed manifest, lockfile, CI workflow, or clean-environment test is present.
- README documents code/notebooks/docs publication while excluding datasets, checkpoints, and reports. That is consistent with the chosen public source-only snapshot, but means a fresh public clone cannot run the recommender or reproduce the recorded experiments without obtaining those artifacts separately.

## Duplicate, Unused, and Suspicious Components

- `data/No need/` contains six exact SHA-256 duplicates of raw ESCO CSVs; whether the folder is intentionally retained is undocumented.
- Mapping normalization is implemented separately in `linkedin_esco_mapping.py` and `profile_processor.py`; similar logic can drift.
- `src/gnn/recommender.py` is a second recommendation helper alongside the application engine. Its caller relationship and intended public role should be clarified before removing or consolidating it.
- The app and its engine separately load overlapping graph tables, increasing memory use.
- Generated reports contain machine-specific absolute paths and are ignored by Git.
- No data file should be deleted as part of this audit; the exact duplicate ESCO copies are noted, not removed.

## Prioritized Required Actions

1. Fix the evaluation protocol: select on validation only; reserve test for one final evaluation.
2. Fix recommendation candidate generation to rank the full eligible skill catalogue rather than filtering the complete ground-truth relation table.
3. Make candidate sets deterministic, collision-safe, and identical across all compared models; report actual candidate counts.
4. Measure mapping precision using a manually reviewed, representative sample; report accepted/review/unmatched rates separately.
5. Quantify alternate-path exposure and document the prediction-time information boundary.
6. Rerun baseline and GNN experiments with a reproducible config and multiple seeds where feasible; regenerate reports only from actual runs.
7. Add Model Performance UI page and real startup/E2E validation; retain CSV export.
8. Document data acquisition/provenance, dependency versions, execution order, contribution boundaries, and all limitations.
9. Create `reports/model_comparison.csv`, `reports/evaluation_report.md`, and `reports/final_project_status.md` only after corrected experiments are actually executed; do not copy old test-selected results as final evidence.

## Safe Execution Commands (Current Repository)

From the project root, after dependencies and local data/model artifacts are available:

```powershell
python -m pip install -r requirements.txt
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
python -m pytest -q
python -m streamlit run app.py
```

These are the current notebook commands, not yet a validated clean-room workflow. The LinkedIn raw preprocessing stage remains unavailable.

## Follow-up Remediation

The following code changes were made after the initial audit. Raw datasets and existing model checkpoints were not modified during these changes.

- Recommendation candidates now come from the full ESCO skill catalogue, excluding matched profile skills, rather than filtering on the complete occupation-skill truth table.
- Classical and GNN experiments now call one shared negative sampler. Binary negatives are exact-count, absent from every known positive, and disjoint across train/validation/test. A real-data check confirmed the split positives and binary negatives match across both pipelines.
- The fixed ranking candidate protocol produces exactly 10 unique negative skills per held-out positive. Test candidates also exclude binary train/validation negatives. With the local seed-42 split, the test pool contains 25,211 positives and 252,110 negatives (277,321 unique pairs), and the classical/GNN candidate URI pairs were verified identical.
- Ranking NDCG now calculates the ideal ranking from all candidate labels, including relevant links outside the top-k window.
- Phase 7 notebook logic now selects GraphSAGE versus R-GCN by validation NDCG@10 before running test evaluation. The evaluation helper shares graph construction and checkpoint embeddings across validation/test. This corrected evaluation has not yet been executed, and the saved checkpoints have not been retrained under the disjoint-negative protocol.
- Phase 8 now supports either selected GNN architecture, records an input-sensitive runtime-cache signature, and keeps recommendations independent of complete target relation truth.
- The Streamlit UI has a Model Performance page and discloses sampled-ranking and score-calibration limitations. A live browser/startup check remains outstanding.
- Automated coverage now includes candidate collisions, NDCG ideal ranking, negative-split disjointness, existing-skill exclusion, and the Data Scientist end-to-end scenario. See the final status report for the fresh test run.

### Remaining scientific and operational blockers

- Corrected baseline/GNN training and the full corrected evaluation have not been rerun. Archived numerical comparisons remain invalid for final claims, so no corrected model-comparison values are reported yet.
- The project still has only one configured seed and no relation ablation or statistical test.
- From the current seed-42 split, the LinkedIn Job-Occupation-Job-Skill graph contains alternate two-hop evidence for 1 of 12,605 validation positives and 6 of 25,211 test positives. This is external graph evidence rather than a direct held-out Occupation-Skill edge; it is retained because LinkedIn context is part of the project, and the scope must remain explicit.
- Raw LinkedIn source data and the LinkedIn graph construction pipeline remain unavailable, preventing raw-source provenance verification and a clean-room rerun of the mapping/integration stages.
