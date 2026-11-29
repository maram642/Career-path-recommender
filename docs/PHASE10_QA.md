# Phase 10 - End-to-End Testing, Validation and Optimization

## Test suite

Run from the repository root:

```powershell
python -m pytest -q
```

The pytest suite covers:

- graph loading and construction
- node mappings
- 70-dimensional features
- unique, disjoint negative splits and exact ranking-candidate construction
- ranking NDCG with all held-out positives in the ideal ranking
- GraphSAGE and R-GCN forward passes
- selected checkpoint loading
- skill normalization
- empty, duplicate and unknown profiles
- unknown occupations
- existing-skill exclusion
- ranking and reproducibility
- CSV payload generation
- a Data Scientist end-to-end recommendation using Python, SQL, Pandas and Machine Learning

## Application

```powershell
python -m streamlit run app.py
```

Latest validation in this workspace: `python -m pytest -q` completed with 33
passed, 0 failed, 3 subtests passed and 129 dependency warnings in 220.66
seconds. The Streamlit server started and `GET /` returned HTTP 200; browser
interaction was not tested.

## Report

Run:

```powershell
python -c "from pathlib import Path; from src.phase10_reporting import write_phase10_report; print(write_phase10_report(Path.cwd()))"
```

The report is written to `reports/phase10/phase10_test_report.json`.

## Optimizations

The selected-model runtime cache is stored at `models/phase8/model_runtime.pt`. It includes a signature over the selected checkpoint, graph tables, model parameters and random seed; incompatible caches are rebuilt.

Previous test-count and runtime notes were inconsistent. Report only a fresh test run's result; no historical duration or count is treated as current evidence.
