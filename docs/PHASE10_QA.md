# Phase 10 - End-to-End Testing, Validation and Optimization

## Test suite

Run:

```powershell
python -m pytest -q
python -m unittest tests/test_phase6_gnn.py tests/test_phase8_recommendation.py tests/test_phase9_streamlit.py
```

The pytest suite covers:

- graph loading and construction
- node mappings
- 70-dimensional features
- GraphSAGE and R-GCN forward passes
- selected checkpoint loading
- skill normalization
- empty, duplicate, unknown and complete profiles
- unknown occupations
- existing-skill exclusion
- ranking and reproducibility
- CSV payload generation
- model loading and inference time

## Application

```powershell
python -m streamlit run app.py
```

## Report

Run:

```powershell
python -c "from pathlib import Path; from src.phase10_reporting import write_phase10_report; print(write_phase10_report(Path.cwd()))"
```

The report is written to `reports/phase10/phase10_test_report.json`.

## Optimizations

A runtime GraphSAGE cache is stored at `models/phase8/graphsage_runtime.pt`. It contains the node features, graph edge index, precomputed embeddings and node offsets.

Measured in the project environment:

- Cold cache creation: approximately 86.7 seconds
- Warm engine loading: approximately 13.3 seconds
- Recommendation inference: approximately 1.4 seconds
- Full pytest suite: 26 tests passed in approximately 3.5 minutes
