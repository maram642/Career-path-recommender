# Phase 6 - Graph Neural Networks

## Graph representation

Phase 6 uses a unified PyG graph with 139,068 nodes:

- Jobs: 122,090 nodes
- Occupations: 3,039 nodes
- Skills: 13,939 nodes

Node offsets keep the three node types separate. Each node has 70 features:

- 3 node-type features
- 64 hashed text features
- 3 logarithmic degree features

The text features use occupation, skill, or job labels and descriptions. The degree features use training occupation-skill positives only.

## Relations

The graph supports six directed relation IDs:

- 0: Job -> Skill
- 1: Job -> Occupation
- 2: Occupation -> Skill
- 3: reverse Job-Skill
- 4: reverse Job-Occupation
- 5: reverse Occupation-Skill

Validation and test occupation-skill positives are excluded from the training message-passing graph.

## Protocol

The Phase 5 protocol is reused:

- 70% positive training edges
- 10% positive validation edges
- 20% positive test edges
- Seed 42
- One negative pair per positive for split training
- 10 negative candidates per test positive for ranking

Negative pairs are absent from the complete positive relationship set.

## Implemented models

GraphSAGE has two `SAGEConv` layers and an MLP link decoder. R-GCN has two `RGCNConv` layers with basis decomposition and the same MLP link decoder.

Both models use BCE-with-logits loss and Adam. CPU training and early stopping are supported.

## Outputs

- `models/gnn/graphsage_best.pt`
- `models/gnn/rgcn_best.pt`
- `reports/gnn/graphsage_metrics.json`
- `reports/gnn/rgcn_metrics.json`
- `reports/gnn/gnn_model_comparison.csv`
- `reports/gnn/*_history.json`
- `reports/figures/gnn/*.png`

## Execution

Run:

```powershell
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/07_graphsage.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/08_rgcn.ipynb
python -m unittest tests/test_phase6_gnn.py
```

## Inference limitation

`src/gnn/recommender.py` excludes existing skill indices and ranks remaining ESCO skills. It is ready for future occupation or skill URI mapping, but it should not be used to recommend held-out or unseen entities before a graph ID mapping and deployment check is added.
