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
- One unique negative pair per positive for train, validation and test binary evaluation
- Binary negative pairs are disjoint across the three splits.
- 10 unique negative ranking candidates per held-out positive and occupation
- Test ranking candidates exclude known positive pairs and binary train/validation negatives.

Negative pairs are absent from the complete positive relationship set. The test split has six held-out occupation-skill pairs with an alternate Job-Occupation-Job-Skill two-hop path in the current LinkedIn graph; this external evidence is retained and documented rather than treated as direct target-edge leakage.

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

The Phase 8 engine maps occupation/skill URIs to local graph indices, scores the full skill catalogue, and excludes skills matched from the user's profile. It does not create user nodes or claim to learn individual preferences.
