"""Phase 7 evaluation and comparison for existing GNN and classical artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch

from src.gnn.graph_data import (
    GraphProtocol,
    build_pyg_data,
    load_graph_tables,
    split_positive_edges,
)
from src.gnn.models import GraphSAGELinkPredictor, RGCNLinkPredictor


RANDOM_SEED = 42


def ndcg_at_k(relevance: np.ndarray, k: int) -> float:
    gains = relevance[:k].astype(np.float64)
    discounts = 1.0 / np.log2(np.arange(2, len(gains) + 2))
    dcg = float(np.sum(gains * discounts))
    ideal = np.sort(relevance)[::-1][:k]
    idcg = float(
        np.sum(ideal * (1.0 / np.log2(np.arange(2, len(ideal) + 2))))
    )
    return dcg / idcg if idcg else 0.0


def ranking_metrics_for_frame(
    ranking_frame: pd.DataFrame,
    k_values: Iterable[int] = (5, 10),
) -> tuple[dict[str, float], pd.DataFrame]:
    """Calculate macro ranking metrics and per-occupation results."""
    rows = []
    for occupation_uri, group in ranking_frame.groupby("source_uri"):
        ranked = group.sort_values("score", ascending=False)
        positives = set(group.loc[group["label"].eq(1), "target_uri"])
        relevant_total = len(positives)
        record = {"occupation_uri": occupation_uri, "positive_count": relevant_total}
        ranked_ids = ranked["target_uri"].to_numpy()
        hit_positions = np.flatnonzero(
            np.array([skill_id in positives for skill_id in ranked_ids])
        )
        record["MRR"] = (
            float(1.0 / (hit_positions[0] + 1)) if len(hit_positions) else 0.0
        )
        for k in k_values:
            top = ranked.head(k)
            hits = int(top["label"].sum())
            record[f"Precision@{k}"] = hits / k
            record[f"Recall@{k}"] = hits / relevant_total if relevant_total else 0.0
            relevance = top["label"].to_numpy(dtype=np.float64)
            record[f"NDCG@{k}"] = ndcg_at_k(relevance, k)
        rows.append(record)
    per_occupation = pd.DataFrame(rows)
    metrics = {"MRR": float(per_occupation["MRR"].mean())}
    for k in k_values:
        metrics[f"Precision@{k}"] = float(per_occupation[f"Precision@{k}"].mean())
        metrics[f"Recall@{k}"] = float(per_occupation[f"Recall@{k}"].mean())
        metrics[f"NDCG@{k}"] = float(per_occupation[f"NDCG@{k}"].mean())
    return metrics, per_occupation


def build_gnn_ranking_frame(
    root: Path,
    checkpoint_name: str,
    model_name: str,
) -> tuple[dict[str, float], pd.DataFrame, pd.DataFrame]:
    """Reevaluate an existing GNN checkpoint with a 10-negative ranking protocol."""
    root = Path(root)
    frames = load_graph_tables(root)
    protocol = GraphProtocol(
        seed=RANDOM_SEED,
        ranking_negatives_per_positive=10,
    )
    positives = split_positive_edges(frames["occupation_skill"], protocol)
    data, _, offsets = build_pyg_data(frames, positives["train"])
    occupation_offset = int(offsets["occupation_offset"][0])
    skill_offset = int(offsets["skill_offset"][0])

    if model_name == "GraphSAGE":
        model = GraphSAGELinkPredictor(
            in_channels=data.num_node_features,
            hidden_channels=64,
            embedding_channels=32,
            dropout=0.25,
        )
        edge_type_model = False
    elif model_name == "R-GCN":
        model = RGCNLinkPredictor(
            in_channels=data.num_node_features,
            num_relations=6,
            hidden_channels=48,
            embedding_channels=24,
            num_bases=8,
            dropout=0.25,
        )
        edge_type_model = True
    else:
        raise ValueError(f"Unknown GNN model: {model_name}")
    checkpoint = root / "models" / "gnn" / checkpoint_name
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    model.eval()

    rng = np.random.default_rng(RANDOM_SEED + 1)
    complete_positive = set(
        zip(
            frames["occupation_skill"]["source_id"],
            frames["occupation_skill"]["target_id"],
        )
    )
    skill_ids = frames["skills"]["skill_uri"].tolist()
    skill_local = frames["skills"].set_index("skill_uri")["skill_idx"]
    occupation_local = frames["occupations"].set_index("occupation_uri")["occupation_idx"]

    ranking_rows = []
    with torch.no_grad():
        if edge_type_model:
            embeddings = model.encode(data.x, data.edge_index, data.edge_type)
        else:
            embeddings = model.encode(data.x, data.edge_index)

        for row in positives["test"].itertuples(index=False):
            ranking_rows.append(
                {"source_uri": row.source_id, "target_uri": row.target_id, "label": 1}
            )
            for _ in range(protocol.ranking_negatives_per_positive):
                skill_uri = str(rng.choice(skill_ids))
                pair = (row.source_id, skill_uri)
                if pair in complete_positive:
                    continue
                ranking_rows.append(
                    {"source_uri": row.source_id, "target_uri": skill_uri, "label": 0}
                )
        ranking_frame = pd.DataFrame(ranking_rows).drop_duplicates(
            ["source_uri", "target_uri"]
        )
        source_indices = (
            ranking_frame["source_uri"].map(occupation_local).astype(int).to_numpy()
        )
        target_indices = (
            ranking_frame["target_uri"].map(skill_local).astype(int).to_numpy()
        )
        source_tensor = torch.tensor(
            occupation_offset + source_indices,
            dtype=torch.long,
        )
        target_tensor = torch.tensor(
            skill_offset + target_indices,
            dtype=torch.long,
        )
        scores = torch.sigmoid(
            model.decode(embeddings, source_tensor, target_tensor)
        ).cpu().numpy()
    ranking_frame["score"] = scores
    metrics, per_occupation = ranking_metrics_for_frame(ranking_frame)
    metrics.update(
        {
            "model": model_name,
            "candidate_protocol": "test_positive_plus_10_negative_skills",
            "test_occupations": int(ranking_frame["source_uri"].nunique()),
        }
    )
    return metrics, per_occupation, ranking_frame


def aggregate_saved_comparison(root: Path) -> pd.DataFrame:
    """Merge classical and GNN artifacts, retaining available metrics only."""
    root = Path(root)
    classical = pd.read_csv(root / "reports" / "classical_ml" / "ranking_comparison.csv")
    classical_binary = pd.read_csv(
        root / "reports" / "classical_ml" / "model_comparison.csv"
    )
    binary_by_model = classical_binary.set_index("model")
    classical = classical.rename(
        columns={
            "Precision@5": "precision_at_5",
            "Recall@5": "recall_at_5",
            "NDCG@5": "ndcg_at_5",
            "MRR": "mrr",
            "Precision@10": "precision_at_10",
            "Recall@10": "recall_at_10",
            "NDCG@10": "ndcg_at_10",
        }
    )
    for index, row in classical.iterrows():
        model = row["model"]
        if model in binary_by_model.index:
            for source, target in [
                ("precision", "precision"),
                ("recall", "recall"),
                ("f1", "f1"),
                ("roc_auc", "roc_auc"),
                ("pr_auc", "pr_auc"),
            ]:
                classical.loc[index, target] = float(binary_by_model.loc[model, source])
    classical["family"] = "Classical"
    return classical


def best_for_metrics(comparison: pd.DataFrame) -> dict[str, str]:
    """Identify the best model for each available metric."""
    best = {}
    rank_higher = [
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "pr_auc",
        "precision_at_5",
        "recall_at_5",
        "ndcg_at_5",
        "mrr",
        "precision_at_10",
        "recall_at_10",
        "ndcg_at_10",
    ]
    for metric in rank_higher:
        if metric not in comparison or comparison[metric].dropna().empty:
            continue
        best_row = comparison.loc[comparison[metric].astype(float).idxmax()]
        best[metric] = str(best_row["model"])
    return best


def write_phase7_outputs(
    root: Path,
    comparison: pd.DataFrame,
    gnn_details: dict[str, pd.DataFrame],
    gnn_ranking_frames: dict[str, pd.DataFrame],
) -> dict[str, object]:
    root = Path(root)
    report_dir = root / "reports" / "phase7"
    figure_dir = root / "reports" / "figures" / "phase7"
    report_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    comparison_path = report_dir / "model_comparison.csv"
    comparison.to_csv(comparison_path, index=False)

    per_occupation = []
    for model_name, frame in gnn_details.items():
        frame = frame.copy()
        frame["model"] = model_name
        per_occupation.append(frame)
    per_occupation = pd.concat(per_occupation, ignore_index=True)
    per_occupation.to_csv(report_dir / "per_occupation_metrics.csv", index=False)

    frequent = {}
    false_predictions = {}
    for model_name, ranking_frame in gnn_ranking_frames.items():
        top_recommended = (
            ranking_frame.sort_values(["source_uri", "score"], ascending=[True, False])
            .groupby("source_uri")
            .head(10)
        )
        frequent[model_name] = (
            top_recommended["target_uri"].value_counts().head(20).to_dict()
        )
        binary_candidates = ranking_frame.copy()
        binary_candidates["predicted"] = (
            binary_candidates["score"] >= 0.5
        ).astype(int)
        false_predictions[model_name] = {
            "false_positives": int(
                (
                    binary_candidates["predicted"].eq(1)
                    & binary_candidates["label"].eq(0)
                ).sum()
            ),
            "false_negatives": int(
                (
                    binary_candidates["predicted"].eq(0)
                    & binary_candidates["label"].eq(1)
                ).sum()
            ),
        }

    report = {
        "methodology": {
            "seed": RANDOM_SEED,
            "positive_split": "70/10/20",
            "negative_protocol": "known positive pairs excluded",
            "ranking_protocol": "test positive plus 10 negative skills",
            "classical_validation": "saved Phase 5 artifacts",
            "gnn_validation": "reranked saved GraphSAGE/R-GCN checkpoints",
            "no_gnn_retraining": True,
            "no_classical_retraining": True,
        },
        "best_for_metrics": best_for_metrics(comparison),
        "frequently_recommended_skills": frequent,
        "false_predictions": false_predictions,
        "comparison_path": str(comparison_path),
        "per_occupation_path": str(report_dir / "per_occupation_metrics.csv"),
    }
    report_path = report_dir / "phase7_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return {
        "comparison": str(comparison_path),
        "report": str(report_path),
        "per_occupation": str(report_dir / "per_occupation_metrics.csv"),
        "figures": str(figure_dir),
    }
