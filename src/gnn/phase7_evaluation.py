"""Phase 7 evaluation and comparison for existing GNN and classical artifacts."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

from src.gnn.graph_data import (
    GraphProtocol,
    build_pyg_data,
    load_graph_tables,
    sample_negative_pairs,
    split_positive_edges,
)
from src.gnn.models import GraphSAGELinkPredictor, RGCNLinkPredictor
from src.gnn.training import evaluate_binary, pair_tensors
from src.data.ranking_candidates import build_ranking_candidates


RANDOM_SEED = 42


@dataclass(frozen=True)
class GNNEvaluationContext:
    frames: dict[str, pd.DataFrame]
    positives: dict[str, pd.DataFrame]
    negatives: dict[str, pd.DataFrame]
    data: Data
    occupation_offset: int
    skill_offset: int
    complete_positive_pairs: set[tuple[str, str]]


def build_gnn_evaluation_context(root: Path) -> GNNEvaluationContext:
    """Load splits and build the train-only message-passing graph once."""
    frames = load_graph_tables(Path(root))
    protocol = GraphProtocol(
        seed=RANDOM_SEED,
        ranking_negatives_per_positive=10,
    )
    positives = split_positive_edges(frames["occupation_skill"], protocol)
    negatives = sample_negative_pairs(
        frames["occupations"],
        frames["skills"],
        positives,
        protocol,
    )
    data, _, offsets = build_pyg_data(frames, positives["train"])
    complete_positive_pairs = set(
        zip(
            frames["occupation_skill"]["source_id"].astype(str),
            frames["occupation_skill"]["target_id"].astype(str),
        )
    )
    return GNNEvaluationContext(
        frames=frames,
        positives=positives,
        negatives=negatives,
        data=data,
        occupation_offset=int(offsets["occupation_offset"][0]),
        skill_offset=int(offsets["skill_offset"][0]),
        complete_positive_pairs=complete_positive_pairs,
    )


class GNNLinkPredictorEvaluator:
    """Reuse one checkpoint's embeddings across validation and test evaluation."""

    def __init__(
        self,
        context: GNNEvaluationContext,
        root: Path,
        checkpoint_name: str,
        model_name: str,
    ) -> None:
        self.context = context
        self.model_name = model_name
        self.model: GraphSAGELinkPredictor | RGCNLinkPredictor
        if model_name == "GraphSAGE":
            self.model = GraphSAGELinkPredictor(
                in_channels=context.data.num_node_features,
                hidden_channels=64,
                embedding_channels=32,
                dropout=0.25,
            )
        elif model_name == "R-GCN":
            self.model = RGCNLinkPredictor(
                in_channels=context.data.num_node_features,
                num_relations=6,
                hidden_channels=48,
                embedding_channels=24,
                num_bases=8,
                dropout=0.25,
            )
        else:
            raise ValueError(f"Unknown GNN model: {model_name}")

        checkpoint = Path(root) / "models" / "gnn" / checkpoint_name
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        self.model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
        self.model.eval()
        with torch.no_grad():
            if isinstance(self.model, RGCNLinkPredictor):
                self.embeddings = self.model.encode(
                    context.data.x,
                    context.data.edge_index,
                    context.data.edge_type,
                )
            else:
                self.embeddings = self.model.encode(
                    context.data.x,
                    context.data.edge_index,
                )

    def evaluate(
        self,
        split_name: str,
    ) -> tuple[dict[str, float], pd.DataFrame, pd.DataFrame]:
        if split_name not in {"validation", "test"}:
            raise ValueError("split_name must be 'validation' or 'test'")

        split_positive = self.context.positives[split_name]
        excluded_splits = (
            ("train",)
            if split_name == "validation"
            else ("train", "validation")
        )
        excluded_pairs = set()
        for excluded_split in excluded_splits:
            excluded_pairs.update(
                zip(
                    self.context.negatives[excluded_split]["source_id"],
                    self.context.negatives[excluded_split]["target_id"],
                )
            )
        candidates = build_ranking_candidates(
            split_positive,
            self.context.complete_positive_pairs,
            self.context.frames["occupations"],
            self.context.frames["skills"],
            negatives_per_positive=10,
            seed=RANDOM_SEED + (1 if split_name == "validation" else 2),
            excluded_pairs=excluded_pairs,
        )

        binary_source, binary_target, binary_labels = pair_tensors(
            split_positive,
            self.context.negatives[split_name],
            self.context.occupation_offset,
            self.context.skill_offset,
        )
        with torch.no_grad():
            binary_logits = self.model.decode(
                self.embeddings,
                binary_source,
                binary_target,
            )
            binary_metrics = evaluate_binary(binary_labels, binary_logits)
            source_tensor = torch.tensor(
                self.context.occupation_offset
                + candidates["source_idx"].astype(int).to_numpy(),
                dtype=torch.long,
            )
            target_tensor = torch.tensor(
                self.context.skill_offset
                + candidates["target_idx"].astype(int).to_numpy(),
                dtype=torch.long,
            )
            scores = torch.sigmoid(
                self.model.decode(self.embeddings, source_tensor, target_tensor)
            ).cpu().numpy()

        ranking_frame = candidates[["source_uri", "target_uri", "label"]].copy()
        ranking_frame["score"] = scores
        metrics, per_occupation = ranking_metrics_for_frame(ranking_frame)
        metrics.update(
            {
                **binary_metrics,
                "model": self.model_name,
                "evaluation_split": split_name,
                "candidate_protocol": (
                    f"{split_name}_positive_plus_10_unique_unlinked_skills_per_positive"
                ),
                "ranking_candidate_count": int(len(ranking_frame)),
                "evaluation_occupations": int(
                    ranking_frame["source_uri"].nunique()
                ),
            }
        )
        return metrics, per_occupation, ranking_frame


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
            relevance = ranked["label"].to_numpy(dtype=np.float64)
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
    split_name: str = "test",
) -> tuple[dict[str, float], pd.DataFrame, pd.DataFrame]:
    """Evaluate one GNN checkpoint on a fixed split and collision-safe candidate pool."""
    context = build_gnn_evaluation_context(root)
    evaluator = GNNLinkPredictorEvaluator(
        context,
        root,
        checkpoint_name,
        model_name,
    )
    return evaluator.evaluate(split_name)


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
    comparison.to_csv(root / "reports" / "model_comparison.csv", index=False)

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
            "ranking_protocol": (
                "held-out positives plus 10 unique sampled skills per positive, "
                "excluding every known positive pair and binary train/validation "
                "negative pairs"
            ),
            "classical_validation": "saved Phase 5 artifacts",
            "gnn_test_evaluation": (
                "saved GraphSAGE/R-GCN checkpoints evaluated using the fixed "
                "test candidate protocol"
            ),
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
