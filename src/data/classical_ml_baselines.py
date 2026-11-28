"""Reproducible occupation-skill baseline dataset and metrics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as np_pd
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


RANDOM_SEED = 42
TEST_NEGATIVE_MULTIPLIER = 20


def load_integrated_tables(root: Path) -> dict[str, pd.DataFrame]:
    """Load all files needed for occupation-skill baseline experiments."""
    root = Path(root)
    integrated = root / "data" / "graph" / "integrated"
    paths = {
        "occupations": integrated / "occupation_nodes.csv",
        "skills": integrated / "skill_nodes.csv",
        "occupation_skill_edges": integrated / "occupation_skill_edges.csv",
    }
    frames = {}
    for name, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing integrated table: {path}")
        frames[name] = pd.read_csv(path, dtype=str, keep_default_na=False)
    return frames


def validate_inputs(frames: dict[str, pd.DataFrame]) -> dict[str, object]:
    """Validate identifiers and occupation-skill relationships."""
    occupations = frames["occupations"]
    skills = frames["skills"]
    edges = frames["occupation_skill_edges"]
    required_occupation = {"occupation_idx", "occupation_uri"}
    required_skill = {"skill_idx", "skill_uri"}
    required_edges = {"source_idx", "target_idx", "source_id", "target_id", "relation_type", "esco_relation_type"}
    missing = {
        "occupations": sorted(required_occupation - set(occupations)),
        "skills": sorted(required_skill - set(skills)),
        "edges": sorted(required_edges - set(edges)),
    }
    if any(missing.values()):
        raise ValueError(f"Missing required columns: {missing}")
    duplicate_pairs = int(
        edges.duplicated(["source_id", "target_id"]).sum()
    )
    return {
        "occupation_count": int(len(occupations)),
        "skill_count": int(len(skills)),
        "relationship_count": int(len(edges)),
        "occupation_uri_unique": bool(occupations["occupation_uri"].is_unique),
        "skill_uri_unique": bool(skills["skill_uri"].is_unique),
        "essential_count": int((edges["esco_relation_type"] == "essential").sum()),
        "optional_count": int((edges["esco_relation_type"] == "optional").sum()),
        "duplicate_pairs": duplicate_pairs,
        "all_source_references_valid": bool(
            edges["source_idx"].isin(occupations["occupation_idx"]).all()
        ),
        "all_target_references_valid": bool(
            edges["target_idx"].isin(skills["skill_idx"]).all()
        ),
    }


def split_positive_edges(
    edges: pd.DataFrame,
    seed: int = RANDOM_SEED,
) -> dict[str, pd.DataFrame]:
    """Split unique positive pairs 70/10/20 with a fixed random seed."""
    positive = edges[
        ["source_idx", "target_idx", "source_id", "target_id", "esco_relation_type"]
    ].drop_duplicates(["source_id", "target_id"]).copy()
    positive["occupation_skill_pair"] = (
        positive["source_id"] + "\x1f" + positive["target_id"]
    )
    rng = np.random.default_rng(seed)
    shuffled = positive.sample(frac=1, random_state=seed).reset_index(drop=True)
    n = len(shuffled)
    train_end = int(n * 0.70)
    validation_end = int(n * 0.80)
    train = shuffled.iloc[:train_end].copy()
    validation = shuffled.iloc[train_end:validation_end].copy()
    test = shuffled.iloc[validation_end:].copy()
    assert set(train["occupation_skill_pair"]).isdisjoint(
        set(validation["occupation_skill_pair"])
    )
    assert set(train["occupation_skill_pair"]).isdisjoint(set(test["occupation_skill_pair"]))
    assert set(validation["occupation_skill_pair"]).isdisjoint(set(test["occupation_skill_pair"]))
    return {"train": train, "validation": validation, "test": test}


def sample_negative_pairs(
    occupations: pd.DataFrame,
    skills: pd.DataFrame,
    positive_splits: dict[str, pd.DataFrame],
    count_per_positive: int,
    seed: int,
) -> dict[str, pd.DataFrame]:
    """Sample pairs absent from the complete positive relationship set."""
    complete_positive = set(
        zip(
            positive_splits["train"]["source_id"],
            positive_splits["train"]["target_id"],
        )
    )
    complete_positive.update(
        zip(
            positive_splits["validation"]["source_id"],
            positive_splits["validation"]["target_id"],
        )
    )
    complete_positive.update(
        zip(
            positive_splits["test"]["source_id"],
            positive_splits["test"]["target_id"],
        )
    )
    occupation_ids = occupations["occupation_uri"].astype(str).tolist()
    skill_ids = skills["skill_uri"].astype(str).tolist()
    occupation_idx = occupations.set_index("occupation_uri")["occupation_idx"]
    skill_idx = skills.set_index("skill_uri")["skill_idx"]
    rng = np.random.default_rng(seed)
    outputs = {}

    for split_name, positive in positive_splits.items():
        positive_count = len(positive)
        if split_name == "train":
            wanted = positive_count
        else:
            wanted = positive_count
        negative_rows = []
        sampled_pairs: set[tuple[str, str]] = set()
        attempts = 0
        while len(negative_rows) < wanted:
            batch_size = min(100000, max(wanted * 2, 10000))
            occupation_choices = occupation_ids
            selected_occupations = rng.choice(
                occupation_choices,
                size=batch_size,
                replace=True,
            )
            selected_skills = rng.choice(
                skill_ids,
                size=batch_size,
                replace=True,
            )
            for occupation_id, skill_id in zip(selected_occupations, selected_skills):
                pair = (str(occupation_id), str(skill_id))
                if pair in complete_positive:
                    continue
                if pair in sampled_pairs:
                    continue
                sampled_pairs.add(pair)
                negative_rows.append(
                    {
                        "source_idx": str(occupation_idx.loc[pair[0]]),
                        "target_idx": str(skill_idx.loc[pair[1]]),
                        "source_id": pair[0],
                        "target_id": pair[1],
                        "esco_relation_type": "",
                    }
                )
                if len(negative_rows) >= wanted:
                    break
            attempts += 1
            if attempts > 100:
                raise RuntimeError(f"Could not sample negatives for {split_name}")
        negatives = pd.DataFrame(negative_rows)
        negatives = negatives.drop_duplicates(["source_id", "target_id"])
        if len(negatives) < wanted:
            raise RuntimeError(f"Only sampled {len(negatives)} unique negatives for {wanted}")
        outputs[split_name] = negatives.iloc[:wanted].copy()
    return outputs


def build_training_features(
    occupation_nodes: pd.DataFrame,
    skill_nodes: pd.DataFrame,
    train_positive: pd.DataFrame,
) -> pd.DataFrame:
    """Build node metadata and training-only graph degree features."""
    occupation_degree = train_positive.groupby("source_idx").size()
    skill_degree = train_positive.groupby("target_idx").size()
    occupation_columns = [
        "occupation_idx",
        "occupation_uri",
        "iscoGroup",
        "preferred_label",
        "code",
        "status",
        "normalized_label",
    ]
    available_occupation = [column for column in occupation_columns if column in occupation_nodes]
    occupation_features = occupation_nodes[available_occupation].copy()
    occupation_features = occupation_features.rename(
        columns={
            "occupation_idx": "occupation_idx",
            "occupation_uri": "occupation_uri",
        }
    )
    occupation_features["occupation_degree"] = (
        occupation_features["occupation_idx"].map(occupation_degree).fillna(0)
    )
    occupation_features["occupation_label_length"] = (
        occupation_features["normalized_label"].fillna("").astype(str).str.len()
    )
    occupation_features = occupation_features.rename(columns={"status": "occupation_status"})
    occupation_features["occupation_description_length"] = (
        occupation_nodes["description"].fillna("").astype(str).str.len()
        if "description" in occupation_nodes
        else 0
    )

    skill_columns = [
        "skill_idx",
        "skill_uri",
        "skill_type",
        "reuseLevel",
        "preferred_label",
        "status",
        "normalized_label",
    ]
    available_skill = [column for column in skill_columns if column in skill_nodes]
    skill_features = skill_nodes[available_skill].copy()
    skill_features["skill_degree"] = (
        skill_features["skill_idx"].map(skill_degree).fillna(0)
    )
    skill_features["skill_label_length"] = (
        skill_features["normalized_label"].fillna("").astype(str).str.len()
    )
    skill_features = skill_features.rename(columns={"status": "skill_status"})
    skill_features["skill_description_length"] = (
        skill_nodes["description"].fillna("").astype(str).str.len()
        if "description" in skill_nodes
        else 0
    )
    occupation_features["occupation_is_training_source"] = True
    skill_features["skill_is_training_target"] = True
    return occupation_features, skill_features


def create_pair_dataset(
    positive_splits: dict[str, pd.DataFrame],
    negative_splits: dict[str, pd.DataFrame],
    occupation_features: pd.DataFrame,
    skill_features: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Merge metadata and label features for train, validation, and test."""
    pair_frames = {}
    for split_name in ("train", "validation", "test"):
        positive = positive_splits[split_name].copy()
        positive["label"] = 1
        negative = negative_splits[split_name].copy()
        negative["label"] = 0
        pairs = pd.concat([positive, negative], ignore_index=True)
        pairs = pairs.merge(
            occupation_features,
            left_on="source_idx",
            right_on="occupation_idx",
            how="left",
            validate="many_to_one",
        )
        pairs = pairs.merge(
            skill_features,
            left_on="target_idx",
            right_on="skill_idx",
            how="left",
            validate="many_to_one",
        )
        pairs["occupation_skill_degree_product"] = (
            pairs["occupation_degree"].fillna(0) * pairs["skill_degree"].fillna(0)
        )
        pair_frames[split_name] = pairs.sample(
            frac=1,
            random_state=RANDOM_SEED,
        ).reset_index(drop=True)
    return pair_frames


def ranking_metrics(
    frame: pd.DataFrame,
    score_column: str,
    k_values: Iterable[int] = (5, 10),
) -> dict[str, float]:
    """Calculate per-occupation ranking metrics using test positive skills and negatives."""
    grouped = frame.groupby("source_id")
    metrics: dict[str, float] = {}
    for k in k_values:
        precisions = []
        recalls = []
        ndcgs = []
        rr = []
        for _, group in grouped:
            ranked = group.sort_values(score_column, ascending=False).head(k)
            relevant = int(group["label"].sum())
            hits = int(ranked["label"].sum())
            precisions.append(hits / k)
            recalls.append(hits / relevant if relevant else 0.0)

            gains = ranked["label"].to_numpy(dtype=float)
            discounts = 1.0 / np.log2(np.arange(2, len(gains) + 2))
            dcg = float(np.sum(gains * discounts))
            ideal = np.sort(group["label"].to_numpy(dtype=float))[::-1][:k]
            idcg = float(np.sum(ideal * discounts[:len(ideal)]))
            ndcgs.append(dcg / idcg if idcg else 0.0)

            hit_positions = np.flatnonzero(group.sort_values(score_column, ascending=False)["label"].to_numpy() == 1)
            rr.append(1.0 / (hit_positions[0] + 1) if len(hit_positions) else 0.0)
        metrics[f"Precision@{k}"] = float(np.mean(precisions))
        metrics[f"Recall@{k}"] = float(np.mean(recalls))
        metrics[f"NDCG@{k}"] = float(np.mean(ndcgs))
        metrics["MRR"] = float(np.mean(rr))
    return metrics


def binary_metrics(y_true: pd.Series, y_score: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    """Calculate binary classification metrics without presenting scores as probabilities."""
    y_pred = (y_score >= threshold).astype(int)
    return {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "pr_auc": float(average_precision_score(y_true, y_score)),
    }


def confusion(y_true: pd.Series, y_score: np.ndarray, threshold: float = 0.5) -> list[list[int]]:
    y_pred = (y_score >= threshold).astype(int)
    return confusion_matrix(y_true, y_pred).tolist()
