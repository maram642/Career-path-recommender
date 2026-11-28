"""Build and split PyG graph data for occupation-skill link prediction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import HashingVectorizer
from torch_geometric.data import Data


RANDOM_SEED = 42


@dataclass(frozen=True)
class GraphProtocol:
    train_positive_ratio: float = 0.70
    validation_positive_ratio: float = 0.10
    test_positive_ratio: float = 0.20
    negatives_per_positive: int = 1
    ranking_negatives_per_positive: int = 10
    seed: int = RANDOM_SEED


def load_graph_tables(root: Path) -> dict[str, pd.DataFrame]:
    root = Path(root)
    integrated = root / "data" / "graph" / "integrated"
    names = {
        "jobs": "job_nodes.csv",
        "occupations": "occupation_nodes.csv",
        "skills": "skill_nodes.csv",
        "job_skill": "job_skill_edges.csv",
        "job_occupation": "job_occupation_edges.csv",
        "occupation_skill": "occupation_skill_edges.csv",
    }
    frames = {}
    for name, filename in names.items():
        path = integrated / filename
        if not path.is_file():
            raise FileNotFoundError(f"Missing integrated graph table: {path}")
        frames[name] = pd.read_csv(path, dtype=str, keep_default_na=False)
    return frames


def split_positive_edges(
    occupation_skill: pd.DataFrame,
    protocol: GraphProtocol,
) -> dict[str, pd.DataFrame]:
    """Split unique occupation-skill positives into train/validation/test."""
    positive = occupation_skill[
        ["source_idx", "target_idx", "source_id", "target_id", "esco_relation_type"]
    ].drop_duplicates(["source_id", "target_id"]).copy()
    shuffled = positive.sample(frac=1, random_state=protocol.seed).reset_index(drop=True)
    train_end = int(len(shuffled) * protocol.train_positive_ratio)
    validation_end = train_end + int(
        len(shuffled) * protocol.validation_positive_ratio
    )
    splits = {
        "train": shuffled.iloc[:train_end].copy(),
        "validation": shuffled.iloc[train_end:validation_end].copy(),
        "test": shuffled.iloc[validation_end:].copy(),
    }
    for name, frame in splits.items():
        pair = set(zip(frame["source_id"], frame["target_id"]))
        for other_name, other in splits.items():
            if name != other_name:
                other_pair = set(zip(other["source_id"], other["target_id"]))
                if pair & other_pair:
                    raise AssertionError("Positive edge split overlap")
    return splits


def sample_negative_pairs(
    occupations: pd.DataFrame,
    skills: pd.DataFrame,
    positive_splits: dict[str, pd.DataFrame],
    protocol: GraphProtocol,
) -> dict[str, pd.DataFrame]:
    """Sample unique negative pairs absent from all complete positives."""
    complete = set()
    for frame in positive_splits.values():
        complete.update(zip(frame["source_id"], frame["target_id"]))
    occupation_ids = occupations["occupation_uri"].astype(str).tolist()
    skill_ids = skills["skill_uri"].astype(str).tolist()
    occupation_idx = occupations.set_index("occupation_uri")["occupation_idx"]
    skill_idx = skills.set_index("skill_uri")["skill_idx"]
    rng = np.random.default_rng(protocol.seed)
    outputs = {}
    for split_name, positive in positive_splits.items():
        wanted = len(positive) * protocol.negatives_per_positive
        sampled: set[tuple[str, str]] = set()
        rows = []
        attempts = 0
        while len(rows) < wanted:
            batch_size = max(wanted * 2, 10000)
            occupation_choices = rng.choice(occupation_ids, size=batch_size, replace=True)
            skill_choices = rng.choice(skill_ids, size=batch_size, replace=True)
            for occupation_id, skill_id in zip(occupation_choices, skill_choices):
                pair = (str(occupation_id), str(skill_id))
                if pair in complete or pair in sampled:
                    continue
                sampled.add(pair)
                rows.append(
                    {
                        "source_idx": str(occupation_idx.loc[pair[0]]),
                        "target_idx": str(skill_idx.loc[pair[1]]),
                        "source_id": pair[0],
                        "target_id": pair[1],
                    }
                )
                if len(rows) >= wanted:
                    break
            attempts += 1
            if attempts > 100:
                raise RuntimeError(f"Negative sampling exhausted for {split_name}")
        outputs[split_name] = pd.DataFrame(rows)
    return outputs


def build_node_features(
    frames: dict[str, pd.DataFrame],
    train_positive: pd.DataFrame,
) -> tuple[torch.Tensor, dict[str, np.ndarray]]:
    """Create one consistent dense feature vector for every unified node."""
    jobs = frames["jobs"]
    occupations = frames["occupations"]
    skills = frames["skills"]
    job_count = len(jobs)
    occupation_count = len(occupations)
    skill_count = len(skills)
    total = job_count + occupation_count + skill_count

    occupation_offset = job_count
    skill_offset = job_count + occupation_count
    occupation_degree = train_positive.groupby("source_idx").size()
    skill_degree = train_positive.groupby("target_idx").size()

    text_parts = []
    text_parts.extend(
        (str(row.get("title", "")) + " " + str(row.get("description", "")))
        for row in jobs.to_dict("records")
    )
    text_parts.extend(
        (str(row.get("preferred_label", "")) + " " + str(row.get("description", "")))
        for row in occupations.to_dict("records")
    )
    text_parts.extend(
        (str(row.get("preferred_label", "")) + " " + str(row.get("description", "")))
        for row in skills.to_dict("records")
    )
    vectorizer = HashingVectorizer(
        n_features=64,
        alternate_sign=False,
        norm="l2",
        lowercase=True,
    )
    text_features = vectorizer.transform(text_parts).toarray()
    node_type = np.zeros((total, 3), dtype=np.float32)
    node_type[:job_count, 0] = 1
    node_type[job_count:occupation_offset + occupation_count, 1] = 1
    node_type[occupation_offset + occupation_count:, 2] = 1

    degree_features = np.zeros((total, 3), dtype=np.float32)
    for _, row in occupations.iterrows():
        local = int(row["occupation_idx"])
        unified = occupation_offset + local
        degree_features[unified, 1] = float(
            occupation_degree.get(str(local), 0)
        )
    for _, row in skills.iterrows():
        local = int(row["skill_idx"])
        unified = skill_offset + local
        degree_features[unified, 2] = float(
            skill_degree.get(str(local), 0)
        )
    degree_features[:, :] = np.log1p(degree_features)

    features = np.concatenate([node_type, text_features, degree_features], axis=1)
    features = features.astype(np.float32)
    feature_tensor = torch.from_numpy(features)
    node_ranges = {
        "jobs": np.arange(job_count),
        "occupations": np.arange(occupation_offset, occupation_offset + occupation_count),
        "skills": np.arange(skill_offset, skill_offset + skill_count),
    }
    return feature_tensor, node_ranges


def build_pyg_data(
    frames: dict[str, pd.DataFrame],
    train_positive: pd.DataFrame,
) -> tuple[Data, dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Build a unified PyG graph with relation-encoded edges."""
    jobs = frames["jobs"]
    occupations = frames["occupations"]
    skills = frames["skills"]
    job_count = len(jobs)
    occupation_offset = job_count
    skill_offset = job_count + len(occupations)

    job_skill = frames["job_skill"]
    job_occupation = frames["job_occupation"]
    occupation_skill = frames["occupation_skill"]

    edge_rows = []
    edge_types = []
    train_pairs = set(
        zip(train_positive["source_id"], train_positive["target_id"])
    )
    occupation_to_unified = occupations.set_index("occupation_uri")["occupation_idx"]
    skill_to_unified = skills.set_index("skill_uri")["skill_idx"]

    for row in job_skill.itertuples(index=False):
        job = int(row.job_idx if hasattr(row, "job_idx") else row.source_idx)
        skill_uri = str(row.target_id)
        skill = skill_offset + int(skill_to_unified.loc[skill_uri])
        edge_rows.append((job, skill))
        edge_types.append(0)

    for row in job_occupation.itertuples(index=False):
        job = int(row.source_idx)
        occupation_uri = str(row.target_id)
        occupation = occupation_offset + int(occupation_to_unified.loc[occupation_uri])
        edge_rows.append((job, occupation))
        edge_types.append(1)

    for row in occupation_skill.itertuples(index=False):
        occupation_uri = str(row.source_id)
        skill_uri = str(row.target_id)
        if (occupation_uri, skill_uri) not in train_pairs:
            continue
        occupation = occupation_offset + int(occupation_to_unified.loc[occupation_uri])
        skill = skill_offset + int(skill_to_unified.loc[skill_uri])
        edge_rows.append((occupation, skill))
        edge_types.append(2)

    if not edge_rows:
        raise RuntimeError("No training graph edges were generated")
    source = [row[0] for row in edge_rows]
    target = [row[1] for row in edge_rows]
    edge_index_directed = torch.tensor([source, target], dtype=torch.long)
    edge_type_directed = torch.tensor(edge_types, dtype=torch.long)

    # Reverse message-passing directions use distinct R-GCN relation IDs.
    reverse_relation = {0: 3, 1: 4, 2: 5}
    edge_index = torch.cat(
        [edge_index_directed, edge_index_directed.flip(0)],
        dim=1,
    )
    edge_type = torch.cat(
        [
            edge_type_directed,
            torch.tensor([reverse_relation[int(t)] for t in edge_type_directed], dtype=torch.long),
        ],
        dim=0,
    )

    features, node_ranges = build_node_features(frames, train_positive)
    data = Data(
        x=features,
        edge_index=edge_index,
        edge_type=edge_type,
        num_nodes=len(features),
    )
    return data, node_ranges, {"occupation_offset": np.array([occupation_offset]), "skill_offset": np.array([skill_offset])}
