"""Shared deterministic negative sampling for occupation-skill experiments."""

from __future__ import annotations

import numpy as np
import pandas as pd


def sample_negative_pairs(
    occupations: pd.DataFrame,
    skills: pd.DataFrame,
    positive_splits: dict[str, pd.DataFrame],
    count_per_positive: int,
    seed: int,
) -> dict[str, pd.DataFrame]:
    """Sample exact, unique negatives absent from positives and other splits."""
    if isinstance(count_per_positive, bool) or count_per_positive < 1:
        raise ValueError("count_per_positive must be a positive integer")
    if int(count_per_positive) != count_per_positive:
        raise ValueError("count_per_positive must be a positive integer")
    count_per_positive = int(count_per_positive)

    required_occupations = {"occupation_uri", "occupation_idx"}
    required_skills = {"skill_uri", "skill_idx"}
    required_pairs = {"source_id", "target_id"}
    if missing := required_occupations - set(occupations.columns):
        raise ValueError(f"Occupation table is missing columns: {sorted(missing)}")
    if missing := required_skills - set(skills.columns):
        raise ValueError(f"Skill table is missing columns: {sorted(missing)}")
    for split_name, positive in positive_splits.items():
        if missing := required_pairs - set(positive.columns):
            raise ValueError(
                f"Positive {split_name} pairs are missing columns: {sorted(missing)}"
            )
    if (
        not occupations["occupation_uri"].is_unique
        or not occupations["occupation_idx"].is_unique
        or not skills["skill_uri"].is_unique
        or not skills["skill_idx"].is_unique
    ):
        raise ValueError("Occupation and skill URIs and indices must be unique")

    complete_positive = set()
    total_positive_count = 0
    occupation_uri_set = set(occupations["occupation_uri"].astype(str))
    skill_uri_set = set(skills["skill_uri"].astype(str))
    for positive in positive_splits.values():
        pairs = set(
            zip(positive["source_id"].astype(str), positive["target_id"].astype(str))
        )
        if len(pairs) != len(positive):
            raise ValueError("Positive splits must not contain duplicate pairs")
        if complete_positive & pairs:
            raise ValueError("Positive pairs must be disjoint across splits")
        if any(
            occupation_uri not in occupation_uri_set
            or skill_uri not in skill_uri_set
            for occupation_uri, skill_uri in pairs
        ):
            raise ValueError("Positive pairs reference unknown occupation or skill URIs")
        complete_positive.update(pairs)
        total_positive_count += len(pairs)

    occupation_ids = occupations["occupation_uri"].astype(str).tolist()
    skill_ids = skills["skill_uri"].astype(str).tolist()
    total_possible_negatives = (
        len(occupation_ids) * len(skill_ids) - len(complete_positive)
    )
    total_requested = total_positive_count * count_per_positive
    if total_requested > total_possible_negatives:
        raise ValueError(
            f"Cannot sample {total_requested} unique negatives; only "
            f"{total_possible_negatives} eligible pairs exist"
        )

    occupation_indices = occupations.assign(
        occupation_uri=occupations["occupation_uri"].astype(str)
    ).set_index("occupation_uri")["occupation_idx"]
    skill_indices = skills.assign(
        skill_uri=skills["skill_uri"].astype(str)
    ).set_index("skill_uri")["skill_idx"]
    rng = np.random.default_rng(seed)
    sampled_across_splits: set[tuple[str, str]] = set()
    outputs = {}

    for split_name, positive in positive_splits.items():
        wanted = len(positive) * count_per_positive
        rows = []
        attempts = 0
        while len(rows) < wanted:
            batch_size = min(100_000, max(wanted * 2, 10_000))
            selected_occupations = rng.choice(
                occupation_ids,
                size=batch_size,
                replace=True,
            )
            selected_skills = rng.choice(
                skill_ids,
                size=batch_size,
                replace=True,
            )
            for occupation_uri, skill_uri in zip(
                selected_occupations,
                selected_skills,
            ):
                pair = (str(occupation_uri), str(skill_uri))
                if pair in complete_positive or pair in sampled_across_splits:
                    continue
                sampled_across_splits.add(pair)
                rows.append(
                    {
                        "source_idx": str(occupation_indices.loc[pair[0]]),
                        "target_idx": str(skill_indices.loc[pair[1]]),
                        "source_id": pair[0],
                        "target_id": pair[1],
                        "esco_relation_type": "",
                    }
                )
                if len(rows) == wanted:
                    break
            attempts += 1
            if attempts > 100:
                raise RuntimeError(f"Could not sample unique negatives for {split_name}")
        outputs[split_name] = pd.DataFrame(
            rows,
            columns=[
                "source_idx",
                "target_idx",
                "source_id",
                "target_id",
                "esco_relation_type",
            ],
        )
    return outputs
