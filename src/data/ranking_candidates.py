"""Deterministic, collision-safe candidate construction for link-ranking metrics."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd


def build_ranking_candidates(
    positives: pd.DataFrame,
    known_positive_pairs: Iterable[tuple[str, str]],
    occupations: pd.DataFrame,
    skills: pd.DataFrame,
    negatives_per_positive: int = 10,
    seed: int = 43,
    excluded_pairs: Iterable[tuple[str, str]] = (),
) -> pd.DataFrame:
    """Return held-out positives plus a fixed number of unique negatives per occupation."""
    if isinstance(negatives_per_positive, bool) or negatives_per_positive < 1:
        raise ValueError("negatives_per_positive must be a positive integer")
    if int(negatives_per_positive) != negatives_per_positive:
        raise ValueError("negatives_per_positive must be a positive integer")
    negatives_per_positive = int(negatives_per_positive)

    required_positive = {"source_id", "target_id"}
    required_occupations = {"occupation_uri", "occupation_idx"}
    required_skills = {"skill_uri", "skill_idx"}
    if missing := required_positive - set(positives.columns):
        raise ValueError(f"Positive pairs are missing columns: {sorted(missing)}")
    if missing := required_occupations - set(occupations.columns):
        raise ValueError(f"Occupation table is missing columns: {sorted(missing)}")
    if missing := required_skills - set(skills.columns):
        raise ValueError(f"Skill table is missing columns: {sorted(missing)}")
    if (
        not occupations["occupation_uri"].is_unique
        or not occupations["occupation_idx"].is_unique
        or not skills["skill_uri"].is_unique
        or not skills["skill_idx"].is_unique
    ):
        raise ValueError("Occupation and skill URIs and indices must be unique")

    positive = positives.drop_duplicates(["source_id", "target_id"]).copy()
    known = {(str(source), str(target)) for source, target in known_positive_pairs}
    excluded = {(str(source), str(target)) for source, target in excluded_pairs}
    positive_pairs = set(zip(positive["source_id"].astype(str), positive["target_id"].astype(str)))
    if not positive_pairs.issubset(known):
        raise ValueError("Every ranking positive must occur in the known-positive set")
    if positive_pairs & excluded:
        raise ValueError("Ranking positives cannot be excluded candidate pairs")

    occupation_indices = occupations.set_index("occupation_uri")["occupation_idx"]
    skill_indices = skills.set_index("skill_uri")["skill_idx"]
    if not positive["source_id"].isin(occupation_indices.index).all():
        raise ValueError("Ranking positives reference an unknown occupation")
    if not positive["target_id"].isin(skill_indices.index).all():
        raise ValueError("Ranking positives reference an unknown skill")

    rows = [
        {
            "source_idx": int(occupation_indices.loc[str(row.source_id)]),
            "target_idx": int(skill_indices.loc[str(row.target_id)]),
            "source_uri": str(row.source_id),
            "target_uri": str(row.target_id),
            "label": 1,
        }
        for row in positive.itertuples(index=False)
    ]
    skill_uris = skills["skill_uri"].astype(str).to_numpy()
    forbidden_by_occupation: dict[str, set[str]] = {}
    for occupation_uri, skill_uri in known | excluded:
        forbidden_by_occupation.setdefault(occupation_uri, set()).add(skill_uri)

    rng = np.random.default_rng(seed)
    for occupation_uri, group in positive.groupby("source_id", sort=True):
        forbidden = forbidden_by_occupation.get(str(occupation_uri), set())
        eligible = np.asarray([uri for uri in skill_uris if uri not in forbidden])
        negative_count = len(group) * negatives_per_positive
        if negative_count > len(eligible):
            raise ValueError(
                f"Cannot draw {negative_count} unique negatives for occupation "
                f"{occupation_uri}; only {len(eligible)} eligible skills exist"
            )
        sampled = rng.choice(eligible, size=negative_count, replace=False)
        occupation_idx = int(occupation_indices.loc[str(occupation_uri)])
        rows.extend(
            {
                "source_idx": occupation_idx,
                "target_idx": int(skill_indices.loc[skill_uri]),
                "source_uri": str(occupation_uri),
                "target_uri": str(skill_uri),
                "label": 0,
            }
            for skill_uri in sampled
        )

    result = pd.DataFrame(
        rows,
        columns=["source_idx", "target_idx", "source_uri", "target_uri", "label"],
    )
    if result.duplicated(["source_uri", "target_uri"]).any():
        raise AssertionError("Ranking candidate pairs must be unique")
    return result
