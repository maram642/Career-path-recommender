"""Generate occupation-specific candidate skills from ESCO relations."""

from __future__ import annotations

import pandas as pd


def generate_candidates(
    skill_nodes: pd.DataFrame,
    existing_skill_uris: set[str],
) -> pd.DataFrame:
    """Return all catalog skills except those already matched to the profile."""
    required = {"skill_idx", "skill_uri", "preferred_label"}
    missing = required - set(skill_nodes.columns)
    if missing:
        raise ValueError(f"Skill table is missing required columns: {sorted(missing)}")
    if not skill_nodes["skill_uri"].is_unique:
        raise ValueError("Skill URIs must be unique when generating candidates")

    columns = [
        "skill_idx",
        "skill_uri",
        "preferred_label",
        "alternative_labels",
        "description",
        "skill_type",
        "reuseLevel",
    ]
    candidates = skill_nodes[
        [column for column in columns if column in skill_nodes.columns]
    ].copy()
    candidates = candidates.loc[
        ~candidates["skill_uri"].astype(str).isin(existing_skill_uris)
    ].reset_index(drop=True)
    return candidates
