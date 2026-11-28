"""Generate occupation-specific candidate skills from ESCO relations."""

from __future__ import annotations

import pandas as pd


def generate_candidates(
    occupation_uri: str,
    occupation_skill_edges: pd.DataFrame,
    skill_nodes: pd.DataFrame,
    existing_skill_uris: set[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return unique target-specific candidates and supporting relation metadata."""
    relations = occupation_skill_edges[
        occupation_skill_edges["source_id"].astype(str).eq(str(occupation_uri))
    ].copy()
    if relations.empty:
        return pd.DataFrame(), relations

    candidates = relations[
        ~relations["target_id"].astype(str).isin(existing_skill_uris)
    ].copy()
    candidates = candidates.drop_duplicates(["target_id", "esco_relation_type"])
    relation_support = (
        candidates.groupby("target_id", sort=False)["esco_relation_type"]
        .apply(lambda values: sorted(set(str(value) for value in values if str(value))))
        .to_dict()
    )
    candidates = candidates.merge(
        skill_nodes[
            [
                "skill_idx",
                "skill_uri",
                "preferred_label",
                "alternative_labels",
                "description",
                "skill_type",
                "reuseLevel",
            ]
        ],
        left_on="target_id",
        right_on="skill_uri",
        how="left",
        validate="many_to_one",
    )
    candidates = candidates[candidates["skill_uri"].notna()].copy()
    candidates = candidates.drop_duplicates("target_id").reset_index(drop=True)
    candidates["esco_relation_type"] = candidates["target_id"].map(relation_support).map(
        lambda values: ",".join(values) if isinstance(values, list) else ""
    )
    return candidates, relations
