"""Validation checks for standardized ESCO preprocessing outputs."""

from __future__ import annotations

from typing import Any

import pandas as pd


def validate_processed(
    occupations: pd.DataFrame,
    skills: pd.DataFrame,
    relations: pd.DataFrame,
) -> dict[str, Any]:
    """Return comprehensive checks for cleaned ESCO tables."""
    occupation_ids = occupations["occupation_uri"]
    skill_ids = skills["skill_uri"]
    relation_pairs = relations[["occupation_uri", "skill_uri", "relation_type"]]
    valid_relationships = relations["occupation_uri"].isin(set(occupation_ids)) & relations[
        "skill_uri"
    ].isin(set(skill_ids))
    report: dict[str, Any] = {
        "occupations": {
            "records": int(len(occupations)),
            "missing_uri": int(occupation_ids.eq("").sum()),
            "uri_unique": bool(occupation_ids.is_unique),
            "missing_preferred_label": int(occupations["preferred_label"].eq("").sum()),
        },
        "skills": {
            "records": int(len(skills)),
            "missing_uri": int(skill_ids.eq("").sum()),
            "uri_unique": bool(skill_ids.is_unique),
            "missing_preferred_label": int(skills["preferred_label"].eq("").sum()),
        },
        "relationships": {
            "records": int(len(relations)),
            "missing_source_uri": int(relations["occupation_uri"].eq("").sum()),
            "missing_target_uri": int(relations["skill_uri"].eq("").sum()),
            "duplicate_triples": int(relation_pairs.duplicated().sum()),
            "all_occupation_references_exist": bool(valid_relationships.all()),
            "all_skill_references_exist": bool(valid_relationships.all()),
            "referential_integrity_rate": float(valid_relationships.mean()) if len(relations) else 1.0,
            "relation_types": relations["relation_type"].value_counts().to_dict(),
        },
        "all_checks_pass": bool(
            occupation_ids.ne("").all()
            and occupation_ids.is_unique
            and skills_ids_nonempty(skill_ids)
            and skill_ids.is_unique
            and relations["occupation_uri"].ne("").all()
            and relations["skill_uri"].ne("").all()
            and relation_pairs.duplicated().sum() == 0
            and valid_relationships.all()
        ),
    }
    return report


def skills_ids_nonempty(skill_ids: pd.Series) -> bool:
    """Keep the main validation expression readable and typed."""
    return bool(skill_ids.ne("").all())
