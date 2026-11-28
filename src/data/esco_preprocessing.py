"""Phase 2 ESCO preprocessing with auditable exclusions and stable URI fields."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

import pandas as pd

LOGGER = logging.getLogger(__name__)
_WHITESPACE = re.compile(r"\s+")
_URI_PATTERN = re.compile(r"^https?://\S+$")


def clean_text(value: object) -> str:
    """Trim formatting whitespace without changing meaningful punctuation."""
    if value is None:
        return ""
    return _WHITESPACE.sub(" ", str(value).strip())


def normalize_label(value: object) -> str:
    """Create a matching label while preserving the original label separately."""
    return clean_text(value).lower()


def normalize_multivalue_labels(value: object) -> str:
    """Normalize newline-separated ESCO alternative labels."""
    return "\n".join(
        normalize_label(part)
        for part in str(value or "").splitlines()
        if clean_text(part)
    )


def _invalid_uri(value: object) -> bool:
    return not bool(_URI_PATTERN.match(clean_text(value)))


def _base_stats(frame: pd.DataFrame) -> dict[str, int]:
    return {
        "original_records": int(len(frame)),
        "exact_duplicate_rows_removed": int(frame.duplicated().sum()),
    }


def preprocess_occupations(
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Clean occupations and return clean rows, excluded rows, and audit counts."""
    stats = _base_stats(frame)
    working = frame.drop_duplicates().copy()
    working = working.rename(
        columns={
            "conceptUri": "occupation_uri",
            "preferredLabel": "preferred_label",
            "altLabels": "alternative_labels",
        }
    )
    for column in ("occupation_uri", "preferred_label", "alternative_labels", "description"):
        if column not in working:
            working[column] = ""
    working["occupation_uri"] = working["occupation_uri"].map(clean_text)
    working["preferred_label"] = working["preferred_label"].map(clean_text)
    working["alternative_labels"] = working["alternative_labels"].map(clean_text)
    working["description"] = working["description"].map(clean_text)
    working["normalized_label"] = working["preferred_label"].map(normalize_label)
    working["normalized_alternative_labels"] = working["alternative_labels"].map(
        normalize_multivalue_labels
    )

    invalid_mask = (
        working["occupation_uri"].map(_invalid_uri)
        | working["preferred_label"].eq("")
    )
    invalid = working.loc[invalid_mask].copy()
    invalid["exclusion_reason"] = "invalid_uri_or_missing_preferred_label"
    working = working.loc[~invalid_mask].copy()
    duplicate_uri_mask = working.duplicated("occupation_uri", keep="first")
    duplicate_uris = working.loc[duplicate_uri_mask].copy()
    duplicate_uris["exclusion_reason"] = "duplicate_occupation_uri"
    invalid = pd.concat([invalid, duplicate_uris], ignore_index=True)
    working = working.loc[~duplicate_uri_mask].reset_index(drop=True)
    stats.update(
        {
            "invalid_records_removed": int(invalid_mask.sum()),
            "duplicate_uri_records_excluded": int(duplicate_uri_mask.sum()),
            "final_records": int(len(working)),
        }
    )
    LOGGER.info("Occupation preprocessing: %s", stats)
    return working, invalid, stats


def preprocess_skills(
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Clean skills and return clean rows, excluded rows, and audit counts."""
    stats = _base_stats(frame)
    working = frame.drop_duplicates().copy()
    working = working.rename(
        columns={
            "conceptUri": "skill_uri",
            "preferredLabel": "preferred_label",
            "altLabels": "alternative_labels",
            "skillType": "skill_type",
        }
    )
    for column in ("skill_uri", "preferred_label", "alternative_labels", "description", "skill_type"):
        if column not in working:
            working[column] = ""
    for column in ("skill_uri", "preferred_label", "alternative_labels", "description", "skill_type"):
        working[column] = working[column].map(clean_text)
    working["normalized_label"] = working["preferred_label"].map(normalize_label)
    working["normalized_alternative_labels"] = working["alternative_labels"].map(
        normalize_multivalue_labels
    )

    invalid_mask = working["skill_uri"].map(_invalid_uri) | working["preferred_label"].eq("")
    invalid = working.loc[invalid_mask].copy()
    invalid["exclusion_reason"] = "invalid_uri_or_missing_preferred_label"
    working = working.loc[~invalid_mask].copy()
    duplicate_uri_mask = working.duplicated("skill_uri", keep="first")
    duplicate_uris = working.loc[duplicate_uri_mask].copy()
    duplicate_uris["exclusion_reason"] = "duplicate_skill_uri"
    invalid = pd.concat([invalid, duplicate_uris], ignore_index=True)
    working = working.loc[~duplicate_uri_mask].reset_index(drop=True)
    stats.update(
        {
            "invalid_records_removed": int(invalid_mask.sum()),
            "duplicate_uri_records_excluded": int(duplicate_uri_mask.sum()),
            "final_records": int(len(working)),
        }
    )
    LOGGER.info("Skill preprocessing: %s", stats)
    return working, invalid, stats


def preprocess_relations(
    frame: pd.DataFrame,
    occupations: pd.DataFrame,
    skills: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Standardize relations, preserve relation types, and audit exclusions."""
    stats = _base_stats(frame)
    working = frame.drop_duplicates().copy()
    working = working.rename(
        columns={
            "occupationUri": "occupation_uri",
            "skillUri": "skill_uri",
            "relationType": "relation_type",
        }
    )
    for column in ("occupation_uri", "skill_uri", "relation_type"):
        if column not in working:
            working[column] = ""
    for column in working.columns:
        working[column] = working[column].map(clean_text)

    missing_mask = working["occupation_uri"].eq("") | working["skill_uri"].eq("")
    unknown_occupation = ~working["occupation_uri"].isin(set(occupations["occupation_uri"]))
    unknown_skill = ~working["skill_uri"].isin(set(skills["skill_uri"]))
    invalid_mask = missing_mask | unknown_occupation | unknown_skill
    invalid = working.loc[invalid_mask].copy()
    invalid["exclusion_reason"] = "missing_or_unknown_occupation_or_skill_uri"
    valid = working.loc[~invalid_mask].copy()
    duplicate_triple_mask = valid.duplicated(
        ["occupation_uri", "skill_uri", "relation_type"], keep="first"
    )
    duplicate_triples = valid.loc[duplicate_triple_mask].copy()
    duplicate_triples["exclusion_reason"] = "duplicate_relationship_triple"
    invalid = pd.concat([invalid, duplicate_triples], ignore_index=True)
    valid = valid.loc[~duplicate_triple_mask].reset_index(drop=True)
    stats.update(
        {
            "invalid_relationships_removed": int(invalid_mask.sum()),
            "duplicate_relationship_triples_excluded": int(duplicate_triple_mask.sum()),
            "final_records": int(len(valid)),
            "referential_integrity_rate": float(
                len(valid) / len(frame) if len(frame) else 1.0
            ),
            "relation_type_counts": valid["relation_type"].value_counts().to_dict(),
        }
    )
    LOGGER.info("Relationship preprocessing: %s", stats)
    return valid, invalid, stats


def export_processed(
    occupations: pd.DataFrame,
    skills: pd.DataFrame,
    relations: pd.DataFrame,
    exclusions: dict[str, pd.DataFrame],
    output_dir: Path,
) -> dict[str, Path]:
    """Write clean datasets and auditable excluded-record CSVs."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "occupations": output_dir / "esco_occupations_clean.csv",
        "skills": output_dir / "esco_skills_clean.csv",
        "relations": output_dir / "esco_occupation_skill_edges.csv",
        "invalid_occupations": output_dir / "invalid_occupation_records.csv",
        "invalid_skills": output_dir / "invalid_skill_records.csv",
        "invalid_relations": output_dir / "invalid_relationship_records.csv",
    }
    occupations.to_csv(paths["occupations"], index=False)
    skills.to_csv(paths["skills"], index=False)
    relations.to_csv(paths["relations"], index=False)
    exclusions["occupations"].to_csv(paths["invalid_occupations"], index=False)
    exclusions["skills"].to_csv(paths["invalid_skills"], index=False)
    exclusions["relations"].to_csv(paths["invalid_relations"], index=False)
    return paths


def preprocessing_report(
    stats: dict[str, dict[str, int]],
    paths: dict[str, Path],
) -> dict[str, Any]:
    """Create the JSON-compatible Phase 2 audit report."""
    return {
        "datasets": stats,
        "outputs": {key: str(path) for key, path in paths.items()},
        "processing_scope": "ESCO preprocessing only; no graph construction or occupation mapping.",
    }
