"""Build transparent, dataset-grounded recommendation explanations."""

from __future__ import annotations

import pandas as pd


def explain_candidate(
    candidate: pd.Series,
    occupation_label: str,
) -> dict[str, object]:
    relation_type = str(candidate.get("esco_relation_type", "")).strip()
    relation_values = [value for value in relation_type.split(",") if value]
    if set(relation_values).issubset({"essential", "optional"}) and relation_values:
        relation_text = (
            f"The ESCO graph records this skill as "
            f"{' and '.join(relation_values)} for {occupation_label}."
        )
    else:
        relation_text = (
            f"The model ranked this skill for {occupation_label} using learned "
            "occupation-skill compatibility. This is a prediction, not a claim "
            "that the ESCO graph contains this relationship."
        )
    description = str(candidate.get("description", "")).strip()
    return {
        "occupation_relevance": relation_text,
        "supporting_relation_type": relation_type,
        "supporting_skill_label": str(candidate.get("skill_label", candidate.get("preferred_label", ""))),
        "available_description": description,
    }
