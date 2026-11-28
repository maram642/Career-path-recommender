"""Raw ESCO EDA summaries and visualizations; no records are cleaned or changed."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


def _distribution(values: pd.Series) -> dict[str, Any]:
    if values.empty:
        return {}
    return {
        "mean": float(values.mean()),
        "median": float(values.median()),
        "minimum": int(values.min()),
        "maximum": int(values.max()),
        "percentiles": {str(p): float(values.quantile(p / 100)) for p in (25, 50, 75, 95)},
    }


def _missing(frame: pd.DataFrame) -> dict[str, int]:
    return {
        column: int(frame[column].isna().sum() + frame[column].astype(str).str.strip().eq("").sum())
        for column in frame.columns
    }


def summarize_raw_datasets(
    datasets: dict[str, tuple[Path, pd.DataFrame]],
) -> dict[str, Any]:
    """Create a JSON-ready report from raw frames without modifying them."""
    report: dict[str, Any] = {"datasets": {}, "referential_integrity": {}, "relationships": {}}
    for name, (path, frame) in datasets.items():
        identifier = {"occupations": "conceptUri", "skills": "conceptUri", "relations": "occupationUri"}[name]
        label = {"occupations": "preferredLabel", "skills": "preferredLabel"}.get(name)
        identifiers = frame[identifier].astype(str) if identifier in frame else pd.Series(dtype=str)
        entry: dict[str, Any] = {
            "filename": path.name,
            "dimensions": {"rows": int(len(frame)), "columns": int(len(frame.columns))},
            "columns": list(frame.columns),
            "dtypes": {key: str(value) for key, value in frame.dtypes.items()},
            "missing_or_empty": _missing(frame),
            "duplicate_rows": int(frame.duplicated().sum()),
            "identifier": {
                "column": identifier,
                "uri_like": bool(identifiers.str.startswith(("http://", "https://")).all()),
                "unique": int(identifiers.nunique()),
                "duplicated_values": int(identifiers.duplicated().sum()),
                "missing_or_empty": int(identifiers.str.strip().eq("").sum()),
            },
        }
        if label:
            labels = frame[label].astype(str).str.strip()
            entry["labels"] = {
                "column": label,
                "unique": int(labels.nunique()),
                "duplicated_values": int(labels.duplicated().sum()),
                "missing_or_empty": int(labels.eq("").sum()),
            }
        if name == "skills" and "skillType" in frame:
            entry["skill_type_distribution"] = frame["skillType"].value_counts().to_dict()
        report["datasets"][name] = entry

    occupations = datasets["occupations"][1]
    skills = datasets["skills"][1]
    relations = datasets["relations"][1]
    occupation_ids = set(occupations["conceptUri"])
    skill_ids = set(skills["conceptUri"])
    valid_occupation = relations["occupationUri"].isin(occupation_ids)
    valid_skill = relations["skillUri"].isin(skill_ids)
    valid = valid_occupation & valid_skill
    skills_per_occupation = relations.groupby("occupationUri")["skillUri"].nunique()
    occupations_per_skill = relations.groupby("skillUri")["occupationUri"].nunique()
    report["referential_integrity"] = {
        "valid_relationships": int(valid.sum()),
        "valid_percentage": float(valid.mean() * 100),
        "invalid_occupation_references": int((~valid_occupation).sum()),
        "invalid_skill_references": int((~valid_skill).sum()),
    }
    report["relationships"] = {
        "total": int(len(relations)),
        "unique_occupations": int(relations["occupationUri"].nunique()),
        "unique_skills": int(relations["skillUri"].nunique()),
        "duplicate_pairs": int(relations.duplicated(["occupationUri", "skillUri"]).sum()),
        "missing_source": int(relations["occupationUri"].astype(str).str.strip().eq("").sum()),
        "missing_target": int(relations["skillUri"].astype(str).str.strip().eq("").sum()),
        "relation_type_distribution": relations["relationType"].value_counts().to_dict(),
        "skills_per_occupation": _distribution(skills_per_occupation),
        "occupations_per_skill": _distribution(occupations_per_skill),
        "most_connected_occupations": skills_per_occupation.nlargest(10).to_dict(),
        "most_connected_skills": occupations_per_skill.nlargest(10).to_dict(),
    }
    report["occupations"] = {
        "duplicate_preferred_labels": int(occupations["preferredLabel"].duplicated().sum()),
    }
    return report


def save_visualizations(
    datasets: dict[str, tuple[Path, pd.DataFrame]], output_dir: Path
) -> list[Path]:
    """Save only charts supported by the observed raw schema."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    occupations = datasets["occupations"][1]
    skills = datasets["skills"][1]
    relations = datasets["relations"][1]
    sizes = pd.DataFrame({
        "Dataset": ["Occupations", "Skills", "Relationships"],
        "Records": [len(occupations), len(skills), len(relations)],
    })
    outputs: list[Path] = []

    def save(fig: Any, name: str) -> None:
        path = output_dir / name
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        outputs.append(path)

    fig, axis = plt.subplots(figsize=(8, 5))
    sns.barplot(data=sizes, x="Dataset", y="Records", ax=axis)
    save(fig, "dataset_sizes.png")
    fig, axis = plt.subplots(figsize=(8, 5))
    duplicate = pd.DataFrame({"Dataset": list(datasets), "Duplicate rows": [int(f.duplicated().sum()) for _, f in datasets.values()]})
    sns.barplot(data=duplicate, x="Dataset", y="Duplicate rows", ax=axis)
    save(fig, "duplicate_summary.png")
    for values, title, filename, xlabel in [
        (relations.groupby("occupationUri")["skillUri"].nunique(), "Skills per occupation", "skills_per_occupation.png", "Unique skills"),
        (relations.groupby("skillUri")["occupationUri"].nunique(), "Occupations per skill", "occupations_per_skill.png", "Unique occupations"),
    ]:
        fig, axis = plt.subplots(figsize=(8, 5))
        sns.histplot(values, bins=30, ax=axis)
        axis.set(title=title, xlabel=xlabel)
        save(fig, filename)
    fig, axis = plt.subplots(figsize=(8, 5))
    sns.countplot(data=relations, x="relationType", ax=axis)
    axis.tick_params(axis="x", rotation=20)
    save(fig, "relationship_types.png")
    if "skillType" in skills:
        fig, axis = plt.subplots(figsize=(8, 5))
        sns.countplot(data=skills, x="skillType", ax=axis)
        axis.tick_params(axis="x", rotation=20)
        save(fig, "skill_types.png")
    return outputs


def write_json(data: dict[str, Any], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
