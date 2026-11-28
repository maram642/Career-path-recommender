"""Build and validate the integrated Job-Occupation-Skill graph tables."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


VALID_MAPPING_STATUSES = {"accepted", "needs_review", "unmatched"}


def load_table(path: Path, required_columns: set[str]) -> pd.DataFrame:
    """Load a string-preserving CSV and validate its required schema."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Required graph input not found: {path}")
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = required_columns - set(frame.columns)
    if missing:
        raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")
    return frame


def _indexed_nodes(
    frame: pd.DataFrame,
    canonical_column: str,
    local_column: str,
    original_index_column: str,
    node_type: str,
) -> pd.DataFrame:
    if frame[canonical_column].eq("").any():
        raise ValueError(f"{node_type} contains an empty canonical identifier")
    if not frame[canonical_column].is_unique:
        raise ValueError(f"{node_type} canonical identifiers are not unique")
    nodes = frame.sort_values(canonical_column).reset_index(drop=True).copy()
    if local_column in nodes.columns:
        nodes = nodes.rename(columns={local_column: original_index_column})
    nodes.insert(0, local_column, np.arange(len(nodes), dtype=np.int64))
    nodes.insert(0, "node_type", node_type)
    return nodes


def build_nodes(
    jobs: pd.DataFrame,
    occupations: pd.DataFrame,
    skills: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create deterministic local indices for all three node types."""
    job_nodes = _indexed_nodes(
        jobs,
        "job_id",
        "job_idx",
        "linkedin_job_idx",
        "Job",
    )
    occupation_nodes = _indexed_nodes(
        occupations,
        "occupation_uri",
        "occupation_idx",
        "esco_occupation_idx",
        "Occupation",
    )
    skill_nodes = _indexed_nodes(
        skills,
        "skill_uri",
        "skill_idx",
        "esco_skill_idx",
        "Skill",
    )
    return job_nodes, occupation_nodes, skill_nodes


def validate_mapping_statuses(
    job_mapping: pd.DataFrame,
    skill_mapping: pd.DataFrame,
    occupation_review: pd.DataFrame,
    skill_review: pd.DataFrame,
) -> dict[str, Any]:
    """Validate mapping status vocabularies and summarize unresolved records."""
    for name, frame in {"jobs": job_mapping, "skills": skill_mapping}.items():
        if "mapping_status" not in frame.columns:
            raise ValueError(f"{name} mapping has no mapping_status column")
        observed = set(frame["mapping_status"])
        unexpected = observed - VALID_MAPPING_STATUSES
        if unexpected:
            raise ValueError(f"{name} mapping has unexpected statuses: {sorted(unexpected)}")
    return {
        "job_mapping_records": int(len(job_mapping)),
        "skill_mapping_records": int(len(skill_mapping)),
        "job_mapping_status_counts": {
            str(key): int(value)
            for key, value in job_mapping["mapping_status"].value_counts().items()
        },
        "skill_mapping_status_counts": {
            str(key): int(value)
            for key, value in skill_mapping["mapping_status"].value_counts().items()
        },
        "job_review_rows": int(len(occupation_review)),
        "skill_review_rows": int(len(skill_review)),
        "job_unresolved_records": int((job_mapping["mapping_status"] != "accepted").sum()),
        "skill_unresolved_records": int((skill_mapping["mapping_status"] != "accepted").sum()),
    }


def _edge_columns(
    source_type: str,
    source_idx: pd.Series,
    source_id: pd.Series,
    relation_type: str,
    target_type: str,
    target_idx: pd.Series,
    target_id: pd.Series,
    **metadata: pd.Series,
) -> pd.DataFrame:
    result = pd.DataFrame(
        {
            "source_type": source_type,
            "source_idx": source_idx.astype(np.int64),
            "source_id": source_id,
            "relation_type": relation_type,
            "target_type": target_type,
            "target_idx": target_idx.astype(np.int64),
            "target_id": target_id,
        }
    )
    for key, value in metadata.items():
        result[key] = value.to_numpy()
    return result


def build_edges(
    linkedin_jobs: pd.DataFrame,
    linkedin_skill_edges: pd.DataFrame,
    job_mapping: pd.DataFrame,
    skill_mapping: pd.DataFrame,
    occupation_skill_edges: pd.DataFrame,
    job_nodes: pd.DataFrame,
    occupation_nodes: pd.DataFrame,
    skill_nodes: pd.DataFrame,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, dict[str, int]]:
    """Build typed edges using accepted mappings only."""
    job_map = job_mapping.loc[job_mapping["mapping_status"].eq("accepted")].copy()
    skill_map = skill_mapping.loc[skill_mapping["mapping_status"].eq("accepted")].copy()
    occupation_by_uri = occupation_nodes.set_index("occupation_uri")["occupation_idx"]
    skill_by_uri = skill_nodes.set_index("skill_uri")["skill_idx"]
    job_by_original_idx = job_nodes.set_index("linkedin_job_idx")["job_idx"]

    missing_occupation = ~job_map["esco_occupation_uri"].isin(occupation_by_uri.index)
    missing_skill = ~skill_map["esco_skill_uri"].isin(skill_by_uri.index)
    if missing_occupation.any():
        raise ValueError("Accepted job mappings reference unknown ESCO occupations")
    if missing_skill.any():
        raise ValueError("Accepted skill mappings reference unknown ESCO skills")

    job_map["integrated_job_idx"] = job_map["job_idx"].map(job_by_original_idx)
    if job_map["integrated_job_idx"].isna().any():
        raise ValueError("Accepted job mappings reference unknown LinkedIn jobs")
    job_map["esco_occupation_idx"] = job_map["esco_occupation_uri"].map(occupation_by_uri)
    accepted_skill_map = skill_map.set_index("skill_abr")

    linkedin_skill_edges = linkedin_skill_edges.copy()
    linkedin_skill_edges["integrated_job_idx"] = linkedin_skill_edges["job_idx"].map(job_by_original_idx)
    linkedin_skill_edges = linkedin_skill_edges.merge(
        accepted_skill_map[
            ["esco_skill_uri", "esco_skill_label", "esco_skill_type", "skill_name"]
        ],
        left_on="skill_abr",
        right_index=True,
        how="left",
        validate="many_to_one",
    )
    for column in ["esco_skill_uri", "esco_skill_label", "esco_skill_type", "skill_name"]:
        linkedin_skill_edges[column] = linkedin_skill_edges[column].fillna("")
    skill_edges_excluded = int(linkedin_skill_edges["esco_skill_uri"].eq("").sum())
    valid_skill_edges = linkedin_skill_edges.loc[
        linkedin_skill_edges["esco_skill_uri"].ne("")
    ].copy()
    valid_skill_edges["esco_skill_idx"] = valid_skill_edges["esco_skill_uri"].map(skill_by_uri)
    if valid_skill_edges["esco_skill_idx"].isna().any():
        raise ValueError("Accepted LinkedIn skill mappings reference unknown skills")
    if valid_skill_edges["integrated_job_idx"].isna().any():
        raise ValueError("LinkedIn skill edges reference unknown jobs")

    job_skill = _edge_columns(
        "Job",
        valid_skill_edges["integrated_job_idx"],
        valid_skill_edges["job_id"],
        "REQUIRES",
        "Skill",
        valid_skill_edges["esco_skill_idx"],
        valid_skill_edges["esco_skill_uri"],
        linkedin_job_idx=valid_skill_edges["job_idx"],
        linkedin_skill_idx=valid_skill_edges["skill_idx"],
        linkedin_skill_abr=valid_skill_edges["skill_abr"],
        linkedin_skill_name=valid_skill_edges["skill_name"],
        esco_skill_label=valid_skill_edges["esco_skill_label"],
        esco_skill_type=valid_skill_edges["esco_skill_type"],
    )
    job_skill["mapping_status"] = "accepted"
    job_skill_before = len(job_skill)
    job_skill = job_skill.drop_duplicates(
        ["source_idx", "target_idx", "relation_type"]
    ).reset_index(drop=True)
    job_skill_duplicates = job_skill_before - len(job_skill)

    job_occupation = _edge_columns(
        "Job",
        job_map["integrated_job_idx"],
        job_map["job_id"],
        "MAPS_TO",
        "Occupation",
        job_map["esco_occupation_idx"],
        job_map["esco_occupation_uri"],
        linkedin_job_idx=job_map["job_idx"],
        occupation_label=job_map["esco_occupation_label"],
        mapping_method=job_map["matching_method"],
        mapping_score=job_map["similarity_score"],
    )
    job_occupation["mapping_status"] = "accepted"
    job_occupation = job_occupation.drop_duplicates(
        ["source_idx", "target_idx", "relation_type"]
    ).reset_index(drop=True)

    occupation_skill = _edge_columns(
        "Occupation",
        occupation_skill_edges["occupation_uri"].map(occupation_by_uri),
        occupation_skill_edges["occupation_uri"],
        "ASSOCIATED_WITH",
        "Skill",
        occupation_skill_edges["skill_uri"].map(skill_by_uri),
        occupation_skill_edges["skill_uri"],
        esco_relation_type=occupation_skill_edges["relation_type"],
        occupation_label=occupation_skill_edges["occupationLabel"],
        skill_label=occupation_skill_edges["skillLabel"],
        skill_type=occupation_skill_edges["skillType"],
    )
    if occupation_skill[["source_idx", "target_idx"]].isna().any().any():
        raise ValueError("ESCO occupation-skill edges reference unknown nodes")
    occupation_skill = occupation_skill.drop_duplicates(
        ["source_idx", "target_idx", "relation_type"]
    ).reset_index(drop=True)

    job_exclusion_columns = [
        "job_idx",
        "job_id",
        "title",
        "source_normalized_label",
        "esco_occupation_uri",
        "esco_occupation_label",
        "matching_method",
        "similarity_score",
        "mapping_status",
    ]
    skill_exclusion_columns = [
        "skill_idx",
        "skill_abr",
        "skill_name",
        "source_normalized_label",
        "esco_skill_uri",
        "esco_skill_label",
        "matching_method",
        "similarity_score",
        "mapping_status",
    ]
    job_exclusions = job_mapping.loc[
        job_mapping["mapping_status"] != "accepted",
        [column for column in job_exclusion_columns if column in job_mapping],
    ].copy()
    job_exclusions["exclusion_type"] = "job_occupation_mapping"
    job_exclusions["exclusion_reason"] = "mapping_status_not_accepted"
    skill_exclusions = skill_mapping.loc[
        skill_mapping["mapping_status"] != "accepted",
        [column for column in skill_exclusion_columns if column in skill_mapping],
    ].copy()
    skill_exclusions["exclusion_type"] = "linkedin_skill_mapping"
    skill_exclusions["exclusion_reason"] = "mapping_status_not_accepted"
    exclusions = pd.concat(
        [job_exclusions, skill_exclusions],
        ignore_index=True,
        sort=False,
    )
    return (
        {
            "job_skill_edges": job_skill,
            "job_occupation_edges": job_occupation,
            "occupation_skill_edges": occupation_skill,
        },
        exclusions,
        {
            "job_skill_edges_before_deduplication": int(job_skill_before),
            "job_skill_duplicate_edges_handled": int(job_skill_duplicates),
            "job_skill_edges_excluded_for_unresolved_skill_mapping": skill_edges_excluded,
        },
    )


def _degree_stats(
    nodes: pd.DataFrame,
    node_idx: str,
    edges: pd.DataFrame,
    endpoint_column: str,
) -> dict[str, float | int]:
    counts = edges[endpoint_column].value_counts()
    values = nodes[node_idx].map(counts).fillna(0)
    return {
        "mean": float(values.mean()),
        "median": float(values.median()),
        "minimum": int(values.min()),
        "maximum": int(values.max()),
        "isolated_nodes": int((values == 0).sum()),
    }


def build_all_edges(edge_tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Concatenate typed edge tables while preserving the union of metadata."""
    return pd.concat(edge_tables.values(), ignore_index=True, sort=False).fillna("")


def validate_graph(
    job_nodes: pd.DataFrame,
    occupation_nodes: pd.DataFrame,
    skill_nodes: pd.DataFrame,
    edge_tables: dict[str, pd.DataFrame],
) -> dict[str, Any]:
    """Validate identifiers, local indices, endpoints, duplicates, and relation labels."""
    node_checks = {
        "job_ids_unique": bool(job_nodes["job_id"].is_unique),
        "occupation_uris_unique": bool(occupation_nodes["occupation_uri"].is_unique),
        "skill_uris_unique": bool(skill_nodes["skill_uri"].is_unique),
        "job_indices_consecutive": job_nodes["job_idx"].tolist() == list(range(len(job_nodes))),
        "occupation_indices_consecutive": occupation_nodes["occupation_idx"].tolist() == list(range(len(occupation_nodes))),
        "skill_indices_consecutive": skill_nodes["skill_idx"].tolist() == list(range(len(skill_nodes))),
    }
    endpoint_checks: dict[str, bool] = {}
    for name, edges in edge_tables.items():
        source_sets = {
            "Job": set(job_nodes["job_idx"]),
            "Occupation": set(occupation_nodes["occupation_idx"]),
        }
        target_sets = {
            "Occupation": set(occupation_nodes["occupation_idx"]),
            "Skill": set(skill_nodes["skill_idx"]),
        }
        endpoint_checks[f"{name}_source_valid"] = bool(
            edges["source_idx"].notna().all()
            and edges.apply(lambda row: row["source_idx"] in source_sets[row["source_type"]], axis=1).all()
        )
        endpoint_checks[f"{name}_target_valid"] = bool(
            edges["target_idx"].notna().all()
            and edges.apply(lambda row: row["target_idx"] in target_sets[row["target_type"]], axis=1).all()
        )
        endpoint_checks[f"{name}_no_duplicate_edges"] = int(
            edges.duplicated(["source_idx", "target_idx", "relation_type"]).sum()
        ) == 0
    relation_checks = {
        "esco_relation_types_preserved": set(
            edge_tables["occupation_skill_edges"]["esco_relation_type"]
        )
        == {"essential", "optional"},
    }
    checks = {**node_checks, **endpoint_checks, **relation_checks}
    checks["all_checks_pass"] = all(checks.values())
    return checks


def _save_figures(
    edge_tables: dict[str, pd.DataFrame],
    job_nodes: pd.DataFrame,
    occupation_nodes: pd.DataFrame,
    skill_nodes: pd.DataFrame,
    figures_dir: Path,
) -> list[Path]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []
    node_counts = pd.Series(
        {
            "Job": len(job_nodes),
            "Occupation": len(occupation_nodes),
            "Skill": len(skill_nodes),
        }
    )
    ax = node_counts.plot.bar(title="Integrated graph nodes by type", ylabel="Nodes")
    ax.figure.tight_layout()
    path = figures_dir / "node_distribution.png"
    ax.figure.savefig(path, dpi=150)
    plt.close(ax.figure)
    outputs.append(path)

    edge_counts = pd.Series({key: len(value) for key, value in edge_tables.items()})
    ax = edge_counts.plot.bar(title="Integrated graph edges by relation", ylabel="Edges")
    ax.figure.tight_layout()
    path = figures_dir / "edge_distribution.png"
    ax.figure.savefig(path, dpi=150)
    plt.close(ax.figure)
    outputs.append(path)

    fig, axis = plt.subplots(figsize=(8, 5))
    positions = {"Job": (0.15, 0.5), "Occupation": (0.5, 0.8), "Skill": (0.85, 0.5)}
    for label, (x, y) in positions.items():
        axis.text(
            x,
            y,
            label,
            ha="center",
            va="center",
            bbox={"boxstyle": "round,pad=0.6", "facecolor": "#d9eaf7"},
            transform=axis.transAxes,
            fontsize=12,
        )
    for start, end, label in [
        ("Job", "Skill", "REQUIRES"),
        ("Job", "Occupation", "MAPS_TO"),
        ("Occupation", "Skill", "ASSOCIATED_WITH"),
    ]:
        x1, y1 = positions[start]
        x2, y2 = positions[end]
        axis.annotate(
            label,
            xy=(x2, y2),
            xytext=(x1, y1),
            xycoords=axis.transAxes,
            textcoords=axis.transAxes,
            arrowprops={"arrowstyle": "->", "lw": 1.5},
            ha="center",
            va="center",
        )
    axis.axis("off")
    fig.tight_layout()
    path = figures_dir / "graph_schema.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    outputs.append(path)

    degree_frames = {
        "Job": edge_tables["job_skill_edges"]["source_idx"].value_counts(),
        "Occupation": edge_tables["occupation_skill_edges"]["source_idx"].value_counts(),
        "Skill": edge_tables["occupation_skill_edges"]["target_idx"].value_counts(),
    }
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for axis, (label, values) in zip(axes, degree_frames.items()):
        values.plot.hist(bins=30, ax=axis, title=f"{label} degree")
        axis.set_xlabel("Degree")
    fig.tight_layout()
    path = figures_dir / "degree_distributions.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    outputs.append(path)
    return outputs


def build_report(
    nodes: dict[str, pd.DataFrame],
    edge_tables: dict[str, pd.DataFrame],
    mapping_summary: dict[str, Any],
    edge_summary: dict[str, int],
    validation: dict[str, Any],
    exclusions: pd.DataFrame,
    figure_paths: list[Path],
) -> dict[str, Any]:
    job_nodes = nodes["job_nodes"]
    occupation_nodes = nodes["occupation_nodes"]
    skill_nodes = nodes["skill_nodes"]
    occupation_skill = edge_tables["occupation_skill_edges"]
    return {
        "inputs_actual": {
            "linkedin_jobs": int(len(job_nodes)),
            "linkedin_skills": int(mapping_summary["skill_mapping_records"]),
            "esco_occupations": int(len(occupation_nodes)),
            "esco_skills": int(len(skill_nodes)),
        },
        "node_counts": {
            "Job": int(len(job_nodes)),
            "Occupation": int(len(occupation_nodes)),
            "Skill": int(len(skill_nodes)),
            "total": int(sum(len(frame) for frame in nodes.values())),
        },
        "edge_counts": {
            name: int(len(frame)) for name, frame in edge_tables.items()
        },
        "relation_counts": {
            "REQUIRES": int(len(edge_tables["job_skill_edges"])),
            "MAPS_TO": int(len(edge_tables["job_occupation_edges"])),
            "ASSOCIATED_WITH": int(len(occupation_skill)),
            "essential": int((occupation_skill["esco_relation_type"] == "essential").sum()),
            "optional": int((occupation_skill["esco_relation_type"] == "optional").sum()),
        },
        "mapping_summary": mapping_summary,
        "edge_processing": edge_summary,
        "degree_statistics": {
            "jobs_by_requires_edges": _degree_stats(
                job_nodes, "job_idx", edge_tables["job_skill_edges"], "source_idx"
            ),
            "occupations_by_associated_edges": _degree_stats(
                occupation_nodes,
                "occupation_idx",
                edge_tables["occupation_skill_edges"],
                "source_idx",
            ),
            "skills_by_associated_edges": _degree_stats(
                skill_nodes,
                "skill_idx",
                edge_tables["occupation_skill_edges"],
                "target_idx",
            ),
        },
        "isolated_nodes": {
            "Job": int(
                (
                    ~job_nodes["job_idx"].isin(
                        pd.concat(
                            [
                                edge_tables["job_skill_edges"]["source_idx"],
                                edge_tables["job_occupation_edges"]["source_idx"],
                            ]
                        )
                    )
                ).sum()
            ),
            "Occupation": int(
                (~occupation_nodes["occupation_idx"].isin(
                    edge_tables["occupation_skill_edges"]["source_idx"]
                )).sum()
            ),
            "Skill": int(
                (~skill_nodes["skill_idx"].isin(
                    edge_tables["occupation_skill_edges"]["target_idx"]
                )).sum()
            ),
        },
        "validation": validation,
        "exclusions_documented": int(len(exclusions)),
        "figures": [str(path) for path in figure_paths],
        "readiness": {
            "graph_tables_ready": bool(validation["all_checks_pass"]),
            "mapping_caveat": "Only accepted mappings were integrated; needs_review and unmatched mappings remain excluded.",
            "gnn_implemented": False,
        },
    }


def write_report(report: dict[str, Any], path: Path) -> None:
    Path(path).write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
