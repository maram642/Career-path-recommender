"""Data-backed Plotly visualizations used by the Streamlit pages."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import pandas as pd
import plotly.graph_objects as go


_COLORS = {
    "occupation": "#4d61e8",
    "skill": "#20a997",
    "job": "#8b78ed",
    "job_occupation": "#9ba6b8",
    "occupation_skill": "#20a997",
    "occupation_skill_optional": "#8ea0bf",
    "job_skill": "#8b78ed",
}


def _safe_text(value: Any) -> str:
    if pd.isna(value):
        return ""
    return str(value)


def build_occupation_graph_figure(
    occupation_uri: str,
    occupation_nodes: pd.DataFrame,
    skill_nodes: pd.DataFrame,
    job_nodes: pd.DataFrame,
    occupation_skill_edges: pd.DataFrame,
    job_occupation_edges: pd.DataFrame,
    job_skill_edges: pd.DataFrame,
    max_jobs: int = 8,
    max_skills: int = 16,
) -> go.Figure:
    """Build a bounded view from direct ESCO and accepted job graph edges."""
    occupation_rows = occupation_nodes.loc[
        occupation_nodes["occupation_uri"].astype(str) == str(occupation_uri)
    ]
    occupation_label = (
        _safe_text(occupation_rows.iloc[0].get("preferred_label", "Occupation"))
        if not occupation_rows.empty
        else "Occupation"
    )

    direct_edges = occupation_skill_edges.loc[
        occupation_skill_edges["source_id"].astype(str) == str(occupation_uri)
    ].copy()
    direct_skill_ids = set(direct_edges["target_id"].dropna().astype(str))

    accepted_job_edges = job_occupation_edges.loc[
        (job_occupation_edges["target_id"].astype(str) == str(occupation_uri))
        & (job_occupation_edges["mapping_status"].astype(str).str.lower() == "accepted")
    ].copy()
    if "source_id" in accepted_job_edges:
        job_ids = set(accepted_job_edges["source_id"].dropna().astype(str))
    else:
        job_ids = set()

    available_jobs = job_nodes.loc[job_nodes["job_id"].astype(str).isin(job_ids)].copy()
    if "job_idx" in available_jobs:
        available_jobs["_sort"] = pd.to_numeric(
            available_jobs["job_idx"], errors="coerce"
        )
        available_jobs = available_jobs.sort_values(
            ["_sort", "job_id"], na_position="last"
        )
    else:
        available_jobs = available_jobs.sort_values("job_id")
    available_jobs = available_jobs.head(max_jobs)
    selected_job_ids = set(available_jobs["job_id"].dropna().astype(str))

    accepted_job_skill_edges = job_skill_edges.loc[
        (job_skill_edges["source_id"].astype(str).isin(selected_job_ids))
        & (job_skill_edges["mapping_status"].astype(str).str.lower() == "accepted")
    ].copy()
    job_skill_ids = set(accepted_job_skill_edges["target_id"].dropna().astype(str))

    skill_lookup = skill_nodes.copy()
    skill_lookup["skill_uri"] = skill_lookup["skill_uri"].astype(str)
    skill_lookup = skill_lookup.drop_duplicates("skill_uri").set_index("skill_uri")
    available_skill_ids = (direct_skill_ids | job_skill_ids) & set(skill_lookup.index)

    direct_order = (
        direct_edges.drop_duplicates("target_id")
        .assign(_id=lambda frame: frame["target_id"].astype(str))
        .assign(
            _priority=lambda frame: frame.get("esco_relation_type", pd.Series("", index=frame.index))
            .astype(str)
            .str.lower()
            .map(lambda value: 0 if "essential" in value else 1)
        )
        .sort_values(["_priority", "skill_label"], na_position="last")["_id"]
        .tolist()
    )
    indirect_order = sorted(
        job_skill_ids - set(direct_order),
        key=lambda skill_id: _safe_text(skill_lookup.loc[skill_id].get("preferred_label", "")),
    )
    ordered_skill_ids = [
        skill_id
        for skill_id in direct_order + indirect_order
        if skill_id in available_skill_ids
    ][:max_skills]
    skill_positions = {
        skill_id: (1.8, 1.35 - index * (2.7 / max(len(ordered_skill_ids) - 1, 1)))
        for index, skill_id in enumerate(ordered_skill_ids)
    }

    ordered_job_ids = available_jobs["job_id"].dropna().astype(str).tolist()
    job_positions = {
        job_id: (-1.8, 1.1 - index * (2.2 / max(len(ordered_job_ids) - 1, 1)))
        for index, job_id in enumerate(ordered_job_ids)
    }

    edge_groups: dict[str, tuple[list[Any], list[Any]]] = defaultdict(
        lambda: ([], [])
    )

    def add_edge(group_name: str, x_start: float, y_start: float, x_end: float, y_end: float) -> None:
        x_values, y_values = edge_groups[group_name]
        x_values.extend([x_start, x_end, None])
        y_values.extend([y_start, y_end, None])

    for row in accepted_job_edges.itertuples(index=False):
        job_id = _safe_text(getattr(row, "source_id", ""))
        if job_id in job_positions:
            add_edge(
                "job_occupation",
                job_positions[job_id][0],
                job_positions[job_id][1],
                0,
                0,
            )

    direct_relation_by_skill: dict[str, str] = {}
    for row in direct_edges.itertuples(index=False):
        skill_id = _safe_text(getattr(row, "target_id", ""))
        relation_type = _safe_text(
            getattr(row, "esco_relation_type", "direct ESCO relation")
        )
        if skill_id in skill_positions:
            direct_relation_by_skill[skill_id] = relation_type
            group = (
                "occupation_skill"
                if "essential" in relation_type.lower()
                else "occupation_skill_optional"
            )
            add_edge(
                group,
                0,
                0,
                skill_positions[skill_id][0],
                skill_positions[skill_id][1],
            )

    for row in accepted_job_skill_edges.itertuples(index=False):
        job_id = _safe_text(getattr(row, "source_id", ""))
        skill_id = _safe_text(getattr(row, "target_id", ""))
        if job_id in job_positions and skill_id in skill_positions:
            add_edge(
                "job_skill",
                job_positions[job_id][0],
                job_positions[job_id][1],
                skill_positions[skill_id][0],
                skill_positions[skill_id][1],
            )

    figure = go.Figure()
    edge_labels = {
        "job_occupation": "Accepted job -> occupation mapping",
        "occupation_skill": "Occupation -> essential ESCO skill",
        "occupation_skill_optional": "Occupation -> other ESCO skill",
        "job_skill": "Accepted job -> skill mapping",
    }
    for group_name, (x_values, y_values) in edge_groups.items():
        figure.add_trace(
            go.Scatter(
                x=x_values,
                y=y_values,
                mode="lines",
                line=dict(color=_COLORS[group_name], width=1.35),
                hoverinfo="skip",
                name=edge_labels[group_name],
                legendgroup=group_name,
            )
        )

    figure.add_trace(
        go.Scatter(
            x=[0],
            y=[0],
            mode="markers+text",
            name="Occupation",
            text=[occupation_label],
            textposition="middle center",
            textfont=dict(color="white", size=11, family="Arial"),
            marker=dict(
                size=54,
                color=_COLORS["occupation"],
                symbol="hexagon",
                line=dict(color="white", width=2),
            ),
            customdata=[[occupation_uri, "Occupation node"]],
            hovertemplate="<b>%{text}</b><br>%{customdata[1]}<br>%{customdata[0]}<extra></extra>",
        )
    )

    if ordered_job_ids:
        job_labels = {
            str(row["job_id"]): _safe_text(row.get("title", "Job posting"))
            for _, row in available_jobs.iterrows()
        }
        figure.add_trace(
            go.Scatter(
                x=[job_positions[job_id][0] for job_id in ordered_job_ids],
                y=[job_positions[job_id][1] for job_id in ordered_job_ids],
                mode="markers+text",
                name="Job posting",
                text=[job_labels[job_id] for job_id in ordered_job_ids],
                textposition="middle left",
                textfont=dict(size=9, color="#5e687d"),
                marker=dict(
                    size=14,
                    color=_COLORS["job"],
                    line=dict(color="white", width=1.5),
                ),
                customdata=[[job_id, "Job node"] for job_id in ordered_job_ids],
                hovertemplate="<b>%{text}</b><br>%{customdata[1]}<br>%{customdata[0]}<extra></extra>",
            )
        )

    if ordered_skill_ids:
        skill_labels = [
            _safe_text(skill_lookup.loc[skill_id].get("preferred_label", skill_id))
            for skill_id in ordered_skill_ids
        ]
        skill_types = [
            direct_relation_by_skill.get(skill_id, "Mapped from linked job postings")
            for skill_id in ordered_skill_ids
        ]
        figure.add_trace(
            go.Scatter(
                x=[skill_positions[skill_id][0] for skill_id in ordered_skill_ids],
                y=[skill_positions[skill_id][1] for skill_id in ordered_skill_ids],
                mode="markers+text",
                name="Skill",
                text=skill_labels,
                textposition="middle right",
                textfont=dict(size=9, color="#48556d"),
                marker=dict(
                    size=13,
                    color=_COLORS["skill"],
                    line=dict(color="white", width=1.5),
                ),
                customdata=[
                    [skill_id, relation]
                    for skill_id, relation in zip(ordered_skill_ids, skill_types)
                ],
                hovertemplate="<b>%{text}</b><br>%{customdata[1]}<br>%{customdata[0]}<extra></extra>",
            )
        )

    if len(figure.data) <= len(edge_groups) + 1:
        figure.add_annotation(
            x=0,
            y=-0.42,
            text="No direct skill associations or accepted job mappings are available for this occupation.",
            showarrow=False,
            font=dict(size=12, color="#68748a"),
        )

    figure.update_layout(
        height=510,
        margin=dict(l=20, r=25, t=30, b=35),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Segoe UI, Arial, sans-serif", color="#526078"),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            font=dict(size=9),
        ),
        xaxis=dict(visible=False, range=[-3.8, 4.2], fixedrange=True),
        yaxis=dict(visible=False, range=[-1.8, 1.8], fixedrange=True),
        showlegend=True,
    )
    return figure


def build_coverage_figure(acquired: int, missing: int) -> go.Figure:
    figure = go.Figure(
        go.Pie(
            labels=["Skills in profile", "Skills to develop"],
            values=[acquired, missing],
            hole=0.76,
            sort=False,
            marker=dict(colors=["#20a997", "#e7ebf3"]),
            textinfo="none",
            hovertemplate="%{label}: %{value}<extra></extra>",
        )
    )
    total = acquired + missing
    figure.update_layout(
        height=265,
        margin=dict(l=8, r=8, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.1,
            xanchor="center",
            x=0.5,
            font=dict(size=10),
        ),
        annotations=[
            dict(
                text=f"{(100 * acquired / total):.0f}%" if total else "0%",
                x=0.5,
                y=0.5,
                showarrow=False,
                font=dict(size=25, color="#17233c", family="Arial"),
            )
        ],
    )
    return figure


def build_score_figure(recommendations: list[dict[str, Any]]) -> go.Figure:
    rows = list(recommendations)
    labels = [str(row.get("skill_label", row.get("skill_name", "Skill"))) for row in rows]
    scores = [float(row.get("score", row.get("model_score", 0.0))) for row in rows]
    figure = go.Figure(
        go.Bar(
            x=scores,
            y=labels,
            orientation="h",
            marker=dict(
                color=scores,
                colorscale=[[0, "#9aa7f4"], [1, "#4d61e8"]],
                showscale=False,
            ),
            hovertemplate="%{y}<br>Model compatibility score: %{x:.4f}<extra></extra>",
        )
    )
    figure.update_layout(
        height=max(250, 42 * len(rows) + 80),
        margin=dict(l=10, r=18, t=15, b=25),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(title="Uncalibrated model score", rangemode="tozero"),
        yaxis=dict(autorange="reversed"),
        showlegend=False,
    )
    return figure


def build_training_history_figure(history: pd.DataFrame, model_name: str) -> go.Figure:
    figure = go.Figure()
    if "train_loss" in history:
        figure.add_trace(
            go.Scatter(
                x=history["epoch"],
                y=history["train_loss"],
                mode="lines+markers",
                name="Training loss",
                line=dict(color="#4d61e8", width=2),
            )
        )
    if "validation_loss" in history:
        figure.add_trace(
            go.Scatter(
                x=history["epoch"],
                y=history["validation_loss"],
                mode="lines+markers",
                name="Validation loss",
                line=dict(color="#20a997", width=2),
            )
        )
    figure.update_layout(
        title=f"{model_name} archived loss history",
        height=340,
        margin=dict(l=15, r=15, t=55, b=35),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis_title="Epoch",
        yaxis_title="Binary cross-entropy loss",
        legend=dict(orientation="h", y=1.12),
    )
    return figure
