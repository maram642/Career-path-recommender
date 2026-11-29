"""Page-level rendering for the CareerPath AI Streamlit application."""

from __future__ import annotations

import json
from html import escape
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.ui.charts import (
    build_coverage_figure,
    build_occupation_graph_figure,
    build_score_figure,
    build_training_history_figure,
)
from src.ui.theme import (
    render_empty_state,
    render_page_header,
    render_section_title,
    render_skill_tags,
)


PAGE_NAMES = (
    "Overview",
    "Career Recommendation",
    "Recommendation Results",
    "Skill Gap Analysis",
    "Model Performance",
    "About / Methodology",
)


def _navigate(page_name: str) -> None:
    st.session_state["navigate_to_page"] = page_name
    st.rerun()


def _preferred_labels(frame: pd.DataFrame, column: str = "preferred_label") -> list[str]:
    if column not in frame:
        return []
    return sorted(
        {
            str(value).strip()
            for value in frame[column].tolist()
            if str(value).strip()
        },
        key=str.casefold,
    )


def _render_graph(
    occupation_uri: str,
    data: dict[str, pd.DataFrame],
    max_jobs: int = 8,
    max_skills: int = 16,
) -> None:
    figure = build_occupation_graph_figure(
        occupation_uri=occupation_uri,
        occupation_nodes=data["occupations"],
        skill_nodes=data["skills"],
        job_nodes=data["jobs"],
        occupation_skill_edges=data["occupation_skill"],
        job_occupation_edges=data["job_occupation"],
        job_skill_edges=data["job_skill"],
        max_jobs=max_jobs,
        max_skills=max_skills,
    )
    st.plotly_chart(
        figure,
        use_container_width=True,
        config={"displayModeBar": False, "responsive": True},
    )
    st.caption(
        "This bounded view contains actual ESCO occupation-skill relations and accepted "
        "job mappings from the integrated graph. It shows at most "
        f"{max_jobs} linked jobs and {max_skills} skills."
    )


def render_home(
    data: dict[str, pd.DataFrame],
    engine: Any | None,
    model_config: dict[str, Any],
) -> None:
    render_page_header(
        "Career intelligence",
        "A clearer path from skills to your next role",
        "CareerPath AI compares your skill profile with occupational knowledge and "
        "uses a graph neural network to rank skills that may strengthen your fit.",
    )
    st.markdown(
        """
        <section class="cp-hero">
          <div class="cp-eyebrow">CareerPath AI · Graph-powered recommendations</div>
          <h1>Build your next move<br><span>with graph intelligence.</span></h1>
          <p>
            Explore the skills behind a target occupation, understand your gaps, and
            receive a ranked shortlist scored by the project's trained recommendation
            model.
          </p>
          <div class="cp-hero-meta">
            <span class="cp-hero-pill">ESCO occupational knowledge</span>
            <span class="cp-hero-pill">Heterogeneous graph</span>
            <span class="cp-hero-pill">Personalized skill gaps</span>
          </div>
        </section>
        """,
        unsafe_allow_html=True,
    )
    left, right = st.columns([1.2, 1], gap="large")
    with left:
        if st.button(
            "Start a career recommendation",
            type="primary",
            use_container_width=True,
        ):
            _navigate("Career Recommendation")
        st.caption(
            "Add skills from the project catalogue, choose an occupation, and run the "
            "local model."
        )
    with right:
        chosen_model = getattr(engine, "selected_model", None) or model_config.get(
            "selected_model", "Unavailable"
        )
        st.markdown(
            f"""
            <div class="cp-callout">
              <strong>Current inference artifact: {escape(str(chosen_model))}</strong><br>
              Recommendation scores are uncalibrated model compatibility scores, not
              probabilities or guarantees of employment.
            </div>
            """,
            unsafe_allow_html=True,
        )

    render_section_title("The workflow", "A transparent, three-step exploration.")
    workflow = st.columns(3, gap="medium")
    workflow_items = (
        (
            "01",
            "Describe your profile",
            "Search the available ESCO skill catalogue and choose the skills you already use.",
        ),
        (
            "02",
            "Choose a destination",
            "Select a target occupation from the occupations in the integrated graph.",
        ),
        (
            "03",
            "Explore the gap",
            "Review ranked model suggestions alongside direct ESCO relations and profile coverage.",
        ),
    )
    for column, (number, title, copy) in zip(workflow, workflow_items):
        with column:
            st.markdown(
                f"""
                <div class="cp-panel">
                  <div class="cp-workflow-number">{number}</div>
                  <div class="cp-panel-title">{title}</div>
                  <p class="cp-panel-copy">{copy}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    render_section_title("Project data and model", "Counts below come from local project artifacts.")
    metrics = st.columns(4)
    metrics[0].metric("Occupations", f"{len(data['occupations']):,}")
    metrics[1].metric("Skills", f"{len(data['skills']):,}")
    metrics[2].metric("Integrated job postings", f"{len(data['jobs']):,}")
    metrics[3].metric(
        "Occupation-skill edges",
        f"{len(data['occupation_skill']):,}",
        help="Rows in the integrated direct occupation-skill relation table.",
    )

    model_left, model_right = st.columns([1, 1], gap="large")
    with model_left:
        render_section_title("Graph-based intelligence")
        st.markdown(
            """
            <div class="cp-panel">
              <div class="cp-panel-kicker">Heterogeneous graph</div>
              <div class="cp-panel-title">Occupations, skills, and job postings are connected.</div>
              <p class="cp-panel-copy">
                ESCO relations provide occupation-to-skill structure. Where an accepted
                mapping exists, integrated job postings add further occupation and skill
                context. The trained link-prediction model scores eligible skills for
                a selected occupation.
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with model_right:
        render_section_title("Model status")
        is_loaded = engine is not None
        st.markdown(
            f"""
            <div class="cp-panel">
              <div class="cp-panel-kicker">Selected local checkpoint</div>
              <div class="cp-panel-title">{escape(str(getattr(engine, "selected_model", None) or model_config.get("selected_model", "Unavailable")))}</div>
              <p class="cp-panel-copy">
                {"The checkpoint is loaded for local inference." if is_loaded else "The model could not be loaded; analytical pages remain available."}
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if model_config.get("selection_metric"):
            st.warning(
                "The saved selection metadata predates the corrected validation-only "
                "selection protocol. It identifies the local checkpoint, not a current "
                "validated model comparison."
            )
        st.info(
            "Corrected comparative evaluation results are not available yet. The Model "
            "Performance page reports this explicitly and does not present legacy "
            "metrics as current results."
        )


def render_recommendation(
    data: dict[str, pd.DataFrame],
    engine: Any | None,
) -> None:
    render_page_header(
        "Recommendation workspace",
        "Tell us where you are and where you want to go",
        "Build a profile with searchable catalogue skills, select a target occupation, "
        "and generate a ranked result using the local trained model.",
    )

    if engine is None:
        st.error(
            "The recommendation model is unavailable. You can still explore the "
            "project's graph and methodology, but recommendations cannot be generated."
        )

    skill_options = _preferred_labels(data["skills"])
    occupation_options = _preferred_labels(data["occupations"])
    if "profile_skills" not in st.session_state:
        st.session_state["profile_skills"] = []

    render_section_title(
        "1. Add your existing skills",
        "Search the ESCO catalogue. Add a skill, or remove selected skills below.",
    )
    search_col, match_col, add_col = st.columns([1.3, 1.35, 0.65], gap="medium")
    with search_col:
        skill_query = st.text_input(
            "Search skills",
            placeholder="For example: Python, project management",
            key="skill_search_query",
        ).strip()
    matching_skills = (
        [
            label
            for label in skill_options
            if skill_query.casefold() in label.casefold()
        ][:100]
        if skill_query
        else []
    )
    with match_col:
        if matching_skills:
            selected_catalog_skill = st.selectbox(
                "Matching catalogue skills",
                options=matching_skills,
                help="Showing up to 100 matches. Refine the search to narrow the list.",
            )
        else:
            selected_catalog_skill = ""
            st.selectbox(
                "Matching catalogue skills",
                options=["Enter a search term to find skills"],
                disabled=True,
            )
    with add_col:
        st.write("")
        st.write("")
        if st.button(
            "Add skill",
            disabled=not bool(selected_catalog_skill),
            use_container_width=True,
        ):
            current = list(st.session_state["profile_skills"])
            if selected_catalog_skill not in current:
                current.append(selected_catalog_skill)
                st.session_state["profile_skills"] = current
            st.rerun()

    selected_skills = list(st.session_state["profile_skills"])
    st.markdown("**Your profile**")
    render_skill_tags(selected_skills)
    if selected_skills:
        remove_col, remove_button_col = st.columns([1.4, 0.6])
        with remove_col:
            to_remove = st.multiselect(
                "Select skills to remove",
                options=selected_skills,
                key="skills_to_remove",
            )
        with remove_button_col:
            st.write("")
            st.write("")
            if st.button(
                "Remove selected",
                disabled=not to_remove,
                use_container_width=True,
            ):
                st.session_state["profile_skills"] = [
                    skill for skill in selected_skills if skill not in to_remove
                ]
                st.session_state.pop("skills_to_remove", None)
                st.rerun()

    render_section_title(
        "2. Choose your target occupation",
        "The chosen occupation is resolved against the project's occupation catalogue.",
    )
    if not occupation_options:
        st.error("No occupation labels are available in the integrated graph.")
        return
    occupation = st.selectbox("Target occupation", options=occupation_options)
    top_k = st.slider(
        "Number of recommendations",
        min_value=1,
        max_value=20,
        value=8,
        help="Limits the number of highest-scoring eligible skills displayed.",
    )

    if st.button(
        "Generate recommendations",
        type="primary",
        disabled=engine is None,
        use_container_width=True,
    ):
        try:
            with st.spinner("Matching profile and scoring eligible skills..."):
                result = engine.recommend(
                    existing_skills=selected_skills,
                    target_occupation=occupation,
                    top_k=top_k,
                )
        except (ValueError, RuntimeError, FileNotFoundError) as error:
            st.error(f"Recommendation generation failed: {error}")
            return
        st.session_state["recommendation_result"] = result
        if result.get("occupation_match", {}).get("esco_uri"):
            st.success("Recommendations generated from the local model.")
            _navigate("Recommendation Results")
        else:
            st.error(
                "The target occupation could not be mapped to an occupation in the graph."
            )
            alternatives = result.get("occupation_alternatives", [])
            if alternatives:
                st.write("Possible occupation mappings:")
                for alternative in alternatives:
                    st.write(
                        f"- {alternative.get('esco_occupation_label', 'Unknown')} "
                        f"({alternative.get('esco_occupation_uri', '')})"
                    )


def _render_unmatched_skills(items: list[dict[str, Any]]) -> None:
    if not items:
        return
    labels = [
        str(item.get("source_text") or item.get("normalized_text") or "Unmatched skill")
        for item in items
    ]
    st.warning(
        "These profile entries did not map to a catalogue skill. They were not used "
        "as matched skill nodes in inference."
    )
    render_skill_tags(labels, muted=True)


def _render_recommendation_card(item: dict[str, Any], rank: int) -> None:
    name = escape(str(item.get("skill_name", "Unnamed skill")))
    explanation = escape(str(item.get("occupation_relevance", "")))
    relation = str(item.get("supporting_relation_type", "")).strip()
    relation_label = (
        f"ESCO relation: {escape(relation)}"
        if relation
        else "Model-predicted relevance; no direct ESCO relation is asserted"
    )
    description = str(item.get("description", "")).strip()
    description_html = (
        f'<p class="cp-rec-explanation">{escape(description)}</p>' if description else ""
    )
    score = float(item.get("model_score", 0.0))
    st.markdown(
        f"""
        <div class="cp-rec-card">
          <div class="cp-rec-rank">{rank:02d}</div>
          <div class="cp-rec-main">
            <p class="cp-rec-title">{name}</p>
            <div class="cp-rec-meta">{relation_label}</div>
            <p class="cp-rec-explanation">{explanation}</p>
            {description_html}
          </div>
          <div class="cp-rec-score">
            <strong>{score:.4f}</strong>
            <span>model score</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def recommendations_to_csv(recommendations: list[dict[str, Any]]) -> str:
    columns = [
        "rank",
        "skill_name",
        "skill_uri",
        "skill_type",
        "model_score",
        "score_kind",
        "supporting_relation_type",
        "occupation_relevance",
    ]
    rows = [
        {"rank": rank, **item}
        for rank, item in enumerate(recommendations, start=1)
    ]
    return pd.DataFrame(rows).reindex(columns=columns).to_csv(index=False)


def render_results() -> None:
    render_page_header(
        "Recommendation results",
        "Your ranked skill shortlist",
        "Recommendations are scored by the loaded link-prediction model. Scores are "
        "uncalibrated compatibility values and should not be read as probabilities.",
    )
    result = st.session_state.get("recommendation_result")
    if not result:
        render_empty_state(
            "No recommendation run yet",
            "Create a profile and generate recommendations to see your ranked results here.",
        )
        if st.button("Open recommendation workspace", type="primary"):
            _navigate("Career Recommendation")
        return

    occupation_match = result.get("occupation_match", {})
    occupation_label = (
        occupation_match.get("esco_label")
        or result.get("target_occupation")
        or "Unknown occupation"
    )
    recommendations = result.get("recommendations", [])
    existing = result.get("matched_skills", [])
    unknown = result.get("unmatched_skills", [])
    st.markdown(
        f'<div class="cp-callout"><strong>Target occupation:</strong> '
        f'{escape(str(occupation_label))} '
        f'<span style="color:#68748a">· Match method: '
        f'{escape(str(occupation_match.get("method", "not reported")))}</span></div>',
        unsafe_allow_html=True,
    )
    metrics = st.columns(3)
    metrics[0].metric("Matched profile skills", len(existing))
    metrics[1].metric("Unmatched entries", len(unknown))
    metrics[2].metric("Ranked recommendations", len(recommendations))

    render_section_title("Your matched skills")
    render_skill_tags(
        [
            str(item.get("esco_label", ""))
            for item in existing
            if item.get("esco_label")
        ],
        empty_message="No profile skills were mapped to ESCO skills.",
    )
    _render_unmatched_skills(unknown)
    alternatives = result.get("occupation_alternatives", [])
    if alternatives:
        st.warning(
            "The occupation mapper recorded multiple alternatives. Review the mapping "
            "before interpreting the results."
        )
        for alternative in alternatives:
            st.write(
                f"- {alternative.get('esco_occupation_label', 'Unknown')} "
                f"({alternative.get('esco_occupation_uri', '')})"
            )

    render_section_title("Ranked recommendations")
    if not recommendations:
        render_empty_state(
            "No eligible recommendations",
            "The model returned no eligible missing skills for this profile and occupation.",
        )
        return

    for rank, item in enumerate(recommendations, start=1):
        _render_recommendation_card(item, rank)
    st.caption(
        "Direct ESCO associations are identified separately from skills ranked only by "
        "learned model compatibility."
    )

    with st.expander("View score comparison"):
        st.plotly_chart(
            build_score_figure(recommendations),
            use_container_width=True,
            config={"displayModeBar": False, "responsive": True},
        )

    st.download_button(
        "Export recommendations as CSV",
        data=recommendations_to_csv(recommendations),
        file_name="careerpath_ai_recommendations.csv",
        mime="text/csv",
        type="primary",
    )


def render_skill_gap(data: dict[str, pd.DataFrame]) -> None:
    render_page_header(
        "Skill gap analysis",
        "See the distance between your profile and the role",
        "Coverage is calculated from direct occupation-skill edges in the ESCO graph. "
        "It is the share of unique required graph skills matched in your profile.",
    )
    result = st.session_state.get("recommendation_result")
    if not result:
        render_empty_state(
            "Generate a recommendation first",
            "The skill-gap view uses the occupation and matched profile skills from a real recommendation run.",
        )
        if st.button("Open recommendation workspace", type="primary"):
            _navigate("Career Recommendation")
        return
    occupation_uri = result.get("occupation_match", {}).get("esco_uri")
    if not occupation_uri:
        st.error("A valid occupation mapping is required to calculate skill coverage.")
        return

    occupation_edges = data["occupation_skill"].loc[
        data["occupation_skill"]["source_id"].astype(str) == str(occupation_uri)
    ].copy()
    occupation_edges = occupation_edges.drop_duplicates("target_id")
    required_ids = set(occupation_edges["target_id"].dropna().astype(str))
    matched_ids = {
        str(item["esco_uri"])
        for item in result.get("matched_skills", [])
        if item.get("esco_uri")
    }
    acquired_ids = required_ids & matched_ids
    missing_ids = required_ids - acquired_ids
    total = len(required_ids)
    coverage = (100 * len(acquired_ids) / total) if total else 0.0
    occupation_label = result["occupation_match"].get("esco_label") or result.get(
        "target_occupation", "Target occupation"
    )

    st.markdown(
        f'<div class="cp-callout"><strong>Target:</strong> '
        f'{escape(str(occupation_label))} · <strong>Coverage definition:</strong> '
        f'{len(acquired_ids)} of {total} unique directly connected ESCO skills were '
        f'matched in your profile.</div>',
        unsafe_allow_html=True,
    )
    metric_columns = st.columns(3)
    metric_columns[0].metric("Skill coverage", f"{coverage:.1f}%")
    metric_columns[1].metric("Matched required skills", len(acquired_ids))
    metric_columns[2].metric("Unmatched required skills", len(missing_ids))

    progress_col, chart_col = st.columns([1, 1], gap="large")
    with progress_col:
        render_section_title("Coverage progress")
        st.markdown(
            f'<div class="cp-coverage-label"><span>Matched ESCO skills</span>'
            f'<strong>{coverage:.1f}%</strong></div>',
            unsafe_allow_html=True,
        )
        st.progress(coverage / 100 if total else 0)
        st.caption(
            "Denominator: unique target skill nodes in the occupation's direct ESCO "
            "relation rows. No recommendation scores or arbitrary weights affect coverage."
        )
    with chart_col:
        render_section_title("Profile coverage")
        st.plotly_chart(
            build_coverage_figure(len(acquired_ids), len(missing_ids)),
            use_container_width=True,
            config={"displayModeBar": False, "responsive": True},
        )

    skill_lookup = (
        data["skills"]
        .assign(skill_uri=lambda frame: frame["skill_uri"].astype(str))
        .drop_duplicates("skill_uri")
        .set_index("skill_uri")
    )

    def skill_label(skill_uri: str) -> str:
        if skill_uri not in skill_lookup.index:
            return skill_uri
        return str(skill_lookup.loc[skill_uri].get("preferred_label", skill_uri))

    required_rows = occupation_edges.copy()
    required_rows["skill_uri"] = required_rows["target_id"].astype(str)
    required_rows["skill_label"] = required_rows["skill_uri"].map(skill_label)
    required_rows["profile_status"] = required_rows["skill_uri"].map(
        lambda value: "In profile" if value in acquired_ids else "To develop"
    )
    sort_columns = [
        column for column in ("esco_relation_type", "skill_label") if column in required_rows
    ]
    if sort_columns:
        required_rows = required_rows.sort_values(sort_columns, na_position="last")

    render_section_title("Required skills", "Direct ESCO occupation-skill associations.")
    tab_profile, tab_required, tab_graph = st.tabs(
        ["In your profile", "To develop", "Graph view"]
    )
    with tab_profile:
        rows = required_rows.loc[required_rows["skill_uri"].isin(acquired_ids)]
        if rows.empty:
            render_empty_state(
                "No required skills matched",
                "None of the matched profile skills overlap the target occupation's direct ESCO skills.",
            )
        else:
            st.dataframe(
                rows[["skill_label", "esco_relation_type"]].rename(
                    columns={
                        "skill_label": "Skill",
                        "esco_relation_type": "ESCO relation",
                    }
                ),
                hide_index=True,
                use_container_width=True,
            )
    with tab_required:
        rows = required_rows.loc[required_rows["skill_uri"].isin(missing_ids)]
        if rows.empty:
            render_empty_state(
                "No missing required skills",
                "Every unique direct ESCO skill for this occupation matched your profile.",
            )
        else:
            st.dataframe(
                rows[["skill_label", "esco_relation_type"]].rename(
                    columns={
                        "skill_label": "Skill",
                        "esco_relation_type": "ESCO relation",
                    }
                ),
                hide_index=True,
                use_container_width=True,
            )
    with tab_graph:
        _render_graph(occupation_uri, data)


def _render_comparison_artifact(project_dir: Path) -> None:
    corrected_path = project_dir / "reports" / "model_comparison.csv"
    if not corrected_path.is_file():
        st.info(
            "Corrected model comparison results have not been evaluated and saved. "
            "No current ROC-AUC, Average Precision, Precision@K, Recall@K, or NDCG@K "
            "values are available to display. Legacy test-selected metrics are "
            "intentionally excluded."
        )
        return

    try:
        comparison = pd.read_csv(corrected_path)
    except (OSError, pd.errors.ParserError, UnicodeDecodeError) as error:
        st.error(f"Could not read the corrected comparison artifact: {error}")
        return
    if comparison.empty:
        st.warning("The corrected model comparison artifact contains no result rows.")
        return

    render_section_title("Corrected model comparison")
    st.dataframe(comparison, hide_index=True, use_container_width=True)
    recognized_metrics = {
        "rocauc",
        "averageprecision",
        "prauc",
        "precision5",
        "precision10",
        "precisionat5",
        "precisionat10",
        "recall5",
        "recall10",
        "recallat5",
        "recallat10",
        "ndcg5",
        "ndcg10",
        "ndcgat5",
        "ndcgat10",
    }
    metric_columns = [
        column
        for column in comparison.columns
        if "".join(character for character in column.lower() if character.isalnum())
        in recognized_metrics
    ]
    metric_columns = [
        column
        for column in metric_columns
        if pd.to_numeric(comparison[column], errors="coerce").notna().any()
    ]
    model_column = next(
        (column for column in ("model", "model_name", "Model") if column in comparison),
        None,
    )
    if "mrr" in {
        "".join(character for character in column.lower() if character.isalnum())
        for column in comparison.columns
    }:
        metric_columns.append(
            next(
                column
                for column in comparison.columns
                if "".join(
                    character for character in column.lower() if character.isalnum()
                )
                == "mrr"
            )
        )
    if metric_columns and model_column:
        metric_column = st.selectbox(
            "Metric to compare",
            options=metric_columns,
            key="performance_metric",
        )
        figure = go.Figure(
            go.Bar(
                x=comparison[model_column].astype(str),
                y=pd.to_numeric(comparison[metric_column], errors="coerce"),
                marker_color="#4d61e8",
                hovertemplate="%{x}<br>" + metric_column + ": %{y:.4f}<extra></extra>",
            )
        )
        figure.update_layout(
            height=350,
            margin=dict(l=20, r=20, t=25, b=35),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            yaxis_title=metric_column,
            xaxis_title="Model",
        )
        st.plotly_chart(
            figure,
            use_container_width=True,
            config={"displayModeBar": False, "responsive": True},
        )
    elif metric_columns:
        st.warning(
            "The corrected results contain metric values but lack a recognized model "
            "name column, so a model comparison chart cannot be drawn."
        )


def _render_archived_histories(project_dir: Path) -> None:
    history_files = {
        "GraphSAGE": project_dir / "reports" / "gnn" / "graphsage_history.json",
        "R-GCN": project_dir / "reports" / "gnn" / "rgcn_history.json",
    }
    available = {name: path for name, path in history_files.items() if path.is_file()}
    if not available:
        st.info("No archived training/validation loss history files were found.")
        return
    st.warning(
        "These are archived training traces, not evidence of corrected comparative "
        "evaluation. They are shown for provenance only; the checkpoints have not been "
        "retrained under the corrected ranking protocol."
    )
    for model_name, history_path in available.items():
        try:
            history = pd.read_json(history_path)
        except (OSError, ValueError, UnicodeDecodeError) as error:
            st.error(f"Could not read {model_name} history: {error}")
            continue
        if history.empty or "epoch" not in history:
            st.info(f"No usable loss history is available for {model_name}.")
            continue
        st.plotly_chart(
            build_training_history_figure(history, model_name),
            use_container_width=True,
            config={"displayModeBar": False, "responsive": True},
        )


def render_model_performance(
    project_dir: Path,
    engine: Any | None,
    model_config: dict[str, Any],
) -> None:
    render_page_header(
        "Model evaluation",
        "Inspect the scientific evidence behind recommendations",
        "This page separates the loaded inference artifact from validated experimental "
        "results. Missing evaluations are reported as unavailable, never replaced with "
        "illustrative values.",
    )
    selected_model = getattr(engine, "selected_model", None) or model_config.get(
        "selected_model", "Unavailable"
    )
    corrected_path = project_dir / "reports" / "model_comparison.csv"
    evaluation_available = corrected_path.is_file()
    first, second = st.columns(2)
    first.metric("Local inference artifact", str(selected_model))
    second.metric(
        "Corrected evaluation status",
        "Artifact found" if evaluation_available else "Not evaluated",
        help=(
            "A corrected comparison artifact is present."
            if evaluation_available
            else "Corrected baseline and GNN comparison results are not present in the project."
        ),
    )
    st.markdown(
        """
        <div class="cp-callout cp-callout-warning">
          The saved model selection configuration uses a legacy test-based selection
          criterion. Treat the current checkpoint as an available local inference
          artifact, not as the winner of a corrected validation-only comparison.
        </div>
        """,
        unsafe_allow_html=True,
    )

    comparison_tab, methodology_tab, histories_tab = st.tabs(
        ["Evaluation results", "Methodology", "Archived loss traces"]
    )
    with comparison_tab:
        _render_comparison_artifact(project_dir)
    with methodology_tab:
        render_section_title("Models in the project")
        model_descriptions = (
            (
                "Logistic Regression",
                "A linear link-prediction baseline over graph node features.",
            ),
            (
                "Random Forest",
                "A tree-ensemble baseline for occupation-skill link prediction.",
            ),
            (
                "XGBoost",
                "An optional boosted-tree baseline implemented in the classical evaluation notebook.",
            ),
            (
                "GraphSAGE",
                "A neighborhood-aggregation graph encoder used by the local recommendation pipeline.",
            ),
            (
                "R-GCN",
                "A relational graph convolutional network that incorporates edge relation types.",
            ),
        )
        for name, description in model_descriptions:
            st.markdown(
                f"""
                <div class="cp-method-step">
                  <div class="cp-method-index">MODEL</div>
                  <div><strong>{escape(name)}</strong><span>{escape(description)}</span></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        render_section_title("Evaluation protocol")
        st.markdown(
            """
            <div class="cp-panel">
              <p class="cp-panel-copy">
                The intended comparison evaluates binary link prediction and
                recommendation ranking on held-out data. Ranking comparisons use
                shared candidate pools so model families are assessed on the same
                positives and sampled negatives. Model selection must use validation
                results only; the held-out test set is reserved for final reporting.
                Corrected runs have not yet produced a final comparison artifact.
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with histories_tab:
        _render_archived_histories(project_dir)


def render_about(data: dict[str, pd.DataFrame]) -> None:
    render_page_header(
        "About the project",
        "Career recommendations grounded in occupational knowledge",
        "CareerPath AI is an academic prototype exploring graph-based link prediction "
        "for personalized career development and skill-gap analysis.",
    )

    left, right = st.columns([1.15, 0.85], gap="large")
    with left:
        render_section_title("Motivation")
        st.markdown(
            """
            <div class="cp-panel">
              <div class="cp-panel-title">Career transitions are skill transitions.</div>
              <p class="cp-panel-copy">
                Job titles alone do not describe the competencies a person may need
                next. The project models occupations, skills, and job-posting evidence
                as connected entities, then uses link prediction to rank potentially
                relevant skills for a chosen occupation.
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with right:
        render_section_title("Data sources")
        st.markdown(
            """
            <div class="cp-panel">
              <div class="cp-method-step">
                <div class="cp-method-index">01</div>
                <div><strong>ESCO taxonomy</strong><span>Occupation and skill concepts, labels, and direct relations.</span></div>
              </div>
              <div class="cp-method-step">
                <div class="cp-method-index">02</div>
                <div><strong>LinkedIn job-posting data</strong><span>Integrated local job nodes and mapped job-to-occupation / job-to-skill relations.</span></div>
              </div>
              <p class="cp-panel-copy">
                Only data artifacts already present in this project are used. A displayed
                relation is an observed graph edge; a model-ranked candidate without
                that edge is identified as a prediction.
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    render_section_title("Recommendation method")
    method_columns = st.columns(4, gap="medium")
    method_items = (
        (
            "01",
            "Normalize profile",
            "User-entered skill labels are mapped to ESCO skill nodes; unmatched entries remain visible.",
        ),
        (
            "02",
            "Resolve occupation",
            "The requested title is mapped to an occupation node in the graph.",
        ),
        (
            "03",
            "Score candidates",
            "The loaded GraphSAGE or R-GCN link predictor scores eligible skills for the occupation.",
        ),
        (
            "04",
            "Explain the result",
            "Direct ESCO relations are distinguished from learned compatibility predictions.",
        ),
    )
    for column, (number, title, copy) in zip(method_columns, method_items):
        with column:
            st.markdown(
                f"""
                <div class="cp-panel">
                  <div class="cp-workflow-number">{number}</div>
                  <div class="cp-panel-title">{escape(title)}</div>
                  <p class="cp-panel-copy">{escape(copy)}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    render_section_title("Explore a real graph neighborhood")
    occupation_labels = _preferred_labels(data["occupations"])
    if occupation_labels:
        label_to_uri = (
            data["occupations"][["preferred_label", "occupation_uri"]]
            .drop_duplicates()
            .set_index("preferred_label")["occupation_uri"]
            .to_dict()
        )
        mapped_occupation_ids = (
            data["job_occupation"]
            .loc[
                data["job_occupation"]["mapping_status"].astype(str).str.lower()
                == "accepted"
            ]
            .groupby("target_id")
            .size()
            .sort_values(ascending=False)
            .index.astype(str)
        )
        uri_to_label = {
            str(uri): str(label)
            for label, uri in label_to_uri.items()
        }
        default_label = next(
            (
                uri_to_label[occupation_uri]
                for occupation_uri in mapped_occupation_ids
                if occupation_uri in uri_to_label
            ),
            occupation_labels[0],
        )
        chosen_label = st.selectbox(
            "Occupation",
            options=occupation_labels,
            index=occupation_labels.index(default_label),
            key="about_graph_occupation",
        )
        occupation_uri = str(label_to_uri.get(chosen_label, ""))
        if occupation_uri:
            _render_graph(occupation_uri, data, max_jobs=6, max_skills=12)
    else:
        st.info("No occupation nodes are available for a graph view.")

    with st.expander("Technologies and project scope"):
        st.write(
            "Python, Streamlit, Pandas, NumPy, Plotly, PyTorch, PyTorch Geometric, "
            "and scikit-learn are used across the application and recommendation pipeline."
        )
        st.write(
            f"Current integrated graph: {len(data['occupations']):,} occupation nodes, "
            f"{len(data['skills']):,} skill nodes, and {len(data['jobs']):,} job nodes."
        )
        st.caption(
            "The application is a research prototype. Model scores are not calibrated "
            "probabilities, and recommendations should be reviewed in context."
        )


def read_model_config(project_dir: Path) -> dict[str, Any]:
    config_path = project_dir / "models" / "phase7" / "selected_model_config.json"
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {config_path}")
    return payload
