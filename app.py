"""Streamlit application for Phase 9."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st


PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.recommendation.engine import CareerRecommendationEngine


st.set_page_config(
    page_title="Career Path GNN Recommender",
    page_icon="career",
    layout="wide",
)

st.markdown(
    """
    <style>
    .main .block-container {max-width: 1250px; padding-top: 1.5rem;}
    [data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #e4eaf1;
        border-radius: 12px;
        padding: 16px;
    }
    .recommendation-card {
        background: #ffffff;
        border: 1px solid #dde6ef;
        border-left: 5px solid #22577A;
        border-radius: 12px;
        padding: 14px 16px;
        margin-bottom: 10px;
    }
    .unknown-box {
        background: #fff7ed;
        border: 1px solid #fed7aa;
        border-radius: 10px;
        padding: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading graph and selected GraphSAGE model...")
def load_engine() -> CareerRecommendationEngine:
    return CareerRecommendationEngine(PROJECT_DIR)


@st.cache_data
def load_project_data() -> dict[str, pd.DataFrame]:
    integrated = PROJECT_DIR / "data" / "graph" / "integrated"
    return {
        "jobs": pd.read_csv(integrated / "job_nodes.csv", dtype=str, keep_default_na=False),
        "occupations": pd.read_csv(integrated / "occupation_nodes.csv", dtype=str, keep_default_na=False),
        "skills": pd.read_csv(integrated / "skill_nodes.csv", dtype=str, keep_default_na=False),
        "occupation_skill": pd.read_csv(
            integrated / "occupation_skill_edges.csv",
            dtype=str,
            keep_default_na=False,
        ),
        "job_skill": pd.read_csv(integrated / "job_skill_edges.csv", dtype=str, keep_default_na=False),
    }


try:
    engine = load_engine()
    data = load_project_data()
except (FileNotFoundError, ValueError, RuntimeError) as error:
    st.error("The recommendation service could not be initialized.")
    st.caption("Required model or graph files are missing or incompatible.")
    st.stop()

occupation_choices = sorted(
    set(data["occupations"]["preferred_label"].dropna().astype(str).tolist())
)
skill_choices = sorted(
    set(data["skills"]["preferred_label"].dropna().astype(str).tolist())
)


def render_unknown_items(title: str, items: list[dict]) -> None:
    if not items:
        return
    st.markdown(
        f'<div class="unknown-box"><strong>{title}: {len(items)}</strong></div>',
        unsafe_allow_html=True,
    )
    for item in items:
        st.caption(
            f"{item.get('source_text', '')}"
            f"{' - ' + item.get('esco_label', '') if item.get('esco_label') else ''}"
        )


page = st.sidebar.radio(
    "Navigation",
    [
        "Home / Overview",
        "Career Recommendation",
        "Recommendation Results",
        "Skill Gap Analysis",
        "About / Methodology",
    ],
)

st.sidebar.markdown("---")
st.sidebar.markdown(
    "**Selected model**  \n"
    f"`{engine.config.get('selected_model', 'GraphSAGE')}`"
)
st.sidebar.caption("Graph Neural Network occupation-skill link prediction")


if page == "Home / Overview":
    st.title("Career Path Recommendation")
    st.subheader("Graph Neural Network Career Guidance")
    st.write(
        "This academic application combines ESCO occupations and skills with LinkedIn "
        "job information to predict and rank relevant missing skills."
    )

    occupation_count = len(data["occupations"])
    skill_count = len(data["skills"])
    job_count = len(data["jobs"])
    relation_count = len(data["occupation_skill"])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jobs", f"{job_count:,}")
    c2.metric("ESCO Occupations", f"{occupation_count:,}")
    c3.metric("ESCO Skills", f"{skill_count:,}")
    c4.metric("Occupation-Skill Links", f"{relation_count:,}")

    st.markdown("### Project objectives")
    left, middle, right = st.columns(3)
    with left:
        st.markdown(
            "**1. Match skills**  \n"
            "Map user skill labels to canonical ESCO skill nodes."
        )
    with middle:
        st.markdown(
            "**2. Learn graph context**  \n"
            "Use GraphSAGE to encode occupation, skill and job relationships."
        )
    with right:
        st.markdown(
            "**3. Explain gaps**  \n"
            "Rank missing skills and show supporting ESCO relationships."
        )

    st.markdown("### Model summary")
    report_path = PROJECT_DIR / "reports" / "phase7" / "model_comparison.csv"
    if report_path.is_file():
        comparison = pd.read_csv(report_path)
        selected = comparison.loc[
            comparison["model"].eq(engine.config["selected_model"])
        ]
        if not selected.empty:
            row = selected.iloc[0]
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("PR-AUC", f"{row.get('pr_auc', float('nan')):.3f}")
            m2.metric("ROC-AUC", f"{row.get('roc_auc', float('nan')):.3f}")
            m3.metric("NDCG@5", f"{row.get('ndcg_at_5', float('nan')):.3f}")
            m4.metric("NDCG@10", f"{row.get('ndcg_at_10', float('nan')):.3f}")


elif page == "Career Recommendation":
    st.title("Career Recommendation")
    st.write(
        "Select a target occupation and enter the skills you already have. "
        "Skill names are matched to ESCO preferred or alternative labels."
    )

    target_occupation = st.selectbox(
        "Target occupation",
        occupation_choices,
        index=occupation_choices.index("technical director")
        if "technical director" in occupation_choices
        else 0,
    )

    selected_skills = st.multiselect(
        "Select or search existing skills",
        skill_choices,
        placeholder="Search by ESCO skill label",
    )

    skill_text = st.text_area(
        "Additional skill names",
        placeholder="For example: Python, SQL, customer service",
        help="Separate additional skills with commas.",
    )

    extra_skills = [
        skill.strip()
        for skill in skill_text.split(",")
        if skill.strip()
    ]
    existing_skills = list(dict.fromkeys(selected_skills + extra_skills))

    top_k = st.slider("Number of recommendations", 1, 20, 10)

    if st.button("Generate recommendations", type="primary", use_container_width=True):
        with st.spinner("Scoring missing occupation skills..."):
            result = engine.recommend(existing_skills, target_occupation, top_k)
        st.session_state["recommendation_result"] = result
        st.success("Recommendations generated.")


elif page == "Recommendation Results":
    st.title("Recommendation Results")
    result = st.session_state.get("recommendation_result")
    if result is None:
        st.info("Generate recommendations on the Career Recommendation page first.")
    else:
        occupation_match = result["occupation_match"]
        st.markdown(
            f"### Target: **{occupation_match.get('esco_label') or result['target_occupation']}**"
        )

        c1, c2, c3 = st.columns(3)
        c1.metric("Occupation Match", occupation_match.get("status", "unknown"))
        c2.metric("Matched Existing Skills", len(result["matched_skills"]))
        c3.metric("Missing Recommendations", len(result["recommendations"]))

        matched_names = [
            item["esco_label"]
            for item in result["matched_skills"]
            if item.get("esco_label")
        ]
        if matched_names:
            st.markdown("#### Existing skills")
            st.write(", ".join(sorted(set(matched_names))))

        render_unknown_items("Unknown or ambiguous skills", result["unmatched_skills"])

        if result["occupation_alternatives"]:
            st.warning("The target title has multiple accepted mapping candidates:")
            for alternative in result["occupation_alternatives"]:
                st.write(
                    f"- {alternative['esco_occupation_label']} "
                    f"(`{alternative['esco_occupation_uri']}`)"
                )

        recommendations = result["recommendations"]
        if not recommendations:
            st.warning("No valid missing skill candidates are available.")
        else:
            st.markdown("#### Ranked missing skills")
            table_rows = []
            for rank, item in enumerate(recommendations, start=1):
                table_rows.append(
                    {
                        "Rank": rank,
                        "Skill": item["skill_name"],
                        "Score": round(item["model_score"], 4),
                        "Relationship": item["supporting_relation_type"] or "associated",
                        "ESCO URI": item["skill_uri"],
                    }
                )
            st.dataframe(
                pd.DataFrame(table_rows),
                use_container_width=True,
                hide_index=True,
            )
            st.download_button(
                "Export recommendations as CSV",
                pd.DataFrame(table_rows).to_csv(index=False).encode("utf-8"),
                file_name="career_recommendations.csv",
                mime="text/csv",
            )

            for rank, item in enumerate(recommendations, start=1):
                st.markdown(
                    f"""
                    <div class="recommendation-card">
                    <strong>{rank}. {item['skill_name']}</strong><br>
                    Score: <strong>{item['model_score']:.4f}</strong>
                    ({item['score_kind']})<br>
                    <span>{item['occupation_relevance']}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if item["description"]:
                    st.caption(item["description"])


elif page == "Skill Gap Analysis":
    st.title("Skill Gap Analysis")
    result = st.session_state.get("recommendation_result")
    if result is None:
        st.info("Generate recommendations first to calculate the skill gap.")
    elif not result["occupation_match"].get("esco_uri"):
        st.warning("A valid target occupation is required.")
    else:
        occupation_uri = result["occupation_match"]["esco_uri"]
        relevant = data["occupation_skill"].loc[
            data["occupation_skill"]["source_id"].eq(occupation_uri)
        ].copy()
        relevant_skills = set(relevant["target_id"].astype(str))
        acquired = {
            item["esco_uri"]
            for item in result["matched_skills"]
            if item.get("esco_uri")
        }
        acquired = acquired & relevant_skills
        missing = relevant_skills - acquired
        denominator = len(relevant_skills)
        coverage = 100 * len(acquired) / denominator if denominator else 0.0

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Relevant Skills", denominator)
        c2.metric("Existing Skills", len(acquired))
        c3.metric("Missing Skills", len(missing))
        c4.metric("Coverage", f"{coverage:.1f}%")

        fig, axis = plt.subplots(figsize=(7, 1.2))
        axis.barh(["Skill coverage"], [coverage], color="#22577A")
        axis.barh(
            ["Skill coverage"],
            [100 - coverage],
            left=[coverage],
            color="#C9D4DF",
        )
        axis.set_xlim(0, 100)
        axis.set_xlabel("Percentage of ESCO occupation-associated skills")
        axis.set_yticks(["Skill coverage"])
        axis.spines[["top", "right", "left"]].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.caption(
            "Coverage denominator: unique ESCO skills associated with the selected "
            "occupation in occupation_skill_edges.csv."
        )


else:
    st.title("About / Methodology")
    st.markdown("### ESCO taxonomy")
    st.write(
        "ESCO provides canonical occupation and skill concepts, alternative labels, "
        "skill types and occupation-skill relationships."
    )

    st.markdown("### LinkedIn job postings")
    st.write(
        "LinkedIn graph tables contribute 122,090 job nodes, job-skill relations and "
        "accepted job-to-ESCO mappings. LinkedIn data is preserved as source metadata "
        "and has not been used to replace ESCO canonical identifiers."
    )

    st.markdown("### Graph representation")
    st.write(
        "The graph integrates Job, Occupation and Skill node types with REQUIRES, "
        "MAPS_TO and ASSOCIATED_WITH edge types."
    )

    st.markdown("### GraphSAGE model")
    st.write(
        "GraphSAGE learns node embeddings through neighborhood aggregation and scores "
        "occupation-skill pairs using an MLP link decoder."
    )

    st.markdown("### Evaluation and limitations")
    st.write(
        "The selected model uses one-seed Phase 7 evidence. Scores are not calibrated "
        "probabilities of career success, and the engine has no individual user nodes."
    )

    st.markdown("### Selected model configuration")
    st.json(engine.config)
