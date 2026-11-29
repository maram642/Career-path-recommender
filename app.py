"""CareerPath AI Streamlit application."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st


PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.recommendation.engine import CareerRecommendationEngine
from src.ui.pages import (
    PAGE_NAMES,
    read_model_config,
    render_about,
    render_home,
    render_model_performance,
    render_recommendation,
    render_results,
    render_skill_gap,
)
from src.ui.theme import inject_theme, render_brand, render_sidebar_status


st.set_page_config(
    page_title="CareerPath AI",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Loading graph and recommendation model...")
def load_engine() -> CareerRecommendationEngine:
    return CareerRecommendationEngine(PROJECT_DIR)


# These graph tables are read-only in the UI; share them instead of copying on reruns.
@st.cache_resource(show_spinner=False)
def load_project_data() -> dict[str, pd.DataFrame]:
    integrated = PROJECT_DIR / "data" / "graph" / "integrated"
    return {
        "jobs": pd.read_csv(
            integrated / "job_nodes.csv",
            usecols=["job_id", "job_idx", "title"],
            dtype=str,
            keep_default_na=False,
        ),
        "occupations": pd.read_csv(
            integrated / "occupation_nodes.csv",
            usecols=["occupation_uri", "preferred_label"],
            dtype=str,
            keep_default_na=False,
        ),
        "skills": pd.read_csv(
            integrated / "skill_nodes.csv",
            usecols=["skill_uri", "preferred_label"],
            dtype=str,
            keep_default_na=False,
        ),
        "occupation_skill": pd.read_csv(
            integrated / "occupation_skill_edges.csv",
            usecols=[
                "source_id",
                "target_id",
                "esco_relation_type",
                "skill_label",
            ],
            dtype=str,
            keep_default_na=False,
        ),
        "job_occupation": pd.read_csv(
            integrated / "job_occupation_edges.csv",
            usecols=["source_id", "target_id", "mapping_status"],
            dtype=str,
            keep_default_na=False,
        ),
        "job_skill": pd.read_csv(
            integrated / "job_skill_edges.csv",
            usecols=["source_id", "target_id", "mapping_status"],
            dtype=str,
            keep_default_na=False,
        ),
    }


try:
    data = load_project_data()
except (FileNotFoundError, OSError, pd.errors.ParserError, UnicodeDecodeError) as error:
    st.error(f"Required integrated graph data could not be loaded: {error}")
    st.stop()

try:
    model_config = read_model_config(PROJECT_DIR)
except (FileNotFoundError, OSError, json.JSONDecodeError, ValueError) as error:
    model_config = {}
    st.warning(f"Model metadata could not be loaded: {error}")

engine = None
engine_error = None
try:
    engine = load_engine()
except (FileNotFoundError, OSError, RuntimeError, ValueError) as error:
    engine_error = str(error)

inject_theme()
render_brand()

if "active_page" not in st.session_state:
    st.session_state["active_page"] = PAGE_NAMES[0]

requested_page = st.session_state.pop("navigate_to_page", None)
if requested_page in PAGE_NAMES:
    st.session_state["active_page"] = requested_page

page = st.sidebar.radio(
    "NAVIGATION",
    options=PAGE_NAMES,
    key="active_page",
    label_visibility="collapsed",
)
render_sidebar_status(
    str(getattr(engine, "selected_model", None) or model_config.get("selected_model", "")),
    engine is not None,
)
st.sidebar.caption("Research prototype · Local model inference")

if engine_error:
    st.warning(
        "The recommendation model is unavailable. Graph exploration and project "
        f"documentation remain accessible. Details: {engine_error}"
    )

if page == "Overview":
    render_home(data, engine, model_config)
elif page == "Career Recommendation":
    render_recommendation(data, engine)
elif page == "Recommendation Results":
    render_results()
elif page == "Skill Gap Analysis":
    render_skill_gap(data)
elif page == "Model Performance":
    render_model_performance(PROJECT_DIR, engine, model_config)
elif page == "About / Methodology":
    render_about(data)
